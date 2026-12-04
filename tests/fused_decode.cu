// Fused decode launches (qwen4exp_fused.cu) against the launch sequences they replace, at the Flash-Next decode / verify
// shapes (1-8 rows), byte for byte:
// - fn_gdn's one-launch per-token path == its two-launch path (prep + recurrence, forced with fn_gdn_set_vpw(1))
// - fn_gdn_layers (every layer's replay in one launch) == one fn_gdn per layer
// `test-fused-decode bench` also times both sides (CUDA graphs of 200 launches; L2-warm inputs).
#include "qwen4exp_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {
int failures = 0;
void ck(cudaError_t e, const char * what) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } }
template <class T> T * dev(const std::vector<T> & h) { T * p = nullptr; ck(cudaMalloc(&p, h.size() * sizeof(T)), "malloc"); ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "put"); return p; }
template <class T> std::vector<T> host(const T * p, size_t n) { std::vector<T> h(n); ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "get"); return h; }
std::vector<float> rnd(size_t n, float lo, float hi, std::mt19937 & g) { std::uniform_real_distribution<float> d(lo, hi); std::vector<float> v(n); for (auto & x : v) x = d(g); return v; }
template <class T> void same(const char * what, const T * a, const T * b, size_t n) {
    const auto x = host(a, n), y = host(b, n);
    if (std::memcmp(x.data(), y.data(), n * sizeof(T))) { ++failures; std::fprintf(stderr, "FAIL %s\n", what); }
}
bool bench = false;
// mean us per launch sequence: 200 sequences captured in one graph
double time_us(const std::function<void(cudaStream_t)> & f) {
    cudaStream_t s; ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    f(s); ck(cudaStreamSynchronize(s), "warm");
    cudaGraph_t g; cudaGraphExec_t x;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int i = 0; i < 200; ++i) f(s);
    ck(cudaStreamEndCapture(s, &g), "end capture"); ck(cudaGraphInstantiate(&x, g, 0), "instantiate");
    ck(cudaGraphLaunch(x, s), "launch"); ck(cudaStreamSynchronize(s), "sync");
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, s); for (int r = 0; r < 5; ++r) cudaGraphLaunch(x, s); cudaEventRecord(b, s); ck(cudaEventSynchronize(b), "time");
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaGraphExecDestroy(x); cudaGraphDestroy(g); cudaStreamDestroy(s);
    return ms * 1000.0 / (5 * 200);
}

void gdn_case(int n, std::mt19937 & g) {
    const int kh = 16, vh = 32, dim = 128, ch = (2 * kh + vh) * dim; const float eps = 1e-6f;
    float * qkv = dev(rnd(size_t(n) * ch, -1.f, 1.f, g)), * a = dev(rnd(size_t(n) * vh, -2.f, 2.f, g)), * b = dev(rnd(size_t(n) * vh, -2.f, 2.f, g));
    float * na = dev(rnd(vh, -1.f, -0.1f, g)), * bias = dev(rnd(vh, -0.5f, 0.5f, g)), * st = dev(rnd(size_t(vh) * dim * dim, -0.3f, 0.3f, g));
    std::vector<float> z(size_t(vh) * dim * dim, 0.f), zo(size_t(n) * vh * dim, 0.f);
    float * n1 = dev(z), * n2 = dev(z), * o1 = dev(zo), * o2 = dev(zo);
    tqllm_cuda::fn_gdn_set_vpw(1);  // the two-launch path (prep + recurrence)
    tqllm_cuda::fn_gdn(qkv, a, b, na, bias, st, n1, o1, kh, vh, dim, n, eps, nullptr);
    tqllm_cuda::fn_gdn_set_vpw(0);  // the one-launch path
    tqllm_cuda::fn_gdn(qkv, a, b, na, bias, st, n2, o2, kh, vh, dim, n, eps, nullptr);
    ck(cudaDeviceSynchronize(), "gdn");
    char w[64]; std::snprintf(w, sizeof w, "gdn fused n=%d out", n); same(w, o1, o2, zo.size());
    std::snprintf(w, sizeof w, "gdn fused n=%d state", n); same(w, n1, n2, z.size());
    if (bench) {
        tqllm_cuda::fn_gdn_set_vpw(1);
        const double t1 = time_us([&](cudaStream_t s) { tqllm_cuda::fn_gdn(qkv, a, b, na, bias, st, n1, o1, kh, vh, dim, n, eps, s); });
        tqllm_cuda::fn_gdn_set_vpw(0);
        const double t2 = time_us([&](cudaStream_t s) { tqllm_cuda::fn_gdn(qkv, a, b, na, bias, st, n2, o2, kh, vh, dim, n, eps, s); });
        float * qk = nullptr, * gates = nullptr; ck(cudaMalloc(&qk, size_t(n) * 2 * kh * dim * 4), "m"); ck(cudaMalloc(&gates, size_t(n) * vh * 2 * 4), "m");
        const double tp = time_us([&](cudaStream_t s) { tqllm_cuda::fn_gdn_prep_gates(qkv, a, b, na, bias, qk, gates, kh, vh, dim, n, eps, s); });
        std::printf("gdn n=%d: two launches (vpw 1) %.2f us, prep alone %.2f us, fused (vpw 8) %.2f us\n", n, t1, tp, t2);
        cudaFree(qk); cudaFree(gates);
    }
    for (float * p : {qkv, a, b, na, bias, st, n1, n2, o1, o2}) cudaFree(p);
}

void layers_case(int n, int L, std::mt19937 & g) {
    const int kh = 16, vh = 32, dim = 128, ch = (2 * kh + vh) * dim; const float eps = 1e-6f;
    tqllm_cuda::GdnLayers ls; std::vector<float *> ref_next, ref_out, all;
    std::vector<float> z(size_t(vh) * dim * dim, 0.f), zo(size_t(n) * vh * dim, 0.f);
    for (int l = 0; l < L; ++l) {
        float * qkv = dev(rnd(size_t(n) * ch, -1.f, 1.f, g)), * a = dev(rnd(size_t(n) * vh, -2.f, 2.f, g)), * b = dev(rnd(size_t(n) * vh, -2.f, 2.f, g));
        float * na = dev(rnd(vh, -1.f, -0.1f, g)), * bias = dev(rnd(vh, -0.5f, 0.5f, g)), * st = dev(rnd(size_t(vh) * dim * dim, -0.3f, 0.3f, g));
        float * n1 = dev(z), * n2 = dev(z), * o1 = dev(zo), * o2 = dev(zo);
        tqllm_cuda::fn_gdn(qkv, a, b, na, bias, st, n1, o1, kh, vh, dim, n, eps, nullptr);
        ls.it[ls.count++] = {qkv, a, b, na, bias, st, n2, o2, eps};
        ref_next.push_back(n1); ref_out.push_back(o1);
        for (float * p : {qkv, a, b, na, bias, st, n1, n2, o1, o2}) all.push_back(p);
    }
    if (!tqllm_cuda::fn_gdn_layers(ls, kh, vh, dim, n, nullptr)) { ++failures; std::fprintf(stderr, "FAIL fn_gdn_layers refused\n"); return; }
    ck(cudaDeviceSynchronize(), "layers");
    for (int l = 0; l < L; ++l) {
        char w[64]; std::snprintf(w, sizeof w, "gdn layers n=%d layer %d out", n, l); same(w, ref_out[size_t(l)], ls.it[l].out, zo.size());
        std::snprintf(w, sizeof w, "gdn layers n=%d layer %d state", n, l); same(w, ref_next[size_t(l)], ls.it[l].next, z.size());
    }
    if (bench) {
        const double t1 = time_us([&](cudaStream_t s) { for (int l = 0; l < L; ++l) { const auto & x = ls.it[l];
            tqllm_cuda::fn_gdn(x.qkv, x.alpha, x.beta, x.neg_a, x.bias, x.state, ref_next[size_t(l)], ref_out[size_t(l)], kh, vh, dim, n, eps, s); } });
        const double t2 = time_us([&](cudaStream_t s) { tqllm_cuda::fn_gdn_layers(ls, kh, vh, dim, n, s); });
        std::printf("gdn replay n=%d, %d layers: per layer %.2f us, one launch %.2f us\n", n, L, t1, t2);
    }
    for (float * p : all) cudaFree(p);
}

}  // namespace

int main(int argc, char ** argv) {
    bench = argc > 1 && !std::strcmp(argv[1], "bench");
    int count = 0; if (cudaGetDeviceCount(&count) != cudaSuccess || !count) { std::printf("no CUDA device: skipped\n"); return 0; }
    std::mt19937 g(1234);
    for (int n : {1, 2, 3, 4, 8}) gdn_case(n, g);
    for (int n : {1, 2, 4, 7}) layers_case(n, 30, g);
    std::printf(failures ? "fused_decode: %d FAILED\n" : "fused_decode: all identical\n", failures);
    return failures ? 1 : 0;
}

// Flash-Next fused decode kernels: launches of the decode / verify step merged where the data allow it, each with the
// same float operations in the same order as the kernels it replaces (bit-identical outputs; tests/fused_decode.cu).
#include "qwen4exp_kernels.cuh"
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tqllm_cuda {
namespace {
#include "gdn_decode.cuh"
template <int VPW>
__global__ void fn_gdn_fused_k(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                               const float * state, float * next, float * out, int kh, int vh, int n, float eps) {
    gdn_fused_body<VPW, 4>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, 128, n, eps);
}
// blockIdx.z = layer: every GDN layer's recurrence over the same token count in one launch (the accept replay)
template <int VPW>
__global__ void fn_gdn_layers_k(const GdnLayers layers, int kh, int vh, int n) {
    const GdnLayer & l = layers.it[blockIdx.z];
    gdn_fused_body<VPW, 4>(l.qkv, l.alpha, l.beta, l.neg_a, l.bias, l.state, l.next, l.out, kh, vh, 128, n, l.eps);
}
}  // namespace

bool fn_gdn_fused(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias, const float * state,
                  float * next, float * out, int kh, int vh, int dim, int n, float eps, int vpw, cudaStream_t s) {
    if (dim != 128 || kh <= 0 || vh <= 0 || vh % kh || vh > 65535 || n <= 0 || (vpw != 2 && vpw != 4 && vpw != 8)) return false;
    if (vpw == 8) fn_gdn_fused_k<8><<<dim3(vh, 128 / 32), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    else if (vpw == 4) fn_gdn_fused_k<4><<<dim3(vh, 128 / 16), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    else fn_gdn_fused_k<2><<<dim3(vh, 128 / 8), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    return true;
}
bool fn_gdn_layers(const GdnLayers & layers, int kh, int vh, int dim, int n, cudaStream_t s) {
    static const bool unified = [] { int dev = 0, on = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&on, cudaDevAttrIntegrated, dev) == cudaSuccess && on; }();
    static const bool sm70 = [] { int dev = 0, ma = 0; cudaGetDevice(&dev); return cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma == 7; }();
    const int vpw = (!unified && sm70) ? 2 : !unified ? 4 : n <= 4 ? 2 : 4;  // as fn_gdn (value columns per warp do not change the bits)
    if (layers.count <= 0 || layers.count > GdnLayers::kMax || dim != 128 || kh <= 0 || vh <= 0 || vh % kh || vh > 65535 || n <= 0 || n >= 64) return false;
    for (int i = 0; i < layers.count; ++i) {
        const GdnLayer & l = layers.it[i];
        if (!l.qkv || !l.alpha || !l.beta || !l.neg_a || !l.bias || !l.state || !l.next || !l.out || l.next == l.state || l.out == l.state)
            throw std::invalid_argument("Flash-Next GDN (layers): invalid pointer or buffer alias");
    }
    const unsigned z = unsigned(layers.count);
    if (vpw == 8) fn_gdn_layers_k<8><<<dim3(vh, 128 / 32, z), dim3(32, 4), 0, s>>>(layers, kh, vh, n);
    else if (vpw == 4) fn_gdn_layers_k<4><<<dim3(vh, 128 / 16, z), dim3(32, 4), 0, s>>>(layers, kh, vh, n);
    else fn_gdn_layers_k<2><<<dim3(vh, 128 / 8, z), dim3(32, 4), 0, s>>>(layers, kh, vh, n);
    return true;
}
}  // namespace tqllm_cuda

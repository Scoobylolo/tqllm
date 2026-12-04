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
}  // namespace

bool fn_gdn_fused(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias, const float * state,
                  float * next, float * out, int kh, int vh, int dim, int n, float eps, int vpw, cudaStream_t s) {
    if (dim != 128 || kh <= 0 || vh <= 0 || vh % kh || vh > 65535 || n <= 0 || (vpw != 2 && vpw != 4 && vpw != 8)) return false;
    if (vpw == 8) fn_gdn_fused_k<8><<<dim3(vh, 128 / 32), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    else if (vpw == 4) fn_gdn_fused_k<4><<<dim3(vh, 128 / 16), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    else fn_gdn_fused_k<2><<<dim3(vh, 128 / 8), dim3(32, 4), 0, s>>>(qkv, alpha, beta, neg_a, bias, state, next, out, kh, vh, n, eps);
    return true;
}
}  // namespace tqllm_cuda

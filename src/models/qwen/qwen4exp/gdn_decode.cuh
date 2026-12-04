#pragma once
// Flash-Next GDN decode body of qwen4exp_fused.cu's one-launch per-token kernel. Included inside namespace tqllm_cuda.
// fn_gdn_prep_gates_k and fn_gdn_main_k in one launch (decode blocks): each warp forms its key head's normalised q / k and
// its head's gates per token itself (the same float operations as fn_gdn_prep_gates_k, lane l holding keys l + 32 r as there),
// then runs fn_gdn_main_k's recurrence on them (bit-identical outputs and state; no qk / gates workspace, one launch less)
template <int VPW, int P>
__device__ __forceinline__ void gdn_fused_body(const float * qkv, const float * alpha, const float * beta, const float * neg_a, const float * bias,
                                               const float * state, float * next, float * out, int kh, int vh, int dim, int n, float eps) {
    const int head = blockIdx.x, value0 = (blockIdx.y * 4 + threadIdx.y) * VPW, lane = threadIdx.x;
    const int key_head = head % kh, channels = (2 * kh + vh) * dim;
    float column[VPW][8];
    constexpr int pieces = P;
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) column[v][r] = state[base + r * 32 + lane];
    }
    for (int t = 0; t < n; ++t) {
        const float * row = qkv + int64_t(t) * channels;
        float q[8], k[8], qq = 0.f, kk = 0.f, memory[VPW];
        for (int r = 0; r < pieces; ++r) {
            const int key = r * 32 + lane;
            q[r] = row[key_head * dim + key]; k[r] = row[kh * dim + key_head * dim + key];
            qq += q[r] * q[r]; kk += k[r] * k[r];
        }
        const int i = t * vh + head;
        const float a = alpha[i] + bias[head], bt = beta[i];
        for (int delta = 16; delta; delta >>= 1) {
            qq += __shfl_xor_sync(0xffffffffu, qq, delta);
            kk += __shfl_xor_sync(0xffffffffu, kk, delta);
        }
        const float qscale = rsqrtf(fmaxf(qq, eps * eps)) / sqrtf(float(dim));
        const float kscale = rsqrtf(fmaxf(kk, eps * eps));
        for (int r = 0; r < pieces; ++r) { q[r] *= qscale; k[r] *= kscale; }
        for (int v = 0; v < VPW; ++v) { memory[v] = 0.f; for (int r = 0; r < pieces; ++r) memory[v] += column[v][r] * k[r]; }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) memory[v] += __shfl_xor_sync(0xffffffffu, memory[v], delta);
        const float softplus = fmaxf(a, 0.f) + log1pf(expf(-fabsf(a)));
        const float decay = expf(neg_a[head] * softplus), b = 1.f / (1.f + expf(-bt));
        float result[VPW];
        for (int v = 0; v < VPW; ++v) {
            const float delta_v = (row[2 * kh * dim + head * dim + value0 + v] - decay * memory[v]) * b;
            result[v] = 0.f;
            for (int r = 0; r < pieces; ++r) { column[v][r] = decay * column[v][r] + k[r] * delta_v; result[v] += column[v][r] * q[r]; }
        }
        for (int delta = 16; delta; delta >>= 1) for (int v = 0; v < VPW; ++v) result[v] += __shfl_xor_sync(0xffffffffu, result[v], delta);
        if (!lane) for (int v = 0; v < VPW; ++v) out[(int64_t(t) * vh + head) * dim + value0 + v] = result[v];
    }
    for (int v = 0; v < VPW; ++v) {
        const int64_t base = (int64_t(head) * dim + value0 + v) * dim;
        for (int r = 0; r < pieces; ++r) next[base + r * 32 + lane] = column[v][r];
    }
}

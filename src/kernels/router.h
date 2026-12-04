#ifndef RF_KERNELS_ROUTER_H
#define RF_KERNELS_ROUTER_H

// The router's device code (rf_router, rf_router_f32 and rf_moe_group in ops.hip), shared
// with the fused decode kernel (moe_decode.hip).

#include "rf_kernels.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_routing
{

constexpr unsigned wave = 32;

inline __device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

inline __device__ float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

// One row of an F32 matvec by one wave; lane 0 gets the sum.
inline __device__ float matvec_f32_row(const float *weights, uint32_t k, const float *x,
                                       unsigned row, unsigned lane)
{
    const auto *w = reinterpret_cast<const float4 *>(weights + static_cast<size_t>(row) * k);
    const auto *in = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    // Unrolled so that several loads are in flight; the sum keeps its order.
#pragma unroll 6
    for (unsigned i = lane; i < k / 4; i += wave) {
        const float4 a = w[i];
        const float4 b = in[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return wave_sum(acc);
}

constexpr unsigned router_max_experts = 256;
constexpr unsigned router_max_used = 32;

// The router for threads e < n_expert of one workgroup of at least n_expert threads.
// With scaled, also scaled[i] = norm[i] * scale (ggml_scale).
inline __device__ void route(const float *logits, const float *bias, uint32_t n_expert,
                             uint32_t n_used, float *probs, int32_t *ids, float *norm, float scale,
                             float *scaled)
{
    __shared__ float selection[router_max_experts];
    __shared__ float chosen[router_max_used];
    const unsigned e = threadIdx.x;
    float p = 0.0f;
    if (e < n_expert) {
        p = sigmoid(logits[e]);
        selection[e] = bias != nullptr ? p + bias[e] : p;
        if (probs != nullptr) {
            probs[e] = p;
        }
    }
    __syncthreads();
    if (e < n_expert) {
        unsigned rank = 0;
        for (unsigned j = 0; j < n_expert; j++) {
            rank += selection[j] > selection[e] || (selection[j] == selection[e] && j < e);
        }
        if (rank < n_used) {
            ids[rank] = static_cast<int32_t>(e);
            chosen[rank] = p;
        }
    }
    __syncthreads();
    if (e == 0) {
        double total = 0.0; // ggml_sum_rows sums in double
        for (unsigned i = 0; i < n_used; i++) {
            total += static_cast<double>(chosen[i]);
        }
        const float sum = fmaxf(static_cast<float>(total), 6.103515625e-5f);
        for (unsigned i = 0; i < n_used; i++) {
            norm[i] = chosen[i] / sum;
            if (scaled != nullptr) {
                scaled[i] = norm[i] * scale; // as scale_kernel
            }
        }
    }
}

// The picks ids[0 .. n) grouped by expert (rf_moe_group), by a workgroup of at least n
// threads: each pick finds whether it is its expert's first, the first ones count the firsts
// before them for their group's index and collect their expert's picks.
inline __device__ void group_picks(const int32_t *ids, uint32_t n, rf_moe_groups *groups)
{
    __shared__ int32_t id[RF_MOE_MAX_PICKS];
    __shared__ bool first_of[RF_MOE_MAX_PICKS];
    const unsigned p = threadIdx.x;
    if (p < n) {
        id[p] = ids[p];
    }
    __syncthreads();
    bool first = p < n;
    for (unsigned q = 0; q < p && first; q++) {
        first = id[q] != id[p];
    }
    if (p < n) {
        first_of[p] = first;
    }
    __syncthreads();
    if (first) {
        unsigned u = 0;
        for (unsigned q = 0; q < p; q++) {
            u += first_of[q] ? 1 : 0;
        }
        uint64_t members = 0;
        for (unsigned q = p; q < n; q++) {
            members |= id[q] == id[p] ? uint64_t{1} << q : 0;
        }
        groups->expert[u] = id[p];
        groups->members[u] = members;
    }
    if (p == 0) {
        unsigned count = 0;
        for (unsigned q = 0; q < n; q++) {
            count += first_of[q] ? 1 : 0;
        }
        groups->count = count;
    }
}

// rf_router_f32: the logits as matvec_f32_kernel computes them (a wave per row), then the
// last workgroup to finish runs the router. router_waves rows per workgroup spread the
// 1.2 MB of weights over more CUs than matvec_f32_kernel's 8.
constexpr unsigned router_waves = 4;

// Workgroup (bx, by) of the router's `workgroups` x ceil(tokens / RF_BATCH_MAX); true on the
// last of a row to finish, which ran the router for that row's tokens.
inline __device__ bool router_f32_block(const rf_router_f32_args &a, unsigned bx, unsigned by,
                                        unsigned workgroups)
{
    const unsigned row = bx * router_waves + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    // workgroup row y: tokens 8 y .. 8 y + 7, with counter y
    const uint32_t first = by * RF_BATCH_MAX;
    const uint32_t end = min(a.tokens, first + RF_BATCH_MAX);
    uint32_t *counter = a.counter + by;
    if (threadIdx.x < router_waves * wave && row < a.n_expert) {
        for (unsigned t = first; t < end; t++) {
            const float acc = matvec_f32_row(a.weights, a.k, a.x + t * a.x_stride, row, lane);
            if (lane == 0) {
                a.logits[static_cast<size_t>(t) * a.n_expert + row] = acc;
            }
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(counter, 1U) == workgroups - 1;
    }
    __syncthreads();
    if (!last) {
        return false;
    }
    __threadfence();
    for (unsigned t = first; t < end; t++) {
        const size_t e = static_cast<size_t>(t) * a.n_expert;
        const size_t u = static_cast<size_t>(t) * a.n_used;
        route(a.logits + e, a.bias, a.n_expert, a.n_used,
              a.probs != nullptr ? a.probs + e : nullptr, a.ids + u, a.norm + u, a.scale,
              a.scaled + u);
    }
    if (a.groups != nullptr) {
        __syncthreads(); // the ids, written by this workgroup
        group_picks(a.ids, a.tokens * a.n_used, a.groups);
    }
    if (threadIdx.x == 0) {
        *counter = 0; // for the next launch
    }
    return true;
}

} // namespace rf_routing

#endif

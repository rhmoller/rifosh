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

// The row for T inputs (x + t * x_stride) by one wave, each weight loaded once: each token's
// sum in matvec_f32_row's order, so that each gets the bits it gets alone. Lane 0 gets the
// sums.
template <unsigned T>
__device__ void matvec_f32_row_tokens(const float *weights, uint32_t k, const float *x,
                                      size_t x_stride, unsigned row, unsigned lane, float (&sum)[T])
{
    const auto *w = reinterpret_cast<const float4 *>(weights + static_cast<size_t>(row) * k);
    float acc[T] = {};
#pragma unroll 2
    for (unsigned i = lane; i < k / 4; i += wave) {
        const float4 a = w[i];
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 b = reinterpret_cast<const float4 *>(x + t * x_stride)[i];
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        sum[t] = wave_sum(acc[t]);
    }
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
    __shared__ uint64_t firsts;
    static_assert(RF_MOE_MAX_PICKS == 64);
    const unsigned p = threadIdx.x;
    if (p == 0) {
        firsts = 0;
    }
    if (p < n) {
        id[p] = ids[p];
    }
    __syncthreads();
    // the picks with p's expert, as bits; unrolled so that the reads overlap
    uint64_t same = 0;
    if (p < n) {
        const int32_t mine = id[p];
#pragma unroll 16
        for (unsigned q = 0; q < n; q++) {
            same |= id[q] == mine ? uint64_t{1} << q : 0;
        }
    }
    const uint64_t below = (uint64_t{1} << p) - 1; // p < 64 where it is used
    const bool first = p < n && (same & below) == 0;
    if (first) {
        atomicOr(reinterpret_cast<unsigned long long *>(&firsts), uint64_t{1} << p);
    }
    __syncthreads();
    if (first) {
        const auto u = static_cast<unsigned>(__builtin_popcountll(firsts & below));
        groups->expert[u] = id[p];
        groups->members[u] = same; // all at or after p, as p is the first
    }
    if (p == 0) {
        groups->count = static_cast<uint32_t>(__builtin_popcountll(firsts));
    }
}

// rf_router_f32: the logits as matvec_f32_kernel computes them (a wave per row), then the
// last workgroup to finish runs the router. router_waves rows per workgroup spread the
// 1.2 MB of weights over more CUs than matvec_f32_kernel's 8.
constexpr unsigned router_waves = 4;

// Tokens first .. first + T - 1 of an rf_router_f32 call: their logits of `row`.
template <unsigned T>
__device__ void router_logits(const rf_router_f32_args &a, uint32_t first, unsigned row,
                              unsigned lane)
{
    float sum[T];
    matvec_f32_row_tokens<T>(a.weights, a.k, a.x + first * a.x_stride, a.x_stride, row, lane, sum);
    if (lane == 0) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            a.logits[static_cast<size_t>(first + t) * a.n_expert + row] = sum[t];
        }
    }
}

// route()'s rank of expert e among a token's n selections: how many come before it.
inline __device__ unsigned rank_of(const float (&sel)[router_max_experts], unsigned n, unsigned e)
{
    const float mine = sel[e];
    unsigned rank = 0;
#pragma unroll 16 // so that the reads overlap
    for (unsigned j = 0; j < n && j < router_max_experts; j++) {
        rank += sel[j] > mine || (sel[j] == mine && j < e);
    }
    return rank;
}

// route() for `count` (at most max_tokens) tokens from first on at once, by one workgroup of
// router_max_experts threads: each token's arithmetic is route()'s, the tokens' work spread
// over the threads (one after another, the routing was ~3.3 us a token).
template <unsigned max_tokens>
__device__ void route_tokens(const rf_router_f32_args &a, uint32_t first, uint32_t count)
{
    __shared__ float selection[max_tokens][router_max_experts];
    __shared__ float chosen[max_tokens][router_max_used];
    const unsigned n = a.n_expert;
    for (unsigned i = threadIdx.x; i < count * n; i += router_max_experts) {
        const unsigned t = i / n;
        const unsigned e = i - t * n;
        if (t >= max_tokens || e >= router_max_experts) {
            break; // never: the launcher keeps both in bounds (said for the analyzer)
        }
        const size_t at = (first + t) * static_cast<size_t>(n) + e;
        const float p = sigmoid(a.logits[at]);
        selection[t][e] = a.bias != nullptr ? p + a.bias[e] : p;
        if (a.probs != nullptr) {
            a.probs[at] = p;
        }
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < count * n; i += router_max_experts) {
        const unsigned t = i / n;
        const unsigned e = i - t * n;
        if (t >= max_tokens || e >= router_max_experts) {
            break; // as above
        }
        const unsigned rank = rank_of(selection[t % max_tokens], n, e); // (t % : the analyzer)
        if (rank < a.n_used && rank < router_max_used) {
            a.ids[(first + t) * a.n_used + rank] = static_cast<int32_t>(e);
            chosen[t % max_tokens][rank] =
                sigmoid(a.logits[(first + t) * static_cast<size_t>(n) + e]);
        }
    }
    __syncthreads();
    if (threadIdx.x < count && threadIdx.x < max_tokens) {
        const unsigned t = threadIdx.x;
        double total = 0.0; // ggml_sum_rows sums in double
        for (unsigned i = 0; i < a.n_used; i++) {
            total += static_cast<double>(chosen[t][i]);
        }
        const float sum = fmaxf(static_cast<float>(total), 6.103515625e-5f);
        const size_t u = (first + t) * static_cast<size_t>(a.n_used);
        for (unsigned i = 0; i < a.n_used; i++) {
            a.norm[u + i] = chosen[t][i] / sum;
            if (a.scaled != nullptr) {
                a.scaled[u + i] = a.norm[u + i] * a.scale; // as scale_kernel
            }
        }
    }
}

// Workgroup (bx, by) of the router's `workgroups` x ceil(tokens / RF_BATCH_MAX); true on the
// last of a row to finish, which ran the router for that row's tokens. max_tokens bounds the
// tokens a row (RF_BATCH_MAX; 1 keeps a one-token caller's LDS small).
template <unsigned max_tokens>
__device__ bool router_f32_block(const rf_router_f32_args &a, unsigned bx, unsigned by,
                                 unsigned workgroups)
{
    static_assert(max_tokens == 1 || max_tokens == RF_BATCH_MAX);
    const unsigned row = bx * router_waves + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    // workgroup row y: tokens 8 y .. 8 y + 7, with counter y
    const uint32_t first = by * RF_BATCH_MAX;
    const uint32_t end = min(a.tokens, first + max_tokens);
    uint32_t *counter = a.counter + by;
    if (threadIdx.x < router_waves * wave && row < a.n_expert) {
        static_assert(RF_BATCH_MAX == 8);
        switch (max_tokens == 1 ? 1 : end - first) { // a batch's tokens with one read of the row
        case 1: {
            const float acc = matvec_f32_row(a.weights, a.k, a.x + first * a.x_stride, row, lane);
            if (lane == 0) {
                a.logits[static_cast<size_t>(first) * a.n_expert + row] = acc;
            }
            break;
        }
        case 2:
            router_logits<2>(a, first, row, lane);
            break;
        case 3:
            router_logits<3>(a, first, row, lane);
            break;
        case 4:
            router_logits<4>(a, first, row, lane);
            break;
        case 5:
            router_logits<5>(a, first, row, lane);
            break;
        case 6:
            router_logits<6>(a, first, row, lane);
            break;
        case 7:
            router_logits<7>(a, first, row, lane);
            break;
        default:
            router_logits<8>(a, first, row, lane);
            break;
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
    route_tokens<max_tokens>(a, first, end - first);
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

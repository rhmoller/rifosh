// The depth mix (rf_inkling_mix, rf_inkling_mix_norm): llama.cpp's inkling2 graph::mix, with the
// rms_norm after it and, for one token, the short convolution that made its last state.

#include "inkling_common.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

// --- Depth mix -------------------------------------------------------------------------------

// Every value a mix needs fits in registers: at most 8 states, and n <= mix_per_thread *
// threads. So the kernel reads global memory once, all loads in flight together, and then
// does two reductions with every state batched into each. The first version took a global
// pass and a reduction per state for the norm and again for the score: 2-5 states made 4-10
// dependent round trips, ~14 us a call (notes/2026-12-04-mix-kernel.md).
//
// The squares are summed as a pair_sum, not in double. Otherwise rounding is unchanged from
// that version: each thread sums its elements in the same order, and group_sum_each reduces as
// group_sum does.
constexpr unsigned mix_per_thread = 12;
static_assert(mix_per_thread * threads == RF_INKLING_MIX_MAX_N);
static_assert(mix_per_thread == norm_per_thread); // the mix's output goes through norm_registers

// A row held in registers as rms_norm_row holds it (element threadIdx.x + j * threads), stored.
__device__ void store_registers(const float (&v)[norm_per_thread], uint32_t n, float *out)
{
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            out[i] = v[j];
        }
    }
}

// The same row through rms_norm_row's arithmetic (zeros past n), then stored; w holds the
// thread's weights, loaded beforehand (weighted false: no weight).
__device__ void norm_registers(const float (&v)[norm_per_thread], bool weighted,
                               const float (&w)[norm_per_thread], uint32_t n, float eps, float *out,
                               uint16_t *out16)
{
    pair_sum squares[1] = {};
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        squares[0] = add_square(squares[0], v[j]);
    }
    group_sum_each(squares);
    const float scale = 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            const float s = v[j] * scale;
            const float r = weighted ? s * w[j] : s;
            out[i] = r;
            if (out16 != nullptr) {
                out16[i] = half_bits_of(r);
            }
        }
    }
}

// rf_inkling_mix_states.conv for one token: channel i's output as conv_tokens computes it
// (conv_window, then the add with contraction off), y, sum and the history written; v[j] the
// state's value (sum, or y). The loads all first and unconditional (index clamped), as the mix's.
__device__ void conv_state(const rf_inkling_conv_args &c, uint32_t n, float (&v)[mix_per_thread])
{
    float h[mix_per_thread][3];
    float xi[mix_per_thread];
    float4 k[mix_per_thread];
    float base[mix_per_thread];
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const size_t ic = i < n ? i : 0;
        h[j][0] = c.history[ic * 3];
        h[j][1] = c.history[ic * 3 + 1];
        h[j][2] = c.history[ic * 3 + 2];
        xi[j] = c.x[ic];
        k[j] = *reinterpret_cast<const float4 *>(c.weight + ic * 4);
        base[j] = c.sum != nullptr ? c.base[ic] : 0.0f;
    }
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const float kk[4] = {k[j].x, k[j].y, k[j].z, k[j].w};
        const float y = conv_window(h[j][0], h[j][1], h[j][2], xi[j], kk, nullptr, c.inv_scale);
        float out = y;
        if (c.sum != nullptr) {
#pragma clang fp contract(off)
            out = base[j] + y; // as conv_add_channel: the add not fused with the product
        }
        v[j] = i < n ? out : 0.0f;
        if (i < n) {
            c.y[i] = y;
            if (c.sum != nullptr) {
                c.sum[i] = out;
            }
            float *hi = c.history + static_cast<size_t>(i) * 3;
            hi[0] = h[j][1];
            hi[1] = h[j][2];
            hi[2] = xi[j];
        }
    }
}

// The mix's softmax weights: the rms_norm factor of each state (norm) and its weight (score).
template <unsigned S>
__device__ void mix_weights(const float (&x)[S][mix_per_thread], const float (&qv)[mix_per_thread],
                            uint32_t n, float eps, float scale, float (&norm)[S], float (&score)[S])
{
    pair_sum squares[S] = {};
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            squares[s] = add_square(squares[s], x[s][j]);
        }
    }
    group_sum_each(squares);

    // rms_norm of each state, then its dot with the query: (x * norm) * q, as ggml rounds it.
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
        const float mean = divide(squares[s], static_cast<float>(n));
        norm[s] = 1.0f / sqrtf(mean + eps);
        score[s] = 0.0f;
    }
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            score[s] += (x[s][j] * norm[s]) * qv[j];
        }
    }
    group_sum_each(score);

    // ggml_soft_max_ext: scale, subtract the max, exp, divide by the sum. ggml stores the scaled
    // scores before subtracting the max, so they are rounded: HIP's default -ffp-contract=fast
    // would fuse the two into one FMA here (it did, and it moved scores by an ulp).
    float m = -INFINITY;
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
#pragma clang fp contract(off)
        score[s] = score[s] * scale;
        m = fmaxf(m, score[s]);
    }
    pair_sum sum = {}; // ggml sums in double
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
#pragma clang fp contract(off)
        score[s] = expf(score[s] - m);
        sum = add_term(sum, score[s]);
    }
    const float inv = inverse(sum);
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
        score[s] *= inv;
    }
}

// One workgroup per query column, S states.
// With normed, each output column then goes through rms_norm_row's arithmetic with weight
// norm.weight[column], as a separate rf_rms_norm would (the same element-to-thread mapping).
template <unsigned S, bool normed>
__global__ __launch_bounds__(threads) void mix_kernel(rf_inkling_mix_states states,
                                                      const float *query, uint32_t n, float eps,
                                                      float scale, rf_inkling_norm_after norm_after,
                                                      float *out)
{
    const float *q = query + static_cast<size_t>(blockIdx.x) * n;
    // token blockIdx.y: its states at + t * stride, its columns after the previous token's
    const size_t t = blockIdx.y;
    float *o = out + (t * gridDim.x + blockIdx.x) * n;
    const size_t at = t * states.stride;

    // Every load up front and unconditional (index clamped, then the value selected): loads
    // under `in ? ... : 0` became branches, each reloading its state pointer from the
    // arguments and waiting for it, ~1.8 us a state (notes/2026-12-04-mix-kernel.md).
    const float *st[S];
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
        st[s] = states.state[s] + at;
    }
    const float *w = normed ? norm_after.weight[blockIdx.x] : nullptr;
    float x[S][mix_per_thread];
    float qv[mix_per_thread];
    float wv[mix_per_thread];
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool in = i < n;
        const unsigned ic = in ? i : 0;
        const float qi = q[ic];
        qv[j] = in ? qi : 0.0f;
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            const float v = st[s][ic];
            x[s][j] = in ? v : 0.0f;
        }
        wv[j] = w != nullptr ? w[ic] : 1.0f;
    }
    if (states.conv.weight != nullptr) { // the last state from its convolution
        conv_state(states.conv, n, x[S - 1]);
    }
    float norm[S];
    float score[S];
    mix_weights<S>(x, qv, n, eps, scale, norm, score);

    float mixed[mix_per_thread];
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
        float acc = 0.0f;
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            acc += (x[s][j] * norm[s]) * score[s];
        }
        mixed[j] = threadIdx.x + j * threads < n ? acc : 0.0f;
    }
    if constexpr (normed) {
        // the f16 copy: each column's tokens together, n apart
        uint16_t *o16 =
            norm_after.out16 != nullptr
                ? norm_after.out16 + (blockIdx.x * static_cast<size_t>(gridDim.y) + t) * n
                : nullptr;
        norm_registers(mixed, w != nullptr, wv, n, norm_after.eps, o, o16);
    } else {
        store_registers(mixed, n, o);
    }
}

} // namespace

namespace
{

template <unsigned S, bool normed>
void mix_launch(const rf_inkling_mix_states &states, const float *query, uint32_t n_queries,
                uint32_t n, float eps, float scale, const rf_inkling_norm_after &norm, float *out,
                hipStream_t stream)
{
    const dim3 grid(n_queries, states.tokens > 0 ? states.tokens : 1);
    mix_kernel<S, normed><<<grid, threads, 0, stream>>>(states, query, n, eps, scale, norm, out);
}

template <bool normed>
hipError_t launch_mix(const rf_inkling_mix_states &states, const float *query, uint32_t n_queries,
                      uint32_t n, float eps, float scale, const rf_inkling_norm_after &norm,
                      float *out, hipStream_t stream)
{
    const rf_inkling_conv_args &c = states.conv;
    if (states.count == 0 || states.count > RF_INKLING_MIX_MAX_STATES ||
        n > mix_per_thread * threads || (normed && n_queries > RF_INKLING_MIX_MAX_COLUMNS) ||
        states.tokens > RF_TOKENS_MAX || (states.tokens > 1 && states.stride < n) ||
        (c.weight != nullptr &&
         (states.tokens > 1 || n_queries != 1 || c.channels != n || c.tokens > 1 ||
          c.taps != nullptr || c.backup != nullptr || c.picked != nullptr || c.x == nullptr ||
          c.y == nullptr || c.history == nullptr || (c.sum != nullptr && c.base == nullptr) ||
          !aligned16(c.weight)))) {
        return hipErrorInvalidValue;
    }
    if (n_queries == 0 || n == 0) {
        return hipSuccess;
    }
    static_assert(RF_INKLING_MIX_MAX_STATES == 8);
    switch (states.count) {
    case 1:
        mix_launch<1, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 2:
        mix_launch<2, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 3:
        mix_launch<3, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 4:
        mix_launch<4, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 5:
        mix_launch<5, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 6:
        mix_launch<6, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    case 7:
        mix_launch<7, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    default:
        mix_launch<8, normed>(states, query, n_queries, n, eps, scale, norm, out, stream);
        break;
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_inkling_mix(rf_inkling_mix_states states, const float *query,
                                     uint32_t n_queries, uint32_t n, float eps, float scale,
                                     float *out, hipStream_t stream)
{
    return launch_mix<false>(states, query, n_queries, n, eps, scale, rf_inkling_norm_after{}, out,
                             stream);
}

extern "C" hipError_t rf_inkling_mix_norm(rf_inkling_mix_states states, const float *query,
                                          uint32_t n_queries, uint32_t n, float eps, float scale,
                                          const rf_inkling_norm_after *norm, float *out,
                                          hipStream_t stream)
{
    return launch_mix<true>(states, query, n_queries, n, eps, scale, *norm, out, stream);
}

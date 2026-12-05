// The small kernels of a layer visit (rf_ops.h). Written for correctness and for llama.cpp's
// rounding order first; most move little data. The Q6_K and F32 matvecs read real weights
// (the output projection, the router, the loop controllers) and will want tuning later.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include "f32_rounded.h"
#include "phase_wait.h"
#include "rf_ops.h"
#include "rf_tier.h"
#include "router.h"
#include "weighted_sum.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

#ifndef CONTROL_DOWN_ROWS
#define CONTROL_DOWN_ROWS 4
#endif
#ifndef CONTROL_UP_STEPS
#define CONTROL_UP_STEPS 2
#endif

constexpr unsigned wave = 32;
constexpr unsigned threads = 256;
constexpr unsigned waves_per_group = threads / wave;

using rf_routing::matvec_f32_row;
using rf_routing::sigmoid;
using rf_routing::wave_sum;

__device__ double wave_sum(double v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

__device__ float wave_max(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave)));
    }
    return v;
}

// A float sum carried as hi + lo, with lo holding what hi's rounding dropped (Knuth's TwoSum):
// ~48 significant bits at float speed. ggml sums squares in double; gfx1151's double rate made
// that the larger part of a depth mix's time. Rounded to float at the end, a pair sum and a
// double sum of the same float terms agree except in near-ties (none seen in tests).
struct pair_sum { // zero with {}; no member initializers, so that it can live in LDS
    float hi;
    float lo;
};

// The TwoSum steps must round as written: no FMA contraction, no reassociation.
__device__ pair_sum operator+(pair_sum a, pair_sum b)
{
#pragma clang fp contract(off)
    const float s = a.hi + b.hi;
    const float bb = s - a.hi;
    const float e = ((a.hi - (s - bb)) + (b.hi - bb)) + (a.lo + b.lo);
    const float hi = s + e; // renormalize, so that |lo| stays below an ulp of hi
    return {hi, e - (hi - s)};
}

__device__ pair_sum add_term(pair_sum acc, float p)
{
#pragma clang fp contract(off)
    const float s = acc.hi + p;
    const float bb = s - acc.hi;
    return {s, acc.lo + ((acc.hi - (s - bb)) + (p - bb))};
}

// Adds x * x, rounded to float first as ggml does, to the sum.
__device__ pair_sum add_square(pair_sum acc, float x)
{
#pragma clang fp contract(off)
    const float p = x * x;
    return add_term(acc, p);
}

// (hi + lo) / d rounded to float: the remainder of hi / d, computed exactly by the FMA, plus
// lo, corrects the quotient. The same as rounding the double quotient, but near ties.
__device__ float divide(pair_sum v, float d)
{
    const float q = v.hi / d;
    const float r = fmaf(-q, d, v.hi) + v.lo;
    return q + r / d;
}

// 1 / (hi + lo) rounded to float: one Newton step from 1 / hi, with lo in the residual.
__device__ float inverse(pair_sum v)
{
    const float r = 1.0f / v.hi;
    const float e = fmaf(-v.hi, r, 1.0f) - v.lo * r;
    return fmaf(r, e, r);
}

// Sum over a workgroup of `threads` threads; every thread gets the result.
template <typename T> __device__ T group_sum(T v)
{
    __shared__ T partial[waves_per_group];
    v = wave_sum(v);
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;
    }
    __syncthreads();
    T total = 0;
    for (unsigned i = 0; i < waves_per_group; i++) {
        total += partial[i];
    }
    __syncthreads();
    return total;
}

// wave_sum of S values side by side: each value summed in the same order, but the S
// shuffles of a step go out together (one value after another, each step waited on its
// shuffle: ~0.6 us a value in the mix, notes/2026-12-04-mix-kernel.md).
template <unsigned S> __device__ void wave_sum_each(pair_sum (&v)[S])
{
#pragma unroll
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        pair_sum other[S];
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            other[s] = {__shfl_xor(v[s].hi, static_cast<int>(offset), static_cast<int>(wave)),
                        __shfl_xor(v[s].lo, static_cast<int>(offset), static_cast<int>(wave))};
        }
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            v[s] = v[s] + other[s];
        }
    }
}

template <unsigned S> __device__ void wave_sum_each(float (&v)[S])
{
#pragma unroll
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        float other[S];
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            other[s] = __shfl_xor(v[s], static_cast<int>(offset), static_cast<int>(wave));
        }
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            v[s] = v[s] + other[s];
        }
    }
}

// group_sum for S values at once: one pair of barriers instead of S.
template <unsigned S, typename T> __device__ void group_sum_each(T (&v)[S])
{
    __shared__ T partial[waves_per_group][S];
    wave_sum_each(v);
    if (threadIdx.x % wave == 0) {
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            partial[threadIdx.x / wave][s] = v[s];
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
        T total{};
        for (unsigned w = 0; w < waves_per_group; w++) {
            total = total + partial[w][s];
        }
        v[s] = total;
    }
    __syncthreads();
}

__device__ float half_bits_to_float(uint16_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

__device__ uint16_t float_to_half_bits(float x)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
}

unsigned groups_for(size_t n, unsigned per_group)
{
    return static_cast<unsigned>((n + per_group - 1) / per_group);
}

bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// --- RMS norm --------------------------------------------------------------------------------

// The 1 / sqrt(mean(x^2) + eps) of one row, as ggml_rms_norm computes it: float squares summed
// in double, the mean rounded to float.
// The values of a row live in registers: n <= norm_per_thread * threads (RF_NORM_MAX_N). Each
// row is read once, its squares summed as a pair_sum (ggml sums them in double), and reduced
// once. The first version read the row twice, around an f64 reduction: 4.7 us a call
// (notes/2026-12-04-rms-norm-kernel.md).
constexpr unsigned norm_per_thread = 12;
static_assert(norm_per_thread * threads == RF_NORM_MAX_N);

// x as f16 bits, rounded from x's f32 value (as rf_to_f16 rounds what was stored): the
// compiler fused a product into the conversion, one rounding instead of two (f32_rounded.h).
__device__ uint16_t half_bits_of(float x)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(rf_round::f32_rounded(x)));
}

// rms_norm of one row by a whole workgroup (rms_norm_kernel, and the per-head V norm of
// attention_prep_kernel). out may be row.
template <bool weighted>
__device__ void rms_norm_row(const float *row, const float *weight, uint32_t n, float eps,
                             float *out, uint16_t *out16 = nullptr)
{
    float v[norm_per_thread];
    float w[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool in = i < n;
        v[j] = in ? row[i] : 0.0f;
        w[j] = weighted && in ? weight[i] : 1.0f;
    }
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

template <bool weighted>
__global__ __launch_bounds__(threads) void rms_norm_kernel(const float *x, const float *weight,
                                                           uint32_t n, float eps, float *y,
                                                           uint16_t *y16)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    rms_norm_row<weighted>(x + at, weight, n, eps, y + at, y16 != nullptr ? y16 + at : nullptr);
}

// --- Dense matvecs ---------------------------------------------------------------------------

// One wave per row.
__global__ __launch_bounds__(threads) void matvec_f32_kernel(const float *weights, uint32_t rows,
                                                             uint32_t k, const float *x, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const float acc = matvec_f32_row(weights, k, x, row, lane);
    if (lane == 0) {
        y[row] = acc;
    }
}

constexpr unsigned q6_k_block_bytes = 210;

// One wave per row; lane l takes, in each block, weights 128n + l + 32i for n = 0, 1 and
// i = 0..3: the four values one ql/qh byte pair encodes in each half (rf_quant.h). With T
// tokens, each weight is decoded once and applied to every token, in the same order.
//
// With T > 1 the input reads bound the kernel, as in segments_q4_k (moe_q4_k.hip): a lane
// reads 4 bytes of input per weight per token. 200058 rows (the output): 231 GB/s at T = 1,
// 156 at 5, 113 at 8. So a wave computes R rows (waves_per_group apart, so a workgroup's
// waves still read consecutive rows), each lane with the same weights of each row as alone,
// from one read of the input: the same bits (notes/2026-12-04-batch-segments.md).
// From T = 5 on the workgroup stages each block's inputs in LDS (q6_k_staged): 7 tokens' inputs
// (63 KB) do not stay in a CU's vector cache while its waves are at different blocks (a
// guess). It loses at T = 2 (227 -> 189 GB/s) and is even at 3 and 4.
// Rows per wave by T, the best on the output (200058 rows), GB/s at T = 2..8:
// unstaged, R = 1 227 207 177 157 140 124 113; R = 2 216 214 213 180 164 158 139;
// staged from 5, R = 2: 204 176 166 152; R = 3: 206 190 189 174; R = 4: 209 199 187 181;
// R = 5: 185 177 164 160 (notes/2026-12-04-batch-segments.md).
constexpr unsigned q6_k_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 1, 1, 2, 2, 4, 4, 3, 4};
template <unsigned T> constexpr unsigned q6_k_rows = q6_k_rows_by_tokens[T];
template <unsigned T> constexpr bool q6_k_staged = T >= 5;
static_assert(threads == 256); // matvec_q6_k_kernel copies a block's inputs a thread each

// The lane's four quants of half n of a Q6_K block (l + 32 i, i = 0..3, of its 128 weights);
// returns the half's 8 scales.
// Q6_K weights as global memory: with LDS in the kernel (the staged inputs), plain pointers to
// them became flat loads, which also wait on the LDS counter.
using q6_k_global = const __attribute__((address_space(1))) uint8_t;
using q6_k_scales = const __attribute__((address_space(1))) int8_t;

// Only a C-style cast converts to an address space (static_cast and reinterpret_cast refuse).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
__device__ q6_k_global *q6_k_weights(const uint8_t *p)
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast,google-readability-casting): see above
    return (q6_k_global *)p;
}
#pragma clang diagnostic pop

__device__ q6_k_scales *q6_k_half(q6_k_global *block, unsigned n, unsigned l, int (&q)[4])
{
    q6_k_global *low = block + size_t{64} * n;
    const unsigned h = block[128 + 32 * n + l];
    const unsigned lo0 = low[l];
    const unsigned lo1 = low[l + 32];
    q[0] = static_cast<int>((lo0 & 15U) | (h & 3U) << 4) - 32;
    q[1] = static_cast<int>((lo1 & 15U) | ((h >> 2) & 3U) << 4) - 32;
    q[2] = static_cast<int>((lo0 >> 4) | ((h >> 4) & 3U) << 4) - 32;
    q[3] = static_cast<int>((lo1 >> 4) | (h >> 6) << 4) - 32;
    return reinterpret_cast<q6_k_scales *>(block + 192 + size_t{8} * n);
}

// Half n of a block of R rows (scale d[r], quants q[r], scales sc[r]) applied to T tokens'
// inputs (in: the block's first input of token 0).
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots(const float (&d)[R], const int (&q)[R][4],
                               q6_k_scales *const (&sc)[R], const float *in, size_t x_stride,
                               unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float *xs = in + t * x_stride + static_cast<size_t>(128 * n + l);
        const float x0 = xs[0];
        const float x1 = xs[32];
        const float x2 = xs[64];
        const float x3 = xs[96];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x0;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x1;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x2;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x3;
        }
    }
}

// Half n of a block of R rows applied to T tokens, the inputs from LDS: xs[t][n][l] holds
// lane l's four inputs of half n (l + 32 i, i = 0..3) of token t. q6_k_half_dots' arithmetic.
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots_staged(const float (&d)[R], const int (&q)[R][4],
                                      q6_k_scales *const (&sc)[R], const float4 (*xs)[2][wave],
                                      unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float4 x = xs[t][n][l];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x.x;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x.y;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x.z;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x.w;
        }
    }
}

// The wave's R rows' blocks: rows first, first + waves_per_group, ...; a row past the end
// reads row 0 (and writes nothing).
template <unsigned R>
__device__ void q6_k_rows_start(const uint8_t *weights, unsigned first, uint32_t rows,
                                uint32_t blocks, q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const unsigned row = first + r * waves_per_group < rows ? first + r * waves_per_group : 0;
        block[r] = q6_k_weights(weights) + static_cast<size_t>(row) * blocks * q6_k_block_bytes;
    }
}

// The rows' next blocks.
template <unsigned R> __device__ void q6_k_next(q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        block[r] += q6_k_block_bytes;
    }
}

// The blocks' scales d.
template <unsigned R> __device__ void q6_k_scales_d(q6_k_global *const (&block)[R], float (&d)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const auto d_bits =
            static_cast<uint16_t>(block[r][208] | static_cast<unsigned>(block[r][209]) << 8);
        d[r] = half_bits_to_float(d_bits);
    }
}

// With staged, the workgroup first copies each block's T x 256 inputs to LDS (one read for
// its 8 waves' rows instead of one per wave), in the order a lane reads them.
template <unsigned T, bool staged>
__global__ __launch_bounds__(threads) void matvec_q6_k_kernel(const uint8_t *weights, uint32_t rows,
                                                              uint32_t blocks, const float *x,
                                                              size_t x_stride, float *y,
                                                              size_t y_stride)
{
    constexpr unsigned wave_rows = q6_k_rows<T>;
    __shared__ float4 xs[staged ? T : 1][2][wave];
    const unsigned first = blockIdx.x * waves_per_group * wave_rows + threadIdx.x / wave;
    const unsigned l = threadIdx.x % wave;
    if (!staged && first >= rows) {
        return;
    }
    q6_k_global *block[wave_rows];
    q6_k_rows_start<wave_rows>(weights, first, rows, blocks, block);
    const float *in = x;
    float acc[wave_rows][T] = {};
    // thread i copies input i of each token's block: half i / 128, lane i % 32, part i % 128 / 32
    const unsigned copy_n = threadIdx.x / 128;
    const unsigned copy_l = threadIdx.x % wave;
    const unsigned copy_i = threadIdx.x % 128 / wave;
    for (uint32_t b = 0; b < blocks; b++) {
        if constexpr (staged) {
            __syncthreads(); // the previous block's inputs read
#pragma unroll
            for (unsigned t = 0; t < T; t++) {
                reinterpret_cast<float *>(&xs[t][copy_n][copy_l])[copy_i] =
                    in[t * x_stride + threadIdx.x];
            }
            __syncthreads();
        }
        float d[wave_rows];
        q6_k_scales_d<wave_rows>(block, d);
#pragma unroll
        for (unsigned n = 0; n < 2; n++) {
            int q[wave_rows][4];
            q6_k_scales *sc[wave_rows];
#pragma unroll
            for (unsigned r = 0; r < wave_rows; r++) {
                sc[r] = q6_k_half(block[r], n, l, q[r]);
            }
            if constexpr (staged) {
                q6_k_half_dots_staged<T, wave_rows>(d, q, sc, xs, n, l, acc);
            } else {
                q6_k_half_dots<T, wave_rows>(d, q, sc, in, x_stride, n, l, acc);
            }
        }
        q6_k_next<wave_rows>(block);
        in += 256;
    }
#pragma unroll
    for (unsigned r = 0; r < wave_rows; r++) {
        const unsigned row = first + r * waves_per_group;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (l == 0 && row < rows) {
                y[t * y_stride + row] = sum;
            }
        }
    }
}

// --- Input rounding --------------------------------------------------------------------------

// One thread per Q8_K block of 256 (rf_quant.c round_q8_k).
__global__ void round_q8_k_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 256;
    float *o = out + static_cast<size_t>(b) * 256;
    float amax = 0.0f;
    float max = 0.0f;
    for (unsigned j = 0; j < 256; j++) {
        if (fabsf(in[j]) > amax) {
            amax = fabsf(in[j]);
            max = in[j];
        }
    }
    if (amax == 0.0f) {
        for (unsigned j = 0; j < 256; j++) {
            o[j] = 0.0f;
        }
        return;
    }
    const float iscale = -127.0f / max;
    const float scale = 1.0f / iscale;
    for (unsigned j = 0; j < 256; j++) {
        o[j] = scale * fminf(127.0f, rintf(iscale * in[j]));
    }
}

// One thread per Q8_0 block of 32, as x86 AVX computes it (rf_quant.c round_q8_0).
__global__ void round_q8_0_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 32;
    float *o = out + static_cast<size_t>(b) * 32;
    float amax = 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        amax = fmaxf(amax, fabsf(in[j]));
    }
    const float scale = half_bits_to_float(float_to_half_bits(amax / 127.0f));
    const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        o[j] = scale * rintf(in[j] * inverse);
    }
}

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
static_assert(mix_per_thread * threads == RF_MIX_MAX_N);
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

__device__ float conv_window(float h0, float h1, float h2, float cur, const float *k,
                             const float *tp, float inv_scale);

// rf_mix_states.conv for one token: channel i's output as conv_tokens computes it (conv_window,
// then the add with contraction off), y, sum and the history written; v[j] the state's value
// (sum, or y). The loads all first and unconditional (index clamped), as the mix's.
__device__ void conv_state(const rf_conv_args &c, uint32_t n, float (&v)[mix_per_thread])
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
__global__ __launch_bounds__(threads) void mix_kernel(rf_mix_states states, const float *query,
                                                      uint32_t n, float eps, float scale,
                                                      rf_norm_after norm_after, float *out)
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

// --- Loop controller -------------------------------------------------------------------------

// graph::control in two kernels, where it took six launches (two norms, three matvecs, the
// update): ~2.5 us of launch latency each (notes/2026-12-04-launch-fusion.md).
//
// Down: low = W_down [rms_norm(cur); rms_norm(message)], W_down rank x 2n. Every workgroup
// normalizes both inputs itself (18 KB from L2) and then takes control_down_rows rows.
constexpr unsigned control_down_rows = CONTROL_DOWN_ROWS;
constexpr unsigned control_quads = norm_per_thread / 4; // float4s per thread and input

// Thread t holds float4 number t + j * threads of each input (n a multiple of 4); returns
// the squares of each input summed over the thread's elements.
__device__ void control_inputs(const float *cur, const float *message, unsigned quads,
                               float4 (&x)[2][control_quads], pair_sum (&squares)[2])
{
#pragma unroll
    for (unsigned j = 0; j < control_quads; j++) {
        const unsigned q = threadIdx.x + j * threads;
        const bool in = q < quads;
        x[0][j] = in ? reinterpret_cast<const float4 *>(cur)[q] : float4{};
        x[1][j] = in ? reinterpret_cast<const float4 *>(message)[q] : float4{};
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            squares[h] = add_square(squares[h], x[h][j].x);
            squares[h] = add_square(squares[h], x[h][j].y);
            squares[h] = add_square(squares[h], x[h][j].z);
            squares[h] = add_square(squares[h], x[h][j].w);
        }
    }
}

// The thread's float4s of rows first.. of the down projection (zeros past rank).
__device__ void control_rows(const float *w, unsigned first, uint32_t rank, uint32_t n,
                             float4 (&wv)[control_down_rows][2][control_quads])
{
    const unsigned quads = n / 4;
#pragma unroll
    for (unsigned r = 0; r < control_down_rows; r++) {
        const bool row_in = first + r < rank;
        const auto *row =
            reinterpret_cast<const float4 *>(w + static_cast<size_t>(first + r) * 2 * n);
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
#pragma unroll
            for (unsigned j = 0; j < control_quads; j++) {
                const unsigned q = threadIdx.x + j * threads;
                wv[r][h][j] = row_in && q < quads ? row[h * quads + q] : float4{};
            }
        }
    }
}

// Both inputs times their rms_norm factor, rounded as rms_norm rounds them.
__device__ void control_normalize(float4 (&x)[2][control_quads], const pair_sum (&squares)[2],
                                  uint32_t n, float eps)
{
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const float scale = 1.0f / sqrtf(divide(squares[h], static_cast<float>(n)) + eps);
#pragma unroll
        for (unsigned j = 0; j < control_quads; j++) {
            x[h][j].x = x[h][j].x * scale;
            x[h][j].y = x[h][j].y * scale;
            x[h][j].z = x[h][j].z * scale;
            x[h][j].w = x[h][j].w * scale;
        }
    }
}

// Token t of the down projection, with the workgroup's rows already in wv.
__device__ void control_down_token(const rf_loop_controller_args &a, unsigned t, unsigned first,
                                   const float4 (&wv)[control_down_rows][2][control_quads])
{
    float4 x[2][control_quads];
    pair_sum squares[2] = {};
    control_inputs(a.cur + t * a.cur_stride, a.message + t * a.message_stride, a.n / 4, x, squares);
    group_sum_each(squares);
    control_normalize(x, squares, a.n, a.eps);
    float dot[control_down_rows] = {};
#pragma unroll
    for (unsigned r = 0; r < control_down_rows; r++) {
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
#pragma unroll
            for (unsigned j = 0; j < control_quads; j++) {
                dot[r] += wv[r][h][j].x * x[h][j].x + wv[r][h][j].y * x[h][j].y +
                          wv[r][h][j].z * x[h][j].z + wv[r][h][j].w * x[h][j].w;
            }
        }
    }
    group_sum_each(dot);
    if (threadIdx.x == 0) {
#pragma unroll
        for (unsigned r = 0; r < control_down_rows; r++) {
            if (first + r < a.rank) {
                a.low[static_cast<size_t>(t) * a.rank + first + r] = dot[r];
            }
        }
    }
}

// Workgroup (bx, by) takes rows control_down_rows bx.. and tokens per_row by .. per_row
// (by + 1) - 1, reading its rows once for them. A batch of up to RF_BATCH_MAX tokens takes one
// token a row, the rows of the other tokens' workgroups coming from the cache: 16 workgroups
// walking 8 tokens took 27.9 us at T = 8, 16 x 8 one token each 13.1. Prefill keeps 8 a row
// (one a row: 1356 -> 1336 tok/s at 2048 tokens).
__device__ void control_down_body(const rf_loop_controller_args &a, unsigned bx, unsigned by,
                                  unsigned per_row)
{
    const unsigned first = bx * control_down_rows;
    float4 wv[control_down_rows][2][control_quads];
    control_rows(a.down, first, a.rank, a.n, wv);
    const unsigned end = min(a.tokens, (by + 1) * per_row);
    for (unsigned t = by * per_row; t < end; t++) {
        control_down_token(a, t, first, wv);
    }
}

__global__ __launch_bounds__(threads) void control_down_kernel(rf_loop_controller_args a,
                                                               unsigned per_row)
{
    control_down_body(a, blockIdx.x, blockIdx.y, per_row);
}

// Up and update: gain = W_gain low and forget = W_forget low (n x 64 each), then
//   out = (cur - tanh(forget) * cur) + tanh(gain) * message
// with every product and sum rounded, as ggml's separate ops round them. A half-wave takes a
// channel: its 16 lanes read one float4 of each 64-float row. Each thread does
// control_up_steps channels' worth. Every load, of every token, is issued before the first
// product: a token at a time, each token's loads waited on the last token's.
constexpr unsigned control_rank = 64;
constexpr unsigned control_up_steps = CONTROL_UP_STEPS;
constexpr unsigned control_up_channels = threads / 16 * control_up_steps; // per workgroup

// Tokens t0 .. t0 + count - 1 (zeros past count): in lane 0, cur and message at the thread's
// channels.
template <unsigned T>
__device__ void control_up_inputs(const rf_loop_controller_args &a, unsigned t0, unsigned count,
                                  unsigned lane, const unsigned (&channel)[control_up_steps],
                                  float (&c)[T][control_up_steps], float (&m)[T][control_up_steps])
{
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const size_t token = t0 + t;
#pragma unroll
        for (unsigned u = 0; u < control_up_steps; u++) {
            const bool in = t < count && lane == 0 && channel[u] < a.n;
            c[t][u] = in ? a.cur[token * a.cur_stride + channel[u]] : 0.0f;
            m[t][u] = in ? a.message[token * a.message_stride + channel[u]] : 0.0f;
        }
    }
}

// Workgroup (bx, by): channels control_up_channels bx.., tokens RF_BATCH_MAX by.. (T: their
// count, or more). ready() is called after the weights and inputs are loaded and before low
// is read: the fused kernel waits there for the down projection.
template <unsigned T, typename Ready>
__device__ void control_up_body(const rf_loop_controller_args &a, unsigned bx, unsigned by,
                                Ready ready)
{
    const unsigned lane = threadIdx.x % 16;
    const unsigned half_wave = threadIdx.x / 16;
    const unsigned t0 = by * RF_BATCH_MAX;
    const unsigned count = min(a.tokens - t0, T);
    float4 g[control_up_steps];
    float4 f[control_up_steps];
    unsigned channel[control_up_steps];
#pragma unroll
    for (unsigned u = 0; u < control_up_steps; u++) {
        channel[u] = bx * control_up_channels + u * (threads / 16) + half_wave;
        const bool in = channel[u] < a.n;
        const size_t at = static_cast<size_t>(channel[u]) * (control_rank / 4) + lane;
        g[u] = in ? reinterpret_cast<const float4 *>(a.gain)[at] : float4{};
        f[u] = in ? reinterpret_cast<const float4 *>(a.forget)[at] : float4{};
    }
    float c[T][control_up_steps];
    float m[T][control_up_steps];
    control_up_inputs<T>(a, t0, count, lane, channel, c, m);
    ready();
    float4 l[T];
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        l[t] = t < count ? reinterpret_cast<const float4 *>(a.low + static_cast<size_t>(t0 + t) *
                                                                        a.rank)[lane]
                         : float4{};
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        float *out = a.out + static_cast<size_t>(t0 + t) * a.n;
#pragma unroll
        for (unsigned u = 0; u < control_up_steps; u++) {
            float dg = g[u].x * l[t].x + g[u].y * l[t].y + g[u].z * l[t].z + g[u].w * l[t].w;
            float df = f[u].x * l[t].x + f[u].y * l[t].y + f[u].z * l[t].z + f[u].w * l[t].w;
            for (int offset = 8; offset > 0; offset /= 2) {
                dg += __shfl_xor(dg, offset, 16);
                df += __shfl_xor(df, offset, 16);
            }
            if (t < count && lane == 0 && channel[u] < a.n) {
#pragma clang fp contract(off)
                const float kept = c[t][u] - tanhf(df) * c[t][u];
                const float added = tanhf(dg) * m[t][u];
                out[channel[u]] = kept + added;
            }
        }
    }
}

struct control_no_wait {
    __device__ void operator()() const
    {
    }
};

template <unsigned T>
__global__ __launch_bounds__(threads) void control_up_kernel(rf_loop_controller_args a)
{
    control_up_body<T>(a, blockIdx.x, blockIdx.y, control_no_wait{});
}

// Both in one launch, for up to RF_BATCH_MAX tokens: workgroups 0 .. down_x * tokens - 1 are
// the down projection's (one token a row), then up's, which load their weights and inputs
// while down runs and then wait for every down workgroup, then, with a norm after
// (a.norm_weight), one a token that waits for every up workgroup and normalizes its row as
// rms_norm_kernel does. Counters (rf_wait, one 128-byte line each): done, finished and normed,
// which each workgroup of the down, up and norm phase adds 1 to; the last workgroup of the last
// phase sets them back to 0. Same bits as the separate kernels.
constexpr unsigned control_line = 32;
static_assert(3 * control_line <= RF_CONTROL_COUNTERS);

template <unsigned T>
__device__ void control_fused_body(const rf_loop_controller_args &a, unsigned block,
                                   unsigned down_x, unsigned up_groups)
{
    uint32_t *done = a.counters;
    uint32_t *finished = a.counters + control_line;
    uint32_t *normed = a.counters + size_t{2} * control_line;
    const unsigned down_groups = down_x * a.tokens;
    const bool norm_after = a.norm_weight != nullptr;
    if (block < down_groups) {
        control_down_body(a, block % down_x, block / down_x, 1);
        (void)rf_wait::arrive(*done);
        return;
    }
    const unsigned b = block - down_groups;
    if (b < up_groups) {
        control_up_body<T>(a, b, 0, [&] { rf_wait::wait_for(done, down_groups); });
        if (rf_wait::arrive(*finished) == up_groups - 1 && !norm_after && threadIdx.x == 0) {
            // every up workgroup is past its wait
            *done = 0;
            *finished = 0;
        }
        return;
    }
    const size_t t = b - up_groups;
    if (!norm_after) {
        return; // (no norm workgroups are launched without one)
    }
    rf_wait::wait_for(finished, up_groups);
    rms_norm_row<true>(a.out + t * a.n, a.norm_weight, a.n, a.norm_eps, a.normed + t * a.n,
                       a.normed16 != nullptr ? a.normed16 + t * a.n : nullptr);
    if (rf_wait::arrive(*normed) == a.tokens - 1 && threadIdx.x == 0) {
        // every workgroup is past its wait
        *done = 0;
        *finished = 0;
        *normed = 0;
    }
}

template <unsigned T>
__global__ __launch_bounds__(threads) void control_fused_kernel(rf_loop_controller_args a,
                                                                unsigned down_x, unsigned up_groups)
{
    control_fused_body<T>(a, blockIdx.x, down_x, up_groups);
}

// rf_loop_controllers: up to RF_CONTROLLERS_MAX controllers of the same shape in one launch,
// each on its own counters. Every controller's down workgroups come first, then the up ones,
// then the norms, so that the workgroups each phase waits for are dispatched before it.
struct control_set {
    rf_loop_controller_args a[RF_CONTROLLERS_MAX];
};

template <unsigned T>
__global__ __launch_bounds__(threads) void control_set_kernel(control_set s, unsigned count,
                                                              unsigned down_x, unsigned up_groups,
                                                              unsigned norm_groups)
{
    const unsigned down_groups = down_x * s.a[0].tokens;
    unsigned b = blockIdx.x;
    unsigned c = 0;
    unsigned block = 0;
    if (b < count * down_groups) {
        c = b / down_groups;
        block = b % down_groups;
    } else if (b - count * down_groups < count * up_groups) {
        b -= count * down_groups;
        c = b / up_groups;
        block = down_groups + b % up_groups;
    } else {
        b -= count * (down_groups + up_groups);
        c = b / norm_groups;
        block = down_groups + up_groups + b % norm_groups;
    }
    // constant indices: a variable one into the argument would put it all in scratch
    static_assert(RF_CONTROLLERS_MAX == 3);
    switch (c) {
    case 0:
        control_fused_body<T>(s.a[0], block, down_x, up_groups);
        break;
    case 1:
        control_fused_body<T>(s.a[1], block, down_x, up_groups);
        break;
    default:
        control_fused_body<T>(s.a[2], block, down_x, up_groups);
        break;
    }
}

// --- Elementwise -----------------------------------------------------------------------------

__global__ void mul_sigmoid_kernel(const float *a, const float *gate, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * sigmoid(gate[i]);
    }
}

__global__ void add_kernel(const float *a, const float *b, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void scale_kernel(const float *x, uint32_t n, float s, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * s;
    }
}

__global__ void softcap_kernel(float *x, uint32_t n, float inv_cap, float cap)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = tanhf(x[i] * inv_cap) * cap;
    }
}

// --- Clip ------------------------------------------------------------------------------------

// One wave per head.
// graph::clip of one row of dim floats by one wave (lane 0..31), in place.
__device__ void clip_row(float *row, const float *s, uint32_t dim, unsigned lane, float threshold,
                         float tau)
{
    double sum = 0.0;
    for (unsigned i = lane; i < dim; i += wave) {
        const float v = s != nullptr ? row[i] * s[i] : row[i];
        row[i] = v;
        sum += static_cast<double>(v * v);
    }
    sum = wave_sum(sum);
    // ggml_l2_norm: x * (1 / max(sqrt(sum), eps)), the root taken in float.
    const float inv = 1.0f / fmaxf(sqrtf(static_cast<float>(sum)), threshold);
    for (unsigned i = lane; i < dim; i += wave) {
        float v = row[i] * inv * threshold;
        if (tau != 1.0f) {
            v *= tau;
        }
        row[i] = v;
    }
}

__global__ __launch_bounds__(threads) void clip_kernel(float *x, const float *scale, uint32_t heads,
                                                       uint32_t dim, float threshold, float tau)
{
    const unsigned head = blockIdx.x * waves_per_group + threadIdx.x / wave;
    if (head >= heads) {
        return;
    }
    clip_row(x + static_cast<size_t>(head) * dim,
             scale != nullptr ? scale + static_cast<size_t>(head) * dim : nullptr, dim,
             threadIdx.x % wave, threshold, tau);
}

// --- Short convolution -----------------------------------------------------------------------

// Channel c of graph::convolve (rf_short_conv) over `tokens` tokens, token t's input at
// x[t * stride + c] and output at y[t * stride + c] (x and y may alias); token t's taps at
// taps + t * taps_stride. The history moves on by all the tokens; with backup, its old
// values and the inputs go to backup + c * RF_CONV_BACKUP (rf_conv_rollback).
__device__ void conv_tokens(const float *x, size_t stride, const float *weight, const float *taps,
                            size_t taps_stride, uint32_t per_head, float *history, float *backup,
                            unsigned c, float inv_scale, uint32_t tokens, float *y)
{
    float *h = history + static_cast<size_t>(c) * 3;
    float h0 = h[0];
    float h1 = h[1];
    float h2 = h[2];
    float *b = backup != nullptr ? backup + static_cast<size_t>(c) * RF_CONV_BACKUP : nullptr;
    if (b != nullptr) {
        b[0] = h0;
        b[1] = h1;
        b[2] = h2;
    }
    const float *k = weight + static_cast<size_t>(c) * 4;
    for (unsigned t = 0; t < tokens; t++) {
        const float cur = x[t * stride + c];
        if (b != nullptr) {
            b[3 + t] = cur;
        }
        const float w[4] = {h0, h1, h2, cur};
        float s = 0.0f;
        for (unsigned j = 0; j < 4; j++) {
            s += w[j] * k[j];
        }
        if (taps != nullptr) {
            const float *tp = taps + t * taps_stride + static_cast<size_t>(c / per_head) * 4;
            for (unsigned lag = 0; lag < 4; lag++) {
                s = s + w[3 - lag] * tp[lag];
            }
        }
        y[t * stride + c] = (cur + s) * inv_scale;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// Token t of channel c of the causal convolution from the inputs alone: the window is the
// inputs t - 3 .. t (old history before 0), and the arithmetic is conv_tokens', in the same
// shape, so the same bits.
// One output of the causal convolution from its window (oldest first) and the token's own
// input: conv_tokens' arithmetic in the same shape, so the same bits.
__device__ float conv_window(float h0, float h1, float h2, float cur, const float *k,
                             const float *tp, float inv_scale)
{
    const float w[4] = {h0, h1, h2, cur};
    float s = 0.0f;
    for (unsigned j = 0; j < 4; j++) {
        s += w[j] * k[j];
    }
    if (tp != nullptr) {
        for (unsigned lag = 0; lag < 4; lag++) {
            s = s + w[3 - lag] * tp[lag];
        }
    }
    return (cur + s) * inv_scale;
}

// Tokens first .. end - 1 of channel c (y apart from x): the window starts from the old
// history (first 0) or the three inputs before first, so chunks go in parallel. The chunk with
// token 0 is the only reader of the old history; it leaves the new one, the last three inputs.
__device__ void conv_chunk(const float *x, size_t stride, const float *weight, const float *taps,
                           size_t taps_stride, uint32_t per_head, float *history, unsigned c,
                           float inv_scale, uint32_t first, uint32_t end, uint32_t tokens, float *y)
{
    float *h = history + static_cast<size_t>(c) * 3;
    const auto input = [&](uint32_t t) { return x[t * stride + c]; };
    float h0 = first == 0 ? h[0] : input(first - 3);
    float h1 = first == 0 ? h[1] : input(first - 2);
    float h2 = first == 0 ? h[2] : input(first - 1);
    const float *k = weight + static_cast<size_t>(c) * 4;
    for (uint32_t t = first; t < end; t++) {
        const float cur = input(t);
        const float *tp = taps != nullptr
                              ? taps + t * taps_stride + static_cast<size_t>(c / per_head) * 4
                              : nullptr;
        y[t * stride + c] = conv_window(h0, h1, h2, cur, k, tp, inv_scale);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    if (first == 0) {
        const bool all = end == tokens; // else tokens > 3: the last three are inputs
        h[0] = all ? h0 : input(tokens - 3);
        h[1] = all ? h1 : input(tokens - 2);
        h[2] = all ? h2 : input(tokens - 1);
    }
}

constexpr uint32_t conv_tokens_per_group = 8;

// grid (channels, chunks of conv_tokens_per_group tokens)
__global__ void short_conv_parallel_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t first = blockIdx.y * conv_tokens_per_group;
    const uint32_t end = min(a.tokens, first + conv_tokens_per_group);
    if (c >= a.channels) {
        return;
    }
    conv_chunk(a.x, a.channels, a.weight, a.taps, a.taps_stride, a.per_head, a.history, c,
               a.inv_scale, first, end, a.tokens, a.y);
    if (a.sum != nullptr) {
        for (uint32_t t = first; t < end; t++) {
#pragma clang fp contract(off)
            const size_t at = static_cast<size_t>(t) * a.channels + c;
            a.sum[at] = a.base[at] + a.y[at];
        }
    }
}

__global__ void short_conv_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.channels) {
        conv_tokens(a.x, a.channels, a.weight, a.taps, a.taps_stride, a.per_head, a.history,
                    a.backup, c, a.inv_scale, a.tokens, a.y);
    }
}

// Channel c's convolution of a.x (or what is already in a.y, x == a.y) and the add.
__device__ void conv_add_channel(const rf_conv_args &a, const float *x, unsigned c)
{
    conv_tokens(x, a.channels, a.weight, nullptr, 0, 1, a.history, a.backup, c, a.inv_scale,
                a.tokens, a.y);
    for (unsigned t = 0; t < a.tokens; t++) {
        // As add_kernel: the convolution's last multiply is rounded first. Contraction
        // would fuse it into this add (it did: the test caught it).
#pragma clang fp contract(off)
        const size_t at = static_cast<size_t>(t) * a.channels + c;
        a.sum[at] = a.base[at] + a.y[at];
    }
}

__global__ void short_conv_add_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.channels) {
        conv_add_channel(a, a.x, c);
    }
}

// short_conv_add_kernel on the experts' weighted sum (picked): a wave per token forms its sums
// for the workgroup's 32 channels into y, all at once; then the first wave runs the channels'
// convolutions over them. One thread per channel doing all of it waited on its loads one
// token after another, in 9 workgroups.
static_assert(threads / wave == RF_BATCH_MAX);

__global__ __launch_bounds__(threads) void short_conv_experts_kernel(rf_conv_args a)
{
    const unsigned t = threadIdx.x / wave;
    const unsigned c = blockIdx.x * wave + threadIdx.x % wave;
    if (t < a.tokens && c < a.channels) {
        a.y[static_cast<size_t>(t) * a.channels + c] = weighted_row(
            a.picked + static_cast<size_t>(t) * a.n_used * a.channels,
            a.expert_weights + static_cast<size_t>(t) * a.n_used, a.n_used, a.channels, c);
    }
    __syncthreads(); // the global writes, visible to the workgroup
    if (t == 0 && c < a.channels) {
        conv_add_channel(a, a.y, c);
    }
}

// Back to the history after `accepted` of a batch's tokens (rf_conv_rollback).
__global__ void conv_rollback_kernel(float *history, const float *backup, size_t channels,
                                     uint32_t accepted)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float *b = backup + c * RF_CONV_BACKUP;
    float *h = history + c * 3;
    // the last three of [b0, b1, b2, x_0 .. x_{accepted-1}]
    for (unsigned i = 0; i < 3; i++) {
        h[i] = b[accepted + i];
    }
}

__global__ void store_kv_kernel(const float *k, const float *v, uint32_t width, uint16_t *k_row,
                                uint16_t *v_row)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        k_row[i] = float_to_half_bits(k[i]);
        v_row[i] = float_to_half_bits(v[i]);
    }
}

// --- Attention inputs ------------------------------------------------------------------------

// rf_attention_prep: one workgroup per head of each part, in the order q, k, v, rel. Each part
// runs the same device code as its own kernel did, so the results are the same bits.
// K or V head h of rf_attention_prep for every token: convolution, then clip (K) or rms_norm
// (V), then the f16 store.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one piece, as the kernels it was
__device__ void prep_kv_head(const rf_attention_prep_args &a, bool value, unsigned h)
{
    constexpr uint32_t dim = RF_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    float *x = value ? a.v : a.k;
    const unsigned c = h * dim + threadIdx.x;
    if (threadIdx.x < dim) {
        conv_tokens(x, width, value ? a.v_conv : a.k_conv, value ? a.v_taps : a.k_taps,
                    static_cast<size_t>(a.heads_kv) * 4, dim, value ? a.v_history : a.k_history,
                    value ? a.v_backup : a.k_backup, c, a.conv_scale, a.tokens, x);
    }
    __syncthreads();
    if (value) {
        for (unsigned t = 0; t < a.tokens; t++) {
            float *head = x + t * width + static_cast<size_t>(h) * dim;
            rms_norm_row<false>(head, nullptr, dim, a.v_eps, head);
        }
    } else {
        // a wave per token
        for (unsigned t = threadIdx.x / wave; t < a.tokens; t += waves_per_group) {
            clip_row(x + t * width + static_cast<size_t>(h) * dim, nullptr, dim, threadIdx.x % wave,
                     a.qk_threshold, 1.0f);
        }
    }
    uint16_t *cache = value ? a.v_cache : a.k_cache;
    if (cache != nullptr) {
        __syncthreads();
        if (threadIdx.x < dim) {
            for (unsigned t = 0; t < a.tokens; t++) {
                const uint32_t row = a.ring > 0 ? (a.cache_pos + t) % a.ring : a.cache_pos + t;
                cache[row * width + c] = float_to_half_bits(x[t * width + c]);
            }
        }
    }
}

// rf_attention_prep: one workgroup per head of each part, in the order q, k, v, rel. Each part
// runs the same device code as its own kernel did, so the results are the same bits.
// tau[t] with constant indices only: indexing the by-value argument with a variable puts the
// whole argument struct in scratch memory (200 bytes a thread, written to DRAM on every launch;
// it cost ~1 ms a token).
__device__ float tau_of(const rf_attention_prep_args &a, unsigned t)
{
    float tau = 1.0f;
#pragma unroll
    for (unsigned i = 0; i < RF_BATCH_MAX; i++) {
        tau = i == t ? a.tau[i] : tau;
    }
    return tau;
}

// Out of place, tokens first .. end - 1 (rf_attention_prep's k_in, v_in): the convolution
// from the inputs, then prep_kv_head's clip or rms_norm and store, token by token.
// The f16 cache rows of tokens first .. end - 1, channel c, after the workgroup's prep.
__device__ void store_kv_chunk(const rf_attention_prep_args &a, bool value, unsigned c,
                               uint32_t first, uint32_t end)
{
    constexpr uint32_t dim = RF_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    const float *x = value ? a.v : a.k;
    uint16_t *cache = value ? a.v_cache : a.k_cache;
    if (cache == nullptr) {
        return;
    }
    __syncthreads();
    if (threadIdx.x < dim) {
        for (uint32_t t = first; t < end; t++) {
            const uint32_t row = a.ring > 0 ? (a.cache_pos + t) % a.ring : a.cache_pos + t;
            cache[row * width + c] = float_to_half_bits(x[t * width + c]);
        }
    }
}

__device__ void prep_kv_head_out(const rf_attention_prep_args &a, bool value, unsigned h,
                                 uint32_t first, uint32_t end)
{
    constexpr uint32_t dim = RF_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    float *x = value ? a.v : a.k;
    const unsigned c = h * dim + threadIdx.x;
    if (threadIdx.x < dim) {
        conv_chunk(value ? a.v_in : a.k_in, width, value ? a.v_conv : a.k_conv,
                   value ? a.v_taps : a.k_taps, static_cast<size_t>(a.heads_kv) * 4, dim,
                   value ? a.v_history : a.k_history, c, a.conv_scale, first, end, a.tokens, x);
    }
    __syncthreads();
    if (value) {
        for (uint32_t t = first; t < end; t++) {
            float *head = x + t * width + static_cast<size_t>(h) * dim;
            rms_norm_row<false>(head, nullptr, dim, a.v_eps, head);
        }
    } else {
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            clip_row(x + t * width + static_cast<size_t>(h) * dim, nullptr, dim, threadIdx.x % wave,
                     a.qk_threshold, 1.0f);
        }
    }
    store_kv_chunk(a, value, c, first, end);
}

// grid (parts, chunks of RF_BATCH_MAX tokens: more than one only out of place)
__global__ __launch_bounds__(threads) void attention_prep_kernel(rf_attention_prep_args a)
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned b = blockIdx.x;
    constexpr uint32_t dim = RF_HEAD_DIM;
    const uint32_t first = blockIdx.y * RF_BATCH_MAX;
    const uint32_t end = min(a.tokens, first + RF_BATCH_MAX);
    const auto tau = [&](uint32_t t) {
        return a.tau_tokens != nullptr ? a.tau_tokens[t] : tau_of(a, t);
    };
    if (b < a.heads) { // q: a wave per token
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            const size_t at = (static_cast<size_t>(t) * a.heads + b) * dim;
            clip_row(a.q + at, a.q_scale + static_cast<size_t>(b) * dim, dim, lane, a.qk_threshold,
                     tau(t));
        }
    } else if (b < a.heads + 2 * a.heads_kv) { // k, then v
        const unsigned h = b - a.heads;
        if (a.k_in != nullptr) {
            prep_kv_head_out(a, h >= a.heads_kv, h % a.heads_kv, first, end);
        } else {
            prep_kv_head(a, h >= a.heads_kv, h % a.heads_kv);
        }
    } else { // rel
        const unsigned h = b - a.heads - 2 * a.heads_kv;
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            const size_t at = (static_cast<size_t>(t) * a.heads + h) * a.n_rel;
            clip_row(a.rel + at, a.rel_scale + static_cast<size_t>(h) * a.n_rel, a.n_rel, lane,
                     a.rel_threshold, tau(t));
        }
    }
}

// --- Attention -------------------------------------------------------------------------------

// Split by keys. Workgroup (g, s) takes KV head g and the RF_ATTENTION_CHUNK keys of chunk
// lo_chunk + s, for every query that reads head g: its attention_group query heads for each of
// the T tokens, so the batch reads each key once. Per query and chunk it leaves the chunk's
// max logit m, the sum l of exp(logit - m) and the sum of exp(logit - m) v in the scratch; the
// last workgroup of head g to finish adds the chunks up in order, with the sink's zero logit.
// Which keys a token sees, the chunks they fall in and the order of every sum do not depend on
// the batch, so each token gets the bits it gets alone.
constexpr unsigned attention_chunk = RF_ATTENTION_CHUNK;
constexpr unsigned attention_group = 3;
constexpr unsigned attention_max_rel = 32;
// a chunk's partial: the sums, then m, then l, padded so that each partial is 16-byte aligned
constexpr unsigned attention_partial = RF_HEAD_DIM + 4;
static_assert(attention_partial == RF_TIER_TAIL);

// Loads a thread keeps in flight for a batch of that many tokens (`small` up to 2): the larger
// batches' sums take the registers (T = 5..8 spilled to scratch with 16).
constexpr unsigned unroll_for(unsigned batch, unsigned small)
{
    if (batch <= 2) {
        return small;
    }
    if (batch <= 3) {
        return 8;
    }
    return 4;
}
// the combine: thread (s, c) adds up dimensions 4c..4c+3 of the chunks whose index is s mod this
constexpr unsigned combine_slices = threads / (RF_HEAD_DIM / 4);
static_assert(combine_slices * (RF_HEAD_DIM / 4) == threads);

struct attention_plan {
    uint32_t lo_chunk;
    uint32_t chunks;
    uint32_t first = 0; // the workgroups' first chunk (two-tier: the old keys' kernel did those)
};

__device__ uint32_t order_key(float score) // rf_tier_order
{
    const uint32_t u = __builtin_bit_cast(uint32_t, score);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
}

__device__ size_t key_row(const rf_attention_args &a, uint32_t pos)
{
    return a.ring > 0 ? pos % a.ring : pos;
}

// Thread j's key against every query: the logits, or -inf where a query does not see it (or,
// two-tier, does not take it).
template <unsigned T, unsigned Q, bool Early>
// one piece, as attention_kernel
// NOLINTBEGIN(readability-function-cognitive-complexity)
__device__ bool chunk_logits(const rf_attention_args &a, uint32_t pos,
                             const float (&q)[Q][RF_HEAD_DIM],
                             const float (&rel)[Q][attention_max_rel], const float (&sink)[Q],
                             const uint32_t (&threshold)[Q], float (&logit)[Q])
{
    constexpr unsigned dim = RF_HEAD_DIM;
    bool sees[Q];
    bool used = false;
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const unsigned t = i / attention_group;
        const uint32_t n = a.n_keys + t;
        sees[i] = pos < n && (a.window == 0 || n - 1 - pos < a.window);
        if (a.scores != nullptr && sees[i] && n - 1 - pos >= a.recent) {
            const size_t head = static_cast<size_t>(t) * a.n_head +
                                static_cast<size_t>(blockIdx.x) * attention_group +
                                i % attention_group;
            sees[i] = order_key(a.scores[head * a.scores_stride + pos]) >= threshold[i];
        }
        used = used || sees[i];
    }
    // Early (attention_kernel): each token's bias row (n_rel a multiple of 4, rows 16-byte
    // aligned) is loaded before the key, so the two loads' latencies overlap; after the dot,
    // the loads waited for the key's. (Elsewhere its registers cost more than it saved.)
    constexpr unsigned rel_rows = Early ? T : 1;
    const bool rel_early =
        Early && a.n_rel % 4 == 0 && (reinterpret_cast<uintptr_t>(a.rel_bias) & 15U) == 0;
    float4 rel_row[rel_rows][attention_max_rel / 4];
    if (rel_early) {
#pragma unroll
        for (unsigned t = 0; t < rel_rows; t++) {
            const uint32_t d = a.n_keys + t - 1 - pos;
            const size_t row = d < a.extent ? d : 0;
            const auto *b = reinterpret_cast<const float4 *>(a.rel_bias + row * a.n_rel);
#pragma unroll
            for (unsigned r4 = 0; r4 < attention_max_rel / 4; r4++) {
                rel_row[t][r4] = b[4 * r4 < a.n_rel ? r4 : 0];
            }
        }
    }
    float dot[Q] = {};
    if (used) {
        const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
        const auto *k = reinterpret_cast<const uint4 *>(a.k_cache + key_row(a, pos) * row_width +
                                                        static_cast<size_t>(blockIdx.x) * dim);
        constexpr unsigned unroll_k = unroll_for(T, dim / 8);
#pragma unroll unroll_k
        for (unsigned c = 0; c < dim / 8; c++) {
            const uint4 bits = k[c];
            const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
            float x[8];
#pragma unroll
            for (unsigned u = 0; u < 4; u++) {
                const unsigned e = u + u;
                x[e] = half_bits_to_float(static_cast<uint16_t>(words[u]));
                x[e + 1] = half_bits_to_float(static_cast<uint16_t>(words[u] >> 16));
            }
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
#pragma unroll
                for (unsigned e = 0; e < 8; e++) {
                    dot[i] += x[e] * q[i][8 * c + e];
                }
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const unsigned t = i / attention_group;
        logit[i] = -INFINITY;
        if (sees[i]) {
            const uint32_t d = a.n_keys + t - 1 - pos;
            float table = 0.0f;
            if (d < a.extent) {
                if (rel_early) {
                    // past n_rel, rel[i][r] is 0 and the term adds an exact 0
#pragma unroll
                    for (unsigned r4 = 0; r4 < attention_max_rel / 4; r4++) {
                        const float4 b = rel_row[t < rel_rows ? t : 0][r4];
                        table += b.x * rel[i][4 * r4];
                        table += b.y * rel[i][4 * r4 + 1];
                        table += b.z * rel[i][4 * r4 + 2];
                        table += b.w * rel[i][4 * r4 + 3];
                    }
                } else {
                    const float *b = a.rel_bias + static_cast<size_t>(d) * a.n_rel;
                    for (unsigned r = 0; r < a.n_rel && r < attention_max_rel; r++) {
                        table += b[r] * rel[i][r];
                    }
                }
            }
            const float bias = table - sink[i];
            logit[i] = dot[i] * a.scale + bias;
        }
    }
    return used;
}
// NOLINTEND(readability-function-cognitive-complexity)

// The last workgroup of KV head g: each query's chunks added up. Slice s of the threads takes
// the chunks whose absolute index (lo_chunk + c) is s mod combine_slices, in order; the slices
// are added in order after the sink. The order depends only on which chunks hold a query's
// keys, not on the batch, and chunks a query does not see (l = 0) are left out. A token's
// attention_group heads go together.
// Query i's (token i / attention_group, head of the workgroup's group i % attention_group)
// tier tail (rf_tier.h), or null.
__device__ const float *tail_of(const rf_attention_args &a, unsigned i)
{
    if (a.tail == nullptr) {
        return nullptr;
    }
    const size_t head_at = static_cast<size_t>(i / attention_group) * a.n_head +
                           static_cast<size_t>(blockIdx.x) * attention_group + i % attention_group;
    return a.tail + head_at * attention_partial;
}

template <unsigned Q>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one piece, as attention_kernel
__device__ void combine_chunks(const rf_attention_args &a, const attention_plan &plan)
{
    constexpr unsigned dim = RF_HEAD_DIM;
    __shared__ float max_of[Q];
    __shared__ float4 slice_acc[attention_group][combine_slices][dim / 4];
    __shared__ float slice_sum[attention_group][combine_slices];
    const auto partials = [&](unsigned i) {
        const size_t head_at = static_cast<size_t>(i / attention_group) * a.n_head +
                               static_cast<size_t>(blockIdx.x) * attention_group +
                               i % attention_group;
        return a.scratch + head_at * plan.chunks * attention_partial;
    };

    // a wave per query: the largest chunk max, or the sink's 0 (exact, so in any order)
    const unsigned lane = threadIdx.x % wave;
    for (unsigned i = threadIdx.x / wave; i < Q; i += waves_per_group) {
        const float *chunk = partials(i);
        float m = 0.0f;
        for (uint32_t c = lane; c < plan.chunks; c += wave) {
            const float *p = chunk + static_cast<size_t>(c) * attention_partial;
            if (p[dim + 1] > 0.0f) {
                m = fmaxf(m, p[dim]);
            }
        }
        m = wave_max(m);
        if (lane == 0) {
            const float *tail = tail_of(a, i);
            max_of[i] = tail != nullptr && tail[dim + 1] > 0.0f ? fmaxf(m, tail[dim]) : m;
        }
    }
    __syncthreads();

    const unsigned s = threadIdx.x / (dim / 4);
    const unsigned c4 = threadIdx.x % (dim / 4);
    const uint32_t c0 = (s + combine_slices - plan.lo_chunk % combine_slices) % combine_slices;
    for (unsigned t = 0; t < Q / attention_group; t++) {
        const float *chunk[attention_group];
        float m[attention_group];
        float4 acc[attention_group];
        float sum[attention_group];
#pragma unroll
        for (unsigned h = 0; h < attention_group; h++) {
            chunk[h] = partials(t * attention_group + h);
            m[h] = max_of[t * attention_group + h];
            acc[h] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            sum[h] = 0.0f;
        }
#pragma unroll 2
        for (uint32_t c = c0; c < plan.chunks; c += combine_slices) {
#pragma unroll
            for (unsigned h = 0; h < attention_group; h++) {
                const float *p = chunk[h] + static_cast<size_t>(c) * attention_partial;
                const float2 ml = *reinterpret_cast<const float2 *>(p + dim);
                const float4 v = reinterpret_cast<const float4 *>(p)[c4];
                if (ml.y > 0.0f) {
                    const float scale = expf(ml.x - m[h]);
                    sum[h] += scale * ml.y;
                    acc[h].x += scale * v.x;
                    acc[h].y += scale * v.y;
                    acc[h].z += scale * v.z;
                    acc[h].w += scale * v.w;
                }
            }
        }
#pragma unroll
        for (unsigned h = 0; h < attention_group; h++) {
            slice_acc[h][s][c4] = acc[h];
            if (c4 == 0) {
                slice_sum[h][s] = sum[h];
            }
        }
        __syncthreads();
        for (unsigned w = threadIdx.x; w < attention_group * dim; w += threads) {
            const unsigned h = w / dim;
            const unsigned d = w % dim;
            const float m_h = max_of[t * attention_group + h];
            float total = expf(-m_h);
            float o = 0.0f;
            for (unsigned k = 0; k < combine_slices; k++) {
                total += slice_sum[h][k];
                o += reinterpret_cast<const float *>(slice_acc[h][k])[d];
            }
            const float *tail = tail_of(a, t * attention_group + h);
            if (tail != nullptr && tail[dim + 1] > 0.0f) { // the keys the tier left out
                const float scale = expf(tail[dim] - m_h);
                total += scale * tail[dim + 1];
                o += scale * tail[d];
            }
            o = o / total;
            const size_t at = (static_cast<size_t>(t) * a.n_head +
                               static_cast<size_t>(blockIdx.x) * attention_group + h) *
                                  dim +
                              d;
            a.out[at] = o;
            if (a.gate != nullptr) {
                a.gated[at] = o * sigmoid(a.gate[at]); // as mul_sigmoid_kernel
            }
        }
        __syncthreads();
    }
}

// The code shape matters: under -ffp-contract=fast it decides which multiplies fuse into
// adds, and every batch must give each token the bits it gets alone (tests/gpu/test_batch.c),
// so the phases stay in one piece.
template <unsigned T, bool Early = false>
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
__global__ __launch_bounds__(threads) void attention_kernel(rf_attention_args batch,
                                                            attention_plan plan)
{

    // grid z > 1: workgroup z takes tokens z T.. z T + T - 1 of the batch, as if they came alone
    rf_attention_args a = batch;
    {
        const uint32_t t0 = blockIdx.z * T;
        const size_t heads = static_cast<size_t>(t0) * a.n_head;
        a.n_keys += t0;
        a.q += heads * RF_HEAD_DIM;
        a.rel += heads * a.n_rel;
        a.sink += heads;
        a.out += heads * RF_HEAD_DIM;
        if (a.gate != nullptr) {
            a.gate += heads * RF_HEAD_DIM;
            a.gated += heads * RF_HEAD_DIM;
        }
        a.scratch += heads * plan.chunks * attention_partial;
        a.counters += static_cast<size_t>(blockIdx.z) * a.n_head_kv;
        if (a.scores != nullptr) {
            a.scores += heads * a.scores_stride;
            a.threshold += heads;
        }
    }
    constexpr unsigned Q = attention_group * T; // NOLINT(readability-identifier-naming)
    constexpr unsigned dim = RF_HEAD_DIM;
    __shared__ float q[Q][dim];
    __shared__ float rel[Q][attention_max_rel];
    __shared__ float sink[Q];
    __shared__ uint32_t threshold[Q];
    __shared__ float p[Q][attention_chunk];
    __shared__ uint32_t used[attention_chunk];
    __shared__ bool last;

    const unsigned g = blockIdx.x;
    const uint32_t chunk = plan.first + blockIdx.y;
    const uint32_t first = (plan.lo_chunk + chunk) * attention_chunk;
    for (unsigned i = threadIdx.x; i < Q * dim; i += threads) {
        const unsigned qi = i / dim;
        const size_t head_at = static_cast<size_t>(qi / attention_group) * a.n_head +
                               static_cast<size_t>(g) * attention_group + qi % attention_group;
        q[qi][i % dim] = a.q[head_at * dim + i % dim];
    }
    for (unsigned i = threadIdx.x; i < Q * attention_max_rel; i += threads) {
        const unsigned qi = i / attention_max_rel;
        const unsigned r = i % attention_max_rel;
        const size_t head_at = static_cast<size_t>(qi / attention_group) * a.n_head +
                               static_cast<size_t>(g) * attention_group + qi % attention_group;
        rel[qi][r] = r < a.n_rel ? a.rel[head_at * a.n_rel + r] : 0.0f;
    }
    if (threadIdx.x < Q) {
        const size_t head = static_cast<size_t>(threadIdx.x / attention_group) * a.n_head +
                            static_cast<size_t>(g) * attention_group +
                            threadIdx.x % attention_group;
        sink[threadIdx.x] = a.sink[head];
        threshold[threadIdx.x] = a.scores != nullptr ? a.threshold[head] : 0;
    }
    __syncthreads();
    // Early (up to 2 tokens, not two-tier, many workgroups): phase 3's values loaded here,
    // before the keys, so that their latency overlaps the keys' (after the barrier: vmcnt
    // counts in order, and the wait for q would wait for them too). Thread (part, pair) takes
    // 4 bytes of keys first + part + 4 k, or of the newest key for keys past it.
    constexpr unsigned v_parts = threads / (dim / 2);
    constexpr unsigned v_keys = Early ? attention_chunk / v_parts : 1;
    static_assert(!Early || T == 1);
    uint32_t v_bits[v_keys];
    if constexpr (Early) {
        const uint32_t newest = a.n_keys + T - 2; // the last token's own key
        const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
        const uint16_t *v_head = a.v_cache + static_cast<size_t>(g) * dim +
                                 2 * static_cast<size_t>(threadIdx.x % (dim / 2));
        const size_t newest_row = key_row(a, newest);
        // a ring row steps by 1 a key and wraps at most once in a chunk, unless the ring is
        // shorter than one (a division per key was ~40 instructions)
        const uint32_t ring_first = a.ring > 0 ? first % a.ring : first;
        const bool ring_steps = a.ring == 0 || a.ring >= attention_chunk;
#pragma unroll
        for (unsigned k = 0; k < v_keys; k++) {
            const uint32_t j = threadIdx.x / (dim / 2) + v_parts * k;
            uint32_t r = ring_first + j;
            if (!ring_steps) {
                r = (first + j) % a.ring;
            } else if (a.ring > 0 && r >= a.ring) {
                r -= a.ring;
            }
            const size_t row = r;
            v_bits[k] = *reinterpret_cast<const uint32_t *>(
                v_head + (first + j <= newest ? row : newest_row) * row_width);
        }
    }

    // 1. thread j: the logits of key first + j
    {
        float logit[Q];
        used[threadIdx.x] =
            chunk_logits<T, Q, Early>(a, first + threadIdx.x, q, rel, sink, threshold, logit) ? 1
                                                                                              : 0;
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            p[i][threadIdx.x] = logit[i];
        }
    }
    // A chunk no query reads (most of them, two-tier) leaves an empty partial, as phases 2
    // and 3 would: the combine skips it.
    if (__syncthreads_or(static_cast<int>(used[threadIdx.x])) == 0) {
        if (threadIdx.x < Q) {
            const size_t head_at = static_cast<size_t>(threadIdx.x / attention_group) * a.n_head +
                                   static_cast<size_t>(g) * attention_group +
                                   threadIdx.x % attention_group;
            float *partial = a.scratch + (head_at * plan.chunks + chunk) * attention_partial;
            partial[dim] = -INFINITY;
            partial[dim + 1] = 0.0f;
        }
    } else {

        // 2. a wave per query: the chunk's max, and exp(logit - max)
        const unsigned lane = threadIdx.x % wave;
        __shared__ float chunk_max[Q];
        __shared__ float chunk_sum[Q];
        for (unsigned i = threadIdx.x / wave; i < Q; i += waves_per_group) {
            float m = -INFINITY;
            for (unsigned j = lane; j < attention_chunk; j += wave) {
                m = fmaxf(m, p[i][j]);
            }
            m = wave_max(m);
            float l = 0.0f;
            for (unsigned j = lane; j < attention_chunk; j += wave) {
                const float e = m == -INFINITY ? 0.0f : expf(p[i][j] - m);
                p[i][j] = e;
                l += e;
            }
            l = wave_sum(l);
            if (lane == 0) {
                chunk_max[i] = m;
                chunk_sum[i] = l;
            }
        }
        __syncthreads();

        // 3. thread (part, pair): dimensions 2 pair and 2 pair + 1 over the keys j = part mod 4,
        //    then the parts added up as (0 + 2) + (1 + 3). Keys no query uses read the last key
        //    written instead (its row exists) and count as zero.
        constexpr unsigned pairs = dim / 2;
        constexpr unsigned parts = threads / pairs;
        static_assert(parts == 4);
        const unsigned pair = threadIdx.x % pairs;
        const unsigned part = threadIdx.x / pairs;
        const uint32_t newest = a.n_keys + T - 2; // the last token's own key
        float2 acc[Q];
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i] = float2{0.0f, 0.0f};
        }
        const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
        const unsigned d0 = pair + pair; // this thread's dimensions: d0 and d0 + 1
        const uint16_t *v_head = a.v_cache + static_cast<size_t>(g) * dim + d0;
        if constexpr (Early) {
            static_assert(v_parts == parts);
#pragma unroll
            for (unsigned k = 0; k < v_keys; k++) {
                const unsigned j = part + parts * k;
                const bool use = used[j] != 0;
                const uint32_t bits = v_bits[k];
                const float v0 = use ? half_bits_to_float(static_cast<uint16_t>(bits)) : 0.0f;
                const float v1 = use ? half_bits_to_float(static_cast<uint16_t>(bits >> 16)) : 0.0f;
#pragma unroll
                for (unsigned i = 0; i < Q; i++) {
                    acc[i].x += p[i][j] * v0;
                    acc[i].y += p[i][j] * v1;
                }
            }
        }
        // fewer loads in flight for larger batches: their 2 Q sums take the registers
        constexpr unsigned unroll_v = unroll_for(T, 16);
#pragma unroll unroll_v
        for (unsigned j = Early ? attention_chunk : part; j < attention_chunk; j += parts) {
            const bool use = used[j] != 0;
            const uint32_t pos = use ? first + j : newest;
            const uint32_t bits =
                *reinterpret_cast<const uint32_t *>(v_head + key_row(a, pos) * row_width);
            const float v0 = use ? half_bits_to_float(static_cast<uint16_t>(bits)) : 0.0f;
            const float v1 = use ? half_bits_to_float(static_cast<uint16_t>(bits >> 16)) : 0.0f;
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                acc[i].x += p[i][j] * v0;
                acc[i].y += p[i][j] * v1;
            }
        }
        __syncthreads(); // p is free: parts 2 and 3 leave their sums there

        float (&spill)[Q][2][dim] = *reinterpret_cast<float (*)[Q][2][dim]>(&p[0][0]);
        static_assert(sizeof spill == sizeof p);
        if (part >= 2) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                spill[i][part & 1U][d0] = acc[i].x; // parts 2 and 3
                spill[i][part & 1U][d0 + 1] = acc[i].y;
            }
        }
        __syncthreads();
        if (part < 2) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                acc[i].x += spill[i][part][d0];
                acc[i].y += spill[i][part][d0 + 1];
            }
        }
        __syncthreads();
        if (part == 1) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                spill[i][0][d0] = acc[i].x;
                spill[i][0][d0 + 1] = acc[i].y;
            }
        }
        __syncthreads();
        if (part == 0) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                const size_t head_at = static_cast<size_t>(i / attention_group) * a.n_head +
                                       static_cast<size_t>(g) * attention_group +
                                       i % attention_group;
                float *partial = a.scratch + (head_at * plan.chunks + chunk) * attention_partial;
                partial[d0] = acc[i].x + spill[i][0][d0];
                partial[d0 + 1] = acc[i].y + spill[i][0][d0 + 1];
                if (pair == 0) {
                    partial[dim] = chunk_max[i];
                    partial[dim + 1] = chunk_sum[i];
                }
            }
        }
    }

    // 4. the last chunk of head g to finish adds them up
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(&a.counters[g], 1U) == gridDim.y - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    combine_chunks<Q>(a, plan);
    if (threadIdx.x == 0) {
        a.counters[g] = 0;
    }
}

// --- Two-tier attention over the old keys ---------------------------------------------------

// The keys every query of the batch sees as old (past its newest `recent`) and no relative
// bias reaches: most of them left out, the rest scattered. Workgroup (g, r) takes chunks
// sparse_chunks r .. + sparse_chunks - 1 of them and leaves one partial per query in the
// first one's place (the others empty), for attention_kernel's combine:
// 1. the scores of all its keys at once, and a list of the keys some query takes, in order;
// 2. thread k: the logits of entry k (one dot product a query), the max of each query;
// 3. rounds of 256 entries: weights into LDS, then thread (part, pair) adds up the values of
//    the keys whose position is part mod 4, in order, as attention_kernel's phase 3.
// A key another query of the batch takes adds an exact 0 to a query's sums, in a place that
// changes no other term's order: each token gets the bits it gets alone.
constexpr unsigned sparse_chunks = 8;
constexpr unsigned sparse_keys = sparse_chunks * attention_chunk;
constexpr unsigned sparse_batch = 4;
// value loads in flight together a thread

template <unsigned T>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one piece, as attention_kernel
__global__ __launch_bounds__(threads) void sparse_attention_kernel(rf_attention_args a,
                                                                   attention_plan plan,
                                                                   uint32_t old_chunks)
{
    constexpr unsigned Q = attention_group * T; // NOLINT(readability-identifier-naming)
    constexpr unsigned dim = RF_HEAD_DIM;
    constexpr unsigned pairs = dim / 2;
    constexpr unsigned parts = threads / pairs;
    static_assert(parts == 4 && Q <= 32);
    __shared__ float q[Q][dim];
    __shared__ float sink[Q];
    __shared__ uint32_t threshold[Q];
    __shared__ uint32_t list[sparse_keys];   // positions, in order
    __shared__ uint32_t takers[sparse_keys]; // bit i: query i takes it
    __shared__ uint32_t counts[sparse_chunks][waves_per_group];
    __shared__ float p[Q][attention_chunk];
    __shared__ uint32_t class_bits[parts][waves_per_group];
    __shared__ float reduce[Q][waves_per_group];
    __shared__ float range_max[Q];
    __shared__ float part_sum[Q][parts];

    const unsigned g = blockIdx.x;
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const uint32_t c0 = blockIdx.y * sparse_chunks;
    const uint32_t c_end = min(c0 + sparse_chunks, old_chunks);
    const uint32_t base = c0 * attention_chunk;
    const uint32_t end = c_end * attention_chunk;
    const auto head_of = [&](unsigned i) {
        return static_cast<size_t>(i / attention_group) * a.n_head +
               static_cast<size_t>(g) * attention_group + i % attention_group;
    };
    for (unsigned i = threadIdx.x; i < Q * dim; i += threads) {
        q[i / dim][i % dim] = a.q[head_of(i / dim) * dim + i % dim];
    }
    if (threadIdx.x < Q) {
        sink[threadIdx.x] = a.sink[head_of(threadIdx.x)];
        threshold[threadIdx.x] = a.threshold[head_of(threadIdx.x)];
    }
    __syncthreads();

    // 1. which queries take key base + 256 r + thread, every r at once
    uint32_t take[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        const uint32_t pos = base + r * attention_chunk + threadIdx.x;
        take[r] = 0;
        if (pos < end) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                const bool taken =
                    order_key(a.scores[head_of(i) * a.scores_stride + pos]) >= threshold[i];
                take[r] |= (taken ? 1U : 0U) << i;
            }
        }
    }
    uint32_t ballots[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        ballots[r] = static_cast<uint32_t>(__ballot(take[r] != 0));
        if (lane == 0) {
            counts[r][w] = static_cast<uint32_t>(__popc(ballots[r]));
        }
    }
    __syncthreads();
    uint32_t n = 0; // entries before (r, w), then all of them
    uint32_t offset[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        for (unsigned v = 0; v < waves_per_group; v++) {
            if (v == w) {
                offset[r] = n;
            }
            n += counts[r][v];
        }
    }
    const uint32_t below = (1U << lane) - 1U;
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        if (take[r] != 0) {
            const uint32_t k = offset[r] + static_cast<uint32_t>(__popc(ballots[r] & below));
            list[k] = base + r * attention_chunk + threadIdx.x;
            takers[k] = take[r];
        }
    }
    __syncthreads();

    // 2. the logits of entry k, and each query's max over the range
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    const auto logits = [&](uint32_t k, float (&logit)[Q]) {
        const uint32_t mask = takers[k];
        const auto *key = reinterpret_cast<const uint4 *>(
            a.k_cache + static_cast<size_t>(list[k]) * row_width + static_cast<size_t>(g) * dim);
        float dot[Q] = {};
        // 16 (all of them) spilled
        constexpr unsigned unroll_k = unroll_for(T, dim / 8) < 8 ? unroll_for(T, dim / 8) : 8U;
#pragma unroll unroll_k
        for (unsigned c = 0; c < dim / 8; c++) {
            const uint4 bits = key[c];
            const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
            float x[8];
#pragma unroll
            for (unsigned u = 0; u < 4; u++) {
                x[u + u] = half_bits_to_float(static_cast<uint16_t>(words[u]));
                x[u + u + 1] = half_bits_to_float(static_cast<uint16_t>(words[u] >> 16));
            }
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
#pragma unroll
                for (unsigned e = 0; e < 8; e++) {
                    dot[i] += x[e] * q[i][8 * c + e];
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            logit[i] = ((mask >> i) & 1U) != 0 ? dot[i] * a.scale - sink[i] : -INFINITY;
        }
    };
    float first_logit[Q]; // round 0's, kept for step 3
    float m[Q];
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        first_logit[i] = -INFINITY;
        m[i] = -INFINITY;
    }
    for (uint32_t k = threadIdx.x; k < n; k += threads) {
        float logit[Q];
        logits(k, logit);
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            m[i] = fmaxf(m[i], logit[i]);
            if (k == threadIdx.x) {
                first_logit[i] = logit[i];
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const float mw = wave_max(m[i]);
        if (lane == 0) {
            reduce[i][w] = mw;
        }
    }
    __syncthreads();
    if (threadIdx.x < Q) {
        float mq = -INFINITY;
        for (unsigned v = 0; v < waves_per_group; v++) {
            mq = fmaxf(mq, reduce[threadIdx.x][v]);
        }
        range_max[threadIdx.x] = mq;
    }

    // 3. rounds of 256 entries
    const unsigned pair = threadIdx.x % pairs;
    const unsigned part = threadIdx.x / pairs;
    const unsigned d0 = pair + pair;
    const uint16_t *v_head = a.v_cache + static_cast<size_t>(g) * dim + d0;
    float2 acc[Q];
    float l[Q];
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        acc[i] = float2{0.0f, 0.0f};
        l[i] = 0.0f;
    }
    for (uint32_t r0 = 0; r0 < n; r0 += threads) {
        const uint32_t k = r0 + threadIdx.x;
        const bool valid = k < n;
        float logit[Q];
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            logit[i] = first_logit[i];
        }
        if (r0 > 0 && valid) {
            logits(k, logit);
        }
        __syncthreads(); // range_max written; the last round's p and class_bits read
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            p[i][threadIdx.x] =
                valid && logit[i] != -INFINITY ? expf(logit[i] - range_max[i]) : 0.0f;
        }
        const uint32_t cls = valid ? list[k] % parts : parts;
#pragma unroll
        for (unsigned c = 0; c < parts; c++) {
            const auto bits = static_cast<uint32_t>(__ballot(cls == c));
            if (lane == 0) {
                class_bits[c][w] = bits;
            }
        }
        __syncthreads();
        // this part's entries in order, sparse_batch loads at a time; a slot past the last
        // reads entry r0 and adds p * 0, an exact 0
        unsigned v = 0;
        uint32_t bits = class_bits[part][0];
        for (;;) {
            unsigned es[sparse_batch];
            bool ok[sparse_batch];
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                while (bits == 0 && v + 1 < waves_per_group) {
                    v++;
                    bits = class_bits[part][v];
                }
                ok[b] = bits != 0;
                es[b] = ok[b] ? wave * v + static_cast<unsigned>(__builtin_ctz(bits)) : 0U;
                bits &= bits - 1;
            }
            if (!ok[0]) {
                break;
            }
            uint32_t vb[sparse_batch];
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                vb[b] = *reinterpret_cast<const uint32_t *>(
                    v_head + static_cast<size_t>(list[r0 + es[b]]) * row_width);
            }
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                const unsigned e = es[b];
                const float v0 = ok[b] ? half_bits_to_float(static_cast<uint16_t>(vb[b])) : 0.0f;
                const float v1 =
                    ok[b] ? half_bits_to_float(static_cast<uint16_t>(vb[b] >> 16)) : 0.0f;
#pragma unroll
                for (unsigned i = 0; i < Q; i++) {
                    const float pe = ok[b] ? p[i][e] : 0.0f;
                    acc[i].x += pe * v0;
                    acc[i].y += pe * v1;
                    l[i] += pe;
                }
            }
        }
    }
    __syncthreads(); // p is free: the parts' sums go there, added as (0 + 2) + (1 + 3)

    float (&spill)[Q][2][dim] = *reinterpret_cast<float (*)[Q][2][dim]>(&p[0][0]);
    static_assert(sizeof spill == sizeof p);
    if (pair == 0) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            part_sum[i][part] = l[i];
        }
    }
    if (part >= 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            spill[i][part & 1U][d0] = acc[i].x;
            spill[i][part & 1U][d0 + 1] = acc[i].y;
        }
    }
    __syncthreads();
    if (part < 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i].x += spill[i][part][d0];
            acc[i].y += spill[i][part][d0 + 1];
        }
    }
    __syncthreads();
    if (part == 1) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            spill[i][0][d0] = acc[i].x;
            spill[i][0][d0 + 1] = acc[i].y;
        }
    }
    __syncthreads();
    if (part == 0) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            float *partial = a.scratch + (head_of(i) * plan.chunks + c0) * attention_partial;
            partial[d0] = acc[i].x + spill[i][0][d0];
            partial[d0 + 1] = acc[i].y + spill[i][0][d0 + 1];
            if (pair == 0) {
                partial[dim] = range_max[i];
                partial[dim + 1] =
                    (part_sum[i][0] + part_sum[i][2]) + (part_sum[i][1] + part_sum[i][3]);
            }
        }
    }
    // the range's other chunks: empty
    for (unsigned e = threadIdx.x; e < Q * (c_end - c0 - 1); e += threads) {
        const unsigned i = e % Q;
        const uint32_t c = c0 + 1 + e / Q;
        float *partial = a.scratch + (head_of(i) * plan.chunks + c) * attention_partial;
        partial[dim] = -INFINITY;
        partial[dim + 1] = 0.0f;
    }
}

// --- Router ----------------------------------------------------------------------------------

using rf_routing::group_picks;
using rf_routing::route;
using rf_routing::router_max_experts;
using rf_routing::router_max_used;
using rf_routing::router_waves;

__global__ void group_kernel(const int32_t *ids, uint32_t n, rf_moe_groups *groups)
{
    group_picks(ids, n, groups);
}

__global__ __launch_bounds__(router_max_experts) void router_kernel(const float *logits,
                                                                    const float *bias,
                                                                    uint32_t n_expert,
                                                                    uint32_t n_used, float *probs,
                                                                    int32_t *ids, float *norm)
{
    const size_t t = blockIdx.x; // a workgroup per token
    route(logits + t * n_expert, bias, n_expert, n_used,
          probs != nullptr ? probs + t * n_expert : nullptr, ids + t * n_used, norm + t * n_used,
          1.0f, nullptr);
}

__global__ __launch_bounds__(router_max_experts) void router_f32_kernel(rf_router_f32_args a)
{
    (void)rf_routing::router_f32_block<RF_BATCH_MAX>(a, blockIdx.x, blockIdx.y, gridDim.x);
}

} // namespace

extern "C" hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                  float eps, float *y, hipStream_t stream)
{
    if (n > RF_NORM_MAX_N) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    if (weight != nullptr) {
        rms_norm_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    } else {
        rms_norm_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k, const float *x,
                                    float *y, hipStream_t stream)
{
    if (k % 4 != 0 || !aligned16(weights) || !aligned16(x)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_f32_kernel<<<groups_for(rows, waves_per_group), threads, 0, stream>>>(weights, rows, k,
                                                                                 x, y);
    return hipGetLastError();
}

namespace
{

template <unsigned T>
void q6_k_launch(const uint8_t *weights, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                 float *y, size_t y_stride, hipStream_t stream)
{
    matvec_q6_k_kernel<T, q6_k_staged<T>>
        <<<groups_for(rows, waves_per_group * q6_k_rows<T>), threads, 0, stream>>>(
            weights, rows, k / 256, x, x_stride, y, y_stride);
}

} // namespace

extern "C" hipError_t rf_matvec_q6_k_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                            const float *x, size_t x_stride, float *y,
                                            size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0 || tokens == 0 || tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    static_assert(RF_BATCH_MAX == 8);
    switch (tokens) {
    case 1:
        q6_k_launch<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        q6_k_launch<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        q6_k_launch<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        q6_k_launch<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        q6_k_launch<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        q6_k_launch<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        q6_k_launch<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        q6_k_launch<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q6_k(const uint8_t *weights, uint32_t rows, uint32_t k,
                                     const float *x, float *y, hipStream_t stream)
{
    return rf_matvec_q6_k_tokens(weights, rows, k, x, k, y, rows, 1, stream);
}

// --- Argmax ----------------------------------------------------------------------------------

namespace
{

// The largest value of a range and its index, the lowest index on ties.
struct best_of {
    float value;
    unsigned at;
};

__device__ best_of better(best_of a, best_of b)
{
    return b.value > a.value || (b.value == a.value && b.at < a.at) ? b : a;
}

// The workgroup's best of the values each thread offers.
__device__ best_of group_best(best_of mine)
{
    __shared__ float value[threads];
    __shared__ unsigned at[threads];
    value[threadIdx.x] = mine.value;
    at[threadIdx.x] = mine.at;
    __syncthreads();
    for (unsigned half = threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            const best_of b = better({value[threadIdx.x], at[threadIdx.x]},
                                     {value[threadIdx.x + half], at[threadIdx.x + half]});
            value[threadIdx.x] = b.value;
            at[threadIdx.x] = b.at;
        }
        __syncthreads();
    }
    return {value[0], at[0]};
}

// Two passes: argmax_chunks chunks per row, each a workgroup's best, then one workgroup per
// row over those.
constexpr unsigned argmax_chunks = 64;
constexpr unsigned argmax_max_rows = 64;
__device__ best_of argmax_partial[argmax_max_rows * argmax_chunks];

__global__ __launch_bounds__(threads) void argmax_chunk_kernel(const float *x, uint32_t n,
                                                               size_t stride)
{
    const float *row = x + static_cast<size_t>(blockIdx.y) * stride;
    const unsigned per_chunk = (n + argmax_chunks - 1) / argmax_chunks;
    const unsigned first = blockIdx.x * per_chunk;
    const unsigned end = min(n, first + per_chunk);
    best_of mine = {-INFINITY, 0xFFFFFFFFU};
    for (unsigned i = first + threadIdx.x; i < end; i += threads) {
        mine = better(mine, {row[i], i}); // ascending i: keeps the first of equal values
    }
    const best_of b = group_best(mine);
    if (threadIdx.x == 0) {
        argmax_partial[blockIdx.y * argmax_chunks + blockIdx.x] = b;
    }
}

__global__ __launch_bounds__(threads) void argmax_final_kernel(int32_t *out)
{
    best_of mine = {-INFINITY, 0xFFFFFFFFU};
    if (threadIdx.x < argmax_chunks) {
        mine = argmax_partial[blockIdx.x * argmax_chunks + threadIdx.x];
    }
    const best_of b = group_best(mine);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = static_cast<int32_t>(b.at);
    }
}

} // namespace

extern "C" hipError_t rf_argmax_rows(const float *x, uint32_t rows, uint32_t n, size_t stride,
                                     int32_t *out, hipStream_t stream)
{
    if (n == 0 || stride < n || rows > argmax_max_rows) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    argmax_chunk_kernel<<<dim3(argmax_chunks, rows), threads, 0, stream>>>(x, n, stride);
    argmax_final_kernel<<<rows, threads, 0, stream>>>(out);
    return hipGetLastError();
}

extern "C" hipError_t rf_round_input(enum rf_qtype weight_type, const float *x, uint32_t k,
                                     float *out, hipStream_t stream)
{
    uint32_t block = 0;
    if (weight_type == RF_Q4_K || weight_type == RF_Q6_K) {
        block = 256;
    } else if (weight_type == RF_Q8_0 || weight_type == RF_Q5_0) {
        block = 32;
    }
    if (block == 0 || k % block != 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = k / block;
    if (blocks == 0) {
        return hipSuccess;
    }
    if (block == 256) {
        round_q8_k_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    } else {
        round_q8_0_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    }
    return hipGetLastError();
}

namespace
{

template <unsigned S, bool normed>
void mix_launch(const rf_mix_states &states, const float *query, uint32_t n_queries, uint32_t n,
                float eps, float scale, const rf_norm_after &norm, float *out, hipStream_t stream)
{
    const dim3 grid(n_queries, states.tokens > 0 ? states.tokens : 1);
    mix_kernel<S, normed><<<grid, threads, 0, stream>>>(states, query, n, eps, scale, norm, out);
}

template <bool normed>
hipError_t launch_mix(const rf_mix_states &states, const float *query, uint32_t n_queries,
                      uint32_t n, float eps, float scale, const rf_norm_after &norm, float *out,
                      hipStream_t stream)
{
    const rf_conv_args &c = states.conv;
    if (states.count == 0 || states.count > RF_MIX_MAX_STATES || n > mix_per_thread * threads ||
        (normed && n_queries > RF_MIX_MAX_COLUMNS) || states.tokens > RF_TOKENS_MAX ||
        (states.tokens > 1 && states.stride < n) ||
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
    static_assert(RF_MIX_MAX_STATES == 8);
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

extern "C" hipError_t rf_mix(rf_mix_states states, const float *query, uint32_t n_queries,
                             uint32_t n, float eps, float scale, float *out, hipStream_t stream)
{
    return launch_mix<false>(states, query, n_queries, n, eps, scale, rf_norm_after{}, out, stream);
}

extern "C" hipError_t rf_mix_norm(rf_mix_states states, const float *query, uint32_t n_queries,
                                  uint32_t n, float eps, float scale, const rf_norm_after *norm,
                                  float *out, hipStream_t stream)
{
    return launch_mix<true>(states, query, n_queries, n, eps, scale, *norm, out, stream);
}

namespace
{

// --- Loop controller, prefill ----------------------------------------------------------------
//
// Past RF_BATCH_MAX tokens (prefill, whose matrix products are f16 and not the bits of single
// tokens anyway) both projections are tiled FP32 matrix products. control_down_kernel
// normalized each token's 18 KB of inputs again in every one of its 16 row workgroups, with two
// workgroup reductions a token; control_up_kernel took a channel's 64 weights per half-wave
// and token. 1.27 and 1.04 ms a call at 2048 tokens (notes/2026-12-04-batch-segments.md).

// Down: a workgroup takes ctl_tokens tokens and all 64 rows, streaming both inputs through
// LDS ctl_k at a time. The rms_norm factors come out of the same pass (each half's sum of
// squares, as rms_norm sums them) and scale the two halves' dot products at the end:
//   low = s_cur * (W_cur . cur) + s_msg * (W_msg . msg)
// Every workgroup reads all of W (1.2 MB): 64 tokens a workgroup rather than 32 halves that
// (0.48 -> 0.44 ms a call at 2048 tokens) though only 32 workgroups remain, ~3 waves a SIMD.
// Each half in a workgroup of its own, adding to low atomically, was slower (0.56 ms); k
// tiles of 64 and 128 too (0.54, 0.70 ms with 32 tokens).
constexpr unsigned ctl_tokens = 64;
constexpr unsigned ctl_tpt = ctl_tokens / 16; // tokens a thread: 4 rows x 4 tokens
constexpr unsigned ctl_k = 32;
constexpr unsigned ctl_step = 16; // k's read from LDS before their products
static_assert(threads == 256 && control_rank == 64 && ctl_tpt == 4);

// LDS rows (k-major) padded for vector reads: a thread reads its 4 tokens and its 4 rows as
// float4s (scalar reads, 6 for 8 products, were the limit at 0.58 ms a call).
constexpr unsigned ctl_xs_row = ctl_tokens + 4;
constexpr unsigned ctl_ws_row = control_rank + 4;

// A tile: ctl_k inputs (from k0) of the workgroup's tokens, and the 64 rows' weights for them,
// ctl_quads float4 a token or row. Thread i holds float4 i % ctl_quads of tokens
// i / ctl_quads + j ctl_x_step and of rows i / ctl_quads + j ctl_x_step. Loaded a tile
// ahead, so that the loads overlap the previous tile's products.
constexpr unsigned ctl_quads = ctl_k / 4;
constexpr unsigned ctl_x_step = threads / ctl_quads;
constexpr unsigned ctl_x_loads = ctl_tokens / ctl_x_step;
constexpr unsigned ctl_w_loads = control_rank / ctl_x_step;
static_assert(ctl_quads <= wave && ctl_x_loads >= 1);

struct ctl_tile {
    float4 x[ctl_x_loads];
    float4 w[ctl_w_loads];
};

// Tile `tile` of both halves in turn: half tile / tiles, columns (tile % tiles) * ctl_k..
__device__ ctl_tile ctl_fetch(const rf_loop_controller_args &a, unsigned t0, unsigned tile,
                              unsigned tiles)
{
    const unsigned h = tile / tiles;
    const unsigned k = tile % tiles * ctl_k + 4 * (threadIdx.x % ctl_quads);
    const unsigned first = threadIdx.x / ctl_quads;
    const float *src = h == 0 ? a.cur : a.message;
    const size_t stride = h == 0 ? a.cur_stride : a.message_stride;
    ctl_tile t;
#pragma unroll
    for (unsigned j = 0; j < ctl_x_loads; j++) {
        const unsigned token = t0 + first + j * ctl_x_step;
        t.x[j] = token < a.tokens ? *reinterpret_cast<const float4 *>(src + token * stride + k)
                                  : float4{};
    }
#pragma unroll
    for (unsigned j = 0; j < ctl_w_loads; j++) {
        const unsigned row = first + j * ctl_x_step;
        t.w[j] = *reinterpret_cast<const float4 *>(a.down + static_cast<size_t>(row) * 2 * a.n +
                                                   static_cast<size_t>(h) * a.n + k);
    }
    return t;
}

// The tile into LDS, transposed (k-major), and its inputs' squares into sq (one a token).
__device__ void ctl_store(const ctl_tile &t, float (*xs)[ctl_xs_row], float (*ws)[ctl_ws_row],
                          pair_sum (&sq)[ctl_x_loads])
{
    const unsigned k = 4 * (threadIdx.x % ctl_quads);
    const unsigned first = threadIdx.x / ctl_quads;
#pragma unroll
    for (unsigned j = 0; j < ctl_x_loads; j++) {
        const unsigned token = first + j * ctl_x_step;
        xs[k][token] = t.x[j].x;
        xs[k + 1][token] = t.x[j].y;
        xs[k + 2][token] = t.x[j].z;
        xs[k + 3][token] = t.x[j].w;
        sq[j] = add_square(sq[j], t.x[j].x);
        sq[j] = add_square(sq[j], t.x[j].y);
        sq[j] = add_square(sq[j], t.x[j].z);
        sq[j] = add_square(sq[j], t.x[j].w);
    }
#pragma unroll
    for (unsigned j = 0; j < ctl_w_loads; j++) {
        const unsigned row = first + j * ctl_x_step;
        ws[k][row] = t.w[j].x;
        ws[k + 1][row] = t.w[j].y;
        ws[k + 2][row] = t.w[j].z;
        ws[k + 3][row] = t.w[j].w;
    }
}

// A tile's products of rows 4 rx.. with tokens 4 ty.., added to acc 32 at a time:
// one float over all 2304 products lost ~1e-5 (the batch kernel sums 9 a thread, then in a
// tree).
__device__ void ctl_products(const float (*xs)[ctl_xs_row], const float (*ws)[ctl_ws_row],
                             unsigned rx, unsigned ty, float (&acc)[ctl_tpt][4])
{
    const unsigned x0 = ctl_tpt * ty;
    const unsigned w0 = 4 * rx;
    for (unsigned k0 = 0; k0 < ctl_k; k0 += 32) {
        float part[ctl_tpt][4] = {};
        // ctl_step k's reads before their products: with a read then its products, each
        // read's latency was exposed (0.52 -> 0.48 ms a call with 32 tokens)
        for (unsigned k1 = k0; k1 < k0 + 32; k1 += ctl_step) {
            float4 x[ctl_step];
            float4 w4[ctl_step];
#pragma unroll
            for (unsigned k = 0; k < ctl_step; k++) {
                x[k] = *reinterpret_cast<const float4 *>(&xs[k1 + k][x0]);
                w4[k] = *reinterpret_cast<const float4 *>(&ws[k1 + k][w0]);
            }
#pragma unroll
            for (unsigned k = 0; k < ctl_step; k++) {
                const float w[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
#pragma unroll
                for (unsigned r = 0; r < 4; r++) {
                    part[0][r] += w[r] * x[k].x;
                    part[1][r] += w[r] * x[k].y;
                    part[2][r] += w[r] * x[k].z;
                    part[3][r] += w[r] * x[k].w;
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < ctl_tpt; j++) {
#pragma unroll
            for (unsigned r = 0; r < 4; r++) {
                acc[j][r] += part[j][r];
            }
        }
    }
}

// Thread (row group rx = i % 16, token group ty = i / 16): rows 4 rx.., tokens 4 ty..
__global__ __launch_bounds__(threads) void control_down_prefill_kernel(rf_loop_controller_args a)
{
    __shared__ __attribute__((aligned(16))) float xs[ctl_k][ctl_xs_row];
    __shared__ __attribute__((aligned(16))) float ws[ctl_k][ctl_ws_row];
    __shared__ float scale[2][ctl_tokens];
    const unsigned t0 = blockIdx.x * ctl_tokens;
    const unsigned rx = threadIdx.x % 16;
    const unsigned ty = threadIdx.x / 16;
    float acc[2][ctl_tpt][4] = {}; // [half][token][row]
    pair_sum sq[2][ctl_x_loads] = {};
    const unsigned tiles = a.n / ctl_k;
    ctl_tile next = ctl_fetch(a, t0, 0, tiles);
#pragma unroll
    for (unsigned h = 0; h < 2; h++) { // a constant half: acc[h] stays in registers
        for (unsigned k = 0; k < tiles; k++) {
            const unsigned tile = h * tiles + k;
            __syncthreads(); // the previous tile's products done
            ctl_store(next, xs, ws, sq[h]);
            __syncthreads();
            if (tile + 1 < 2 * tiles) {
                next = ctl_fetch(a, t0, tile + 1, tiles);
            }
            ctl_products(xs, ws, rx, ty, acc[h]);
        }
    }
    // each token's squares: the ctl_quads lanes that loaded it
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
#pragma unroll
        for (unsigned j = 0; j < ctl_x_loads; j++) {
            for (int offset = ctl_quads / 2; offset > 0; offset /= 2) {
                const pair_sum o = {__shfl_xor(sq[h][j].hi, offset, ctl_quads),
                                    __shfl_xor(sq[h][j].lo, offset, ctl_quads)};
                sq[h][j] = sq[h][j] + o;
            }
            if (threadIdx.x % ctl_quads == 0) {
                scale[h][threadIdx.x / ctl_quads + j * ctl_x_step] =
                    1.0f / sqrtf(divide(sq[h][j], static_cast<float>(a.n)) + a.eps);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < ctl_tpt; j++) {
        const unsigned t = ctl_tpt * ty + j;
        if (t0 + t >= a.tokens) {
            continue;
        }
        float *low = a.low + (static_cast<size_t>(t0 + t) * a.rank + size_t{4} * rx);
#pragma unroll
        for (unsigned r = 0; r < 4; r++) {
            low[r] = scale[0][t] * acc[0][j][r] + scale[1][t] * acc[1][j][r];
        }
    }
}

// control_up_body's update, every product and sum rounded.
__device__ float control_update(float cur, float msg, float dg, float df)
{
#pragma clang fp contract(off)
    const float kept = cur - tanhf(df) * cur;
    const float added = tanhf(dg) * msg;
    return kept + added;
}

// Up and update: a workgroup takes ctl_up_channels channels and ctl_up_tokens tokens, with the
// channels' gain and forget rows and the tokens' low in LDS, k-major. Thread i (i % 16, i / 16)
// takes channels c4 = 4 (i % 16).. and tokens t4 = 4 (i / 16)..: three float4 reads a k for 32
// products (a channel and 8 tokens a thread read 10 floats for 16: 0.64 ms a call); the update as
// control_up_body writes it.
constexpr unsigned ctl_up_channels = 64;
constexpr unsigned ctl_up_tokens = 64;
constexpr unsigned ctl_up_row = 64 + 4; // padded, rows stay 16-byte aligned

// Rows r0.. (64 of them, `count` real) of a row-major [rows][64] matrix into lds k-major.
__device__ void ctl_up_load(const float *src, size_t stride, unsigned r0, size_t count,
                            float (*lds)[ctl_up_row])
{
    for (unsigned i = threadIdx.x; i < 64 * control_rank / 4; i += threads) {
        const unsigned r = i / (control_rank / 4);
        const unsigned k = 4 * (i % (control_rank / 4));
        const float4 v = r0 + r < count
                             ? *reinterpret_cast<const float4 *>(src + (r0 + r) * stride + k)
                             : float4{};
        lds[k][r] = v.x;
        lds[k + 1][r] = v.y;
        lds[k + 2][r] = v.z;
        lds[k + 3][r] = v.w;
    }
}

__global__ __launch_bounds__(threads) void control_up_prefill_kernel(rf_loop_controller_args a)
{
    __shared__ __attribute__((aligned(16))) float gs[control_rank][ctl_up_row];
    __shared__ __attribute__((aligned(16))) float fs[control_rank][ctl_up_row];
    __shared__ __attribute__((aligned(16))) float ls[control_rank][ctl_up_row];
    const unsigned c0 = blockIdx.x * ctl_up_channels;
    const unsigned t0 = blockIdx.y * ctl_up_tokens;
    ctl_up_load(a.gain, control_rank, c0, a.n, gs);
    ctl_up_load(a.forget, control_rank, c0, a.n, fs);
    const unsigned c4 = 4 * (threadIdx.x % 16); // channels c4..
    const unsigned t4 = 4 * (threadIdx.x / 16); // tokens t4..
    // The update's inputs, a thread's 4 channels as float4s (n a multiple of 4: all 4 in or all
    // out), loaded before the products so that the loads overlap them.
    const unsigned channel = c0 + c4;
    float4 cur[4];
    float4 msg[4];
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const size_t t = t0 + t4 + j;
        const bool in = t < a.tokens && channel < a.n;
        const size_t tc = in ? t : 0;
        const unsigned cc = in ? channel : 0;
        cur[j] = *reinterpret_cast<const float4 *>(a.cur + tc * a.cur_stride + cc);
        msg[j] = *reinterpret_cast<const float4 *>(a.message + tc * a.message_stride + cc);
    }
    ctl_up_load(a.low, a.rank, t0, a.tokens, ls);
    __syncthreads();
    float dg[4][4] = {}; // [token][channel]
    float df[4][4] = {};
    // 8 at a time, then those sums (the batch kernel sums 4 a lane, then in a tree)
    for (unsigned k0 = 0; k0 < control_rank; k0 += 8) {
        float pg[4][4] = {};
        float pf[4][4] = {};
#pragma unroll
        for (unsigned k = k0; k < k0 + 8; k++) {
            const float4 g4 = *reinterpret_cast<const float4 *>(&gs[k][c4]);
            const float4 f4 = *reinterpret_cast<const float4 *>(&fs[k][c4]);
            const float4 l4 = *reinterpret_cast<const float4 *>(&ls[k][t4]);
            const float g[4] = {g4.x, g4.y, g4.z, g4.w};
            const float f[4] = {f4.x, f4.y, f4.z, f4.w};
            const float l[4] = {l4.x, l4.y, l4.z, l4.w};
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
#pragma unroll
                for (unsigned u = 0; u < 4; u++) {
                    pg[j][u] += g[u] * l[j];
                    pf[j][u] += f[u] * l[j];
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
#pragma unroll
            for (unsigned u = 0; u < 4; u++) {
                dg[j][u] += pg[j][u];
                df[j][u] += pf[j][u];
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const size_t t = t0 + t4 + j;
        if (t < a.tokens && channel < a.n) {
            *reinterpret_cast<float4 *>(a.out + t * a.n + channel) =
                float4{control_update(cur[j].x, msg[j].x, dg[j][0], df[j][0]),
                       control_update(cur[j].y, msg[j].y, dg[j][1], df[j][1]),
                       control_update(cur[j].z, msg[j].z, dg[j][2], df[j][2]),
                       control_update(cur[j].w, msg[j].w, dg[j][3], df[j][3])};
        }
    }
}

template <unsigned T>
void control_launch(const rf_loop_controller_args &a, unsigned chunks, hipStream_t stream)
{
    const unsigned down_x = groups_for(a.rank, control_down_rows);
    if (a.counters != nullptr && a.tokens <= RF_BATCH_MAX) {
        const unsigned up_groups = groups_for(a.n, control_up_channels);
        const unsigned norm_groups = a.norm_weight != nullptr ? a.tokens : 0;
        control_fused_kernel<T>
            <<<down_x * a.tokens + up_groups + norm_groups, threads, 0, stream>>>(a, down_x,
                                                                                  up_groups);
        return;
    }
    // counters or not; out 16-byte aligned for the up kernel's float4 stores
    if (a.tiled && a.tokens > RF_BATCH_MAX && a.n % ctl_k == 0 && aligned16(a.out)) {
        control_down_prefill_kernel<<<groups_for(a.tokens, ctl_tokens), threads, 0, stream>>>(a);
        control_up_prefill_kernel<<<dim3(groups_for(a.n, ctl_up_channels),
                                         groups_for(a.tokens, ctl_up_tokens)),
                                    threads, 0, stream>>>(a);
    } else {
        const unsigned per_row = a.tokens <= RF_BATCH_MAX ? 1 : RF_BATCH_MAX;
        control_down_kernel<<<dim3(groups_for(a.rank, control_down_rows),
                                   groups_for(a.tokens, per_row)),
                              threads, 0, stream>>>(a, per_row);
        control_up_kernel<T>
            <<<dim3(groups_for(a.n, control_up_channels), chunks), threads, 0, stream>>>(a);
    }
    if (a.norm_weight != nullptr) {
        rms_norm_kernel<true><<<a.tokens, threads, 0, stream>>>(a.out, a.norm_weight, a.n,
                                                                a.norm_eps, a.normed, a.normed16);
    }
}

} // namespace

namespace
{

// The arguments with their defaults filled in, and whether they are valid.
bool control_args(const rf_loop_controller_args &args, rf_loop_controller_args &a)
{
    a = args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    a.cur_stride = a.cur_stride > 0 ? a.cur_stride : a.n;
    a.message_stride = a.message_stride > 0 ? a.message_stride : a.n;
    return a.rank == control_rank && a.n != 0 && a.n <= RF_NORM_MAX_N && a.n % 4 == 0 &&
           a.tokens <= RF_TOKENS_MAX && a.cur_stride % 4 == 0 && a.message_stride % 4 == 0 &&
           aligned16(a.cur) && aligned16(a.message) && aligned16(a.down) && aligned16(a.low) &&
           aligned16(a.gain) && aligned16(a.forget) &&
           (a.norm_weight == nullptr || (a.normed != nullptr && a.normed != a.out));
}

template <unsigned T>
void control_set_launch(const control_set &s, unsigned count, hipStream_t stream)
{
    const rf_loop_controller_args &a = s.a[0];
    const unsigned down_x = groups_for(a.rank, control_down_rows);
    const unsigned up_groups = groups_for(a.n, control_up_channels);
    const unsigned norm_groups = a.norm_weight != nullptr ? a.tokens : 0;
    control_set_kernel<T>
        <<<count *(down_x * a.tokens + up_groups + norm_groups), threads, 0, stream>>>(
            s, count, down_x, up_groups, norm_groups);
}

} // namespace

extern "C" hipError_t rf_loop_controllers(const struct rf_loop_controller_args *args,
                                          uint32_t count, hipStream_t stream)
{
    if (count > RF_CONTROLLERS_MAX) {
        return hipErrorInvalidValue;
    }
    control_set s{};
    bool together = count > 1;
    for (uint32_t c = 0; c < count; c++) {
        if (!control_args(args[c], s.a[c])) {
            return hipErrorInvalidValue;
        }
        const rf_loop_controller_args &a = s.a[c];
        const rf_loop_controller_args &a0 = s.a[0];
        // one launch: counters each, one shape, the same phases
        together = together && a.counters != nullptr && a.tokens <= RF_BATCH_MAX &&
                   a.tokens == a0.tokens && a.n == a0.n &&
                   (a.norm_weight != nullptr) == (a0.norm_weight != nullptr);
        for (uint32_t e = 0; e < c; e++) {
            together = together && a.counters != s.a[e].counters;
        }
    }
    if (!together) {
        for (uint32_t c = 0; c < count; c++) {
            const hipError_t err = rf_loop_controller(&args[c], stream);
            if (err != hipSuccess) {
                return err;
            }
        }
        return hipSuccess;
    }
    static_assert(RF_BATCH_MAX == 8);
    switch (s.a[0].tokens) {
    case 1:
        control_set_launch<1>(s, count, stream);
        break;
    case 2:
        control_set_launch<2>(s, count, stream);
        break;
    case 3:
        control_set_launch<3>(s, count, stream);
        break;
    case 4:
        control_set_launch<4>(s, count, stream);
        break;
    case 5:
        control_set_launch<5>(s, count, stream);
        break;
    case 6:
        control_set_launch<6>(s, count, stream);
        break;
    case 7:
        control_set_launch<7>(s, count, stream);
        break;
    default:
        control_set_launch<8>(s, count, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_loop_controller(const struct rf_loop_controller_args *args,
                                         hipStream_t stream)
{
    rf_loop_controller_args a{};
    if (!control_args(*args, a)) {
        return hipErrorInvalidValue;
    }
    // workgroup row y takes tokens 8 y .. 8 y + 7, as a batch of its own would
    const unsigned chunks = groups_for(a.tokens, RF_BATCH_MAX);
    static_assert(RF_BATCH_MAX == 8);
    switch (std::min<uint32_t>(a.tokens, RF_BATCH_MAX)) {
    case 1:
        control_launch<1>(a, chunks, stream);
        break;
    case 2:
        control_launch<2>(a, chunks, stream);
        break;
    case 3:
        control_launch<3>(a, chunks, stream);
        break;
    case 4:
        control_launch<4>(a, chunks, stream);
        break;
    case 5:
        control_launch<5>(a, chunks, stream);
        break;
    case 6:
        control_launch<6>(a, chunks, stream);
        break;
    case 7:
        control_launch<7>(a, chunks, stream);
        break;
    default:
        control_launch<8>(a, chunks, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_clip(float *x, const float *scale, uint32_t heads, uint32_t dim,
                              float threshold, float tau, hipStream_t stream)
{
    if (!(threshold > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dim == 0) {
        return hipSuccess;
    }
    clip_kernel<<<groups_for(heads, waves_per_group), threads, 0, stream>>>(x, scale, heads, dim,
                                                                            threshold, tau);
    return hipGetLastError();
}

extern "C" hipError_t rf_short_conv(const rf_conv_args *args, hipStream_t stream)
{
    rf_conv_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    const bool parallel = a.tokens > RF_BATCH_MAX;
    if ((a.taps != nullptr && (a.heads == 0 || a.channels % a.heads != 0)) ||
        a.tokens > (a.backup != nullptr ? uint32_t{RF_BATCH_MAX} : uint32_t{RF_TOKENS_MAX}) ||
        (parallel && a.y == a.x)) {
        return hipErrorInvalidValue;
    }
    if (a.channels == 0) {
        return hipSuccess;
    }
    a.per_head = a.taps != nullptr ? a.channels / a.heads : 1;
    if (a.taps_stride == 0) {
        a.taps_stride = static_cast<size_t>(a.heads) * 4;
    }
    if (a.sum != nullptr && (a.taps != nullptr || a.base == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (a.picked != nullptr && (a.sum == nullptr || a.expert_weights == nullptr || a.n_used == 0 ||
                                a.y == nullptr || parallel)) {
        return hipErrorInvalidValue;
    }
    if (parallel) {
        const dim3 grid(groups_for(a.channels, threads),
                        groups_for(a.tokens, conv_tokens_per_group));
        short_conv_parallel_kernel<<<grid, threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (a.picked != nullptr) {
        short_conv_experts_kernel<<<groups_for(a.channels, wave), threads, 0, stream>>>(a);
    } else if (a.sum != nullptr) {
        short_conv_add_kernel<<<groups_for(a.channels, threads), threads, 0, stream>>>(a);
    } else {
        short_conv_kernel<<<groups_for(a.channels, threads), threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_conv_rollback(float *history, const float *backup, size_t channels,
                                       uint32_t accepted, hipStream_t stream)
{
    if (accepted > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    if (channels == 0) {
        return hipSuccess;
    }
    conv_rollback_kernel<<<groups_for(channels, threads), threads, 0, stream>>>(history, backup,
                                                                                channels, accepted);
    return hipGetLastError();
}

extern "C" hipError_t rf_store_kv(const float *k, const float *v, uint32_t width, uint16_t *k_cache,
                                  uint16_t *v_cache, uint32_t pos, hipStream_t stream)
{
    if (width == 0) {
        return hipSuccess;
    }
    const size_t offset = static_cast<size_t>(pos) * width;
    store_kv_kernel<<<groups_for(width, threads), threads, 0, stream>>>(
        k, v, width, k_cache + offset, v_cache + offset);
    return hipGetLastError();
}

extern "C" hipError_t rf_attention_prep(const rf_attention_prep_args *args, hipStream_t stream)
{
    rf_attention_prep_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    const bool out_of_place = a.k_in != nullptr;
    if (!(a.qk_threshold > 0.0f) || !(a.rel_threshold > 0.0f) || a.n_rel > RF_HEAD_DIM ||
        a.heads == 0 || a.heads_kv == 0 || out_of_place != (a.v_in != nullptr) ||
        (out_of_place &&
         (a.k_in == a.k || a.v_in == a.v || a.k_backup != nullptr || a.v_backup != nullptr)) ||
        a.tokens > (out_of_place ? uint32_t{RF_TOKENS_MAX} : uint32_t{RF_BATCH_MAX}) ||
        (a.tokens > RF_BATCH_MAX && a.tau_tokens == nullptr)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(2 * (a.heads + a.heads_kv),
                    out_of_place ? groups_for(a.tokens, RF_BATCH_MAX) : 1);
    attention_prep_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

namespace
{

uint32_t attention_chunks(uint32_t keys)
{
    return (keys + attention_chunk - 1) / attention_chunk;
}

} // namespace

extern "C" size_t rf_attention_scratch(uint32_t n_head, uint32_t max_keys, uint32_t queries)
{
    const uint32_t q = queries > 0 ? queries : 1;
    return static_cast<size_t>(q) * n_head * (attention_chunks(max_keys + q - 1) + 1) *
           attention_partial;
}

namespace
{

// Query t0 on of a, as the first of its own batch.
rf_attention_args attention_from(const rf_attention_args &a, uint32_t t0)
{
    rf_attention_args b = a;
    const size_t heads = static_cast<size_t>(t0) * a.n_head;
    b.n_keys += t0;
    b.q += heads * RF_HEAD_DIM;
    b.rel += heads * a.n_rel;
    b.sink += heads;
    b.out += heads * RF_HEAD_DIM;
    if (a.gate != nullptr) {
        b.gate += heads * RF_HEAD_DIM;
        b.gated += heads * RF_HEAD_DIM;
    }
    return b;
}

// The chunks from the first query's oldest key to the newest key of query `queries` - 1.
attention_plan plan_for(const rf_attention_args &a, uint32_t queries)
{
    const uint32_t lo = a.window > 0 && a.n_keys > a.window ? a.n_keys - a.window : 0;
    const uint32_t hi = a.n_keys + queries - 1;
    return {lo / attention_chunk, (hi - 1) / attention_chunk - lo / attention_chunk + 1};
}

bool plan_fits(const rf_attention_args &a, uint32_t queries, const attention_plan &plan)
{
    return static_cast<size_t>(queries) * a.n_head * plan.chunks * attention_partial <=
           a.scratch_floats;
}

constexpr unsigned early_groups = 128; // 3 per CU on gfx1151: a loss at 88, a gain from 128

// Up to RF_BATCH_MAX queries.
hipError_t attention_batch(const rf_attention_args &a, uint32_t queries, hipStream_t stream)
{
    attention_plan plan = plan_for(a, queries);
    if (!plan_fits(a, queries, plan)) {
        return hipErrorInvalidValue;
    }
    // One chunk makes one workgroup per KV head: then one per token too, each reading the keys
    // (cheaper than the single workgroup's latency: 55.1 against 57.9 ms for a batch of 8 at
    // position 64; splitting at 2 to 5 chunks was slower)
    const bool split = queries > 1 && plan.chunks == 1;
    if (split) {
        attention_kernel<1>
            <<<dim3(a.n_head_kv, plan.chunks, queries), threads, 0, stream>>>(a, plan);
        return hipGetLastError();
    }
    // two-tier: the old keys (before every query's newest `recent`, past the bias) on their own
    uint32_t old_chunks = 0;
    if (a.scores != nullptr && a.window == 0 && a.ring == 0) {
        const uint32_t reach = a.recent > a.extent ? a.recent : a.extent;
        old_chunks = a.n_keys > reach ? (a.n_keys - reach) / attention_chunk : 0;
    }
    if (old_chunks > 0) {
        const dim3 sparse_grid(a.n_head_kv, (old_chunks + sparse_chunks - 1) / sparse_chunks);
        switch (queries) {
        case 1:
            sparse_attention_kernel<1><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 2:
            sparse_attention_kernel<2><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 3:
            sparse_attention_kernel<3><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 4:
            sparse_attention_kernel<4><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 5:
            sparse_attention_kernel<5><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 6:
            sparse_attention_kernel<6><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 7:
            sparse_attention_kernel<7><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        default:
            sparse_attention_kernel<8><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        }
        plan.first = old_chunks;
    }
    const dim3 grid(a.n_head_kv, plan.chunks - plan.first);
    // Values loaded with the keys when the workgroups fill the GPU: at 30000 keys, 748 -> 660 us
    // a layer; with 8 to 40 workgroups slower (a guess: their latency chains are the limit).
    const bool early = a.scores == nullptr && grid.x * grid.y >= early_groups;
    switch (queries) {
    case 1:
        if (early) {
            attention_kernel<1, true><<<grid, threads, 0, stream>>>(a, plan);
        } else {
            attention_kernel<1><<<grid, threads, 0, stream>>>(a, plan);
        }
        break;
    case 2:
        attention_kernel<2><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 3:
        attention_kernel<3><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 4:
        attention_kernel<4><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 5:
        attention_kernel<5><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 6:
        attention_kernel<6><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 7:
        attention_kernel<7><<<grid, threads, 0, stream>>>(a, plan);
        break;
    default:
        attention_kernel<8><<<grid, threads, 0, stream>>>(a, plan);
        break;
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_attention(const rf_attention_args *args, hipStream_t stream)
{
    const rf_attention_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.n_keys == 0 || queries > RF_TOKENS_MAX ||
        a.n_keys + queries - 1 > RF_ATTENTION_MAX_KEYS || a.n_head_kv == 0 ||
        a.n_head != attention_group * a.n_head_kv || a.n_rel > attention_max_rel ||
        a.scratch == nullptr || a.counters == nullptr ||
        (a.scores != nullptr && (queries > RF_BATCH_MAX || a.threshold == nullptr ||
                                 a.scores_stride < a.n_keys + queries - 1)) ||
        (a.tail != nullptr && a.scores == nullptr) || a.out == nullptr || a.gated16 != nullptr ||
        (a.ring > 0 && (a.window == 0 || a.ring < a.window + queries - 1))) {
        return hipErrorInvalidValue;
    }
    if (queries <= RF_BATCH_MAX) {
        return attention_batch(a, queries, stream);
    }
    // Groups of RF_BATCH_MAX side by side (grid z), each as a batch of its own; as many to a
    // launch as the counters and scratch hold. Then the rest as a batch.
    const uint32_t full = queries / RF_BATCH_MAX * RF_BATCH_MAX;
    for (uint32_t t0 = 0; t0 < full;) {
        const rf_attention_args b = attention_from(a, t0);
        uint32_t groups = (full - t0) / RF_BATCH_MAX;
        groups = groups < RF_ATTENTION_GROUPS ? groups : uint32_t{RF_ATTENTION_GROUPS};
        attention_plan plan = plan_for(b, groups * RF_BATCH_MAX);
        while (groups > 1 && !plan_fits(b, groups * RF_BATCH_MAX, plan)) {
            groups--;
            plan = plan_for(b, groups * RF_BATCH_MAX);
        }
        if (!plan_fits(b, groups * RF_BATCH_MAX, plan)) {
            return hipErrorInvalidValue;
        }
        attention_kernel<RF_BATCH_MAX>
            <<<dim3(a.n_head_kv, plan.chunks, groups), threads, 0, stream>>>(b, plan);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            return e;
        }
        t0 += groups * RF_BATCH_MAX;
    }
    return full < queries ? attention_batch(attention_from(a, full), queries - full, stream)
                          : hipSuccess;
}

extern "C" hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                     hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_add(const float *a, const float *b, uint32_t n, float *out,
                             hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    add_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, b, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_router(const float *logits, const float *bias, uint32_t n_expert,
                                uint32_t n_used, uint32_t tokens, float *probs, int32_t *ids,
                                float *norm, hipStream_t stream)
{
    if (n_expert == 0 || n_expert > router_max_experts || n_used == 0 || n_used > router_max_used ||
        n_used > n_expert || tokens == 0 || tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    router_kernel<<<tokens, router_max_experts, 0, stream>>>(logits, bias, n_expert, n_used, probs,
                                                             ids, norm);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_group(const int32_t *ids, uint32_t n_picks, rf_moe_groups *groups,
                                   hipStream_t stream)
{
    if (n_picks > RF_MOE_MAX_PICKS || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    group_kernel<<<1, RF_MOE_MAX_PICKS, 0, stream>>>(ids, n_picks, groups);
    return hipGetLastError();
}

extern "C" hipError_t rf_router_f32(const rf_router_f32_args *args, hipStream_t stream)
{
    rf_router_f32_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    a.x_stride = a.x_stride > 0 ? a.x_stride : a.k;
    if (a.n_expert == 0 || a.n_expert > router_max_experts || a.n_used == 0 ||
        a.n_used > router_max_used || a.n_used > a.n_expert || a.k % 4 != 0 ||
        a.x_stride % 4 != 0 || a.tokens > RF_TOKENS_MAX ||
        (a.groups != nullptr && a.tokens * a.n_used > RF_MOE_MAX_PICKS) || !aligned16(a.weights) ||
        !aligned16(a.x) || a.counter == nullptr) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(a.n_expert, router_waves), groups_for(a.tokens, RF_BATCH_MAX));
    router_f32_kernel<<<grid, router_max_experts, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_scale(const float *x, uint32_t n, float s, float *out, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    scale_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, s, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_softcap(float *x, uint32_t n, float cap, hipStream_t stream)
{
    if (!(cap > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    softcap_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, 1.0f / cap, cap);
    return hipGetLastError();
}

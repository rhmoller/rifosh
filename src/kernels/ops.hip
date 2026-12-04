// The small kernels of a layer visit (rf_ops.h). Written for correctness and for llama.cpp's
// rounding order first; most move little data. The Q6_K and F32 matvecs read real weights
// (the output projection, the router, the loop controllers) and will want tuning later.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include "rf_ops.h"

#include <hip/hip_runtime.h>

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

__device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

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

// Adds a float term to the sum.
__device__ pair_sum wave_sum(pair_sum v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        const pair_sum other = {__shfl_xor(v.hi, static_cast<int>(offset), static_cast<int>(wave)),
                                __shfl_xor(v.lo, static_cast<int>(offset), static_cast<int>(wave))};
        v = v + other;
    }
    return v;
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

// group_sum for S values at once: one pair of barriers instead of S.
template <unsigned S, typename T> __device__ void group_sum_each(T (&v)[S])
{
    __shared__ T partial[waves_per_group][S];
#pragma unroll
    for (unsigned s = 0; s < S; s++) {
        v[s] = wave_sum(v[s]);
    }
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

__device__ float group_max(float v)
{
    __shared__ float partial[waves_per_group];
    v = wave_max(v);
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;
    }
    __syncthreads();
    float m = partial[0];
    for (unsigned i = 1; i < waves_per_group; i++) {
        m = fmaxf(m, partial[i]);
    }
    __syncthreads();
    return m;
}

__device__ float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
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

// rms_norm of one row by a whole workgroup (rms_norm_kernel, and the per-head V norm of
// attention_prep_kernel). out may be row.
template <bool weighted>
__device__ void rms_norm_row(const float *row, const float *weight, uint32_t n, float eps,
                             float *out)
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
            out[i] = weighted ? s * w[j] : s;
        }
    }
}

template <bool weighted>
__global__ __launch_bounds__(threads) void rms_norm_kernel(const float *x, const float *weight,
                                                           uint32_t n, float eps, float *y)
{
    rms_norm_row<weighted>(x + static_cast<size_t>(blockIdx.x) * n, weight, n, eps,
                           y + static_cast<size_t>(blockIdx.x) * n);
}

// --- Dense matvecs ---------------------------------------------------------------------------

// One wave per row.
// One row of an F32 matvec by one wave; lane 0 gets the sum.
__device__ float matvec_f32_row(const float *weights, uint32_t k, const float *x, unsigned row,
                                unsigned lane)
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
// i = 0..3: the four values one ql/qh byte pair encodes in each half (rf_quant.h).
__global__ __launch_bounds__(threads) void matvec_q6_k_kernel(const uint8_t *weights, uint32_t rows,
                                                              uint32_t blocks, const float *x,
                                                              float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned l = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const uint8_t *block = weights + static_cast<size_t>(row) * blocks * q6_k_block_bytes;
    const float *in = x;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks; b++) {
        const auto d_bits =
            static_cast<uint16_t>(block[208] | static_cast<unsigned>(block[209]) << 8);
        const float d = half_bits_to_float(d_bits);
        const unsigned is = l / 16;
#pragma unroll
        for (unsigned n = 0; n < 2; n++) {
            const uint8_t *low = block + static_cast<size_t>(64 * n);
            const unsigned h = block[128 + 32 * n + l];
            const auto *sc =
                reinterpret_cast<const int8_t *>(block + 192 + static_cast<size_t>(8 * n));
            const unsigned lo0 = low[l];
            const unsigned lo1 = low[l + 32];
            const int q0 = static_cast<int>((lo0 & 15U) | (h & 3U) << 4) - 32;
            const int q1 = static_cast<int>((lo1 & 15U) | ((h >> 2) & 3U) << 4) - 32;
            const int q2 = static_cast<int>((lo0 >> 4) | ((h >> 4) & 3U) << 4) - 32;
            const int q3 = static_cast<int>((lo1 >> 4) | (h >> 6) << 4) - 32;
            const float *xs = in + static_cast<size_t>(128 * n + l);
            acc += d * static_cast<float>(sc[is]) * static_cast<float>(q0) * xs[0];
            acc += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q1) * xs[32];
            acc += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q2) * xs[64];
            acc += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q3) * xs[96];
        }
        block += q6_k_block_bytes;
        in += 256;
    }
    acc = wave_sum(acc);
    if (l == 0) {
        y[row] = acc;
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

// The same row through rms_norm_row's arithmetic (zeros past n), then stored.
__device__ void norm_registers(const float (&v)[norm_per_thread], const float *w, uint32_t n,
                               float eps, float *out)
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
            out[i] = w != nullptr ? s * w[i] : s;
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
    float *o = out + static_cast<size_t>(blockIdx.x) * n;

    float x[S][mix_per_thread];
    float qv[mix_per_thread];
#pragma unroll
    for (unsigned j = 0; j < mix_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool in = i < n;
        qv[j] = in ? q[i] : 0.0f;
#pragma unroll
        for (unsigned s = 0; s < S; s++) {
            x[s][j] = in ? states.state[s][i] : 0.0f;
        }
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
        norm_registers(mixed, norm_after.weight[blockIdx.x], n, norm_after.eps, o);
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

__global__ __launch_bounds__(threads) void control_down_kernel(const float *cur,
                                                               const float *message, const float *w,
                                                               uint32_t n, uint32_t rank, float eps,
                                                               float *low)
{
    float4 x[2][control_quads];
    pair_sum squares[2] = {};
    control_inputs(cur, message, n / 4, x, squares);
    const unsigned first = blockIdx.x * control_down_rows;
    float4 wv[control_down_rows][2][control_quads];
    control_rows(w, first, rank, n, wv); // in flight during the reduction
    group_sum_each(squares);
    control_normalize(x, squares, n, eps);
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
            if (first + r < rank) {
                low[first + r] = dot[r];
            }
        }
    }
}

// Up and update: gain = W_gain low and forget = W_forget low (n x 64 each), then
//   out = (cur - tanh(forget) * cur) + tanh(gain) * message
// with every product and sum rounded, as ggml's separate ops round them. A half-wave takes a
// channel: its 16 lanes read one float4 of each 64-float row. Each thread does
// control_up_steps channels' worth, all loads in flight together.
constexpr unsigned control_rank = 64;
constexpr unsigned control_up_steps = CONTROL_UP_STEPS;
constexpr unsigned control_up_channels = threads / 16 * control_up_steps; // per workgroup

__global__ __launch_bounds__(threads) void control_up_kernel(const float *cur, const float *message,
                                                             const float *low, const float *gain_w,
                                                             const float *forget_w, uint32_t n,
                                                             float *out)
{
    const unsigned lane = threadIdx.x % 16;
    const unsigned half_wave = threadIdx.x / 16;
    const float4 l = reinterpret_cast<const float4 *>(low)[lane];
    float4 g[control_up_steps];
    float4 f[control_up_steps];
#pragma unroll
    for (unsigned u = 0; u < control_up_steps; u++) {
        const unsigned channel = blockIdx.x * control_up_channels + u * (threads / 16) + half_wave;
        const bool in = channel < n;
        const size_t at = static_cast<size_t>(channel) * (control_rank / 4) + lane;
        g[u] = in ? reinterpret_cast<const float4 *>(gain_w)[at] : float4{};
        f[u] = in ? reinterpret_cast<const float4 *>(forget_w)[at] : float4{};
    }
#pragma unroll
    for (unsigned u = 0; u < control_up_steps; u++) {
        float dg = g[u].x * l.x + g[u].y * l.y + g[u].z * l.z + g[u].w * l.w;
        float df = f[u].x * l.x + f[u].y * l.y + f[u].z * l.z + f[u].w * l.w;
        for (int offset = 8; offset > 0; offset /= 2) {
            dg += __shfl_xor(dg, offset, 16);
            df += __shfl_xor(df, offset, 16);
        }
        const unsigned channel = blockIdx.x * control_up_channels + u * (threads / 16) + half_wave;
        if (lane == 0 && channel < n) {
#pragma clang fp contract(off)
            const float c = cur[channel];
            const float kept = c - tanhf(df) * c;
            const float added = tanhf(dg) * message[channel];
            out[channel] = kept + added;
        }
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

// Channel c of graph::convolve (rf_short_conv). Returns y[c]; x and y may alias.
__device__ float conv_channel(const float *x, const float *weight, const float *taps,
                              uint32_t per_head, float *history, unsigned c, float inv_scale)
{
    float *h = history + static_cast<size_t>(c) * 3;
    const float cur = x[c];
    const float w[4] = {h[0], h[1], h[2], cur};
    const float *k = weight + static_cast<size_t>(c) * 4;
    float s = 0.0f;
    for (unsigned j = 0; j < 4; j++) {
        s += w[j] * k[j];
    }
    if (taps != nullptr) {
        const float *t = taps + static_cast<size_t>(c / per_head) * 4;
        for (unsigned lag = 0; lag < 4; lag++) {
            s = s + w[3 - lag] * t[lag];
        }
    }
    h[0] = w[1];
    h[1] = w[2];
    h[2] = cur;
    return (cur + s) * inv_scale;
}

__global__ void short_conv_kernel(const float *x, const float *weight, const float *taps,
                                  uint32_t per_head, float *history, uint32_t channels,
                                  float inv_scale, float *y)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        y[c] = conv_channel(x, weight, taps, per_head, history, c, inv_scale);
    }
}

__global__ void short_conv_add_kernel(const float *x, const float *weight, float *history,
                                      uint32_t channels, float inv_scale, float *y,
                                      const float *base, float *sum)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        const float out = conv_channel(x, weight, nullptr, 1, history, c, inv_scale);
        y[c] = out;
        {
            // As add_kernel: the convolution's last multiply is rounded first. Contraction
            // would fuse it into this add (it did: the test caught it).
#pragma clang fp contract(off)
            sum[c] = base[c] + out;
        }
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
// K or V head h of rf_attention_prep: convolution, then clip (K) or rms_norm (V), then the
// f16 store.
__device__ void prep_kv_head(const rf_attention_prep_args &a, bool value, unsigned h)
{
    constexpr uint32_t dim = RF_HEAD_DIM;
    float *x = value ? a.v : a.k;
    const unsigned c = h * dim + threadIdx.x;
    if (threadIdx.x < dim) {
        x[c] = conv_channel(x, value ? a.v_conv : a.k_conv, value ? a.v_taps : a.k_taps, dim,
                            value ? a.v_history : a.k_history, c, a.conv_scale);
    }
    __syncthreads();
    float *head = x + static_cast<size_t>(h) * dim;
    if (value) {
        rms_norm_row<false>(head, nullptr, dim, a.v_eps, head);
    } else if (threadIdx.x < wave) {
        clip_row(head, nullptr, dim, threadIdx.x, a.qk_threshold, 1.0f);
    }
    uint16_t *cache = value ? a.v_cache : a.k_cache;
    if (cache != nullptr) {
        __syncthreads();
        if (threadIdx.x < dim) {
            cache[c] = float_to_half_bits(x[c]);
        }
    }
}

// rf_attention_prep: one workgroup per head of each part, in the order q, k, v, rel. Each part
// runs the same device code as its own kernel did, so the results are the same bits.
__global__ __launch_bounds__(threads) void attention_prep_kernel(rf_attention_prep_args a)
{
    const unsigned lane = threadIdx.x % wave;
    const bool first_wave = threadIdx.x < wave;
    const unsigned b = blockIdx.x;
    constexpr uint32_t dim = RF_HEAD_DIM;
    if (b < a.heads) { // q
        if (first_wave) {
            clip_row(a.q + static_cast<size_t>(b) * dim, a.q_scale + static_cast<size_t>(b) * dim,
                     dim, lane, a.qk_threshold, a.tau);
        }
    } else if (b < a.heads + 2 * a.heads_kv) { // k, then v
        const unsigned h = b - a.heads;
        prep_kv_head(a, h >= a.heads_kv, h % a.heads_kv);
    } else if (first_wave) { // rel
        const unsigned h = b - a.heads - 2 * a.heads_kv;
        clip_row(a.rel + static_cast<size_t>(h) * a.n_rel,
                 a.rel_scale + static_cast<size_t>(h) * a.n_rel, a.n_rel, lane, a.rel_threshold,
                 a.tau);
    }
}

// --- Attention -------------------------------------------------------------------------------

// One workgroup per query head. Dynamic LDS: n_keys logits.
__global__ __launch_bounds__(threads) void attention_kernel(rf_attention_args a)
{
    extern __shared__ float key_logits[];
    __shared__ float q[RF_HEAD_DIM];
    __shared__ float rel[32];
    __shared__ float out_half[2][RF_HEAD_DIM];

    const unsigned h = blockIdx.x;
    const unsigned kv = h / (a.n_head / a.n_head_kv);
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * RF_HEAD_DIM;
    for (unsigned i = threadIdx.x; i < RF_HEAD_DIM; i += threads) {
        q[i] = a.q[static_cast<size_t>(h) * RF_HEAD_DIM + i];
    }
    // The launcher allows n_rel <= 32; the bound is repeated for the analyzer.
    for (unsigned i = threadIdx.x; i < a.n_rel && i < 32; i += threads) {
        rel[i] = a.rel[static_cast<size_t>(h) * a.n_rel + i];
    }
    __syncthreads();

    const float sink = a.sink[h];
    const unsigned pos = a.n_keys - 1;
    float m = 0.0f; // the zero sink logit takes part in the max
    for (unsigned j = threadIdx.x; j < a.n_keys; j += threads) {
        const unsigned d = pos - j;
        if (a.window > 0 && d >= a.window) {
            key_logits[j] = -INFINITY;
            continue;
        }
        float table = 0.0f;
        if (d < a.extent) {
            const float *b = a.rel_bias + static_cast<size_t>(d) * a.n_rel;
            for (unsigned r = 0; r < a.n_rel; r++) {
                table += b[r] * rel[r];
            }
        }
        const float bias = table - sink;
        const uint16_t *k = a.k_cache + j * row_width + static_cast<size_t>(kv) * RF_HEAD_DIM;
        float dot = 0.0f;
        for (unsigned i = 0; i < RF_HEAD_DIM; i++) {
            dot += half_bits_to_float(k[i]) * q[i];
        }
        const float l = dot * a.scale + bias;
        key_logits[j] = l;
        m = fmaxf(m, l);
    }
    m = group_max(m);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < a.n_keys; j += threads) {
        const float p = expf(key_logits[j] - m); // exp(-inf) = 0 for skipped keys
        key_logits[j] = p;
        sum += p;
    }
    sum = group_sum(sum) + expf(-m);

    // Threads 0..127 take the even keys, 128..255 the odd ones, one output dimension each.
    const unsigned dim = threadIdx.x % RF_HEAD_DIM;
    const unsigned part = threadIdx.x / RF_HEAD_DIM;
    float acc = 0.0f;
    for (unsigned j = part; j < a.n_keys; j += 2) {
        const float p = key_logits[j];
        if (p != 0.0f) {
            const uint16_t *v = a.v_cache + j * row_width + static_cast<size_t>(kv) * RF_HEAD_DIM;
            acc += p * half_bits_to_float(v[dim]);
        }
    }
    out_half[part][dim] = acc;
    __syncthreads();
    if (threadIdx.x < RF_HEAD_DIM) {
        const size_t at = static_cast<size_t>(h) * RF_HEAD_DIM + dim;
        const float o = (out_half[0][dim] + out_half[1][dim]) / sum;
        a.out[at] = o;
        if (a.gate != nullptr) {
            a.gated[at] = o * sigmoid(a.gate[at]); // as mul_sigmoid_kernel
        }
    }
}

// --- Router ----------------------------------------------------------------------------------

constexpr unsigned router_max_experts = 256;
constexpr unsigned router_max_used = 32;

// The router for threads e < n_expert of one workgroup of at least n_expert threads.
// With scaled, also scaled[i] = norm[i] * scale (ggml_scale).
__device__ void route(const float *logits, const float *bias, uint32_t n_expert, uint32_t n_used,
                      float *probs, int32_t *ids, float *norm, float scale, float *scaled)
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

__global__ __launch_bounds__(router_max_experts) void router_kernel(const float *logits,
                                                                    const float *bias,
                                                                    uint32_t n_expert,
                                                                    uint32_t n_used, float *probs,
                                                                    int32_t *ids, float *norm)
{
    route(logits, bias, n_expert, n_used, probs, ids, norm, 1.0f, nullptr);
}

// rf_router_f32: the logits as matvec_f32_kernel computes them (a wave per row), then the
// last workgroup to finish runs the router. router_waves rows per workgroup spread the
// 1.2 MB of weights over more CUs than matvec_f32_kernel's 8.
constexpr unsigned router_waves = 4;

__global__ __launch_bounds__(router_max_experts) void router_f32_kernel(rf_router_f32_args a)
{
    const unsigned row = blockIdx.x * router_waves + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (threadIdx.x < router_waves * wave && row < a.n_expert) {
        const float acc = matvec_f32_row(a.weights, a.k, a.x, row, lane);
        if (lane == 0) {
            a.logits[row] = acc;
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(a.counter, 1U) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    route(a.logits, a.bias, a.n_expert, a.n_used, a.probs, a.ids, a.norm, a.scale, a.scaled);
    if (threadIdx.x == 0) {
        *a.counter = 0; // for the next launch
    }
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
        rms_norm_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y);
    } else {
        rms_norm_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y);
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

extern "C" hipError_t rf_matvec_q6_k(const uint8_t *weights, uint32_t rows, uint32_t k,
                                     const float *x, float *y, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_q6_k_kernel<<<groups_for(rows, waves_per_group), threads, 0, stream>>>(weights, rows,
                                                                                  k / 256, x, y);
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
    mix_kernel<S, normed>
        <<<n_queries, threads, 0, stream>>>(states, query, n, eps, scale, norm, out);
}

template <bool normed>
hipError_t launch_mix(const rf_mix_states &states, const float *query, uint32_t n_queries,
                      uint32_t n, float eps, float scale, const rf_norm_after &norm, float *out,
                      hipStream_t stream)
{
    if (states.count == 0 || states.count > RF_MIX_MAX_STATES || n > mix_per_thread * threads ||
        (normed && n_queries > RF_MIX_MAX_COLUMNS)) {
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

extern "C" hipError_t rf_loop_controller(const struct rf_loop_controller_args *a,
                                         hipStream_t stream)
{
    const auto aligned = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (a->rank != control_rank || a->n == 0 || a->n > RF_NORM_MAX_N || a->n % 4 != 0 ||
        !aligned(a->cur) || !aligned(a->message) || !aligned(a->down) || !aligned(a->low) ||
        !aligned(a->gain) || !aligned(a->forget)) {
        return hipErrorInvalidValue;
    }
    control_down_kernel<<<groups_for(a->rank, control_down_rows), threads, 0, stream>>>(
        a->cur, a->message, a->down, a->n, a->rank, a->eps, a->low);
    control_up_kernel<<<groups_for(a->n, control_up_channels), threads, 0, stream>>>(
        a->cur, a->message, a->low, a->gain, a->forget, a->n, a->out);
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

extern "C" hipError_t rf_short_conv(const float *x, const float *weight, const float *taps,
                                    uint32_t heads, float *history, uint32_t channels,
                                    float inv_scale, float *y, hipStream_t stream)
{
    if (taps != nullptr && (heads == 0 || channels % heads != 0)) {
        return hipErrorInvalidValue;
    }
    if (channels == 0) {
        return hipSuccess;
    }
    const uint32_t per_head = taps != nullptr ? channels / heads : 1;
    short_conv_kernel<<<groups_for(channels, threads), threads, 0, stream>>>(
        x, weight, taps, per_head, history, channels, inv_scale, y);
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
    const rf_attention_prep_args &a = *args;
    if (!(a.qk_threshold > 0.0f) || !(a.rel_threshold > 0.0f) || a.n_rel > RF_HEAD_DIM ||
        a.heads == 0 || a.heads_kv == 0) {
        return hipErrorInvalidValue;
    }
    attention_prep_kernel<<<2 * (a.heads + a.heads_kv), threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_attention(const rf_attention_args *args, hipStream_t stream)
{
    const rf_attention_args &a = *args;
    if (a.n_keys == 0 || a.n_keys > RF_ATTENTION_MAX_KEYS || a.n_head == 0 || a.n_head_kv == 0 ||
        a.n_head % a.n_head_kv != 0 || a.n_rel > 32) {
        return hipErrorInvalidValue;
    }
    attention_kernel<<<a.n_head, threads, a.n_keys * sizeof(float), stream>>>(a);
    return hipGetLastError();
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
                                uint32_t n_used, float *probs, int32_t *ids, float *norm,
                                hipStream_t stream)
{
    if (n_expert == 0 || n_expert > router_max_experts || n_used == 0 || n_used > router_max_used ||
        n_used > n_expert) {
        return hipErrorInvalidValue;
    }
    router_kernel<<<1, router_max_experts, 0, stream>>>(logits, bias, n_expert, n_used, probs, ids,
                                                        norm);
    return hipGetLastError();
}

extern "C" hipError_t rf_router_f32(const rf_router_f32_args *args, hipStream_t stream)
{
    const rf_router_f32_args &a = *args;
    if (a.n_expert == 0 || a.n_expert > router_max_experts || a.n_used == 0 ||
        a.n_used > router_max_used || a.n_used > a.n_expert || a.k % 4 != 0 ||
        !aligned16(a.weights) || !aligned16(a.x) || a.counter == nullptr) {
        return hipErrorInvalidValue;
    }
    router_f32_kernel<<<groups_for(a.n_expert, router_waves), router_max_experts, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_short_conv_add(const float *x, const float *weight, float *history,
                                        uint32_t channels, float inv_scale, float *y,
                                        const float *base, float *sum, hipStream_t stream)
{
    if (channels == 0) {
        return hipSuccess;
    }
    short_conv_add_kernel<<<groups_for(channels, threads), threads, 0, stream>>>(
        x, weight, history, channels, inv_scale, y, base, sum);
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

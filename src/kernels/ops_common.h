#ifndef RF_KERNELS_OPS_COMMON_H
#define RF_KERNELS_OPS_COMMON_H

// What the small kernels of either model share (Inkling's through inkling_common.h, Qwen4's
// through qwen4_common.h): workgroup shape, reductions (with pair_sum, a float sum carried as
// two floats), half conversions and the rms_norm of a row. In an anonymous namespace, as when
// they were one file: each kernel file gets its own copy, and the compiler sees the same
// internal functions it saw then (the same code, kernel by kernel).
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include "device.h"
#include "f32_rounded.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using rf_device::wave;
constexpr unsigned threads = 256;
constexpr unsigned waves_per_group = threads / wave;

using rf_device::float_to_half_bits;
using rf_device::half_bits_to_float;
using rf_device::order_key;
using rf_device::sigmoid;
using rf_device::wave_max;
using rf_device::wave_sum;

[[maybe_unused]] __device__ float bf16_to_float(uint16_t b)
{
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

// Weights 4 q .. 4 q + 3 of w: F32, or (bf16) BF16, each the upper half of its F32.
[[maybe_unused]] __device__ float4 weights4(const void *w, bool bf16, size_t q)
{
    if (!bf16) {
        return static_cast<const float4 *>(w)[q];
    }
    const uint2 p = static_cast<const uint2 *>(w)[q];
    return float4{bf16_to_float(static_cast<uint16_t>(p.x & 0xFFFFU)),
                  bf16_to_float(static_cast<uint16_t>(p.x >> 16)),
                  bf16_to_float(static_cast<uint16_t>(p.y & 0xFFFFU)),
                  bf16_to_float(static_cast<uint16_t>(p.y >> 16))};
}

[[maybe_unused]] __device__ double wave_sum(double v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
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
[[maybe_unused]] __device__ pair_sum operator+(pair_sum a, pair_sum b)
{
#pragma clang fp contract(off)
    const float s = a.hi + b.hi;
    const float bb = s - a.hi;
    const float e = ((a.hi - (s - bb)) + (b.hi - bb)) + (a.lo + b.lo);
    const float hi = s + e; // renormalize, so that |lo| stays below an ulp of hi
    return {hi, e - (hi - s)};
}

[[maybe_unused]] __device__ pair_sum add_term(pair_sum acc, float p)
{
#pragma clang fp contract(off)
    const float s = acc.hi + p;
    const float bb = s - acc.hi;
    return {s, acc.lo + ((acc.hi - (s - bb)) + (p - bb))};
}

// Adds x * x, rounded to float first as ggml does, to the sum.
[[maybe_unused]] __device__ pair_sum add_square(pair_sum acc, float x)
{
#pragma clang fp contract(off)
    const float p = x * x;
    return add_term(acc, p);
}

// (hi + lo) / d rounded to float: the remainder of hi / d, computed exactly by the FMA, plus
// lo, corrects the quotient. The same as rounding the double quotient, but near ties.
[[maybe_unused]] __device__ float divide(pair_sum v, float d)
{
    const float q = v.hi / d;
    const float r = fmaf(-q, d, v.hi) + v.lo;
    return q + r / d;
}

// 1 / (hi + lo) rounded to float: one Newton step from 1 / hi, with lo in the residual.
[[maybe_unused]] __device__ float inverse(pair_sum v)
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

[[maybe_unused]] unsigned groups_for(size_t n, unsigned per_group)
{
    return static_cast<unsigned>((n + per_group - 1) / per_group);
}

[[maybe_unused]] bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// ggml_compute_fp32_to_bf16, back to f32.
[[maybe_unused]] __device__ float round_bf16(float x)
{
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        u = (u >> 16 | 64U) << 16;
    } else {
        u = (u + (0x7FFFU + ((u >> 16) & 1U))) >> 16 << 16;
    }
    return __builtin_bit_cast(float, u);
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
[[maybe_unused]] __device__ uint16_t half_bits_of(float x)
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

} // namespace

#endif

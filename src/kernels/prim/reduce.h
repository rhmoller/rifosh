#ifndef RF_KERNELS_PRIM_REDUCE_H
#define RF_KERNELS_PRIM_REDUCE_H

// Sums and maxima: over a wave, over a workgroup of `threads` threads, of several values at
// once, and pair_sum, a float sum carried as two floats. Also one row of an F32 product and a
// row of a weighted sum. The namespaces are as prim/math.h says.

#include "math.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_device
{

// The sum of v over the wave, in every lane.
inline __device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

inline __device__ float wave_max(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave)));
    }
    return v;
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

} // namespace rf_device

namespace
{

// The workgroup these reductions and the kernels on them use.
using rf_device::wave;
constexpr unsigned threads = 256;
constexpr unsigned waves_per_group = threads / wave;

using rf_device::float_to_half_bits;
using rf_device::half_bits_to_float;
using rf_device::order_key;
using rf_device::sigmoid;
using rf_device::wave_max;
using rf_device::wave_sum;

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

[[maybe_unused]] __device__ float group_max(float v)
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

} // namespace

// Row r of sum_j picks[j * rows + r] * weights[j], j = 0 .. n_used - 1: each product rounded
// (as moe_matvec_sum, which goes through LDS), then added in order.
__device__ inline float weighted_row(const float *picks, const float *weights, uint32_t n_used,
                                     size_t rows, size_t r)
{
#pragma clang fp contract(off)
    float sum = picks[r] * weights[0];
    for (unsigned j = 1; j < n_used; j++) {
        sum += picks[j * rows + r] * weights[j];
    }
    return sum;
}

#endif

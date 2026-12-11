#ifndef RF_KERNELS_PRIM_NORM_H
#define RF_KERNELS_PRIM_NORM_H

// The RMS norm of a row by a workgroup: as rf_rms_norm has it (rms_norm_row, its kernel), and
// in steps for a kernel that holds the row's values already (norm_scale, norm_values). In an
// anonymous namespace (prim/math.h).

#include "math.h"
#include "reduce.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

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

// Value i of a normed row: v by the row's scale, its weight (w may be null), post unless it
// is 1, and its gate's sigmoid (gate may be null).
[[maybe_unused]] __device__ float norm_value(float v, float scale, const float *w, float post,
                                             const float *gate, unsigned i)
{
    float r = v * scale;
    if (w != nullptr) {
        r = r * w[i];
    }
    if (post != 1.0f) {
        r = r * post;
    }
    if (gate != nullptr) {
        r = r * sigmoid(gate[i]);
    }
    return r;
}

// Workgroup (row, token).
// The RMS norm of one row's values, v[j] = row[threadIdx.x + j * threads] (0 past n), the
// workgroup's, into out (the same positions); w (n) may be null. norm_scale: what each value
// is multiplied by first. With gate (n) each value
// is multiplied by its gate's sigmoid, as mul_sigmoid_kernel multiplies the stored norm.
template <unsigned PerThread = norm_per_thread>
__device__ float norm_scale(const float (&v)[PerThread], uint32_t n, float eps)
{
    pair_sum squares[1] = {};
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        squares[0] = add_square(squares[0], v[j]);
    }
    group_sum_each(squares); // every thread has read its values: out may be row
    return 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
}

template <unsigned PerThread = norm_per_thread>
__device__ void norm_values(const float (&v)[PerThread], uint32_t n, const float *w, float eps,
                            float post, float *out, const float *gate = nullptr)
{
    const float scale = norm_scale<PerThread>(v, n, eps);
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            out[i] = norm_value(v[j], scale, w, post, gate, i);
        }
    }
}

} // namespace

#endif

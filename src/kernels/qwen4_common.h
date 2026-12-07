#ifndef RF_KERNELS_QWEN4_COMMON_H
#define RF_KERNELS_QWEN4_COMMON_H

// What the Qwen4 kernel files share (qwen4.hip, qwen4_hc.hip, qwen4_deltanet.hip,
// qwen4_attention.hip): activations and conversions, the rings of recurrent states, the RMS
// norm of a row, and a workgroup's max. In an anonymous namespace, as when they were one file
// (see ops_common.h): each kernel file gets its own copy of the same code.

#include "ops_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

// Tokens a pass of the products and mixers takes at once.
constexpr unsigned tokens_max = RF_QWEN4_TOKENS_MAX;

// Workgroups of `size` covering n.
[[maybe_unused]] unsigned groups_of(size_t n, unsigned size)
{
    return static_cast<unsigned>((n + size - 1) / size);
}

// Rows up to norm_per_thread * threads (the streams' norms and the heads'); the drafter's norm of
// a whole residual, up to RF_QWEN4_NORM_MAX_N, holds more a thread.
constexpr unsigned norm_narrow_n = norm_per_thread * threads;
constexpr unsigned norm_wide_per_thread = 32;
static_assert(norm_wide_per_thread * threads == RF_QWEN4_NORM_MAX_N);

[[maybe_unused]] __device__ float silu(float x)
{
    return x / (1.0f + expf(-x));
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

[[maybe_unused]] __device__ float half_at(const uint8_t *p)
{
    return half_bits_to_float(
        static_cast<uint16_t>(static_cast<unsigned>(p[0]) | static_cast<unsigned>(p[1]) << 8U));
}

// --- Rings of states (rf_qwen4_ring) ----------------------------------------------------------

[[maybe_unused]] __device__ uint32_t ring_slots(const rf_qwen4_ring &r)
{
    return r.slots > 0 ? r.slots : 1;
}

// Slot k (taken modulo the slots), plus offset.
[[maybe_unused]] __device__ float *ring_at(const rf_qwen4_ring &r, size_t k, size_t offset)
{
    return r.base + (k % ring_slots(r)) * r.stride + offset;
}

// Whether the state after token t of a pass of `tokens` goes to its slot.
[[maybe_unused]] __device__ bool ring_keeps(const rf_qwen4_ring &r, size_t t, size_t tokens)
{
    return t + 1 == tokens || tokens < ring_slots(r);
}

// --- Norm ------------------------------------------------------------------------------------

// Workgroup (row, token).
// The RMS norm of one row's values, v[j] = row[threadIdx.x + j * threads] (0 past n), the
// workgroup's, into out (the same positions); w (n) may be null. With gate (n) each value
// is multiplied by its gate's sigmoid, as mul_sigmoid_kernel multiplies the stored norm.
template <unsigned PerThread = norm_per_thread>
__device__ void norm_values(const float (&v)[PerThread], uint32_t n, const float *w, float eps,
                            float post, float *out, const float *gate = nullptr)
{
    pair_sum squares[1] = {};
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        squares[0] = add_square(squares[0], v[j]);
    }
    group_sum_each(squares); // every thread has read its values: out may be row
    const float scale = 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            float r = v[j] * scale;
            if (w != nullptr) {
                r = r * w[i];
            }
            if (post != 1.0f) {
                r = r * post;
            }
            if (gate != nullptr) {
                r = r * sigmoid(gate[i]);
            }
            out[i] = r;
        }
    }
}

template <unsigned PerThread>
__global__ __launch_bounds__(threads) void norm_kernel(rf_qwen4_norm_args a)
{
    const float *row = a.x + blockIdx.y * a.x_token + blockIdx.x * a.x_stride;
    const float *w = a.weight != nullptr ? a.weight + blockIdx.x * a.w_stride : nullptr;
    float *out = a.y + blockIdx.y * a.y_token + blockIdx.x * a.y_stride;
    const float *gate = a.gate != nullptr
                            ? a.gate + blockIdx.y * a.gate_token + blockIdx.x * a.gate_stride
                            : nullptr;
    float v[PerThread];
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        v[j] = i < a.n ? row[i] : 0.0f;
    }
    norm_values<PerThread>(v, a.n, w, a.eps, a.post, out, gate);
}

// --- Reductions ------------------------------------------------------------------------------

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

#endif

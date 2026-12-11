#ifndef RF_KERNELS_DEVICE_H
#define RF_KERNELS_DEVICE_H

// The smallest device functions, which every kernel file had as its own: the wave's size, a
// sum and a maximum over a wave, the sigmoid, and a half's bits as a float and back. Each is
// inlined where it is used, so a kernel's code is what it was with its own copy.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rf_device
{

constexpr unsigned wave = 32;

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

inline __device__ float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

inline __device__ float half_bits_to_float(uint16_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

// The half in the low 16 bits of a word.
inline __device__ float half_to_float(uint32_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

inline __device__ uint16_t float_to_half_bits(float x)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
}

// A float's bits as an unsigned that orders as the float does (rf_tier_order).
inline __device__ uint32_t order_key(float score)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, score);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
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

#endif

#ifndef RF_KERNELS_PRIM_MATH_H
#define RF_KERNELS_PRIM_MATH_H

// What a kernel computes with, value by value: the wave's size, the sigmoid and the silu, a
// half's bits as a float and back, bf16, and for the launchers the count of workgroups, the
// alignment of a pointer and the device's wave size.
//
// Two kinds of namespace, each as the code had it before it was here, so that a kernel's code
// is what it was. rf_device and rf_round: inline functions. The anonymous one: each kernel
// file gets its own copy, and the compiler sees the same internal functions it saw when they
// were the file's own.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_device
{

constexpr unsigned wave = 32;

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

// A float's bits as an unsigned that orders as the float does (for a top-k by score).
inline __device__ uint32_t order_key(float score)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, score);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
}

} // namespace rf_device

// x as computed in f32, for a conversion to f16 after it. Without this the compiler can make
// the product that gave x and the conversion one v_fma_mixlo_f16: a single rounding, which
// differs from f32-then-f16 on ties (3 of 46080 situ outputs in test_gemm). Neither
// `#pragma clang fp contract(off)` nor __arithmetic_fence (not supported on AMDGPU) stops
// that; an empty asm on the register does, at no cost.
namespace rf_round
{

__device__ inline float f32_rounded(float x)
{
    __asm__("" : "+v"(x));
    return x;
}

} // namespace rf_round

namespace
{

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

[[maybe_unused]] bool aligned8(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 8 == 0;
}

// The current device's wave size, asked once per process.
[[maybe_unused]] int device_wave_size()
{
    static const int size = [] {
        int value = 0;
        return hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize, 0) == hipSuccess ? value
                                                                                          : 0;
    }();
    return size;
}

// x as f16 bits, rounded from x's f32 value (as rf_to_f16 rounds what was stored): the
// compiler fused a product into the conversion, one rounding instead of two (f32_rounded, above).
[[maybe_unused]] __device__ uint16_t half_bits_of(float x)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(rf_round::f32_rounded(x)));
}

// x as bf16 bits (round-to-nearest-even, matching ggml_compute_fp32_to_bf16).
[[maybe_unused]] __device__ uint16_t bf16_bits_of(float x)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16) | 64U);
    }
    return static_cast<uint16_t>((u + (0x7FFFU + ((u >> 16) & 1U))) >> 16);
}

[[maybe_unused]] __device__ float silu(float x)
{
    return x / (1.0f + expf(-x));
}

[[maybe_unused]] __device__ float half_at(const uint8_t *p)
{
    return rf_device::half_bits_to_float(
        static_cast<uint16_t>(static_cast<unsigned>(p[0]) | static_cast<unsigned>(p[1]) << 8U));
}

} // namespace

#endif

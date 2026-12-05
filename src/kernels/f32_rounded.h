#ifndef RF_KERNELS_F32_ROUNDED_H
#define RF_KERNELS_F32_ROUNDED_H

// x as computed in f32, for a conversion to f16 after it. Without this the compiler can make
// the product that gave x and the conversion one v_fma_mixlo_f16: a single rounding, which
// differs from f32-then-f16 on ties (3 of 46080 situ outputs in test_gemm). Neither
// `#pragma clang fp contract(off)` nor __arithmetic_fence (not supported on AMDGPU) stops
// that; an empty asm on the register does, at no cost.

#include <hip/hip_runtime.h>

namespace rf_round
{

__device__ inline float f32_rounded(float x)
{
    __asm__("" : "+v"(x));
    return x;
}

} // namespace rf_round

#endif

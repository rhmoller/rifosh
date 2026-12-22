#ifndef RF_DENSE_OPS_H
#define RF_DENSE_OPS_H

/*
 * Dense matrix-vector and WMMA matrix-matrix launchers shared across model families
 * (src/kernels/gemm_dense.hip):
 *
 * - rf_matvec_nvfp4_segments: scalar decode matvec for RF_NVFP4 (T = 1..8, exact f32 sums).
 * - rf_gemm_wmma16_segments: 1-tile (16-token) WMMA for Q4_K, Q6_K, Q8_0, NVFP4 and BF16,
 *   bit-for-bit batch-invariant across T = 1..16 (for dense speculative verification).
 * - rf_gemm_nvfp4_segments: 3-tile (48-token) WMMA for RF_NVFP4 prefill.
 * - rf_gemm_swiglu: fused silu(gate @ x) * (up @ x) into f32 and/or f16 (1-tile WMMA16 for
 *   T = 1..16, 3-tile WMMA48 for T > 16).
 *
 * Every segment supports an optional per-tensor scalar `scale` (0.0f treated as 1.0f, for
 * lossless ModelOpt NVFP4 `.scale` tensors) and an optional `row_ids` gather table (for pruned
 * vocabulary output heads). Every pointer is a device pointer.
 */

#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_DENSE_MAX_SEGMENTS = 8,
    RF_DENSE_MATVEC_MAX_TOKENS = 8,
    RF_DENSE_WMMA16_MAX_TOKENS = 16
};

struct rf_dense_segment {
    const uint8_t *weights;
    float *y;
    size_t y_stride;         /* values between token rows; 0: rows */
    const uint32_t *row_ids; /* optional rows indices into weights (null: 0..rows-1) */
    uint32_t rows;
    float scale; /* per-tensor output scale; 0.0f means 1.0f */
};

/*
 * Multi-segment NVFP4 decode matvec sharing `x` (`tokens` in 1..RF_DENSE_MATVEC_MAX_TOKENS,
 * k a positive multiple of 64, weights 4-byte aligned, x 16-byte aligned, x_stride a multiple
 * of 4 and >= k or 0). Each token's result equals the 1-token call bit-for-bit.
 */
[[nodiscard]] hipError_t rf_matvec_nvfp4_segments(const struct rf_dense_segment *segments,
                                                  uint32_t count, uint32_t k, const float *x,
                                                  size_t x_stride, uint32_t tokens,
                                                  hipStream_t stream);

/*
 * Multi-segment 1-tile WMMA16 sharing `x16` (`tokens` in 1..RF_DENSE_WMMA16_MAX_TOKENS,
 * k a positive multiple of 256, x16 8-byte aligned, x_stride a multiple of 4 and >= k or 0).
 * Supports RF_Q4_K, RF_Q6_K, RF_Q8_0, RF_NVFP4 and RF_BF16. Each token's output is bit-for-bit
 * identical whether run alone (tokens = 1) or in a batch of up to 16 tokens.
 */
[[nodiscard]] hipError_t rf_gemm_wmma16_segments(enum rf_qtype type,
                                                 const struct rf_dense_segment *segments,
                                                 uint32_t count, uint32_t k, const uint16_t *x16,
                                                 size_t x_stride, uint32_t tokens,
                                                 hipStream_t stream);

/*
 * Multi-segment 3-tile WMMA48 prefill for RF_NVFP4 sharing `x16` (`tokens >= 1`, k a positive
 * multiple of 256, weights 4-byte aligned, x16 8-byte aligned).
 */
[[nodiscard]] hipError_t rf_gemm_nvfp4_segments(const struct rf_dense_segment *segments,
                                                uint32_t count, uint32_t k, const uint16_t *x16,
                                                size_t x_stride, uint32_t tokens,
                                                hipStream_t stream);

/*
 * Fused dense SwiGLU: silu((gate @ x) * gate_scale) * ((up @ x) * up_scale) written to `y`
 * (f32) and/or `y16` (f16), at least one non-null. Supports RF_Q4_K, RF_Q6_K, RF_Q8_0,
 * RF_NVFP4 and RF_BF16; k a positive multiple of 256; gate_scale/up_scale 0.0f mean 1.0f.
 * Uses bit-invariant 1-tile WMMA16 for tokens <= 16 and 3-tile WMMA48 for tokens > 16.
 */
[[nodiscard]] hipError_t rf_gemm_swiglu(enum rf_qtype type, const uint8_t *gate, float gate_scale,
                                        const uint8_t *up, float up_scale, uint32_t rows,
                                        uint32_t k, const uint16_t *x16, size_t x_stride,
                                        uint32_t tokens, float *y, uint16_t *y16, size_t y_stride,
                                        hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

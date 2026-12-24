#ifndef RF_EXL3_OPS_H
#define RF_EXL3_OPS_H

/*
 * GPU kernels for EXL3 trellis-coded linear layers on gfx1151 (src/kernels/exl3.hip):
 *
 * - rf_exl3_had128_in: input pre-scale (suh) + orthonormal H_128 -> FP16 rotated buffer.
 * - rf_exl3_linear: end-to-end EXL3 linear projection (given rotated FP16 input xh) with
 *   fused output H_128 + svh post-scale, optional row trimming (rows <= n_pad) and optional
 *   pruned 128-wide block list (block_ids).
 *   - Uses barrier-free RDNA 3.5 fdot2 tile decode (full-rate v_pk_mul_lo_u16 / v_mad_u32_u16 /
 *     v_sad_u8 / v_dot2_f32_f16) for T = 1..4 (bit-invariant per token).
 *   - Uses 1-tile WMMA16 for T = 1..16 (when force_wmma16 is true or T in 5..16, bit-invariant
 *     across T = 1..16 for speculative verification).
 *   - Uses 3-tile WMMA48 for prefill (T > 16).
 *
 * Every pointer is a device pointer. Zero scratch memory across all kernels.
 */

#include "rf_exl3.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Input Hadamard transform: xh[t, :] = H_128(suh * x[t, :]) / sqrt(128), written as FP16.
 * Exactly one of x_f32 or x_f16 must be non-null. k must be a positive multiple of 128.
 * x_stride == 0 means k.
 */
[[nodiscard]] hipError_t rf_exl3_had128_in(const float *x_f32, const uint16_t *x_f16,
                                           size_t x_stride, const uint16_t *suh, uint32_t k,
                                           uint32_t tokens, uint16_t *xh, hipStream_t stream);

/*
 * EXL3 linear projection from rotated FP16 input `xh` [tokens, w->k] -> `y` [tokens, out_cols]
 * (f32) with fused output H_128 * svh and optional output scale (0.0f treated as 1.0f).
 *
 * If `block_ids` is null: computes all w->n_pad / 128 blocks, trimming to `w->rows` columns
 * (`y_stride == 0` means `w->rows`).
 * If `block_ids` is non-null: computes only the `n_blocks` 128-wide blocks named in
 * `block_ids[0..n_blocks-1]`, writing 128 * n_blocks columns contiguously per token
 * (`y_stride == 0` means `128 * n_blocks`).
 *
 * When `batch_invariant` is true and `tokens <= 16`, uses the bit-invariant WMMA16 path so
 * T = 1 and T = 16 match bit-for-bit (speculative verification). When false and `tokens == 1`,
 * uses the RDNA 3.5 fdot2 matvec path for peak single-stream decode bandwidth.
 */
[[nodiscard]] hipError_t rf_exl3_linear(const struct rf_exl3_weight *w, const uint16_t *xh,
                                        uint32_t tokens, float *y, size_t y_stride,
                                        const uint32_t *block_ids, uint32_t n_blocks,
                                        bool batch_invariant, hipStream_t stream);

/*
 * Gathers selected token rows from a pruned-block output buffer `block_y` [tokens, n_blocks*128]
 * into `out` [tokens, n_rows]: out[t, i] = block_y[t, pos_map[i]].
 */
[[nodiscard]] hipError_t rf_exl3_gather_rows(const float *block_y, size_t block_stride,
                                             const uint32_t *pos_map, uint32_t n_rows,
                                             uint32_t tokens, float *out, size_t out_stride,
                                             hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

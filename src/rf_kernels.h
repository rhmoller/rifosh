#ifndef RF_KERNELS_H
#define RF_KERNELS_H

/* Launchers for rifosh's GPU kernels, callable from C. Every pointer is a device pointer. */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Mixture-of-experts matrix-vector products, for one token (decode):
 *
 *   y[s][r] = sum_c W[ids[s]][r][c] * x_s[c]      for s < n_ids, r < rows, c < k
 *
 * One launcher per weight format (rf_quant.h); all share these arguments:
 *
 * weights  expert tensor: expert e starts at weights + e * expert_stride bytes and holds
 *          `rows` rows of k weights, each row a run of blocks.
 * ids      n_ids expert indices. Not checked: each must name an expert inside the tensor.
 * x        input of selected expert s at x + s * x_stride floats; x_stride 0 shares one input
 *          (gate+up), k gives each its own (down). 16-byte aligned, x_stride a multiple of 4.
 * y        n_ids * rows floats, row-major by selected expert.
 *
 * Each returns hipErrorInvalidValue, launching nothing, if k or an alignment breaks its rules,
 * and hipSuccess, launching nothing, if rows or n_ids is 0.
 */

/*
 * Q4_K (gate+up). k a positive multiple of 256; weights and expert_stride 16-byte aligned.
 * Also returns hipErrorInvalidDeviceFunction on a device whose wave size is not 32.
 */
[[nodiscard]] hipError_t rf_moe_matvec_q4_k(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

/* Q8_0 (down). k a positive multiple of 64; weights and expert_stride 4-byte aligned. */
[[nodiscard]] hipError_t rf_moe_matvec_q8_0(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

/* Q5_0 (down). k a positive multiple of 64; weights and expert_stride 4-byte aligned. */
[[nodiscard]] hipError_t rf_moe_matvec_q5_0(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

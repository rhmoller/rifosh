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
 * Mixture-of-experts matrix-vector product with Q4_K weights, for one token (decode):
 *
 *   y[s][r] = sum_c W[ids[s]][r][c] * x_s[c]      for s < n_ids, r < rows, c < k
 *
 * weights  Q4_K expert tensor: expert e starts at weights + e * expert_stride bytes and holds
 *          `rows` rows of k weights (k / 256 blocks each, see rf_q4k.h). 16-byte aligned, as
 *          are expert_stride and therefore every block.
 * ids      n_ids expert indices. Not checked: each must name an expert inside the tensor.
 * x        input of selected expert s at x + s * x_stride floats; x_stride 0 shares one input
 *          (gate+up), k shares nothing (down). 16-byte aligned, x_stride a multiple of 4.
 * y        n_ids * rows floats, row-major by selected expert.
 *
 * Returns hipErrorInvalidValue, launching nothing, if k is not a positive multiple of 256 or
 * an alignment rule is broken, and hipErrorInvalidDeviceFunction on a device whose wave size
 * is not 32.
 */
[[nodiscard]] hipError_t rf_moe_matvec_q4k(const uint8_t *weights, size_t expert_stride,
                                           uint32_t rows, uint32_t k, const int32_t *ids,
                                           uint32_t n_ids, const float *x, size_t x_stride,
                                           float *y, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

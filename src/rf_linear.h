#ifndef RF_LINEAR_H
#define RF_LINEAR_H

/*
 * y = W x for the dense weights both models multiply by, Q4_K and Q6_K: the one place that
 * picks the kernel for a weight's type and a pass's size. A model's other types (F32, BF16)
 * take its own kernels.
 */

#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* n inputs, x_stride apart (a multiple of 4, at least w->k), into n outputs of w->rows, one
 * after another: the matvec kernels, RF_BATCH_MAX tokens a launch. A token's result does not
 * depend on the tokens alongside it. hipErrorInvalidValue for another type. */
[[nodiscard]] hipError_t rf_linear(const struct rf_weight *w, const float *x, size_t x_stride,
                                   uint32_t n, float *y, hipStream_t stream);

/* The same on the matrix instructions, of n inputs as f16 (rf_to_f16), w->k apart: a prefill
 * pass's. */
[[nodiscard]] hipError_t rf_linear_f16(const struct rf_weight *w, const uint16_t *x16, uint32_t n,
                                       float *y, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

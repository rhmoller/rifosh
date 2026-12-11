#include "rf_linear.h"

#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

hipError_t rf_linear(const struct rf_weight *w, const float *x, size_t x_stride, uint32_t n,
                     float *y, hipStream_t stream)
{
    if (w->type != RF_Q4_K && w->type != RF_Q6_K) {
        return hipErrorInvalidValue;
    }
    static_assert(RF_Q4_K_MAX_TOKENS + 0 == RF_BATCH_MAX + 0);
    for (uint32_t t0 = 0; t0 < n; t0 += RF_BATCH_MAX) {
        const uint32_t tile = n - t0 < RF_BATCH_MAX ? n - t0 : RF_BATCH_MAX;
        const float *in = x + t0 * x_stride;
        float *out = y + (size_t)t0 * w->rows;
        hipError_t err = hipSuccess;
        if (w->type == RF_Q4_K) {
            const struct rf_q4_k_segment segment = {
                .weights = w->data, .x = in, .y = out, .rows = w->rows, .x_stride = x_stride};
            err = rf_matvec_q4_k_segments_tokens(&segment, 1, w->k, tile, stream);
        } else {
            err = rf_matvec_q6_k_tokens(w->data, w->rows, w->k, in, x_stride, out, w->rows, tile,
                                        stream);
        }
        if (err != hipSuccess) {
            return err;
        }
    }
    return hipSuccess;
}

hipError_t rf_linear_f16(const struct rf_weight *w, const uint16_t *x16, uint32_t n, float *y,
                         hipStream_t stream)
{
    const struct rf_q4_k_segment segment = {
        .weights = w->data, .x16 = x16, .y = y, .rows = w->rows};
    if (w->type == RF_Q4_K) {
        return rf_gemm_q4_k_segments(&segment, 1, w->k, n, stream);
    }
    if (w->type == RF_Q6_K) {
        return rf_gemm_q6_k(&segment, w->k, n, stream);
    }
    return hipErrorInvalidValue;
}

#include "rf_moe.h"

#include "rf_quant.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

float rf_situ(float gate, float up, float beta, float linear_beta)
{
    const float act = tanhf(gate * (1.0f / beta)) * beta * (1.0f / (1.0f + expf(-gate)));
    const float u = linear_beta > 0.0f ? tanhf(up * (1.0f / linear_beta)) * linear_beta : up;
    return act * u;
}

bool rf_moe_matvec_sum_ref(enum rf_qtype type, const uint8_t *weights, size_t expert_stride,
                           size_t rows, size_t k, const int32_t *ids, const float *expert_weights,
                           size_t n_ids, const float *x, float *out, double *magnitude)
{
    const size_t block = rf_qtype_block_weights(type);
    if (!rf_qtype_supported(type) || block == 0 || k % block != 0) {
        return false;
    }
    float *d = malloc(rows * sizeof *d);
    double *mag = malloc(rows * sizeof *mag);
    double *sum = calloc(rows, sizeof *sum);
    double *abs_sum = calloc(rows, sizeof *abs_sum);
    if (d == nullptr || mag == nullptr || sum == nullptr || abs_sum == nullptr) {
        free(abs_sum);
        free(sum);
        free(mag);
        free(d);
        return false;
    }
    bool ok = true;
    for (size_t i = 0; i < n_ids && ok; i++) {
        const uint8_t *expert = weights + (size_t)ids[i] * expert_stride;
        ok = rf_matvec_ref(type, expert, rows, k, x + i * k, d, mag);
        const double w = (double)expert_weights[i];
        for (size_t r = 0; r < rows && ok; r++) {
            sum[r] += w * (double)d[r];
            abs_sum[r] += fabs(w) * mag[r];
        }
    }
    for (size_t r = 0; r < rows && ok; r++) {
        out[r] = (float)sum[r];
        if (magnitude != nullptr) {
            magnitude[r] = abs_sum[r];
        }
    }
    free(abs_sum);
    free(sum);
    free(mag);
    free(d);
    return ok;
}

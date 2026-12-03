#include "rf_q4k.h"

#include "rf_half.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void scale_min(const uint8_t *scales, unsigned j, unsigned *sc, unsigned *m)
{
    if (j < 4) {
        *sc = scales[j] & 63U;
        *m = scales[j + 4] & 63U;
    } else {
        *sc = ((unsigned)scales[j + 4] & 15U) | (((unsigned)scales[j - 4] >> 6) << 4);
        *m = ((unsigned)scales[j + 4] >> 4) | (((unsigned)scales[j] >> 6) << 4);
    }
}

void rf_q4k_dequantize(const uint8_t *src, size_t blocks, float *dst)
{
    for (size_t b = 0; b < blocks; b++) {
        const uint8_t *block = src + b * RF_Q4K_BLOCK_BYTES;
        const float d = rf_half_to_float((uint16_t)((unsigned)block[0] | (unsigned)block[1] << 8));
        const float dmin =
            rf_half_to_float((uint16_t)((unsigned)block[2] | (unsigned)block[3] << 8));
        const uint8_t *scales = block + 4;
        const uint8_t *qs = block + 16;
        float *out = dst + b * RF_Q4K_BLOCK_WEIGHTS;

        for (unsigned g = 0; g < 4; g++) {
            unsigned sc = 0;
            unsigned m = 0;
            scale_min(scales, 2 * g, &sc, &m);
            const float d_low = d * (float)sc;
            const float m_low = dmin * (float)m;
            scale_min(scales, 2 * g + 1, &sc, &m);
            const float d_high = d * (float)sc;
            const float m_high = dmin * (float)m;
            for (unsigned i = 0; i < 32; i++) {
                const uint8_t q = qs[32 * g + i];
                out[64 * g + i] = d_low * (float)(q & 15U) - m_low;
                out[64 * g + 32 + i] = d_high * (float)(q >> 4) - m_high;
            }
        }
    }
}

void rf_q4k_matvec_ref(const uint8_t *weights, size_t rows, size_t k, const float *x, float *y,
                       double *magnitude)
{
    const size_t row_blocks = k / RF_Q4K_BLOCK_WEIGHTS;
    float w[RF_Q4K_BLOCK_WEIGHTS];
    for (size_t r = 0; r < rows; r++) {
        double sum = 0.0;
        double abs_sum = 0.0;
        for (size_t b = 0; b < row_blocks; b++) {
            rf_q4k_dequantize(weights + (r * row_blocks + b) * RF_Q4K_BLOCK_BYTES, 1, w);
            for (size_t i = 0; i < RF_Q4K_BLOCK_WEIGHTS; i++) {
                const double term = (double)w[i] * (double)x[b * RF_Q4K_BLOCK_WEIGHTS + i];
                sum += term;
                abs_sum += fabs(term);
            }
        }
        y[r] = (float)sum;
        if (magnitude != nullptr) {
            magnitude[r] = abs_sum;
        }
    }
}

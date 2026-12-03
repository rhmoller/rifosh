#include "rf_quant.h"

#include "rf_half.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static float load_half(const uint8_t *p)
{
    return rf_half_to_float((uint16_t)((unsigned)p[0] | (unsigned)p[1] << 8));
}

struct qtype_info {
    size_t block_weights;
    size_t block_bytes;
    const char *name;
};

static const struct qtype_info *info(enum rf_qtype type)
{
    static const struct qtype_info q4_k = {RF_Q4_K_BLOCK_WEIGHTS, RF_Q4_K_BLOCK_BYTES, "q4_K"};
    static const struct qtype_info q8_0 = {RF_Q8_0_BLOCK_WEIGHTS, RF_Q8_0_BLOCK_BYTES, "q8_0"};
    static const struct qtype_info q5_0 = {RF_Q5_0_BLOCK_WEIGHTS, RF_Q5_0_BLOCK_BYTES, "q5_0"};
    static const struct qtype_info unknown = {0, 0, "unknown"};
    switch (type) {
    case RF_Q4_K:
        return &q4_k;
    case RF_Q8_0:
        return &q8_0;
    case RF_Q5_0:
        return &q5_0;
    }
    return &unknown;
}

size_t rf_qtype_block_weights(enum rf_qtype type)
{
    return info(type)->block_weights;
}

size_t rf_qtype_block_bytes(enum rf_qtype type)
{
    return info(type)->block_bytes;
}

const char *rf_qtype_name(enum rf_qtype type)
{
    return info(type)->name;
}

static void q4_k_scale_min(const uint8_t *scales, unsigned j, unsigned *sc, unsigned *m)
{
    if (j < 4) {
        *sc = scales[j] & 63U;
        *m = scales[j + 4] & 63U;
    } else {
        *sc = ((unsigned)scales[j + 4] & 15U) | (((unsigned)scales[j - 4] >> 6) << 4);
        *m = ((unsigned)scales[j + 4] >> 4) | (((unsigned)scales[j] >> 6) << 4);
    }
}

static void dequantize_q4_k(const uint8_t *block, float *out)
{
    const float d = load_half(block);
    const float dmin = load_half(block + 2);
    const uint8_t *scales = block + 4;
    const uint8_t *qs = block + 16;
    for (unsigned g = 0; g < 4; g++) {
        unsigned sc = 0;
        unsigned m = 0;
        q4_k_scale_min(scales, 2 * g, &sc, &m);
        const float d_low = d * (float)sc;
        const float m_low = dmin * (float)m;
        q4_k_scale_min(scales, 2 * g + 1, &sc, &m);
        const float d_high = d * (float)sc;
        const float m_high = dmin * (float)m;
        for (unsigned i = 0; i < 32; i++) {
            const uint8_t q = qs[32 * g + i];
            out[64 * g + i] = d_low * (float)(q & 15U) - m_low;
            out[64 * g + 32 + i] = d_high * (float)(q >> 4) - m_high;
        }
    }
}

static void dequantize_q8_0(const uint8_t *block, float *out)
{
    const float d = load_half(block);
    for (unsigned i = 0; i < 32; i++) {
        out[i] = d * (float)(int8_t)block[2 + i];
    }
}

static void dequantize_q5_0(const uint8_t *block, float *out)
{
    const float d = load_half(block);
    const uint32_t h = (uint32_t)block[2] | (uint32_t)block[3] << 8 | (uint32_t)block[4] << 16 |
                       (uint32_t)block[5] << 24;
    const uint8_t *qs = block + 6;
    for (unsigned i = 0; i < 16; i++) {
        const unsigned low = ((unsigned)qs[i] & 15U) | ((h >> i) & 1U) << 4;
        const unsigned high = ((unsigned)qs[i] >> 4) | ((h >> (16 + i)) & 1U) << 4;
        out[i] = d * (float)((int)low - 16);
        out[16 + i] = d * (float)((int)high - 16);
    }
}

bool rf_dequantize(enum rf_qtype type, const uint8_t *src, size_t blocks, float *dst)
{
    void (*one)(const uint8_t *, float *) = nullptr;
    switch (type) {
    case RF_Q4_K:
        one = dequantize_q4_k;
        break;
    case RF_Q8_0:
        one = dequantize_q8_0;
        break;
    case RF_Q5_0:
        one = dequantize_q5_0;
        break;
    }
    if (one == nullptr) {
        return false;
    }
    const size_t bytes = rf_qtype_block_bytes(type);
    const size_t weights = rf_qtype_block_weights(type);
    for (size_t b = 0; b < blocks; b++) {
        one(src + b * bytes, dst + b * weights);
    }
    return true;
}

bool rf_matvec_ref(enum rf_qtype type, const uint8_t *weights, size_t rows, size_t k,
                   const float *x, float *y, double *magnitude)
{
    const size_t block_weights = rf_qtype_block_weights(type);
    if (block_weights == 0 || k % block_weights != 0) {
        return false;
    }
    const size_t block_bytes = rf_qtype_block_bytes(type);
    const size_t row_blocks = k / block_weights;
    float w[RF_Q4_K_BLOCK_WEIGHTS]; /* the largest block */
    for (size_t r = 0; r < rows; r++) {
        double sum = 0.0;
        double abs_sum = 0.0;
        for (size_t b = 0; b < row_blocks; b++) {
            (void)rf_dequantize(type, weights + (r * row_blocks + b) * block_bytes, 1, w);
            for (size_t i = 0; i < block_weights; i++) {
                const double term = (double)w[i] * (double)x[b * block_weights + i];
                sum += term;
                abs_sum += fabs(term);
            }
        }
        y[r] = (float)sum;
        if (magnitude != nullptr) {
            magnitude[r] = abs_sum;
        }
    }
    return true;
}

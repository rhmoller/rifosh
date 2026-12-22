#include "rf_quant.h"

#include "rf_half.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static float load_half(const uint8_t *p)
{
    return rf_half_to_float((uint16_t)((unsigned)p[0] | (unsigned)p[1] << 8));
}

struct qtype_info {
    uint32_t block_weights;
    uint32_t block_bytes;
    const char *name;
};

/* ggml.c's type_traits, indexed by type number; removed numbers are left empty. */
static const struct qtype_info types[] = {
    [0] = {1, 4, "f32"},         [1] = {1, 2, "f16"},         [2] = {32, 18, "q4_0"},
    [3] = {32, 20, "q4_1"},      [6] = {32, 22, "q5_0"},      [7] = {32, 24, "q5_1"},
    [8] = {32, 34, "q8_0"},      [9] = {32, 36, "q8_1"},      [10] = {256, 84, "q2_K"},
    [11] = {256, 110, "q3_K"},   [12] = {256, 144, "q4_K"},   [13] = {256, 176, "q5_K"},
    [14] = {256, 210, "q6_K"},   [15] = {256, 292, "q8_K"},   [16] = {256, 66, "iq2_xxs"},
    [17] = {256, 74, "iq2_xs"},  [18] = {256, 98, "iq3_xxs"}, [19] = {256, 50, "iq1_s"},
    [20] = {32, 18, "iq4_nl"},   [21] = {256, 110, "iq3_s"},  [22] = {256, 82, "iq2_s"},
    [23] = {256, 136, "iq4_xs"}, [24] = {1, 1, "i8"},         [25] = {1, 2, "i16"},
    [26] = {1, 4, "i32"},        [27] = {1, 8, "i64"},        [28] = {1, 8, "f64"},
    [29] = {256, 56, "iq1_m"},   [30] = {1, 2, "bf16"},       [34] = {256, 54, "tq1_0"},
    [35] = {256, 66, "tq2_0"},   [39] = {32, 17, "mxfp4"},    [40] = {64, 36, "nvfp4"},
    [41] = {128, 18, "q1_0"},    [42] = {64, 18, "q2_0"},     [43] = {1, 1, "f8_e4m3"},
};

static const struct qtype_info *info(enum rf_qtype type)
{
    static const struct qtype_info unknown = {0, 0, "unknown"};
    if ((size_t)type >= sizeof types / sizeof types[0] || types[type].block_weights == 0) {
        return &unknown;
    }
    return &types[type];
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

size_t rf_qtype_row_bytes(enum rf_qtype type, uint64_t k)
{
    const struct qtype_info *t = info(type);
    if (t->block_weights == 0 || k % t->block_weights != 0) {
        return 0;
    }
    const uint64_t blocks = k / t->block_weights;
    if (blocks > SIZE_MAX / t->block_bytes) {
        return 0;
    }
    return (size_t)blocks * t->block_bytes;
}

bool rf_qtype_supported(enum rf_qtype type)
{
    return type == RF_F32 || type == RF_BF16 || type == RF_Q4_K || type == RF_Q6_K ||
           type == RF_Q8_0 || type == RF_Q5_0 || type == RF_MXFP4 || type == RF_NVFP4;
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

/* dequantize_row_q6_K: (d * scale) * q, in that order. */
static void dequantize_q6_k(const uint8_t *block, float *out)
{
    const float d = load_half(block + 208);
    for (size_t n = 0; n < 2; n++) {
        const uint8_t *low = block + 64 * n;
        const uint8_t *high = block + 128 + 32 * n;
        const int8_t *sc = (const int8_t *)(block + 192 + 8 * n);
        float *y = out + 128 * n;
        for (size_t l = 0; l < 32; l++) {
            const size_t is = l / 16;
            const unsigned h = high[l];
            const int a = (int)(((unsigned)low[l] & 15U) | ((h & 3U) << 4)) - 32;
            const int b = (int)(((unsigned)low[l + 32] & 15U) | (((h >> 2) & 3U) << 4)) - 32;
            const int c = (int)(((unsigned)low[l] >> 4) | (((h >> 4) & 3U) << 4)) - 32;
            const int e = (int)(((unsigned)low[l + 32] >> 4) | ((h >> 6) << 4)) - 32;
            y[l] = d * (float)sc[is] * (float)a;
            y[l + 32] = d * (float)sc[is + 2] * (float)b;
            y[l + 64] = d * (float)sc[is + 4] * (float)c;
            y[l + 96] = d * (float)sc[is + 6] * (float)e;
        }
    }
}

static void dequantize_f32(const uint8_t *block, float *out)
{
    memcpy(out, block, sizeof *out);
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

/* ggml_e8m0_to_fp32_half: 2^(e - 128), as float bits (e = 0 and 1 are subnormal). */
static float e8m0_half(uint8_t e)
{
    const uint32_t bits = e < 2 ? 0x00200000U << e : (uint32_t)(e - 1) << 23;
    float d = 0.0f;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static const int8_t e2m1_doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void dequantize_mxfp4(const uint8_t *block, float *out)
{
    const float d = e8m0_half(block[0]);
    const uint8_t *qs = block + 1;
    for (unsigned i = 0; i < 16; i++) {
        out[i] = (float)e2m1_doubled[qs[i] & 15U] * d;
        out[16 + i] = (float)e2m1_doubled[qs[i] >> 4] * d;
    }
}

/* ggml_ue4m3_to_fp32: unsigned E4M3 scale halved (the E2M1 table holds doubled values). */
static float ue4m3_half(uint8_t x)
{
    if (x == 0 || x == 0x7FU) {
        return 0.0f;
    }
    const uint32_t u = x & 0x7FU;
    if (u < 8U) {
        return (float)u * (1.0f / 1024.0f);
    }
    const uint32_t bits = (u << 20) + (119U << 23);
    float d = 0.0f;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static void dequantize_nvfp4(const uint8_t *block, float *out)
{
    const uint8_t *qs = block + 4;
    for (size_t s = 0; s < 4; s++) {
        const float d = ue4m3_half(block[s]);
        const uint8_t *sq = qs + s * 8;
        float *y = out + s * RF_NVFP4_SUB_WEIGHTS;
        for (size_t j = 0; j < 8; j++) {
            y[j] = (float)e2m1_doubled[sq[j] & 15U] * d;
            y[8 + j] = (float)e2m1_doubled[sq[j] >> 4] * d;
        }
    }
}

static void dequantize_bf16(const uint8_t *block, float *out)
{
    const uint32_t bits = ((uint32_t)block[0] | (uint32_t)block[1] << 8) << 16;
    memcpy(out, &bits, sizeof *out);
}

bool rf_f32_as_bf16(const uint8_t *f32, size_t n, uint16_t *out)
{
    bool exact = true;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *b = f32 + i * 4;
        exact = exact && b[0] == 0 && b[1] == 0;
        out[i] = (uint16_t)(b[2] | (uint16_t)(b[3] << 8));
    }
    return exact;
}

float rf_round_bf16(float x)
{
    uint32_t u = 0;
    memcpy(&u, &x, sizeof u);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        u = (u >> 16 | 64U) << 16; /* a quiet NaN, as ggml keeps it */
    } else {
        u = (u + (0x7FFFU + ((u >> 16) & 1U))) >> 16 << 16;
    }
    float y = 0.0f;
    memcpy(&y, &u, sizeof y);
    return y;
}

static void round_bf16_one(const float *x, float *out)
{
    *out = rf_round_bf16(*x);
}

bool rf_dequantize(enum rf_qtype type, const uint8_t *src, size_t blocks, float *dst)
{
    void (*one)(const uint8_t *, float *) = nullptr;
    if (type == RF_Q4_K) {
        one = dequantize_q4_k;
    } else if (type == RF_Q6_K) {
        one = dequantize_q6_k;
    } else if (type == RF_F32) {
        one = dequantize_f32;
    } else if (type == RF_Q8_0) {
        one = dequantize_q8_0;
    } else if (type == RF_Q5_0) {
        one = dequantize_q5_0;
    } else if (type == RF_BF16) {
        one = dequantize_bf16;
    } else if (type == RF_MXFP4) {
        one = dequantize_mxfp4;
    } else if (type == RF_NVFP4) {
        one = dequantize_nvfp4;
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

bool rf_dequantize_row(enum rf_qtype type, const uint8_t *table, size_t row, uint32_t n, float *dst)
{
    const size_t bytes = rf_qtype_row_bytes(type, n);
    return bytes > 0 &&
           rf_dequantize(type, table + row * bytes, n / rf_qtype_block_weights(type), dst);
}

bool rf_matvec_ref(enum rf_qtype type, const uint8_t *weights, size_t rows, size_t k,
                   const float *x, float *y, double *magnitude)
{
    const size_t block_weights = rf_qtype_block_weights(type);
    if (!rf_qtype_supported(type) || block_weights == 0 || k % block_weights != 0) {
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

/* ggml's Q8_K of 256 inputs, dequantized (quantize_row_q8_K_ref). */
static void round_q8_k(const float *x, float *out)
{
    float amax = 0.0f;
    float max = 0.0f;
    for (size_t j = 0; j < 256; j++) {
        if (fabsf(x[j]) > amax) {
            amax = fabsf(x[j]);
            max = x[j];
        }
    }
    if (amax == 0.0f) {
        for (size_t j = 0; j < 256; j++) {
            out[j] = 0.0f;
        }
        return;
    }
    const float iscale = -127.0f / max;
    const float scale = 1.0f / iscale; /* 0 when iscale is inf (max under ~4e-37): zeros */
    for (size_t j = 0; j < 256; j++) {
        const float q = fminf(127.0f, rintf(iscale * x[j]));
        out[j] = scale != 0.0f ? scale * q : 0.0f;
    }
}

/* ggml's Q8_0 of 32 inputs as x86 computes it (quantize_row_q8_0, AVX), dequantized. A block
 * whose scale rounds to 0 in f16 is zeros: its quants do not matter then, and for an amax
 * under ~4e-37 (subnormal squares) 127 / amax is inf, and 0 * inf would be NaN. */
static void round_q8_0(const float *x, float *out)
{
    float amax = 0.0f;
    for (size_t j = 0; j < 32; j++) {
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float scale = rf_half_to_float(rf_float_to_half(amax / 127.0f));
    const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (size_t j = 0; j < 32; j++) {
        out[j] = scale != 0.0f ? scale * rintf(x[j] * inverse) : 0.0f;
    }
}

bool rf_ggml_round_input(enum rf_qtype weight_type, const float *x, size_t k, float *out)
{
    size_t block = 0;
    void (*round_block)(const float *, float *) = nullptr;
    if (weight_type == RF_Q4_K || weight_type == RF_Q6_K) {
        block = 256;
        round_block = round_q8_k;
    } else if (weight_type == RF_Q8_0 || weight_type == RF_Q5_0 || weight_type == RF_MXFP4 ||
               weight_type == RF_NVFP4) {
        block = 32;
        round_block = round_q8_0;
    } else if (weight_type == RF_BF16) {
        block = 1;
        round_block = round_bf16_one;
    }
    if (round_block == nullptr || k % block != 0) {
        return false;
    }
    for (size_t b = 0; b < k; b += block) {
        round_block(x + b, out + b);
    }
    return true;
}

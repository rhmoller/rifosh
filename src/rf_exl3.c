#include "rf_exl3.h"

#include "rf_half.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static constexpr float had128_scale = 0.08838834764831845f; /* 1 / sqrt(128) */

/* Exact float32 values of MUL1 decode for every possible byte-sum 0..1020 (avoids per-weight
 * half<->float bit conversions during CPU ring decoding of embeddings and Qwen4 PLE tables). */
static float mul1_f32_lut[1021];
static pthread_once_t mul1_lut_once = PTHREAD_ONCE_INIT;

static void init_mul1_lut(void)
{
    const float k_inv = rf_half_to_float(0x1EEEU);
    const float k_bias = rf_half_to_float(0xC931U);
    for (uint32_t b = 0; b <= 1020U; b++) {
        const float h = rf_half_to_float((uint16_t)(0x6400U + b));
        mul1_f32_lut[b] = rf_half_to_float(rf_float_to_half(fmaf(h, k_inv, k_bias)));
    }
}

static const float *get_mul1_lut(void)
{
    (void)pthread_once(&mul1_lut_once, init_mul1_lut);
    return mul1_f32_lut;
}

bool rf_exl3_valid_rate(uint8_t bits, bool half_bit, enum rf_exl3_cb cb)
{
    if (cb != RF_EXL3_3INST && cb != RF_EXL3_MCG && cb != RF_EXL3_MUL1) {
        return false;
    }
    if (half_bit) {
        return cb == RF_EXL3_MUL1 && bits >= 1 && bits <= 3;
    }
    return bits >= 1 && bits <= 8;
}

uint32_t rf_exl3_tile_u16(uint8_t bits, bool half_bit)
{
    if (half_bit) {
        if (bits < 1 || bits > 3) {
            return 0;
        }
        return (uint32_t)bits * 16U + 8U;
    }
    if (bits < 1 || bits > 8) {
        return 0;
    }
    return (uint32_t)bits * 16U;
}

size_t rf_exl3_tile_bytes(uint8_t bits, bool half_bit)
{
    return (size_t)rf_exl3_tile_u16(bits, half_bit) * sizeof(uint16_t);
}

bool rf_exl3_rate_from_tile_u16(uint64_t tile_u16, enum rf_exl3_cb cb, uint8_t *bits,
                                bool *half_bit)
{
    if (tile_u16 < 16 || tile_u16 > 128 || (tile_u16 % 8U) != 0) {
        return false;
    }
    const bool half = (tile_u16 % 16U) == 8U;
    const uint8_t b = (uint8_t)(tile_u16 / 16U);
    if (!rf_exl3_valid_rate(b, half, cb)) {
        return false;
    }
    *bits = b;
    *half_bit = half;
    return true;
}

uint16_t rf_exl3_decode_codeword(enum rf_exl3_cb cb, uint16_t idx)
{
    uint32_t x = idx;
    if (cb == RF_EXL3_3INST) {
        x = x * 89226354U + 64248484U;
        x = (x & 0x8FFF8FFFU) ^ 0x3B603B60U;
        const float lo = rf_half_to_float((uint16_t)(x & 0xFFFFU));
        const float hi = rf_half_to_float((uint16_t)(x >> 16));
        return rf_float_to_half(lo + hi);
    }
    if (cb == RF_EXL3_MCG) {
        x *= 0xCBAC1FEDU;
        x = (x & 0x8FFF8FFFU) ^ 0x3B603B60U;
        const float lo = rf_half_to_float((uint16_t)(x & 0xFFFFU));
        const float hi = rf_half_to_float((uint16_t)(x >> 16));
        return rf_float_to_half(lo + hi);
    }
    /* RF_EXL3_MUL1 */
    x *= 0x83DCD12DU;
    const uint32_t bsum =
        (x & 0xFFU) + ((x >> 8) & 0xFFU) + ((x >> 16) & 0xFFU) + ((x >> 24) & 0xFFU);
    const uint16_t sum_h = (uint16_t)(0x6400U + bsum); /* exact f16(1024 + bsum) */
    const float h = rf_half_to_float(sum_h);
    const float k_inv = rf_half_to_float(0x1EEEU);
    const float k_bias = rf_half_to_float(0xC931U);
    return rf_float_to_half(fmaf(h, k_inv, k_bias));
}

/* Reads a 32-bit little-endian word from packed uint16 tile storage. */
static uint32_t load_u32(const uint16_t *tile, uint32_t word_idx)
{
    uint32_t w = 0;
    memcpy(&w, tile + (size_t)word_idx * 2U, sizeof w);
    return w;
}

/* Extracts the 16-bit window ending at bit `b_end` (MSB-first within each uint32, circularly
 * wrapped over `words` 32-bit words). Matches ExLlamaV3's exl3_dq.cuh bit for bit. */
static uint16_t extract_window(const uint16_t *tile, uint32_t words, uint32_t b_end)
{
    const uint32_t b_start = b_end - 16U;
    const uint32_t i0 = (b_start >> 5) % words;
    const uint32_t i1 = ((b_end - 1U) >> 5) % words;
    const uint32_t shift = (32U - (b_end & 31U)) & 31U;
    const uint32_t a = load_u32(tile, i0);
    const uint32_t b = load_u32(tile, i1);
    const uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint16_t)((merged >> shift) & 0xFFFFU);
}

bool rf_exl3_reconstruct_tile(const uint16_t *tile, uint8_t bits, bool half_bit, enum rf_exl3_cb cb,
                              uint16_t out[RF_EXL3_TILE_WEIGHTS])
{
    if (tile == nullptr || out == nullptr || !rf_exl3_valid_rate(bits, half_bit, cb)) {
        return false;
    }
    const uint32_t words = half_bit ? 4U * (2U * (uint32_t)bits + 1U) : 8U * (uint32_t)bits;
    const uint32_t total_bits = words * 32U;

    for (uint32_t lane = 0; lane < 32U; lane++) {
        const uint32_t r0 = (lane & 3U) * 2U;
        const uint32_t c_a = (lane >> 3) * 2U + ((lane >> 2) & 1U);
        const uint32_t c_b = c_a + 8U;
        const uint32_t coords[8][2] = {
            {r0, c_a}, {r0 + 1U, c_a}, {r0 + 8U, c_a}, {r0 + 9U, c_a},
            {r0, c_b}, {r0 + 1U, c_b}, {r0 + 8U, c_b}, {r0 + 9U, c_b},
        };
        for (uint32_t j = 0; j < 8U; j++) {
            const uint32_t p = lane * 8U + j;
            uint32_t b_end = 0;
            if (!half_bit) {
                b_end = (p + 1U) * (uint32_t)bits + total_bits;
            } else {
                const uint32_t bits2 = 2U * (uint32_t)bits + 1U;
                b_end = (p >> 1) * bits2 + ((p & 1U) != 0U ? bits2 : (uint32_t)bits) + total_bits;
            }
            const uint16_t cw = extract_window(tile, words, b_end);
            const uint16_t h = rf_exl3_decode_codeword(cb, cw);
            out[coords[j][0] * 16U + coords[j][1]] = h;
        }
    }
    return true;
}

void rf_exl3_had128(const float *x, const uint16_t *pre_scale, const uint16_t *post_scale,
                    uint32_t n, float *y)
{
    for (uint32_t base = 0; base < n; base += RF_EXL3_HAD_SIZE) {
        float buf[RF_EXL3_HAD_SIZE];
        for (uint32_t i = 0; i < RF_EXL3_HAD_SIZE; i++) {
            float v = x[base + i];
            if (pre_scale != nullptr) {
                v *= rf_half_to_float(pre_scale[base + i]);
            }
            buf[i] = v;
        }
        /* 7-stage Sylvester Walsh-Hadamard butterfly. */
        for (uint32_t step = 1U; step < RF_EXL3_HAD_SIZE; step <<= 1) {
            for (uint32_t i = 0; i < RF_EXL3_HAD_SIZE; i += step * 2U) {
                for (uint32_t j = 0; j < step; j++) {
                    const float a = buf[i + j];
                    const float b = buf[i + j + step];
                    buf[i + j] = a + b;
                    buf[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < RF_EXL3_HAD_SIZE; i++) {
            float v = buf[i] * had128_scale;
            if (post_scale != nullptr) {
                v *= rf_half_to_float(post_scale[base + i]);
            }
            y[base + i] = v;
        }
    }
}

static bool matvec_accum_tiles(const struct rf_exl3_weight *w, const float *xh, double *yh,
                               double *ymag)
{
    const uint32_t k_tiles = w->k / RF_EXL3_TILE_DIM;
    const uint32_t n_tiles = w->n_pad / RF_EXL3_TILE_DIM;
    const uint32_t tile_u16 = rf_exl3_tile_u16(w->bits, w->half_bit);
    uint16_t tile[RF_EXL3_TILE_WEIGHTS];

    for (uint32_t kt = 0; kt < k_tiles; kt++) {
        for (uint32_t nt = 0; nt < n_tiles; nt++) {
            const size_t off = ((size_t)kt * n_tiles + nt) * tile_u16;
            if (!rf_exl3_reconstruct_tile(w->trellis + off, w->bits, w->half_bit, w->cb, tile)) {
                return false;
            }
            for (uint32_t kr = 0; kr < RF_EXL3_TILE_DIM; kr++) {
                const double xv = (double)xh[kt * RF_EXL3_TILE_DIM + kr];
                for (uint32_t nc = 0; nc < RF_EXL3_TILE_DIM; nc++) {
                    const double wv = (double)rf_half_to_float(tile[kr * RF_EXL3_TILE_DIM + nc]);
                    const uint32_t col = nt * RF_EXL3_TILE_DIM + nc;
                    yh[col] += xv * wv;
                    if (ymag != nullptr) {
                        ymag[col] += fabs(xv * wv);
                    }
                }
            }
        }
    }
    return true;
}

static void matvec_compute_magnitude(const struct rf_exl3_weight *w, const double *ymag,
                                     double *magnitude)
{
    for (uint32_t base = 0; base < w->n_pad; base += RF_EXL3_HAD_SIZE) {
        double block_sum = 0.0;
        for (uint32_t i = 0; i < RF_EXL3_HAD_SIZE; i++) {
            block_sum += ymag[base + i];
        }
        const double scaled = block_sum * (double)had128_scale;
        for (uint32_t i = 0; i < RF_EXL3_HAD_SIZE && base + i < w->rows; i++) {
            magnitude[base + i] = scaled * fabs((double)rf_half_to_float(w->svh[base + i]));
        }
    }
}

bool rf_exl3_matvec_ref(const struct rf_exl3_weight *w, const float *x, float *y, double *magnitude)
{
    if (w == nullptr || x == nullptr || y == nullptr || w->trellis == nullptr ||
        w->suh == nullptr || w->svh == nullptr || w->k == 0 || w->n_pad == 0 ||
        (w->k % RF_EXL3_HAD_SIZE) != 0 || (w->n_pad % RF_EXL3_HAD_SIZE) != 0 || w->rows == 0 ||
        w->rows > w->n_pad || !rf_exl3_valid_rate(w->bits, w->half_bit, w->cb)) {
        return false;
    }

    float *xh = malloc((size_t)w->k * sizeof *xh);
    double *yh = calloc((size_t)w->n_pad, sizeof *yh);
    double *ymag = magnitude != nullptr ? calloc((size_t)w->n_pad, sizeof *ymag) : nullptr;
    float *y_full = malloc((size_t)w->n_pad * sizeof *y_full);
    if (xh == nullptr || yh == nullptr || y_full == nullptr ||
        (magnitude != nullptr && ymag == nullptr)) {
        free(xh);
        free(yh);
        free(ymag);
        free(y_full);
        return false;
    }

    rf_exl3_had128(x, w->suh, nullptr, w->k, xh);
    /* Match GPU rotated input precision (FP16 xh). */
    for (uint32_t i = 0; i < w->k; i++) {
        xh[i] = rf_half_to_float(rf_float_to_half(xh[i]));
    }

    const bool ok = matvec_accum_tiles(w, xh, yh, ymag);
    if (ok) {
        for (uint32_t i = 0; i < w->n_pad; i++) {
            y_full[i] = (float)yh[i];
        }
        rf_exl3_had128(y_full, nullptr, w->svh, w->n_pad, y_full);
        memcpy(y, y_full, (size_t)w->rows * sizeof *y);
        if (magnitude != nullptr) {
            matvec_compute_magnitude(w, ymag, magnitude);
        }
    }

    free(xh);
    free(yh);
    free(ymag);
    free(y_full);
    return ok;
}

bool rf_exl3_dequant_ring(const uint16_t *packed, uint32_t dim, uint8_t bits, const float *signs,
                          const float *bias, float *out)
{
    if (packed == nullptr || out == nullptr || dim == 0 || dim > RF_EXL3_EMBED_GROUP ||
        (dim % 16U) != 0 || bits < 1 || bits > 8) {
        return false;
    }
    if (signs != nullptr && (dim & (dim - 1U)) != 0) {
        return false;
    }
    const float scale = rf_half_to_float(packed[0]);
    const uint16_t *stream = packed + 1;
    const uint32_t words = (dim * (uint32_t)bits) / 16U;
    const uint32_t mask = (1U << bits) - 1U;
    uint32_t syms[RF_EXL3_EMBED_GROUP];

    for (uint32_t i = 0; i < dim; i++) {
        const uint32_t bit = i * (uint32_t)bits;
        const uint32_t w0 = bit >> 4U;
        const uint32_t w1 = (w0 + 1U) % words;
        const uint32_t win = (uint32_t)stream[w0] | ((uint32_t)stream[w1] << 16U);
        syms[i] = (win >> (bit & 15U)) & mask;
    }

    const float *lut = get_mul1_lut();
    const uint32_t n_steps = (15U + (uint32_t)bits) / (uint32_t)bits;
    for (uint32_t i = 0; i < dim; i++) {
        uint32_t state = 0;
        for (uint32_t j = 0; j < n_steps; j++) {
            const uint32_t prev = (i + dim - j) % dim;
            state |= syms[prev] << (j * (uint32_t)bits);
        }
        const uint32_t x = (state & 0xFFFFU) * 0x83DCD12DU;
        const uint32_t bsum =
            (x & 0xFFU) + ((x >> 8) & 0xFFU) + ((x >> 16) & 0xFFU) + ((x >> 24) & 0xFFU);
        out[i] = lut[bsum] * scale;
    }

    if (signs != nullptr) {
        for (uint32_t step = 1; step < dim; step <<= 1U) {
            for (uint32_t i = 0; i < dim; i += step << 1U) {
                for (uint32_t j = 0; j < step; j++) {
                    const float a = out[i + j];
                    const float b = out[i + j + step];
                    out[i + j] = a + b;
                    out[i + j + step] = a - b;
                }
            }
        }
        const float inv = 1.0f / sqrtf((float)dim);
        for (uint32_t i = 0; i < dim; i++) {
            out[i] = out[i] * inv * signs[i];
        }
    }

    if (bias != nullptr) {
        for (uint32_t i = 0; i < dim; i++) {
            out[i] += bias[i];
        }
    }
    return true;
}

bool rf_exl3_dequant_embed_row(const uint16_t *row_packed, uint32_t hidden, uint8_t bits,
                               const float *signs, float *out)
{
    if (row_packed == nullptr || signs == nullptr || out == nullptr || hidden == 0 || bits < 1 ||
        bits > 8) {
        return false;
    }
    const uint32_t groups = (hidden + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP;
    const size_t group_words = 1U + 16U * (size_t)bits;
    float tmp[RF_EXL3_EMBED_GROUP];
    for (uint32_t g = 0; g < groups; g++) {
        if (!rf_exl3_dequant_ring(row_packed + (size_t)g * group_words, RF_EXL3_EMBED_GROUP, bits,
                                  signs + (size_t)g * RF_EXL3_EMBED_GROUP, nullptr, tmp)) {
            return false;
        }
        const uint32_t base = g * RF_EXL3_EMBED_GROUP;
        const uint32_t take =
            hidden - base < RF_EXL3_EMBED_GROUP ? hidden - base : RF_EXL3_EMBED_GROUP;
        memcpy(out + base, tmp, (size_t)take * sizeof *out);
    }
    return true;
}

#include "rf_exl3.h"
#include "rf_half.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

RF_TEST(exl3_valid_rates_and_tile_sizes)
{
    for (uint8_t b = 1; b <= 8; b++) {
        RF_CHECK(rf_exl3_valid_rate(b, false, RF_EXL3_3INST));
        RF_CHECK(rf_exl3_valid_rate(b, false, RF_EXL3_MCG));
        RF_CHECK(rf_exl3_valid_rate(b, false, RF_EXL3_MUL1));
        RF_CHECK_UINT_EQ(rf_exl3_tile_u16(b, false), (uint32_t)b * 16U);
        RF_CHECK_UINT_EQ(rf_exl3_tile_bytes(b, false), (size_t)b * 32U);
    }
    for (uint8_t b = 1; b <= 3; b++) {
        RF_CHECK(!rf_exl3_valid_rate(b, true, RF_EXL3_3INST));
        RF_CHECK(!rf_exl3_valid_rate(b, true, RF_EXL3_MCG));
        RF_CHECK(rf_exl3_valid_rate(b, true, RF_EXL3_MUL1));
        RF_CHECK_UINT_EQ(rf_exl3_tile_u16(b, true), (uint32_t)b * 16U + 8U);
        RF_CHECK_UINT_EQ(rf_exl3_tile_bytes(b, true), (size_t)(2U * b + 1U) * 16U);
    }
    RF_CHECK(!rf_exl3_valid_rate(0, false, RF_EXL3_MUL1));
    RF_CHECK(!rf_exl3_valid_rate(9, false, RF_EXL3_MUL1));
    RF_CHECK(!rf_exl3_valid_rate(4, true, RF_EXL3_MUL1));

    uint8_t bits = 0;
    bool half = false;
    RF_CHECK(rf_exl3_rate_from_tile_u16(56, RF_EXL3_MUL1, &bits, &half));
    RF_CHECK_UINT_EQ(bits, 3);
    RF_CHECK(half);
    RF_CHECK(!rf_exl3_rate_from_tile_u16(56, RF_EXL3_MCG, &bits, &half));
    RF_CHECK(rf_exl3_rate_from_tile_u16(128, RF_EXL3_MUL1, &bits, &half));
    RF_CHECK_UINT_EQ(bits, 8);
    RF_CHECK(!half);
}

RF_TEST(exl3_codebooks_are_finite_and_bounded)
{
    double mean_mul1 = 0.0;
    float max_mul1 = 0.0f;
    for (uint32_t i = 0; i < 65536U; i++) {
        const uint16_t h0 = rf_exl3_decode_codeword(RF_EXL3_3INST, (uint16_t)i);
        const uint16_t h1 = rf_exl3_decode_codeword(RF_EXL3_MCG, (uint16_t)i);
        const uint16_t h2 = rf_exl3_decode_codeword(RF_EXL3_MUL1, (uint16_t)i);
        const float f0 = rf_half_to_float(h0);
        const float f1 = rf_half_to_float(h1);
        const float f2 = rf_half_to_float(h2);
        RF_CHECK(isfinite(f0));
        RF_CHECK(isfinite(f1));
        RF_CHECK(isfinite(f2));
        if (fabsf(f2) > max_mul1) {
            max_mul1 = fabsf(f2);
        }
        mean_mul1 += (double)f2;
    }
    mean_mul1 /= 65536.0;
    RF_CHECK(fabs(mean_mul1) < 0.05);
    RF_CHECK(max_mul1 <= 3.6f && max_mul1 > 3.0f);
}

/* Orthonormal H_128 is its own inverse: H_128(H_128(x)) == x up to float rounding. */
RF_PROPERTY(exl3_had128_is_involutive, 64)
{
    float x[256];
    float mid[256];
    float back[256];
    for (size_t i = 0; i < 256; i++) {
        const uint64_t r = rf_gen_below(gen, 2001U);
        x[i] = ((float)r - 1000.0f) * 0.01f;
    }
    rf_exl3_had128(x, nullptr, nullptr, 256, mid);
    rf_exl3_had128(mid, nullptr, nullptr, 256, back);
    double max_err = 0.0;
    for (size_t i = 0; i < 256; i++) {
        const double e = fabs((double)x[i] - (double)back[i]);
        if (e > max_err) {
            max_err = e;
        }
    }
    RF_CHECK(max_err < 1e-4);
}

/* Reconstructing every valid rate touches all 256 entries and produces finite binary16 values. */
RF_TEST(exl3_reconstruct_all_rates)
{
    uint16_t tile[128];
    for (uint32_t i = 0; i < 128; i++) {
        tile[i] = (uint16_t)(i * 40503U + 12345U);
    }
    const struct {
        uint8_t bits;
        bool half;
        enum rf_exl3_cb cb;
    } cases[] = {
        {1, false, RF_EXL3_3INST}, {2, false, RF_EXL3_MCG},  {3, false, RF_EXL3_MUL1},
        {4, false, RF_EXL3_MUL1},  {5, false, RF_EXL3_MUL1}, {6, false, RF_EXL3_MUL1},
        {7, false, RF_EXL3_MUL1},  {8, false, RF_EXL3_MUL1}, {1, true, RF_EXL3_MUL1},
        {2, true, RF_EXL3_MUL1},   {3, true, RF_EXL3_MUL1},
    };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        uint16_t out[RF_EXL3_TILE_WEIGHTS];
        memset(out, 0xFF, sizeof out); /* NaN sentinel */
        RF_CHECK(rf_exl3_reconstruct_tile(tile, cases[c].bits, cases[c].half, cases[c].cb, out));
        for (size_t i = 0; i < RF_EXL3_TILE_WEIGHTS; i++) {
            RF_CHECK(isfinite(rf_half_to_float(out[i])));
        }
    }
}

/* Scaling x by c scales rf_exl3_matvec_ref(w, x) by c (up to f16 xh rounding). */
RF_TEST(exl3_matvec_ref_linearity)
{
    constexpr uint32_t k = 128;
    constexpr uint32_t n = 128;
    constexpr uint32_t tile_u16 = 56; /* 3.5 bpw */
    const size_t n_tiles = (size_t)(k / 16) * (n / 16);
    uint16_t *trellis = calloc(n_tiles * tile_u16, sizeof *trellis);
    uint16_t suh[k];
    uint16_t svh[n];
    float x1[k];
    float x2[k];
    float y1[n];
    float y2[n];
    double mag[n];
    RF_CHECK(trellis != nullptr);
    if (trellis == nullptr) {
        return;
    }
    uint32_t s = 0x12345678U;
    for (size_t i = 0; i < n_tiles * tile_u16; i++) {
        s = s * 1664525U + 1013904223U;
        trellis[i] = (uint16_t)(s >> 16);
    }
    for (uint32_t i = 0; i < k; i++) {
        suh[i] = rf_float_to_half((i & 1U) != 0 ? -1.0f : 1.0f);
        svh[i] = rf_float_to_half(0.5f + 0.01f * (float)(i & 15U));
        x1[i] = ((float)(int)(i % 17U) - 8.0f) * 0.125f;
        x2[i] = 2.0f * x1[i]; /* power of 2: exact in f16 */
    }
    const struct rf_exl3_weight w = {
        .trellis = trellis,
        .suh = suh,
        .svh = svh,
        .k = k,
        .n_pad = n,
        .rows = n,
        .bits = 3,
        .half_bit = true,
        .cb = RF_EXL3_MUL1,
    };
    RF_CHECK(rf_exl3_matvec_ref(&w, x1, y1, mag));
    RF_CHECK(rf_exl3_matvec_ref(&w, x2, y2, nullptr));
    for (uint32_t i = 0; i < n; i++) {
        RF_CHECK(mag[i] > 0.0);
        RF_CHECK(fabsf(y2[i] - 2.0f * y1[i]) < 1e-4f);
    }
    free(trellis);
}

RF_TEST(exl3_dequant_ring_and_embed_row)
{
    uint16_t packed[1 + 16 * 4];
    packed[0] = rf_float_to_half(0.5f);
    for (size_t i = 1; i < sizeof packed / sizeof packed[0]; i++) {
        packed[i] = (uint16_t)(0x1234U + i * 0x0517U);
    }
    float bias[160];
    for (size_t i = 0; i < 160; i++) {
        bias[i] = (float)i * 0.01f - 0.5f;
    }
    float out_ng[160] = {0};
    RF_REQUIRE(rf_exl3_dequant_ring(packed, 160, 4, nullptr, bias, out_ng));
    for (size_t i = 0; i < 160; i++) {
        RF_CHECK(isfinite(out_ng[i]));
    }
    packed[0] = rf_float_to_half(0.0f);
    RF_REQUIRE(rf_exl3_dequant_ring(packed, 160, 4, nullptr, bias, out_ng));
    for (size_t i = 0; i < 160; i++) {
        RF_CHECK_NEAR(out_ng[i], bias[i], 1e-6, 1e-6);
    }

    packed[0] = rf_float_to_half(1.0f);
    uint16_t emb_row[2 * (1 + 16 * 4)];
    memcpy(emb_row, packed, sizeof packed);
    memcpy(emb_row + (1 + 16 * 4), packed, sizeof packed);
    float signs[512];
    for (size_t i = 0; i < 512; i++) {
        signs[i] = (i & 1U) != 0U ? -1.0f : 1.0f;
    }
    float out_emb[300] = {0};
    RF_REQUIRE(rf_exl3_dequant_embed_row(emb_row, 300, 4, signs, out_emb));
    for (size_t i = 0; i < 44; i++) {
        RF_CHECK_NEAR(out_emb[i], out_emb[256 + i], 1e-6, 1e-6);
    }
    RF_CHECK(!rf_exl3_dequant_ring(packed, 160, 4, signs, nullptr, out_ng));
}

#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void fill_pattern(uint32_t seed, uint16_t *trellis, size_t n_u16, uint16_t *suh, uint32_t k,
                         uint16_t *svh, uint32_t n_pad, float *x, uint32_t tokens)
{
    uint32_t s = seed;
    for (size_t i = 0; i < n_u16; i++) {
        s = s * 1664525U + 1013904223U;
        trellis[i] = (uint16_t)(s >> 16);
    }
    for (uint32_t i = 0; i < k; i++) {
        s = s * 1664525U + 1013904223U;
        const float v = ((s & 1U) != 0 ? -1.0f : 1.0f) * (0.75f + 0.01f * (float)(i & 15U));
        suh[i] = rf_float_to_half(v);
    }
    for (uint32_t i = 0; i < n_pad; i++) {
        s = s * 1664525U + 1013904223U;
        const float v = ((s & 1U) != 0 ? -1.0f : 1.0f) * (0.5f + 0.02f * (float)(i & 15U));
        svh[i] = rf_float_to_half(v);
    }
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < k; i++) {
            s = s * 1664525U + 1013904223U;
            const int v = (int)((s >> 16) % 201U) - 100;
            x[(size_t)t * k + i] = (float)v * 0.005f;
        }
    }
}

static void check_case(uint32_t k, uint32_t n_pad, uint32_t rows, uint32_t tokens, uint8_t bits,
                       bool half_bit, enum rf_exl3_cb cb, bool batch_invariant, bool use_f16_in)
{
    const uint32_t tile_u16 = rf_exl3_tile_u16(bits, half_bit);
    const size_t n_u16 = (size_t)(k / 16U) * (n_pad / 16U) * tile_u16;

    uint16_t *h_trellis = malloc(n_u16 * sizeof *h_trellis);
    uint16_t *h_suh = malloc((size_t)k * sizeof *h_suh);
    uint16_t *h_svh = malloc((size_t)n_pad * sizeof *h_svh);
    float *h_x = malloc((size_t)tokens * k * sizeof *h_x);
    uint16_t *h_x16 = malloc((size_t)tokens * k * sizeof *h_x16);
    float *h_ref = malloc((size_t)tokens * rows * sizeof *h_ref);
    double *h_mag = malloc((size_t)rows * sizeof *h_mag);
    float *h_gpu = malloc((size_t)tokens * rows * sizeof *h_gpu);
    RF_CHECK(h_trellis != nullptr && h_suh != nullptr && h_svh != nullptr && h_x != nullptr &&
             h_x16 != nullptr && h_ref != nullptr && h_mag != nullptr && h_gpu != nullptr);

    fill_pattern(0x51A7U + bits * 131U + (uint32_t)cb * 17U + (half_bit ? 999U : 0U), h_trellis,
                 n_u16, h_suh, k, h_svh, n_pad, h_x, tokens);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        h_x16[i] = rf_float_to_half(h_x[i]);
        if (use_f16_in) {
            h_x[i] = rf_half_to_float(h_x16[i]);
        }
    }

    const struct rf_exl3_weight hw = {
        .trellis = h_trellis,
        .suh = h_suh,
        .svh = h_svh,
        .k = k,
        .n_pad = n_pad,
        .rows = rows,
        .bits = bits,
        .half_bit = half_bit,
        .cb = cb,
    };
    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(rf_exl3_matvec_ref(&hw, h_x + (size_t)t * k, h_ref + (size_t)t * rows,
                                    t == 0 ? h_mag : nullptr));
    }

    uint16_t *d_trellis = nullptr;
    uint16_t *d_suh = nullptr;
    uint16_t *d_svh = nullptr;
    float *d_x = nullptr;
    uint16_t *d_x16 = nullptr;
    uint16_t *d_xh = nullptr;
    float *d_y = nullptr;
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_trellis, n_u16 * sizeof *d_trellis), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_suh, (size_t)k * sizeof *d_suh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_svh, (size_t)n_pad * sizeof *d_svh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_x, (size_t)tokens * k * sizeof *d_x), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_x16, (size_t)tokens * k * sizeof *d_x16), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_xh, (size_t)tokens * k * sizeof *d_xh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_y, (size_t)tokens * rows * sizeof *d_y), hipSuccess);

    RF_CHECK_INT_EQ(hipMemcpy(d_trellis, h_trellis, n_u16 * sizeof *h_trellis, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_suh, h_suh, (size_t)k * sizeof *h_suh, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_svh, h_svh, (size_t)n_pad * sizeof *h_svh, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_x, h_x, (size_t)tokens * k * sizeof *h_x, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(
        hipMemcpy(d_x16, h_x16, (size_t)tokens * k * sizeof *h_x16, hipMemcpyHostToDevice),
        hipSuccess);

    const struct rf_exl3_weight dw = {
        .trellis = d_trellis,
        .suh = d_suh,
        .svh = d_svh,
        .k = k,
        .n_pad = n_pad,
        .rows = rows,
        .bits = bits,
        .half_bit = half_bit,
        .cb = cb,
    };

    RF_CHECK_INT_EQ(rf_exl3_had128_in(use_f16_in ? nullptr : d_x, use_f16_in ? d_x16 : nullptr, 0,
                                      d_suh, k, tokens, d_xh, nullptr),
                    hipSuccess);
    RF_CHECK_INT_EQ(
        rf_exl3_linear(&dw, d_xh, tokens, d_y, 0, nullptr, 0, batch_invariant, nullptr),
        hipSuccess);
    RF_CHECK_INT_EQ(hipDeviceSynchronize(), hipSuccess);
    RF_CHECK_INT_EQ(
        hipMemcpy(h_gpu, d_y, (size_t)tokens * rows * sizeof *h_gpu, hipMemcpyDeviceToHost),
        hipSuccess);

    double worst_rel = 0.0;
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t r = 0; r < rows; r++) {
            const float g = h_gpu[(size_t)t * rows + r];
            const float ref = h_ref[(size_t)t * rows + r];
            RF_CHECK(isfinite(g));
            const double scale = h_mag[r] > 1e-6 ? h_mag[r] : 1.0;
            const double rel = fabs((double)g - (double)ref) / scale;
            if (rel > worst_rel) {
                worst_rel = rel;
            }
        }
    }
    RF_CHECK(worst_rel < 5e-4);

    (void)hipFree(d_trellis);
    (void)hipFree(d_suh);
    (void)hipFree(d_svh);
    (void)hipFree(d_x);
    (void)hipFree(d_x16);
    (void)hipFree(d_xh);
    (void)hipFree(d_y);
    free(h_trellis);
    free(h_suh);
    free(h_svh);
    free(h_x);
    free(h_x16);
    free(h_ref);
    free(h_mag);
    free(h_gpu);
}

RF_TEST(exl3_gpu_matches_cpu_all_rates_and_codebooks)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    /* All 11 rates on MUL1 (T=1 fdot2), plus MCG and 3INST, plus trimmed rows (197 < 256). */
    for (uint8_t b = 1; b <= 8; b++) {
        check_case(256, 256, 197, 1, b, false, RF_EXL3_MUL1, false, false);
    }
    for (uint8_t b = 1; b <= 3; b++) {
        check_case(256, 256, 197, 1, b, true, RF_EXL3_MUL1, false, false);
    }
    check_case(256, 128, 128, 1, 3, false, RF_EXL3_3INST, false, false);
    check_case(256, 128, 128, 1, 4, false, RF_EXL3_MCG, false, false);
}

RF_TEST(exl3_gpu_multitoken_fdot2_wmma16_and_prefill_wmma48)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    /* fdot2 multi-token T=2,3,4 */
    check_case(256, 256, 256, 2, 3, true, RF_EXL3_MUL1, false, false);
    check_case(256, 256, 256, 3, 4, false, RF_EXL3_MUL1, false, false);
    check_case(256, 256, 197, 4, 6, false, RF_EXL3_MUL1, false, true);
    /* WMMA16 T=1, 7, 16 */
    check_case(256, 256, 197, 1, 3, true, RF_EXL3_MUL1, true, true);
    check_case(256, 256, 197, 7, 3, true, RF_EXL3_MUL1, true, true);
    check_case(256, 256, 197, 16, 4, false, RF_EXL3_MUL1, true, false);
    /* WMMA48 prefill T=65 (spans 2 x 48-token tiles with partial tail) */
    check_case(256, 256, 197, 65, 3, true, RF_EXL3_MUL1, false, true);
    check_case(256, 256, 197, 50, 8, false, RF_EXL3_MUL1, false, false);
}

RF_TEST(exl3_gpu_wmma16_is_bit_invariant_and_pruned_gather_matches)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    constexpr uint32_t k = 256;
    constexpr uint32_t n_pad = 384;
    constexpr uint32_t rows = 350;
    constexpr uint32_t tokens = 9;
    constexpr uint8_t bits = 3;
    constexpr bool half_bit = true;
    const size_t n_u16 = (size_t)(k / 16U) * (n_pad / 16U) * rf_exl3_tile_u16(bits, half_bit);

    uint16_t *h_trellis = malloc(n_u16 * sizeof *h_trellis);
    uint16_t *h_suh = malloc((size_t)k * sizeof *h_suh);
    uint16_t *h_svh = malloc((size_t)n_pad * sizeof *h_svh);
    float *h_x = malloc((size_t)tokens * k * sizeof *h_x);
    float *h_y_batch = malloc((size_t)tokens * rows * sizeof *h_y_batch);
    float *h_y_one = malloc((size_t)rows * sizeof *h_y_one);
    RF_CHECK(h_trellis != nullptr && h_suh != nullptr && h_svh != nullptr && h_x != nullptr &&
             h_y_batch != nullptr && h_y_one != nullptr);
    fill_pattern(0xBADC0DEU, h_trellis, n_u16, h_suh, k, h_svh, n_pad, h_x, tokens);

    uint16_t *d_trellis = nullptr;
    uint16_t *d_suh = nullptr;
    uint16_t *d_svh = nullptr;
    float *d_x = nullptr;
    uint16_t *d_xh = nullptr;
    float *d_y = nullptr;
    float *d_y1 = nullptr;
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_trellis, n_u16 * sizeof *d_trellis), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_suh, (size_t)k * sizeof *d_suh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_svh, (size_t)n_pad * sizeof *d_svh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_x, (size_t)tokens * k * sizeof *d_x), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_xh, (size_t)tokens * k * sizeof *d_xh), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_y, (size_t)tokens * rows * sizeof *d_y), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_y1, (size_t)rows * sizeof *d_y1), hipSuccess);

    RF_CHECK_INT_EQ(hipMemcpy(d_trellis, h_trellis, n_u16 * sizeof *h_trellis, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_suh, h_suh, (size_t)k * sizeof *h_suh, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_svh, h_svh, (size_t)n_pad * sizeof *h_svh, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_x, h_x, (size_t)tokens * k * sizeof *h_x, hipMemcpyHostToDevice),
                    hipSuccess);

    const struct rf_exl3_weight dw = {
        .trellis = d_trellis,
        .suh = d_suh,
        .svh = d_svh,
        .k = k,
        .n_pad = n_pad,
        .rows = rows,
        .bits = bits,
        .half_bit = half_bit,
        .cb = RF_EXL3_MUL1,
    };

    RF_CHECK_INT_EQ(rf_exl3_had128_in(d_x, nullptr, 0, d_suh, k, tokens, d_xh, nullptr), hipSuccess);
    RF_CHECK_INT_EQ(rf_exl3_linear(&dw, d_xh, tokens, d_y, 0, nullptr, 0, true, nullptr),
                    hipSuccess);
    RF_CHECK_INT_EQ(rf_exl3_linear(&dw, d_xh, 1, d_y1, 0, nullptr, 0, true, nullptr), hipSuccess);
    RF_CHECK_INT_EQ(hipDeviceSynchronize(), hipSuccess);
    RF_CHECK_INT_EQ(
        hipMemcpy(h_y_batch, d_y, (size_t)tokens * rows * sizeof *h_y_batch, hipMemcpyDeviceToHost),
        hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(h_y_one, d_y1, (size_t)rows * sizeof *h_y_one, hipMemcpyDeviceToHost),
                    hipSuccess);
    RF_CHECK_INT_EQ(memcmp(h_y_batch, h_y_one, (size_t)rows * sizeof(float)), 0);

    /* Pruned block_ids = {2, 0} + gather_rows must match full output bit-for-bit. */
    const uint32_t h_blocks[2] = {2U, 0U};
    const uint32_t h_pos[4] = {0U + 10U, 128U + 5U, 0U + 93U, 128U + 127U};
    const uint32_t want_col[4] = {256U + 10U, 5U, 256U + 93U, 127U};
    uint32_t *d_blocks = nullptr;
    uint32_t *d_pos = nullptr;
    float *d_by = nullptr;
    float *d_g = nullptr;
    float h_g[tokens * 4];
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_blocks, sizeof h_blocks), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_pos, sizeof h_pos), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_by, (size_t)tokens * 256U * sizeof *d_by), hipSuccess);
    RF_CHECK_INT_EQ(hipMalloc((void **)&d_g, sizeof h_g), hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_blocks, h_blocks, sizeof h_blocks, hipMemcpyHostToDevice),
                    hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(d_pos, h_pos, sizeof h_pos, hipMemcpyHostToDevice), hipSuccess);

    RF_CHECK_INT_EQ(rf_exl3_linear(&dw, d_xh, tokens, d_by, 0, d_blocks, 2, true, nullptr),
                    hipSuccess);
    RF_CHECK_INT_EQ(rf_exl3_gather_rows(d_by, 256, d_pos, 4, tokens, d_g, 0, nullptr), hipSuccess);
    RF_CHECK_INT_EQ(hipDeviceSynchronize(), hipSuccess);
    RF_CHECK_INT_EQ(hipMemcpy(h_g, d_g, sizeof h_g, hipMemcpyDeviceToHost), hipSuccess);
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < 4; i++) {
            RF_CHECK(h_g[t * 4U + i] == h_y_batch[(size_t)t * rows + want_col[i]]);
        }
    }

    (void)hipFree(d_blocks);
    (void)hipFree(d_pos);
    (void)hipFree(d_by);
    (void)hipFree(d_g);
    (void)hipFree(d_trellis);
    (void)hipFree(d_suh);
    (void)hipFree(d_svh);
    (void)hipFree(d_x);
    (void)hipFree(d_xh);
    (void)hipFree(d_y);
    (void)hipFree(d_y1);
    free(h_trellis);
    free(h_suh);
    free(h_svh);
    free(h_x);
    free(h_y_batch);
    free(h_y_one);
}

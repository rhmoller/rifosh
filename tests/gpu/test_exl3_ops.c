#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static bool floats_same_bits(const float *a, const float *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = 0;
        uint32_t ub = 0;
        memcpy(&ua, &a[i], sizeof ua);
        memcpy(&ub, &b[i], sizeof ub);
        if (ua != ub) {
            return false;
        }
    }
    return true;
}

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
    if (h_trellis == nullptr || h_suh == nullptr || h_svh == nullptr || h_x == nullptr ||
        h_x16 == nullptr || h_ref == nullptr || h_mag == nullptr || h_gpu == nullptr) {
        free(h_trellis);
        free(h_suh);
        free(h_svh);
        free(h_x);
        free(h_x16);
        free(h_ref);
        free(h_mag);
        free(h_gpu);
        return;
    }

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
    bool ok =
        hipMalloc((void **)&d_trellis, n_u16 * sizeof *d_trellis) == hipSuccess &&
        hipMalloc((void **)&d_suh, (size_t)k * sizeof *d_suh) == hipSuccess &&
        hipMalloc((void **)&d_svh, (size_t)n_pad * sizeof *d_svh) == hipSuccess &&
        hipMalloc((void **)&d_x, (size_t)tokens * k * sizeof *d_x) == hipSuccess &&
        hipMalloc((void **)&d_x16, (size_t)tokens * k * sizeof *d_x16) == hipSuccess &&
        hipMalloc((void **)&d_xh, (size_t)tokens * k * sizeof *d_xh) == hipSuccess &&
        hipMalloc((void **)&d_y, (size_t)tokens * rows * sizeof *d_y) == hipSuccess &&
        hipMemcpy(d_trellis, h_trellis, n_u16 * sizeof *h_trellis, hipMemcpyHostToDevice) ==
            hipSuccess &&
        hipMemcpy(d_suh, h_suh, (size_t)k * sizeof *h_suh, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_svh, h_svh, (size_t)n_pad * sizeof *h_svh, hipMemcpyHostToDevice) ==
            hipSuccess &&
        hipMemcpy(d_x, h_x, (size_t)tokens * k * sizeof *h_x, hipMemcpyHostToDevice) ==
            hipSuccess &&
        hipMemcpy(d_x16, h_x16, (size_t)tokens * k * sizeof *h_x16, hipMemcpyHostToDevice) ==
            hipSuccess;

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

    ok = ok &&
         rf_exl3_had128_in(use_f16_in ? nullptr : d_x, use_f16_in ? d_x16 : nullptr, 0, d_suh, k,
                           tokens, d_xh, nullptr) == hipSuccess &&
         rf_exl3_linear(&dw, d_xh, tokens, d_y, 0, nullptr, 0, batch_invariant, nullptr) ==
             hipSuccess &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(h_gpu, d_y, (size_t)tokens * rows * sizeof *h_gpu, hipMemcpyDeviceToHost) ==
             hipSuccess;
    RF_CHECK(ok);

    double worst_rel = 0.0;
    for (uint32_t t = 0; ok && t < tokens; t++) {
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
    if (h_trellis == nullptr || h_suh == nullptr || h_svh == nullptr || h_x == nullptr ||
        h_y_batch == nullptr || h_y_one == nullptr) {
        free(h_trellis);
        free(h_suh);
        free(h_svh);
        free(h_x);
        free(h_y_batch);
        free(h_y_one);
        return;
    }
    fill_pattern(0xBADC0DEU, h_trellis, n_u16, h_suh, k, h_svh, n_pad, h_x, tokens);

    uint16_t *d_trellis = nullptr;
    uint16_t *d_suh = nullptr;
    uint16_t *d_svh = nullptr;
    float *d_x = nullptr;
    uint16_t *d_xh = nullptr;
    float *d_y = nullptr;
    float *d_y1 = nullptr;
    const uint32_t h_blocks[2] = {2U, 0U};
    const uint32_t h_pos[4] = {0U + 10U, 128U + 5U, 0U + 93U, 128U + 127U};
    const uint32_t want_col[4] = {256U + 10U, 5U, 256U + 93U, 127U};
    uint32_t *d_blocks = nullptr;
    uint32_t *d_pos = nullptr;
    float *d_by = nullptr;
    float *d_g = nullptr;
    float h_g[tokens * 4] = {0};

    bool ok =
        hipMalloc((void **)&d_trellis, n_u16 * sizeof *d_trellis) == hipSuccess &&
        hipMalloc((void **)&d_suh, (size_t)k * sizeof *d_suh) == hipSuccess &&
        hipMalloc((void **)&d_svh, (size_t)n_pad * sizeof *d_svh) == hipSuccess &&
        hipMalloc((void **)&d_x, (size_t)tokens * k * sizeof *d_x) == hipSuccess &&
        hipMalloc((void **)&d_xh, (size_t)tokens * k * sizeof *d_xh) == hipSuccess &&
        hipMalloc((void **)&d_y, (size_t)tokens * rows * sizeof *d_y) == hipSuccess &&
        hipMalloc((void **)&d_y1, (size_t)rows * sizeof *d_y1) == hipSuccess &&
        hipMemcpy(d_trellis, h_trellis, n_u16 * sizeof *h_trellis, hipMemcpyHostToDevice) ==
            hipSuccess &&
        hipMemcpy(d_suh, h_suh, (size_t)k * sizeof *h_suh, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_svh, h_svh, (size_t)n_pad * sizeof *h_svh, hipMemcpyHostToDevice) ==
            hipSuccess &&
        hipMemcpy(d_x, h_x, (size_t)tokens * k * sizeof *h_x, hipMemcpyHostToDevice) == hipSuccess;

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

    ok = ok && rf_exl3_had128_in(d_x, nullptr, 0, d_suh, k, tokens, d_xh, nullptr) == hipSuccess &&
         rf_exl3_linear(&dw, d_xh, tokens, d_y, 0, nullptr, 0, true, nullptr) == hipSuccess &&
         rf_exl3_linear(&dw, d_xh, 1, d_y1, 0, nullptr, 0, true, nullptr) == hipSuccess &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(h_y_batch, d_y, (size_t)tokens * rows * sizeof *h_y_batch,
                   hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(h_y_one, d_y1, (size_t)rows * sizeof *h_y_one, hipMemcpyDeviceToHost) ==
             hipSuccess;
    RF_CHECK(ok);
    if (ok) {
        RF_CHECK(floats_same_bits(h_y_batch, h_y_one, rows));
    }

    /* Pruned block_ids = {2, 0} + gather_rows must match full output bit-for-bit. */
    ok = ok && hipMalloc((void **)&d_blocks, sizeof h_blocks) == hipSuccess &&
         hipMalloc((void **)&d_pos, sizeof h_pos) == hipSuccess &&
         hipMalloc((void **)&d_by, (size_t)tokens * 256U * sizeof *d_by) == hipSuccess &&
         hipMalloc((void **)&d_g, sizeof h_g) == hipSuccess &&
         hipMemcpy(d_blocks, h_blocks, sizeof h_blocks, hipMemcpyHostToDevice) == hipSuccess &&
         hipMemcpy(d_pos, h_pos, sizeof h_pos, hipMemcpyHostToDevice) == hipSuccess &&
         rf_exl3_linear(&dw, d_xh, tokens, d_by, 0, d_blocks, 2, true, nullptr) == hipSuccess &&
         rf_exl3_gather_rows(d_by, 256, d_pos, 4, tokens, d_g, 0, nullptr) == hipSuccess &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(h_g, d_g, sizeof h_g, hipMemcpyDeviceToHost) == hipSuccess;
    RF_CHECK(ok);
    for (uint32_t t = 0; ok && t < tokens; t++) {
        for (uint32_t i = 0; i < 4; i++) {
            RF_CHECK(
                floats_same_bits(&h_g[t * 4U + i], &h_y_batch[(size_t)t * rows + want_col[i]], 1));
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

static uint32_t rng_next(uint32_t *s)
{
    *s = *s * 1664525U + 1013904223U;
    return *s;
}

static float rng_f(uint32_t *s)
{
    return (float)((int)((rng_next(s) >> 16) % 201U) - 100) * 0.01f;
}

struct moe_ref_inputs {
    const uint16_t *gate_t;
    const uint16_t *up_t;
    const uint16_t *dn_t;
    const uint16_t *gsuh;
    const uint16_t *gsvh;
    const uint16_t *usuh;
    const uint16_t *usvh;
    const uint16_t *dsuh;
    const uint16_t *dsvh;
    const float *x;
    size_t exp_u16;
    size_t dn_u16;
    uint32_t k;
    uint32_t ff;
    uint8_t bits;
    bool half_bit;
    float gate_cap;
    float up_cap;
};

static bool verify_moe_pick(const struct moe_ref_inputs *in, uint32_t p, uint32_t e, uint32_t tok,
                            const float *g_dec, const float *g_grp, const float *g_gemm,
                            const float *u_dec, const float *dn_dec, const float *dn_grp,
                            const float *dn_gemm)
{
    const uint32_t k = in->k;
    const uint32_t ff = in->ff;
    const struct rf_exl3_weight wg_ref = {
        .trellis = in->gate_t + (size_t)e * in->exp_u16,
        .suh = in->gsuh + (size_t)e * k,
        .svh = in->gsvh + (size_t)e * ff,
        .k = k,
        .n_pad = ff,
        .rows = ff,
        .bits = in->bits,
        .half_bit = in->half_bit,
        .cb = RF_EXL3_MUL1,
    };
    const struct rf_exl3_weight wu_ref = {
        .trellis = in->up_t + (size_t)e * in->exp_u16,
        .suh = in->usuh + (size_t)e * k,
        .svh = in->usvh + (size_t)e * ff,
        .k = k,
        .n_pad = ff,
        .rows = ff,
        .bits = in->bits,
        .half_bit = in->half_bit,
        .cb = RF_EXL3_MUL1,
    };
    const struct rf_exl3_weight wd_ref = {
        .trellis = in->dn_t + (size_t)e * in->dn_u16,
        .suh = in->dsuh + (size_t)e * ff,
        .svh = in->dsvh + (size_t)e * k,
        .k = ff,
        .n_pad = k,
        .rows = k,
        .bits = in->bits,
        .half_bit = in->half_bit,
        .cb = RF_EXL3_MUL1,
    };
    float rg[256];
    float ru[256];
    float act[256] = {0};
    float rd[1024];
    double mg[256];
    double md[1024];
    if (!rf_exl3_matvec_ref(&wg_ref, in->x + (size_t)tok * k, rg, mg) ||
        !rf_exl3_matvec_ref(&wu_ref, in->x + (size_t)tok * k, ru, nullptr)) {
        return false;
    }
    for (uint32_t i = 0; i < ff; i++) {
        const float tol = (float)(mg[i] * 2e-3 + 1e-3);
        RF_CHECK(fabsf(g_dec[p * ff + i] - rg[i]) <= tol);
        RF_CHECK(fabsf(g_grp[p * ff + i] - rg[i]) <= tol);
        RF_CHECK(fabsf(g_gemm[p * ff + i] - rg[i]) <= tol);
        const float g = g_dec[p * ff + i];
        const float u = u_dec[p * ff + i];
        act[i] = tanhf(g / in->gate_cap) * in->gate_cap * (1.0f / (1.0f + expf(-g))) *
                 (tanhf(u / in->up_cap) * in->up_cap);
    }
    if (!rf_exl3_matvec_ref(&wd_ref, act, rd, md)) {
        return false;
    }
    for (uint32_t i = 0; i < k; i += 13) {
        const float tol = (float)(md[i] * 2e-3 + 1e-3);
        RF_CHECK(fabsf(dn_dec[p * k + i] - rd[i]) <= tol);
        RF_CHECK(fabsf(dn_grp[p * k + i] - rd[i]) <= tol);
        RF_CHECK(fabsf(dn_gemm[p * k + i] - rd[i]) <= tol);
    }
    return true;
}

RF_TEST(exl3_moe_decode_grouped_sorted_and_swiglu_match_cpu)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    enum {
        E = 6,
        K = 1024, /* 64 k-tiles -> exercises split-K path on decode */
        FF = 256, /* 2 blocks */
        N_USED = 2,
        TOKENS = 6,
        PICKS = TOKENS * N_USED,
    };
    const uint8_t bits = 3;
    const bool half_bit = true;
    const uint32_t tile_u16 = rf_exl3_tile_u16(bits, half_bit);
    const size_t exp_u16 = (size_t)(K / 16U) * (size_t)(FF / 16U) * tile_u16;
    const size_t dn_u16 = (size_t)(FF / 16U) * (size_t)(K / 16U) * tile_u16;

    uint16_t *h_gate_t = calloc((size_t)E * exp_u16, sizeof *h_gate_t);
    uint16_t *h_up_t = calloc((size_t)E * exp_u16, sizeof *h_up_t);
    uint16_t *h_dn_t = calloc((size_t)E * dn_u16, sizeof *h_dn_t);
    uint16_t *h_gsuh = calloc((size_t)E * K, sizeof *h_gsuh);
    uint16_t *h_gsvh = calloc((size_t)E * FF, sizeof *h_gsvh);
    uint16_t *h_usuh = calloc((size_t)E * K, sizeof *h_usuh);
    uint16_t *h_usvh = calloc((size_t)E * FF, sizeof *h_usvh);
    uint16_t *h_dsuh = calloc((size_t)E * FF, sizeof *h_dsuh);
    uint16_t *h_dsvh = calloc((size_t)E * K, sizeof *h_dsvh);
    float *h_x = calloc((size_t)TOKENS * K, sizeof *h_x);
    const bool host_ok = h_gate_t != nullptr && h_up_t != nullptr && h_dn_t != nullptr &&
                         h_gsuh != nullptr && h_gsvh != nullptr && h_usuh != nullptr &&
                         h_usvh != nullptr && h_dsuh != nullptr && h_dsvh != nullptr &&
                         h_x != nullptr;
    RF_CHECK(host_ok);
    if (!host_ok) {
        free(h_x);
        free(h_dsvh);
        free(h_dsuh);
        free(h_usvh);
        free(h_usuh);
        free(h_gsvh);
        free(h_gsuh);
        free(h_dn_t);
        free(h_up_t);
        free(h_gate_t);
        return;
    }

    uint32_t s = 0x51525354U;
    for (size_t i = 0; i < (size_t)E * exp_u16; i++) {
        h_gate_t[i] = (uint16_t)(rng_next(&s) >> 16);
        h_up_t[i] = (uint16_t)(rng_next(&s) >> 16);
    }
    for (size_t i = 0; i < (size_t)E * dn_u16; i++) {
        h_dn_t[i] = (uint16_t)(rng_next(&s) >> 16);
    }
    for (size_t i = 0; i < (size_t)E * K; i++) {
        h_gsuh[i] = rf_float_to_half((rng_next(&s) & 1U) != 0 ? -1.0f : 1.0f);
        h_usuh[i] = rf_float_to_half((rng_next(&s) & 1U) != 0 ? -1.0f : 1.0f);
        h_dsvh[i] = rf_float_to_half(0.25f + 0.05f * rng_f(&s));
    }
    for (size_t i = 0; i < (size_t)E * FF; i++) {
        h_gsvh[i] = rf_float_to_half(0.25f + 0.05f * rng_f(&s));
        h_usvh[i] = rf_float_to_half(0.25f + 0.05f * rng_f(&s));
        h_dsuh[i] = rf_float_to_half((rng_next(&s) & 1U) != 0 ? -1.0f : 1.0f);
    }
    for (size_t i = 0; i < (size_t)TOKENS * K; i++) {
        h_x[i] = rng_f(&s) * 0.25f;
    }

    const int32_t h_ids[PICKS] = {2, 5, 2, 0, 5, 2, 0, 1, 2, 5, 1, 3};

    uint16_t *d_gt = nullptr;
    uint16_t *d_ut = nullptr;
    uint16_t *d_dt = nullptr;
    uint16_t *d_gsuh = nullptr;
    uint16_t *d_gsvh = nullptr;
    uint16_t *d_usuh = nullptr;
    uint16_t *d_usvh = nullptr;
    uint16_t *d_dsuh = nullptr;
    uint16_t *d_dsvh = nullptr;
    float *d_x = nullptr;
    int32_t *d_ids = nullptr;
    uint16_t *d_xhg = nullptr;
    uint16_t *d_xhu = nullptr;
    uint16_t *d_xhd = nullptr;
    float *d_g_dec = nullptr;
    float *d_g_grp = nullptr;
    float *d_g_gemm = nullptr;
    float *d_u_dec = nullptr;
    float *d_dn_dec = nullptr;
    float *d_dn_grp = nullptr;
    float *d_dn_gemm = nullptr;
    struct rf_moe_groups *d_groups = nullptr;
    struct rf_moe_groups *d_groups1 = nullptr;
    struct rf_moe_sorted *d_sorted = nullptr;

    float *d_g_grp1 = nullptr;
    bool ok = hipMalloc((void **)&d_gt, (size_t)E * exp_u16 * sizeof *d_gt) == hipSuccess &&
              hipMalloc((void **)&d_ut, (size_t)E * exp_u16 * sizeof *d_ut) == hipSuccess &&
              hipMalloc((void **)&d_dt, (size_t)E * dn_u16 * sizeof *d_dt) == hipSuccess &&
              hipMalloc((void **)&d_gsuh, (size_t)E * K * sizeof *d_gsuh) == hipSuccess &&
              hipMalloc((void **)&d_gsvh, (size_t)E * FF * sizeof *d_gsvh) == hipSuccess &&
              hipMalloc((void **)&d_usuh, (size_t)E * K * sizeof *d_usuh) == hipSuccess &&
              hipMalloc((void **)&d_usvh, (size_t)E * FF * sizeof *d_usvh) == hipSuccess &&
              hipMalloc((void **)&d_dsuh, (size_t)E * FF * sizeof *d_dsuh) == hipSuccess &&
              hipMalloc((void **)&d_dsvh, (size_t)E * K * sizeof *d_dsvh) == hipSuccess &&
              hipMalloc((void **)&d_x, (size_t)TOKENS * K * sizeof *d_x) == hipSuccess &&
              hipMalloc((void **)&d_ids, sizeof h_ids) == hipSuccess &&
              hipMalloc((void **)&d_xhg, (size_t)PICKS * K * sizeof *d_xhg) == hipSuccess &&
              hipMalloc((void **)&d_xhu, (size_t)PICKS * K * sizeof *d_xhu) == hipSuccess &&
              hipMalloc((void **)&d_xhd, (size_t)PICKS * FF * sizeof *d_xhd) == hipSuccess &&
              hipMalloc((void **)&d_g_dec, (size_t)PICKS * FF * sizeof *d_g_dec) == hipSuccess &&
              hipMalloc((void **)&d_g_grp, (size_t)PICKS * FF * sizeof *d_g_grp) == hipSuccess &&
              hipMalloc((void **)&d_g_gemm, (size_t)PICKS * FF * sizeof *d_g_gemm) == hipSuccess &&
              hipMalloc((void **)&d_u_dec, (size_t)PICKS * FF * sizeof *d_u_dec) == hipSuccess &&
              hipMalloc((void **)&d_dn_dec, (size_t)PICKS * K * sizeof *d_dn_dec) == hipSuccess &&
              hipMalloc((void **)&d_dn_grp, (size_t)PICKS * K * sizeof *d_dn_grp) == hipSuccess &&
              hipMalloc((void **)&d_dn_gemm, (size_t)PICKS * K * sizeof *d_dn_gemm) == hipSuccess &&
              hipMalloc((void **)&d_groups, sizeof *d_groups) == hipSuccess &&
              hipMalloc((void **)&d_groups1, sizeof *d_groups1) == hipSuccess &&
              hipMalloc((void **)&d_sorted, sizeof *d_sorted) == hipSuccess &&
              hipMalloc((void **)&d_g_grp1, (size_t)N_USED * FF * sizeof *d_g_grp1) == hipSuccess &&
              hipMemcpy(d_gt, h_gate_t, (size_t)E * exp_u16 * sizeof *d_gt,
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(d_ut, h_up_t, (size_t)E * exp_u16 * sizeof *d_ut, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_dt, h_dn_t, (size_t)E * dn_u16 * sizeof *d_dt, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_gsuh, h_gsuh, (size_t)E * K * sizeof *d_gsuh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_gsvh, h_gsvh, (size_t)E * FF * sizeof *d_gsvh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_usuh, h_usuh, (size_t)E * K * sizeof *d_usuh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_usvh, h_usvh, (size_t)E * FF * sizeof *d_usvh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_dsuh, h_dsuh, (size_t)E * FF * sizeof *d_dsuh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_dsvh, h_dsvh, (size_t)E * K * sizeof *d_dsvh, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_x, h_x, (size_t)TOKENS * K * sizeof *d_x, hipMemcpyHostToDevice) ==
                  hipSuccess &&
              hipMemcpy(d_ids, h_ids, sizeof h_ids, hipMemcpyHostToDevice) == hipSuccess;

    const struct rf_exl3_moe_weights w_gate = {
        .trellis = d_gt,
        .suh = d_gsuh,
        .svh = d_gsvh,
        .trellis_stride_u16 = exp_u16,
        .n_experts = E,
        .k = K,
        .n_pad = FF,
        .rows = FF,
        .bits = bits,
        .half_bit = half_bit,
        .cb = RF_EXL3_MUL1,
    };
    const struct rf_exl3_moe_weights w_up = {
        .trellis = d_ut,
        .suh = d_usuh,
        .svh = d_usvh,
        .trellis_stride_u16 = exp_u16,
        .n_experts = E,
        .k = K,
        .n_pad = FF,
        .rows = FF,
        .bits = bits,
        .half_bit = half_bit,
        .cb = RF_EXL3_MUL1,
    };
    const struct rf_exl3_moe_weights w_down = {
        .trellis = d_dt,
        .suh = d_dsuh,
        .svh = d_dsvh,
        .trellis_stride_u16 = dn_u16,
        .n_experts = E,
        .k = FF,
        .n_pad = K,
        .rows = K,
        .bits = bits,
        .half_bit = half_bit,
        .cb = RF_EXL3_MUL1,
    };

    const float gate_cap = 10.0f;
    const float up_cap = 20.0f;
    float h_g_dec[PICKS * FF] = {0};
    float h_g_grp[PICKS * FF] = {0};
    float h_g_grp1[N_USED * FF] = {0};
    float h_g_gemm[PICKS * FF] = {0};
    float h_u_dec[PICKS * FF] = {0};
    float h_dn_dec[PICKS * K] = {0};
    float h_dn_grp[PICKS * K] = {0};
    float h_dn_gemm[PICKS * K] = {0};

    ok =
        ok && rf_moe_group(d_ids, PICKS, d_groups, nullptr) == hipSuccess &&
        rf_moe_group(d_ids, N_USED, d_groups1, nullptr) == hipSuccess &&
        rf_moe_sort(d_ids, PICKS, E, d_sorted, nullptr) == hipSuccess &&
        rf_exl3_moe_had128_in(d_x, nullptr, 0, d_gsuh, d_ids, K, PICKS, N_USED, d_xhg, nullptr) ==
            hipSuccess &&
        rf_exl3_moe_had128_in(d_x, nullptr, 0, d_usuh, d_ids, K, PICKS, N_USED, d_xhu, nullptr) ==
            hipSuccess &&
        rf_exl3_moe_matvec(&w_gate, d_xhg, d_ids, nullptr, PICKS, d_g_dec, nullptr) == hipSuccess &&
        rf_exl3_moe_matvec(&w_gate, d_xhg, d_ids, d_groups, PICKS, d_g_grp, nullptr) ==
            hipSuccess &&
        rf_exl3_moe_gemm(&w_gate, d_xhg, d_sorted, PICKS, d_g_gemm, nullptr) == hipSuccess &&
        rf_exl3_moe_matvec(&w_up, d_xhu, d_ids, nullptr, PICKS, d_u_dec, nullptr) == hipSuccess &&
        rf_exl3_moe_swiglu_had128_in(d_g_dec, d_u_dec, gate_cap, up_cap, d_dsuh, d_ids, FF, PICKS,
                                     d_xhd, nullptr) == hipSuccess &&
        rf_exl3_moe_matvec(&w_down, d_xhd, d_ids, nullptr, PICKS, d_dn_dec, nullptr) ==
            hipSuccess &&
        rf_exl3_moe_matvec(&w_down, d_xhd, d_ids, d_groups, PICKS, d_dn_grp, nullptr) ==
            hipSuccess &&
        rf_exl3_moe_gemm(&w_down, d_xhd, d_sorted, PICKS, d_dn_gemm, nullptr) == hipSuccess &&
        rf_exl3_moe_matvec(&w_gate, d_xhg, d_ids, d_groups1, N_USED, d_g_grp1, nullptr) ==
            hipSuccess &&
        hipDeviceSynchronize() == hipSuccess &&
        hipMemcpy(h_g_dec, d_g_dec, sizeof h_g_dec, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_g_grp, d_g_grp, sizeof h_g_grp, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_g_grp1, d_g_grp1, sizeof h_g_grp1, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_g_gemm, d_g_gemm, sizeof h_g_gemm, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_u_dec, d_u_dec, sizeof h_u_dec, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_dn_dec, d_dn_dec, sizeof h_dn_dec, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_dn_grp, d_dn_grp, sizeof h_dn_grp, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(h_dn_gemm, d_dn_gemm, sizeof h_dn_gemm, hipMemcpyDeviceToHost) == hipSuccess;
    RF_CHECK(ok);

    if (ok) {
        RF_CHECK(floats_same_bits(h_g_grp1, h_g_grp, (size_t)N_USED * FF));
    }

    const struct moe_ref_inputs ref_in = {
        .gate_t = h_gate_t,
        .up_t = h_up_t,
        .dn_t = h_dn_t,
        .gsuh = h_gsuh,
        .gsvh = h_gsvh,
        .usuh = h_usuh,
        .usvh = h_usvh,
        .dsuh = h_dsuh,
        .dsvh = h_dsvh,
        .x = h_x,
        .exp_u16 = exp_u16,
        .dn_u16 = dn_u16,
        .k = K,
        .ff = FF,
        .bits = bits,
        .half_bit = half_bit,
        .gate_cap = gate_cap,
        .up_cap = up_cap,
    };
    for (uint32_t p = 0; ok && p < PICKS; p++) {
        const bool pick_ok =
            verify_moe_pick(&ref_in, p, (uint32_t)h_ids[p], p / N_USED, h_g_dec, h_g_grp, h_g_gemm,
                            h_u_dec, h_dn_dec, h_dn_grp, h_dn_gemm);
        RF_CHECK(pick_ok);
        if (!pick_ok) {
            break;
        }
    }

    (void)hipFree(d_g_grp1);
    (void)hipFree(d_sorted);
    (void)hipFree(d_groups1);
    (void)hipFree(d_groups);
    (void)hipFree(d_dn_gemm);
    (void)hipFree(d_dn_grp);
    (void)hipFree(d_dn_dec);
    (void)hipFree(d_u_dec);
    (void)hipFree(d_g_gemm);
    (void)hipFree(d_g_grp);
    (void)hipFree(d_g_dec);
    (void)hipFree(d_xhd);
    (void)hipFree(d_xhu);
    (void)hipFree(d_xhg);
    (void)hipFree(d_ids);
    (void)hipFree(d_x);
    (void)hipFree(d_dsvh);
    (void)hipFree(d_dsuh);
    (void)hipFree(d_usvh);
    (void)hipFree(d_usuh);
    (void)hipFree(d_gsvh);
    (void)hipFree(d_gsuh);
    (void)hipFree(d_dt);
    (void)hipFree(d_ut);
    (void)hipFree(d_gt);
    free(h_x);
    free(h_dsvh);
    free(h_dsuh);
    free(h_usvh);
    free(h_usuh);
    free(h_gsvh);
    free(h_gsuh);
    free(h_dn_t);
    free(h_up_t);
    free(h_gate_t);
}

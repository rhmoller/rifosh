/*
 * GPU unit tests for Muse Glimmer kernels (rf_muse_ops.h, muse_ops.hip, muse_attention.hip):
 * - rf_muse_qk_norm_rope (NORM RoPE on SWA ring + NoPE on Global linear)
 * - rf_muse_attn_gate (f32 and f16 output)
 * - rf_muse_post_add_pre_norm (dual epsilon 1e-8f + 1e-5f, N = 6656)
 * - rf_muse_logit_scale_cap (linear scale + tanh softcap)
 * - rf_muse_gqa_decode (WMMA Shared-KV Split-K 16:1 GQA: bit-for-bit T=1 vs T=16 invariance on
 *   both Global and wrapped SWA ring, matching CPU reference & rf_muse_gqa_decode_f32)
 * - rf_muse_gqa_prefill (causal WMMA flash attention on both Global and wrapped SWA ring)
 * - rf_muse_dflash_qk_rope_kv (NeoX RoPE) & rf_muse_dflash_attention (non-causal 4:1 GQA)
 */

#include "rf_gpu.h"
#include "rf_muse_ops.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void need_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

static uint32_t rng_next(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rng_f(uint32_t *s)
{
    return (float)((int)(rng_next(s) & 511U) - 256) / 256.0f;
}

static uint16_t to_f16(float x)
{
    const _Float16 h = (_Float16)x;
    uint16_t u = 0;
    memcpy(&u, &h, sizeof u);
    return u;
}

static float from_f16(uint16_t u)
{
    _Float16 h = 0;
    memcpy(&h, &u, sizeof h);
    return (float)h;
}

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == nullptr) {
        abort();
    }
    return p;
}

static size_t float_bits_diffs(const float *a, const float *b, size_t n)
{
    size_t diffs = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = 0;
        uint32_t ub = 0;
        memcpy(&ua, &a[i], sizeof ua);
        memcpy(&ub, &b[i], sizeof ub);
        if (ua != ub) {
            diffs++;
        }
    }
    return diffs;
}

static void hip_must(hipError_t e)
{
    if (e != hipSuccess) {
        abort();
    }
}

static void *dev_alloc(size_t bytes)
{
    void *d = nullptr;
    hip_must(hipMalloc(&d, bytes));
    return d;
}

static void *upload(const void *src, size_t bytes)
{
    void *d = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess ||
        hipMemcpy(d, src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipFree(d);
        abort();
    }
    return d;
}

static void check_post_pre_and_softcap_and_gather(uint32_t *seed, float eps, float post_eps)
{
    const uint32_t n = 6656;
    float *hres = xcalloc((size_t)2 * n, sizeof *hres);
    float *hsub = xcalloc((size_t)2 * n, sizeof *hsub);
    float *hpw = xcalloc(n, sizeof *hpw);
    float *hnw = xcalloc(n, sizeof *hnw);
    for (size_t i = 0; i < (size_t)2 * n; i++) {
        hres[i] = rng_f(seed);
        hsub[i] = rng_f(seed) * 1e-3f;
    }
    for (size_t i = 0; i < n; i++) {
        hpw[i] = 1.0f + 0.1f * rng_f(seed);
        hnw[i] = 1.0f + 0.1f * rng_f(seed);
    }
    float *dres = upload(hres, (size_t)2 * n * sizeof *hres);
    float *dsub = upload(hsub, (size_t)2 * n * sizeof *hsub);
    float *dpw = upload(hpw, (size_t)n * sizeof *hpw);
    float *dnw = upload(hnw, (size_t)n * sizeof *hnw);
    float *dpre = nullptr;
    uint16_t *dpre16 = nullptr;
    RF_REQUIRE(hipMalloc((void **)&dpre, (size_t)2 * n * sizeof *dpre) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dpre16, (size_t)2 * n * sizeof *dpre16) == hipSuccess);

    const struct rf_muse_post_pre_args pa = {
        .resid = dres,
        .sub_out = dsub,
        .post_norm_w = dpw,
        .next_pre_w = dnw,
        .pre_out = dpre,
        .pre_out16 = dpre16,
        .tokens = 2,
        .n = n,
        .post_eps = post_eps,
        .pre_eps = eps,
    };
    RF_REQUIRE(rf_muse_post_add_pre_norm(&pa, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    float *got_pre = xcalloc((size_t)2 * n, sizeof *got_pre);
    RF_REQUIRE(hipMemcpy(got_pre, dpre, (size_t)2 * n * sizeof *got_pre, hipMemcpyDeviceToHost) ==
               hipSuccess);
    for (uint32_t t = 0; t < 2; t++) {
        double s1 = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            const double v = (double)hsub[(size_t)t * n + i];
            s1 += v * v;
        }
        const float inv1 = 1.0f / sqrtf((float)(s1 / (double)n) + post_eps);
        double s2 = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            const float r = hres[(size_t)t * n + i] + hsub[(size_t)t * n + i] * inv1 * hpw[i];
            hres[(size_t)t * n + i] = r;
            s2 += (double)r * (double)r;
        }
        const float inv2 = 1.0f / sqrtf((float)(s2 / (double)n) + eps);
        for (uint32_t i = 0; i < n; i += 53) {
            const float want = hres[(size_t)t * n + i] * inv2 * hnw[i];
            RF_CHECK_NEAR(got_pre[(size_t)t * n + i], want, 1e-5, 1e-5);
        }
    }

    float hlog[64];
    for (size_t i = 0; i < 64; i++) {
        hlog[i] = ((float)i - 32.0f) * 3.0f;
    }
    float *dlog = upload(hlog, sizeof hlog);
    RF_REQUIRE(rf_muse_logit_scale_cap(dlog, 64, 0.19611613f, 20.0f, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    float got_log[64] = {0};
    RF_REQUIRE(hipMemcpy(got_log, dlog, sizeof got_log, hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < 64; i++) {
        const float want = 20.0f * tanhf((hlog[i] * 0.19611613f) / 20.0f);
        RF_CHECK_NEAR(got_log[i], want, 1e-5, 1e-5);
    }

    const uint32_t g_rows = 4;
    const uint32_t g_cols = 8;
    float h_gsrc[32];
    float h_gadd[32];
    const int32_t h_gidx[4] = {3, 1, 0, 2};
    for (uint32_t i = 0; i < g_rows * g_cols; i++) {
        h_gsrc[i] = (float)i * 0.25f - 2.0f;
        h_gadd[i] = (float)(31 - i) * 0.125f;
    }
    float *d_gsrc = upload(h_gsrc, sizeof h_gsrc);
    float *d_gadd = upload(h_gadd, sizeof h_gadd);
    int32_t *d_gidx = upload(h_gidx, sizeof h_gidx);
    float *d_gout = nullptr;
    RF_REQUIRE(hipMalloc((void **)&d_gout, sizeof h_gsrc) == hipSuccess);
    float got_gout[32] = {0};

    RF_REQUIRE(rf_muse_gather_rows(d_gsrc, d_gadd, d_gidx, g_rows, g_cols, d_gout, nullptr) ==
               hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_gout, d_gout, sizeof got_gout, hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t r = 0; r < g_rows; r++) {
        for (uint32_t c = 0; c < g_cols; c++) {
            const size_t sr = (size_t)h_gidx[r] * g_cols + c;
            RF_CHECK_NEAR(got_gout[(size_t)r * g_cols + c], h_gsrc[sr] + h_gadd[sr], 1e-6, 1e-6);
        }
    }
    RF_REQUIRE(rf_muse_gather_rows(d_gsrc, nullptr, d_gidx, g_rows, g_cols, d_gout, nullptr) ==
               hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_gout, d_gout, sizeof got_gout, hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t r = 0; r < g_rows; r++) {
        for (uint32_t c = 0; c < g_cols; c++) {
            const size_t sr = (size_t)h_gidx[r] * g_cols + c;
            RF_CHECK_NEAR(got_gout[(size_t)r * g_cols + c], h_gsrc[sr], 1e-6, 1e-6);
        }
    }

    RF_CHECK(hipFree(d_gout) == hipSuccess);
    RF_CHECK(hipFree(d_gidx) == hipSuccess);
    RF_CHECK(hipFree(d_gadd) == hipSuccess);
    RF_CHECK(hipFree(d_gsrc) == hipSuccess);
    RF_CHECK(hipFree(dlog) == hipSuccess);
    free(got_pre);
    RF_CHECK(hipFree(dpre16) == hipSuccess);
    RF_CHECK(hipFree(dpre) == hipSuccess);
    RF_CHECK(hipFree(dnw) == hipSuccess);
    RF_CHECK(hipFree(dpw) == hipSuccess);
    RF_CHECK(hipFree(dsub) == hipSuccess);
    RF_CHECK(hipFree(dres) == hipSuccess);
    free(hnw);
    free(hpw);
    free(hsub);
    free(hres);
}

RF_TEST(qk_norm_rope_and_gate_and_post_pre_and_softcap)
{
    need_gpu();
    uint32_t seed = 0x42424242U;
    const uint32_t tokens = 4;
    const uint32_t pos0 = 70;
    const uint32_t ring_cap = 64;
    const float eps = 1e-5f;
    const float post_eps = 1e-8f;
    const float theta = 500000.0f;
    const float attn_scale = 1.0f / sqrtf(128.0f);

    float *hq = xcalloc((size_t)tokens * 4096, sizeof *hq);
    float *hk = xcalloc((size_t)tokens * 256, sizeof *hk);
    float *hv = xcalloc((size_t)tokens * 256, sizeof *hv);
    float qnw[128];
    float knw[128];
    for (size_t i = 0; i < (size_t)tokens * 4096; i++) {
        hq[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < (size_t)tokens * 256; i++) {
        hk[i] = rng_f(&seed);
        hv[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < 128; i++) {
        qnw[i] = 3.87f;
        knw[i] = 1.0f;
    }

    float *dq = upload(hq, (size_t)tokens * 4096 * sizeof *hq);
    float *dk = upload(hk, (size_t)tokens * 256 * sizeof *hk);
    float *dv = upload(hv, (size_t)tokens * 256 * sizeof *hv);
    float *dqnw = upload(qnw, sizeof qnw);
    float *dknw = upload(knw, sizeof knw);
    uint16_t *dq16 = nullptr;
    float *dq32 = nullptr;
    float *dk32 = nullptr;
    uint16_t *dkc = nullptr;
    uint16_t *dvc = nullptr;
    RF_REQUIRE(hipMalloc((void **)&dq16, (size_t)tokens * 4096 * sizeof *dq16) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dq32, (size_t)tokens * 4096 * sizeof *dq32) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dk32, (size_t)tokens * 256 * sizeof *dk32) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dkc, (size_t)ring_cap * 256 * sizeof *dkc) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dvc, (size_t)ring_cap * 256 * sizeof *dvc) == hipSuccess);
    RF_REQUIRE(hipMemset(dkc, 0, (size_t)ring_cap * 256 * sizeof *dkc) == hipSuccess);
    RF_REQUIRE(hipMemset(dvc, 0, (size_t)ring_cap * 256 * sizeof *dvc) == hipSuccess);

    const struct rf_muse_qk_rope_args qa = {
        .q = dq,
        .k = dk,
        .v = dv,
        .q_norm = dqnw,
        .k_norm = dknw,
        .q16 = dq16,
        .q_f32 = dq32,
        .k_f32 = dk32,
        .k_cache = dkc,
        .v_cache = dvc,
        .tokens = tokens,
        .pos0 = pos0,
        .ring_cap = ring_cap,
        .eps = eps,
        .rope_theta = theta,
        .attn_scale = attn_scale,
    };
    RF_REQUIRE(rf_muse_qk_norm_rope(&qa, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);

    float *got_q32 = calloc((size_t)tokens * 4096, sizeof *got_q32);
    uint16_t *got_q16 = calloc((size_t)tokens * 4096, sizeof *got_q16);
    uint16_t *got_kc = calloc((size_t)ring_cap * 256, sizeof *got_kc);
    RF_REQUIRE(got_q32 != nullptr && got_q16 != nullptr && got_kc != nullptr);
    RF_REQUIRE(hipMemcpy(got_q32, dq32, (size_t)tokens * 4096 * sizeof *got_q32,
                         hipMemcpyDeviceToHost) == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_q16, dq16, (size_t)tokens * 4096 * sizeof *got_q16,
                         hipMemcpyDeviceToHost) == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_kc, dkc, (size_t)ring_cap * 256 * sizeof *got_kc,
                         hipMemcpyDeviceToHost) == hipSuccess);

    /* Verify NORM RoPE (adjacent pairs (2p, 2p+1)) on Q head 0 and ring slot for K head 1. */
    for (uint32_t t = 0; t < tokens; t++) {
        const float *src = hq + (size_t)t * 4096;
        double ss = 0.0;
        for (size_t i = 0; i < 128; i++) {
            ss += (double)src[i] * (double)src[i];
        }
        const float inv = 1.0f / sqrtf((float)(ss / 128.0) + eps);
        for (size_t p = 0; p < 64; p++) {
            const float a = src[2 * p] * inv * qnw[2 * p];
            const float b = src[2 * p + 1] * inv * qnw[2 * p + 1];
            const float ang = (float)(pos0 + t) * powf(theta, -2.0f * (float)p / 128.0f);
            const float r0 = a * cosf(ang) - b * sinf(ang);
            const float r1 = a * sinf(ang) + b * cosf(ang);
            RF_CHECK_NEAR(got_q32[(size_t)t * 4096 + 2 * p], r0, 1e-4, 1e-4);
            RF_CHECK_NEAR(got_q32[(size_t)t * 4096 + 2 * p + 1], r1, 1e-4, 1e-4);
            RF_CHECK_NEAR(from_f16(got_q16[(size_t)t * 4096 + 2 * p]), r0 * attn_scale, 3e-3, 3e-3);
        }
        const uint32_t slot = (pos0 + t) % ring_cap;
        const float *ks = hk + (size_t)t * 256 + 128;
        double kss = 0.0;
        for (size_t i = 0; i < 128; i++) {
            kss += (double)ks[i] * (double)ks[i];
        }
        const float kinv = 1.0f / sqrtf((float)(kss / 128.0) + eps);
        const float ka = ks[0] * kinv;
        const float kb = ks[1] * kinv;
        const float kang = (float)(pos0 + t);
        const float kr0 = ka * cosf(kang) - kb * sinf(kang);
        RF_CHECK_NEAR(from_f16(got_kc[(size_t)slot * 256 + 128]), kr0, 3e-3, 3e-3);
    }

    /* Verify NeoX split-half RoPE (pairs (p, p+64)) on Q head 0 and ring slot for K head 1. */
    struct rf_muse_qk_rope_args qa_neox = qa;
    qa_neox.neox_rope = true;
    RF_REQUIRE(rf_muse_qk_norm_rope(&qa_neox, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_q32, dq32, (size_t)tokens * 4096 * sizeof *got_q32,
                         hipMemcpyDeviceToHost) == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_kc, dkc, (size_t)ring_cap * 256 * sizeof *got_kc,
                         hipMemcpyDeviceToHost) == hipSuccess);
    for (uint32_t t = 0; t < tokens; t++) {
        const float *src = hq + (size_t)t * 4096;
        double ss = 0.0;
        for (size_t i = 0; i < 128; i++) {
            ss += (double)src[i] * (double)src[i];
        }
        const float inv = 1.0f / sqrtf((float)(ss / 128.0) + eps);
        for (size_t p = 0; p < 64; p++) {
            const float a = src[p] * inv * qnw[p];
            const float b = src[p + 64] * inv * qnw[p + 64];
            const float ang = (float)(pos0 + t) * powf(theta, -2.0f * (float)p / 128.0f);
            const float r0 = a * cosf(ang) - b * sinf(ang);
            const float r1 = a * sinf(ang) + b * cosf(ang);
            RF_CHECK_NEAR(got_q32[(size_t)t * 4096 + p], r0, 1e-4, 1e-4);
            RF_CHECK_NEAR(got_q32[(size_t)t * 4096 + p + 64], r1, 1e-4, 1e-4);
        }
        const uint32_t slot = (pos0 + t) % ring_cap;
        const float *ks = hk + (size_t)t * 256 + 128;
        double kss = 0.0;
        for (size_t i = 0; i < 128; i++) {
            kss += (double)ks[i] * (double)ks[i];
        }
        const float kinv = 1.0f / sqrtf((float)(kss / 128.0) + eps);
        const float ka = ks[0] * kinv;
        const float kb = ks[64] * kinv;
        const float kang = (float)(pos0 + t);
        const float kr0 = ka * cosf(kang) - kb * sinf(kang);
        RF_CHECK_NEAR(from_f16(got_kc[(size_t)slot * 256 + 128]), kr0, 3e-3, 3e-3);
    }

    /* Restore NORM RoPE q32 for the attention gate check below. */
    RF_REQUIRE(rf_muse_qk_norm_rope(&qa, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    RF_REQUIRE(hipMemcpy(got_q32, dq32, (size_t)tokens * 4096 * sizeof *got_q32,
                         hipMemcpyDeviceToHost) == hipSuccess);

    /* Attention gate */
    float *dy = nullptr;
    uint16_t *dy16 = nullptr;
    RF_REQUIRE(hipMalloc((void **)&dy, (size_t)tokens * 4096 * sizeof *dy) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dy16, (size_t)tokens * 4096 * sizeof *dy16) == hipSuccess);
    RF_REQUIRE(rf_muse_attn_gate(dq, dq32, tokens * 4096, dy, dy16, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    float *gy = calloc((size_t)tokens * 4096, sizeof *gy);
    RF_REQUIRE(gy != nullptr);
    RF_REQUIRE(hipMemcpy(gy, dy, (size_t)tokens * 4096 * sizeof *gy, hipMemcpyDeviceToHost) ==
               hipSuccess);
    for (size_t i = 0; i < 64; i++) {
        const float want = hq[i] / (1.0f + expf(-got_q32[i]));
        RF_CHECK_NEAR(gy[i], want, 1e-5, 1e-5);
    }

    check_post_pre_and_softcap_and_gather(&seed, eps, post_eps);

    free(gy);
    RF_CHECK(hipFree(dy16) == hipSuccess);
    RF_CHECK(hipFree(dy) == hipSuccess);
    free(got_kc);
    free(got_q16);
    free(got_q32);
    RF_CHECK(hipFree(dvc) == hipSuccess);
    RF_CHECK(hipFree(dkc) == hipSuccess);
    RF_CHECK(hipFree(dk32) == hipSuccess);
    RF_CHECK(hipFree(dq32) == hipSuccess);
    RF_CHECK(hipFree(dq16) == hipSuccess);
    RF_CHECK(hipFree(dknw) == hipSuccess);
    RF_CHECK(hipFree(dqnw) == hipSuccess);
    RF_CHECK(hipFree(dv) == hipSuccess);
    RF_CHECK(hipFree(dk) == hipSuccess);
    RF_CHECK(hipFree(dq) == hipSuccess);
    free(hv);
    free(hk);
    free(hq);
}

static void check_gqa_mode(uint32_t pos0, uint32_t tokens, uint32_t window, uint32_t ring_cap,
                           uint32_t keys_per_split)
{
    uint32_t seed = 0x77771111U + pos0 + window;
    const uint32_t cap = ring_cap > 0 ? ring_cap : pos0 + tokens;
    const float scale = 1.0f / sqrtf(128.0f);

    float *hq = xcalloc((size_t)tokens * 4096, sizeof *hq);
    uint16_t *hq16 = xcalloc((size_t)tokens * 4096, sizeof *hq16);
    uint16_t *hkc = xcalloc((size_t)cap * 256, sizeof *hkc);
    uint16_t *hvc = xcalloc((size_t)cap * 256, sizeof *hvc);
    for (size_t i = 0; i < (size_t)tokens * 4096; i++) {
        hq[i] = rng_f(&seed);
        hq16[i] = to_f16(hq[i] * scale);
    }
    for (size_t i = 0; i < (size_t)cap * 256; i++) {
        hkc[i] = to_f16(rng_f(&seed));
        hvc[i] = to_f16(rng_f(&seed));
    }

    float *dq = upload(hq, (size_t)tokens * 4096 * sizeof *hq);
    uint16_t *dq16 = upload(hq16, (size_t)tokens * 4096 * sizeof *hq16);
    uint16_t *dkc = upload(hkc, (size_t)cap * 256 * sizeof *hkc);
    uint16_t *dvc = upload(hvc, (size_t)cap * 256 * sizeof *hvc);

    const uint32_t max_splits = 64;
    float *dpo = dev_alloc((size_t)tokens * 32 * max_splits * 128 * sizeof *dpo);
    float *dpm = dev_alloc((size_t)tokens * 32 * max_splits * sizeof *dpm);
    float *dpl = dev_alloc((size_t)tokens * 32 * max_splits * sizeof *dpl);
    float *do_wmma = dev_alloc((size_t)tokens * 4096 * sizeof *do_wmma);
    float *do_one = dev_alloc((size_t)4096 * sizeof *do_one);
    float *do_f32 = dev_alloc((size_t)tokens * 4096 * sizeof *do_f32);
    float *do_pref = dev_alloc((size_t)tokens * 4096 * sizeof *do_pref);

    const struct rf_muse_gqa_decode_args da = {
        .q16 = dq16,
        .k_cache = dkc,
        .v_cache = dvc,
        .part_o = dpo,
        .part_m = dpm,
        .part_l = dpl,
        .out = do_wmma,
        .tokens = tokens,
        .pos0 = pos0,
        .window = window,
        .ring_cap = ring_cap,
        .keys_per_split = keys_per_split,
    };
    const struct rf_muse_gqa_f32_args fa = {
        .q = dq,
        .k_cache = dkc,
        .v_cache = dvc,
        .out = do_f32,
        .tokens = tokens,
        .pos0 = pos0,
        .window = window,
        .ring_cap = ring_cap,
        .scale = scale,
    };
    const struct rf_muse_gqa_prefill_args pa = {
        .q16 = dq16,
        .k_cache = dkc,
        .v_cache = dvc,
        .out = do_pref,
        .tokens = tokens,
        .pos0 = pos0,
        .window = window,
        .ring_cap = ring_cap,
    };

    float *ho_wmma = xcalloc((size_t)tokens * 4096, sizeof *ho_wmma);
    float *ho_one = xcalloc(4096, sizeof *ho_one);
    float *ho_f32 = xcalloc((size_t)tokens * 4096, sizeof *ho_f32);
    float *ho_pref = xcalloc((size_t)tokens * 4096, sizeof *ho_pref);
    hip_must(rf_muse_gqa_decode(&da, nullptr));
    hip_must(rf_muse_gqa_decode_f32(&fa, nullptr));
    hip_must(rf_muse_gqa_prefill(&pa, nullptr));
    hip_must(hipDeviceSynchronize());
    hip_must(hipMemcpy(ho_wmma, do_wmma, (size_t)tokens * 4096 * sizeof *ho_wmma,
                       hipMemcpyDeviceToHost));
    hip_must(
        hipMemcpy(ho_f32, do_f32, (size_t)tokens * 4096 * sizeof *ho_f32, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(ho_pref, do_pref, (size_t)tokens * 4096 * sizeof *ho_pref,
                       hipMemcpyDeviceToHost));

    /* 1. Every token of WMMA decode (T=16) must match T=1 BIT-FOR-BIT! */
    for (uint32_t t = 0; t < tokens; t++) {
        struct rf_muse_gqa_decode_args d1 = da;
        d1.q16 = dq16 + (size_t)t * 4096;
        d1.out = do_one;
        d1.tokens = 1;
        d1.pos0 = pos0 + t;
        hip_must(rf_muse_gqa_decode(&d1, nullptr));
        hip_must(hipDeviceSynchronize());
        hip_must(hipMemcpy(ho_one, do_one, 4096 * sizeof *ho_one, hipMemcpyDeviceToHost));
        RF_CHECK_UINT_EQ(float_bits_diffs(ho_wmma + (size_t)t * 4096, ho_one, 4096), 0U);
    }

    /* 2. WMMA decode and WMMA prefill both match exact f32 attention within ~2e-3. */
    for (size_t i = 0; i < (size_t)tokens * 4096; i++) {
        RF_CHECK_NEAR(ho_wmma[i], ho_f32[i], 2e-3, 2e-3);
        RF_CHECK_NEAR(ho_pref[i], ho_f32[i], 2e-3, 2e-3);
    }

    free(ho_pref);
    free(ho_f32);
    free(ho_one);
    free(ho_wmma);
    RF_CHECK(hipFree(do_pref) == hipSuccess);
    RF_CHECK(hipFree(do_f32) == hipSuccess);
    RF_CHECK(hipFree(do_one) == hipSuccess);
    RF_CHECK(hipFree(do_wmma) == hipSuccess);
    RF_CHECK(hipFree(dpl) == hipSuccess);
    RF_CHECK(hipFree(dpm) == hipSuccess);
    RF_CHECK(hipFree(dpo) == hipSuccess);
    RF_CHECK(hipFree(dvc) == hipSuccess);
    RF_CHECK(hipFree(dkc) == hipSuccess);
    RF_CHECK(hipFree(dq16) == hipSuccess);
    RF_CHECK(hipFree(dq) == hipSuccess);
    free(hvc);
    free(hkc);
    free(hq16);
    free(hq);
}

RF_TEST(gqa16_wmma_decode_and_prefill_global_and_swa_ring)
{
    need_gpu();
    /* Global causal across split boundaries (pos0 = 310, T = 16, keys_per_split = 128) */
    check_gqa_mode(310, 16, 0, 0, 128);
    /* SWA wrapped ring (pos0 = 250, T = 16, window = 128, ring_cap = 144, keys_per_split = 64) */
    check_gqa_mode(250, 16, 128, 144, 64);
    /* Packed Q4 Global KV write + decode (T=1..16 bit-invariant) + prefill vs F16 reference */
    uint32_t seed = 0x99887766U;
    const uint32_t cap = 326;
    const uint32_t pos0 = 310;
    const uint32_t tokens = 16;
    const float scale = 1.0f / sqrtf(128.0f);
    float *hq = xcalloc((size_t)cap * 4096, sizeof *hq);
    float *hk = xcalloc((size_t)cap * 256, sizeof *hk);
    float *hv = xcalloc((size_t)cap * 256, sizeof *hv);
    float nw[128];
    for (size_t i = 0; i < (size_t)cap * 4096; i++) {
        hq[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < (size_t)cap * 256; i++) {
        hk[i] = rng_f(&seed);
        hv[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < 128; i++) {
        nw[i] = 1.0f;
    }
    float *dq = upload(hq, (size_t)cap * 4096 * sizeof *hq);
    float *dk = upload(hk, (size_t)cap * 256 * sizeof *hk);
    float *dv = upload(hv, (size_t)cap * 256 * sizeof *hv);
    float *dnw = upload(nw, sizeof nw);
    uint16_t *dq16 = dev_alloc((size_t)cap * 4096 * sizeof *dq16);
    uint16_t *dkc16 = dev_alloc((size_t)cap * 256 * sizeof *dkc16);
    uint16_t *dvc16 = dev_alloc((size_t)cap * 256 * sizeof *dvc16);
    uint8_t *dkcq4 = dev_alloc((size_t)cap * RF_MUSE_OP_KV_Q4_ROW_BYTES);
    uint8_t *dvcq4 = dev_alloc((size_t)cap * RF_MUSE_OP_KV_Q4_ROW_BYTES);
    const struct rf_muse_qk_rope_args ra16 = {
        .q = dq,
        .k = dk,
        .v = dv,
        .q_norm = dnw,
        .k_norm = dnw,
        .q16 = dq16,
        .k_cache = dkc16,
        .v_cache = dvc16,
        .tokens = cap,
        .pos0 = 0,
        .eps = 1e-5f,
        .rope_theta = 0.0f,
        .attn_scale = scale,
    };
    struct rf_muse_qk_rope_args raq4 = ra16;
    raq4.k_cache = nullptr;
    raq4.v_cache = nullptr;
    raq4.k_cache_q4 = dkcq4;
    raq4.v_cache_q4 = dvcq4;
    hip_must(rf_muse_qk_norm_rope(&ra16, nullptr));
    hip_must(rf_muse_qk_norm_rope(&raq4, nullptr));

    float *dpo = dev_alloc((size_t)tokens * 32 * 64 * 128 * sizeof *dpo);
    float *dpm = dev_alloc((size_t)tokens * 32 * 64 * sizeof *dpm);
    float *dpl = dev_alloc((size_t)tokens * 32 * 64 * sizeof *dpl);
    float *do_f16 = dev_alloc((size_t)tokens * 4096 * sizeof *do_f16);
    float *do_q4 = dev_alloc((size_t)tokens * 4096 * sizeof *do_q4);
    float *do_q4_1 = dev_alloc(4096 * sizeof *do_q4_1);
    float *do_pref = dev_alloc((size_t)tokens * 4096 * sizeof *do_pref);

    const struct rf_muse_gqa_decode_args d16 = {
        .q16 = dq16 + (size_t)pos0 * 4096,
        .k_cache = dkc16,
        .v_cache = dvc16,
        .part_o = dpo,
        .part_m = dpm,
        .part_l = dpl,
        .out = do_f16,
        .tokens = tokens,
        .pos0 = pos0,
        .keys_per_split = 128,
    };
    struct rf_muse_gqa_decode_args dq4 = d16;
    dq4.k_cache = nullptr;
    dq4.v_cache = nullptr;
    dq4.k_cache_q4 = dkcq4;
    dq4.v_cache_q4 = dvcq4;
    dq4.out = do_q4;
    const struct rf_muse_gqa_prefill_args pq4 = {
        .q16 = dq16 + (size_t)pos0 * 4096,
        .k_cache_q4 = dkcq4,
        .v_cache_q4 = dvcq4,
        .out = do_pref,
        .tokens = tokens,
        .pos0 = pos0,
    };
    hip_must(rf_muse_gqa_decode(&d16, nullptr));
    hip_must(rf_muse_gqa_decode(&dq4, nullptr));
    hip_must(rf_muse_gqa_prefill(&pq4, nullptr));
    hip_must(hipDeviceSynchronize());

    float *ho_f16 = xcalloc((size_t)tokens * 4096, sizeof *ho_f16);
    float *ho_q4 = xcalloc((size_t)tokens * 4096, sizeof *ho_q4);
    float *ho_q4_1 = xcalloc(4096, sizeof *ho_q4_1);
    float *ho_pref = xcalloc((size_t)tokens * 4096, sizeof *ho_pref);
    hip_must(
        hipMemcpy(ho_f16, do_f16, (size_t)tokens * 4096 * sizeof *ho_f16, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(ho_q4, do_q4, (size_t)tokens * 4096 * sizeof *ho_q4, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(ho_pref, do_pref, (size_t)tokens * 4096 * sizeof *ho_pref,
                       hipMemcpyDeviceToHost));

    /* T=16 vs T=1 bit-for-bit identical on Q4 Global KV! */
    for (uint32_t t = 0; t < tokens; t++) {
        struct rf_muse_gqa_decode_args one = dq4;
        one.q16 = dq16 + (size_t)(pos0 + t) * 4096;
        one.out = do_q4_1;
        one.tokens = 1;
        one.pos0 = pos0 + t;
        hip_must(rf_muse_gqa_decode(&one, nullptr));
        hip_must(hipDeviceSynchronize());
        hip_must(hipMemcpy(ho_q4_1, do_q4_1, 4096 * sizeof *ho_q4_1, hipMemcpyDeviceToHost));
        RF_CHECK_UINT_EQ(float_bits_diffs(ho_q4 + (size_t)t * 4096, ho_q4_1, 4096), 0U);
    }
    /* Q4 prefill matches Q4 decode tightly, and Q4 tracks F16 closely in RMS & max error. */
    double err2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < (size_t)tokens * 4096; i++) {
        RF_CHECK_NEAR(ho_pref[i], ho_q4[i], 2e-3, 2e-3);
        const double d = (double)ho_q4[i] - (double)ho_f16[i];
        err2 += d * d;
        if (fabs(d) > max_abs) {
            max_abs = fabs(d);
        }
    }
    const double rms = sqrt(err2 / (double)((size_t)tokens * 4096));
    RF_CHECK(rms < 0.01);
    RF_CHECK(max_abs < 0.05);

    /* Split shared-prefix + private-tail Q4 decode & prefill match flat Q4 BIT-FOR-BIT! */
    const uint32_t pfx_len = 256;
    struct rf_muse_gqa_decode_args dq4_split = dq4;
    dq4_split.k_pfx_q4 = dkcq4;
    dq4_split.v_pfx_q4 = dvcq4;
    dq4_split.k_cache_q4 = dkcq4 + (size_t)pfx_len * RF_MUSE_OP_KV_Q4_ROW_BYTES;
    dq4_split.v_cache_q4 = dvcq4 + (size_t)pfx_len * RF_MUSE_OP_KV_Q4_ROW_BYTES;
    dq4_split.prefix_len = pfx_len;
    dq4_split.out = do_pref;
    hip_must(rf_muse_gqa_decode(&dq4_split, nullptr));
    hip_must(hipDeviceSynchronize());
    hip_must(hipMemcpy(ho_pref, do_pref, (size_t)tokens * 4096 * sizeof *ho_pref,
                       hipMemcpyDeviceToHost));
    RF_CHECK_UINT_EQ(float_bits_diffs(ho_q4, ho_pref, (size_t)tokens * 4096), 0U);

    free(ho_pref);
    free(ho_q4_1);
    free(ho_q4);
    free(ho_f16);
    RF_CHECK(hipFree(do_pref) == hipSuccess);
    RF_CHECK(hipFree(do_q4_1) == hipSuccess);
    RF_CHECK(hipFree(do_q4) == hipSuccess);
    RF_CHECK(hipFree(do_f16) == hipSuccess);
    RF_CHECK(hipFree(dpl) == hipSuccess);
    RF_CHECK(hipFree(dpm) == hipSuccess);
    RF_CHECK(hipFree(dpo) == hipSuccess);
    RF_CHECK(hipFree(dvcq4) == hipSuccess);
    RF_CHECK(hipFree(dkcq4) == hipSuccess);
    RF_CHECK(hipFree(dvc16) == hipSuccess);
    RF_CHECK(hipFree(dkc16) == hipSuccess);
    RF_CHECK(hipFree(dq16) == hipSuccess);
    RF_CHECK(hipFree(dnw) == hipSuccess);
    RF_CHECK(hipFree(dv) == hipSuccess);
    RF_CHECK(hipFree(dk) == hipSuccess);
    RF_CHECK(hipFree(dq) == hipSuccess);
    free(hv);
    free(hk);
    free(hq);
}

RF_TEST(dflash_neox_rope_and_noncausal_attention)
{
    need_gpu();
    uint32_t seed = 0x13572468U;
    const uint32_t ctx_len = 90;
    const uint32_t block = 16;
    const uint32_t window = 64;
    const uint32_t ring_cap = 80;
    const float eps = 1e-5f;
    const float theta = 500000.0f;
    const float scale = 1.0f / sqrtf(128.0f);

    float *hck = xcalloc((size_t)ctx_len * 1024, sizeof *hck);
    float *hcv = xcalloc((size_t)ctx_len * 1024, sizeof *hcv);
    float *hbq = xcalloc((size_t)block * 4096, sizeof *hbq);
    float *hbk = xcalloc((size_t)block * 1024, sizeof *hbk);
    float *hbv = xcalloc((size_t)block * 1024, sizeof *hbv);
    float qnw[128];
    float knw[128];
    for (size_t i = 0; i < (size_t)ctx_len * 1024; i++) {
        hck[i] = rng_f(&seed);
        hcv[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < (size_t)block * 4096; i++) {
        hbq[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < (size_t)block * 1024; i++) {
        hbk[i] = rng_f(&seed);
        hbv[i] = rng_f(&seed);
    }
    for (size_t i = 0; i < 128; i++) {
        qnw[i] = 1.0f + 0.05f * rng_f(&seed);
        knw[i] = 1.0f + 0.05f * rng_f(&seed);
    }

    float *dck = upload(hck, (size_t)ctx_len * 1024 * sizeof *hck);
    float *dcv = upload(hcv, (size_t)ctx_len * 1024 * sizeof *hcv);
    float *dbq = upload(hbq, (size_t)block * 4096 * sizeof *hbq);
    float *dbk = upload(hbk, (size_t)block * 1024 * sizeof *hbk);
    float *dbv = upload(hbv, (size_t)block * 1024 * sizeof *hbv);
    float *dqnw = upload(qnw, sizeof qnw);
    float *dknw = upload(knw, sizeof knw);
    uint16_t *dkc = nullptr;
    uint16_t *dvc = nullptr;
    float *dbq_r = nullptr;
    float *dbk_r = nullptr;
    float *dout = nullptr;
    RF_REQUIRE(hipMalloc((void **)&dkc, (size_t)ring_cap * 1024 * sizeof *dkc) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dvc, (size_t)ring_cap * 1024 * sizeof *dvc) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dbq_r, (size_t)block * 4096 * sizeof *dbq_r) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dbk_r, (size_t)block * 1024 * sizeof *dbk_r) == hipSuccess);
    RF_REQUIRE(hipMalloc((void **)&dout, (size_t)block * 4096 * sizeof *dout) == hipSuccess);

    /* Context KV write */
    const struct rf_muse_dflash_rope_args ra_ctx = {
        .k = dck,
        .v = dcv,
        .k_norm = dknw,
        .k_cache = dkc,
        .v_cache = dvc,
        .tokens = ctx_len,
        .pos0 = 0,
        .ring_cap = ring_cap,
        .eps = eps,
        .rope_theta = theta,
    };
    RF_REQUIRE(rf_muse_dflash_qk_rope_kv(&ra_ctx, nullptr) == hipSuccess);

    /* Draft block Q, K NeoX RoPE */
    const struct rf_muse_dflash_rope_args ra_blk = {
        .q = dbq,
        .k = dbk,
        .q_norm = dqnw,
        .k_norm = dknw,
        .q_out = dbq_r,
        .k_out = dbk_r,
        .tokens = block,
        .pos0 = ctx_len,
        .eps = eps,
        .rope_theta = theta,
    };
    RF_REQUIRE(rf_muse_dflash_qk_rope_kv(&ra_blk, nullptr) == hipSuccess);

    /* Non-causal 4:1 GQA attention (scalar reference AND WMMA split-K) */
    const uint32_t df_max_splits = 16;
    float *dpo = dev_alloc((size_t)block * 32 * df_max_splits * 128 * sizeof *dpo);
    float *dpm = dev_alloc((size_t)block * 32 * df_max_splits * sizeof *dpm);
    float *dpl = dev_alloc((size_t)block * 32 * df_max_splits * sizeof *dpl);
    float *dout_wmma = dev_alloc((size_t)block * 4096 * sizeof *dout_wmma);
    const struct rf_muse_dflash_attn_args aa = {
        .q = dbq_r,
        .k_ctx = dkc,
        .v_ctx = dvc,
        .k_blk = dbk_r,
        .v_blk = dbv,
        .out = dout,
        .block = block,
        .ctx_len = ctx_len,
        .window = window,
        .ring_cap = ring_cap,
        .scale = scale,
    };
    struct rf_muse_dflash_attn_args aa_wmma = aa;
    aa_wmma.part_o = dpo;
    aa_wmma.part_m = dpm;
    aa_wmma.part_l = dpl;
    aa_wmma.out = dout_wmma;
    aa_wmma.max_splits = df_max_splits;
    RF_REQUIRE(rf_muse_dflash_attention(&aa, nullptr) == hipSuccess);
    RF_REQUIRE(rf_muse_dflash_attention(&aa_wmma, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);

    /* Spot-check head 0 of token 0 against CPU reference, and every WMMA output against scalar. */
    float *gq = calloc((size_t)block * 4096, sizeof *gq);
    float *gk = calloc((size_t)block * 1024, sizeof *gk);
    uint16_t *gkc = calloc((size_t)ring_cap * 1024, sizeof *gkc);
    uint16_t *gvc = calloc((size_t)ring_cap * 1024, sizeof *gvc);
    float *go = calloc((size_t)block * 4096, sizeof *go);
    float *go_wmma = calloc((size_t)block * 4096, sizeof *go_wmma);
    RF_REQUIRE(gq != nullptr && gk != nullptr && gkc != nullptr && gvc != nullptr &&
               go != nullptr && go_wmma != nullptr);
    RF_REQUIRE(hipMemcpy(gq, dbq_r, (size_t)block * 4096 * sizeof *gq, hipMemcpyDeviceToHost) ==
               hipSuccess);
    RF_REQUIRE(hipMemcpy(gk, dbk_r, (size_t)block * 1024 * sizeof *gk, hipMemcpyDeviceToHost) ==
               hipSuccess);
    RF_REQUIRE(hipMemcpy(gkc, dkc, (size_t)ring_cap * 1024 * sizeof *gkc, hipMemcpyDeviceToHost) ==
               hipSuccess);
    RF_REQUIRE(hipMemcpy(gvc, dvc, (size_t)ring_cap * 1024 * sizeof *gvc, hipMemcpyDeviceToHost) ==
               hipSuccess);
    RF_REQUIRE(hipMemcpy(go, dout, (size_t)block * 4096 * sizeof *go, hipMemcpyDeviceToHost) ==
               hipSuccess);
    RF_REQUIRE(hipMemcpy(go_wmma, dout_wmma, (size_t)block * 4096 * sizeof *go_wmma,
                         hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < (size_t)block * 4096; i++) {
        RF_CHECK_NEAR(go_wmma[i], go[i], 2e-3, 2e-3);
    }

    /* Also test multi-split WMMA with awkward non-multiple-of-4 block = 7 (splits > 1). */
    const uint32_t ms_ctx = 300;
    const uint32_t ms_win = 260;
    const uint32_t ms_ring = 280;
    const uint32_t ms_blk = 7;
    uint16_t *hms_kc = xcalloc((size_t)ms_ring * 1024, sizeof *hms_kc);
    uint16_t *hms_vc = xcalloc((size_t)ms_ring * 1024, sizeof *hms_vc);
    for (size_t i = 0; i < (size_t)ms_ring * 1024; i++) {
        hms_kc[i] = to_f16(rng_f(&seed));
        hms_vc[i] = to_f16(rng_f(&seed));
    }
    uint16_t *dms_kc = upload(hms_kc, (size_t)ms_ring * 1024 * sizeof *hms_kc);
    uint16_t *dms_vc = upload(hms_vc, (size_t)ms_ring * 1024 * sizeof *hms_vc);
    const struct rf_muse_dflash_attn_args ams_ref = {
        .q = dbq_r,
        .k_ctx = dms_kc,
        .v_ctx = dms_vc,
        .k_blk = dbk_r,
        .v_blk = dbv,
        .out = dout,
        .block = ms_blk,
        .ctx_len = ms_ctx,
        .window = ms_win,
        .ring_cap = ms_ring,
        .scale = scale,
    };
    struct rf_muse_dflash_attn_args ams_wmma = ams_ref;
    ams_wmma.part_o = dpo;
    ams_wmma.part_m = dpm;
    ams_wmma.part_l = dpl;
    ams_wmma.out = dout_wmma;
    ams_wmma.max_splits = df_max_splits;
    RF_REQUIRE(rf_muse_dflash_attention(&ams_ref, nullptr) == hipSuccess);
    RF_REQUIRE(rf_muse_dflash_attention(&ams_wmma, nullptr) == hipSuccess);
    RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
    float *gms_ref = xcalloc((size_t)ms_blk * 4096, sizeof *gms_ref);
    float *gms_wmma = xcalloc((size_t)ms_blk * 4096, sizeof *gms_wmma);
    RF_REQUIRE(hipMemcpy(gms_ref, dout, (size_t)ms_blk * 4096 * sizeof *gms_ref,
                         hipMemcpyDeviceToHost) == hipSuccess);
    RF_REQUIRE(hipMemcpy(gms_wmma, dout_wmma, (size_t)ms_blk * 4096 * sizeof *gms_wmma,
                         hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < (size_t)ms_blk * 4096; i++) {
        RF_CHECK_NEAR(gms_wmma[i], gms_ref[i], 2e-3, 2e-3);
    }
    free(gms_wmma);
    free(gms_ref);
    RF_CHECK(hipFree(dms_vc) == hipSuccess);
    RF_CHECK(hipFree(dms_kc) == hipSuccess);
    free(hms_vc);
    free(hms_kc);

    free(go_wmma);
    RF_CHECK(hipFree(dout_wmma) == hipSuccess);
    RF_CHECK(hipFree(dpl) == hipSuccess);
    RF_CHECK(hipFree(dpm) == hipSuccess);
    RF_CHECK(hipFree(dpo) == hipSuccess);

    const uint32_t p_min = ctx_len + 1U - window;
    double scores[256];
    size_t n_sc = 0;
    double mx = -1e30;
    for (uint32_t p = p_min; p < ctx_len; p++) {
        const uint32_t slot = p % ring_cap;
        double d = 0.0;
        for (size_t i = 0; i < 128; i++) {
            d += (double)gq[i] * (double)scale * (double)from_f16(gkc[(size_t)slot * 1024 + i]);
        }
        scores[n_sc++] = d;
        if (d > mx) {
            mx = d;
        }
    }
    for (uint32_t j = 0; j < block; j++) {
        double d = 0.0;
        for (size_t i = 0; i < 128; i++) {
            d += (double)gq[i] * (double)scale * (double)gk[(size_t)j * 1024 + i];
        }
        scores[n_sc++] = d;
        if (d > mx) {
            mx = d;
        }
    }
    double tot = 0.0;
    for (size_t s = 0; s < n_sc; s++) {
        scores[s] = exp(scores[s] - mx);
        tot += scores[s];
    }
    for (size_t i = 0; i < 128; i++) {
        double acc = 0.0;
        size_t idx = 0;
        for (uint32_t p = p_min; p < ctx_len; p++) {
            const uint32_t slot = p % ring_cap;
            acc += scores[idx++] * (double)from_f16(gvc[(size_t)slot * 1024 + i]);
        }
        for (uint32_t j = 0; j < block; j++) {
            acc += scores[idx++] * (double)hbv[(size_t)j * 1024 + i];
        }
        RF_CHECK_NEAR((double)go[i], acc / tot, 1e-4, 1e-4);
    }

    free(go);
    free(gvc);
    free(gkc);
    free(gk);
    free(gq);
    RF_CHECK(hipFree(dout) == hipSuccess);
    RF_CHECK(hipFree(dbk_r) == hipSuccess);
    RF_CHECK(hipFree(dbq_r) == hipSuccess);
    RF_CHECK(hipFree(dvc) == hipSuccess);
    RF_CHECK(hipFree(dkc) == hipSuccess);
    RF_CHECK(hipFree(dknw) == hipSuccess);
    RF_CHECK(hipFree(dqnw) == hipSuccess);
    RF_CHECK(hipFree(dbv) == hipSuccess);
    RF_CHECK(hipFree(dbk) == hipSuccess);
    RF_CHECK(hipFree(dbq) == hipSuccess);
    RF_CHECK(hipFree(dcv) == hipSuccess);
    RF_CHECK(hipFree(dck) == hipSuccess);
    free(hbv);
    free(hbk);
    free(hbq);
    free(hcv);
    free(hck);
}

RF_TEST(pool_2x2_matches_cpu_reference)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    const struct {
        uint32_t gw, gh, dim;
    } cases[] = {
        {4, 4, 1536},
        {6, 10, 257},
    };
    uint32_t seed = 0x55AA1234U;
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        const uint32_t gw = cases[ci].gw;
        const uint32_t gh = cases[ci].gh;
        const uint32_t dim = cases[ci].dim;
        const size_t in_n = (size_t)gw * gh * dim;
        const size_t out_n = (size_t)(gw / 2) * (gh / 2) * dim;
        float *hin = xcalloc(in_n, sizeof *hin);
        float *hout = xcalloc(out_n, sizeof *hout);
        for (size_t i = 0; i < in_n; i++) {
            hin[i] = rng_f(&seed);
        }
        float *din = upload(hin, in_n * sizeof *hin);
        float *dout = dev_alloc(out_n * sizeof *hout);
        RF_REQUIRE(rf_muse_pool_2x2(din, gw, gh, dim, dout, nullptr) == hipSuccess);
        RF_REQUIRE(hipDeviceSynchronize() == hipSuccess);
        RF_REQUIRE(hipMemcpy(hout, dout, out_n * sizeof *hout, hipMemcpyDeviceToHost) ==
                   hipSuccess);
        const uint32_t pw = gw / 2;
        for (uint32_t py = 0; py < gh / 2; py++) {
            for (uint32_t px = 0; px < pw; px++) {
                const uint32_t y0 = py * 2;
                const uint32_t x0 = px * 2;
                for (uint32_t c = 0; c < dim; c++) {
                    const float want = 0.25f * (hin[((size_t)y0 * gw + x0) * dim + c] +
                                                hin[((size_t)y0 * gw + x0 + 1) * dim + c] +
                                                hin[((size_t)(y0 + 1) * gw + x0) * dim + c] +
                                                hin[((size_t)(y0 + 1) * gw + x0 + 1) * dim + c]);
                    RF_CHECK_NEAR(hout[((size_t)py * pw + px) * dim + c], want, 1e-6, 1e-6);
                }
            }
        }
        RF_CHECK(hipFree(dout) == hipSuccess);
        RF_CHECK(hipFree(din) == hipSuccess);
        free(hout);
        free(hin);
    }
    /* Invalid args rejected */
    float *dummy = dev_alloc(64);
    RF_CHECK(rf_muse_pool_2x2(dummy, 3, 4, 16, dummy, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_muse_pool_2x2(dummy, 4, 5, 16, dummy, nullptr) == hipErrorInvalidValue);
    RF_CHECK(hipFree(dummy) == hipSuccess);
}

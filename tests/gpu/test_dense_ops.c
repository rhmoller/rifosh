/*
 * GPU tests for the shared dense kernels (rf_dense_ops.h, src/kernels/gemm_dense.hip):
 * - rf_matvec_nvfp4_segments: exact f32 sums vs rf_matvec_ref, multi-segment scales, row_ids,
 *   and bit-for-bit batch invariance across T = 1..8.
 * - rf_gemm_wmma16_segments: Q4_K, Q6_K, Q8_0, NVFP4 and BF16 accuracy vs rf_matvec_ref,
 *   per-segment scale + row_ids, and bit-for-bit batch invariance across T = 1..16.
 * - rf_gemm_nvfp4_segments: 3-tile WMMA48 prefill across tile boundaries (T = 53).
 * - rf_gemm_swiglu: fused silu(gate @ x) * (up @ x) in both WMMA16 (T <= 16, bit-invariant)
 *   and WMMA48 (T > 16), writing f32 and f16 outputs.
 */

#include "rf_dense_ops.h"
#include "rf_gpu.h"
#include "rf_quant.h"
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

static float rng_float(uint32_t *s)
{
    return (float)((int)(rng_next(s) & 255U) - 128) / 128.0f;
}

static uint16_t f32_to_bf16(float f)
{
    uint32_t u = 0;
    memcpy(&u, &f, sizeof u);
    return (uint16_t)(u >> 16);
}

static uint16_t f32_to_f16(float f)
{
    const _Float16 h = (_Float16)f;
    uint16_t u = 0;
    memcpy(&u, &h, sizeof u);
    return u;
}

static float f16_to_f32(uint16_t u)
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

static uint8_t rand_ue4m3(uint32_t *seed)
{
    const uint32_t v = rng_next(seed) % 64U;
    if (v == 0) {
        return 0;
    }
    if (v < 4) {
        return (uint8_t)v;
    }
    return (uint8_t)(0x18U + v % 40U);
}

static void fill_nvfp4(uint8_t *buf, uint32_t rows, uint32_t k, size_t rb, uint32_t *seed)
{
    const size_t blocks = k / RF_NVFP4_BLOCK_WEIGHTS;
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = buf + r * rb + b * RF_NVFP4_BLOCK_BYTES;
            for (size_t s = 0; s < 4; s++) {
                blk[s] = rand_ue4m3(seed);
            }
            for (size_t i = 0; i < 32; i++) {
                blk[4 + i] = (uint8_t)(rng_next(seed) & 0xFFU);
            }
        }
    }
}

static void fill_q4_k(uint8_t *buf, uint32_t rows, uint32_t k, size_t rb, uint32_t *seed)
{
    const size_t blocks = k / 256;
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = buf + r * rb + b * 144;
            const uint16_t d = f32_to_f16(0.02f + 0.01f * (float)(rng_next(seed) % 8U));
            const uint16_t dm = f32_to_f16(0.01f + 0.005f * (float)(rng_next(seed) % 8U));
            memcpy(blk, &d, 2);
            memcpy(blk + 2, &dm, 2);
            for (size_t i = 4; i < 144; i++) {
                blk[i] = (uint8_t)(rng_next(seed) & 0xFFU);
            }
        }
    }
}

static void fill_q6_k(uint8_t *buf, uint32_t rows, uint32_t k, size_t rb, uint32_t *seed)
{
    const size_t blocks = k / 256;
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = buf + r * rb + b * 210;
            for (size_t i = 0; i < 208; i++) {
                blk[i] = (uint8_t)(rng_next(seed) & 0xFFU);
            }
            const uint16_t d = f32_to_f16(0.005f + 0.003f * (float)(rng_next(seed) % 8U));
            memcpy(blk + 208, &d, 2);
        }
    }
}

static void fill_q8_0(uint8_t *buf, uint32_t rows, uint32_t k, size_t rb, uint32_t *seed)
{
    const size_t blocks = k / 32;
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = buf + r * rb + b * 34;
            const uint16_t d = f32_to_f16(0.004f + 0.002f * (float)(rng_next(seed) % 8U));
            memcpy(blk, &d, 2);
            for (size_t i = 2; i < 34; i++) {
                blk[i] = (uint8_t)(rng_next(seed) & 0xFFU);
            }
        }
    }
}

static void fill_bf16(uint8_t *buf, uint32_t rows, uint32_t k, size_t rb, uint32_t *seed)
{
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < k; c++) {
            const uint16_t v = f32_to_bf16(rng_float(seed) * 0.5f);
            memcpy(buf + r * rb + c * 2, &v, 2);
        }
    }
}

/* Fills `rows` rows of `k` weights of `type` with deterministic valid blocks (no NaN/Inf). */
static uint8_t *make_weights(enum rf_qtype type, uint32_t rows, uint32_t k, uint32_t *seed)
{
    const size_t rb = rf_qtype_row_bytes(type, k);
    if (rb == 0) {
        abort();
    }
    uint8_t *buf = xcalloc((size_t)rows, rb);
    if (type == RF_NVFP4) {
        fill_nvfp4(buf, rows, k, rb, seed);
    } else if (type == RF_Q4_K) {
        fill_q4_k(buf, rows, k, rb, seed);
    } else if (type == RF_Q6_K) {
        fill_q6_k(buf, rows, k, rb, seed);
    } else if (type == RF_Q8_0) {
        fill_q8_0(buf, rows, k, rb, seed);
    } else if (type == RF_BF16) {
        fill_bf16(buf, rows, k, rb, seed);
    }
    return buf;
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

static void *gpu_upload(const void *src, size_t bytes)
{
    void *d = dev_alloc(bytes);
    hip_must(hipMemcpy(d, src, bytes, hipMemcpyHostToDevice));
    return d;
}

RF_TEST(nvfp4_matvec_matches_ref_and_is_batch_invariant)
{
    need_gpu();
    uint32_t seed = 0x12345678U;
    const uint32_t k = 320; /* 5 NVFP4 blocks (not a multiple of 256!) */
    const uint32_t rows0 = 73;
    const uint32_t rows1_full = 128;
    const uint32_t rows1_pick = 37;
    const uint32_t tokens = 8;
    const float scale0 = 0.0f; /* treated as 1.0 */
    const float scale1 = 0.375f;

    uint8_t *w0 = make_weights(RF_NVFP4, rows0, k, &seed);
    uint8_t *w1 = make_weights(RF_NVFP4, rows1_full, k, &seed);
    uint32_t ids[37];
    for (uint32_t i = 0; i < rows1_pick; i++) {
        ids[i] = (i * 11U + 3U) % rows1_full;
    }
    float *x = xcalloc((size_t)tokens * k, sizeof *x);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        x[i] = rng_float(&seed);
    }

    uint8_t *dw0 = gpu_upload(w0, (size_t)rows0 * rf_qtype_row_bytes(RF_NVFP4, k));
    uint8_t *dw1 = gpu_upload(w1, (size_t)rows1_full * rf_qtype_row_bytes(RF_NVFP4, k));
    uint32_t *dids = gpu_upload(ids, sizeof ids);
    float *dx = gpu_upload(x, (size_t)tokens * k * sizeof *x);
    float *dy0 = dev_alloc((size_t)tokens * rows0 * sizeof *dy0);
    float *dy1 = dev_alloc((size_t)tokens * rows1_pick * sizeof *dy1);
    float *dy0_one = dev_alloc((size_t)rows0 * sizeof *dy0_one);
    float *dy1_one = dev_alloc((size_t)rows1_pick * sizeof *dy1_one);

    const struct rf_dense_segment segs[2] = {
        {.weights = dw0, .y = dy0, .rows = rows0, .scale = scale0},
        {.weights = dw1, .y = dy1, .row_ids = dids, .rows = rows1_pick, .scale = scale1},
    };
    hip_must(rf_matvec_nvfp4_segments(segs, 2, k, dx, k, tokens, nullptr));
    hip_must(hipDeviceSynchronize());

    float *y0 = xcalloc((size_t)tokens * rows0, sizeof *y0);
    float *y1 = xcalloc((size_t)tokens * rows1_pick, sizeof *y1);
    float *y0_one = xcalloc(rows0, sizeof *y0_one);
    float *y1_one = xcalloc(rows1_pick, sizeof *y1_one);
    hip_must(hipMemcpy(y0, dy0, (size_t)tokens * rows0 * sizeof *y0, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(y1, dy1, (size_t)tokens * rows1_pick * sizeof *y1, hipMemcpyDeviceToHost));

    /* Compare against CPU reference AND bit-for-bit against T = 1. */
    float *ref0 = xcalloc(rows0, sizeof *ref0);
    float *ref1 = xcalloc(rows1_full, sizeof *ref1);
    double *mag0 = xcalloc(rows0, sizeof *mag0);
    double *mag1 = xcalloc(rows1_full, sizeof *mag1);
    for (uint32_t t = 0; t < tokens; t++) {
        const struct rf_dense_segment segs1[2] = {
            {.weights = dw0, .y = dy0_one, .rows = rows0, .scale = scale0},
            {.weights = dw1, .y = dy1_one, .row_ids = dids, .rows = rows1_pick, .scale = scale1},
        };
        hip_must(rf_matvec_nvfp4_segments(segs1, 2, k, dx + (size_t)t * k, k, 1, nullptr));
        hip_must(hipDeviceSynchronize());
        hip_must(hipMemcpy(y0_one, dy0_one, (size_t)rows0 * sizeof *y0_one, hipMemcpyDeviceToHost));
        hip_must(
            hipMemcpy(y1_one, dy1_one, (size_t)rows1_pick * sizeof *y1_one, hipMemcpyDeviceToHost));
        RF_CHECK_UINT_EQ(float_bits_diffs(y0 + (size_t)t * rows0, y0_one, rows0), 0U);
        RF_CHECK_UINT_EQ(float_bits_diffs(y1 + (size_t)t * rows1_pick, y1_one, rows1_pick), 0U);

        RF_CHECK(rf_matvec_ref(RF_NVFP4, w0, rows0, k, x + (size_t)t * k, ref0, mag0));
        RF_CHECK(rf_matvec_ref(RF_NVFP4, w1, rows1_full, k, x + (size_t)t * k, ref1, mag1));
        for (uint32_t r = 0; r < rows0; r++) {
            RF_CHECK_NEAR(y0[(size_t)t * rows0 + r], ref0[r], 2e-6 * mag0[r] + 1e-5, 1e-5);
        }
        for (uint32_t r = 0; r < rows1_pick; r++) {
            RF_CHECK_NEAR(y1[(size_t)t * rows1_pick + r], ref1[ids[r]] * scale1,
                          2e-6 * mag1[ids[r]] + 1e-5, 1e-5);
        }
    }

    /* Invalid arguments rejected cleanly. */
    RF_CHECK(rf_matvec_nvfp4_segments(segs, 2, 60, dx, 60, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_nvfp4_segments(segs, 2, k, dx, k, 9, nullptr) == hipErrorInvalidValue);

    free(mag1);
    free(mag0);
    free(ref1);
    free(ref0);
    free(y1_one);
    free(y0_one);
    free(y1);
    free(y0);
    RF_CHECK(hipFree(dy1_one) == hipSuccess);
    RF_CHECK(hipFree(dy0_one) == hipSuccess);
    RF_CHECK(hipFree(dy1) == hipSuccess);
    RF_CHECK(hipFree(dy0) == hipSuccess);
    RF_CHECK(hipFree(dx) == hipSuccess);
    RF_CHECK(hipFree(dids) == hipSuccess);
    RF_CHECK(hipFree(dw1) == hipSuccess);
    RF_CHECK(hipFree(dw0) == hipSuccess);
    free(x);
    free(w1);
    free(w0);
}

static void check_wmma16_type(enum rf_qtype type)
{
    uint32_t seed = 0x55AA1122U + (uint32_t)type * 997U;
    const uint32_t k = 512;
    const uint32_t rows0 = 273; /* crosses 256-row WG boundary */
    const uint32_t rows1_full = 64;
    const uint32_t rows1_pick = 19;
    const uint32_t tokens = 16;
    const float scale0 = 0.5f;
    const float scale1 = 1.25f;

    uint8_t *w0 = make_weights(type, rows0, k, &seed);
    uint8_t *w1 = make_weights(type, rows1_full, k, &seed);
    uint32_t ids[19];
    for (uint32_t i = 0; i < rows1_pick; i++) {
        ids[i] = (i * 7U + 5U) % rows1_full;
    }
    float *xf = xcalloc((size_t)tokens * k, sizeof *xf);
    uint16_t *xh = xcalloc((size_t)tokens * k, sizeof *xh);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        xh[i] = f32_to_f16(rng_float(&seed));
        xf[i] = f16_to_f32(xh[i]);
    }

    uint8_t *dw0 = gpu_upload(w0, (size_t)rows0 * rf_qtype_row_bytes(type, k));
    uint8_t *dw1 = gpu_upload(w1, (size_t)rows1_full * rf_qtype_row_bytes(type, k));
    uint32_t *dids = gpu_upload(ids, sizeof ids);
    uint16_t *dxh = gpu_upload(xh, (size_t)tokens * k * sizeof *xh);
    float *dy0 = dev_alloc((size_t)tokens * rows0 * sizeof *dy0);
    float *dy1 = dev_alloc((size_t)tokens * rows1_pick * sizeof *dy1);
    float *dy0_one = dev_alloc((size_t)rows0 * sizeof *dy0_one);
    float *dy1_one = dev_alloc((size_t)rows1_pick * sizeof *dy1_one);

    const struct rf_dense_segment segs[2] = {
        {.weights = dw0, .y = dy0, .rows = rows0, .scale = scale0},
        {.weights = dw1, .y = dy1, .row_ids = dids, .rows = rows1_pick, .scale = scale1},
    };
    hip_must(rf_gemm_wmma16_segments(type, segs, 2, k, dxh, k, tokens, nullptr));
    hip_must(hipDeviceSynchronize());

    float *y0 = xcalloc((size_t)tokens * rows0, sizeof *y0);
    float *y1 = xcalloc((size_t)tokens * rows1_pick, sizeof *y1);
    float *y0_one = xcalloc(rows0, sizeof *y0_one);
    float *y1_one = xcalloc(rows1_pick, sizeof *y1_one);
    float *ref0 = xcalloc(rows0, sizeof *ref0);
    float *ref1 = xcalloc(rows1_full, sizeof *ref1);
    double *mag0 = xcalloc(rows0, sizeof *mag0);
    double *mag1 = xcalloc(rows1_full, sizeof *mag1);
    hip_must(hipMemcpy(y0, dy0, (size_t)tokens * rows0 * sizeof *y0, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(y1, dy1, (size_t)tokens * rows1_pick * sizeof *y1, hipMemcpyDeviceToHost));

    for (uint32_t t = 0; t < tokens; t++) {
        const struct rf_dense_segment segs1[2] = {
            {.weights = dw0, .y = dy0_one, .rows = rows0, .scale = scale0},
            {.weights = dw1, .y = dy1_one, .row_ids = dids, .rows = rows1_pick, .scale = scale1},
        };
        hip_must(rf_gemm_wmma16_segments(type, segs1, 2, k, dxh + (size_t)t * k, k, 1, nullptr));
        hip_must(hipDeviceSynchronize());
        hip_must(hipMemcpy(y0_one, dy0_one, (size_t)rows0 * sizeof *y0_one, hipMemcpyDeviceToHost));
        hip_must(
            hipMemcpy(y1_one, dy1_one, (size_t)rows1_pick * sizeof *y1_one, hipMemcpyDeviceToHost));
        /* Bit-for-bit invariance: T = 16 gives every token the exact bits of T = 1. */
        RF_CHECK_UINT_EQ(float_bits_diffs(y0 + (size_t)t * rows0, y0_one, rows0), 0U);
        RF_CHECK_UINT_EQ(float_bits_diffs(y1 + (size_t)t * rows1_pick, y1_one, rows1_pick), 0U);

        RF_CHECK(rf_matvec_ref(type, w0, rows0, k, xf + (size_t)t * k, ref0, mag0));
        RF_CHECK(rf_matvec_ref(type, w1, rows1_full, k, xf + (size_t)t * k, ref1, mag1));
        for (uint32_t r = 0; r < rows0; r++) {
            RF_CHECK_NEAR(y0[(size_t)t * rows0 + r], ref0[r] * scale0, 2e-3 * mag0[r] + 2e-3, 2e-3);
        }
        for (uint32_t r = 0; r < rows1_pick; r++) {
            RF_CHECK_NEAR(y1[(size_t)t * rows1_pick + r], ref1[ids[r]] * scale1,
                          2e-3 * mag1[ids[r]] + 2e-3, 2e-3);
        }
    }

    free(mag1);
    free(mag0);
    free(ref1);
    free(ref0);
    free(y1_one);
    free(y0_one);
    free(y1);
    free(y0);
    RF_CHECK(hipFree(dy1_one) == hipSuccess);
    RF_CHECK(hipFree(dy0_one) == hipSuccess);
    RF_CHECK(hipFree(dy1) == hipSuccess);
    RF_CHECK(hipFree(dy0) == hipSuccess);
    RF_CHECK(hipFree(dxh) == hipSuccess);
    RF_CHECK(hipFree(dids) == hipSuccess);
    RF_CHECK(hipFree(dw1) == hipSuccess);
    RF_CHECK(hipFree(dw0) == hipSuccess);
    free(xh);
    free(xf);
    free(w1);
    free(w0);
}

RF_TEST(wmma16_all_types_are_accurate_and_batch_invariant)
{
    need_gpu();
    check_wmma16_type(RF_NVFP4);
    check_wmma16_type(RF_Q4_K);
    check_wmma16_type(RF_Q6_K);
    check_wmma16_type(RF_Q8_0);
    check_wmma16_type(RF_BF16);
}

RF_TEST(nvfp4_prefill_gemm_crosses_48_token_tiles)
{
    need_gpu();
    uint32_t seed = 0xCAFEBABEU;
    const uint32_t k = 512;
    const uint32_t rows = 271;
    const uint32_t tokens = 53; /* > 48: exercises 2 token tiles + ragged tail */
    const float scale = 0.75f;

    uint8_t *w = make_weights(RF_NVFP4, rows, k, &seed);
    float *xf = xcalloc((size_t)tokens * k, sizeof *xf);
    uint16_t *xh = xcalloc((size_t)tokens * k, sizeof *xh);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        xh[i] = f32_to_f16(rng_float(&seed));
        xf[i] = f16_to_f32(xh[i]);
    }

    uint8_t *dw = gpu_upload(w, (size_t)rows * rf_qtype_row_bytes(RF_NVFP4, k));
    uint16_t *dxh = gpu_upload(xh, (size_t)tokens * k * sizeof *xh);
    float *dy = dev_alloc((size_t)tokens * rows * sizeof *dy);

    const struct rf_dense_segment seg = {.weights = dw, .y = dy, .rows = rows, .scale = scale};
    hip_must(rf_gemm_nvfp4_segments(&seg, 1, k, dxh, k, tokens, nullptr));
    hip_must(hipDeviceSynchronize());

    float *y = xcalloc((size_t)tokens * rows, sizeof *y);
    float *ref = xcalloc(rows, sizeof *ref);
    double *mag = xcalloc(rows, sizeof *mag);
    hip_must(hipMemcpy(y, dy, (size_t)tokens * rows * sizeof *y, hipMemcpyDeviceToHost));
    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(rf_matvec_ref(RF_NVFP4, w, rows, k, xf + (size_t)t * k, ref, mag));
        for (uint32_t r = 0; r < rows; r++) {
            RF_CHECK_NEAR(y[(size_t)t * rows + r], ref[r] * scale, 2e-3 * mag[r] + 2e-3, 2e-3);
        }
    }

    free(mag);
    free(ref);
    free(y);
    RF_CHECK(hipFree(dy) == hipSuccess);
    RF_CHECK(hipFree(dxh) == hipSuccess);
    RF_CHECK(hipFree(dw) == hipSuccess);
    free(xh);
    free(xf);
    free(w);
}

static void check_swiglu_type(enum rf_qtype type, uint32_t tokens)
{
    uint32_t seed = 0x99887766U + (uint32_t)type * 313U + tokens;
    const uint32_t k = 512;
    const uint32_t rows = 143; /* crosses 128-row WG boundary */
    const float gs = 0.05f;
    const float us = 0.05f;

    uint8_t *wg = make_weights(type, rows, k, &seed);
    uint8_t *wu = make_weights(type, rows, k, &seed);
    float *xf = xcalloc((size_t)tokens * k, sizeof *xf);
    uint16_t *xh = xcalloc((size_t)tokens * k, sizeof *xh);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        xh[i] = f32_to_f16(rng_float(&seed));
        xf[i] = f16_to_f32(xh[i]);
    }

    uint8_t *dwg = gpu_upload(wg, (size_t)rows * rf_qtype_row_bytes(type, k));
    uint8_t *dwu = gpu_upload(wu, (size_t)rows * rf_qtype_row_bytes(type, k));
    uint16_t *dxh = gpu_upload(xh, (size_t)tokens * k * sizeof *xh);
    float *dy = dev_alloc((size_t)tokens * rows * sizeof *dy);
    uint16_t *dy16 = dev_alloc((size_t)tokens * rows * sizeof *dy16);

    hip_must(
        rf_gemm_swiglu(type, dwg, gs, dwu, us, rows, k, dxh, k, tokens, dy, dy16, rows, nullptr));
    hip_must(hipDeviceSynchronize());

    float *y = xcalloc((size_t)tokens * rows, sizeof *y);
    uint16_t *y16 = xcalloc((size_t)tokens * rows, sizeof *y16);
    float *refg = xcalloc(rows, sizeof *refg);
    float *refu = xcalloc(rows, sizeof *refu);
    double *magg = xcalloc(rows, sizeof *magg);
    double *magu = xcalloc(rows, sizeof *magu);
    hip_must(hipMemcpy(y, dy, (size_t)tokens * rows * sizeof *y, hipMemcpyDeviceToHost));
    hip_must(hipMemcpy(y16, dy16, (size_t)tokens * rows * sizeof *y16, hipMemcpyDeviceToHost));

    /* For T <= 16, also verify token 0 matches T = 1 bit-for-bit. */
    if (tokens <= RF_DENSE_WMMA16_MAX_TOKENS && tokens > 1) {
        float *dy_one = dev_alloc((size_t)rows * sizeof *dy_one);
        hip_must(rf_gemm_swiglu(type, dwg, gs, dwu, us, rows, k, dxh, k, 1, dy_one, nullptr, rows,
                                nullptr));
        hip_must(hipDeviceSynchronize());
        float *y_one = xcalloc(rows, sizeof *y_one);
        hip_must(hipMemcpy(y_one, dy_one, (size_t)rows * sizeof *y_one, hipMemcpyDeviceToHost));
        RF_CHECK_UINT_EQ(float_bits_diffs(y, y_one, rows), 0U);
        free(y_one);
        RF_CHECK(hipFree(dy_one) == hipSuccess);
    }

    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(rf_matvec_ref(type, wg, rows, k, xf + (size_t)t * k, refg, magg));
        RF_CHECK(rf_matvec_ref(type, wu, rows, k, xf + (size_t)t * k, refu, magu));
        for (uint32_t r = 0; r < rows; r++) {
            const float g = refg[r] * gs;
            const float u = refu[r] * us;
            const float sg = g / (1.0f + expf(-g));
            const float want = sg * u;
            const float got = y[(size_t)t * rows + r];
            const float got16 = f16_to_f32(y16[(size_t)t * rows + r]);
            const double eg = 2e-3 * magg[r] * (double)gs + 1e-3;
            const double eu = 2e-3 * magu[r] * (double)us + 1e-3;
            const double tol = 1.2 * fabs((double)u) * eg + fabs((double)sg) * eu + eg * eu;
            RF_CHECK_NEAR(got, want, tol, 2e-3);
            RF_CHECK_NEAR(got16, got, 2e-3 * (fabs((double)got) + 1.0), 2e-3);
        }
    }

    free(magu);
    free(magg);
    free(refu);
    free(refg);
    free(y16);
    free(y);
    RF_CHECK(hipFree(dy16) == hipSuccess);
    RF_CHECK(hipFree(dy) == hipSuccess);
    RF_CHECK(hipFree(dxh) == hipSuccess);
    RF_CHECK(hipFree(dwu) == hipSuccess);
    RF_CHECK(hipFree(dwg) == hipSuccess);
    free(xh);
    free(xf);
    free(wu);
    free(wg);
}

RF_TEST(swiglu_wmma16_and_wmma48_match_reference)
{
    need_gpu();
    check_swiglu_type(RF_NVFP4, 16);
    check_swiglu_type(RF_NVFP4, 53);
    check_swiglu_type(RF_Q4_K, 16);
    check_swiglu_type(RF_Q4_K, 53);
    check_swiglu_type(RF_Q6_K, 7);
    check_swiglu_type(RF_Q8_0, 7);
    check_swiglu_type(RF_BF16, 7);
}

/*
 * GPU tier: the prefill matrix products (rf_gemm_q4_k_segments) against the CPU dequantizer,
 * to the f16 rounding of their inputs.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_inkling_ops.h"
#include "rf_kernels.h"
#include "rf_moe.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static float uniform(uint64_t *state, float scale)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

static void *host_alloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        abort();
    }
    return p;
}

static float *random_host(size_t n, uint64_t seed, float scale)
{
    float *x = host_alloc(n * sizeof *x);
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        x[i] = uniform(&state, scale);
    }
    return x;
}

static void *to_device(const void *host, size_t bytes)
{
    void *d = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&d, bytes > 0 ? bytes : 1)) ||
        (host != nullptr && !RF_HIP_CHECK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice))) ||
        (host == nullptr && !RF_HIP_CHECK(hipMemset(d, 0, bytes > 0 ? bytes : 1)))) {
        abort();
    }
    return d;
}

static void from_device(void *host, const void *device, size_t bytes)
{
    if (!RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) ||
        !RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost)))) {
        memset(host, 0, bytes);
    }
}

static void release(void *device)
{
    (void)RF_HIP_CHECK(hipFree(device));
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* rows x k of Q4_K with random nibbles and scales, d and dmin around real ones. */
static uint8_t *random_q4_k(uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t blocks = (size_t)rows * (k / RF_Q4_K_BLOCK_WEIGHTS);
    uint8_t *w = host_alloc(blocks * RF_Q4_K_BLOCK_BYTES);
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *block = w + b * RF_Q4_K_BLOCK_BYTES;
        for (size_t i = 4; i < RF_Q4_K_BLOCK_BYTES; i++) {
            block[i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.002f + 0.001f * uniform(&state, 1.0f));
        const uint16_t dmin = rf_float_to_half(0.004f + 0.002f * uniform(&state, 1.0f));
        memcpy(block, &d, 2);
        memcpy(block + 2, &dmin, 2);
    }
    return w;
}

struct gemm_case {
    uint32_t rows[3];
    uint32_t k;
    uint32_t tokens;
};

/* Three segments; the second reads the first's input. y_stride pads the third's output. */
static void check_gemm(struct gemm_case c)
{
    const size_t row_bytes = (size_t)(c.k / RF_Q4_K_BLOCK_WEIGHTS) * RF_Q4_K_BLOCK_BYTES;
    const size_t x_stride = (size_t)c.k + 4;
    float *x[2] = {random_host(c.tokens * x_stride, 1, 1.0f),
                   random_host(c.tokens * x_stride, 2, 3.0f)};
    float *dx[2] = {to_device(x[0], c.tokens * x_stride * sizeof(float)),
                    to_device(x[1], c.tokens * x_stride * sizeof(float))};
    uint16_t *dx16[2];
    for (size_t i = 0; i < 2; i++) {
        dx16[i] = to_device(nullptr, c.tokens * x_stride * sizeof(uint16_t));
        RF_CHECK(
            RF_HIP_CHECK(rf_to_f16(dx[i], x_stride, c.tokens, c.k, dx16[i], x_stride, nullptr)));
    }
    struct rf_q4_k_segment seg[3];
    uint8_t *w[3];
    uint8_t *dw[3];
    float *dy[3];
    size_t y_stride[3];
    for (size_t s = 0; s < 3; s++) {
        w[s] = random_q4_k(c.rows[s], c.k, 10 + s);
        y_stride[s] = s == 2 ? c.rows[s] + 3 : c.rows[s];
        dy[s] = to_device(nullptr, c.tokens * y_stride[s] * sizeof(float));
        dw[s] = to_device(w[s], c.rows[s] * row_bytes);
        seg[s] = (struct rf_q4_k_segment){.weights = dw[s],
                                          .x16 = dx16[s == 2 ? 1 : 0],
                                          .y = dy[s],
                                          .rows = c.rows[s],
                                          .x_stride = x_stride,
                                          .y_stride = s == 2 ? y_stride[s] : 0};
    }
    RF_CHECK(RF_HIP_CHECK(rf_gemm_q4_k_segments(seg, 3, c.k, c.tokens, nullptr)));
    float *row = host_alloc(c.k * sizeof *row);
    size_t misses = 0;
    for (size_t s = 0; s < 3; s++) {
        float *y = host_alloc(c.tokens * y_stride[s] * sizeof *y);
        from_device(y, dy[s], c.tokens * y_stride[s] * sizeof *y);
        const float *xs = x[s == 2 ? 1 : 0];
        for (size_t r = 0; r < c.rows[s]; r++) {
            RF_CHECK(
                rf_dequantize(RF_Q4_K, w[s] + r * row_bytes, c.k / RF_Q4_K_BLOCK_WEIGHTS, row));
            for (size_t t = 0; t < c.tokens; t++) {
                double want = 0.0;
                double size = 0.0;
                for (size_t i = 0; i < c.k; i++) {
                    want += (double)row[i] * (double)xs[t * x_stride + i];
                    size += fabs((double)row[i] * (double)xs[t * x_stride + i]);
                }
                /* both factors rounded to f16: 2^-11 relative each, at worst */
                misses += fabs((double)y[t * y_stride[s] + r] - want) > 1e-3 * size;
            }
        }
        free(y);
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(row);
    for (size_t s = 0; s < 3; s++) {
        release(dw[s]);
        release(dy[s]);
        free(w[s]);
    }
    for (size_t i = 0; i < 2; i++) {
        release(dx16[i]);
        release(dx[i]);
        free(x[i]);
    }
}

/* Q6_K: random quants and scales, d around a real one; the rows 2 bytes off a 16-byte
 * boundary, as a 210-byte block leaves them. */
static void check_gemm_q6_k(size_t rows, size_t k, size_t tokens)
{
    const size_t row_bytes = (k / RF_Q6_K_BLOCK_WEIGHTS) * RF_Q6_K_BLOCK_BYTES;
    uint8_t *w = host_alloc(rows * row_bytes + 2);
    uint64_t state = 77;
    for (size_t b = 0; b < rows * (k / RF_Q6_K_BLOCK_WEIGHTS); b++) {
        uint8_t *block = w + 2 + b * RF_Q6_K_BLOCK_BYTES;
        for (size_t i = 0; i < RF_Q6_K_BLOCK_BYTES - 2; i++) {
            block[i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.0005f + 0.0002f * uniform(&state, 1.0f));
        memcpy(block + RF_Q6_K_BLOCK_BYTES - 2, &d, 2);
    }
    float *x = random_host(tokens * k, 3, 2.0f);
    uint8_t *dw = to_device(w, rows * row_bytes + 2);
    float *dx = to_device(x, tokens * k * sizeof(float));
    uint16_t *dx16 = to_device(nullptr, tokens * k * sizeof(uint16_t));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, k, (uint32_t)tokens, (uint32_t)k, dx16, k, nullptr)));
    float *dy = to_device(nullptr, tokens * rows * sizeof(float));
    const struct rf_q4_k_segment seg = {
        .weights = dw + 2, .x16 = dx16, .y = dy, .rows = (uint32_t)rows};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_q6_k(&seg, (uint32_t)k, (uint32_t)tokens, nullptr)));
    float *y = host_alloc(tokens * rows * sizeof *y);
    from_device(y, dy, tokens * rows * sizeof *y);
    float *row = host_alloc(k * sizeof *row);
    size_t misses = 0;
    for (size_t r = 0; r < rows; r++) {
        RF_CHECK(rf_dequantize(RF_Q6_K, w + 2 + r * row_bytes,
                               (uint32_t)(k / RF_Q6_K_BLOCK_WEIGHTS), row));
        for (size_t t = 0; t < tokens; t++) {
            double want = 0.0;
            double size = 0.0;
            for (size_t i = 0; i < k; i++) {
                want += (double)row[i] * (double)x[t * k + i];
                size += fabs((double)row[i] * (double)x[t * k + i]);
            }
            misses += fabs((double)y[t * rows + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    struct rf_q4_k_segment odd = seg;
    odd.weights = dw + 1; /* not even 2-byte aligned */
    const hipError_t refused = rf_gemm_q6_k(&odd, (uint32_t)k, (uint32_t)tokens, nullptr);
    RF_CHECK_INT_EQ(refused, hipErrorInvalidValue);
    release(dw);
    release(dx16);
    release(dx);
    release(dy);
    free(w);
    free(x);
    free(y);
    free(row);
}

/* rf_gemm_f32 against the products in doubles: F32 sums in another order. With `extra`, the
 * rows then one more (a router's shared row) into its own output. */
static void check_gemm_f32(uint32_t rows, uint32_t k, uint32_t tokens, bool extra, uint64_t seed)
{
    const uint32_t all = rows + (extra ? 1 : 0);
    float *w = random_host((size_t)all * k, seed, 1.0f);
    float *x = random_host((size_t)tokens * k, seed + 1, 1.0f);
    float *d_w = to_device(w, (size_t)all * k * sizeof *w);
    float *d_x = to_device(x, (size_t)tokens * k * sizeof *x);
    float *d_y = to_device(nullptr, (size_t)tokens * rows * sizeof(float));
    float *d_s = to_device(nullptr, tokens * sizeof(float));
    float *y = host_alloc((size_t)tokens * all * sizeof *y); /* rows, then the extra row's */
    RF_CHECK(RF_HIP_CHECK(rf_gemm_f32(d_w, rows, extra ? d_w + (size_t)rows * k : nullptr, k, d_x,
                                      tokens, d_y, extra ? d_s : nullptr, nullptr)));
    from_device(y, d_y, (size_t)tokens * rows * sizeof *y);
    if (extra) {
        from_device(y + (size_t)tokens * rows, d_s, tokens * sizeof *y);
    }
    size_t misses = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t r = 0; r < all; r++) {
            double want = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < k; i++) {
                want += (double)w[(size_t)r * k + i] * (double)x[(size_t)t * k + i];
                size += fabs((double)w[(size_t)r * k + i] * (double)x[(size_t)t * k + i]);
            }
            const float got = r < rows ? y[(size_t)t * rows + r] : y[(size_t)tokens * rows + t];
            misses += !(fabs((double)got - want) <= 1e-6 * size);
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    /* an output for no extra row; k not a multiple of 16 */
    const hipError_t no_extra = rf_gemm_f32(d_w, rows, nullptr, k, d_x, tokens, d_y, d_s, nullptr);
    RF_CHECK_INT_EQ(no_extra, hipErrorInvalidValue);
    const hipError_t ragged =
        rf_gemm_f32(d_w, rows, nullptr, k + 8, d_x, tokens, d_y, nullptr, nullptr);
    RF_CHECK_INT_EQ(ragged, hipErrorInvalidValue);
    free(y);
    free(x);
    free(w);
    release(d_s);
    release(d_y);
    release(d_x);
    release(d_w);
}

RF_TEST(f32_gemm_matches_the_products)
{
    require_gpu();
    check_gemm_f32(256, 2048, 150, true, 71); /* Qwen4's router, partial token tiles */
    check_gemm_f32(63, 48, 9, true, 72);      /* the extra row in the first row tile */
    check_gemm_f32(64, 32, 64, true, 73);     /* and alone in the second */
    check_gemm_f32(512, 3072, 70, false, 74); /* NemoChonk's router */
    check_gemm_f32(100, 16, 1, false, 75);    /* a partial row tile, one token */
}

RF_TEST(q6_k_gemm_matches_the_dequantized_product)
{
    require_gpu();
    check_gemm_q6_k(200, 512, 70);
    check_gemm_q6_k(128, 256, 9);
}

RF_TEST(gemm_matches_the_dequantized_product)
{
    require_gpu();
    check_gemm((struct gemm_case){.rows = {128, 24, 32}, .k = 256, .tokens = 1});
    check_gemm((struct gemm_case){.rows = {300, 0, 17}, .k = 512, .tokens = 64});
    check_gemm((struct gemm_case){.rows = {256, 384, 130}, .k = 2304, .tokens = 100});
}

RF_TEST(gemm_refuses_bad_arguments)
{
    require_gpu();
    uint8_t *w = to_device(nullptr, (size_t)RF_Q4_K_BLOCK_BYTES * 16);
    float *x = to_device(nullptr, 1024 * sizeof(float));
    const uint16_t *x16 = (const uint16_t *)(const void *)x;
    struct rf_q4_k_segment seg = {.weights = w, .x = x, .y = x, .rows = 4};
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue); /* no x16 */
    seg.x16 = x16;
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 0, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 255, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 0, 256, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, RF_Q4_K_MAX_SEGMENTS + 1, 256, 1, nullptr) ==
             hipErrorInvalidValue);
    seg.x_stride = 100; /* below k */
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    seg.x_stride = 0;
    seg.x16 = x16 + 1; /* misaligned */
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    seg.x16 = x16;
    seg.bias = x; /* bias is BF16-only */
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    release(x);
    release(w);
}

static uint16_t float_to_bf16_bits(float v)
{
    uint32_t u = 0;
    memcpy(&u, &v, sizeof u);
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

static float bf16_bits_to_float(uint16_t b)
{
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static size_t count_bf16_misses(const float *wf, const float *x, const float *bias, uint32_t rows,
                                uint32_t k, uint32_t tokens, size_t y_stride, const float *y,
                                const uint16_t *y16)
{
    size_t misses = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t r = 0; r < rows; r++) {
            double want = bias != nullptr ? (double)bias[r] : 0.0;
            double size = bias != nullptr ? fabs((double)bias[r]) : 0.0;
            for (uint32_t i = 0; i < k; i++) {
                const double term = (double)wf[(size_t)r * k + i] * (double)x[(size_t)t * k + i];
                want += term;
                size += fabs(term);
            }
            const size_t at = (size_t)t * y_stride + r;
            if (y != nullptr) {
                misses += fabs((double)y[at] - want) > 1e-3 * size + 1e-4;
            }
            if (y16 != nullptr) {
                const float got16 = rf_half_to_float(y16[at]);
                misses += fabs((double)got16 - want) > 2e-3 * size + 1e-2;
            }
        }
    }
    return misses;
}

/* BF16 GEMM with optional bias and f16 output, single and multi-split. */
static void check_gemm_bf16_epilogue(uint32_t rows, uint32_t k, uint32_t tokens, uint32_t splits,
                                     bool with_bias, bool want_f32, bool want_f16)
{
    const size_t wn = (size_t)rows * k;
    const size_t xn = (size_t)tokens * k;
    const size_t y_stride = (size_t)rows + 5;
    float *wf = random_host(wn, 800 + rows, 1.0f);
    uint16_t *wb = host_alloc(wn * sizeof *wb);
    for (size_t i = 0; i < wn; i++) {
        wb[i] = float_to_bf16_bits(wf[i]);
        wf[i] = bf16_bits_to_float(wb[i]);
    }
    float *x = random_host(xn, 801 + tokens, 1.0f);
    float *bias = random_host(rows, 802 + rows, 2.0f);
    uint16_t *dw = to_device(wb, wn * sizeof *wb);
    float *dx = to_device(x, xn * sizeof *x);
    uint16_t *dx16 = to_device(nullptr, xn * sizeof(uint16_t));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, k, tokens, k, dx16, k, nullptr)));
    float *dbias = with_bias ? to_device(bias, rows * sizeof *bias) : nullptr;
    float *dy = want_f32 ? to_device(nullptr, (size_t)tokens * y_stride * sizeof(float)) : nullptr;
    uint16_t *dy16 =
        want_f16 ? to_device(nullptr, (size_t)tokens * y_stride * sizeof(uint16_t)) : nullptr;
    float *dpart =
        splits > 1 ? to_device(nullptr, (size_t)splits * tokens * rows * sizeof(float)) : nullptr;
    const struct rf_q4_k_segment seg = {.weights = (const uint8_t *)dw,
                                        .x16 = dx16,
                                        .y = dy,
                                        .rows = rows,
                                        .y_stride = y_stride,
                                        .bias = dbias,
                                        .y16 = dy16};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, splits, dpart, nullptr)));
    float *y = want_f32 ? host_alloc((size_t)tokens * y_stride * sizeof *y) : nullptr;
    uint16_t *y16 = want_f16 ? host_alloc((size_t)tokens * y_stride * sizeof *y16) : nullptr;
    if (want_f32) {
        from_device(y, dy, (size_t)tokens * y_stride * sizeof *y);
    }
    if (want_f16) {
        from_device(y16, dy16, (size_t)tokens * y_stride * sizeof *y16);
    }
    RF_CHECK_UINT_EQ(
        count_bf16_misses(wf, x, with_bias ? bias : nullptr, rows, k, tokens, y_stride, y, y16), 0);
    free(y16);
    free(y);
    release(dpart);
    release(dy16);
    release(dy);
    release(dbias);
    release(dx16);
    release(dx);
    release(dw);
    free(bias);
    free(x);
    free(wb);
    free(wf);
}

RF_TEST(bf16_gemm_supports_bias_and_f16_output)
{
    require_gpu();
    check_gemm_bf16_epilogue(300, 512, 65, 1, true, true, true);
    check_gemm_bf16_epilogue(130, 256, 17, 1, true, false, true);
    check_gemm_bf16_epilogue(64, 768, 9, 3, true, true, true);
    check_gemm_bf16_epilogue(260, 512, 50, 2, false, false, true);
    /* k in multiples of 16 (not 256): Qwen4 ViT shapes and awkward sizes */
    check_gemm_bf16_epilogue(33, 16, 5, 1, true, true, true);
    check_gemm_bf16_epilogue(64, 48, 17, 1, true, false, true);
    check_gemm_bf16_epilogue(130, 240, 49, 1, false, true, false);
    check_gemm_bf16_epilogue(260, 272, 50, 2, true, true, true);
    check_gemm_bf16_epilogue(144, 1152, 52, 1, true, true, false);
    check_gemm_bf16_epilogue(64, 4304, 19, 2, true, true, true);
    uint8_t *w = to_device(nullptr, 512);
    uint16_t *x16 = to_device(nullptr, 256 * sizeof(uint16_t));
    const struct rf_q4_k_segment no_out = {.weights = w, .x16 = x16, .rows = 4};
    RF_CHECK(rf_gemm_bf16(&no_out, 256, 1, 1, nullptr, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_bf16(&no_out, 24, 1, 1, nullptr, nullptr) == hipErrorInvalidValue);
    release(x16);
    release(w);
}

/* Native BF16 WMMA GEMM (x_bf16 = true): full FP32 exponent range on inputs (past f16's 65504). */
static void check_gemm_bf16_native(uint32_t rows, uint32_t k, uint32_t tokens, uint32_t splits,
                                   bool with_bias, bool want_f32, bool want_f16, float x_scale)
{
    const size_t wn = (size_t)rows * k;
    const size_t xn = (size_t)tokens * k;
    const size_t y_stride = (size_t)rows + 5;
    float *wf = random_host(wn, 900 + rows, 1.0f);
    uint16_t *wb = host_alloc(wn * sizeof *wb);
    for (size_t i = 0; i < wn; i++) {
        wb[i] = float_to_bf16_bits(wf[i]);
        wf[i] = bf16_bits_to_float(wb[i]);
    }
    float *xf = random_host(xn, 901 + tokens, x_scale);
    uint16_t *xb = host_alloc(xn * sizeof *xb);
    for (size_t i = 0; i < xn; i++) {
        xb[i] = float_to_bf16_bits(xf[i]);
        xf[i] = bf16_bits_to_float(xb[i]);
    }
    float *bias = random_host(rows, 902 + rows, 2.0f);
    uint16_t *dw = to_device(wb, wn * sizeof *wb);
    uint16_t *dx = to_device(xb, xn * sizeof *xb);
    float *dbias = with_bias ? to_device(bias, rows * sizeof *bias) : nullptr;
    float *dy = want_f32 ? to_device(nullptr, (size_t)tokens * y_stride * sizeof(float)) : nullptr;
    uint16_t *dy16 =
        want_f16 ? to_device(nullptr, (size_t)tokens * y_stride * sizeof(uint16_t)) : nullptr;
    float *dpart =
        splits > 1 ? to_device(nullptr, (size_t)splits * tokens * rows * sizeof(float)) : nullptr;
    const struct rf_q4_k_segment seg = {.weights = (const uint8_t *)dw,
                                        .x16 = dx,
                                        .y = dy,
                                        .rows = rows,
                                        .y_stride = y_stride,
                                        .bias = dbias,
                                        .y16 = dy16,
                                        .x_bf16 = true};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, splits, dpart, nullptr)));
    float *y = want_f32 ? host_alloc((size_t)tokens * y_stride * sizeof *y) : nullptr;
    uint16_t *y16 = want_f16 ? host_alloc((size_t)tokens * y_stride * sizeof *y16) : nullptr;
    if (want_f32) {
        from_device(y, dy, (size_t)tokens * y_stride * sizeof *y);
    }
    if (want_f16) {
        from_device(y16, dy16, (size_t)tokens * y_stride * sizeof *y16);
    }
    RF_CHECK_UINT_EQ(
        count_bf16_misses(wf, xf, with_bias ? bias : nullptr, rows, k, tokens, y_stride, y, y16),
        0);
    free(y16);
    free(y);
    release(dpart);
    release(dy16);
    release(dy);
    release(dbias);
    release(dx);
    release(dw);
    free(bias);
    free(xb);
    free(xf);
    free(wb);
    free(wf);
}

RF_TEST(bf16_gemm_native_bf16_inputs)
{
    require_gpu();
    check_gemm_bf16_native(300, 512, 65, 1, true, true, true, 1.0f);
    check_gemm_bf16_native(130, 256, 17, 1, false, true, false, 1.0f);
    check_gemm_bf16_native(64, 768, 9, 3, true, true, true, 1.0f);
    /* Inputs past f16 max (65504) stay finite and match CPU reference (Pixtral layer 29). */
    check_gemm_bf16_native(128, 512, 19, 1, false, true, false, 2.0e5f);
    check_gemm_bf16_native(64, 272, 17, 2, true, true, false, 2.0e5f);
    /* k in multiples of 16 (Qwen4 ViT down: k = 4304) */
    check_gemm_bf16_native(33, 16, 5, 1, true, true, true, 1.0f);
    check_gemm_bf16_native(64, 4304, 19, 1, true, true, false, 1.0f);
    /* x_bf16 is rejected by non-BF16 GEMMs */
    uint8_t *w = to_device(nullptr, 1024);
    uint16_t *x16 = to_device(nullptr, 256 * sizeof(uint16_t));
    float *y = to_device(nullptr, 16 * sizeof(float));
    const struct rf_q4_k_segment bad = {
        .weights = w, .x16 = x16, .y = y, .rows = 4, .x_bf16 = true};
    RF_CHECK(rf_gemm_q4_k_segments(&bad, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q8_0(&bad, 256, 1, nullptr) == hipErrorInvalidValue);
    release(y);
    release(x16);
    release(w);
}

/* --- experts ------------------------------------------------------------------------------ */

enum {
    EXPERTS = 6,
    FF = 384, /* down takes k in 128s; partial row tiles are the dense test's */
    HIDDEN = 256,
    USED = 3
};

/* Random bytes with d (and dmin) set around real ones, blocks of block_bytes. */
static uint8_t *random_blocks(size_t blocks, size_t block_bytes, bool q4_k, uint64_t seed)
{
    if (q4_k) {
        return random_q4_k((uint32_t)blocks, RF_Q4_K_BLOCK_WEIGHTS, seed);
    }
    uint8_t *w = host_alloc(blocks * block_bytes);
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        for (size_t i = 2; i < block_bytes; i++) {
            w[b * block_bytes + i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.01f + 0.005f * uniform(&state, 1.0f));
        memcpy(w + b * block_bytes, &d, 2);
    }
    return w;
}

static void check_gemm_q8_0(size_t rows, size_t k, size_t tokens)
{
    const size_t row_bytes = (k / 32) * 34;
    uint8_t *w = random_blocks(rows * (k / 32), 34, false, 91);
    uint8_t *odd_host = host_alloc(rows * row_bytes + 2);
    memcpy(odd_host + 2, w, rows * row_bytes); /* 2-byte aligned only, as in a GGUF */
    float *x = random_host(tokens * k, 5, 2.0f);
    uint8_t *dw = to_device(odd_host, rows * row_bytes + 2);
    float *dx = to_device(x, tokens * k * sizeof(float));
    uint16_t *dx16 = to_device(nullptr, tokens * k * sizeof(uint16_t));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, k, (uint32_t)tokens, (uint32_t)k, dx16, k, nullptr)));
    float *dy = to_device(nullptr, tokens * rows * sizeof(float));
    const struct rf_q4_k_segment seg = {
        .weights = dw + 2, .x16 = dx16, .y = dy, .rows = (uint32_t)rows};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_q8_0(&seg, (uint32_t)k, (uint32_t)tokens, nullptr)));
    float *y = host_alloc(tokens * rows * sizeof *y);
    from_device(y, dy, tokens * rows * sizeof *y);
    float *row = host_alloc(k * sizeof *row);
    size_t misses = 0;
    for (size_t r = 0; r < rows; r++) {
        RF_CHECK(rf_dequantize(RF_Q8_0, w + r * row_bytes, (uint32_t)(k / 32), row));
        for (size_t t = 0; t < tokens; t++) {
            double want = 0.0;
            double size = 0.0;
            for (size_t i = 0; i < k; i++) {
                want += (double)row[i] * (double)x[t * k + i];
                size += fabs((double)row[i] * (double)x[t * k + i]);
            }
            misses += fabs((double)y[t * rows + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    struct rf_q4_k_segment odd = seg;
    odd.weights = dw + 1; /* not even 2-byte aligned */
    const hipError_t unaligned = rf_gemm_q8_0(&odd, (uint32_t)k, (uint32_t)tokens, nullptr);
    RF_CHECK_INT_EQ(unaligned, hipErrorInvalidValue);
    const hipError_t ragged = rf_gemm_q8_0(&seg, 288, (uint32_t)tokens, nullptr);
    RF_CHECK_INT_EQ(ragged, hipErrorInvalidValue);
    release(dw);
    release(dx16);
    release(dx);
    release(dy);
    free(odd_host);
    free(w);
    free(x);
    free(y);
    free(row);
}

/* Rows past a tile (300: 256 and 44), a single block of k, tokens past a tile (48) and few. */
RF_TEST(q8_0_gemm_matches_the_dequantized_product)
{
    require_gpu();
    check_gemm_q8_0(300, 768, 70);
    check_gemm_q8_0(24, 256, 9);
    check_gemm_q8_0(256, 1536, 1);
}

/* Random MXFP4 blocks, scales 2^-9 .. 2^-4 (ggml's halved E8M0: e 119 .. 124). */
static uint8_t *random_mxfp4(size_t blocks, uint64_t seed)
{
    const size_t bytes = blocks * 17;
    uint8_t *w = host_alloc(bytes);
    uint64_t state = seed;
    for (size_t i = 0; i < bytes; i++) { /* a block's scale byte, then its codes */
        const uint64_t r = splitmix64(&state);
        w[i] = (uint8_t)(i % 17 == 0 ? 119 + r % 6 : r);
    }
    return w;
}

/*
 * MXFP4 experts on the matrix instructions: 512 experts (the sort's most), 10 picks a token,
 * 300 rows (a tile and some), k 768; a token's input shared by its picks (per_row 10), then an
 * input for each pick (per_row 1). Within 1e-3 of the f32 product of the f16-rounded inputs.
 */
static void check_experts_mxfp4(uint32_t tokens, uint32_t per_row)
{
    enum : uint32_t {
        N_EXPERTS = 512,
        PICKS_A_TOKEN = 10,
        ROWS = 300,
        K = 768
    };
    const uint32_t picks = tokens * PICKS_A_TOKEN;
    int32_t *ids = host_alloc(picks * sizeof *ids);
    for (uint32_t p = 0; p < picks; p++) { /* distinct within a token */
        ids[p] = (int32_t)(((p / PICKS_A_TOKEN) * 37 + (p % PICKS_A_TOKEN) * 53) % N_EXPERTS);
    }
    const size_t row_bytes = (size_t)(K / 32) * 17;
    const size_t stride = (size_t)ROWS * row_bytes;
    uint8_t *w = random_mxfp4((size_t)N_EXPERTS * ROWS * (K / 32), 41);
    const uint32_t inputs = picks / per_row;
    float *x = random_host((size_t)inputs * K, 42, 1.0f);
    int32_t *d_ids = to_device(ids, picks * sizeof *ids);
    struct rf_moe_sorted *d_sorted = to_device(nullptr, sizeof *d_sorted);
    uint8_t *d_w = to_device(w, (size_t)N_EXPERTS * stride);
    float *d_x = to_device(x, (size_t)inputs * K * sizeof *x);
    uint16_t *d_x16 = to_device(nullptr, (size_t)inputs * K * sizeof(uint16_t));
    float *d_y = to_device(nullptr, (size_t)picks * ROWS * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, picks, N_EXPERTS, d_sorted, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(d_x, K, inputs, K, d_x16, K, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_moe_gemm_mxfp4(d_w, stride, ROWS, K, d_sorted, picks, per_row, d_x16, d_y, nullptr)));
    float *y = host_alloc((size_t)picks * ROWS * sizeof *y);
    from_device(y, d_y, (size_t)picks * ROWS * sizeof *y);
    float *row = host_alloc(K * sizeof *row);
    size_t misses = 0;
    for (uint32_t p = 0; p < picks; p++) {
        const float *xp = x + (size_t)(p / per_row) * K;
        for (uint32_t r = 0; r < ROWS; r++) {
            RF_CHECK(
                rf_dequantize(RF_MXFP4, w + (size_t)ids[p] * stride + r * row_bytes, K / 32, row));
            double want = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < K; i++) {
                const double xi = (double)rf_half_to_float(rf_float_to_half(xp[i]));
                want += (double)row[i] * xi;
                size += fabs((double)row[i] * xi);
            }
            misses += fabs((double)y[(size_t)p * ROWS + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    const hipError_t no_share =
        rf_moe_gemm_mxfp4(d_w, stride, ROWS, K, d_sorted, picks, 0, d_x16, d_y, nullptr);
    RF_CHECK_INT_EQ(no_share, hipErrorInvalidValue);
    const hipError_t too_many = rf_moe_sort(d_ids, picks, N_EXPERTS + 1, d_sorted, nullptr);
    RF_CHECK_INT_EQ(too_many, hipErrorInvalidValue);
    free(row);
    free(y);
    release(d_y);
    release(d_x16);
    release(d_x);
    release(d_w);
    release(d_sorted);
    release(d_ids);
    free(x);
    free(w);
    free(ids);
}

RF_TEST(mxfp4_expert_gemm_matches_the_dequantized_products)
{
    require_gpu();
    check_experts_mxfp4(7, 10);
    check_experts_mxfp4(7, 1);
    check_experts_mxfp4(60, 10);
}

/* Pick p of `tokens` tokens: expert (p * 5 + p / 7) % EXPERTS, so some experts get many. */
static int32_t *picks_for(uint32_t tokens)
{
    int32_t *ids = host_alloc((size_t)tokens * USED * sizeof *ids);
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t j = 0; j < USED; j++) {
            const uint32_t p = t * USED + j;
            ids[p] = (int32_t)((t % 2 == 0 ? j : (p * 5 + p / 7)) % EXPERTS);
            for (uint32_t i = 0; i < j; i++) { /* distinct within a token */
                if (ids[t * USED + i] == ids[p]) {
                    ids[p] = (ids[p] + 1) % EXPERTS;
                    i = (uint32_t)-1;
                }
            }
        }
    }
    return ids;
}

static void check_sorted(const struct rf_moe_sorted *sorted, const int32_t *ids, uint32_t picks)
{
    uint32_t seen = 0;
    for (uint32_t t = 0; t < sorted->n_tiles; t++) {
        RF_CHECK(sorted->tile_count[t] >= 1 && sorted->tile_count[t] <= RF_MOE_TILE);
        for (uint32_t i = 0; i < sorted->tile_count[t]; i++) {
            const uint32_t p = sorted->pick[sorted->tile_start[t] + i];
            RF_CHECK(p < picks && ids[p] == (int32_t)sorted->tile_expert[t]);
            RF_CHECK(i == 0 || p > sorted->pick[sorted->tile_start[t] + i - 1]);
            seen++;
        }
    }
    RF_CHECK_UINT_EQ(seen, picks);
}

/* gate+up with SITU, then down (Q8_0 or Q5_0), against the dequantized weights in doubles. */
static void check_experts(uint32_t tokens, bool q8)
{
    const uint32_t picks = tokens * USED;
    int32_t *ids = picks_for(tokens);
    const size_t gu_row = (size_t)(HIDDEN / RF_Q4_K_BLOCK_WEIGHTS) * RF_Q4_K_BLOCK_BYTES;
    const size_t gu_stride = (size_t)2 * FF * gu_row;
    uint8_t *gate_up = random_q4_k(EXPERTS * 2 * FF, HIDDEN, 7);
    const size_t down_bytes = q8 ? RF_Q8_0_BLOCK_BYTES : RF_Q5_0_BLOCK_BYTES;
    const size_t down_row = (FF / 32) * down_bytes;
    uint8_t *down = random_blocks((size_t)EXPERTS * HIDDEN * (FF / 32), down_bytes, false, 8);
    const size_t x_stride = HIDDEN + 8;
    float *x = random_host(tokens * x_stride, 9, 1.0f);
    const float beta = 4.0f;
    const float linear_beta = 25.0f;

    int32_t *d_ids = to_device(ids, picks * sizeof *ids);
    struct rf_moe_sorted *d_sorted = to_device(nullptr, sizeof *d_sorted);
    uint8_t *d_gu = to_device(gate_up, EXPERTS * gu_stride);
    uint8_t *d_down = to_device(down, (size_t)EXPERTS * HIDDEN * down_row);
    float *d_x = to_device(x, tokens * x_stride * sizeof *x);
    uint16_t *d_x16 = to_device(nullptr, (size_t)tokens * HIDDEN * sizeof(uint16_t));
    float *d_s = to_device(nullptr, (size_t)picks * FF * sizeof(float));
    uint16_t *d_s16 = to_device(nullptr, (size_t)picks * FF * sizeof(uint16_t));
    float *d_y = to_device(nullptr, (size_t)picks * HIDDEN * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, picks, EXPERTS, d_sorted, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(d_x, x_stride, tokens, HIDDEN, d_x16, HIDDEN, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_situ_q4_k(d_gu, gu_stride, FF, HIDDEN, d_sorted, picks, USED,
                                                d_x16, HIDDEN, beta, linear_beta, d_s, nullptr,
                                                nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_situ_q4_k(d_gu, gu_stride, FF, HIDDEN, d_sorted, picks, USED,
                                                d_x16, HIDDEN, beta, linear_beta, nullptr, d_s16,
                                                nullptr)));
    RF_CHECK(RF_HIP_CHECK((q8 ? rf_moe_gemm_q8_0 : rf_moe_gemm_q5_0)(
        d_down, HIDDEN * down_row, HIDDEN, FF, d_sorted, picks, d_s16, d_y, nullptr)));
    struct rf_moe_sorted *sorted = host_alloc(sizeof *sorted);
    uint16_t *x16 = host_alloc((size_t)tokens * HIDDEN * sizeof *x16);
    float *s = host_alloc((size_t)picks * FF * sizeof *s);
    uint16_t *s16 = host_alloc((size_t)picks * FF * sizeof *s16);
    float *y = host_alloc((size_t)picks * HIDDEN * sizeof *y);
    from_device(sorted, d_sorted, sizeof *sorted);
    from_device(x16, d_x16, (size_t)tokens * HIDDEN * sizeof *x16);
    from_device(s, d_s, (size_t)picks * FF * sizeof *s);
    from_device(s16, d_s16, (size_t)picks * FF * sizeof *s16);
    from_device(y, d_y, (size_t)picks * HIDDEN * sizeof *y);
    check_sorted(sorted, ids, picks);
    size_t wrong = 0; /* f16 bits other than the host's rounding of x and of s */
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < HIDDEN; i++) {
            wrong += x16[(size_t)t * HIDDEN + i] != rf_float_to_half(x[t * x_stride + i]);
        }
    }
    for (size_t i = 0; i < (size_t)picks * FF; i++) {
        wrong += s16[i] != rf_float_to_half(s[i]);
    }
    RF_CHECK_UINT_EQ(wrong, 0);

    float *row = host_alloc((HIDDEN + FF) * sizeof *row); /* a gate or a down row */
    float *up_row = host_alloc(HIDDEN * sizeof *up_row);
    size_t misses = 0;
    for (uint32_t p = 0; p < picks; p++) {
        const uint8_t *e = gate_up + (size_t)ids[p] * gu_stride;
        const float *xp = x + (p / USED) * x_stride;
        for (uint32_t j = 0; j < FF; j++) {
            RF_CHECK(rf_dequantize(RF_Q4_K, e + j * gu_row, HIDDEN / 256, row));
            RF_CHECK(rf_dequantize(RF_Q4_K, e + (FF + j) * gu_row, HIDDEN / 256, up_row));
            double g = 0.0;
            double u = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < HIDDEN; i++) {
                g += (double)row[i] * (double)xp[i];
                u += (double)up_row[i] * (double)xp[i];
                size +=
                    fabs((double)row[i] * (double)xp[i]) + fabs((double)up_row[i] * (double)xp[i]);
            }
            const double want = (double)rf_situ((float)g, (float)u, beta, linear_beta);
            /* situ's slope is at most ~2 in each input here */
            misses += fabs((double)s[(size_t)p * FF + j] - want) > 4e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    for (uint32_t p = 0; p < picks; p++) {
        const uint8_t *e = down + (size_t)ids[p] * HIDDEN * down_row;
        for (uint32_t r = 0; r < HIDDEN; r++) {
            RF_CHECK(rf_dequantize(q8 ? RF_Q8_0 : RF_Q5_0, e + r * down_row, FF / 32, row));
            double want = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < FF; i++) {
                want += (double)row[i] * (double)s[(size_t)p * FF + i];
                size += fabs((double)row[i] * (double)s[(size_t)p * FF + i]);
            }
            misses += fabs((double)y[(size_t)p * HIDDEN + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(up_row);
    free(row);
    free(y);
    free(s16);
    free(s);
    free(x16);
    free(sorted);
    release(d_y);
    release(d_s16);
    release(d_s);
    release(d_x16);
    release(d_x);
    release(d_down);
    release(d_gu);
    release(d_sorted);
    release(d_ids);
    free(x);
    free(down);
    free(gate_up);
    free(ids);
}

RF_TEST(expert_gemms_match_the_dequantized_products)
{
    require_gpu();
    check_experts(1, true);
    check_experts(40, true); /* experts with more than a tile of picks */
    check_experts(40, false);
    check_experts(200, false);
}

/* Q6_K blocks of random quants and scales, d around a real one. */
static uint8_t *random_q6_k(size_t blocks, uint64_t seed)
{
    const size_t bytes = blocks * RF_Q6_K_BLOCK_BYTES;
    uint8_t *w = host_alloc(bytes);
    uint64_t state = seed;
    for (size_t at = 0; at + RF_Q6_K_BLOCK_BYTES <= bytes; at += RF_Q6_K_BLOCK_BYTES) {
        for (size_t i = 0; i < RF_Q6_K_BLOCK_BYTES - 2; i++) {
            w[at + i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.0005f + 0.0002f * uniform(&state, 1.0f));
        memcpy(w + at + RF_Q6_K_BLOCK_BYTES - 2, &d, 2);
    }
    return w;
}

enum {
    Q4_FF = 512 /* Qwen4's experts: gate and up of their own, down of k 512 in Q4_K or Q6_K */
};

/* Qwen4's experts: gate and up (Q4_K, separate) with SwiGLU, then down (Q4_K or Q6_K),
 * against the dequantized weights in doubles. */
static void check_qwen4_experts(uint32_t tokens, bool down_q6_k)
{
    const uint32_t picks = tokens * USED;
    int32_t *ids = picks_for(tokens);
    const size_t gu_row = (size_t)(HIDDEN / RF_Q4_K_BLOCK_WEIGHTS) * RF_Q4_K_BLOCK_BYTES;
    const size_t gu_stride = (size_t)Q4_FF * gu_row;
    uint8_t *gate = random_q4_k(EXPERTS * Q4_FF, HIDDEN, 17);
    uint8_t *up = random_q4_k(EXPERTS * Q4_FF, HIDDEN, 18);
    const enum rf_qtype down_type = down_q6_k ? RF_Q6_K : RF_Q4_K;
    const size_t down_blocks = (size_t)EXPERTS * HIDDEN * (Q4_FF / 256);
    uint8_t *down =
        down_q6_k ? random_q6_k(down_blocks, 19) : random_q4_k(EXPERTS * HIDDEN, Q4_FF, 19);
    const size_t down_row = rf_qtype_row_bytes(down_type, Q4_FF);
    float *x = random_host((size_t)tokens * HIDDEN, 20, 1.0f);

    int32_t *d_ids = to_device(ids, picks * sizeof *ids);
    struct rf_moe_sorted *d_sorted = to_device(nullptr, sizeof *d_sorted);
    uint8_t *d_gate = to_device(gate, EXPERTS * gu_stride);
    uint8_t *d_up = to_device(up, EXPERTS * gu_stride);
    uint8_t *d_down = to_device(down, (size_t)EXPERTS * HIDDEN * down_row);
    float *d_x = to_device(x, (size_t)tokens * HIDDEN * sizeof *x);
    uint16_t *d_x16 = to_device(nullptr, (size_t)tokens * HIDDEN * sizeof(uint16_t));
    uint16_t *d_s16 = to_device(nullptr, (size_t)picks * Q4_FF * sizeof(uint16_t));
    float *d_y = to_device(nullptr, (size_t)picks * HIDDEN * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, picks, EXPERTS, d_sorted, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(d_x, HIDDEN, tokens, HIDDEN, d_x16, HIDDEN, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_swiglu_q4_k(d_gate, d_up, gu_stride, Q4_FF, HIDDEN, d_sorted,
                                                  picks, USED, d_x16, HIDDEN, d_s16, nullptr)));
    RF_CHECK(RF_HIP_CHECK((down_q6_k ? rf_moe_gemm_q6_k : rf_moe_gemm_q4_k)(
        d_down, HIDDEN * down_row, HIDDEN, Q4_FF, d_sorted, picks, d_s16, d_y, nullptr)));
    uint16_t *s16 = host_alloc((size_t)picks * Q4_FF * sizeof *s16);
    float *y = host_alloc((size_t)picks * HIDDEN * sizeof *y);
    from_device(s16, d_s16, (size_t)picks * Q4_FF * sizeof *s16);
    from_device(y, d_y, (size_t)picks * HIDDEN * sizeof *y);

    float *row = host_alloc(Q4_FF * sizeof *row);
    float *up_row = host_alloc(HIDDEN * sizeof *up_row);
    float *s = host_alloc((size_t)picks * Q4_FF * sizeof *s); /* the device's, as floats */
    size_t misses = 0;
    for (uint32_t p = 0; p < picks; p++) {
        const float *xp = x + (size_t)(p / USED) * HIDDEN;
        for (uint32_t j = 0; j < Q4_FF; j++) {
            const size_t at = (size_t)ids[p] * gu_stride + j * gu_row;
            RF_CHECK(rf_dequantize(RF_Q4_K, gate + at, HIDDEN / 256, row));
            RF_CHECK(rf_dequantize(RF_Q4_K, up + at, HIDDEN / 256, up_row));
            double g = 0.0;
            double u = 0.0;
            double gs = 0.0;
            double us = 0.0;
            for (uint32_t i = 0; i < HIDDEN; i++) {
                g += (double)row[i] * (double)xp[i];
                u += (double)up_row[i] * (double)xp[i];
                gs += fabs((double)row[i] * (double)xp[i]);
                us += fabs((double)up_row[i] * (double)xp[i]);
            }
            const double want = g / (1.0 + exp(-g)) * u;
            s[(size_t)p * Q4_FF + j] = rf_half_to_float(s16[(size_t)p * Q4_FF + j]);
            /* silu's slope is at most ~1.1; then the f16 output */
            const double bound = 2e-3 * (gs * fabs(u) + (fabs(g) + 1.0) * us) + 1e-3 * fabs(want);
            misses += fabs((double)s[(size_t)p * Q4_FF + j] - want) > bound;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    for (uint32_t p = 0; p < picks; p++) {
        const uint8_t *e = down + (size_t)ids[p] * HIDDEN * down_row;
        for (uint32_t r = 0; r < HIDDEN; r++) {
            RF_CHECK(rf_dequantize(down_type, e + r * down_row, Q4_FF / 256, row));
            double want = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < Q4_FF; i++) {
                want += (double)row[i] * (double)s[(size_t)p * Q4_FF + i];
                size += fabs((double)row[i] * (double)s[(size_t)p * Q4_FF + i]);
            }
            misses += fabs((double)y[(size_t)p * HIDDEN + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(s);
    free(up_row);
    free(row);
    free(y);
    free(s16);
    release(d_y);
    release(d_s16);
    release(d_x16);
    release(d_x);
    release(d_down);
    release(d_up);
    release(d_gate);
    release(d_sorted);
    release(d_ids);
    free(x);
    free(down);
    free(up);
    free(gate);
    free(ids);
}

RF_TEST(qwen4_expert_gemms_match_the_dequantized_products)
{
    require_gpu();
    check_qwen4_experts(1, false);
    check_qwen4_experts(40, false); /* experts with more than a tile of picks */
    check_qwen4_experts(40, true);
    check_qwen4_experts(130, true);
}

/* BF16 rows x k (random values, as bf16 bits) times tokens inputs, in `splits` parts of k. */
static void check_gemm_bf16(uint32_t rows, uint32_t k, uint32_t tokens, uint32_t splits)
{
    uint16_t *w = host_alloc((size_t)rows * k * sizeof *w);
    uint64_t state = 31;
    for (size_t i = 0; i < (size_t)rows * k; i++) {
        const float v = uniform(&state, 0.5f);
        uint32_t bits = 0;
        memcpy(&bits, &v, sizeof bits);
        w[i] = (uint16_t)(bits >> 16U);
    }
    float *x = random_host((size_t)tokens * k, 32, 2.0f);
    uint16_t *dw = to_device(w, (size_t)rows * k * sizeof *w);
    float *dx = to_device(x, (size_t)tokens * k * sizeof *x);
    uint16_t *dx16 = to_device(nullptr, (size_t)tokens * k * sizeof(uint16_t));
    float *dy = to_device(nullptr, (size_t)tokens * rows * sizeof(float));
    float *partial = to_device(nullptr, (size_t)splits * tokens * rows * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, k, tokens, k, dx16, k, nullptr)));
    const struct rf_q4_k_segment seg = {
        .weights = (const uint8_t *)(const void *)dw, .x16 = dx16, .y = dy, .rows = rows};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, splits, partial, nullptr)));
    float *y = host_alloc((size_t)tokens * rows * sizeof *y);
    from_device(y, dy, (size_t)tokens * rows * sizeof *y);
    size_t misses = 0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t t = 0; t < tokens; t++) {
            double want = 0.0;
            double size = 0.0;
            for (size_t i = 0; i < k; i++) {
                const uint32_t bits = (uint32_t)w[r * k + i] << 16U;
                float wi = 0.0f;
                memcpy(&wi, &bits, sizeof wi);
                want += (double)wi * (double)x[t * k + i];
                size += fabs((double)wi * (double)x[t * k + i]);
            }
            misses += fabs((double)y[t * rows + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    RF_CHECK(rf_gemm_bf16(&seg, k, tokens, k / 256 + 1, partial, nullptr) ==
             hipErrorInvalidValue); /* more parts than blocks */
    RF_CHECK(rf_gemm_bf16(&seg, k, tokens, 2, nullptr, nullptr) == hipErrorInvalidValue);
    release(partial);
    release(dy);
    release(dx16);
    release(dx);
    release(dw);
    free(y);
    free(x);
    free(w);
}

RF_TEST(bf16_gemm_matches_the_product)
{
    require_gpu();
    check_gemm_bf16(300, 256, 50, 1);
    check_gemm_bf16(260, 2048, 70, 8); /* the mixers' down, cut */
    check_gemm_bf16(30, 1536, 9, 5);   /* parts of unequal length */
}

/* rf_moe_sort against a host listing: picks expert by expert, each in pick order, cut into
 * tiles of RF_MOE_TILE; ids outside 0 .. n_experts - 1 dropped. */
/* rf_moe_sort's result for ids, on the host; returns the picks listed. */
static uint32_t sort_reference(const int32_t *ids, uint32_t picks, uint32_t n_experts,
                               struct rf_moe_sorted *want)
{
    uint32_t listed = 0;
    uint32_t tiles = 0;
    for (uint32_t x = 0; x < n_experts; x++) {
        const uint32_t first = listed;
        for (uint32_t p = 0; p < picks; p++) {
            if (ids[p] == (int32_t)x) {
                want->pick[listed++] = p;
            }
        }
        for (uint32_t at = first; at < listed; at += RF_MOE_TILE) {
            want->tile_start[tiles] = at;
            want->tile_count[tiles] = listed - at < RF_MOE_TILE ? listed - at : RF_MOE_TILE;
            want->tile_expert[tiles++] = x;
        }
    }
    want->n_tiles = tiles;
    return listed;
}

static void check_sort(uint32_t picks, uint32_t n_experts, uint64_t seed)
{
    int32_t *ids = host_alloc(picks * sizeof *ids);
    uint64_t r = seed;
    for (uint32_t p = 0; p < picks; p++) {
        r = r * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t v = (uint32_t)(r >> 33);
        ids[p] = (int32_t)(v % n_experts * (v / 7 % n_experts) / n_experts); /* skewed low */
        if (v % 97 == 0) { /* about 1 in 97 out of range */
            ids[p] = v % 2 == 0 ? -1 : (int32_t)n_experts;
        }
    }
    struct rf_moe_sorted *want = host_alloc(sizeof *want);
    const uint32_t listed = sort_reference(ids, picks, n_experts, want);
    int32_t *d_ids = to_device(ids, picks * sizeof *ids);
    struct rf_moe_sorted *d_sorted = to_device(nullptr, sizeof *d_sorted);
    struct rf_moe_sorted *sorted = host_alloc(sizeof *sorted);
    if (RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, picks, n_experts, d_sorted, nullptr)))) {
        from_device(sorted, d_sorted, sizeof *sorted);
        RF_CHECK_UINT_EQ(sorted->n_tiles, want->n_tiles);
        size_t bad = 0;
        for (uint32_t t = 0; t < want->n_tiles && t < sorted->n_tiles; t++) {
            bad += sorted->tile_start[t] != want->tile_start[t] ||
                   sorted->tile_count[t] != want->tile_count[t] ||
                   sorted->tile_expert[t] != want->tile_expert[t];
        }
        for (uint32_t i = 0; i < listed; i++) {
            bad += sorted->pick[i] != want->pick[i];
        }
        if (bad != 0) {
            printf("    %u picks, %u experts\n", picks, n_experts);
        }
        RF_CHECK_UINT_EQ(bad, 0);
    }
    free(sorted);
    release(d_sorted);
    release(d_ids);
    free(want);
    free(ids);
}

RF_TEST(expert_sort_lists_each_experts_picks_in_order)
{
    require_gpu();
    check_sort(16384, 128, 1); /* a 2048-token prefill: 8 threads an expert */
    check_sort(16384, 256, 2); /* the most experts: 4 threads each */
    check_sort(1000, 200, 3);  /* 5 threads an expert, 24 idle */
    check_sort(5, 3, 4);       /* fewer picks than segments */
    check_sort(9001, 1, 5);
    check_sort(777, 7, 6);
}

/* --- prefill attention ---------------------------------------------------------------------- */

struct flash_case {
    uint32_t queries;
    uint32_t keys; /* the first query's */
    uint32_t window;
    bool ring;
    bool gate;
};

enum {
    F_HEADS = 6,
    F_KV = 2,
    F_D = RF_INKLING_HEAD_DIM,
    F_REL = 16,
    F_EXTENT = 256
};

/* The inputs of a prefill attention case, on the host. */
struct flash_inputs {
    const float *q;
    const float *k;
    const float *v;
    const float *rel_bias;
    const float *rel;
    const float *sink;
    float scale;
};

/* Query qh's logit for key j at distance dist (rf_ops.h), in doubles. */
static double reference_logit(const struct flash_inputs *in, size_t qh, size_t g, uint32_t j,
                              uint32_t dist)
{
    const float *kj = in->k + ((size_t)j * F_KV + g) * F_D;
    double dot = 0.0;
    for (uint32_t d = 0; d < F_D; d++) {
        dot += (double)in->q[qh * F_D + d] * (double)kj[d];
    }
    double bias = 0.0;
    for (uint32_t r = 0; dist < F_EXTENT && r < F_REL; r++) {
        bias += (double)in->rel_bias[(size_t)dist * F_REL + r] * (double)in->rel[qh * F_REL + r];
    }
    return dot * (double)in->scale + bias - (double)in->sink[qh];
}

/* rf_inkling_attention's definition (rf_ops.h) in doubles, for query t and head h. */
static void attention_reference(const struct flash_case *c, const struct flash_inputs *in,
                                uint32_t t, uint32_t h, double *out)
{
    const uint32_t pos = c->keys - 1 + t;
    const uint32_t lo = c->window > 0 && pos >= c->window ? pos + 1 - c->window : 0;
    const size_t qh = (size_t)t * F_HEADS + h;
    const size_t g = h / 3;
    double m = 0.0; /* the sink's zero logit */
    for (uint32_t j = lo; j <= pos; j++) {
        const double l = reference_logit(in, qh, g, j, pos - j);
        m = l > m ? l : m;
    }
    double sum = exp(-m);
    for (uint32_t d = 0; d < F_D; d++) {
        out[d] = 0.0;
    }
    for (uint32_t j = lo; j <= pos; j++) {
        const double e = exp(reference_logit(in, qh, g, j, pos - j) - m);
        sum += e;
        const float *vj = in->v + ((size_t)j * F_KV + g) * F_D;
        for (uint32_t d = 0; d < F_D; d++) {
            out[d] += e * (double)vj[d];
        }
    }
    for (uint32_t d = 0; d < F_D; d++) {
        out[d] /= sum;
    }
}

/* The largest differences of out and gated (gate null: none) from the definition. */
static void flash_errors(const struct flash_case *c, const struct flash_inputs *in,
                         const float *out, const float *gate, const float *gated, double *worst,
                         double *worst_gated)
{
    double want[F_D];
    *worst = 0.0;
    *worst_gated = 0.0;
    for (uint32_t t = 0; t < c->queries; t++) {
        for (uint32_t h = 0; h < F_HEADS; h++) {
            attention_reference(c, in, t, h, want);
            for (uint32_t d = 0; d < F_D; d++) {
                const size_t at = ((size_t)t * F_HEADS + h) * F_D + d;
                const double e = fabs((double)out[at] - want[d]);
                *worst = e > *worst ? e : *worst;
                if (gate != nullptr) {
                    const double g = want[d] / (1.0 + exp(-(double)gate[at]));
                    const double eg = fabs((double)gated[at] - g);
                    *worst_gated = eg > *worst_gated ? eg : *worst_gated;
                }
            }
        }
    }
}

static void check_flash(struct flash_case c)
{
    const uint32_t total = c.keys + c.queries - 1;
    const uint32_t rows = c.ring ? c.window + c.queries - 1 : total;
    const size_t q_n = (size_t)F_HEADS * F_D;
    const size_t kv_n = (size_t)F_KV * F_D;
    /* keys and values as f16, and the same values as floats for the reference */
    float *k = random_host(total * kv_n, 1, 1.0f);
    float *v = random_host(total * kv_n, 2, 1.0f);
    uint16_t *k_rows = host_alloc(rows * kv_n * sizeof(uint16_t));
    uint16_t *v_rows = host_alloc(rows * kv_n * sizeof(uint16_t));
    for (uint32_t p = 0; p < total; p++) {
        for (size_t i = 0; i < kv_n; i++) {
            const size_t at = (size_t)p * kv_n + i;
            const size_t row = (size_t)(p % rows) * kv_n + i;
            k_rows[row] = rf_float_to_half(k[at]);
            v_rows[row] = rf_float_to_half(v[at]);
            k[at] = rf_half_to_float(k_rows[row]);
            v[at] = rf_half_to_float(v_rows[row]);
        }
    }
    float *q = random_host(c.queries * q_n, 3, 1.0f);
    float *rel = random_host((size_t)c.queries * F_HEADS * F_REL, 4, 1.0f);
    float *rel_bias = random_host((size_t)F_EXTENT * F_REL, 5, 0.5f);
    float *sink = random_host((size_t)c.queries * F_HEADS, 6, 1.0f);
    float *gate = random_host(c.queries * q_n, 7, 2.0f);
    const float scale = 0.25f;
    uint16_t *dk = to_device(k_rows, rows * kv_n * sizeof(uint16_t));
    uint16_t *dv = to_device(v_rows, rows * kv_n * sizeof(uint16_t));
    float *dq = to_device(q, c.queries * q_n * sizeof(float));
    float *drel = to_device(rel, (size_t)c.queries * F_HEADS * F_REL * sizeof(float));
    float *dbias = to_device(rel_bias, (size_t)F_EXTENT * F_REL * sizeof(float));
    float *dsink = to_device(sink, (size_t)c.queries * F_HEADS * sizeof(float));
    float *dgate = to_device(gate, c.queries * q_n * sizeof(float));
    float *dout = to_device(nullptr, c.queries * q_n * sizeof(float));
    float *dgated = to_device(nullptr, c.queries * q_n * sizeof(float));
    const struct rf_inkling_attention_args a = {.q = dq,
                                                .k_cache = dk,
                                                .v_cache = dv,
                                                .n_keys = c.keys,
                                                .n_head = F_HEADS,
                                                .n_head_kv = F_KV,
                                                .window = c.window,
                                                .rel_bias = dbias,
                                                .rel = drel,
                                                .n_rel = F_REL,
                                                .extent = F_EXTENT,
                                                .sink = dsink,
                                                .scale = scale,
                                                .out = dout,
                                                .gate = c.gate ? dgate : nullptr,
                                                .gated = c.gate ? dgated : nullptr,
                                                .n_queries = c.queries,
                                                .ring = c.ring ? rows : 0};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_attention_prefill(&a, nullptr)));
    float *out = host_alloc(c.queries * q_n * sizeof(float));
    float *gated = host_alloc(c.queries * q_n * sizeof(float));
    from_device(out, dout, c.queries * q_n * sizeof(float));
    from_device(gated, dgated, c.queries * q_n * sizeof(float));
    if (c.gate) { /* gated as f16 alone: the same values, rounded */
        uint16_t *dgated16 = to_device(nullptr, c.queries * q_n * sizeof(uint16_t));
        struct rf_inkling_attention_args b = a;
        b.out = nullptr;
        b.gated = nullptr;
        b.gated16 = dgated16;
        RF_CHECK(RF_HIP_CHECK(rf_inkling_attention_prefill(&b, nullptr)));
        uint16_t *gated16 = host_alloc(c.queries * q_n * sizeof(uint16_t));
        from_device(gated16, dgated16, c.queries * q_n * sizeof(uint16_t));
        size_t wrong = 0;
        for (size_t i = 0; i < c.queries * q_n; i++) {
            wrong += gated16[i] != rf_float_to_half(gated[i]);
        }
        RF_CHECK_UINT_EQ(wrong, 0);
        free(gated16);
        release(dgated16);
    }
    const struct flash_inputs in = {
        .q = q, .k = k, .v = v, .rel_bias = rel_bias, .rel = rel, .sink = sink, .scale = scale};
    double worst = 0.0;
    double worst_gated = 0.0;
    flash_errors(&c, &in, out, c.gate ? gate : nullptr, gated, &worst, &worst_gated);
    /* values up to 1; q and the weights rounded to f16 */
    RF_CHECK(worst < 1e-3);
    RF_CHECK(worst_gated < 1e-3);
    if (worst >= 1e-3 || worst_gated >= 1e-3) {
        (void)fprintf(stderr, "flash %u queries at %u keys, window %u: worst %g, gated %g\n",
                      c.queries, c.keys, c.window, worst, worst_gated);
    }
    void *device[] = {dk, dv, dq, drel, dbias, dsink, dgate, dout, dgated};
    for (size_t i = 0; i < sizeof device / sizeof device[0]; i++) {
        release(device[i]);
    }
    void *host[] = {k, v, k_rows, v_rows, q, rel, rel_bias, sink, gate, out, gated};
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++) {
        free(host[i]);
    }
}

RF_TEST(prefill_attention_matches_the_definition)
{
    require_gpu();
    const struct flash_case cases[] = {
        {.queries = 37, .keys = 1},                  /* from position 0 */
        {.queries = 100, .keys = 600, .gate = true}, /* past the bias's extent */
        {.queries = 70, .keys = 900, .window = 300}, /* the window inside a tile */
        {.queries = 65, .keys = 1500, .window = 1024, .ring = true, .gate = true},
        {.queries = 5, .keys = 20}, /* fewer than a tile */
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        check_flash(cases[i]);
    }
}

static void expect_refused(hipError_t e)
{
    RF_CHECK_INT_EQ(e, hipErrorInvalidValue);
}

RF_TEST(prefill_attention_refuses_bad_arguments)
{
    require_gpu();
    float x = 0.0f;
    uint16_t h = 0;
    const struct rf_inkling_attention_args ok = {.q = &x,
                                                 .k_cache = &h,
                                                 .v_cache = &h,
                                                 .n_keys = 10,
                                                 .n_head = F_HEADS,
                                                 .n_head_kv = F_KV,
                                                 .rel_bias = &x,
                                                 .rel = &x,
                                                 .n_rel = F_REL,
                                                 .sink = &x,
                                                 .out = &x,
                                                 .n_queries = 40};
    struct rf_inkling_attention_args a = ok;
    a.n_head = F_HEADS + 1; /* not 3 query heads a KV head */
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.n_rel = F_REL + 1;
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.window = 16;
    a.ring = 16 + 38; /* holds 39 queries */
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.n_keys = 0;
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.scores = &x; /* not two-tier */
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.out = nullptr; /* no output at all */
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
    a = ok;
    a.gated16 = &h; /* without a gate */
    expect_refused(rf_inkling_attention_prefill(&a, nullptr));
}

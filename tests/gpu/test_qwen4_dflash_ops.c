/*
 * GPU tier: what Qwen4's DFlash2 drafter adds to the kernels (rf_qwen4_ops.h: the k largest
 * logits, the block's convolution, the positions a windowed attention sees) against CPU
 * references written here, on awkward sizes.
 */

#include "rf_dflash_ops.h"
#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash.h"
#include "rf_qwen4_ops.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Uniform in [-scale, scale). */
static float gen_float(struct rf_gen *g, float scale)
{
    const double unit = (double)(rf_gen_u64(g) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

/* Zeroed host memory; a test cannot go on without it, so failure aborts. */
static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        (void)fputs("test_qwen4_dflash_ops: out of memory\n", stderr);
        abort();
    }
    return p;
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* A device copy of host bytes (or zeroed device memory, host null). Failure aborts. */
static void *upload(const void *host, size_t bytes)
{
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, bytes > 0 ? bytes : 1)) ||
        (host != nullptr && bytes > 0 &&
         !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice))) ||
        (host == nullptr && !RF_HIP_CHECK(hipMemset(device, 0, bytes > 0 ? bytes : 1)))) {
        (void)fputs("test_qwen4_dflash_ops: cannot upload to the GPU\n", stderr);
        abort();
    }
    return device;
}

static bool download(void *host, const void *device, size_t bytes)
{
    return RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) &&
           RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost)));
}

static void release(void *device)
{
    if (device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(device));
    }
}

static uint32_t float_bits(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

static bool same_bits(float a, float b)
{
    return float_bits(a) == float_bits(b);
}

/* ------------------------------------------------ the k largest */

/* The k largest of n logits by a scan, the lower index first among equals, NaNs passed over;
 * -1 and -inf where there are no more. */
static void scan_top_k(const float *l, uint32_t n, uint32_t k, int32_t *ids, float *values)
{
    bool *taken = zalloc(n);
    for (uint32_t u = 0; u < k; u++) {
        int64_t best = -1;
        for (uint32_t i = 0; i < n; i++) {
            if (!taken[i] && !isnan(l[i]) && (best < 0 || l[i] > l[best])) {
                best = i;
            }
        }
        ids[u] = (int32_t)best;
        values[u] = best < 0 ? -INFINITY : l[best];
        if (best >= 0) {
            taken[best] = true;
        }
    }
    free(taken);
}

enum {
    TOP_ROWS = 3 /* the most rows a case here asks for */
};

/* rf_top_k of `rows` rows of n logits, stride apart, against the scan. */
static void check_top_k(const float *l, uint32_t n, uint32_t rows, size_t stride, uint32_t k)
{
    RF_REQUIRE(rows <= TOP_ROWS && k <= RF_TOP_K_MAX);
    int32_t ids[TOP_ROWS * RF_TOP_K_MAX] = {0};
    float values[TOP_ROWS * RF_TOP_K_MAX] = {0};
    float *d_l = upload(l, (rows > 0 ? (rows - 1) * stride + n : 0) * sizeof *l);
    float *d_scratch = upload(nullptr, (size_t)RF_TOP_K_SCRATCH * rows * sizeof(float));
    int32_t *d_ids = upload(nullptr, (size_t)rows * k * sizeof(int32_t));
    float *d_values = upload(nullptr, (size_t)rows * k * sizeof(float));
    if (RF_CHECK(
            RF_HIP_CHECK(rf_top_k(d_l, n, rows, stride, k, d_scratch, d_ids, d_values, nullptr))) &&
        download(ids, d_ids, (size_t)rows * k * sizeof *ids) &&
        download(values, d_values, (size_t)rows * k * sizeof *values)) {
        for (uint32_t r = 0; r < rows; r++) {
            int32_t want_ids[RF_TOP_K_MAX];
            float want[RF_TOP_K_MAX];
            scan_top_k(l + r * stride, n, k, want_ids, want);
            for (uint32_t u = 0; u < k; u++) {
                const size_t at = (size_t)r * k + u;
                if (!RF_CHECK(ids[at] == want_ids[u] && same_bits(values[at], want[u]))) {
                    printf("  n %u k %u row %u pick %u: %d (%g), want %d (%g)\n", n, k, r, u,
                           ids[at], (double)values[at], want_ids[u], (double)want[u]);
                    break;
                }
            }
        }
    }
    release(d_l);
    release(d_scratch);
    release(d_ids);
    release(d_values);
}

RF_TEST(top_k_is_the_largest_in_order_the_lower_index_first)
{
    require_gpu();
    enum {
        VOCAB = 248320, /* not a whole number of stretches */
        ROWS = TOP_ROWS,
        STRIDE = VOCAB + 13,
    };
    struct rf_gen gen = {.state = 7, .size = 100};
    float *l = zalloc((size_t)ROWS * STRIDE * sizeof *l);
    for (size_t i = 0; i < (size_t)ROWS * STRIDE; i++) {
        l[i] = gen_float(&gen, 8.0f);
    }
    check_top_k(l, VOCAB, ROWS, STRIDE, 16);
    check_top_k(l, VOCAB, ROWS, STRIDE, 32);
    check_top_k(l, VOCAB, 1, STRIDE, 1);
    check_top_k(l, VOCAB, ROWS, STRIDE, 5);
    /* equals in one thread's logits, across threads, across stretches and at the row's end; a
     * NaN and an infinity above them all; more equals than k */
    float *row = l + STRIDE;
    row[1000] = 30.0f;
    row[1000 + 256] = 30.0f;
    row[1001] = 30.0f;
    row[200000] = 30.0f;
    row[VOCAB - 1] = 30.0f;
    row[5] = NAN;
    row[77777] = INFINITY;
    row[4095] = 29.0f;
    row[4096] = 29.0f;
    check_top_k(l, VOCAB, ROWS, STRIDE, 16);
    for (uint32_t i = 0; i < 40; i++) {
        l[2 * STRIDE + 6000 + 3 * i] = 50.0f;
    }
    check_top_k(l, VOCAB, ROWS, STRIDE, 16);
    /* the largest all in one stretch, and all in one thread's share of it */
    for (uint32_t i = 0; i < 20; i++) {
        l[8192 + i] = 60.0f + (float)i;
        l[STRIDE + 12288 + 256 * (i % 16)] = 70.0f + (float)i;
    }
    check_top_k(l, VOCAB, ROWS, STRIDE, 16);
    /* few logits: fewer than k, than the threads, than a stretch, and a stretch and one */
    check_top_k(l, 0, 2, STRIDE, 16);
    check_top_k(l, 1, 2, STRIDE, 16);
    check_top_k(l, 7, 2, STRIDE, 16);
    check_top_k(l, 16, 2, STRIDE, 16);
    check_top_k(l, 300, 2, STRIDE, 16);
    check_top_k(l, 4096, 2, STRIDE, 16);
    check_top_k(l, 4097, 2, STRIDE, 16);
    /* negative infinities are numbers; NaNs are not */
    for (uint32_t i = 0; i < 12; i++) {
        l[i] = i % 3 == 0 ? NAN : -INFINITY;
    }
    check_top_k(l, 12, 1, STRIDE, 16);
    /* the most it takes: every stretch whole */
    static_assert((size_t)RF_TOP_K_MAX_N <= (size_t)ROWS * STRIDE);
    check_top_k(l, RF_TOP_K_MAX_N, 1, STRIDE, 16);
    free(l);
}

RF_TEST(top_k_refuses_what_it_cannot_hold)
{
    require_gpu();
    float *d = upload(nullptr, 64 * sizeof(float));
    float *d_scratch = upload(nullptr, (size_t)RF_TOP_K_SCRATCH * sizeof(float));
    int32_t *d_ids = upload(nullptr, 64 * sizeof(int32_t));
    RF_CHECK(rf_top_k(d, 64, 1, 64, 0, d_scratch, d_ids, d, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_top_k(d, 64, 1, 64, RF_TOP_K_MAX + 1, d_scratch, d_ids, d, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_top_k(d, RF_TOP_K_MAX_N + 1, 1, 64, 4, d_scratch, d_ids, d, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_top_k(d, 64, 0, 64, 4, d_scratch, d_ids, d, nullptr) == hipSuccess);
    release(d);
    release(d_scratch);
    release(d_ids);
}

/* ------------------------------------------------ the block's convolution */

/* As llama.cpp's build_dflash2_conv computes it: each weight, each tap's term, then the sum. */
static void conv_reference(const struct rf_dflash_conv_args *a, float *out)
{
    const uint32_t taps = a->taps == 0 ? 2 : a->taps;
    const uint32_t groups = a->channels / a->group;
    for (uint32_t t = 0; t < a->tokens; t++) {
        const float *coef = a->coef + ((size_t)t * 2 + a->side) * taps * groups;
        const float *base = a->base + (size_t)a->side * taps * a->channels;
        const float *x = a->x + (size_t)t * a->channels;
        for (uint32_t c = 0; c < a->channels; c++) {
            const float w0 = coef[c / a->group] + base[c];
            float r = w0 * x[c];
            for (uint32_t tap = 1; tap < taps && tap <= t; tap++) {
                const float w =
                    coef[(size_t)tap * groups + c / a->group] + base[(size_t)tap * a->channels + c];
                const float term = w * (x - (size_t)tap * a->channels)[c];
                r = r + term;
            }
            out[(size_t)t * a->channels + c] = r;
        }
    }
}

static void check_conv_taps(struct rf_gen *gen, uint32_t channels, uint32_t group, uint32_t tokens,
                            uint32_t taps)
{
    const uint32_t nt = taps == 0 ? 2 : taps;
    const uint32_t groups = channels / group;
    const size_t n_x = (size_t)channels * tokens;
    const size_t n_coef = (size_t)2 * nt * groups * tokens;
    const size_t n_base = (size_t)2 * nt * channels;
    float *x = zalloc(n_x * sizeof *x);
    float *coef = zalloc(n_coef * sizeof *coef);
    float *base = zalloc(n_base * sizeof *base);
    float *want = zalloc(n_x * sizeof *want);
    float *got = zalloc(n_x * sizeof *got);
    for (size_t i = 0; i < n_x; i++) {
        x[i] = gen_float(gen, 3.0f);
    }
    for (size_t i = 0; i < n_coef; i++) {
        coef[i] = gen_float(gen, 1.0f);
    }
    for (size_t i = 0; i < n_base; i++) {
        base[i] = gen_float(gen, 1.0f);
    }
    float *d_x = upload(x, n_x * sizeof *x);
    float *d_coef = upload(coef, n_coef * sizeof *coef);
    float *d_base = upload(base, n_base * sizeof *base);
    float *d_out = upload(nullptr, n_x * sizeof *got);
    for (uint32_t side = 0; side < 2; side++) {
        const struct rf_dflash_conv_args host = {.x = x,
                                                 .coef = coef,
                                                 .base = base,
                                                 .channels = channels,
                                                 .group = group,
                                                 .tokens = tokens,
                                                 .side = side,
                                                 .taps = taps};
        struct rf_dflash_conv_args device = host;
        device.x = d_x;
        device.coef = d_coef;
        device.base = d_base;
        device.out = d_out;
        conv_reference(&host, want);
        if (RF_CHECK(RF_HIP_CHECK(rf_dflash_conv(&device, nullptr))) &&
            download(got, d_out, n_x * sizeof *got)) {
            if (!RF_CHECK_MEM_EQ(got, want, n_x * sizeof *got)) {
                printf("  channels %u group %u tokens %u side %u taps %u\n", channels, group,
                       tokens, side, taps);
            }
        }
    }
    free(x);
    free(coef);
    free(base);
    free(want);
    free(got);
    release(d_x);
    release(d_coef);
    release(d_base);
    release(d_out);
}

static void check_conv(struct rf_gen *gen, uint32_t channels, uint32_t group, uint32_t tokens)
{
    check_conv_taps(gen, channels, group, tokens, 0);
}

RF_TEST(the_block_convolution_has_llama_cpp_bits)
{
    require_gpu();
    struct rf_gen gen = {.state = 11, .size = 100};
    check_conv(&gen, RF_QWEN4_HIDDEN, RF_QWEN4_DFLASH_GROUP, RF_QWEN4_DFLASH_BLOCK);
    check_conv(&gen, RF_QWEN4_HIDDEN, RF_QWEN4_DFLASH_GROUP, 1); /* no position before it */
    check_conv(&gen, RF_QWEN4_HIDDEN, RF_QWEN4_DFLASH_GROUP, 2);
    check_conv(&gen, 48, 16, 5);   /* less than a workgroup */
    check_conv(&gen, 300, 4, 3);   /* a workgroup and a part of one */
    check_conv(&gen, 257, 1, 3);   /* a group a channel */
    check_conv(&gen, 512, 512, 7); /* one group */
    /* 4-tap convolution (NemoChonk DFlash2: 3072 channels, group 16, block 16) */
    check_conv_taps(&gen, 3072, 16, 16, 4);
    check_conv_taps(&gen, 3072, 16, 1, 4);
    check_conv_taps(&gen, 3072, 16, 3, 4);
    check_conv_taps(&gen, 300, 4, 7, 4);
}

RF_TEST(the_block_convolution_refuses_bad_shapes)
{
    require_gpu();
    float *d = upload(nullptr, 256 * sizeof(float));
    float *d_out = upload(nullptr, 256 * sizeof(float));
    struct rf_dflash_conv_args a = {
        .x = d, .coef = d, .base = d, .out = d_out, .channels = 32, .group = 16, .tokens = 1};
    RF_CHECK(rf_dflash_conv(&a, nullptr) == hipSuccess);
    a.group = 5; /* does not divide the channels */
    RF_CHECK(rf_dflash_conv(&a, nullptr) == hipErrorInvalidValue);
    a.group = 0;
    RF_CHECK(rf_dflash_conv(&a, nullptr) == hipErrorInvalidValue);
    a.group = 16;
    a.side = 2;
    RF_CHECK(rf_dflash_conv(&a, nullptr) == hipErrorInvalidValue);
    a.side = 1;
    a.out = d; /* in place: a position reads the one before it */
    RF_CHECK(rf_dflash_conv(&a, nullptr) == hipErrorInvalidValue);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    release(d);
    release(d_out);
}

/* ------------------------------------------------ the positions a window shows */

static void check_window(uint32_t pos, uint32_t window, uint32_t tokens, size_t stride)
{
    const size_t n = stride * tokens;
    uint32_t *got = zalloc(n * sizeof *got);
    memset(got, 0xff, n * sizeof *got);
    uint32_t *d = upload(got, n * sizeof *got);
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_window_visible(pos, window, tokens, d, stride, nullptr))) &&
        download(got, d, n * sizeof *got)) {
        for (uint32_t t = 0; t < tokens; t++) {
            const uint32_t *list = got + t * stride;
            const uint32_t p = pos + t;
            const uint32_t count = p + 1 < window ? p + 1 : window;
            bool ok = list[0] == count;
            for (uint32_t i = 0; i < count && ok; i++) {
                ok = list[1 + i] == p + 1 - count + i; /* ascending, the last its own */
            }
            for (size_t i = (size_t)count + 1; i < stride && ok; i++) {
                ok = list[i] == UINT32_MAX; /* nothing written past the list */
            }
            if (!RF_CHECK(ok)) {
                printf("  pos %u window %u token %u: count %u, want %u\n", pos, window, t, list[0],
                       count);
            }
        }
    }
    free(got);
    release(d);
}

RF_TEST(a_window_shows_the_last_positions_up_to_the_query)
{
    require_gpu();
    enum {
        WINDOW = RF_QWEN4_DFLASH_WINDOW
    };
    check_window(0, WINDOW, 8, WINDOW + 1);          /* fewer than the window: all of them */
    check_window(WINDOW - 4, WINDOW, 8, WINDOW + 1); /* the window fills within the block */
    check_window(WINDOW - 1, WINDOW, 1, WINDOW + 1); /* exactly the window, from position 0 */
    check_window(WINDOW, WINDOW, 1, WINDOW + 1);     /* position 0 just out */
    check_window(60000, WINDOW, 8, WINDOW + 5);
    check_window(5, 1, 3, 2);       /* a window of the query alone */
    check_window(700, 300, 2, 301); /* more than a workgroup's threads, not a multiple */
    uint32_t *d = upload(nullptr, 64 * sizeof(uint32_t));
    RF_CHECK(rf_qwen4_window_visible(0, 0, 1, d, 8, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_qwen4_window_visible(0, 8, 1, d, 8, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_qwen4_window_visible(0, 7, 0, d, 8, nullptr) == hipSuccess);
    release(d);
}

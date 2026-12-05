/*
 * GPU tier: Qwen4 kernels (rf_qwen4_ops.h) against CPU references written here, on shapes and
 * cases the golden dumps do not reach: ties among the router's experts and at QSA's cut,
 * awkward row counts on both sides of RF_QWEN4_SPLIT_ROWS, and each token of a batch getting the
 * bits it gets alone.
 */

#include "rf_gpu.h"
#include "rf_qwen4_ops.h"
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

/* Uniform in [-scale, scale). */
static float random_float(uint64_t *state, float scale)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

/* Zeroed host memory; a test cannot go on without it, so failure aborts. */
static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        (void)fputs("test_qwen4_ops: out of memory\n", stderr);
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
        (void)fputs("test_qwen4_ops: cannot upload to the GPU\n", stderr);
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

/* ------------------------------------------------ the router */

/* The router's choice from its probabilities, by a scan: the n_used largest, the lower expert
 * first among equals; their weights over their sum (clamped to 2^-14). */
static void scan_route(const float *probs, uint32_t n_expert, uint32_t n_used, int32_t *ids,
                       double *weights)
{
    bool taken[256] = {false};
    double total = 0.0;
    for (uint32_t u = 0; u < n_used; u++) {
        uint32_t best = 0;
        while (taken[best]) {
            best++; /* the first not taken: n_used <= n_expert */
        }
        for (uint32_t e = best + 1; e < n_expert; e++) {
            if (!taken[e] && probs[e] > probs[best]) {
                best = e;
            }
        }
        taken[best] = true;
        ids[u] = (int32_t)best;
        total += (double)probs[best];
    }
    const double clamped = total > 6.103515625e-5 ? total : 6.103515625e-5;
    for (uint32_t u = 0; u < n_used; u++) {
        weights[u] = (double)probs[ids[u]] / clamped;
    }
}

static void check_route(uint32_t n_expert, uint32_t n_used, uint32_t tokens, uint64_t seed)
{
    const size_t n = (size_t)n_expert * tokens;
    float *logits = zalloc(n * sizeof *logits);
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        /* few distinct values: many ties, including among the largest */
        logits[i] = (float)(splitmix64(&state) % 7) * 0.5f;
    }
    float *d_logits = upload(logits, n * sizeof *logits);
    float *d_probs = upload(nullptr, n * sizeof(float));
    int32_t *d_ids = upload(nullptr, (size_t)n_used * tokens * sizeof(int32_t));
    float *d_weights = upload(nullptr, (size_t)n_used * tokens * sizeof(float));
    float *probs = zalloc(n * sizeof *probs);
    int32_t *ids = zalloc((size_t)n_used * tokens * sizeof *ids);
    float *weights = zalloc((size_t)n_used * tokens * sizeof *weights);
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_route(d_logits, n_expert, n_used, tokens, d_probs, d_ids,
                                             d_weights, nullptr))) &&
        download(probs, d_probs, n * sizeof *probs) &&
        download(ids, d_ids, (size_t)n_used * tokens * sizeof *ids) &&
        download(weights, d_weights, (size_t)n_used * tokens * sizeof *weights)) {
        for (uint32_t t = 0; t < tokens; t++) {
            const float *lt = logits + (size_t)t * n_expert;
            const float *pt = probs + (size_t)t * n_expert;
            double m = (double)lt[0];
            for (uint32_t e = 1; e < n_expert; e++) {
                m = (double)lt[e] > m ? (double)lt[e] : m;
            }
            double sum = 0.0;
            for (uint32_t e = 0; e < n_expert; e++) {
                sum += exp((double)lt[e] - m);
            }
            for (uint32_t e = 0; e < n_expert; e++) {
                RF_CHECK_NEAR(pt[e], exp((double)lt[e] - m) / sum, 1e-7, 1e-5);
            }
            int32_t want_ids[RF_QWEN4_ROUTE_MAX_USED];
            double want_weights[RF_QWEN4_ROUTE_MAX_USED];
            scan_route(pt, n_expert, n_used, want_ids, want_weights);
            for (uint32_t u = 0; u < n_used; u++) {
                RF_CHECK_INT_EQ(ids[(size_t)t * n_used + u], want_ids[u]);
                RF_CHECK_NEAR(weights[(size_t)t * n_used + u], want_weights[u], 0.0, 1e-6);
            }
        }
    }
    free(logits);
    free(probs);
    free(ids);
    free(weights);
    release(d_logits);
    release(d_probs);
    release(d_ids);
    release(d_weights);
}

RF_TEST(route_picks_as_a_scan_does_ties_to_the_lower_expert)
{
    require_gpu();
    check_route(256, 8, 3, 1);
    check_route(100, 3, 2, 2);
    check_route(256, 16, 1, 3);
    check_route(9, 8, 5, 4);
}

/* ------------------------------------------------ products */

/* x rounded down to bf16, as bits. */
static uint16_t bf16_bits(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof bits);
    return (uint16_t)(bits >> 16U);
}

static float bf16_value(uint16_t b)
{
    const uint32_t bits = (uint32_t)b << 16U;
    float x = 0.0f;
    memcpy(&x, &bits, sizeof x);
    return x;
}

/* y = W x on the GPU for `tokens` tokens: BF16 W if bf16, else F32. */
static bool gpu_product(bool bf16, const void *d_w, uint32_t rows, uint32_t k, const float *d_x,
                        float *d_y, uint32_t tokens)
{
    if (bf16) {
        return RF_HIP_CHECK(
            rf_qwen4_matvec_bf16((const uint16_t *)d_w, rows, k, d_x, d_y, tokens, nullptr));
    }
    return RF_HIP_CHECK(
        rf_qwen4_matvec_f32((const float *)d_w, rows, k, d_x, d_y, tokens, nullptr));
}

/* Against a double reference, for 1 to RF_QWEN4_TOKENS_MAX tokens; and each token of the
 * batch with the bits of the same token alone. */
static void check_product(bool bf16, uint32_t rows, uint32_t k, uint64_t seed)
{
    const uint32_t tokens = RF_QWEN4_TOKENS_MAX;
    const size_t n_w = (size_t)rows * k;
    float *w = zalloc(n_w * sizeof *w); /* the weights' values (bf16-exact if bf16) */
    uint16_t *w16 = zalloc(n_w * sizeof *w16);
    float *x = zalloc((size_t)k * tokens * sizeof *x);
    uint64_t state = seed;
    for (size_t i = 0; i < n_w; i++) {
        w16[i] = bf16_bits(random_float(&state, 1.0f));
        w[i] = bf16 ? bf16_value(w16[i]) : random_float(&state, 1.0f);
    }
    for (size_t i = 0; i < (size_t)k * tokens; i++) {
        x[i] = random_float(&state, 1.0f);
    }
    void *d_w = bf16 ? upload(w16, n_w * sizeof *w16) : upload(w, n_w * sizeof *w);
    float *d_x = upload(x, (size_t)k * tokens * sizeof *x);
    float *d_y = upload(nullptr, (size_t)rows * tokens * sizeof(float));
    float *batch = zalloc((size_t)rows * tokens * sizeof *batch);
    float *alone = zalloc((size_t)rows * sizeof *alone);
    if (RF_CHECK(gpu_product(bf16, d_w, rows, k, d_x, d_y, tokens)) &&
        download(batch, d_y, (size_t)rows * tokens * sizeof *batch)) {
        for (uint32_t t = 0; t < tokens; t++) {
            for (uint32_t r = 0; r < rows; r++) {
                double want = 0.0;
                double size = 0.0;
                for (uint32_t i = 0; i < k; i++) {
                    want += (double)w[(size_t)r * k + i] * (double)x[(size_t)t * k + i];
                    size += fabs((double)w[(size_t)r * k + i] * (double)x[(size_t)t * k + i]);
                }
                RF_CHECK_NEAR(batch[(size_t)t * rows + r], want, 1e-6 * size, 0.0);
            }
            if (RF_CHECK(gpu_product(bf16, d_w, rows, k, d_x + (size_t)t * k, d_y, 1)) &&
                download(alone, d_y, (size_t)rows * sizeof *alone)) {
                RF_CHECK(memcmp(alone, batch + (size_t)t * rows, (size_t)rows * sizeof *alone) ==
                         0);
            }
        }
    }
    free(w);
    free(w16);
    free(x);
    free(batch);
    free(alone);
    release(d_w);
    release(d_x);
    release(d_y);
}

RF_TEST(bf16_products_on_both_sides_of_the_split)
{
    require_gpu();
    check_product(true, 1, 8, 11);
    check_product(true, 7, 264, 12);
    check_product(true, 260, 2048, 13);
    check_product(true, RF_QWEN4_SPLIT_ROWS - 1, 72, 14);
    check_product(true, RF_QWEN4_SPLIT_ROWS, 72, 15);
    check_product(true, 1500, 256, 16);
}

RF_TEST(f32_products)
{
    require_gpu();
    check_product(false, 1, 2048, 21);
    check_product(false, 256, 2048, 22);
    check_product(false, 33, 8, 23);
}

/* ------------------------------------------------ QSA's selection */

/* One token's picks among its n_vis blocks: top of them (all if they fit), none left out
 * above the cut, and at the cut the lower blocks taken. */
static void check_picks(const float *s, const uint8_t *p, uint32_t n_vis, uint32_t top)
{
    uint32_t picked = 0;
    float cut = INFINITY; /* the least picked score */
    float above = -1.0f;  /* the greatest left out */
    for (uint32_t b = 0; b < n_vis; b++) {
        picked += p[b];
        cut = p[b] != 0 && s[b] < cut ? s[b] : cut;
        above = p[b] == 0 && s[b] > above ? s[b] : above;
    }
    uint32_t last_tie = 0;      /* the last picked block at the cut */
    uint32_t first_out = n_vis; /* the first block left out at the cut */
    for (uint32_t b = 0; b < n_vis; b++) {
        last_tie = p[b] != 0 && s[b] == cut ? b : last_tie;
        first_out = p[b] == 0 && s[b] == cut && first_out == n_vis ? b : first_out;
    }
    RF_CHECK_UINT_EQ(picked, n_vis <= top ? n_vis : top);
    RF_CHECK(above <= cut);
    RF_CHECK(first_out == n_vis || last_tie < first_out);
}

static void check_select(uint32_t pos, uint32_t tokens, uint32_t top, uint64_t seed)
{
    const size_t stride = (pos + tokens) / RF_QWEN4_KPOOL + 7;
    float *score = zalloc(stride * tokens * sizeof *score);
    uint64_t state = seed;
    for (size_t i = 0; i < stride * tokens; i++) {
        /* few distinct values (0 among them, as every head's dot negative gives): ties */
        score[i] = (float)(splitmix64(&state) % 5) * 0.25f;
    }
    float *d_score = upload(score, stride * tokens * sizeof *score);
    uint8_t *d_pick = upload(nullptr, stride * tokens);
    uint8_t *pick = zalloc(stride * tokens);
    if (RF_CHECK(RF_HIP_CHECK(
            rf_qwen4_index_select(d_score, pos, tokens, top, stride, d_pick, nullptr))) &&
        download(pick, d_pick, stride * tokens)) {
        for (uint32_t t = 0; t < tokens; t++) {
            check_picks(score + (size_t)t * stride, pick + (size_t)t * stride,
                        (pos + t + 1) / RF_QWEN4_KPOOL, top);
        }
    }
    free(score);
    free(pick);
    release(d_score);
    release(d_pick);
}

RF_TEST(qsa_selection_keeps_the_top_ties_to_the_lower_block)
{
    require_gpu();
    check_select(0, 8, 512, 31);      /* everything visible fits */
    check_select(2045, 8, 512, 32);   /* past 2051 the selection starts */
    check_select(4000, 3, 512, 33);   /* 1000 blocks, 512 kept */
    check_select(100000, 2, 512, 34); /* many blocks, few distinct scores */
    check_select(37, 5, 3, 35);       /* a small top */
}

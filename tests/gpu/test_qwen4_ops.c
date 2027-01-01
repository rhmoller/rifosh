/*
 * GPU tier: Qwen4 kernels (rf_qwen4_ops.h) against CPU references written here, on shapes and
 * cases the golden dumps do not reach: ties among the router's experts and at QSA's cut,
 * awkward row counts on both sides of RF_QWEN4_SPLIT_ROWS, and each token of a batch getting the
 * bits it gets alone.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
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
static uint32_t float_bits(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

static float bits_float(uint32_t bits)
{
    float x = 0.0f;
    memcpy(&x, &bits, sizeof x);
    return x;
}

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

/* ------------------------------------------------ the delta rule */

enum {
    DELTA_DIM = 128,
    DELTA_K_HEADS = 2,
    DELTA_V_HEADS = 4,
    DELTA_TOKENS = 30
};

/* The recurrence over DELTA_TOKENS tokens in passes of `pass` tokens (the last shorter) from
 * the same start state; returns the outputs, the end state after them. */
static float *delta_in_passes(const float *in, size_t in_n, const float *start, uint32_t pass,
                              float *state)
{
    const size_t qk_token = (size_t)DELTA_K_HEADS * DELTA_DIM;
    const size_t v_token = (size_t)DELTA_V_HEADS * DELTA_DIM;
    const size_t state_n = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM;
    const size_t out_n = (size_t)DELTA_TOKENS * v_token;
    float *d_in = upload(in, in_n * sizeof *in);
    float *d_state = upload(start, state_n * sizeof *start);
    float *d_out = upload(nullptr, out_n * sizeof(float));
    const float *q = d_in;
    const float *k = q + DELTA_TOKENS * qk_token;
    const float *v = k + DELTA_TOKENS * qk_token;
    const float *g = v + DELTA_TOKENS * v_token;
    const float *beta = g + (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    for (uint32_t t0 = 0; t0 < DELTA_TOKENS; t0 += pass) {
        const struct rf_qwen4_delta_args args = {
            .q = q + t0 * qk_token,
            .k = k + t0 * qk_token,
            .qk_token = qk_token,
            .v = v + t0 * v_token,
            .v_token = v_token,
            .g = g + (size_t)t0 * DELTA_V_HEADS,
            .beta = beta + (size_t)t0 * DELTA_V_HEADS,
            .k_heads = DELTA_K_HEADS,
            .v_heads = DELTA_V_HEADS,
            .tokens = DELTA_TOKENS - t0 < pass ? DELTA_TOKENS - t0 : pass,
            .state = {.base = d_state},
            .out = d_out + t0 * v_token};
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_delta(&args, nullptr)));
    }
    float *out = zalloc(out_n * sizeof *out);
    (void)download(out, d_out, out_n * sizeof *out);
    (void)download(state, d_state, state_n * sizeof *state);
    release(d_in);
    release(d_state);
    release(d_out);
    return out;
}

/* The same bits (as words: floats compare by value). */
static bool same_bits(const float *a, const float *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        uint32_t x = 0;
        uint32_t y = 0;
        memcpy(&x, a + i, sizeof x);
        memcpy(&y, b + i, sizeof y);
        if (x != y) {
            return false;
        }
    }
    return true;
}

/* The delta rule in doubles, head by head over DELTA_TOKENS tokens, in delta_in_passes's
 * layout: the outputs, and the state after them in place of the start. */
static void delta_reference(const float *in, double *state, double *out)
{
    const size_t qk_token = (size_t)DELTA_K_HEADS * DELTA_DIM;
    const size_t v_token = (size_t)DELTA_V_HEADS * DELTA_DIM;
    const float *q = in;
    const float *k = q + DELTA_TOKENS * qk_token;
    const float *v = k + DELTA_TOKENS * qk_token;
    const float *g = v + DELTA_TOKENS * v_token;
    const float *beta = g + (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    for (size_t t = 0; t < DELTA_TOKENS; t++) {
        for (size_t h = 0; h < DELTA_V_HEADS; h++) {
            double *st = state + h * DELTA_DIM * DELTA_DIM;
            const float *kt = k + t * qk_token + (h % DELTA_K_HEADS) * DELTA_DIM;
            const float *qt = q + t * qk_token + (h % DELTA_K_HEADS) * DELTA_DIM;
            const double decay = exp((double)g[t * DELTA_V_HEADS + h]);
            for (size_t j = 0; j < DELTA_DIM; j++) {
                double sk = 0.0;
                for (size_t i = 0; i < DELTA_DIM; i++) {
                    st[i * DELTA_DIM + j] *= decay;
                    sk += st[i * DELTA_DIM + j] * (double)kt[i];
                }
                const double d = ((double)v[t * v_token + h * DELTA_DIM + j] - sk) *
                                 (double)beta[t * DELTA_V_HEADS + h];
                double o = 0.0;
                for (size_t i = 0; i < DELTA_DIM; i++) {
                    st[i * DELTA_DIM + j] += (double)kt[i] * d;
                    o += st[i * DELTA_DIM + j] * (double)qt[i];
                }
                out[t * v_token + h * DELTA_DIM + j] = o / sqrt((double)DELTA_DIM);
            }
        }
    }
}

/* Within 1e-5 of the largest magnitude (float sums of 128 products against doubles); a NaN
 * is not. */
static bool near_doubles(const float *got, const double *want, size_t n)
{
    double scale = 0.0;
    for (size_t i = 0; i < n; i++) {
        scale = fmax(scale, fabs(want[i]));
    }
    for (size_t i = 0; i < n; i++) {
        if (!(fabs((double)got[i] - want[i]) <= 1e-5 * scale)) {
            return false;
        }
    }
    return true;
}

/* A token at a time (in memory) and in one pass (in registers): the recurrence. */
RF_TEST(delta_rule_is_the_recurrence)
{
    require_gpu();
    const size_t qk_n = (size_t)DELTA_TOKENS * DELTA_K_HEADS * DELTA_DIM;
    const size_t v_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS * DELTA_DIM;
    const size_t gb_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    const size_t in_n = 2 * qk_n + v_n + 2 * gb_n;
    const size_t state_n = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM;
    float *in = zalloc(in_n * sizeof *in);
    float *start = zalloc(state_n * sizeof *start);
    double *want_state = zalloc(state_n * sizeof *want_state);
    double *want = zalloc(v_n * sizeof *want);
    uint64_t rng = 47;
    for (size_t i = 0; i < in_n; i++) {
        in[i] = random_float(&rng, 0.3f);
    }
    for (size_t i = 0; i < gb_n; i++) {
        in[2 * qk_n + v_n + i] = -0.1f + random_float(&rng, 0.05f);
        in[2 * qk_n + v_n + gb_n + i] = 0.5f + random_float(&rng, 0.4f);
    }
    for (size_t i = 0; i < state_n; i++) {
        start[i] = random_float(&rng, 0.1f);
        want_state[i] = (double)start[i];
    }
    delta_reference(in, want_state, want);
    const uint32_t passes[] = {1, DELTA_TOKENS};
    for (size_t p = 0; p < sizeof passes / sizeof passes[0]; p++) {
        float *state = zalloc(state_n * sizeof *state);
        float *out = delta_in_passes(in, in_n, start, passes[p], state);
        RF_CHECK(near_doubles(out, want, v_n));
        RF_CHECK(near_doubles(state, want_state, state_n));
        free(out);
        free(state);
    }
    free(want);
    free(want_state);
    free(start);
    free(in);
}

/* A long pass keeps the state in registers, a short one in memory: the same bits. */
RF_TEST(delta_rule_has_the_same_bits_in_any_passes)
{
    require_gpu();
    const size_t qk_n = (size_t)DELTA_TOKENS * DELTA_K_HEADS * DELTA_DIM;
    const size_t v_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS * DELTA_DIM;
    const size_t gb_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    const size_t in_n = 2 * qk_n + v_n + 2 * gb_n;
    const size_t state_n = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM;
    float *in = zalloc(in_n * sizeof *in);
    float *start = zalloc(state_n * sizeof *start);
    uint64_t rng = 41;
    for (size_t i = 0; i < in_n; i++) {
        in[i] = random_float(&rng, 0.3f);
    }
    for (size_t i = 0; i < gb_n; i++) {
        in[2 * qk_n + v_n + i] = -0.1f + random_float(&rng, 0.05f);      /* log decay */
        in[2 * qk_n + v_n + gb_n + i] = 0.5f + random_float(&rng, 0.4f); /* beta */
    }
    for (size_t i = 0; i < state_n; i++) {
        start[i] = random_float(&rng, 0.1f);
    }
    float *state_one = zalloc(state_n * sizeof *state_one);
    float *one = delta_in_passes(in, in_n, start, 1, state_one);
    const uint32_t passes[] = {3, 8, 9, DELTA_TOKENS};
    for (size_t p = 0; p < sizeof passes / sizeof passes[0]; p++) {
        float *state = zalloc(state_n * sizeof *state);
        float *out = delta_in_passes(in, in_n, start, passes[p], state);
        RF_CHECK(same_bits(out, one, v_n));
        RF_CHECK(same_bits(state, state_one, state_n));
        free(out);
        free(state);
    }
    free(one);
    free(state_one);
    free(start);
    free(in);
}

/* ------------------------------------------------ prefill attention */

struct prefill_case {
    uint32_t pos;       /* the pass's first position */
    uint32_t tokens;    /* in the pass */
    uint32_t pick_from; /* tokens from here have picks */
    uint32_t pick_pct;  /* blocks picked (0: no picks) */
};

enum {
    PF_DIM = RF_QWEN4_PREFILL_HEAD_DIM,
    PF_KV = 2,
    PF_HEADS = RF_QWEN4_PREFILL_GROUP * PF_KV
};

/* Whether token t sees position j (the kernel's rule, written again). */
static bool pf_sees(const struct prefill_case *c, const uint8_t *pick, size_t stride, uint32_t t,
                    uint32_t j)
{
    const uint32_t p = c->pos + t;
    if (j > p) {
        return false;
    }
    if (pick == nullptr || t < c->pick_from || j >= (p + 1) / RF_QWEN4_KPOOL * RF_QWEN4_KPOOL) {
        return true;
    }
    return pick[t * stride + j / RF_QWEN4_KPOOL] != 0;
}

/* The caches of a prefill_case: keys x (PF_KV x PF_DIM) f16 values each. */
struct prefill_inputs {
    const float *q;
    const uint16_t *k;
    const uint16_t *v;
    const uint8_t *pick;
    size_t stride;
    float scale;
};

/* Query (t, h) against the definition in doubles: its output values off by more than the f16
 * rounding of q and the weights allows. weight: keys doubles of room. */
static size_t prefill_misses(const struct prefill_case *c, const struct prefill_inputs *in,
                             const float *out, uint32_t t, uint32_t h, double *weight)
{
    const uint32_t keys = c->pos + c->tokens;
    const size_t width = (size_t)PF_KV * PF_DIM;
    const float *qh = in->q + ((size_t)t * PF_HEADS + h) * PF_DIM;
    const size_t kv_at = (size_t)(h / RF_QWEN4_PREFILL_GROUP) * PF_DIM;
    double max = -(double)INFINITY;
    for (uint32_t j = 0; j < keys; j++) {
        weight[j] = -(double)INFINITY;
        if (!pf_sees(c, in->pick, in->stride, t, j)) {
            continue;
        }
        double dot = 0.0;
        for (uint32_t d = 0; d < PF_DIM; d++) {
            dot += (double)qh[d] * (double)rf_half_to_float(in->k[j * width + kv_at + d]);
        }
        weight[j] = dot * (double)in->scale;
        max = weight[j] > max ? weight[j] : max;
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < keys; j++) {
        weight[j] = exp(weight[j] - max);
        sum += weight[j];
    }
    size_t misses = 0;
    for (uint32_t d = 0; d < PF_DIM; d++) {
        double want = 0.0;
        for (uint32_t j = 0; j < keys; j++) {
            want += weight[j] * (double)rf_half_to_float(in->v[j * width + kv_at + d]);
        }
        want /= sum;
        const double got = (double)out[((size_t)t * PF_HEADS + h) * PF_DIM + d];
        /* q and the weights to f16: ~1e-3 of a logit, 2^-11 of a weight */
        misses += !(fabs(got - want) <= 4e-3);
    }
    return misses;
}

/* rf_qwen4_attention_prefill against the definition in doubles, on the f16 caches: within the
 * rounding of q and the softmax weights to f16. */
static void check_prefill_attention(struct prefill_case c, uint64_t seed)
{
    const uint32_t keys = c.pos + c.tokens;
    const size_t width = (size_t)PF_KV * PF_DIM;
    const size_t q_n = (size_t)c.tokens * PF_HEADS * PF_DIM;
    const size_t stride = keys / RF_QWEN4_KPOOL + 3;
    uint64_t rng = seed;
    float *q = zalloc(q_n * sizeof *q);
    uint16_t *kc = zalloc(keys * width * sizeof *kc);
    uint16_t *vc = zalloc(keys * width * sizeof *vc);
    uint8_t *pick = c.pick_pct > 0 ? zalloc(c.tokens * stride) : nullptr;
    for (size_t i = 0; i < q_n; i++) {
        q[i] = random_float(&rng, 2.0f);
    }
    for (size_t i = 0; i < keys * width; i++) {
        kc[i] = rf_float_to_half(random_float(&rng, 1.0f));
        vc[i] = rf_float_to_half(random_float(&rng, 1.0f));
    }
    for (size_t i = 0; pick != nullptr && i < c.tokens * stride; i++) {
        /* block 0 always, so every token sees a key */
        pick[i] = (uint8_t)(i % stride == 0 || splitmix64(&rng) % 100 < c.pick_pct);
    }
    float *d_q = upload(q, q_n * sizeof *q);
    uint16_t *d_k = upload(kc, keys * width * sizeof *kc);
    uint16_t *d_v = upload(vc, keys * width * sizeof *vc);
    uint8_t *d_pick = pick != nullptr ? upload(pick, c.tokens * stride) : nullptr;
    float *d_out = upload(nullptr, q_n * sizeof(float));
    const float scale = 1.0f / sqrtf((float)PF_DIM);
    const struct rf_qwen4_prefill_attention_args args = {.q = d_q,
                                                         .k_cache = d_k,
                                                         .v_cache = d_v,
                                                         .heads = PF_HEADS,
                                                         .kv_heads = PF_KV,
                                                         .pos = c.pos,
                                                         .tokens = c.tokens,
                                                         .scale = scale,
                                                         .pick = d_pick,
                                                         .pick_stride = stride,
                                                         .pick_from = c.pick_from,
                                                         .out = d_out};
    float *out = zalloc(q_n * sizeof *out);
    double *weight = zalloc(keys * sizeof *weight);
    size_t misses = 0;
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prefill(&args, nullptr))) &&
        download(out, d_out, q_n * sizeof *out)) {
        const struct prefill_inputs in = {
            .q = q, .k = kc, .v = vc, .pick = pick, .stride = stride, .scale = scale};
        for (uint32_t t = 0; t < c.tokens; t++) {
            for (uint32_t h = 0; h < PF_HEADS; h++) {
                misses += prefill_misses(&c, &in, out, t, h, weight);
            }
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(weight);
    free(out);
    free(pick);
    free(vc);
    free(kc);
    free(q);
    release(d_out);
    release(d_pick);
    release(d_v);
    release(d_k);
    release(d_q);
}

RF_TEST(prefill_attention_matches_the_definition)
{
    require_gpu();
    check_prefill_attention((struct prefill_case){.pos = 0, .tokens = 16}, 51);
    check_prefill_attention((struct prefill_case){.pos = 37, .tokens = 45}, 52);
    /* QSA: picks from token 10, half the blocks; then few, so that whole tiles go unseen */
    check_prefill_attention(
        (struct prefill_case){.pos = 300, .tokens = 40, .pick_from = 10, .pick_pct = 50}, 53);
    check_prefill_attention(
        (struct prefill_case){.pos = 900, .tokens = 33, .pick_from = 0, .pick_pct = 2}, 54);
}

RF_TEST(prefill_attention_refuses_bad_arguments)
{
    require_gpu();
    float *buffer = upload(nullptr, 64);
    struct rf_qwen4_prefill_attention_args a = {.q = buffer,
                                                .k_cache = (const uint16_t *)(const void *)buffer,
                                                .v_cache = (const uint16_t *)(const void *)buffer,
                                                .heads = PF_HEADS,
                                                .kv_heads = PF_KV,
                                                .pos = 100,
                                                .tokens = 8,
                                                .out = buffer};
    a.heads = PF_HEADS + 1;
    RF_CHECK(rf_qwen4_attention_prefill(&a, nullptr) == hipErrorInvalidValue);
    a.heads = PF_HEADS;
    a.pick = (const uint8_t *)(const void *)buffer;
    a.pick_stride = 26; /* the last token sees 27 blocks */
    RF_CHECK(rf_qwen4_attention_prefill(&a, nullptr) == hipErrorInvalidValue);
    a.pick = nullptr;
    a.tokens = 0;
    RF_CHECK(rf_qwen4_attention_prefill(&a, nullptr) == hipSuccess);
    release(buffer);
}

enum {
    IX_HEADS = RF_QWEN4_INDEXER_HEADS,
    IX_DIM = RF_QWEN4_PREFILL_INDEX_DIM
};

/* Token t's score of block b in doubles, sum over heads of max(q . key, 0) x weight; *size
 * the sum of the products' magnitudes x weight. */
static double index_reference(const float *q, const uint16_t *keys, uint32_t t, uint32_t b,
                              float weight, double *size)
{
    double score = 0.0;
    *size = 0.0;
    for (uint32_t h = 0; h < IX_HEADS; h++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < IX_DIM; d++) {
            const double qd = (double)q[((size_t)t * IX_HEADS + h) * IX_DIM + d];
            const double kd = (double)rf_half_to_float(keys[(size_t)b * IX_DIM + d]);
            dot += qd * kd;
            *size += fabs(qd * kd) * (double)weight;
        }
        score += (dot > 0.0 ? dot : 0.0) * (double)weight;
    }
    return score;
}

/* rf_qwen4_index_score_prefill (prefill) or rf_qwen4_index_score against the definition in
 * doubles (within q's rounding to f16, or f32 sums), and the scores past each token's visible
 * blocks untouched. */
static void check_index_scores(bool prefill, uint32_t pos, uint32_t tokens, uint64_t seed)
{
    enum {
        HEADS = IX_HEADS,
        DIM = IX_DIM
    };
    const uint32_t blocks = (pos + tokens) / RF_QWEN4_KPOOL;
    const size_t stride = blocks + 5;
    const size_t q_n = (size_t)tokens * HEADS * DIM;
    uint64_t rng = seed;
    float *q = zalloc(q_n * sizeof *q);
    uint16_t *keys = zalloc((size_t)blocks * DIM * sizeof *keys);
    float *score = zalloc(tokens * stride * sizeof *score);
    for (size_t i = 0; i < q_n; i++) {
        q[i] = random_float(&rng, 1.0f);
    }
    for (size_t i = 0; i < (size_t)blocks * DIM; i++) {
        keys[i] = rf_float_to_half(random_float(&rng, 1.0f));
    }
    for (size_t i = 0; i < tokens * stride; i++) {
        score[i] = -1.0f; /* left where a token sees no block */
    }
    float *d_q = upload(q, q_n * sizeof *q);
    uint16_t *d_keys = upload(keys, (size_t)blocks * DIM * sizeof *keys);
    float *d_score = upload(score, tokens * stride * sizeof *score);
    const float weight = 1.0f / sqrtf((float)DIM);
    const struct rf_qwen4_index_args args = {.q = d_q,
                                             .keys = d_keys,
                                             .heads = HEADS,
                                             .dim = DIM,
                                             .pos = pos,
                                             .tokens = tokens,
                                             .weight = weight,
                                             .score = d_score,
                                             .score_stride = stride};
    size_t misses = 0;
    const double within = prefill ? 1e-3 : 2e-5; /* q to f16: 2^-11 of each product */
    if (RF_CHECK(RF_HIP_CHECK(prefill ? rf_qwen4_index_score_prefill(&args, nullptr)
                                      : rf_qwen4_index_score(&args, nullptr))) &&
        download(score, d_score, tokens * stride * sizeof *score)) {
        for (uint32_t t = 0; t < tokens; t++) {
            const uint32_t n_vis = (pos + t + 1) / RF_QWEN4_KPOOL;
            for (uint32_t b = 0; b < stride; b++) {
                double size = 0.0;
                const double want =
                    b < n_vis ? index_reference(q, keys, t, b, weight, &size) : -1.0;
                misses += !(fabs((double)score[t * stride + b] - want) <= within * size + 1e-6);
            }
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(score);
    free(keys);
    free(q);
    release(d_score);
    release(d_keys);
    release(d_q);
}

RF_TEST(prefill_index_scores_match_the_definition)
{
    require_gpu();
    check_index_scores(true, 0, 9, 61);     /* the first tokens see no block */
    check_index_scores(true, 37, 50, 62);   /* partial tiles of tokens and of blocks */
    check_index_scores(true, 1500, 40, 63); /* past one workgroup's 256 blocks */
}

RF_TEST(index_scores_match_the_definition)
{
    require_gpu();
    check_index_scores(false, 0, 9, 71);     /* the first tokens see no block */
    check_index_scores(false, 37, 5, 72);    /* a partial workgroup of blocks */
    check_index_scores(false, 25500, 8, 73); /* a decode batch deep in the context */
}

RF_TEST(index_scores_refuse_bad_arguments)
{
    require_gpu();
    float *buffer = upload(nullptr, 64);
    struct rf_qwen4_index_args a = {.q = buffer,
                                    .keys = (const uint16_t *)(const void *)buffer,
                                    .heads = IX_HEADS,
                                    .dim = IX_DIM + 8,
                                    .pos = 10,
                                    .tokens = 1,
                                    .score = buffer,
                                    .score_stride = 4};
    RF_CHECK(rf_qwen4_index_score(&a, nullptr) == hipErrorInvalidValue);
    a.dim = IX_DIM - 4;
    RF_CHECK(rf_qwen4_index_score(&a, nullptr) == hipErrorInvalidValue);
    release(buffer);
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

/* Token t's list of visible positions (n_kv of them seen): the picked blocks' positions, then
 * the incomplete block's, ascending. */
static void check_visible(const uint8_t *p, const uint32_t *vis, uint32_t n_kv)
{
    const uint32_t blocked = n_kv / RF_QWEN4_KPOOL * RF_QWEN4_KPOOL;
    uint32_t listed = 0;
    bool same = true;
    for (uint32_t q = 0; q < n_kv; q++) {
        if (q >= blocked || p[q / RF_QWEN4_KPOOL] != 0) {
            same = same && listed < vis[0] && vis[1 + listed] == q;
            listed++;
        }
    }
    RF_CHECK_UINT_EQ(vis[0], listed);
    RF_CHECK(same);
}

/* levels: how many distinct scores (few: ties at the cut), or 0 for scores of every size */
static void check_select(uint32_t pos, uint32_t tokens, uint32_t top, uint32_t levels,
                         uint64_t seed)
{
    const size_t stride = (pos + tokens) / RF_QWEN4_KPOOL + 7;
    const size_t vis_stride = rf_qwen4_index_visible_stride(top) + 3;
    float *score = zalloc(stride * tokens * sizeof *score);
    uint64_t state = seed;
    for (size_t i = 0; i < stride * tokens; i++) {
        /* few distinct values (0 among them, as every head's dot negative gives): ties; or
         * any, across exponents, so that each radix pass's digit is anywhere */
        const uint64_t r = splitmix64(&state);
        score[i] = levels > 0 ? (float)(r % levels) * 0.25f
                              : ldexpf((float)(r % 1000000) * 1e-6f, (int)((r >> 32) % 40) - 20);
    }
    float *d_score = upload(score, stride * tokens * sizeof *score);
    uint8_t *d_pick = upload(nullptr, stride * tokens);
    uint8_t *pick = zalloc(stride * tokens);
    uint32_t *d_vis = upload(nullptr, vis_stride * tokens * sizeof(uint32_t));
    uint32_t *vis = zalloc(vis_stride * tokens * sizeof *vis);
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_index_select(d_score, pos, tokens, top, stride, d_pick,
                                                    d_vis, vis_stride, nullptr))) &&
        download(pick, d_pick, stride * tokens) &&
        download(vis, d_vis, vis_stride * tokens * sizeof *vis)) {
        for (uint32_t t = 0; t < tokens; t++) {
            check_picks(score + (size_t)t * stride, pick + (size_t)t * stride,
                        (pos + t + 1) / RF_QWEN4_KPOOL, top);
            check_visible(pick + (size_t)t * stride, vis + (size_t)t * vis_stride, pos + t + 1);
        }
    }
    /* the same picks without the list; too little room for one refused */
    uint8_t *alone = zalloc(stride * tokens);
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_index_select(d_score, pos, tokens, top, stride, d_pick,
                                                    nullptr, 0, nullptr))) &&
        download(alone, d_pick, stride * tokens)) {
        RF_CHECK(memcmp(alone, pick, stride * tokens) == 0);
    }
    RF_CHECK(rf_qwen4_index_select(d_score, pos, tokens, top, stride, d_pick, d_vis,
                                   rf_qwen4_index_visible_stride(top) - 1,
                                   nullptr) == hipErrorInvalidValue);
    free(alone);
    free(score);
    free(pick);
    free(vis);
    release(d_score);
    release(d_pick);
    release(d_vis);
}

/* Exactly top blocks score 1 (the odd ones) and the rest the float below it, in the next digit
 * down: past the first pass the counts above that digit reach what is needed exactly, and a
 * cut there (its lower bits set) would take them all. */
static void check_select_exact(uint32_t top)
{
    const uint32_t n_vis = 2 * top;
    const uint32_t pos = n_vis * RF_QWEN4_KPOOL - 1;
    float *score = zalloc(n_vis * sizeof *score);
    for (uint32_t b = 0; b < n_vis; b++) {
        score[b] = b % 2 != 0 ? 1.0f : nextafterf(1.0f, 0.0f);
    }
    float *d_score = upload(score, n_vis * sizeof *score);
    uint8_t *d_pick = upload(nullptr, n_vis);
    uint8_t *pick = zalloc(n_vis);
    if (RF_CHECK(RF_HIP_CHECK(
            rf_qwen4_index_select(d_score, pos, 1, top, n_vis, d_pick, nullptr, 0, nullptr))) &&
        download(pick, d_pick, n_vis)) {
        uint32_t odd = 0;
        for (uint32_t b = 0; b < n_vis; b++) {
            odd += pick[b] != 0 && b % 2 != 0;
        }
        RF_CHECK_UINT_EQ(odd, top);
        check_picks(score, pick, n_vis, top);
    }
    free(score);
    free(pick);
    release(d_score);
    release(d_pick);
}

RF_TEST(qsa_selection_keeps_the_top_ties_to_the_lower_block)
{
    require_gpu();
    check_select(0, 8, 512, 5, 31);      /* everything visible fits */
    check_select(2045, 8, 512, 5, 32);   /* past 2051 the selection starts */
    check_select(4000, 3, 512, 5, 33);   /* 1000 blocks, 512 kept */
    check_select(100000, 2, 512, 5, 34); /* many blocks, few distinct scores */
    check_select(37, 5, 3, 5, 35);       /* a small top */
    check_select(25600, 4, 512, 0, 36);  /* deep, scores of every size */
    check_select(4000, 3, 1, 0, 37);     /* only the largest */
    check_select_exact(512);
    check_select_exact(3);
}

/* ------------------------------------------------ fused kernels: the separate kernels' bits */

/* n random floats, uploaded. */
static float *random_device(size_t n, float scale, uint64_t *state)
{
    float *host = zalloc(n * sizeof *host);
    for (size_t i = 0; i < n; i++) {
        host[i] = random_float(state, scale);
    }
    float *device = upload(host, n * sizeof *host);
    free(host);
    return device;
}

/* blocks Q4_K (144 bytes: d, dmin, scales, nibbles) or Q6_K (210: nibbles, high bits, scales,
 * d) blocks of random bits with small finite halves, uploaded. */
static uint8_t *random_quant(bool q6_k, size_t blocks, uint64_t *state)
{
    const size_t block = q6_k ? 210 : 144;
    uint8_t *host = zalloc(blocks * block);
    for (size_t i = 0; i < blocks * block; i++) {
        host[i] = (uint8_t)splitmix64(state);
    }
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *h = host + b * block + (q6_k ? 208 : 0);
        for (size_t j = 0; j < (q6_k ? 1U : 2U); j++) {
            const uint16_t half = (uint16_t)(0x2000U + splitmix64(state) % 0x800U);
            memcpy(h + 2 * j, &half, sizeof half);
        }
    }
    uint8_t *device = upload(host, blocks * block);
    free(host);
    return device;
}

/* Whether n floats at two device addresses hold the same bits. */
static bool same_device_bits(const float *a, const float *b, size_t n)
{
    float *ha = zalloc(n * sizeof *ha);
    float *hb = zalloc(n * sizeof *hb);
    const bool same = download(ha, a, n * sizeof *ha) && download(hb, b, n * sizeof *hb) &&
                      memcmp(ha, hb, n * sizeof *ha) == 0;
    free(ha);
    free(hb);
    return same;
}

/* Whether n halves at two device addresses hold the same bits. */
static bool same_device_halves(const uint16_t *a, const uint16_t *b, size_t n)
{
    uint16_t *ha = zalloc(n * sizeof *ha);
    uint16_t *hb = zalloc(n * sizeof *hb);
    const bool same = download(ha, a, n * sizeof *ha) && download(hb, b, n * sizeof *hb) &&
                      memcmp(ha, hb, n * sizeof *ha) == 0;
    free(ha);
    free(hb);
    return same;
}

RF_TEST(router_has_the_bits_of_two_products)
{
    require_gpu();
    uint64_t state = 41;
    const uint32_t rows = 100;
    const uint32_t k = 264;
    float *router = random_device((size_t)rows * k, 1.0f, &state);
    float *shared = random_device(k, 1.0f, &state);
    float *x = random_device((size_t)k * RF_QWEN4_TOKENS_MAX, 1.0f, &state);
    float *want = upload(nullptr, (size_t)rows * RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *got = upload(nullptr, (size_t)rows * RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *want_s = upload(nullptr, RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *got_s = upload(nullptr, RF_QWEN4_TOKENS_MAX * sizeof(float));
    for (uint32_t tokens = 1; tokens <= RF_QWEN4_TOKENS_MAX; tokens += 3) {
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_matvec_f32(router, rows, k, x, want, tokens, nullptr)));
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_matvec_f32(shared, 1, k, x, want_s, tokens, nullptr)));
        RF_CHECK(
            RF_HIP_CHECK(rf_qwen4_router(router, rows, shared, k, x, tokens, got, got_s, nullptr)));
        RF_CHECK(same_device_bits(got, want, (size_t)rows * tokens));
        RF_CHECK(same_device_bits(got_s, want_s, tokens));
    }
    release(router);
    release(shared);
    release(x);
    release(want);
    release(got);
    release(want_s);
    release(got_s);
}

/* BF16 weights give the bits their values give as F32: the kernel differs only in the load. */
RF_TEST(router_bf16_has_the_f32_routers_bits)
{
    require_gpu();
    enum {
        ROWS = 100,
        K = 264
    };
    uint64_t state = 43;
    const size_t n = (size_t)(ROWS + 1) * K; /* the router's rows, then the shared row */
    float *wide = zalloc(n * sizeof *wide);
    uint16_t *narrow = zalloc(n * sizeof *narrow);
    for (size_t i = 0; i < n; i++) {
        const uint32_t bits = float_bits(random_float(&state, 1.0f)) & 0xFFFF0000U;
        wide[i] = bits_float(bits);
        narrow[i] = (uint16_t)(bits >> 16);
    }
    float *d_wide = upload(wide, n * sizeof *wide);
    uint16_t *d_narrow = upload(narrow, n * sizeof *narrow);
    float *x = random_device((size_t)K * RF_QWEN4_TOKENS_MAX, 1.0f, &state);
    float *want = upload(nullptr, (size_t)ROWS * RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *got = upload(nullptr, (size_t)ROWS * RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *want_s = upload(nullptr, RF_QWEN4_TOKENS_MAX * sizeof(float));
    float *got_s = upload(nullptr, RF_QWEN4_TOKENS_MAX * sizeof(float));
    for (uint32_t tokens = 1; tokens <= RF_QWEN4_TOKENS_MAX; tokens += 3) {
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_router(d_wide, ROWS, d_wide + (size_t)ROWS * K, K, x, tokens,
                                              want, want_s, nullptr)));
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_router_bf16(d_narrow, ROWS, d_narrow + (size_t)ROWS * K, K,
                                                   x, tokens, got, got_s, nullptr)));
        RF_CHECK(same_device_bits(got, want, (size_t)ROWS * tokens));
        RF_CHECK(same_device_bits(got_s, want_s, tokens));
    }
    /* its arguments, as rf_qwen4_router's */
    RF_CHECK(rf_qwen4_router_bf16(d_narrow, 0, d_narrow, K, x, 1, got, got_s, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_qwen4_router_bf16(d_narrow, ROWS, d_narrow, K + 4, x, 1, got, got_s, nullptr) ==
             hipErrorInvalidValue);
    free(wide);
    free(narrow);
    release(d_wide);
    release(d_narrow);
    release(x);
    release(want);
    release(got);
    release(want_s);
    release(got_s);
}

RF_TEST(moe_out_has_the_bits_of_weighted_sum_and_ffn_out)
{
    require_gpu();
    uint64_t state = 42;
    const uint32_t used = 8;
    const uint32_t n = 300;
    const uint32_t tokens = 3;
    float *picks = random_device((size_t)used * n * tokens, 1.0f, &state);
    float *weights = random_device((size_t)used * tokens, 1.0f, &state);
    float *shared = random_device((size_t)n * tokens, 1.0f, &state);
    float *gate = random_device(tokens, 4.0f, &state);
    float *moe = upload(nullptr, (size_t)n * tokens * sizeof(float));
    float *want = upload(nullptr, (size_t)n * tokens * sizeof(float));
    float *got = upload(nullptr, (size_t)n * tokens * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_weighted_sum(picks, weights, used, n, tokens, moe, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_ffn_out(moe, shared, gate, n, tokens, want, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_qwen4_moe_out(picks, weights, used, shared, gate, n, tokens, got, nullptr)));
    RF_CHECK(same_device_bits(got, want, (size_t)n * tokens));
    release(picks);
    release(weights);
    release(shared);
    release(gate);
    release(moe);
    release(want);
    release(got);
}

/* The experts' and shared expert's down products, fused, against one expert-product call each
 * (the shared expert as an expert of stride 0). */
static void check_down(bool q6_k, uint32_t rows, uint32_t k, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    const uint32_t experts = 5;
    const uint32_t used = 3;
    const uint32_t n_ids = used * tokens;
    const size_t row_blocks = (size_t)rows * (k / 256);
    const size_t stride = row_blocks * (q6_k ? 210 : 144);
    uint8_t *w = random_quant(q6_k, row_blocks * experts, &state);
    uint8_t *shared = random_quant(q6_k, row_blocks, &state);
    int32_t ids[3 * RF_QWEN4_TOKENS_MAX];
    for (uint32_t i = 0; i < n_ids; i++) {
        ids[i] = (int32_t)(splitmix64(&state) % experts);
    }
    int32_t *d_ids = upload(ids, n_ids * sizeof *ids);
    float *x = random_device((size_t)k * n_ids, 1.0f, &state);
    float *sx = random_device((size_t)k * tokens, 1.0f, &state);
    float *want = upload(nullptr, (size_t)rows * n_ids * sizeof(float));
    float *got = upload(nullptr, (size_t)rows * n_ids * sizeof(float));
    float *want_s = upload(nullptr, (size_t)rows * tokens * sizeof(float));
    float *got_s = upload(nullptr, (size_t)rows * tokens * sizeof(float));
    if (q6_k) {
        RF_CHECK(RF_HIP_CHECK(
            rf_qwen4_moe_matvec_q6_k(w, stride, rows, k, d_ids, n_ids, 1, x, k, want, nullptr)));
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_moe_matvec_q6_k(shared, 0, rows, k, d_ids, tokens, 1, sx, k,
                                                       want_s, nullptr)));
    } else {
        RF_CHECK(RF_HIP_CHECK(
            rf_moe_matvec_q4_k(w, stride, rows, k, d_ids, n_ids, x, k, want, nullptr)));
        RF_CHECK(RF_HIP_CHECK(
            rf_moe_matvec_q4_k(shared, 0, rows, k, d_ids, tokens, sx, k, want_s, nullptr)));
    }
    const struct rf_qwen4_down_args a = {.weights = w,
                                         .expert_stride = stride,
                                         .ids = d_ids,
                                         .n_ids = n_ids,
                                         .x = x,
                                         .shared = shared,
                                         .shared_x = sx,
                                         .tokens = tokens,
                                         .rows = rows,
                                         .k = k,
                                         .y = got,
                                         .shared_y = got_s};
    RF_CHECK(
        RF_HIP_CHECK(q6_k ? rf_qwen4_down_q6_k(&a, nullptr) : rf_qwen4_down_q4_k(&a, nullptr)));
    RF_CHECK(same_device_bits(got, want, (size_t)rows * n_ids));
    RF_CHECK(same_device_bits(got_s, want_s, (size_t)rows * tokens));
    release(w);
    release(shared);
    release(d_ids);
    release(x);
    release(sx);
    release(want);
    release(got);
    release(want_s);
    release(got_s);
}

RF_TEST(down_has_the_bits_of_expert_products)
{
    require_gpu();
    check_down(false, 100, 512, 1, 51);
    check_down(false, 37, 768, 4, 52);
    check_down(false, 70, 512, 8, 55);
    check_down(true, 100, 512, 1, 53);
    check_down(true, 37, 768, 4, 54);
    check_down(true, 70, 512, 8, 56);
}

/* The experts' and shared expert's gate, up and swiglu, fused, against the separate calls. */
static void check_gate_up(uint32_t ff, uint32_t k, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    const uint32_t experts = 5;
    const uint32_t used = 3;
    const uint32_t n_ids = used * tokens;
    const size_t row_blocks = (size_t)ff * (k / 256);
    const size_t stride = row_blocks * 144;
    uint8_t *gate = random_quant(false, row_blocks * experts, &state);
    uint8_t *up = random_quant(false, row_blocks * experts, &state);
    uint8_t *s_gate = random_quant(false, row_blocks, &state);
    uint8_t *s_up = random_quant(false, row_blocks, &state);
    int32_t ids[3 * RF_QWEN4_TOKENS_MAX];
    for (uint32_t i = 0; i < n_ids; i++) {
        ids[i] = (int32_t)(splitmix64(&state) % experts);
    }
    int32_t *d_ids = upload(ids, n_ids * sizeof *ids);
    float *x = random_device((size_t)k * tokens, 0.2f, &state);
    const size_t n = (size_t)ff * (n_ids + tokens);
    float *g = upload(nullptr, n * sizeof(float));
    float *u = upload(nullptr, n * sizeof(float));
    float *want = upload(nullptr, n * sizeof(float));
    float *got = upload(nullptr, n * sizeof(float));
    float *s_g = g + (size_t)ff * n_ids;
    float *s_u = u + (size_t)ff * n_ids;
    RF_CHECK(RF_HIP_CHECK(
        rf_moe_matvec_q4_k_tokens(gate, stride, ff, k, d_ids, used, tokens, x, k, g, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_moe_matvec_q4_k_tokens(up, stride, ff, k, d_ids, used, tokens, x, k, u, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_moe_matvec_q4_k_tokens(s_gate, 0, ff, k, d_ids, 1, tokens, x, k, s_g, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_moe_matvec_q4_k_tokens(s_up, 0, ff, k, d_ids, 1, tokens, x, k, s_u, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_silu_mul(g, u, (uint32_t)n, want, nullptr)));
    const struct rf_qwen4_gate_up_args a = {.gate = gate,
                                            .up = up,
                                            .expert_stride = stride,
                                            .ids = d_ids,
                                            .n_ids = n_ids,
                                            .ids_per_x = used,
                                            .shared_gate = s_gate,
                                            .shared_up = s_up,
                                            .tokens = tokens,
                                            .x = x,
                                            .x_stride = k,
                                            .ff = ff,
                                            .k = k,
                                            .e_act = got,
                                            .s_act = got + (size_t)ff * n_ids};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_gate_up_q4_k(&a, nullptr)));
    RF_CHECK(same_device_bits(got, want, n));
    release(gate);
    release(up);
    release(s_gate);
    release(s_up);
    release(d_ids);
    release(x);
    release(g);
    release(u);
    release(want);
    release(got);
}

RF_TEST(gate_up_has_the_bits_of_expert_products_and_swiglu)
{
    require_gpu();
    check_gate_up(100, 512, 1, 61);
    check_gate_up(37, 768, 5, 62);
    check_gate_up(70, 512, 8, 63);
    check_gate_up(37, 2048, 3, 64); /* the model's 8 blocks a row: the unrolled kernel */
}

/* The mixer's post and norm, fused, against rf_qwen4_hc_post and the grouped rf_qwen4_norm. */
static void check_post_norm(bool post, uint32_t n, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    const uint32_t hc = 4;
    const size_t width = (size_t)hc * n;
    float *block = random_device((size_t)n * tokens, 1.0f, &state);
    float *inject = random_device((size_t)hc * tokens, 2.0f, &state);
    float *weight = random_device(width, 1.0f, &state);
    float *res = random_device(width * tokens, 1.0f, &state);
    float *res2 = upload(nullptr, width * tokens * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        hipMemcpy(res2, res, width * tokens * sizeof(float), hipMemcpyDeviceToDevice)));
    float *want = upload(nullptr, width * tokens * sizeof(float));
    float *got = upload(nullptr, width * tokens * sizeof(float));
    if (post) {
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post(block, inject, n, hc, tokens, res, nullptr)));
    }
    const struct rf_qwen4_norm_args norm = {.x = res,
                                            .x_stride = n,
                                            .x_token = width,
                                            .weight = weight,
                                            .w_stride = n,
                                            .y = want,
                                            .y_stride = n,
                                            .y_token = width,
                                            .rows = hc,
                                            .tokens = tokens,
                                            .n = n,
                                            .eps = 1e-6f,
                                            .post = 1.0f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&norm, nullptr)));
    const struct rf_qwen4_hc_post_norm_args a = {.block = post ? block : nullptr,
                                                 .inject = inject,
                                                 .res = res2,
                                                 .weight = weight,
                                                 .xn = got,
                                                 .n = n,
                                                 .hc = hc,
                                                 .tokens = tokens,
                                                 .eps = 1e-6f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post_norm(&a, nullptr)));
    RF_CHECK(same_device_bits(res2, res, width * tokens));
    RF_CHECK(same_device_bits(got, want, width * tokens));
    release(block);
    release(inject);
    release(weight);
    release(res);
    release(res2);
    release(want);
    release(got);
}

RF_TEST(hc_post_norm_has_the_bits_of_post_and_norm)
{
    require_gpu();
    check_post_norm(true, 2048, 1, 71);
    check_post_norm(true, 300, 5, 72);
    check_post_norm(false, 1000, 2, 73);
}

/* A prefill's post and norm, which stores the norm as f16 and the streams' scales, against the
 * one that stores floats and rf_to_f16. */
static void check_post_norm_halves(bool post, uint32_t n, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    const uint32_t hc = 4;
    const size_t width = (size_t)hc * n;
    const size_t count = width * tokens;
    float *block = random_device((size_t)n * tokens, 1.0f, &state);
    float *inject = random_device((size_t)hc * tokens, 2.0f, &state);
    float *weight = random_device(width, 1.0f, &state);
    float *res = random_device(count, 1.0f, &state);
    float *res2 = upload(nullptr, count * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(res2, res, count * sizeof(float), hipMemcpyDeviceToDevice)));
    float *xn = upload(nullptr, count * sizeof(float));
    uint16_t *want = upload(nullptr, count * sizeof(uint16_t));
    uint16_t *got = upload(nullptr, count * sizeof(uint16_t));
    float *scales = upload(nullptr, (size_t)hc * tokens * sizeof(float));
    struct rf_qwen4_hc_post_norm_args a = {.block = post ? block : nullptr,
                                           .inject = inject,
                                           .res = res,
                                           .weight = weight,
                                           .xn = xn,
                                           .n = n,
                                           .hc = hc,
                                           .tokens = tokens,
                                           .eps = 1e-6f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post_norm(&a, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(xn, width, tokens, (uint32_t)width, want, width, nullptr)));
    a.xn16 = got; /* both outputs, or halves without scales: refused */
    RF_CHECK(rf_qwen4_hc_post_norm(&a, nullptr) == hipErrorInvalidValue);
    a.xn = nullptr;
    RF_CHECK(rf_qwen4_hc_post_norm(&a, nullptr) == hipErrorInvalidValue);
    a.res = res2;
    a.scales = scales;
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post_norm(&a, nullptr)));
    RF_CHECK(same_device_bits(res2, res, count));
    RF_CHECK(same_device_halves(got, want, count));
    void *all[] = {block, inject, weight, res, res2, xn, want, got, scales};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(hc_post_norm_as_f16_has_the_bits_of_the_norm_rounded)
{
    require_gpu();
    check_post_norm_halves(true, 2048, 3, 61);
    check_post_norm_halves(true, 300, 5, 62);
    check_post_norm_halves(false, 1000, 2, 63);
}

/* A prefill's up product that mixes, from the f16 post and norm's scales, against rf_gemm_bf16
 * and rf_qwen4_hc_pre of the float norm. */
static void check_hc_up_gemm(uint32_t n, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    enum {
        HC = 4,
        RANK = 256
    };
    const size_t width = (size_t)HC * n;
    const size_t count = width * tokens;
    uint16_t *w16 = zalloc(width * RANK * sizeof *w16);
    for (size_t i = 0; i < width * RANK; i++) {
        w16[i] = bf16_bits(random_float(&state, 0.5f));
    }
    uint8_t *weights = upload(w16, width * RANK * sizeof *w16);
    float *norm = random_device(width, 1.0f, &state);
    float *res = random_device(count, 1.0f, &state);
    float *lo = random_device((size_t)RANK * tokens, 1.0f, &state);
    uint16_t *lo16 = upload(nullptr, (size_t)RANK * tokens * sizeof(uint16_t));
    float *xn = upload(nullptr, count * sizeof(float));
    uint16_t *xn16 = upload(nullptr, count * sizeof(uint16_t));
    float *scales = upload(nullptr, (size_t)HC * tokens * sizeof(float));
    float *gate = upload(nullptr, count * sizeof(float));
    float *want = upload(nullptr, (size_t)n * tokens * sizeof(float));
    float *got = upload(nullptr, (size_t)n * tokens * sizeof(float));
    struct rf_qwen4_hc_post_norm_args pn = {
        .res = res, .weight = norm, .xn = xn, .n = n, .hc = HC, .tokens = tokens, .eps = 1e-6f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post_norm(&pn, nullptr)));
    pn.xn = nullptr;
    pn.xn16 = xn16;
    pn.scales = scales;
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_post_norm(&pn, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(lo, RANK, tokens, RANK, lo16, RANK, nullptr)));
    const struct rf_q4_k_segment up = {
        .weights = weights, .x16 = lo16, .y = gate, .rows = (uint32_t)width};
    RF_CHECK(RF_HIP_CHECK(rf_gemm_bf16(&up, RANK, tokens, 1, nullptr, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_pre(xn, gate, n, HC, tokens, want, nullptr)));
    const struct rf_qwen4_hc_up_gemm_args a = {.weights = (const uint16_t *)(const void *)weights,
                                               .lo16 = lo16,
                                               .res = res,
                                               .scales = scales,
                                               .norm = norm,
                                               .mixed = got,
                                               .n = n,
                                               .tokens = tokens};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_up_gemm(&a, nullptr)));
    RF_CHECK(same_device_bits(got, want, (size_t)n * tokens));
    void *all[] = {weights, norm, res, lo, lo16, xn, xn16, scales, gate, want, got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
    free(w16);
}

RF_TEST(hc_up_gemm_has_the_bits_of_the_product_and_the_mix)
{
    require_gpu();
    check_hc_up_gemm(128, 100, 64); /* two column tiles, three of tokens with the last in part */
    check_hc_up_gemm(200, 48, 65);  /* a last column tile of 8 */
    check_hc_up_gemm(70, 17, 66);   /* a wave's columns in part */
}

/* The mixer's up half, fused, against rf_qwen4_hc_low, the BF16 product and rf_qwen4_hc_pre.
 * n of at least RF_QWEN4_SPLIT_ROWS / 4, as the model's: the fused kernel is the wave-a-row
 * product's arithmetic. */
static void check_hc_up(uint32_t n, uint32_t rank, bool inject, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    const uint32_t hc = 4;
    const uint32_t rows = hc * n;
    const uint32_t n_inject = inject ? hc : 0;
    uint16_t *w16 = zalloc((size_t)rows * rank * sizeof *w16);
    for (size_t i = 0; i < (size_t)rows * rank; i++) {
        w16[i] = bf16_bits(random_float(&state, 0.5f));
    }
    uint16_t *w = upload(w16, (size_t)rows * rank * sizeof *w16);
    free(w16);
    float *down = random_device((size_t)(rank + n_inject) * tokens, 4.0f, &state);
    float *xn = random_device((size_t)rows * tokens, 1.0f, &state);
    float *lo = upload(nullptr, (size_t)rank * tokens * sizeof(float));
    float *inj = upload(nullptr, (size_t)hc * tokens * sizeof(float));
    float *inj2 = upload(nullptr, (size_t)hc * tokens * sizeof(float));
    float *gate = upload(nullptr, (size_t)rows * tokens * sizeof(float));
    float *gate2 = upload(nullptr, (size_t)rows * tokens * sizeof(float));
    float *mixed = upload(nullptr, (size_t)n * tokens * sizeof(float));
    float *mixed2 = upload(nullptr, (size_t)n * tokens * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_low(down, rank, n_inject, hc, tokens, lo, inj, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_matvec_bf16(w, rows, rank, lo, gate, tokens, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_pre(xn, gate, n, hc, tokens, mixed, nullptr)));
    const struct rf_qwen4_hc_up_args a = {.weights = w,
                                          .down = down,
                                          .xn = xn,
                                          .inject = inj2,
                                          .gate = gate2,
                                          .mixed = mixed2,
                                          .n = n,
                                          .hc = hc,
                                          .rank = rank,
                                          .n_inject = n_inject,
                                          .tokens = tokens};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_hc_up(&a, nullptr)));
    RF_CHECK(same_device_bits(gate2, gate, (size_t)rows * tokens));
    RF_CHECK(same_device_bits(mixed2, mixed, (size_t)n * tokens));
    if (inject) {
        RF_CHECK(same_device_bits(inj2, inj, (size_t)hc * tokens));
    }
    release(w);
    release(down);
    release(xn);
    release(lo);
    release(inj);
    release(inj2);
    release(gate);
    release(gate2);
    release(mixed);
    release(mixed2);
}

RF_TEST(hc_up_has_the_bits_of_low_product_and_pre)
{
    require_gpu();
    check_hc_up(2048, 256, true, 1, 81);
    check_hc_up(300, 72, false, 3, 82);
    check_hc_up(256, 256, true, RF_QWEN4_TOKENS_MAX, 83);
}

/* A norm with a gate against rf_qwen4_norm and then rf_qwen4_mul_sigmoid: rows of n with a
 * weight, the gates wider apart than the rows, and a token's than its rows. */
static void check_gated_norm(uint32_t n, uint32_t rows, uint32_t tokens, bool weighted,
                             uint64_t seed)
{
    uint64_t state = seed;
    const size_t token = (size_t)rows * n;
    const size_t gate_stride = n + 5;
    const size_t gate_token = rows * gate_stride + 3;
    float *x = random_device(token * tokens, 3.0f, &state);
    float *weight = random_device(n, 2.0f, &state);
    float *gate = random_device(gate_token * tokens, 9.0f, &state);
    float *normed = upload(nullptr, token * tokens * sizeof(float));
    float *want = upload(nullptr, token * tokens * sizeof(float));
    float *got = upload(nullptr, token * tokens * sizeof(float));
    struct rf_qwen4_norm_args a = {.x = x,
                                   .x_stride = n,
                                   .x_token = token,
                                   .weight = weighted ? weight : nullptr,
                                   .y = normed,
                                   .y_stride = n,
                                   .y_token = token,
                                   .rows = rows,
                                   .tokens = tokens,
                                   .n = n,
                                   .eps = 1e-6f,
                                   .post = weighted ? 1.0f : 0.25f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&a, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_mul_sigmoid(normed, gate, gate_stride, gate_token, rows, n,
                                               tokens, want, nullptr)));
    a.y = got;
    a.gate = gate;
    a.gate_stride = gate_stride;
    a.gate_token = gate_token;
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&a, nullptr)));
    RF_CHECK(same_device_bits(got, want, token * tokens));
    RF_CHECK(!same_device_bits(got, normed, token * tokens)); /* (the gates did something) */
    void *all[] = {x, weight, gate, normed, want, got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(gated_norm_has_the_bits_of_norm_and_mul_sigmoid)
{
    require_gpu();
    check_gated_norm(128, 32, 1, true, 71); /* the DeltaNet's heads */
    check_gated_norm(128, 32, 5, true, 72);
    check_gated_norm(50, 3, 2, false, 73);
    check_gated_norm(4000, 2, 2, true, 74); /* the wide kernel */
}

/* The delta rule computing its gates against rf_qwen4_ssm_gates and then the rule: outputs
 * and state, in passes of `pass` tokens (few: in memory; many: in registers). */
static void check_delta_gates(uint32_t pass, uint64_t seed)
{
    uint64_t state = seed;
    const size_t qk_token = (size_t)DELTA_K_HEADS * DELTA_DIM;
    const size_t v_token = (size_t)DELTA_V_HEADS * DELTA_DIM;
    const size_t state_n = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM;
    float *q = random_device(DELTA_TOKENS * qk_token, 0.1f, &state);
    float *k = random_device(DELTA_TOKENS * qk_token, 0.1f, &state);
    float *v = random_device(DELTA_TOKENS * v_token, 1.0f, &state);
    float *ba = random_device((size_t)DELTA_TOKENS * 2 * DELTA_V_HEADS, 3.0f, &state);
    float *dt = random_device(DELTA_V_HEADS, 1.0f, &state);
    float neg[DELTA_V_HEADS];
    for (size_t h = 0; h < DELTA_V_HEADS; h++) {
        neg[h] = -0.2f - 0.1f * (float)h; /* a decay: exp(g) below 1 */
    }
    float *a = upload(neg, sizeof neg);
    float *g = upload(nullptr, (size_t)DELTA_TOKENS * DELTA_V_HEADS * sizeof(float));
    float *beta = upload(nullptr, (size_t)DELTA_TOKENS * DELTA_V_HEADS * sizeof(float));
    float *states[2] = {random_device(state_n, 0.5f, &state), nullptr};
    states[1] = upload(nullptr, state_n * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        hipMemcpy(states[1], states[0], state_n * sizeof(float), hipMemcpyDeviceToDevice)));
    float *out[2] = {upload(nullptr, DELTA_TOKENS * v_token * sizeof(float)),
                     upload(nullptr, DELTA_TOKENS * v_token * sizeof(float))};
    RF_CHECK(
        RF_HIP_CHECK(rf_qwen4_ssm_gates(ba, dt, a, DELTA_V_HEADS, DELTA_TOKENS, beta, g, nullptr)));
    for (int inside = 0; inside < 2; inside++) {
        for (uint32_t t0 = 0; t0 < DELTA_TOKENS; t0 += pass) {
            const struct rf_qwen4_delta_args args = {
                .q = q + t0 * qk_token,
                .k = k + t0 * qk_token,
                .qk_token = qk_token,
                .v = v + t0 * v_token,
                .v_token = v_token,
                .g = inside ? nullptr : g + (size_t)t0 * DELTA_V_HEADS,
                .beta = inside ? nullptr : beta + (size_t)t0 * DELTA_V_HEADS,
                .ba = inside ? ba + (size_t)t0 * 2 * DELTA_V_HEADS : nullptr,
                .dt = dt,
                .a = a,
                .k_heads = DELTA_K_HEADS,
                .v_heads = DELTA_V_HEADS,
                .tokens = DELTA_TOKENS - t0 < pass ? DELTA_TOKENS - t0 : pass,
                .state = {.base = states[inside]},
                .out = out[inside] + t0 * v_token};
            RF_CHECK(RF_HIP_CHECK(rf_qwen4_delta(&args, nullptr)));
        }
    }
    RF_CHECK(same_device_bits(out[1], out[0], DELTA_TOKENS * v_token));
    RF_CHECK(same_device_bits(states[1], states[0], state_n));
    void *all[] = {q, k, v, ba, dt, a, g, beta, states[0], states[1], out[0], out[1]};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(delta_rule_computes_its_gates_as_ssm_gates_does)
{
    require_gpu();
    check_delta_gates(1, 75);
    check_delta_gates(7, 76);
    check_delta_gates(DELTA_TOKENS, 77); /* in registers */
}

/* ------------------------------------------------ the drafter's norm and pick */

/* RMS norm of rows of n (both kernels: up to 3072 a thread holds 12 values, above 32), against
 * the definition in doubles. */
static void check_norm(uint32_t n, uint32_t rows, uint64_t seed)
{
    uint64_t state = seed;
    const size_t count = (size_t)n * rows;
    float *x = zalloc(count * sizeof *x);
    float *w = zalloc(n * sizeof *w);
    float *y = zalloc(count * sizeof *y);
    for (size_t i = 0; i < count; i++) {
        x[i] = random_float(&state, 3.0f);
    }
    for (uint32_t i = 0; i < n; i++) {
        w[i] = random_float(&state, 2.0f);
    }
    float *d_x = upload(x, count * sizeof *x);
    float *d_w = upload(w, n * sizeof *w);
    float *d_y = upload(nullptr, count * sizeof *y);
    const struct rf_qwen4_norm_args a = {.x = d_x,
                                         .x_stride = n,
                                         .weight = d_w,
                                         .y = d_y,
                                         .y_stride = n,
                                         .rows = rows,
                                         .tokens = 1,
                                         .n = n,
                                         .eps = 1e-6f,
                                         .post = 1.0f};
    if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&a, nullptr))) && download(y, d_y, count * sizeof *y)) {
        double worst = 0.0;
        for (uint32_t r = 0; r < rows; r++) {
            double squares = 0.0;
            for (uint32_t i = 0; i < n; i++) {
                const double v = (double)x[(size_t)r * n + i];
                squares += v * v;
            }
            const double scale = 1.0 / sqrt(squares / n + 1e-6);
            for (uint32_t i = 0; i < n; i++) {
                const size_t at = (size_t)r * n + i;
                const double want = (double)x[at] * scale * (double)w[i];
                const double err = fabs((double)y[at] - want) / (fabs(want) + 1e-3);
                worst = err > worst ? err : worst;
            }
        }
        if (!RF_CHECK(worst < 1e-5)) {
            printf("  n %u: worst relative error %.3g\n", n, worst);
        }
    }
    release(d_x);
    release(d_w);
    release(d_y);
    free(x);
    free(w);
    free(y);
}

RF_TEST(norm_takes_rows_up_to_a_whole_residual)
{
    require_gpu();
    check_norm(2048, 4, 81);
    check_norm(3072, 2, 82); /* the last width of 12 a thread */
    check_norm(3073, 2, 83); /* the first of 32 */
    check_norm(RF_QWEN4_NORM_MAX_N, 3, 84);
    float *d = upload(nullptr, sizeof(float));
    const struct rf_qwen4_norm_args wider = {
        .x = d, .y = d, .rows = 1, .tokens = 1, .n = RF_QWEN4_NORM_MAX_N + 1};
    RF_CHECK(rf_qwen4_norm(&wider, nullptr) == hipErrorInvalidValue);
    release(d);
}

enum {
    NR_ROWS = 5,
    NR_TOKENS = 20 /* 100 rows: a wave each */
};

/* Many rows of up to 256 values take a wave each: the bits each has in a call of its own, a
 * workgroup's. Rows and tokens apart by more than their values; in_place: y is x. */
static void check_norm_rows(uint32_t n, bool gated, bool in_place, uint64_t seed)
{
    uint64_t state = seed;
    const size_t stride = (size_t)n + 3;
    const size_t token = NR_ROWS * stride + 7;
    const size_t count = token * NR_TOKENS;
    float *h = zalloc(count * sizeof *h);
    for (size_t i = 0; i < count; i++) {
        h[i] = random_float(&state, 3.0f);
    }
    float *x = upload(h, count * sizeof *h);
    float *want = upload(h, count * sizeof *h);
    float *got = in_place ? x : upload(h, count * sizeof *h);
    float *w = random_device((size_t)NR_ROWS * n, 2.0f, &state);
    float *gate = random_device(count, 4.0f, &state);
    struct rf_qwen4_norm_args a = {.x = x,
                                   .x_stride = stride,
                                   .x_token = token,
                                   .weight = w,
                                   .w_stride = n,
                                   .y = got,
                                   .y_stride = stride,
                                   .y_token = token,
                                   .rows = NR_ROWS,
                                   .tokens = NR_TOKENS,
                                   .n = n,
                                   .eps = 1e-6f,
                                   .post = gated ? 1.0f : 0.25f,
                                   .gate = gated ? gate : nullptr,
                                   .gate_stride = stride,
                                   .gate_token = token};
    for (size_t r = 0; r < (size_t)NR_ROWS * NR_TOKENS; r++) {
        const size_t at = r / NR_ROWS * token + r % NR_ROWS * stride;
        struct rf_qwen4_norm_args one = a;
        one.x = x + at;
        one.weight = w + r % NR_ROWS * n;
        one.y = want + at;
        one.gate = gated ? gate + at : nullptr;
        one.rows = 1;
        one.tokens = 1;
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&one, nullptr)));
    }
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&a, nullptr)));
    RF_CHECK(same_device_bits(got, want, count));
    release(x);
    release(want);
    if (!in_place) {
        release(got);
    }
    release(w);
    release(gate);
    free(h);
}

RF_TEST(norm_of_many_rows_has_the_bits_of_each_row_alone)
{
    require_gpu();
    check_norm_rows(128, false, false, 91); /* the delta rule's heads */
    check_norm_rows(128, true, false, 92);  /* its output's, gated */
    check_norm_rows(256, false, true, 93);  /* attention's, in place */
    check_norm_rows(100, true, true, 94);   /* a last wave in part */
    check_norm_rows(31, false, false, 95);  /* less than a wave */
}

/* ------------------------------------------------ rings of states */

enum {
    RING_SLOTS = 9,
    RING_FROM = 6, /* the pass's slot: its tokens' slots wrap around */
    RING_TOKENS = 12,
    RING_MAX_FLOATS = 1 << 24 /* a slot's, at most */
};

static const float ring_marker = -12345.0f; /* in the slots a pass must not write */

/* A ring of RING_SLOTS slots of n floats on the device: start in slot RING_FROM, the marker in
 * the others. */
static float *ring_upload(const float *start, size_t n)
{
    if (n == 0 || n > RING_MAX_FLOATS) {
        abort();
    }
    float *host = zalloc(RING_SLOTS * n * sizeof *host);
    for (size_t i = 0; i < RING_SLOTS * n; i++) {
        host[i] = ring_marker;
    }
    memcpy(host + RING_FROM * n, start, n * sizeof *start);
    float *d = upload(host, RING_SLOTS * n * sizeof *host);
    free(host);
    return d;
}

/* After a pass of `tokens` from RING_FROM (got: the ring, RING_SLOTS x n): each slot holds what
 * it should, want[t] (n floats) being the state after token t: with fewer tokens than slots,
 * every token's in its slot; otherwise only the last's. The pass's own slot keeps start unless
 * a token's state lands there; the others keep the marker. */
static void check_ring(const float *got, const float *start, const float *want, size_t n,
                       uint32_t tokens)
{
    if (got == nullptr || start == nullptr || want == nullptr) {
        abort();
    }
    for (uint32_t k = 0; k < RING_SLOTS; k++) {
        const float *slot = got + (size_t)k * n;
        const uint32_t t = (k + RING_SLOTS - RING_FROM - 1) % RING_SLOTS; /* its token */
        const bool kept = tokens < RING_SLOTS ? t < tokens : t == (tokens - 1) % RING_SLOTS;
        const float *expect = nullptr;
        if (kept) {
            expect = want + (size_t)(tokens < RING_SLOTS ? t : tokens - 1) * n;
        } else if (k == RING_FROM) {
            expect = start;
        }
        bool ok = true;
        for (size_t i = 0; i < n && ok; i++) {
            ok = expect != nullptr ? same_bits(slot + i, expect + i, 1) : slot[i] == ring_marker;
        }
        const char *what = "untouched";
        if (kept) {
            what = "a token's";
        } else if (k == RING_FROM) {
            what = "the start";
        }
        if (!RF_CHECK(ok)) {
            printf("  %u tokens: slot %u (%s) is wrong\n", tokens, k, what);
        }
    }
}

/* One pass of the delta rule on a ring (slots 0: in place on a single state): out and the
 * ring back. */
static void delta_ring_pass(const float *d_in, float *d_ring, uint32_t slots, uint32_t from,
                            uint32_t t0, uint32_t tokens, float *d_out)
{
    const size_t qk_token = (size_t)DELTA_K_HEADS * DELTA_DIM;
    const size_t v_token = (size_t)DELTA_V_HEADS * DELTA_DIM;
    const float *q = d_in;
    const float *k = q + DELTA_TOKENS * qk_token;
    const float *v = k + DELTA_TOKENS * qk_token;
    const float *g = v + DELTA_TOKENS * v_token;
    const float *beta = g + (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    const struct rf_qwen4_delta_args args = {
        .q = q + t0 * qk_token,
        .k = k + t0 * qk_token,
        .qk_token = qk_token,
        .v = v + t0 * v_token,
        .v_token = v_token,
        .g = g + (size_t)t0 * DELTA_V_HEADS,
        .beta = beta + (size_t)t0 * DELTA_V_HEADS,
        .k_heads = DELTA_K_HEADS,
        .v_heads = DELTA_V_HEADS,
        .tokens = tokens,
        .state = {.base = d_ring,
                  .stride = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM,
                  .slots = slots,
                  .from = from},
        .out = d_out + t0 * v_token};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_delta(&args, nullptr)));
}

RF_TEST(delta_rule_keeps_each_tokens_state_in_its_slot)
{
    require_gpu();
    const size_t qk_n = (size_t)DELTA_TOKENS * DELTA_K_HEADS * DELTA_DIM;
    const size_t v_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS * DELTA_DIM;
    const size_t gb_n = (size_t)DELTA_TOKENS * DELTA_V_HEADS;
    const size_t in_n = 2 * qk_n + v_n + 2 * gb_n;
    const size_t n = (size_t)DELTA_V_HEADS * DELTA_DIM * DELTA_DIM;
    float *in = zalloc(in_n * sizeof *in);
    float *start = zalloc(n * sizeof *start);
    uint64_t rng = 43;
    for (size_t i = 0; i < in_n; i++) {
        in[i] = random_float(&rng, 0.3f);
    }
    for (size_t i = 0; i < gb_n; i++) {
        in[2 * qk_n + v_n + i] = -0.1f + random_float(&rng, 0.05f);
        in[2 * qk_n + v_n + gb_n + i] = 0.5f + random_float(&rng, 0.4f);
    }
    for (size_t i = 0; i < n; i++) {
        start[i] = random_float(&rng, 0.1f);
    }
    float *d_in = upload(in, in_n * sizeof *in);
    /* the states after each token, a token at a time in place */
    float *want = zalloc(RING_TOKENS * n * sizeof *want);
    float *want_out = zalloc(v_n * sizeof *want_out);
    float *d_state = upload(start, n * sizeof *start);
    float *d_out = upload(nullptr, v_n * sizeof(float));
    for (uint32_t t = 0; t < RING_TOKENS; t++) {
        delta_ring_pass(d_in, d_state, 0, 0, t, 1, d_out);
        (void)download(want + (size_t)t * n, d_state, n * sizeof *want);
    }
    (void)download(want_out, d_out, v_n * sizeof *want_out);
    float *got = zalloc(RING_SLOTS * n * sizeof *got);
    float *out = zalloc(v_n * sizeof *out);
    const uint32_t passes[] = {1, 5, 8, RING_SLOTS, RING_TOKENS}; /* memory, then registers */
    for (size_t p = 0; p < sizeof passes / sizeof passes[0]; p++) {
        float *d_ring = ring_upload(start, n);
        float *d_pass_out = upload(nullptr, v_n * sizeof(float));
        delta_ring_pass(d_in, d_ring, RING_SLOTS, RING_FROM, 0, passes[p], d_pass_out);
        if (download(got, d_ring, RING_SLOTS * n * sizeof *got) &&
            download(out, d_pass_out, v_n * sizeof *out)) {
            check_ring(got, start, want, n, passes[p]);
            RF_CHECK(same_bits(out, want_out, (size_t)passes[p] * DELTA_V_HEADS * DELTA_DIM));
        }
        release(d_ring);
        release(d_pass_out);
    }
    release(d_in);
    release(d_state);
    release(d_out);
    free(in);
    free(start);
    free(want);
    free(want_out);
    free(got);
    free(out);
}

/* The two convolutions on a ring against a token at a time in place: the DeltaNet's (ple
 * false) and the PLE's. */
static void conv_ring_pass(bool ple, const float *d_x, const void *d_w, float *d_ring,
                           uint32_t slots, uint32_t from, uint32_t t0, uint32_t tokens,
                           uint32_t channels, float *d_out, float *d_res)
{
    const size_t hist = ple ? RF_QWEN4_PLE_HIST : 3;
    const struct rf_ring r = {
        .base = d_ring, .stride = channels * hist, .slots = slots, .from = from};
    if (!ple) {
        RF_CHECK(
            RF_HIP_CHECK(rf_qwen4_ssm_conv(d_x + (size_t)t0 * channels, channels, d_w, r, channels,
                                           tokens, d_out + (size_t)t0 * channels, nullptr)));
        return;
    }
    const struct rf_qwen4_ple_conv_args a = {.x = d_x + (size_t)t0 * channels,
                                             .weight = d_w,
                                             .history = r,
                                             .gated = d_x + (size_t)t0 * channels,
                                             .channels = channels,
                                             .tokens = tokens,
                                             .conv = d_out + (size_t)t0 * channels,
                                             .res = d_res + (size_t)t0 * channels};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_ple_conv(&a, nullptr)));
}

static void check_conv_ring(bool ple)
{
    enum {
        CHANNELS = 300
    };
    const size_t hist = ple ? RF_QWEN4_PLE_HIST : 3;
    const size_t n = CHANNELS * hist;
    const size_t x_n = (size_t)RING_TOKENS * CHANNELS;
    uint64_t rng = ple ? 47 : 45;
    float *x = zalloc(x_n * sizeof *x);
    float *start = zalloc(n * sizeof *start);
    float *w = zalloc((size_t)CHANNELS * 4 * sizeof *w);
    uint16_t *w16 = zalloc((size_t)CHANNELS * 4 * sizeof *w16);
    for (size_t i = 0; i < x_n; i++) {
        x[i] = random_float(&rng, 1.0f);
    }
    for (size_t i = 0; i < n; i++) {
        start[i] = random_float(&rng, 1.0f);
    }
    for (size_t i = 0; i < (size_t)CHANNELS * 4; i++) {
        w[i] = random_float(&rng, 0.5f);
        w16[i] = bf16_bits(w[i]);
    }
    float *d_x = upload(x, x_n * sizeof *x);
    void *d_w = ple ? upload(w16, (size_t)CHANNELS * 4 * sizeof *w16)
                    : upload(w, (size_t)CHANNELS * 4 * sizeof *w);
    float *want = zalloc(RING_TOKENS * n * sizeof *want);
    float *want_out = zalloc(x_n * sizeof *want_out);
    float *want_res = zalloc(x_n * sizeof *want_res);
    float *d_hist = upload(start, n * sizeof *start);
    float *d_out = upload(nullptr, x_n * sizeof(float));
    float *d_res = upload(nullptr, x_n * sizeof(float));
    for (uint32_t t = 0; t < RING_TOKENS; t++) {
        conv_ring_pass(ple, d_x, d_w, d_hist, 0, 0, t, 1, CHANNELS, d_out, d_res);
        (void)download(want + (size_t)t * n, d_hist, n * sizeof *want);
    }
    (void)download(want_out, d_out, x_n * sizeof *want_out);
    (void)download(want_res, d_res, x_n * sizeof *want_res);
    float *got = zalloc(RING_SLOTS * n * sizeof *got);
    float *out = zalloc(x_n * sizeof *out);
    const uint32_t passes[] = {1, 5, 8, RING_SLOTS, RING_TOKENS};
    for (size_t p = 0; p < sizeof passes / sizeof passes[0]; p++) {
        float *d_ring = ring_upload(start, n);
        float *d_pass_out = upload(nullptr, x_n * sizeof(float));
        float *d_pass_res = upload(nullptr, x_n * sizeof(float));
        conv_ring_pass(ple, d_x, d_w, d_ring, RING_SLOTS, RING_FROM, 0, passes[p], CHANNELS,
                       d_pass_out, d_pass_res);
        const size_t done = (size_t)passes[p] * CHANNELS;
        if (download(got, d_ring, RING_SLOTS * n * sizeof *got) &&
            download(out, d_pass_out, x_n * sizeof *out)) {
            check_ring(got, start, want, n, passes[p]);
            RF_CHECK(same_bits(out, want_out, done));
        }
        if (ple && download(out, d_pass_res, x_n * sizeof *out)) {
            RF_CHECK(same_bits(out, want_res, done));
        }
        release(d_ring);
        release(d_pass_out);
        release(d_pass_res);
    }
    release(d_x);
    release(d_w);
    release(d_hist);
    release(d_out);
    release(d_res);
    free(x);
    free(start);
    free(w);
    free(w16);
    free(want);
    free(want_out);
    free(want_res);
    free(got);
    free(out);
}

/* A pass of more than a chunk of the DeltaNet's convolution (64 tokens, the chunks side by
 * side) against a token at a time: the outputs and the history left. */
RF_TEST(ssm_conv_in_chunks_has_the_bits_of_a_token_at_a_time)
{
    require_gpu();
    enum {
        CHANNELS = 300,
        TOKENS = 150
    };
    uint64_t state = 49;
    const size_t n = (size_t)CHANNELS * 3;
    const size_t x_n = (size_t)TOKENS * CHANNELS;
    float *x = random_device(x_n, 1.0f, &state);
    float *w = random_device((size_t)CHANNELS * 4, 0.5f, &state);
    float *history = random_device(n, 1.0f, &state);
    float *history2 = upload(nullptr, n * sizeof(float));
    RF_CHECK(
        RF_HIP_CHECK(hipMemcpy(history2, history, n * sizeof(float), hipMemcpyDeviceToDevice)));
    float *want = upload(nullptr, x_n * sizeof(float));
    float *got = upload(nullptr, x_n * sizeof(float));
    for (uint32_t t = 0; t < TOKENS; t++) {
        conv_ring_pass(false, x, w, history, 0, 0, t, 1, CHANNELS, want, nullptr);
    }
    conv_ring_pass(false, x, w, history2, 0, 0, 0, TOKENS, CHANNELS, got, nullptr);
    RF_CHECK(same_device_bits(got, want, x_n));
    RF_CHECK(same_device_bits(history2, history, n));
    void *all[] = {x, w, history, history2, want, got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(convolutions_keep_each_tokens_history_in_its_slot)
{
    require_gpu();
    check_conv_ring(false);
    check_conv_ring(true);
}

/* ------------------------------------------------ decode attention */

enum {
    DA_HEADS = 16,
    DA_KV = 2,
    DA_DIM = 256,
    DA_TOKENS = 5,
    DA_GATE_STRIDE = DA_DIM + 8, /* a head's gates lie wider apart than its outputs */
    DA_GATE_TOKEN = DA_HEADS * DA_GATE_STRIDE + 3
};

/* A decode case's inputs: n_kv + DA_TOKENS - 1 cached positions. */
struct decode_case {
    uint32_t n_kv;
    uint32_t pick_pct; /* 0: no picks */
    float *q;
    uint16_t *k, *v;
    uint8_t *pick;
    size_t stride;
    const float *gate; /* null, or DA_TOKENS x DA_GATE_TOKEN gates for the output */
};

static void decode_inputs(struct decode_case *c, uint64_t seed)
{
    const uint32_t keys = c->n_kv + DA_TOKENS - 1;
    const size_t width = (size_t)DA_KV * DA_DIM;
    uint64_t rng = seed;
    c->stride = keys / RF_QWEN4_KPOOL + 1;
    c->q = zalloc((size_t)DA_TOKENS * DA_HEADS * DA_DIM * sizeof *c->q);
    c->k = zalloc(keys * width * sizeof *c->k);
    c->v = zalloc(keys * width * sizeof *c->v);
    c->pick = c->pick_pct > 0 ? zalloc(DA_TOKENS * c->stride) : nullptr;
    for (size_t i = 0; i < (size_t)DA_TOKENS * DA_HEADS * DA_DIM; i++) {
        c->q[i] = random_float(&rng, 2.0f);
    }
    for (size_t i = 0; i < keys * width; i++) {
        c->k[i] = rf_float_to_half(random_float(&rng, 1.0f));
        c->v[i] = rf_float_to_half(random_float(&rng, 1.0f));
    }
    for (size_t i = 0; c->pick != nullptr && i < DA_TOKENS * c->stride; i++) {
        c->pick[i] = (uint8_t)(splitmix64(&rng) % 100 < c->pick_pct);
    }
}

static void decode_free(struct decode_case *c)
{
    free(c->q);
    free(c->k);
    free(c->v);
    free(c->pick);
}

/* The case's picks as rf_qwen4_index_select lists them for tokens t0.. (n of them): stride
 * apart, the count first. */
static uint32_t *decode_visible(const struct decode_case *c, uint32_t t0, uint32_t n, size_t stride)
{
    uint32_t *vis = zalloc(n * stride * sizeof *vis);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t n_kv = c->n_kv + t0 + t;
        const uint32_t blocked = n_kv / RF_QWEN4_KPOOL * RF_QWEN4_KPOOL;
        const uint8_t *pick = c->pick + (size_t)(t0 + t) * c->stride;
        uint32_t *row = vis + (size_t)t * stride;
        for (uint32_t q = 0; q < n_kv; q++) {
            if (q >= blocked || pick[q / RF_QWEN4_KPOOL] != 0) {
                row[1 + row[0]++] = q;
            }
        }
    }
    return vis;
}

/* rf_qwen4_attention of tokens t0.. (n of them) on the case's caches: out, n x heads x dim. */
static bool decode_run(const struct decode_case *c, uint32_t t0, uint32_t n, float *out)
{
    const uint32_t keys = c->n_kv + DA_TOKENS - 1;
    const size_t width = (size_t)DA_KV * DA_DIM;
    const size_t q_n = (size_t)n * DA_HEADS * DA_DIM;
    float *d_q = upload(c->q + (size_t)t0 * DA_HEADS * DA_DIM, q_n * sizeof *c->q);
    uint16_t *d_k = upload(c->k, keys * width * sizeof *c->k);
    uint16_t *d_v = upload(c->v, keys * width * sizeof *c->v);
    /* room for every position and one more: a stride other than the least */
    const size_t vis_stride = (size_t)keys + 2;
    uint32_t *vis = c->pick != nullptr ? decode_visible(c, t0, n, vis_stride) : nullptr;
    uint32_t *d_vis = vis != nullptr ? upload(vis, n * vis_stride * sizeof *vis) : nullptr;
    float *d_out = upload(nullptr, q_n * sizeof(float));
    struct rf_qwen4_attention_args a = {.q = d_q,
                                        .k_cache = d_k,
                                        .v_cache = d_v,
                                        .heads = DA_HEADS,
                                        .kv_heads = DA_KV,
                                        .head_dim = DA_DIM,
                                        .n_kv = c->n_kv + t0,
                                        .tokens = n,
                                        .scale = 1.0f / 16.0f,
                                        .visible = d_vis,
                                        .visible_stride = vis_stride,
                                        .out = d_out};
    float *d_gate = nullptr;
    if (c->gate != nullptr) {
        d_gate =
            upload(c->gate + (size_t)t0 * DA_GATE_TOKEN, (size_t)n * DA_GATE_TOKEN * sizeof(float));
        a.gate = d_gate;
        a.gate_stride = DA_GATE_STRIDE;
        a.gate_token = DA_GATE_TOKEN;
    }
    float *d_part = upload(nullptr, rf_qwen4_attention_partial_floats(DA_HEADS, DA_DIM, n,
                                                                      rf_qwen4_attention_keys(&a)) *
                                        sizeof(float));
    a.partial = d_part;
    const bool ok = RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention(&a, nullptr))) &&
                    download(out, d_out, q_n * sizeof *out);
    free(vis);
    release(d_q);
    release(d_k);
    release(d_v);
    release(d_vis);
    release(d_part);
    release(d_out);
    release(d_gate);
    return ok;
}

/* Token t's head h against the definition in doubles: the outputs off by more than f32 sums
 * allow. weight: n_kv + t doubles of room. */
static size_t decode_misses(const struct decode_case *c, const float *out, uint32_t t, uint32_t h,
                            double *weight)
{
    const uint32_t n_kv = c->n_kv + t;
    const uint32_t blocked = n_kv / RF_QWEN4_KPOOL * RF_QWEN4_KPOOL;
    const size_t width = (size_t)DA_KV * DA_DIM;
    const size_t kv_at = (size_t)(h / (DA_HEADS / DA_KV)) * DA_DIM;
    const float *qh = c->q + ((size_t)t * DA_HEADS + h) * DA_DIM;
    double max = -(double)INFINITY;
    for (uint32_t j = 0; j < n_kv; j++) {
        weight[j] = -(double)INFINITY;
        if (c->pick != nullptr && j < blocked && c->pick[t * c->stride + j / RF_QWEN4_KPOOL] == 0) {
            continue;
        }
        double dot = 0.0;
        for (uint32_t d = 0; d < DA_DIM; d++) {
            dot += (double)qh[d] * (double)rf_half_to_float(c->k[j * width + kv_at + d]);
        }
        weight[j] = dot / 16.0;
        max = weight[j] > max ? weight[j] : max;
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < n_kv; j++) {
        weight[j] = exp(weight[j] - max);
        sum += weight[j];
    }
    size_t misses = 0;
    for (uint32_t d = 0; d < DA_DIM; d++) {
        double want = 0.0;
        for (uint32_t j = 0; j < n_kv; j++) {
            want += weight[j] * (double)rf_half_to_float(c->v[j * width + kv_at + d]);
        }
        want /= sum;
        misses += !(fabs((double)out[((size_t)t * DA_HEADS + h) * DA_DIM + d] - want) <= 2e-5);
    }
    return misses;
}

/* A batch of DA_TOKENS against the definition, and each token alone: the same bits. */
static void check_decode_attention(uint32_t n_kv, uint32_t pick_pct, uint64_t seed)
{
    struct decode_case c = {.n_kv = n_kv, .pick_pct = pick_pct};
    decode_inputs(&c, seed);
    const size_t token_n = (size_t)DA_HEADS * DA_DIM;
    float *out = zalloc(DA_TOKENS * token_n * sizeof *out);
    float *alone = zalloc(token_n * sizeof *alone);
    double *weight = zalloc((n_kv + DA_TOKENS) * sizeof *weight);
    if (decode_run(&c, 0, DA_TOKENS, out)) {
        size_t misses = 0;
        for (uint32_t t = 0; t < DA_TOKENS; t++) {
            for (uint32_t h = 0; h < DA_HEADS; h++) {
                misses += decode_misses(&c, out, t, h, weight);
            }
        }
        if (!RF_CHECK_UINT_EQ(misses, 0)) {
            printf("  n_kv %u, picks %u%%\n", n_kv, pick_pct);
        }
        for (uint32_t t = 0; t < DA_TOKENS; t++) {
            RF_CHECK(decode_run(&c, t, 1, alone) && same_bits(alone, out + t * token_n, token_n));
        }
    }
    free(weight);
    free(alone);
    free(out);
    decode_free(&c);
}

/* Attention with its output gate against attention and then rf_qwen4_mul_sigmoid: a batch, and
 * a token of it alone. */
static void check_gated_attention(uint32_t n_kv, uint32_t pick_pct, uint64_t seed)
{
    struct decode_case c = {.n_kv = n_kv, .pick_pct = pick_pct};
    decode_inputs(&c, seed);
    uint64_t state = seed + 1000;
    const size_t token_n = (size_t)DA_HEADS * DA_DIM;
    const size_t out_n = DA_TOKENS * token_n;
    const size_t gate_n = (size_t)DA_TOKENS * DA_GATE_TOKEN;
    float *gate = zalloc(gate_n * sizeof *gate);
    for (size_t i = 0; i < gate_n; i++) {
        gate[i] = random_float(&state, 6.0f);
    }
    float *plain = zalloc(out_n * sizeof *plain);
    float *want = zalloc(out_n * sizeof *want);
    float *got = zalloc(out_n * sizeof *got);
    if (decode_run(&c, 0, DA_TOKENS, plain)) {
        float *d_plain = upload(plain, out_n * sizeof *plain);
        float *d_gate = upload(gate, gate_n * sizeof *gate);
        float *d_want = upload(nullptr, out_n * sizeof *want);
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_mul_sigmoid(d_plain, d_gate, DA_GATE_STRIDE, DA_GATE_TOKEN,
                                                   DA_HEADS, DA_DIM, DA_TOKENS, d_want, nullptr)));
        RF_CHECK(download(want, d_want, out_n * sizeof *want));
        c.gate = gate;
        RF_CHECK(decode_run(&c, 0, DA_TOKENS, got) && same_bits(got, want, out_n));
        RF_CHECK(!same_bits(got, plain, out_n)); /* (the gates did something) */
        RF_CHECK(decode_run(&c, 3, 1, got) && same_bits(got, want + 3 * token_n, token_n));
        release(d_plain);
        release(d_gate);
        release(d_want);
    }
    free(gate);
    free(plain);
    free(want);
    free(got);
    decode_free(&c);
}

RF_TEST(gated_attention_has_the_bits_of_attention_and_mul_sigmoid)
{
    require_gpu();
    check_gated_attention(40, 0, 91);
    check_gated_attention(1500, 0, 92);
    check_gated_attention(3001, 20, 93);
}

/* rf_qwen4_attention_prep against the calls it stands for: the norms, the turns and the
 * caches' f16, for `tokens` tokens from position pos. */
static void check_attention_prep(uint32_t tokens, uint32_t pos, uint64_t seed)
{
    enum {
        HEADS = 16,
        KV = 2,
        DIM = 256,
        ROPE = 64,
        Q_STRIDE = 2 * DIM, /* a head's query, then its gate */
        Q_TOKEN = HEADS * Q_STRIDE,
        Q_N = HEADS * DIM,
        KV_N = KV * DIM
    };
    uint64_t state = seed;
    float *q_full = random_device((size_t)tokens * Q_TOKEN, 2.0f, &state);
    float *q_norm = random_device(DIM, 1.5f, &state);
    float *k_norm = random_device(DIM, 1.5f, &state);
    float *v = random_device((size_t)tokens * KV_N, 2.0f, &state);
    float *k[2] = {random_device((size_t)tokens * KV_N, 2.0f, &state), nullptr};
    k[1] = upload(nullptr, (size_t)tokens * KV_N * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        hipMemcpy(k[1], k[0], (size_t)tokens * KV_N * sizeof(float), hipMemcpyDeviceToDevice)));
    float *q[2];
    uint16_t *k16[2];
    uint16_t *v16[2];
    for (int i = 0; i < 2; i++) {
        q[i] = upload(nullptr, (size_t)tokens * Q_N * sizeof(float));
        k16[i] = upload(nullptr, (size_t)tokens * KV_N * sizeof(uint16_t));
        v16[i] = upload(nullptr, (size_t)tokens * KV_N * sizeof(uint16_t));
    }
    const float eps = 1e-6f;
    const float base = 10000.0f;
    /* the separate calls */
    const struct rf_qwen4_norm_args q_args = {.x = q_full,
                                              .x_stride = Q_STRIDE,
                                              .x_token = Q_TOKEN,
                                              .weight = q_norm,
                                              .y = q[0],
                                              .y_stride = DIM,
                                              .y_token = Q_N,
                                              .rows = HEADS,
                                              .tokens = tokens,
                                              .n = DIM,
                                              .eps = eps,
                                              .post = 1.0f};
    const struct rf_qwen4_norm_args k_args = {.x = k[0],
                                              .x_stride = DIM,
                                              .x_token = KV_N,
                                              .weight = k_norm,
                                              .y = k[0],
                                              .y_stride = DIM,
                                              .y_token = KV_N,
                                              .rows = KV,
                                              .tokens = tokens,
                                              .n = DIM,
                                              .eps = eps,
                                              .post = 1.0f};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&q_args, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_norm(&k_args, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_rope(q[0], HEADS, DIM, ROPE, pos, 1, tokens, base, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_rope(k[0], KV, DIM, ROPE, pos, 1, tokens, base, nullptr)));
    const uint32_t kv = tokens * KV_N;
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(k[0], kv, 1, kv, k16[0], kv, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(v, kv, 1, kv, v16[0], kv, nullptr)));
    /* and the one */
    struct rf_qwen4_attention_prep_args prep = {.q_full = q_full,
                                                .q_stride = Q_STRIDE,
                                                .q_token = Q_TOKEN,
                                                .q_norm = q_norm,
                                                .q = q[1],
                                                .k = k[1],
                                                .k_norm = k_norm,
                                                .v = v,
                                                .k_cache = k16[1],
                                                .v_cache = v16[1],
                                                .heads = HEADS,
                                                .kv_heads = KV,
                                                .dim = DIM,
                                                .rope_dims = ROPE,
                                                .pos = pos,
                                                .tokens = tokens,
                                                .eps = eps,
                                                .rope_base = base};
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prep(&prep, nullptr)));
    RF_CHECK(same_device_bits(q[1], q[0], (size_t)tokens * Q_N));
    RF_CHECK(same_device_bits(k[1], k[0], (size_t)tokens * KV_N));
    RF_CHECK(same_device_halves(k16[1], k16[0], (size_t)tokens * KV_N));
    RF_CHECK(same_device_halves(v16[1], v16[0], (size_t)tokens * KV_N));
    prep.dim = 512; /* more than a thread a dimension */
    RF_CHECK(rf_qwen4_attention_prep(&prep, nullptr) == hipErrorInvalidValue);
    prep.dim = DIM;
    prep.rope_dims = ROPE + 1;
    RF_CHECK(rf_qwen4_attention_prep(&prep, nullptr) == hipErrorInvalidValue);
    void *all[] = {q_full, q_norm, k_norm, v,      k[0],   k[1],
                   q[0],   q[1],   k16[0], k16[1], v16[0], v16[1]};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(attention_prep_has_the_bits_of_norms_ropes_and_f16)
{
    require_gpu();
    check_attention_prep(1, 0, 94);
    check_attention_prep(1, 4321, 95);
    check_attention_prep(5, 77, 96);
}

RF_TEST(decode_attention_matches_the_definition)
{
    require_gpu();
    /* within a chunk, across one (the batch's tokens in 1 and 2), many; then QSA's picks, few
     * and many */
    check_decode_attention(1, 0, 61);
    check_decode_attention(RF_QWEN4_ATTENTION_CHUNK - 2, 0, 62);
    check_decode_attention(1500, 0, 63);
    check_decode_attention(3001, 10, 64);
    check_decode_attention(3001, 60, 65);
    check_decode_attention(9000, 20, 67);
}

RF_TEST(decode_attention_refuses_bad_arguments)
{
    require_gpu();
    float *buffer = upload(nullptr, 64);
    struct rf_qwen4_attention_args a = {.q = buffer,
                                        .k_cache = (const uint16_t *)(const void *)buffer,
                                        .v_cache = (const uint16_t *)(const void *)buffer,
                                        .heads = DA_HEADS,
                                        .kv_heads = DA_KV,
                                        .head_dim = DA_DIM,
                                        .n_kv = 10,
                                        .tokens = 1,
                                        .partial = buffer,
                                        .out = buffer};
    a.head_dim = DA_DIM + 2;
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.head_dim = DA_DIM - 1;
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.head_dim = DA_DIM;
    a.kv_heads = 1; /* a group of 16 */
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.kv_heads = 3;
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.kv_heads = DA_KV;
    a.n_kv = 0;
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.n_kv = 10;
    a.partial = nullptr;
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    a.partial = buffer;
    a.visible = (const uint32_t *)(const void *)buffer; /* a list with no room */
    RF_CHECK(rf_qwen4_attention(&a, nullptr) == hipErrorInvalidValue);
    release(buffer);
}

/* ------------------------------------------------ the small kernels, each by its definition */

/* ggml_compute_fp32_to_bf16 and back: to the nearest, ties to even; a NaN made quiet. */
static uint32_t rounded_bf16_bits(uint32_t u)
{
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (u >> 16U | 64U) << 16U;
    }
    return (u + (0x7FFFU + ((u >> 16U) & 1U))) >> 16U << 16U;
}

/* Values that rounding has to get right, then random ones: n in all. */
static float *awkward_floats(size_t n, uint64_t *state)
{
    static const uint32_t cases[] = {
        0x00000000U, 0x80000000U, /* zeros */
        0x3F808000U, 0x3F818000U, /* halfway, the kept bit even and odd */
        0x3F807FFFU, 0x3F808001U, /* either side of halfway */
        0x3F80FFFFU, 0x7F7FFFFFU, /* a carry into the kept bits, and out of the largest */
        0xBF818000U, 0x7F800000U, 0xFF800000U,              /* negative, the infinities */
        0x00000001U, 0x00008000U, 0x33000000U, 0x38800000U, /* tiny: f32 and f16 subnormals */
        0x477FE000U, 0x477FF000U, 0x47800000U, /* the largest f16, the tie above it, past it */
        0x33800000U, 0x33C00000U, 0x00018000U};
    const size_t n_cases = sizeof cases / sizeof cases[0];
    float *x = zalloc(n * sizeof *x);
    for (size_t i = 0; i < n; i++) {
        static const float scales[] = {1e-3f, 1.0f, 7e4f};
        x[i] = i < n_cases ? bits_float(cases[i]) : random_float(state, scales[i % 3]);
    }
    return x;
}

RF_TEST(round_bf16_rounds_to_nearest_even)
{
    require_gpu();
    enum {
        N = 1003 /* not a multiple of a group */
    };
    uint64_t state = 81;
    float *x = awkward_floats(N, &state);
    x[N - 1] = bits_float(0x7FA00001U); /* a NaN */
    float *dx = upload(x, N * sizeof *x);
    float *dout = upload(nullptr, (N + 1) * sizeof *x);
    float got[N + 1];
    RF_CHECK(RF_HIP_CHECK(rf_round_input(RF_BF16, dx, N, dout, nullptr)));
    if (download(got, dout, sizeof got)) {
        uint32_t wrong = 0;
        for (size_t i = 0; i < N; i++) {
            wrong += float_bits(got[i]) != rounded_bf16_bits(float_bits(x[i]));
        }
        RF_CHECK_UINT_EQ(wrong, 0);
        RF_CHECK_UINT_EQ(float_bits(got[2]), 0x3F800000U); /* a tie to the even side: down */
        RF_CHECK_UINT_EQ(float_bits(got[3]), 0x3F820000U); /* and up */
        RF_CHECK_UINT_EQ(float_bits(got[N]), 0);           /* nothing past n */
    }
    RF_CHECK(RF_HIP_CHECK(rf_round_input(RF_BF16, dx, 0, dout, nullptr)));
    release(dx);
    release(dout);
    free(x);
}

RF_TEST(to_f16_rounds_to_nearest_even)
{
    require_gpu();
    enum {
        N = 1004 /* a multiple of 4, as rf_to_f16 asks; more than a workgroup's 1024 / 4 */
    };
    uint64_t state = 82;
    float *x = awkward_floats(N, &state);
    float *dx = upload(x, N * sizeof *x);
    uint16_t *dout = upload(nullptr, (N + 1) * sizeof(uint16_t));
    uint16_t got[N + 1];
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, N, 1, N, dout, N, nullptr)));
    if (download(got, dout, sizeof got)) {
        uint32_t wrong = 0;
        for (size_t i = 0; i < N; i++) {
            wrong += got[i] != rf_float_to_half(x[i]);
        }
        RF_CHECK_UINT_EQ(wrong, 0);
        RF_CHECK_UINT_EQ(got[15], 0x7BFF); /* the largest f16 */
        RF_CHECK_UINT_EQ(got[16], 0x7C00); /* the tie above it: to even, infinity */
        RF_CHECK_UINT_EQ(got[18], 0x0001); /* 2^-24: the smallest subnormal */
        RF_CHECK_UINT_EQ(got[19], 0x0002); /* 1.5 x 2^-24: a tie, to even */
        RF_CHECK_UINT_EQ(got[N], 0);
    }
    release(dx);
    release(dout);
    free(x);
}

RF_TEST(pool_mean_adds_a_blocks_keys_in_order)
{
    require_gpu();
    enum {
        DIM = 96,
        BLOCKS = 7,
        FIRST = 2,
        TAKEN = 4
    };
    static_assert(RF_QWEN4_KPOOL == 4, "the sum below is of four");
    uint64_t state = 83;
    const size_t rows = (size_t)BLOCKS * RF_QWEN4_KPOOL;
    uint16_t *raw = zalloc(rows * DIM * sizeof *raw);
    for (size_t i = 0; i < rows * DIM; i++) {
        /* magnitudes far apart, so that the order of the additions shows */
        raw[i] = rf_float_to_half(random_float(&state, i % 5 == 0 ? 900.0f : 0.37f));
    }
    uint16_t *draw = upload(raw, rows * DIM * sizeof *raw);
    float *dout = upload(nullptr, (size_t)(TAKEN + 1) * DIM * sizeof(float));
    float got[(TAKEN + 1) * DIM];
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_pool_mean(draw, DIM, FIRST, TAKEN, dout, nullptr)));
    if (download(got, dout, sizeof got)) {
        uint32_t wrong = 0;
        for (size_t b = 0; b < TAKEN; b++) {
            for (size_t d = 0; d < DIM; d++) {
                const uint16_t *r = raw + (FIRST + b) * RF_QWEN4_KPOOL * DIM + d;
                float sum = rf_half_to_float(r[0]);
                sum = sum + rf_half_to_float(r[DIM]);
                sum = sum + rf_half_to_float(r[(size_t)2 * DIM]);
                sum = sum + rf_half_to_float(r[(size_t)3 * DIM]);
                wrong += float_bits(got[b * DIM + d]) != float_bits(sum * 0.25f);
            }
        }
        RF_CHECK_UINT_EQ(wrong, 0);
        RF_CHECK_UINT_EQ(float_bits(got[(size_t)TAKEN * DIM]),
                         0); /* nothing past the blocks asked */
    }
    RF_CHECK(rf_qwen4_pool_mean(draw, 100000, 0, 1, dout, nullptr) == hipErrorInvalidValue);
    release(draw);
    release(dout);
    free(raw);
}

RF_TEST(rope_turns_each_pair_by_its_angle)
{
    require_gpu();
    enum {
        HEADS = 3,
        HEAD_DIM = 64,
        DIMS = 40, /* the rest of a head stays */
        TOKENS = 3,
        POS = 777,
        STEP = 5,
        N = HEADS * HEAD_DIM * TOKENS
    };
    const float base = 10000.0f;
    uint64_t state = 84;
    float x[N];
    for (size_t i = 0; i < N; i++) {
        x[i] = random_float(&state, 2.0f);
    }
    float *dx = upload(x, sizeof x);
    float got[N];
    RF_CHECK(
        RF_HIP_CHECK(rf_qwen4_rope(dx, HEADS, HEAD_DIM, DIMS, POS, STEP, TOKENS, base, nullptr)));
    if (download(got, dx, sizeof got)) {
        double want[N];
        const float scale = powf(base, -2.0f / (float)DIMS);
        uint32_t moved = 0;
        for (size_t t = 0; t < TOKENS; t++) {
            for (size_t h = 0; h < HEADS; h++) {
                const size_t at = (t * HEADS + h) * HEAD_DIM;
                float theta = (float)(POS + t * STEP); /* as ggml's cache: float products */
                for (size_t i = 0; i < DIMS / 2; i++) {
                    const double c = cos((double)theta);
                    const double s = sin((double)theta);
                    const double x0 = (double)x[at + i];
                    const double x1 = (double)x[at + i + DIMS / 2];
                    want[at + i] = x0 * c - x1 * s;
                    want[at + i + DIMS / 2] = x0 * s + x1 * c;
                    theta *= scale;
                }
                for (size_t i = DIMS; i < HEAD_DIM; i++) {
                    want[at + i] = (double)x[at + i];
                    moved += float_bits(got[at + i]) != float_bits(x[at + i]);
                }
            }
        }
        RF_CHECK(near_doubles(got, want, N));
        RF_CHECK_UINT_EQ(moved, 0);
    }
    RF_CHECK(rf_qwen4_rope(dx, HEADS, HEAD_DIM, 7, 0, 1, 1, base, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_qwen4_rope(dx, HEADS, HEAD_DIM, HEAD_DIM + 2, 0, 1, 1, base, nullptr) ==
             hipErrorInvalidValue);
    release(dx);
}

RF_TEST(mul_sigmoid_gates_each_row_by_its_own)
{
    require_gpu();
    enum {
        ROWS = 3,
        N = 50,
        TOKENS = 2,
        GATE_STRIDE = 64,                    /* a row of gates is wider than n */
        GATE_TOKEN = ROWS * GATE_STRIDE + 7, /* and a token's gates than its rows */
        TOTAL = ROWS * N * TOKENS,
        GATES = GATE_TOKEN * TOKENS
    };
    uint64_t state = 85;
    float a[TOTAL];
    float gate[GATES];
    for (size_t i = 0; i < TOTAL; i++) {
        a[i] = random_float(&state, 3.0f);
    }
    for (size_t i = 0; i < GATES; i++) {
        gate[i] = random_float(&state, 9.0f);
    }
    float *da = upload(a, sizeof a);
    float *dg = upload(gate, sizeof gate);
    float *dout = upload(nullptr, sizeof a);
    float got[TOTAL];
    RF_CHECK(RF_HIP_CHECK(
        rf_qwen4_mul_sigmoid(da, dg, GATE_STRIDE, GATE_TOKEN, ROWS, N, TOKENS, dout, nullptr)));
    if (download(got, dout, sizeof got)) {
        double want[TOTAL];
        for (size_t t = 0; t < TOKENS; t++) {
            for (size_t r = 0; r < ROWS; r++) {
                for (size_t i = 0; i < N; i++) {
                    const double g = (double)gate[t * GATE_TOKEN + r * GATE_STRIDE + i];
                    want[(t * ROWS + r) * N + i] =
                        (double)a[(t * ROWS + r) * N + i] / (1.0 + exp(-g));
                }
            }
        }
        RF_CHECK(near_doubles(got, want, TOTAL));
    }
    release(da);
    release(dg);
    release(dout);
}

RF_TEST(ssm_gates_are_sigmoid_and_softplus)
{
    require_gpu();
    enum {
        HEADS = 6,
        TOKENS = 3,
        GATES = HEADS * TOKENS
    };
    uint64_t state = 86;
    float ba[2 * GATES];
    float dt[HEADS];
    float a[HEADS];
    for (size_t i = 0; i < (size_t)2 * GATES; i++) {
        ba[i] = random_float(&state, 6.0f);
    }
    for (size_t h = 0; h < HEADS; h++) {
        dt[h] = random_float(&state, 2.0f);
        a[h] = -0.5f - random_float(&state, 0.4f);
    }
    ba[HEADS + 1] = 30.0f;  /* past where softplus is its argument */
    ba[HEADS + 2] = -40.0f; /* and where it is almost nothing */
    float *dba = upload(ba, sizeof ba);
    float *ddt = upload(dt, sizeof dt);
    float *da = upload(a, sizeof a);
    float *dbeta = upload(nullptr, GATES * sizeof(float));
    float *dg = upload(nullptr, GATES * sizeof(float));
    float beta[GATES];
    float g[GATES];
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_ssm_gates(dba, ddt, da, HEADS, TOKENS, dbeta, dg, nullptr)));
    if (download(beta, dbeta, sizeof beta) && download(g, dg, sizeof g)) {
        double want_beta[GATES];
        double want_g[GATES];
        for (size_t t = 0; t < TOKENS; t++) {
            for (size_t h = 0; h < HEADS; h++) {
                want_beta[t * HEADS + h] = 1.0 / (1.0 + exp(-(double)ba[t * 2 * HEADS + h]));
                const double z = (double)(ba[t * 2 * HEADS + HEADS + h] + dt[h]);
                want_g[t * HEADS + h] = (z > 20.0 ? z : log1p(exp(z))) * (double)a[h];
            }
        }
        RF_CHECK(near_doubles(beta, want_beta, GATES));
        RF_CHECK(near_doubles(g, want_g, GATES));
        RF_CHECK(g[1] == (30.0f + dt[1]) * a[1]);
    }
    RF_CHECK(rf_qwen4_ssm_gates(dba, ddt, da, 100000, 1, dbeta, dg, nullptr) ==
             hipErrorInvalidValue);
    release(dba);
    release(ddt);
    release(da);
    release(dbeta);
    release(dg);
}

RF_TEST(ple_gate_scores_each_stream_and_gates_the_value)
{
    require_gpu();
    enum {
        N = 300, /* not a multiple of a group */
        HC = 4,
        TOKENS = 2,
        STREAMS = HC * TOKENS,
        NONE = N,               /* where stream 1 starts: no score, so half the value */
        NEGATIVE = 2 * N,       /* stream 2: a negative score */
        POSITIVE = (HC + 3) * N /* the last: a positive one */
    };
    uint64_t state = 87;
    float *key = zalloc((size_t)STREAMS * N * sizeof *key);
    float *query = zalloc((size_t)STREAMS * N * sizeof *query);
    float value[N * TOKENS];
    for (size_t i = 0; i < (size_t)STREAMS * N; i++) {
        key[i] = random_float(&state, 1.5f);
        query[i] = random_float(&state, 1.5f);
    }
    for (size_t i = 0; i < N; i++) {
        key[NONE + i] = 0.0f;
        key[NEGATIVE + i] = -query[NEGATIVE + i];
        key[POSITIVE + i] = query[POSITIVE + i];
    }
    for (size_t i = 0; i < (size_t)N * TOKENS; i++) {
        value[i] = random_float(&state, 2.0f);
    }
    float *dk = upload(key, (size_t)STREAMS * N * sizeof *key);
    float *dq = upload(query, (size_t)STREAMS * N * sizeof *query);
    float *dv = upload(value, sizeof value);
    float *dgate = upload(nullptr, STREAMS * sizeof(float));
    float *dgated = upload(nullptr, (size_t)STREAMS * N * sizeof(float));
    float gate[STREAMS];
    float *gated = zalloc((size_t)STREAMS * N * sizeof *gated);
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_ple_gate(dk, dq, dv, N, HC, TOKENS, dgate, dgated, nullptr)));
    if (download(gate, dgate, sizeof gate) &&
        download(gated, dgated, (size_t)STREAMS * N * sizeof *gated)) {
        double want_gate[STREAMS];
        double *want = zalloc((size_t)STREAMS * N * sizeof *want);
        for (size_t s = 0; s < STREAMS; s++) {
            double dot = 0.0;
            for (size_t i = 0; i < N; i++) {
                dot += (double)(key[s * N + i] * query[s * N + i]);
            }
            const double score = dot / sqrt((double)N);
            double sign = 0.0;
            if (score != 0.0) {
                sign = score > 0.0 ? 1.0 : -1.0;
            }
            const double mag = sqrt(fmax(fabs(score), 1e-6));
            want_gate[s] = 1.0 / (1.0 + exp(-sign * mag));
            for (size_t i = 0; i < N; i++) {
                /* the value is the token's, the gate the stream's as the kernel has it */
                want[s * N + i] = (double)value[(s / HC) * N + i] * (double)gate[s];
            }
        }
        RF_CHECK(near_doubles(gate, want_gate, STREAMS));
        RF_CHECK(near_doubles(gated, want, (size_t)STREAMS * N));
        RF_CHECK(gate[1] == 0.5f);
        RF_CHECK(gate[2] < 0.1f && gate[HC + 3] > 0.9f);
        free(want);
    }
    release(dk);
    release(dq);
    release(dv);
    release(dgate);
    release(dgated);
    free(key);
    free(query);
    free(gated);
}

RF_TEST(mrope_matches_interleaved_3d_reference)
{
    require_gpu();
    enum {
        HEADS = 4,
        DIM = 256,
        ROPE_DIMS = 64,
        TOKENS = 6,
        SEC_Y = 11,
        SEC_X = 10,
        TOTAL = TOKENS * HEADS * DIM
    };
    const float base = 10000000.0f;
    uint64_t state = 91;
    float *x = zalloc(TOTAL * sizeof *x);
    for (size_t i = 0; i < TOTAL; i++) {
        x[i] = random_float(&state, 2.0f);
    }
    const struct rf_qwen4_mpos mpos[TOKENS] = {{4, 4, 4}, {4, 4, 5}, {4, 4, 6},
                                               {4, 5, 4}, {4, 5, 5}, {7, 7, 7}};
    float *dx = upload(x, TOTAL * sizeof *x);
    struct rf_qwen4_mpos *dmpos = upload(mpos, sizeof mpos);
    RF_CHECK(RF_HIP_CHECK(
        rf_qwen4_mrope(dx, HEADS, DIM, ROPE_DIMS, dmpos, SEC_Y, SEC_X, TOKENS, base, nullptr)));
    float *got = zalloc(TOTAL * sizeof *got);
    if (download(got, dx, TOTAL * sizeof *got)) {
        double *want = zalloc(TOTAL * sizeof *want);
        const double theta_scale = pow((double)base, -2.0 / (double)ROPE_DIMS);
        for (size_t t = 0; t < TOKENS; t++) {
            for (size_t h = 0; h < HEADS; h++) {
                const size_t base_i = (t * HEADS + h) * DIM;
                for (size_t d = 0; d < DIM; d++) {
                    want[base_i + d] = (double)x[base_i + d];
                }
                for (uint32_t i = 0; i < ROPE_DIMS / 2; i++) {
                    uint32_t p = mpos[t].t;
                    if (i % 3 == 1) {
                        p = mpos[t].y;
                    } else if (i % 3 == 2 && i < 3 * SEC_X) {
                        p = mpos[t].x;
                    }
                    const double ang = (double)p * pow(theta_scale, (double)i);
                    const double c = cos(ang);
                    const double s = sin(ang);
                    const double x0 = (double)x[base_i + i];
                    const double x1 = (double)x[base_i + i + ROPE_DIMS / 2];
                    want[base_i + i] = x0 * c - x1 * s;
                    want[base_i + i + ROPE_DIMS / 2] = x0 * s + x1 * c;
                }
            }
        }
        RF_CHECK(near_doubles(got, want, TOTAL));
        free(want);
    }
    /* When t == y == x, rf_qwen4_mrope matches rf_qwen4_rope bit-for-bit */
    const struct rf_qwen4_mpos diag[2] = {{13, 13, 13}, {14, 14, 14}};
    float *d1 = upload(x, (size_t)2 * HEADS * DIM * sizeof *x);
    float *d2 = upload(x, (size_t)2 * HEADS * DIM * sizeof *x);
    struct rf_qwen4_mpos *ddiag = upload(diag, sizeof diag);
    RF_CHECK(RF_HIP_CHECK(rf_qwen4_rope(d1, HEADS, DIM, ROPE_DIMS, 13, 1, 2, base, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_qwen4_mrope(d2, HEADS, DIM, ROPE_DIMS, ddiag, SEC_Y, SEC_X, 2, base, nullptr)));
    float *g1 = zalloc((size_t)2 * HEADS * DIM * sizeof *g1);
    float *g2 = zalloc((size_t)2 * HEADS * DIM * sizeof *g2);
    if (download(g1, d1, (size_t)2 * HEADS * DIM * sizeof *g1) &&
        download(g2, d2, (size_t)2 * HEADS * DIM * sizeof *g2)) {
        RF_CHECK_MEM_EQ(g1, g2, (size_t)2 * HEADS * DIM * sizeof *g1);
    }
    RF_CHECK(rf_qwen4_mrope(nullptr, HEADS, DIM, ROPE_DIMS, dmpos, SEC_Y, SEC_X, TOKENS, base,
                            nullptr) == hipErrorInvalidValue);
    free(g2);
    free(g1);
    release(ddiag);
    release(d2);
    release(d1);
    free(got);
    release(dmpos);
    release(dx);
    free(x);
}

RF_TEST(delta_prefill_wy_matches_exact)
{
    require_gpu();
    enum {
        KH = 4,
        VH = 8,
        D = 128,
        TOKS = 277, /* crosses 256-token tile boundary and leaves a 5-token partial chunk */
        SLOTS = 3,
        FROM = 1,
    };
    const size_t qk_tok = (size_t)2 * KH * D;
    const size_t v_tok = (size_t)VH * D;
    const size_t state_n = (size_t)VH * D * D;
    float *qk = zalloc((size_t)TOKS * qk_tok * sizeof *qk);
    float *v = zalloc((size_t)TOKS * v_tok * sizeof *v);
    float *g = zalloc((size_t)TOKS * VH * sizeof *g);
    float *beta = zalloc((size_t)TOKS * VH * sizeof *beta);
    float *init_s = zalloc(state_n * sizeof *init_s);
    uint64_t rng = 0x51a7eULL;
    for (uint32_t t = 0; t < TOKS; t++) {
        for (uint32_t h = 0; h < KH; h++) {
            /* Unit-norm q and k, matching delta_rule's L2-normalized inputs */
            double nq = 0.0;
            double nk = 0.0;
            float *qp = qk + (size_t)t * qk_tok + (size_t)h * D;
            float *kp = qk + (size_t)t * qk_tok + (size_t)(KH + h) * D;
            for (uint32_t d = 0; d < D; d++) {
                qp[d] = random_float(&rng, 1.0f);
                kp[d] = random_float(&rng, 1.0f);
                nq += (double)qp[d] * (double)qp[d];
                nk += (double)kp[d] * (double)kp[d];
            }
            const float sq = (float)(1.0 / sqrt(nq));
            const float sk = (float)(1.0 / sqrt(nk));
            for (uint32_t d = 0; d < D; d++) {
                qp[d] *= sq;
                kp[d] *= sk;
            }
        }
        for (uint32_t i = 0; i < v_tok; i++) {
            v[(size_t)t * v_tok + i] = random_float(&rng, 0.5f);
        }
        for (uint32_t h = 0; h < VH; h++) {
            g[(size_t)t * VH + h] = -0.05f - 0.15f * fabsf(random_float(&rng, 1.0f));
            beta[(size_t)t * VH + h] = 0.1f + 0.8f * fabsf(random_float(&rng, 1.0f));
        }
    }
    for (size_t i = 0; i < state_n; i++) {
        init_s[i] = random_float(&rng, 0.1f);
    }

    float *d_qk = upload(qk, (size_t)TOKS * qk_tok * sizeof *qk);
    float *d_v = upload(v, (size_t)TOKS * v_tok * sizeof *v);
    float *d_g = upload(g, (size_t)TOKS * VH * sizeof *g);
    float *d_beta = upload(beta, (size_t)TOKS * VH * sizeof *beta);
    float *d_s_ref = upload(nullptr, (size_t)SLOTS * state_n * sizeof(float));
    float *d_s_wy = upload(nullptr, (size_t)SLOTS * state_n * sizeof(float));
    float *d_out_ref = upload(nullptr, (size_t)TOKS * v_tok * sizeof(float));
    float *d_out_wy = upload(nullptr, (size_t)TOKS * v_tok * sizeof(float));
    const size_t sc_bytes = rf_qwen4_delta_wy_scratch_bytes(VH);
    RF_CHECK(sc_bytes > 0);
    void *d_scratch = upload(nullptr, sc_bytes);

    float *out_ref = zalloc((size_t)TOKS * v_tok * sizeof *out_ref);
    float *out_wy = zalloc((size_t)TOKS * v_tok * sizeof *out_wy);
    float *st_ref = zalloc(state_n * sizeof *st_ref);
    float *st_wy = zalloc(state_n * sizeof *st_wy);

    for (int grouped = 0; grouped < 2; grouped++) {
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_s_ref + (size_t)FROM * state_n, init_s,
                                        state_n * sizeof(float), hipMemcpyHostToDevice)));
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_s_wy + (size_t)FROM * state_n, init_s,
                                        state_n * sizeof(float), hipMemcpyHostToDevice)));
        const struct rf_qwen4_delta_args ref_a = {
            .q = d_qk,
            .k = d_qk + (size_t)KH * D,
            .qk_token = qk_tok,
            .v = d_v,
            .v_token = v_tok,
            .g = d_g,
            .beta = d_beta,
            .k_heads = KH,
            .v_heads = VH,
            .tokens = TOKS,
            .state = {.base = d_s_ref, .stride = state_n, .slots = SLOTS, .from = FROM},
            .out = d_out_ref,
            .k_head_grouped = grouped != 0};
        struct rf_qwen4_delta_args wy_a = ref_a;
        wy_a.state.base = d_s_wy;
        wy_a.out = d_out_wy;
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_delta(&ref_a, nullptr)));
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_delta_prefill_wy(&wy_a, d_scratch, nullptr)));
        const uint32_t end_slot = (FROM + TOKS) % SLOTS;
        if (download(out_ref, d_out_ref, (size_t)TOKS * v_tok * sizeof *out_ref) &&
            download(out_wy, d_out_wy, (size_t)TOKS * v_tok * sizeof *out_wy) &&
            download(st_ref, d_s_ref + (size_t)end_slot * state_n, state_n * sizeof *st_ref) &&
            download(st_wy, d_s_wy + (size_t)end_slot * state_n, state_n * sizeof *st_wy)) {
            double o_err = 0.0;
            double o_norm = 0.0;
            for (size_t i = 0; i < (size_t)TOKS * v_tok; i++) {
                const double d = (double)out_wy[i] - (double)out_ref[i];
                o_err += d * d;
                o_norm += (double)out_ref[i] * (double)out_ref[i];
            }
            double s_err = 0.0;
            double s_norm = 0.0;
            for (size_t i = 0; i < state_n; i++) {
                const double d = (double)st_wy[i] - (double)st_ref[i];
                s_err += d * d;
                s_norm += (double)st_ref[i] * (double)st_ref[i];
            }
            RF_CHECK(sqrt(o_err / o_norm) < 2e-3);
            RF_CHECK(sqrt(s_err / s_norm) < 2e-3);
        }
    }

    RF_CHECK(rf_qwen4_delta_prefill_wy(nullptr, d_scratch, nullptr) == hipErrorInvalidValue);
    const struct rf_qwen4_delta_args bad = {.q = d_qk,
                                            .k = d_qk + (size_t)KH * D,
                                            .qk_token = qk_tok,
                                            .v = d_v,
                                            .v_token = v_tok,
                                            .g = d_g,
                                            .beta = d_beta,
                                            .k_heads = KH,
                                            .v_heads = VH,
                                            .tokens = TOKS,
                                            .state = {.base = d_s_wy, .stride = state_n},
                                            .out = d_out_wy};
    RF_CHECK(rf_qwen4_delta_prefill_wy(&bad, nullptr, nullptr) == hipErrorInvalidValue);

    free(st_wy);
    free(st_ref);
    free(out_wy);
    free(out_ref);
    release(d_scratch);
    release(d_out_wy);
    release(d_out_ref);
    release(d_s_wy);
    release(d_s_ref);
    release(d_beta);
    release(d_g);
    release(d_v);
    release(d_qk);
    free(init_s);
    free(beta);
    free(g);
    free(v);
    free(qk);
}

static void ref_dequant_q4_head256(const uint8_t *row, float out[256])
{
    const uint16_t *scales = (const uint16_t *)(const void *)(row + 128);
    for (uint32_t g = 0; g < 8; g++) {
        const float sc = rf_half_to_float(scales[g]);
        const uint8_t *bytes = row + (size_t)g * 16;
        for (uint32_t u = 0; u < 4; u++) {
            const uint8_t *b = bytes + (size_t)u * 4;
            for (uint32_t j = 0; j < 4; j++) {
                const int lo = (int)(b[j] & 0x0FU) - 8;
                const int hi = (int)(b[j] >> 4U) - 8;
                out[g * 32 + u * 8 + j] = (float)lo * sc;
                out[g * 32 + u * 8 + 4 + j] = (float)hi * sc;
            }
        }
    }
}

static double max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        worst = d > worst ? d : worst;
    }
    return worst;
}

static void dequant_q4_kv_to_f16(const uint8_t *kq4, const uint8_t *vq4, uint32_t total,
                                 uint32_t kvh, uint16_t *kdq, uint16_t *vdq)
{
    for (uint32_t p = 0; p < total; p++) {
        for (uint32_t kh = 0; kh < kvh; kh++) {
            float kr[256];
            float vr[256];
            const size_t qoff = ((size_t)p * kvh + kh) * RF_QWEN4_KV_Q4_HEAD_BYTES;
            const size_t foff = ((size_t)p * kvh + kh) * 256U;
            ref_dequant_q4_head256(kq4 + qoff, kr);
            ref_dequant_q4_head256(vq4 + qoff, vr);
            for (uint32_t d = 0; d < 256U; d++) {
                kdq[foff + d] = rf_float_to_half(kr[d]);
                vdq[foff + d] = rf_float_to_half(vr[d]);
            }
        }
    }
}

RF_TEST(q4_kv_attention_and_split_prefix)
{
    require_gpu();
    enum : uint32_t {
        H = 16,
        KVH = 2,
        DIM = 256,
        PFX = 64,
        POS = 100,
        TOKS = 5,
        TOTAL = POS + TOKS - 1
    };
    const size_t q_tok = (size_t)H * DIM;
    const size_t kv_tok = (size_t)KVH * DIM;
    const size_t q4_row = (size_t)KVH * RF_QWEN4_KV_Q4_HEAD_BYTES;
    const float scale = 1.0f / sqrtf((float)DIM);
    uint64_t rng = 8801;

    float *q_full = zalloc((size_t)TOTAL * 2U * q_tok * sizeof *q_full);
    float *k_in = zalloc((size_t)TOTAL * kv_tok * sizeof *k_in);
    float *v_in = zalloc((size_t)TOTAL * kv_tok * sizeof *v_in);
    float *q_norm = zalloc(DIM * sizeof *q_norm);
    float *k_norm = zalloc(DIM * sizeof *k_norm);
    for (size_t i = 0; i < (size_t)TOTAL * 2U * q_tok; i++) {
        q_full[i] = random_float(&rng, 1.0f);
    }
    for (size_t i = 0; i < (size_t)TOTAL * kv_tok; i++) {
        k_in[i] = random_float(&rng, 1.2f);
        v_in[i] = random_float(&rng, 1.2f);
    }
    for (size_t i = 0; i < DIM; i++) {
        q_norm[i] = 1.0f + random_float(&rng, 0.2f);
        k_norm[i] = 1.0f + random_float(&rng, 0.2f);
    }

    float *d_qfull = upload(q_full, (size_t)TOTAL * 2U * q_tok * sizeof *q_full);
    float *d_k = upload(k_in, (size_t)TOTAL * kv_tok * sizeof *k_in);
    float *d_v = upload(v_in, (size_t)TOTAL * kv_tok * sizeof *v_in);
    float *d_qn = upload(q_norm, DIM * sizeof *q_norm);
    float *d_kn = upload(k_norm, DIM * sizeof *k_norm);
    float *d_q = upload(nullptr, (size_t)TOTAL * q_tok * sizeof(float));
    uint8_t *d_kq4 = upload(nullptr, (size_t)TOTAL * q4_row);
    uint8_t *d_vq4 = upload(nullptr, (size_t)TOTAL * q4_row);
    uint8_t *d_kq4_2 = upload(nullptr, (size_t)TOTAL * q4_row);
    uint8_t *d_vq4_2 = upload(nullptr, (size_t)TOTAL * q4_row);

    const struct rf_qwen4_attention_prep_args prep = {
        .q_full = d_qfull,
        .q_stride = (size_t)2 * DIM,
        .q_token = (size_t)2 * q_tok,
        .q_norm = d_qn,
        .q = d_q,
        .k = d_k,
        .k_norm = d_kn,
        .v = d_v,
        .k_cache_q4 = d_kq4,
        .v_cache_q4 = d_vq4,
        .heads = H,
        .kv_heads = KVH,
        .dim = DIM,
        .rope_dims = 64,
        .pos = 0,
        .tokens = TOTAL,
        .eps = 1e-6f,
        .rope_base = 1e6f,
    };
    bool ok = RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prep(&prep, nullptr))) &&
              RF_CHECK(RF_HIP_CHECK(
                  rf_qwen4_kv_store_q4(d_k, d_v, KVH, TOTAL, d_kq4_2, d_vq4_2, nullptr)));

    /* kv_store_q4 must match attention_prep's Q4 bytes bit-for-bit. */
    uint8_t *h_kq4 = zalloc((size_t)TOTAL * q4_row);
    uint8_t *h_vq4 = zalloc((size_t)TOTAL * q4_row);
    uint8_t *h_kq4_2 = zalloc((size_t)TOTAL * q4_row);
    uint8_t *h_vq4_2 = zalloc((size_t)TOTAL * q4_row);
    ok = ok && download(h_kq4, d_kq4, (size_t)TOTAL * q4_row) &&
         download(h_vq4, d_vq4, (size_t)TOTAL * q4_row) &&
         download(h_kq4_2, d_kq4_2, (size_t)TOTAL * q4_row) &&
         download(h_vq4_2, d_vq4_2, (size_t)TOTAL * q4_row);
    if (ok) {
        RF_CHECK_MEM_EQ(h_kq4, h_kq4_2, (size_t)TOTAL * q4_row);
        RF_CHECK_MEM_EQ(h_vq4, h_vq4_2, (size_t)TOTAL * q4_row);
    }

    /* Dequantize Q4 K/V to F16 so F16 attention serves as exact reference for Q4 attention. */
    uint16_t *h_kdq = zalloc((size_t)TOTAL * kv_tok * sizeof *h_kdq);
    uint16_t *h_vdq = zalloc((size_t)TOTAL * kv_tok * sizeof *h_vdq);
    if (ok) {
        dequant_q4_kv_to_f16(h_kq4, h_vq4, TOTAL, KVH, h_kdq, h_vdq);
    }
    uint16_t *d_kdq = upload(h_kdq, (size_t)TOTAL * kv_tok * sizeof *h_kdq);
    uint16_t *d_vdq = upload(h_vdq, (size_t)TOTAL * kv_tok * sizeof *h_vdq);
    const size_t part_n = rf_qwen4_attention_partial_floats(H, DIM, TOKS, TOTAL);
    float *d_part = upload(nullptr, part_n * sizeof(float));
    float *d_ref = upload(nullptr, (size_t)TOKS * q_tok * sizeof(float));
    float *d_got = upload(nullptr, (size_t)TOKS * q_tok * sizeof(float));
    float *d_got2 = upload(nullptr, (size_t)TOKS * q_tok * sizeof(float));
    float *h_ref = zalloc((size_t)TOKS * q_tok * sizeof(float));
    float *h_got = zalloc((size_t)TOKS * q_tok * sizeof(float));
    float *h_got2 = zalloc((size_t)TOKS * q_tok * sizeof(float));

    const float *d_q_tail = d_q + (size_t)(POS - 1) * q_tok;
    const struct rf_qwen4_attention_args a_ref = {
        .q = d_q_tail,
        .k_cache = d_kdq,
        .v_cache = d_vdq,
        .heads = H,
        .kv_heads = KVH,
        .head_dim = DIM,
        .n_kv = POS,
        .tokens = TOKS,
        .scale = scale,
        .partial = d_part,
        .out = d_ref,
    };
    const struct rf_qwen4_attention_args a_q4 = {
        .q = d_q_tail,
        .k_cache_q4 = d_kq4,
        .v_cache_q4 = d_vq4,
        .heads = H,
        .kv_heads = KVH,
        .head_dim = DIM,
        .n_kv = POS,
        .tokens = TOKS,
        .scale = scale,
        .partial = d_part,
        .out = d_got,
    };
    struct rf_qwen4_attention_args a_q4_split = a_q4;
    a_q4_split.k_cache_q4 = d_kq4 + (size_t)PFX * q4_row;
    a_q4_split.v_cache_q4 = d_vq4 + (size_t)PFX * q4_row;
    a_q4_split.prefix_k = d_kq4;
    a_q4_split.prefix_v = d_vq4;
    a_q4_split.prefix_len = PFX;
    a_q4_split.out = d_got2;

    if (ok && RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention(&a_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention(&a_q4, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention(&a_q4_split, nullptr))) &&
        download(h_ref, d_ref, (size_t)TOKS * q_tok * sizeof(float)) &&
        download(h_got, d_got, (size_t)TOKS * q_tok * sizeof(float)) &&
        download(h_got2, d_got2, (size_t)TOKS * q_tok * sizeof(float))) {
        RF_CHECK(max_abs_diff_f32(h_got, h_ref, (size_t)TOKS * q_tok) < 1e-4);
        RF_CHECK_MEM_EQ(h_got, h_got2, (size_t)TOKS * q_tok * sizeof(float));
        /* T=1 must match token 0 of T=5 bit-for-bit. */
        struct rf_qwen4_attention_args a_t1 = a_q4_split;
        a_t1.tokens = 1;
        a_t1.out = d_got2;
        if (RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention(&a_t1, nullptr))) &&
            download(h_got2, d_got2, q_tok * sizeof(float))) {
            RF_CHECK_MEM_EQ(h_got, h_got2, q_tok * sizeof(float));
        }
    }

    /* Prefill attention Q4 flat & split prefix match dequantized F16 prefill bit-for-bit. */
    const struct rf_qwen4_prefill_attention_args p_ref = {
        .q = d_q_tail,
        .k_cache = d_kdq,
        .v_cache = d_vdq,
        .heads = H,
        .kv_heads = KVH,
        .pos = POS - 1,
        .tokens = TOKS,
        .scale = scale,
        .out = d_ref,
    };
    const struct rf_qwen4_prefill_attention_args p_q4 = {
        .q = d_q_tail,
        .k_cache_q4 = d_kq4,
        .v_cache_q4 = d_vq4,
        .heads = H,
        .kv_heads = KVH,
        .pos = POS - 1,
        .tokens = TOKS,
        .scale = scale,
        .out = d_got,
    };
    struct rf_qwen4_prefill_attention_args p_q4_split = p_q4;
    p_q4_split.k_cache_q4 = d_kq4 + (size_t)PFX * q4_row;
    p_q4_split.v_cache_q4 = d_vq4 + (size_t)PFX * q4_row;
    p_q4_split.prefix_k = d_kq4;
    p_q4_split.prefix_v = d_vq4;
    p_q4_split.prefix_len = PFX;
    p_q4_split.out = d_got2;
    if (ok && RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prefill(&p_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prefill(&p_q4, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_attention_prefill(&p_q4_split, nullptr))) &&
        download(h_ref, d_ref, (size_t)TOKS * q_tok * sizeof(float)) &&
        download(h_got, d_got, (size_t)TOKS * q_tok * sizeof(float)) &&
        download(h_got2, d_got2, (size_t)TOKS * q_tok * sizeof(float))) {
        RF_CHECK(max_abs_diff_f32(h_got, h_ref, (size_t)TOKS * q_tok) < 1e-4);
        RF_CHECK_MEM_EQ(h_got, h_got2, (size_t)TOKS * q_tok * sizeof(float));
    }

    RF_CHECK(rf_qwen4_kv_store_q4(nullptr, d_v, KVH, 1, d_kq4, d_vq4, nullptr) ==
             hipErrorInvalidValue);
    struct rf_qwen4_attention_args bad_a = a_q4_split;
    bad_a.prefix_k = nullptr;
    RF_CHECK(rf_qwen4_attention(&bad_a, nullptr) == hipErrorInvalidValue);

    free(h_got2);
    free(h_got);
    free(h_ref);
    release(d_got2);
    release(d_got);
    release(d_ref);
    release(d_part);
    release(d_vdq);
    release(d_kdq);
    free(h_vdq);
    free(h_kdq);
    free(h_vq4_2);
    free(h_kq4_2);
    free(h_vq4);
    free(h_kq4);
    release(d_vq4_2);
    release(d_kq4_2);
    release(d_vq4);
    release(d_kq4);
    release(d_q);
    release(d_kn);
    release(d_qn);
    release(d_v);
    release(d_k);
    release(d_qfull);
    free(k_norm);
    free(q_norm);
    free(v_in);
    free(k_in);
    free(q_full);
}

RF_TEST(int8_qsa_indexer_and_split_prefix)
{
    require_gpu();
    enum : uint32_t {
        IH = 4,
        IDIM = 128,
        PFX = 64,
        POS = 100,
        TOKS = 5,
        TOTAL = POS + TOKS - 1,
        BLOCKS = TOTAL / RF_QWEN4_KPOOL,
        PFX_BLKS = PFX / RF_QWEN4_KPOOL
    };
    uint64_t rng = 8899;
    float *iq = zalloc((size_t)TOKS * IH * IDIM * sizeof *iq);
    float *ik = zalloc((size_t)BLOCKS * IDIM * sizeof *ik);
    for (size_t i = 0; i < (size_t)TOKS * IH * IDIM; i++) {
        iq[i] = random_float(&rng, 1.0f);
    }
    for (size_t i = 0; i < (size_t)BLOCKS * IDIM; i++) {
        ik[i] = random_float(&rng, 1.0f);
    }
    float *d_iq = upload(iq, (size_t)TOKS * IH * IDIM * sizeof *iq);
    float *d_ik = upload(ik, (size_t)BLOCKS * IDIM * sizeof *ik);
    int8_t *d_iki8 = upload(nullptr, (size_t)BLOCKS * IDIM);
    float *d_iksc = upload(nullptr, (size_t)BLOCKS * sizeof(float));
    bool ok =
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_quantize_i8(d_ik, IDIM, BLOCKS, d_iki8, d_iksc, nullptr)));
    int8_t *h_iki8 = zalloc((size_t)BLOCKS * IDIM);
    float *h_iksc = zalloc((size_t)BLOCKS * sizeof(float));
    uint16_t *h_ikdq = zalloc((size_t)BLOCKS * IDIM * sizeof(uint16_t));
    ok = ok && download(h_iki8, d_iki8, (size_t)BLOCKS * IDIM) &&
         download(h_iksc, d_iksc, (size_t)BLOCKS * sizeof(float));
    if (ok) {
        for (uint32_t b = 0; b < BLOCKS; b++) {
            for (uint32_t d = 0; d < IDIM; d++) {
                h_ikdq[(size_t)b * IDIM + d] =
                    rf_float_to_half((float)h_iki8[(size_t)b * IDIM + d] * h_iksc[b]);
            }
        }
    }
    uint16_t *d_ikdq = upload(h_ikdq, (size_t)BLOCKS * IDIM * sizeof(uint16_t));
    const size_t stride = BLOCKS + 3U;
    float *d_sc_ref = upload(nullptr, (size_t)TOKS * stride * sizeof(float));
    float *d_sc_flat = upload(nullptr, (size_t)TOKS * stride * sizeof(float));
    float *d_sc_split = upload(nullptr, (size_t)TOKS * stride * sizeof(float));
    float *h_sc_ref = zalloc((size_t)TOKS * stride * sizeof(float));
    float *h_sc_flat = zalloc((size_t)TOKS * stride * sizeof(float));
    float *h_sc_split = zalloc((size_t)TOKS * stride * sizeof(float));
    const float iweight = 1.0f / sqrtf((float)IDIM);

    const struct rf_qwen4_index_args ia_ref = {
        .q = d_iq,
        .keys = d_ikdq,
        .heads = IH,
        .dim = IDIM,
        .pos = POS - 1,
        .tokens = TOKS,
        .weight = iweight,
        .score = d_sc_ref,
        .score_stride = stride,
    };
    const struct rf_qwen4_index_args ia_flat = {
        .q = d_iq,
        .keys_i8 = d_iki8,
        .key_scales = d_iksc,
        .heads = IH,
        .dim = IDIM,
        .pos = POS - 1,
        .tokens = TOKS,
        .weight = iweight,
        .score = d_sc_flat,
        .score_stride = stride,
    };
    struct rf_qwen4_index_args ia_split = ia_flat;
    ia_split.keys_i8 = d_iki8 + (size_t)PFX_BLKS * IDIM;
    ia_split.key_scales = d_iksc + PFX_BLKS;
    ia_split.prefix_keys = d_iki8;
    ia_split.prefix_key_scales = d_iksc;
    ia_split.prefix_blocks = PFX_BLKS;
    ia_split.score = d_sc_split;

    for (int prefill = 0; prefill < 2; prefill++) {
        if (ok &&
            RF_CHECK(RF_HIP_CHECK(prefill ? rf_qwen4_index_score_prefill(&ia_ref, nullptr)
                                          : rf_qwen4_index_score(&ia_ref, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(prefill ? rf_qwen4_index_score_prefill(&ia_flat, nullptr)
                                          : rf_qwen4_index_score(&ia_flat, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(prefill ? rf_qwen4_index_score_prefill(&ia_split, nullptr)
                                          : rf_qwen4_index_score(&ia_split, nullptr))) &&
            download(h_sc_ref, d_sc_ref, (size_t)TOKS * stride * sizeof(float)) &&
            download(h_sc_flat, d_sc_flat, (size_t)TOKS * stride * sizeof(float)) &&
            download(h_sc_split, d_sc_split, (size_t)TOKS * stride * sizeof(float))) {
            for (uint32_t t = 0; t < TOKS; t++) {
                const uint32_t n_vis = (POS + t) / RF_QWEN4_KPOOL;
                RF_CHECK(max_abs_diff_f32(h_sc_flat + t * stride, h_sc_ref + t * stride, n_vis) <
                         5e-3);
                RF_CHECK_MEM_EQ(h_sc_flat + t * stride, h_sc_split + t * stride,
                                (size_t)n_vis * sizeof(float));
            }
        }
    }

    RF_CHECK(rf_qwen4_quantize_i8(d_ik, 0, BLOCKS, d_iki8, d_iksc, nullptr) ==
             hipErrorInvalidValue);
    struct rf_qwen4_index_args bad_i = ia_split;
    bad_i.prefix_key_scales = nullptr;
    RF_CHECK(rf_qwen4_index_score(&bad_i, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_qwen4_index_score_prefill(&bad_i, nullptr) == hipErrorInvalidValue);

    free(h_sc_split);
    free(h_sc_flat);
    free(h_sc_ref);
    release(d_sc_split);
    release(d_sc_flat);
    release(d_sc_ref);
    release(d_ikdq);
    free(h_ikdq);
    free(h_iksc);
    free(h_iki8);
    release(d_iksc);
    release(d_iki8);
    release(d_ik);
    release(d_iq);
    free(ik);
    free(iq);
}

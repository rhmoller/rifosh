/*
 * GPU tier: the two-tier keys and values (rf_tier.h) against CPU references: the rotation,
 * the codes and scales, the approximate logits and the top-k thresholds.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_ops.h"
#include "rf_test.h"
#include "rf_tier.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum : size_t {
    D = RF_TIER_DIM,
    HEADS = 24,
    KV = 8,
    WIDTH = KV * D
};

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

static float level(uint32_t code)
{
    static const float levels[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    return levels[code & 3U];
}

/* Keys and values like a model's: a few large dimensions, which the rotation spreads. */
static uint16_t *random_cache(size_t rows, uint64_t seed)
{
    uint16_t *c = host_alloc(rows * WIDTH * sizeof *c);
    uint64_t state = seed;
    for (size_t i = 0; i < rows * WIDTH; i++) {
        const float big = i % D == 3 || i % D == 77 ? 8.0f : 1.0f;
        c[i] = rf_float_to_half(uniform(&state, big) + 0.3f);
    }
    return c;
}

RF_TEST(rotation_is_orthonormal)
{
    float *x = random_host(D, 1, 1.0f);
    float *y = random_host(D, 2, 1.0f);
    double dot = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < D; i++) {
        dot += (double)x[i] * (double)y[i];
        norm += (double)x[i] * (double)x[i];
    }
    rf_tier_rotate(x);
    rf_tier_rotate(y);
    double rdot = 0.0;
    double rnorm = 0.0;
    for (size_t i = 0; i < D; i++) {
        rdot += (double)x[i] * (double)y[i];
        rnorm += (double)x[i] * (double)x[i];
    }
    RF_CHECK(fabs(rdot - dot) < 1e-5 * norm);
    RF_CHECK(fabs(rnorm - norm) < 1e-5 * norm);
    free(y);
    free(x);
}

/* The rows a host makes of cache row r, head g: rotated as the GPU does (same order). */
static void host_rotated(const uint16_t *cache, size_t r, size_t g, float *x)
{
    for (size_t d = 0; d < D; d++) {
        x[d] = rf_half_to_float(cache[r * WIDTH + g * D + d]);
    }
    rf_tier_rotate(x);
}

static uint32_t host_code(double x, double edge)
{
    if (x < 0.0) {
        return x < -edge ? 0U : 1U;
    }
    return x < edge ? 2U : 3U;
}

struct key_stats {
    size_t code_misses;
    double err;
    double energy;
};

/* Row r, head g of the tier against the host: the key's codes and scale. */
static void check_key_row(const uint16_t *k, size_t r, size_t g, const struct rf_tier_row *t,
                          struct key_stats *stats)
{
    float x[D];
    host_rotated(k, r, g, x);
    double ss = 0.0;
    for (size_t d = 0; d < D; d++) {
        ss += (double)x[d] * (double)x[d];
    }
    const double edge = 0.9816 * sqrt(ss / (double)D);
    double fit = 0.0;
    double norm = 0.0;
    for (size_t d = 0; d < D; d++) {
        const uint32_t code = (t->k[d / 16] >> (2 * (d % 16))) & 3U;
        stats->code_misses += code != host_code((double)x[d], edge);
        fit += (double)x[d] * (double)level(code);
        norm += (double)level(code) * (double)level(code);
    }
    RF_CHECK(fabs((double)t->k_scale - fit / norm) <= 1e-5 * fabs(fit / norm));
    for (size_t d = 0; d < D; d++) {
        const uint32_t code = (t->k[d / 16] >> (2 * (d % 16))) & 3U;
        const double e = (double)x[d] - (double)t->k_scale * (double)level(code);
        stats->err += e * e;
        stats->energy += (double)x[d] * (double)x[d];
    }
}

/* The value's signs and scale. */
static void check_value_row(const uint16_t *v, size_t r, size_t g, const struct rf_tier_row *t)
{
    float x[D];
    host_rotated(v, r, g, x);
    double magnitude = 0.0;
    for (size_t d = 0; d < D; d++) {
        const bool negative = ((t->v[d / 32] >> (d % 32)) & 1U) != 0;
        RF_CHECK(negative == (x[d] < 0.0f));
        magnitude += fabs((double)x[d]);
    }
    RF_CHECK(fabs((double)t->v_scale - magnitude / (double)D) <= 1e-5 * magnitude / (double)D);
}

RF_TEST(store_codes_and_scales_match_the_host)
{
    require_gpu();
    enum {
        ROWS = 12,
        FIRST = 4,
        TOKENS = 7
    };
    uint16_t *k = random_cache(ROWS, 11);
    uint16_t *v = random_cache(ROWS, 12);
    uint16_t *dk = to_device(k, ROWS * WIDTH * sizeof *k);
    uint16_t *dv = to_device(v, ROWS * WIDTH * sizeof *v);
    struct rf_tier_row *dt = to_device(nullptr, ROWS * KV * sizeof(struct rf_tier_row));
    RF_CHECK(RF_HIP_CHECK(rf_tier_store(dk, dv, KV, ROWS, FIRST, TOKENS, dt, nullptr)));
    struct rf_tier_row *got = host_alloc(ROWS * KV * sizeof *got);
    from_device(got, dt, ROWS * KV * sizeof *got);
    struct key_stats stats = {0};
    for (size_t r = 0; r < ROWS; r++) {
        for (size_t g = 0; g < KV; g++) {
            const struct rf_tier_row *t = &got[g * ROWS + r];
            if (r < FIRST || r >= FIRST + TOKENS) {
                RF_CHECK(t->k_scale == 0.0f && t->v_scale == 0.0f); /* rows not stored */
                continue;
            }
            check_key_row(k, r, g, t, &stats);
            check_value_row(v, r, g, t);
        }
    }
    /* codes may differ only where a dimension sits on an edge, to rounding */
    RF_CHECK(stats.code_misses <= 2);
    /* 2-bit Lloyd-Max keeps ~88% of a normal variable's energy */
    RF_CHECK(stats.err < 0.15 * stats.energy);
    free(got);
    release(dt);
    release(dv);
    release(dk);
    free(v);
    free(k);
}

/* The scan's logit of one key for one query, from its tier row, in double; *size gets the
 * sum of the terms' magnitudes, which float rounding is relative to. */
static double host_score(const float *q, const struct rf_tier_row *row, double scale, double *size)
{
    float x[D];
    memcpy(x, q, sizeof x);
    rf_tier_rotate(x);
    double dot = 0.0;
    double sum = 0.0;
    for (size_t d = 0; d < D; d++) {
        const double term = (double)x[d] * (double)level(row->k[d / 16] >> (2 * (d % 16)));
        dot += term;
        sum += fabs(term);
    }
    const double factor = (double)row->k_scale * scale;
    *size = sum * fabs(factor);
    return dot * factor;
}

static void check_scan(uint32_t n_keys, uint32_t queries)
{
    const uint32_t end = n_keys + queries - 1;
    const size_t stride = end + 5;
    uint16_t *k = random_cache(end, 21);
    float *q = random_host((size_t)queries * HEADS * D, 22, 1.0f);
    uint16_t *dk = to_device(k, (size_t)end * WIDTH * sizeof *k);
    struct rf_tier_row *dt = to_device(nullptr, (size_t)end * KV * sizeof(struct rf_tier_row));
    float *dq = to_device(q, (size_t)queries * HEADS * D * sizeof *q);
    float *ds = to_device(nullptr, queries * HEADS * stride * sizeof(float));
    for (uint32_t r = 0; r < end; r += RF_BATCH_MAX) {
        const uint32_t n = end - r < RF_BATCH_MAX ? end - r : RF_BATCH_MAX;
        RF_CHECK(RF_HIP_CHECK(rf_tier_store(dk, dk, KV, end, r, n, dt, nullptr)));
    }
    const float scale = 0.0883883f;
    const struct rf_tier_scan_args a = {.q = dq,
                                        .tier = dt,
                                        .rows = end,
                                        .n_keys = n_keys,
                                        .n_head = HEADS,
                                        .n_head_kv = KV,
                                        .n_queries = queries,
                                        .scale = scale,
                                        .scores = ds,
                                        .stride = stride};
    RF_CHECK(RF_HIP_CHECK(rf_tier_scan(&a, nullptr)));
    struct rf_tier_row *rows = host_alloc((size_t)end * KV * sizeof *rows);
    float *got = host_alloc(queries * HEADS * stride * sizeof *got);
    from_device(rows, dt, (size_t)end * KV * sizeof *rows);
    from_device(got, ds, queries * HEADS * stride * sizeof *got);
    size_t bad = 0;
    for (uint32_t t = 0; t < queries; t++) {
        for (size_t h = 0; h < HEADS; h++) {
            const float *qh = q + ((size_t)t * HEADS + h) * D;
            const float *s = got + ((size_t)t * HEADS + h) * stride;
            for (uint32_t j = 0; j < end; j++) {
                if (j >= n_keys + t) {
                    bad += s[j] != -INFINITY;
                    continue;
                }
                double size = 0.0;
                const double want = host_score(qh, &rows[(h / 3) * end + j], (double)scale, &size);
                bad += fabs((double)s[j] - want) > 1e-6 * size + 1e-30;
            }
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    free(got);
    free(rows);
    release(ds);
    release(dq);
    release(dt);
    release(dk);
    free(q);
    free(k);
}

RF_TEST(scan_matches_the_host)
{
    require_gpu();
    check_scan(1, 1);
    check_scan(700, 1);
    check_scan(700, 3); /* three chunks; the batch's later tokens see more keys */
    check_scan(300, 8);
}

/* A query's threshold takes at least `top` of its candidates, and fewer than `top` lie above
 * the threshold's bin (which starts at the highest bit in which the candidates differ). */
static void check_threshold(const float *s, uint32_t candidates, uint32_t top, uint32_t thr)
{
    uint32_t hi = 0;
    uint32_t lo = 0xFFFFFFFFU;
    for (uint32_t j = 0; j < candidates; j++) {
        const uint32_t key = rf_tier_order(s[j]);
        hi = key > hi ? key : hi;
        lo = key < lo ? key : lo;
    }
    uint32_t width = 0;
    while (width < 32 && (hi ^ lo) >> width != 0) {
        width++;
    }
    const uint32_t shift = width > 22 ? width - 22 : 0;
    uint32_t taken = 0;
    uint32_t above = 0;
    for (uint32_t j = 0; j < candidates; j++) {
        const uint32_t key = rf_tier_order(s[j]);
        taken += key >= thr;
        above += (key >> shift) > (thr >> shift);
    }
    RF_CHECK(taken >= top);
    RF_CHECK(above < top);
}

/* The keys a threshold selects, and the most the threshold could have dropped. */
static void check_select(uint32_t n_keys, uint32_t queries, uint32_t recent, uint32_t top,
                         uint64_t seed)
{
    const size_t stride = n_keys + queries - 1;
    float *s = random_host(queries * HEADS * stride, seed, 20.0f);
    /* some exact ties, and a tight cluster at the top */
    for (size_t i = 0; i < queries * HEADS * stride; i += 7) {
        s[i] = 3.0f;
    }
    for (size_t i = 0; i < queries * HEADS * stride; i += 101) {
        s[i] = 19.9f + (float)(i % 13) * 1e-6f;
    }
    float *ds = to_device(s, queries * HEADS * stride * sizeof *s);
    uint32_t *dthr = to_device(nullptr, queries * HEADS * sizeof(uint32_t));
    const struct rf_tier_select_args a = {.scores = ds,
                                          .stride = stride,
                                          .n_keys = n_keys,
                                          .n_head = HEADS,
                                          .n_queries = queries,
                                          .recent = recent,
                                          .top = top,
                                          .threshold = dthr};
    RF_CHECK(RF_HIP_CHECK(rf_tier_select(&a, nullptr)));
    uint32_t *thr = host_alloc(queries * HEADS * sizeof *thr);
    from_device(thr, dthr, queries * HEADS * sizeof *thr);
    for (uint32_t t = 0; t < queries; t++) {
        const uint32_t seen = n_keys + t;
        const uint32_t candidates = seen > recent ? seen - recent : 0;
        for (size_t h = 0; h < HEADS; h++) {
            const size_t qi = (size_t)t * HEADS + h;
            if (candidates <= top) {
                RF_CHECK_UINT_EQ(thr[qi], 0);
                continue;
            }
            check_threshold(s + qi * stride, candidates, top, thr[qi]);
        }
    }
    free(thr);
    release(dthr);
    release(ds);
    free(s);
}

RF_TEST(select_finds_the_top_keys)
{
    require_gpu();
    check_select(5000, 1, 1024, 1024, 31);
    check_select(5000, 3, 100, 300, 32);
    check_select(2000, 8, 1024, 1024, 33); /* every query has fewer candidates than top */
    check_select(2050, 8, 1024, 1024, 34); /* the later tokens have more */
}

RF_TEST(bad_arguments_are_rejected)
{
    require_gpu();
    float *f = to_device(nullptr, 4096);
    struct rf_tier_row *t = to_device(nullptr, 4096);
    uint16_t *c = to_device(nullptr, 4096);
    uint32_t *thr = to_device(nullptr, 4096);
    RF_CHECK(rf_tier_store(nullptr, c, KV, 4, 0, 1, t, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_tier_store(c, c, KV, 4, 0, 0, t, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_tier_store(c, c, KV, 16, 0, 17, t, nullptr) == hipErrorInvalidValue); /* rows */
    RF_CHECK(rf_tier_store(c, c, KV, RF_TOKENS_MAX + 2, 0, RF_TOKENS_MAX + 1, t, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_tier_store(c, c, KV, 4, 3, 2, t, nullptr) == hipErrorInvalidValue); /* past rows */
    struct rf_tier_scan_args s = {.q = f,
                                  .tier = t,
                                  .rows = 5,
                                  .n_keys = 4,
                                  .n_head = HEADS,
                                  .n_head_kv = KV,
                                  .n_queries = 2,
                                  .scale = 1.0f,
                                  .scores = f,
                                  .stride = 4};
    RF_CHECK(rf_tier_scan(&s, nullptr) == hipErrorInvalidValue); /* stride below 5 keys */
    s.stride = 5;
    s.n_head = 16;
    RF_CHECK(rf_tier_scan(&s, nullptr) == hipErrorInvalidValue);
    struct rf_tier_select_args a = {.scores = f,
                                    .stride = 5,
                                    .n_keys = 4,
                                    .n_head = HEADS,
                                    .n_queries = 2,
                                    .recent = 1,
                                    .top = 0,
                                    .threshold = thr};
    RF_CHECK(rf_tier_select(&a, nullptr) == hipErrorInvalidValue);
    a.top = 1;
    a.n_queries = RF_BATCH_MAX + 1;
    RF_CHECK(rf_tier_select(&a, nullptr) == hipErrorInvalidValue);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    release(thr);
    release(c);
    release(t);
    release(f);
}

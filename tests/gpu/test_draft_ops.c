/*
 * The drafter's kernels (rf_inkling_draft_ops.h) against double-precision CPU references. The
 * drafter need not match llama.cpp bit for bit (the target checks every draft), so these
 * check the arithmetic to float accuracy, relative to the size of the terms summed.
 */

#include "rf_gpu.h"
#include "rf_inkling_draft_ops.h"
#include "rf_ops.h"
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

static uint16_t to_bf16(float x)
{
    uint32_t bits = 0;
    memcpy(&bits, &x, 4);
    return (uint16_t)((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

static double from_bf16(uint16_t b)
{
    const uint32_t bits = (uint32_t)b << 16;
    float x = 0.0f;
    memcpy(&x, &bits, 4);
    return (double)x;
}

static double from_half(uint16_t h)
{
    _Float16 x = 0;
    memcpy(&x, &h, 2);
    return (double)x;
}

/* |got - want| within tol * scale, counted; the first few reported. */
struct errors {
    const char *what;
    size_t bad;
};

static void near(struct errors *e, size_t i, float got_f, double want, double scale, double tol)
{
    const double got = (double)got_f;
    if (!(fabs(got - want) <= tol * scale) && e->bad++ < 5) {
        rf_test_fail(__FILE__, __LINE__, "%s[%zu]: %.9g, want %.9g (scale %.3g)", e->what, i, got,
                     want, scale);
    }
}

/* --- Q8_0 ------------------------------------------------------------------------------- */

static uint8_t *random_q8_0(size_t rows, size_t k, uint64_t seed)
{
    const size_t bytes = rows * rf_qtype_row_bytes(RF_Q8_0, k);
    uint8_t *w = host_alloc(bytes);
    uint64_t state = seed;
    for (size_t i = 0; i < bytes; i++) {
        w[i] = (uint8_t)splitmix64(&state);
    }
    for (size_t b = 0; b < bytes / RF_Q8_0_BLOCK_BYTES; b++) {
        const uint64_t r = splitmix64(&state);
        const uint16_t d = (uint16_t)((3 + r % 8) << 10 | ((r >> 8) & 0x3FFU));
        memcpy(w + b * RF_Q8_0_BLOCK_BYTES, &d, 2);
    }
    return w;
}

static void check_q8_0(uint32_t rows, uint32_t k, uint32_t tokens)
{
    const size_t stride = k + 32;
    uint8_t *w = random_q8_0(rows, k, rows + k);
    float *x = random_host(tokens * stride, tokens, 1.0f);
    float *want = host_alloc(rows * sizeof(float));
    float *got = host_alloc((size_t)tokens * (rows + 1) * sizeof(float));
    const size_t w_bytes = rows * rf_qtype_row_bytes(RF_Q8_0, k);
    uint8_t *dw = to_device(w, w_bytes);
    float *dx = to_device(x, tokens * stride * sizeof(float));
    float *dy = to_device(nullptr, (size_t)tokens * (rows + 1) * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        rf_matvec_q8_0_tokens(dw, rows, k, dx, stride, dy, rows + 1, tokens, nullptr)));
    from_device(got, dy, (size_t)tokens * (rows + 1) * sizeof(float));
    struct errors e = {"q8_0", 0};
    double *magnitude = host_alloc(rows * sizeof(double));
    float *alone = host_alloc(rows * sizeof(float));
    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(rf_matvec_ref(RF_Q8_0, w, rows, k, x + t * stride, want, magnitude));
        for (uint32_t r = 0; r < rows; r++) {
            near(&e, r, got[t * (rows + 1) + r], (double)want[r], magnitude[r], 1e-5);
        }
        /* and the bits the token gets alone: a batch's drafts are those of one token */
        RF_CHECK(RF_HIP_CHECK(
            rf_matvec_q8_0_tokens(dw, rows, k, dx + t * stride, stride, dy, rows + 1, 1, nullptr)));
        from_device(alone, dy, rows * sizeof(float));
        if (!RF_CHECK(memcmp(alone, got + (size_t)t * (rows + 1), rows * sizeof(float)) == 0)) {
            printf("    q8_0 %u x %u, token %u of %u: not its bits alone\n", rows, k, t, tokens);
        }
    }
    free(alone);
    free(magnitude);
    release(dy);
    release(dx);
    release(dw);
    free(got);
    free(want);
    free(x);
    free(w);
}

RF_TEST(q8_0_matvec_matches_reference)
{
    require_gpu();
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        check_q8_0(37, 2304, tokens);
    }
    check_q8_0(100, 9216, 3);
    check_q8_0(9, 32, 2);
    float *f = to_device(nullptr, 4096);
    RF_CHECK(rf_matvec_q8_0_tokens((const uint8_t *)f, 2, 33, f, 64, f, 2, 1, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_tokens((const uint8_t *)f, 2, 32, f, 64, f, 2, 9, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_tokens((const uint8_t *)f, 2, 32, f + 1, 64, f, 2, 1, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_tokens((const uint8_t *)f, 2, 32, f, 30, f, 2, 2, nullptr) ==
             hipErrorInvalidValue);
    release(f);
}

/* Several matrices on the same inputs in one launch: each matrix's outputs the bits
 * rf_matvec_q8_0_tokens gives it alone, for every token count; the segments of other heights
 * and output strides, a single row among them, and as many as there may be. */
static void check_q8_0_segments(uint32_t count, uint32_t k, uint32_t tokens)
{
    enum : size_t {
        OUTPUTS_MAX = (size_t)RF_BATCH_MAX * RF_MATVEC_SEGMENTS_MAX * 256 /* rows + stride */
    };
    const size_t stride = k + 32;
    float *x = random_host(tokens * stride, tokens + 7, 1.0f);
    float *dx = to_device(x, tokens * stride * sizeof(float));
    struct rf_matvec_segment segments[RF_MATVEC_SEGMENTS_MAX];
    uint8_t *dw[RF_MATVEC_SEGMENTS_MAX];
    size_t outputs = 0;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t rows = i == 1 ? 1 : 37 + 29 * i;
        uint8_t *w = random_q8_0(rows, k, 100 + i);
        dw[i] = to_device(w, rows * rf_qtype_row_bytes(RF_Q8_0, k));
        free(w);
        segments[i] = (struct rf_matvec_segment){
            .weights = dw[i], .rows = rows, .y = nullptr, .y_stride = rows + i};
        outputs += (size_t)tokens * segments[i].y_stride;
    }
    /* rows up to 37 + 29 x 7 = 240 and strides up to 247: within the bound */
    outputs = RF_CHECK(outputs <= OUTPUTS_MAX) ? outputs : OUTPUTS_MAX;
    float *dy = to_device(nullptr, outputs * sizeof(float));
    float *dalone = to_device(nullptr, outputs * sizeof(float));
    float *got = host_alloc(OUTPUTS_MAX * sizeof(float));
    float *alone = host_alloc(OUTPUTS_MAX * sizeof(float));
    size_t at = 0;
    for (uint32_t i = 0; i < count; i++) {
        segments[i].y = dy + at;
        RF_CHECK(
            RF_HIP_CHECK(rf_matvec_q8_0_tokens(dw[i], segments[i].rows, k, dx, stride, dalone + at,
                                               segments[i].y_stride, tokens, nullptr)));
        at += (size_t)tokens * segments[i].y_stride;
    }
    RF_CHECK(RF_HIP_CHECK(hipMemset(dy, 0, outputs * sizeof(float))));
    RF_CHECK(
        RF_HIP_CHECK(rf_matvec_q8_0_segments(segments, count, k, dx, stride, tokens, nullptr)));
    from_device(got, dy, outputs * sizeof(float));
    from_device(alone, dalone, outputs * sizeof(float));
    at = 0;
    for (uint32_t i = 0; i < count; i++) {
        for (uint32_t t = 0; t < tokens; t++) {
            const size_t row = at + (size_t)t * segments[i].y_stride;
            if (!RF_CHECK(memcmp(got + row, alone + row, segments[i].rows * sizeof(float)) == 0)) {
                printf("    segment %u of %u (%u rows), token %u of %u\n", i, count,
                       segments[i].rows, t, tokens);
            }
        }
        at += (size_t)tokens * segments[i].y_stride;
        release(dw[i]);
    }
    free(alone);
    free(got);
    release(dalone);
    release(dy);
    release(dx);
    free(x);
}

RF_TEST(q8_0_segments_give_each_matrix_its_bits_alone)
{
    require_gpu();
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        check_q8_0_segments(3, 2304, tokens);
    }
    check_q8_0_segments(1, 64, 2);
    check_q8_0_segments(RF_MATVEC_SEGMENTS_MAX, 3072, 1);
    float *f = to_device(nullptr, 4096);
    struct rf_matvec_segment m = {.weights = (const uint8_t *)f, .rows = 2, .y = f, .y_stride = 2};
    RF_CHECK(rf_matvec_q8_0_segments(&m, 0, 32, f, 64, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_segments(&m, RF_MATVEC_SEGMENTS_MAX + 1, 32, f, 64, 1, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 33, f, 64, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 32, f, 64, 9, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 32, f + 1, 64, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 32, f, 30, 2, nullptr) == hipErrorInvalidValue);
    m.y_stride = 1;
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 32, f, 64, 2, nullptr) == hipErrorInvalidValue);
    m.y_stride = 2;
    m.rows = 0;
    RF_CHECK(rf_matvec_q8_0_segments(&m, 1, 32, f, 64, 1, nullptr) == hipErrorInvalidValue);
    release(f);
}

/* --- heads: norm + rope ------------------------------------------------------------------ */

static void reference_heads(const float *x, uint32_t heads, const float *weight, float eps,
                            float base, uint32_t pos, double *out)
{
    enum : uint32_t {
        D = RF_INKLING_DRAFT_HEAD
    };
    for (uint32_t h = 0; h < heads; h++) {
        const float *v = x + (size_t)h * D;
        double *o = out + (size_t)h * D;
        double scale = 1.0;
        if (weight != nullptr) {
            double ss = 0.0;
            for (uint32_t i = 0; i < D; i++) {
                ss += (double)v[i] * (double)v[i];
            }
            scale = 1.0 / sqrt(ss / (double)D + (double)eps);
        }
        for (uint32_t i = 0; i < D; i++) {
            o[i] = (double)v[i] * scale * (weight != nullptr ? (double)weight[i] : 1.0);
        }
        if (base > 0.0f) {
            for (uint32_t i = 0; i < D / 2; i++) {
                const double angle = pos * pow((double)base, -2.0 * i / (double)D);
                const double a = o[i];
                const double b = o[i + D / 2];
                o[i] = a * cos(angle) - b * sin(angle);
                o[i + D / 2] = a * sin(angle) + b * cos(angle);
            }
        }
    }
}

static void check_heads(bool norm, float base, uint32_t pos0)
{
    const uint32_t heads = 3;
    const uint32_t tokens = 5;
    const size_t width = (size_t)heads * RF_INKLING_DRAFT_HEAD;
    const size_t stride = width + 8;
    float *x = random_host(tokens * stride, pos0 + 1, 3.0f);
    float *w = random_host(RF_INKLING_DRAFT_HEAD, 7, 2.0f);
    float *dx = to_device(x, tokens * stride * sizeof(float));
    float *dw = to_device(w, RF_INKLING_DRAFT_HEAD * sizeof(float));
    float *dout = to_device(nullptr, tokens * width * sizeof(float));
    uint16_t *dcache = to_device(nullptr, (tokens + 10) * width * sizeof(uint16_t));
    const struct rf_inkling_draft_heads_args a = {.x = dx,
                                                  .x_stride = stride,
                                                  .heads = heads,
                                                  .tokens = tokens,
                                                  .weight = norm ? dw : nullptr,
                                                  .eps = 1e-6f,
                                                  .rope_base = base,
                                                  .pos0 = pos0,
                                                  .out = dout,
                                                  .out_stride = width,
                                                  .cache = dcache,
                                                  .cache_pos0 = 10};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_draft_heads(&a, nullptr)));
    float *got = host_alloc(tokens * width * sizeof(float));
    uint16_t *cache = host_alloc((tokens + 10) * width * sizeof(uint16_t));
    from_device(got, dout, tokens * width * sizeof(float));
    from_device(cache, dcache, (tokens + 10) * width * sizeof(uint16_t));
    double *want = host_alloc(width * sizeof(double));
    struct errors e = {"heads", 0};
    struct errors ec = {"heads cache", 0};
    for (uint32_t t = 0; t < tokens; t++) {
        reference_heads(x + t * stride, heads, norm ? w : nullptr, 1e-6f, base, pos0 + t, want);
        for (size_t i = 0; i < width; i++) {
            const double scale = norm ? 4.0 : 6.0; /* the size of the values */
            near(&e, i, got[t * width + i], want[i], scale,
                 4e-6 + 1e-7 * (double)pos0); /* a float angle loses ~pos * 2^-24 rad */
            near(&ec, i, (float)from_half(cache[(10 + t) * width + i]), want[i], scale, 1e-3);
        }
    }
    free(want);
    free(cache);
    free(got);
    release(dcache);
    release(dout);
    release(dw);
    release(dx);
    free(w);
    free(x);
}

RF_TEST(heads_norm_and_rotate_like_the_reference)
{
    require_gpu();
    check_heads(true, 1e6f, 0);
    check_heads(true, 1e6f, 3000);
    check_heads(false, 0.0f, 7);
    check_heads(true, 0.0f, 7);
    float *f = to_device(nullptr, 4096);
    struct rf_inkling_draft_heads_args a = {.x = f, .heads = 1, .tokens = 1};
    RF_CHECK(rf_inkling_draft_heads(&a, nullptr) == hipErrorInvalidValue); /* no output */
    a.out = f;
    a.tokens = 9;
    RF_CHECK(rf_inkling_draft_heads(&a, nullptr) == hipErrorInvalidValue);
    release(f);
}

/* --- attention ---------------------------------------------------------------------------- */

/* Keys lo .. hi - 1, with partials for up to `fit` keys (at least hi - lo). */
static void check_attention_sized(uint32_t lo, uint32_t hi, uint32_t tokens, uint32_t fit)
{
    const uint32_t heads = 6;
    const uint32_t heads_kv = 2;
    const size_t q_width = (size_t)heads * RF_INKLING_DRAFT_HEAD;
    const size_t kv_width = (size_t)heads_kv * RF_INKLING_DRAFT_HEAD;
    float *q = random_host(tokens * q_width, 1, 1.0f);
    uint16_t *k = host_alloc(hi * kv_width * sizeof(uint16_t));
    uint16_t *v = host_alloc(hi * kv_width * sizeof(uint16_t));
    uint64_t state = 5;
    for (size_t i = 0; i < hi * kv_width; i++) {
        const _Float16 a = (_Float16)uniform(&state, 1.0f);
        const _Float16 b = (_Float16)uniform(&state, 2.0f);
        memcpy(&k[i], &a, 2);
        memcpy(&v[i], &b, 2);
    }
    float *dq = to_device(q, tokens * q_width * sizeof(float));
    uint16_t *dk = to_device(k, hi * kv_width * sizeof(uint16_t));
    uint16_t *dv = to_device(v, hi * kv_width * sizeof(uint16_t));
    float *dout = to_device(nullptr, tokens * q_width * sizeof(float));
    const size_t n_partials = rf_inkling_draft_attention_partials(heads, tokens, fit);
    float *partials = to_device(nullptr, n_partials * sizeof(float));
    const float scale = 0.3f;
    const struct rf_inkling_draft_attention_args a = {.q = dq,
                                                      .q_stride = q_width,
                                                      .k_cache = dk,
                                                      .v_cache = dv,
                                                      .key_lo = lo,
                                                      .key_hi = hi,
                                                      .heads = heads,
                                                      .heads_kv = heads_kv,
                                                      .scale = scale,
                                                      .out = dout,
                                                      .out_stride = q_width,
                                                      .tokens = tokens,
                                                      .partials = partials,
                                                      .partial_floats = n_partials};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_draft_attention(&a, nullptr)));
    float *got = host_alloc(tokens * q_width * sizeof(float));
    from_device(got, dout, tokens * q_width * sizeof(float));
    double *s = host_alloc(hi * sizeof(double));
    struct errors e = {"attention", 0};
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t h = 0; h < heads; h++) {
            const uint32_t g = h / (heads / heads_kv);
            double max = -(double)INFINITY;
            for (uint32_t j = lo; j < hi; j++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < RF_INKLING_DRAFT_HEAD; d++) {
                    dot += (double)q[t * q_width + (size_t)h * RF_INKLING_DRAFT_HEAD + d] *
                           from_half(k[j * kv_width + (size_t)g * RF_INKLING_DRAFT_HEAD + d]);
                }
                s[j] = dot * (double)scale;
                max = fmax(max, s[j]);
            }
            double sum = 0.0;
            for (uint32_t j = lo; j < hi; j++) {
                s[j] = exp(s[j] - max);
                sum += s[j];
            }
            for (uint32_t d = 0; d < RF_INKLING_DRAFT_HEAD; d++) {
                double o = 0.0;
                for (uint32_t j = lo; j < hi; j++) {
                    o += s[j] * from_half(v[j * kv_width + (size_t)g * RF_INKLING_DRAFT_HEAD + d]);
                }
                near(&e, d, got[t * q_width + (size_t)h * RF_INKLING_DRAFT_HEAD + d], o / sum, 2.0,
                     2e-5);
            }
        }
    }
    free(s);
    free(got);
    release(partials);
    release(dout);
    release(dv);
    release(dk);
    release(dq);
    free(v);
    free(k);
    free(q);
}

static void check_attention(uint32_t lo, uint32_t hi, uint32_t tokens)
{
    check_attention_sized(lo, hi, tokens, hi - lo);
}

RF_TEST(attention_matches_reference)
{
    require_gpu();
    /* 3 queries a KV head per token: 3, 6, 9 (as 12) and 24 */
    check_attention(0, 1, 3);
    check_attention(0, 100, 1);
    check_attention(0, 256, 2);   /* exactly one chunk, no split */
    check_attention(30, 2049, 8); /* 8 splits, the last partly used */
    check_attention(0, 5000, 3);  /* 20 splits */
    check_attention(7, 20000, 8); /* 27 splits of 3 chunks, the last partly used */
    check_attention(100, 2148, 1);
    check_attention(5, 70000, 8); /* 31 splits of 9 chunks */
    /* partials for a 131072-token context and a block (31 splits of 17 chunks), which fewer
     * keys split further: 32 splits of 1 chunk, and of 5 */
    check_attention_sized(0, 8192, 8, 131080);
    check_attention_sized(0, 40000, 8, 131080);
    float *f = to_device(nullptr, 4096);
    uint16_t *halves = to_device(nullptr, 4096);
    struct rf_inkling_draft_attention_args a = {.q = f,
                                                .k_cache = halves,
                                                .v_cache = halves,
                                                .key_lo = 3,
                                                .key_hi = 3,
                                                .heads = 4,
                                                .heads_kv = 2,
                                                .out = f,
                                                .tokens = 1};
    RF_CHECK(rf_inkling_draft_attention(&a, nullptr) == hipErrorInvalidValue); /* no keys */
    a.key_hi = 4;
    a.heads_kv = 3;
    RF_CHECK(rf_inkling_draft_attention(&a, nullptr) == hipErrorInvalidValue);
    a.heads_kv = 2;
    a.key_hi = 3 + RF_INKLING_DRAFT_SPLIT + 1; /* two splits and no partials */
    RF_CHECK(rf_inkling_draft_attention(&a, nullptr) == hipErrorInvalidValue);
    a.partials = f;
    a.partial_floats = rf_inkling_draft_attention_partials(4, 1, RF_INKLING_DRAFT_SPLIT + 1) - 1;
    RF_CHECK(rf_inkling_draft_attention(&a, nullptr) == hipErrorInvalidValue);
    a.partial_floats = rf_inkling_draft_attention_partials(4, 1, RF_INKLING_DRAFT_SPLIT + 1);
    RF_CHECK(RF_HIP_CHECK(rf_inkling_draft_attention(&a, nullptr)));
    a.key_hi = 4;
    a.heads = 8;
    a.tokens = RF_INKLING_DRAFT_MAX_QUERIES / 4 + 1; /* 4 queries a KV head per token */
    RF_CHECK(rf_inkling_draft_attention(&a, nullptr) == hipErrorInvalidValue);
    release(halves);
    release(f);
}

/* --- elementwise -------------------------------------------------------------------------- */

/*
 * Partials for a context fit every shorter one, though fewer keys can make more slices (a reply
 * failed at token 39681 of a 131072-token context: 32 slices, and partials for the context's
 * 31). Every count of chunks, whole and one key over: each is launched.
 */
RF_TEST(attention_partials_fit_every_shorter_context)
{
    require_gpu();
    enum {
        HEADS = 6,
        HEADS_KV = 2,
        TOKENS = 8,
        KEYS = 131072 + TOKENS
    };
    const size_t q_floats = (size_t)TOKENS * HEADS * RF_INKLING_DRAFT_HEAD;
    const size_t cache = (size_t)KEYS * HEADS_KV * RF_INKLING_DRAFT_HEAD * sizeof(uint16_t);
    float *q = to_device(nullptr, q_floats * sizeof(float));
    float *out = to_device(nullptr, q_floats * sizeof(float));
    uint16_t *kv = to_device(nullptr, cache);
    RF_CHECK(RF_HIP_CHECK(hipMemset(q, 0, q_floats * sizeof(float))));
    RF_CHECK(RF_HIP_CHECK(hipMemset(kv, 0, cache)));
    const size_t n_partials = rf_inkling_draft_attention_partials(HEADS, TOKENS, KEYS);
    float *partials = to_device(nullptr, n_partials * sizeof(float));
    struct rf_inkling_draft_attention_args a = {.q = q,
                                                .q_stride = (size_t)HEADS * RF_INKLING_DRAFT_HEAD,
                                                .k_cache = kv,
                                                .v_cache = kv,
                                                .heads = HEADS,
                                                .heads_kv = HEADS_KV,
                                                .scale = 1.0f,
                                                .out = out,
                                                .out_stride = (size_t)HEADS * RF_INKLING_DRAFT_HEAD,
                                                .tokens = TOKENS,
                                                .partials = partials,
                                                .partial_floats = n_partials};
    uint32_t refused = 0;
    uint32_t larger = 0; /* counts of keys whose partials are more than the context's */
    for (uint32_t keys = RF_INKLING_DRAFT_SPLIT; keys <= KEYS; keys += RF_INKLING_DRAFT_SPLIT) {
        for (uint32_t over = 0; over < 2 && keys + over <= KEYS; over++) {
            a.key_hi = keys + over;
            refused += rf_inkling_draft_attention(&a, nullptr) == hipSuccess ? 0 : 1;
            larger += rf_inkling_draft_attention_partials(HEADS, TOKENS, a.key_hi) > n_partials;
        }
    }
    RF_CHECK_UINT_EQ(refused, 0);
    RF_CHECK_UINT_EQ(larger, 0);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    release(partials);
    release(kv);
    release(out);
    release(q);
}

RF_TEST(silu_mul_and_feature_mix_match_reference)
{
    require_gpu();
    const uint32_t n = 1000;
    float *g = random_host(n, 1, 8.0f);
    float *u = random_host(n, 2, 2.0f);
    float *dg = to_device(g, n * sizeof(float));
    float *du = to_device(u, n * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_silu_mul(dg, du, n, dg, nullptr)));
    float *got = host_alloc((size_t)n * 4 * 3 * sizeof(float));
    from_device(got, dg, n * sizeof(float));
    struct errors e = {"silu_mul", 0};
    for (uint32_t i = 0; i < n; i++) {
        const double want = (double)g[i] / (1.0 + exp(-(double)g[i])) * (double)u[i];
        near(&e, i, got[i], want, fabs(want) + 1e-30, 1e-6);
    }
    const uint32_t tokens = 3;
    const uint32_t count = 4;
    float *x = random_host((size_t)tokens * count * n, 3, 5.0f);
    const float mix[4] = {0.5f, -1.25f, 2.0f, 0.125f};
    float *dx = to_device(x, (size_t)tokens * count * n * sizeof(float));
    float *dout = to_device(nullptr, (size_t)tokens * n * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_inkling_feature_mix(dx, count, mix, n, tokens, dout, nullptr)));
    from_device(got, dout, (size_t)tokens * n * sizeof(float));
    struct errors m = {"feature_mix", 0};
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t i = 0; i < n; i++) {
            double want = 0.0;
            double scale = 0.0;
            for (uint32_t c = 0; c < count; c++) {
                want += (double)mix[c] * (double)x[((size_t)t * count + c) * n + i];
                scale += fabs((double)mix[c] * (double)x[((size_t)t * count + c) * n + i]);
            }
            near(&m, i, got[t * n + i], want, scale, 1e-6);
        }
    }
    RF_CHECK(rf_inkling_feature_mix(dx, 9, mix, n, 1, dout, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_silu_mul(dg, nullptr, n, dg, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_silu_mul(nullptr, nullptr, 0, nullptr, nullptr) == hipSuccess);
    release(dout);
    release(dx);
    release(du);
    release(dg);
    free(x);
    free(got);
    free(u);
    free(g);
}

/* --- Markov head -------------------------------------------------------------------------- */

static uint16_t *random_bf16(size_t n, uint64_t seed, float scale)
{
    uint16_t *w = host_alloc(n * sizeof *w);
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        w[i] = to_bf16(uniform(&state, scale));
    }
    return w;
}

/* The joint projection's input: [state, w1 row, hidden, f_rnn] (RF_INKLING_DRAFT_RANK,
 * RF_INKLING_DRAFT_RANK, n, n). */
static void markov_input(double *x, const float *state, const uint16_t *w1_row, const float *hidden,
                         const float *f_rnn, uint32_t n)
{
    for (uint32_t i = 0; i < RF_INKLING_DRAFT_RANK; i++) {
        x[i] = (double)state[i];
        x[RF_INKLING_DRAFT_RANK + i] = from_bf16(w1_row[i]);
    }
    for (uint32_t i = 0; i < n; i++) {
        x[2 * RF_INKLING_DRAFT_RANK + i] = (double)hidden[i];
        x[2 * RF_INKLING_DRAFT_RANK + n + i] = (double)f_rnn[i];
    }
}

RF_TEST(markov_step_matches_reference)
{
    require_gpu();
    enum : uint32_t {
        R = RF_INKLING_DRAFT_RANK,
        N = 512,
        VOCAB = 300,
        WIDTH = 2 * R + 2 * N
    };
    uint16_t *w1 = random_bf16((size_t)VOCAB * R, 1, 1.0f);
    uint16_t *joint = random_bf16((size_t)3 * R * WIDTH, 2, 0.05f);
    float *bias = random_host((size_t)3 * R, 3, 0.5f);
    float *state = random_host(R, 4, 1.0f);
    float *hidden = random_host(N, 5, 2.0f);
    float *f_rnn = random_host(N, 6, 2.0f);
    const int32_t prev[2] = {123, 5000}; /* the second is clamped to VOCAB - 1 */
    uint16_t *dw1 = to_device(w1, (size_t)VOCAB * R * 2);
    uint16_t *djoint = to_device(joint, (size_t)3 * R * WIDTH * 2);
    float *dbias = to_device(bias, (size_t)3 * R * sizeof(float));
    float *dstate = to_device(state, R * sizeof(float));
    float *dhidden = to_device(hidden, N * sizeof(float));
    float *df_rnn = to_device(f_rnn, N * sizeof(float));
    int32_t *dprev = to_device(prev, sizeof prev);
    float *dout = to_device(nullptr, R * sizeof(float));
    float *dmarkov = to_device(nullptr, R * sizeof(float));
    float *got_state = host_alloc(R * sizeof(float));
    float *got_markov = host_alloc(R * sizeof(float));
    double *x = host_alloc(WIDTH * sizeof(double));
    for (int c = 0; c < 2; c++) {
        const struct rf_inkling_markov_step_args a = {.w1 = dw1,
                                                      .vocab = VOCAB,
                                                      .prev = dprev + c,
                                                      .state_in = dstate,
                                                      .hidden = dhidden,
                                                      .f_rnn = df_rnn,
                                                      .n = N,
                                                      .joint = djoint,
                                                      .joint_bias = dbias,
                                                      .state_out = dout,
                                                      .markov = dmarkov};
        RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_step(&a, nullptr)));
        from_device(got_state, dout, R * sizeof(float));
        from_device(got_markov, dmarkov, R * sizeof(float));
        const int32_t p = prev[c] < (int32_t)VOCAB ? prev[c] : (int32_t)VOCAB - 1;
        markov_input(x, state, w1 + (size_t)p * R, hidden, f_rnn, N);
        struct errors es = {"markov state", 0};
        struct errors em = {"markov", 0};
        for (uint32_t r = 0; r < R; r++) {
            double j[3];
            double scale = 0.0;
            for (int part = 0; part < 3; part++) {
                const uint16_t *row = joint + ((size_t)part * R + r) * WIDTH;
                j[part] = (double)bias[(size_t)part * R + r];
                for (uint32_t i = 0; i < WIDTH; i++) {
                    j[part] += x[i] * from_bf16(row[i]);
                    scale += fabs(x[i] * from_bf16(row[i]));
                }
            }
            const double gate = 1.0 / (1.0 + exp(-j[0]));
            const double cand = tanh(j[1]);
            near(&es, r, got_state[r], cand + gate * ((double)state[r] - cand), 1.0 + scale, 2e-6);
            near(&em, r, got_markov[r], tanh(j[2]), 1.0 + scale, 2e-6);
        }
    }
    struct rf_inkling_markov_step_args bad = {.w1 = dw1,
                                              .vocab = VOCAB,
                                              .prev = dprev,
                                              .state_in = dstate,
                                              .hidden = dhidden,
                                              .f_rnn = df_rnn,
                                              .n = N,
                                              .joint = djoint,
                                              .joint_bias = dbias,
                                              .state_out = dstate,
                                              .markov = dmarkov};
    RF_CHECK(rf_inkling_markov_step(&bad, nullptr) == hipErrorInvalidValue); /* in place */
    void *device[] = {dw1, djoint, dbias, dstate, dhidden, df_rnn, dprev, dout, dmarkov};
    for (size_t i = 0; i < sizeof device / sizeof device[0]; i++) {
        release(device[i]);
    }
    free(x);
    free(got_markov);
    free(got_state);
    free(f_rnn);
    free(hidden);
    free(state);
    free(bias);
    free(joint);
    free(w1);
}

/* rf_inkling_markov_w2_quantize on the host: ggml's quantize_row_q8_0 per 32 values. */
static void host_quantize_w2(const uint16_t *w2, size_t blocks, int8_t *q, uint16_t *d)
{
    for (size_t b = 0; b < blocks; b++) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; i++) {
            amax = fmaxf(amax, fabsf((float)from_bf16(w2[b * 32 + i])));
        }
        const float scale = amax / 127.0f;
        const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
        for (size_t i = 0; i < 32; i++) {
            const float r = roundf((float)from_bf16(w2[b * 32 + i]) * inv);
            q[b * 32 + i] = (int8_t)r;
        }
        const _Float16 h = (_Float16)scale;
        memcpy(&d[b], &h, sizeof h);
    }
}

/* One pick against a double reference: the argmax (lowest on ties) and its probability. */
struct pick_case {
    uint32_t rows;
    float softcap;
    bool tie;       /* rows 100 and rows - 2 identical and far above the rest */
    bool quantized; /* w2 as rf_inkling_markov_w2_quantize gives it */
};

/* w: rows x RF_INKLING_DRAFT_RANK, the weights the pick should see */
static void reference_pick(const double *w, const float *bias, const float *markov,
                           const float *base, uint32_t rows, float softcap, uint32_t *best,
                           double *p, double *second_gap)
{
    double *l = host_alloc(rows * sizeof *l);
    double max = -(double)INFINITY;
    for (uint32_t r = 0; r < rows; r++) {
        double s = 0.0;
        for (uint32_t i = 0; i < RF_INKLING_DRAFT_RANK; i++) {
            s += w[(size_t)r * RF_INKLING_DRAFT_RANK + i] * (double)markov[i];
        }
        l[r] = s + (double)bias[r] + (double)base[r];
        if (softcap > 0.0f) {
            l[r] = (double)softcap * tanh(l[r] / (double)softcap);
        }
        if (l[r] > max) {
            max = l[r];
            *best = r;
        }
    }
    double sum = 0.0;
    double second = -(double)INFINITY;
    for (uint32_t r = 0; r < rows; r++) {
        sum += exp(l[r] - max);
        if (r != *best && l[r] > second) {
            second = l[r];
        }
    }
    *p = 1.0 / sum;
    *second_gap = max - second;
    free(l);
}

/* A pick's device buffers, for release. */
struct pick_device {
    uint16_t *w2;
    int8_t *q;
    uint16_t *d;
    float *floats[5]; /* bias, markov, base, partials, p */
    int32_t *ints;
};

/* The weights a pick sees, on the host (BF16 or its Q8_0, dequantized), and on the device in
 * a's w2 or w2_q and w2_d. */
static double *pick_weights(const uint16_t *w2, uint32_t rows, bool quantized,
                            struct pick_device *dev, struct rf_inkling_markov_pick_args *a)
{
    const size_t values = (size_t)rows * RF_INKLING_DRAFT_RANK;
    double *w = host_alloc(values * sizeof *w);
    if (!quantized) {
        for (size_t i = 0; i < values; i++) {
            w[i] = from_bf16(w2[i]);
        }
        dev->w2 = to_device(w2, values * sizeof *w2);
        a->w2 = dev->w2;
        return w;
    }
    int8_t *q = host_alloc(values);
    uint16_t *d = host_alloc(values / 32 * sizeof *d);
    host_quantize_w2(w2, values / 32, q, d);
    for (size_t i = 0; i < values; i++) {
        w[i] = from_half(d[i / 32]) * q[i];
    }
    dev->q = to_device(q, values);
    dev->d = to_device(d, values / 32 * sizeof *d);
    a->w2_q = dev->q;
    a->w2_d = dev->d;
    free(d);
    free(q);
    return w;
}

static void check_pick(struct pick_case c)
{
    const uint32_t rows = c.rows;
    uint16_t *w2 = random_bf16((size_t)rows * RF_INKLING_DRAFT_RANK, 1, 0.1f);
    float *bias = random_host(rows, 2, 1.0f);
    float *markov = random_host(RF_INKLING_DRAFT_RANK, 3, 1.0f);
    float *base = random_host(rows, 4, 20.0f);
    if (c.tie) {
        const uint32_t twin = rows - 2;
        memcpy(w2 + (size_t)twin * RF_INKLING_DRAFT_RANK, w2 + (size_t)100 * RF_INKLING_DRAFT_RANK,
               RF_INKLING_DRAFT_RANK * sizeof *w2);
        bias[twin] = bias[100];
        base[100] = 60.0f;
        base[twin] = 60.0f;
    }
    struct pick_device dev = {0};
    struct rf_inkling_markov_pick_args a = {
        .rows = rows, .softcap = c.softcap, .step = 3, .p_min = 0.0f};
    double *w = pick_weights(w2, rows, c.quantized, &dev, &a);
    uint32_t want = 0;
    double want_p = 0.0;
    double gap = 0.0;
    reference_pick(w, bias, markov, base, rows, c.softcap, &want, &want_p, &gap);
    const int32_t start[2] = {-7, 0}; /* pick, stop */
    dev.floats[0] = to_device(bias, rows * sizeof(float));
    dev.floats[1] = to_device(markov, RF_INKLING_DRAFT_RANK * sizeof(float));
    dev.floats[2] = to_device(base, rows * sizeof(float));
    dev.floats[3] = to_device(nullptr, rf_inkling_markov_pick_partials(rows) * sizeof(float));
    dev.floats[4] = to_device(nullptr, sizeof(float));
    dev.ints = to_device(start, sizeof start);
    a.bias = dev.floats[0];
    a.markov = dev.floats[1];
    a.base = dev.floats[2];
    a.partials = dev.floats[3];
    a.p = dev.floats[4];
    a.pick = dev.ints;
    a.stop = dev.ints + 1;
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&a, nullptr)));
    int32_t got[2];
    from_device(got, dev.ints, sizeof got);
    float got_p = 0.0f;
    from_device(&got_p, a.p, sizeof got_p);
    if (c.tie) {
        RF_CHECK_INT_EQ(got[0], 100);
    } else if (gap > 1e-4) {
        RF_CHECK_INT_EQ(got[0], (int32_t)want);
    }
    RF_CHECK(fabs((double)got_p - want_p) <= 1e-5 * want_p + 1e-7);
    RF_CHECK_INT_EQ(got[1], 0); /* p_min 0 never stops */
    /* logits_out (in-place over base) writes every row's exact softcapped logit */
    if (!c.tie && rows <= 2000) {
        float *got_logits = host_alloc(rows * sizeof *got_logits);
        a.logits_out = dev.floats[2]; /* alias base in place */
        RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&a, nullptr)));
        from_device(got_logits, dev.floats[2], rows * sizeof *got_logits);
        for (uint32_t r = 0; r < rows; r++) {
            double dot = 0.0;
            for (uint32_t j = 0; j < RF_INKLING_DRAFT_RANK; j++) {
                dot += w[(size_t)r * RF_INKLING_DRAFT_RANK + j] * (double)markov[j];
            }
            double want_l = dot + (double)bias[r] + (double)base[r];
            if (c.softcap > 0.0f) {
                want_l = (double)c.softcap * tanh(want_l / (double)c.softcap);
            }
            RF_CHECK(fabs((double)got_logits[r] - want_l) <= 1e-4 * fabs(want_l) + 1e-4);
        }
        /* restore base for the stop checks below */
        RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(dev.floats[2], base, rows * sizeof(float), hipMemcpyHostToDevice)));
        a.logits_out = nullptr;
        free(got_logits);
    }
    /* p_min above p stops at this step; a set stop leaves the pick alone */
    a.p_min = 1.0f;
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&a, nullptr)));
    from_device(got, dev.ints, sizeof got);
    RF_CHECK_INT_EQ(got[1], 3);
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(dev.ints, start, sizeof(int32_t), hipMemcpyHostToDevice)));
    a.step = 4;
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&a, nullptr)));
    from_device(got, dev.ints, sizeof got);
    RF_CHECK_INT_EQ(got[0], -7);
    RF_CHECK_INT_EQ(got[1], 3);
    release(dev.w2);
    release(dev.q);
    release(dev.d);
    for (size_t i = 0; i < sizeof dev.floats / sizeof dev.floats[0]; i++) {
        release(dev.floats[i]);
    }
    release(dev.ints);
    free(w);
    free(base);
    free(markov);
    free(bias);
    free(w2);
}

RF_TEST(markov_pick_matches_reference)
{
    require_gpu();
    for (int quantized = 0; quantized <= 1; quantized++) {
        const bool q = quantized != 0;
        check_pick((struct pick_case){.rows = 1001, .softcap = 30.0f, .quantized = q});
        check_pick((struct pick_case){.rows = 1001, .softcap = 0.0f, .quantized = q});
        /* more workgroups than the final kernel has threads */
        check_pick((struct pick_case){.rows = 70001, .softcap = 30.0f, .quantized = q});
        check_pick(
            (struct pick_case){.rows = 70001, .softcap = 30.0f, .tie = true, .quantized = q});
    }
}

/* rf_inkling_markov_w2_quantize gives ggml's Q8_0 bits, an all-zero block included. */
RF_TEST(markov_w2_quantize_matches_ggml)
{
    require_gpu();
    const uint32_t rows = 1001;
    const size_t values = (size_t)rows * RF_INKLING_DRAFT_RANK;
    uint16_t *w2 = random_bf16(values, 9, 0.1f);
    memset(w2 + 64, 0, 32 * sizeof *w2);
    w2[5 * 32 + 7] = to_bf16(-3.0f); /* a block whose largest is negative */
    int8_t *want_q = host_alloc(values);
    uint16_t *want_d = host_alloc(values / 32 * sizeof *want_d);
    host_quantize_w2(w2, values / 32, want_q, want_d);
    uint16_t *dw2 = to_device(w2, values * sizeof *w2);
    int8_t *dq = to_device(nullptr, values);
    uint16_t *dd = to_device(nullptr, values / 32 * sizeof *dd);
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_w2_quantize(dw2, rows, dq, dd, nullptr)));
    int8_t *got_q = host_alloc(values);
    uint16_t *got_d = host_alloc(values / 32 * sizeof *got_d);
    from_device(got_q, dq, values);
    from_device(got_d, dd, values / 32 * sizeof *got_d);
    RF_CHECK(memcmp(got_q, want_q, values) == 0);
    RF_CHECK(memcmp(got_d, want_d, values / 32 * sizeof *got_d) == 0);
    RF_CHECK_INT_EQ(want_q[5 * 32 + 7], -127);
    RF_CHECK(rf_inkling_markov_w2_quantize(dw2, 0, dq, dd, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_inkling_markov_w2_quantize(nullptr, rows, dq, dd, nullptr) == hipErrorInvalidValue);
    release(dd);
    release(dq);
    release(dw2);
    free(got_d);
    free(got_q);
    free(want_d);
    free(want_q);
    free(w2);
}

RF_TEST(markov_pick_refuses_bad_arguments)
{
    require_gpu();
    uint16_t *dw2 = to_device(nullptr, (size_t)64 * RF_INKLING_DRAFT_RANK * 2);
    float *dfloats = to_device(nullptr, 1024 * sizeof(float));
    int32_t *dints = to_device(nullptr, 4 * sizeof(int32_t));
    const struct rf_inkling_markov_pick_args good = {.w2 = dw2,
                                                     .bias = dfloats,
                                                     .markov = dfloats,
                                                     .base = dfloats,
                                                     .rows = 64,
                                                     .partials = dfloats,
                                                     .pick = dints,
                                                     .p = dfloats,
                                                     .stop = dints + 1,
                                                     .step = 1};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&good, nullptr)));
    struct rf_inkling_markov_pick_args a = good;
    a.w2 = dw2 + 1;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    /* quantized: both parts, the quants 16-byte aligned */
    a = good;
    a.w2 = nullptr;
    a.w2_q = (const int8_t *)dw2;
    a.w2_d = dw2;
    RF_CHECK(RF_HIP_CHECK(rf_inkling_markov_pick(&a, nullptr)));
    a.w2_q = (const int8_t *)dw2 + 8;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    a.w2_q = (const int8_t *)dw2;
    a.w2_d = nullptr;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    a.w2_d = dw2;
    a.w2_q = nullptr;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.rows = 0;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.step = 0;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.partials = nullptr;
    RF_CHECK(rf_inkling_markov_pick(&a, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_inkling_markov_pick(nullptr, nullptr) == hipErrorInvalidValue);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    release(dints);
    release(dfloats);
    release(dw2);
}

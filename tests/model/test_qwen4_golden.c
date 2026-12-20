/*
 * Model and GPU tiers: the Qwen4 forward pass (rf_qwen4_forward) against a golden dump of
 * llama.cpp master's CPU backend. The dump's tokens go in one at a time; every traced tensor is
 * compared with llama.cpp's of the same name, layer and occurrence, for that token, and each
 * step's greedy token must be llama.cpp's.
 *
 * Teacher-forced runs (each traced tensor replaced by llama.cpp's, so that every op is checked
 * on llama.cpp's inputs) with llama.cpp's input rounding, a token at a time and each step as one
 * batch; free-running with the rounding and in f32, as rifosh runs by default. Then batches
 * against single tokens: the same bits.
 *
 * Needs RIFOSH_QWEN4, RIFOSH_QWEN4_GOLDEN_DIR and a GPU. Labels: model, gpu.
 *
 * Built again with QWEN4_QSA as test_qwen4_qsa, on RIFOSH_QWEN4_QSA_GOLDEN_DIR: a prompt long
 * enough for QSA to leave blocks out (2631 tokens, notes/2026-12-05-qwen4.md), free-running in
 * batches with llama.cpp's rounding, the picks and attention compared from position 2040 on.
 *
 * Built again with QWEN4_MTP as test_qwen4_mtp, on RIFOSH_QWEN4_MTP_GOLDEN_DIR (tools/golden.sh
 * --mtp) and with RIFOSH_QWEN4_MTP: the drafter's catch-up on the prompt and its draft steps,
 * teacher-forced (llama.cpp's residuals as its inputs too) and free-running; its drafts must be
 * llama.cpp's.
 * RIFOSH_TRACE_VERBOSE=1 prints every comparison.
 */

#include "golden.h"
#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#ifdef QWEN4_QSA
#include "rf_kernels.h"
#include "rf_qwen4_ops.h"
#endif
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    MAX_NAMES = 64
};

struct name_stats {
    char name[40]; /* name, and #nth when nth > 0 */
    size_t compared;
    size_t missing;
    double worst;
    char where[64];
    size_t mismatches; /* ffn_moe_topk: tokens; indexer_top_k: picks */
    size_t wanted;     /* indexer_top_k: llama.cpp's picks */
};

struct run {
    const struct golden *g;
    int step;
    size_t step_pos; /* the step's first position */
    size_t from;     /* compare only tokens at this position or later */
    size_t token;    /* the batch's first token in the step */
    size_t batch;    /* and its tokens */
    bool force;
    float *host;
    struct name_stats names[MAX_NAMES];
    size_t n_names;
};

static struct name_stats *stats_for(struct run *r, const char *name, int nth)
{
    char key[40];
    if (nth > 0) {
        (void)snprintf(key, sizeof key, "%s#%d", name, nth);
    } else {
        (void)snprintf(key, sizeof key, "%s", name);
    }
    for (size_t i = 0; i < r->n_names; i++) {
        if (strcmp(r->names[i].name, key) == 0) {
            return &r->names[i];
        }
    }
    if (r->n_names == MAX_NAMES) {
        return nullptr;
    }
    struct name_stats *s = &r->names[r->n_names++];
    *s = (struct name_stats){0};
    (void)snprintf(s->name, sizeof s->name, "%s", key);
    return s;
}

/* QSA's picks (data: a flag a block, count / batch a token) against llama.cpp's top blocks
 * (t: 512 ids a token): llama.cpp's that ours lack go to mismatches; worst is the largest
 * share of a token's. */
static void compare_picks(struct run *r, struct name_stats *s, const struct rf_tensor *t,
                          const void *data, size_t count)
{
    const size_t stride = count / r->batch;
    const size_t step_tokens = r->g->input_tokens[r->step];
    const size_t top = t->count / step_tokens;
    uint8_t *flags = (uint8_t *)r->host;
    if (t->count % step_tokens != 0 ||
        !RF_HIP_CHECK(hipMemcpy(flags, data, count, hipMemcpyDeviceToHost))) {
        return;
    }
    for (size_t b = 0; b < r->batch; b++) {
        const size_t token = r->token + b;
        const size_t n_vis = (r->step_pos + token + 1) / 4;
        if (r->step_pos + token < r->from) {
            continue;
        }
        const int32_t *ids = (const int32_t *)t->data + token * top;
        const size_t want = n_vis < top ? n_vis : top;
        size_t matched = 0;
        for (size_t i = 0; i < top; i++) {
            const size_t id = (size_t)ids[i];
            matched += ids[i] >= 0 && id < n_vis && flags[b * stride + id] != 0;
        }
        s->compared++;
        s->wanted += want;
        s->mismatches += want - matched;
        const double share = (double)(want - matched) / (double)want;
        if (share > s->worst) {
            s->worst = share;
            (void)snprintf(s->where, sizeof s->where, "step %d token %zu", r->step, token);
        }
    }
}

static void compare(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    struct run *r = ctx;
    if (r->step_pos + r->token + r->batch <= r->from) {
        return;
    }
    struct name_stats *s = stats_for(r, name, nth);
    if (s == nullptr) {
        return;
    }
    char full[96];
    if (layer >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, layer);
    } else {
        (void)snprintf(full, sizeof full, "%s", name);
    }
    const struct entry *e = golden_find_nth(r->g, r->step, full, nth);
    if (e == nullptr) {
        s->missing++;
        return;
    }
    struct rf_tensor t = {0};
    if (!golden_load(r->g, e, &t)) {
        return;
    }
    if (strcmp(name, "indexer_top_k") == 0) {
        compare_picks(r, s, &t, data, count);
        rf_tensor_free(&t);
        return;
    }
    const size_t step_tokens = r->g->input_tokens[r->step];
    const size_t per_token = count / r->batch;
    const size_t columns = t.count / per_token;
    if (count % r->batch != 0 || t.count % per_token != 0 ||
        (columns != step_tokens && columns != 1)) {
        rf_test_fail(__FILE__, __LINE__, "%s#%d: golden has %zu values, not %zu a token", full, nth,
                     t.count, per_token);
        rf_tensor_free(&t);
        return;
    }
    /* llama.cpp kept only the step's last token of some: compare that one alone */
    size_t first = r->token;
    if (columns == 1) {
        if (r->token + r->batch != step_tokens) {
            rf_tensor_free(&t);
            return;
        }
        first = step_tokens - 1;
        data = (char *)data + (r->batch - 1) * per_token * sizeof(float);
        count = per_token;
    }
    const float *want = (const float *)t.data + (columns == 1 ? 0 : first) * per_token;
    if (!RF_HIP_CHECK(hipMemcpy(r->host, data, count * sizeof(float), hipMemcpyDeviceToHost))) {
        rf_tensor_free(&t);
        return;
    }
    s->compared++;
    if (r->force) {
        (void)RF_HIP_CHECK(hipMemcpy(data, want, count * sizeof(float), hipMemcpyHostToDevice));
    }
    if (strcmp(name, "ffn_moe_topk") == 0) {
        s->mismatches += memcmp(r->host, want, count * sizeof(int32_t)) != 0;
        rf_tensor_free(&t);
        return;
    }
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < count; i++) {
        const double d = (double)r->host[i] - (double)want[i];
        err2 += d * d;
        ref2 += (double)want[i] * (double)want[i];
    }
    const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
    if (!(rel <= s->worst)) {
        s->worst = rel;
        (void)snprintf(s->where, sizeof s->where, "step %d token %zu layer %d", r->step, r->token,
                       layer);
    }
    if (getenv("RIFOSH_TRACE_VERBOSE") != nullptr) {
        printf("    step %d token %zu %-24s layer %2d  rel err %.3g\n", r->step, r->token, s->name,
               layer, rel);
    }
    rf_tensor_free(&t);
}

static void print_stats(const char *title, const struct run *r)
{
    printf("  %s\n", title);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        if (strncmp(s->name, "ffn_moe_topk", 12) == 0) {
            printf("    %-26s %4zu compared, %zu with other experts\n", s->name, s->compared,
                   s->mismatches);
        } else if (strcmp(s->name, "indexer_top_k") == 0) {
            printf(
                "    %-26s %4zu tokens, %zu of llama.cpp's %zu picks not ours, at most %.3g of a "
                "token's (%s)\n",
                s->name, s->compared, s->mismatches, s->wanted, s->worst, s->where);
        } else {
            printf("    %-26s %4zu compared %3zu missing  worst rel err %.3g  (%s)\n", s->name,
                   s->compared, s->missing, s->worst, s->where);
        }
    }
}

static struct rf_qwen4_model *model(void)
{
    static struct rf_qwen4_model *m = nullptr;
    if (m != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_QWEN4 is not set (Qwen4-35B-A3B-Q4_K_M.gguf)");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256];
    if (!rf_qwen4_load(path, &m, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    return m;
}

#ifdef QWEN4_MTP
/* The model with its drafter (RIFOSH_QWEN4_MTP). */
static struct rf_qwen4_model *mtp_model(void)
{
    struct rf_qwen4_model *m = model();
    if (m == nullptr || m->mtp != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4_MTP");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_QWEN4_MTP is not set (mtp-Qwen4-35B-A3B-Q4_K_M.gguf)");
    }
    char error[256];
    if (!rf_qwen4_load_drafter(m, path, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    return m;
}
#endif

/* The step's last token: its greedy token must be llama.cpp's; returns max |logit - golden|.
 * logits: that token's. */
static double check_step(const struct golden *g, int step, int32_t next, const float *logits)
{
    if (!RF_CHECK(next == g->next_token[step])) {
        printf("    step %d: token %d, llama.cpp %lld\n", step, next, g->next_token[step]);
    }
    const struct entry *e = golden_find(g, step, "result_output");
    struct rf_tensor want = {0};
    double worst = 0.0;
    if (e != nullptr && golden_load(g, e, &want) && want.count >= RF_QWEN4_VOCAB) {
        const float *w = (const float *)want.data + want.count - RF_QWEN4_VOCAB;
        for (size_t i = 0; i < RF_QWEN4_VOCAB; i++) {
            const double d = fabs((double)logits[i] - (double)w[i]);
            worst = d > worst ? d : worst;
        }
    }
    rf_tensor_free(&want);
    return worst;
}

struct golden_run {
    bool rounding;
    bool traced;
    bool batched; /* each step's tokens as one batch */
};

/* Feeds the dump's steps; checks every step's greedy token. Returns the worst max |logit
 * difference| of the steps' last tokens (infinite if the pass failed). */
[[maybe_unused]] static double run_golden(const struct rf_qwen4_model *m, struct run *r,
                                          struct golden_run how)
{
    const struct golden *g = r->g;
    size_t total = 0;
    for (int step = 0; step < g->steps; step++) {
        total += g->input_tokens[step];
    }
    const struct rf_qwen4_forward_options o = {
        .max_context = (uint32_t)total,
        .llama_rounding = how.rounding,
        .trace = how.traced ? compare : nullptr,
        .trace_ctx = r,
    };
    struct rf_qwen4_forward *f = nullptr;
    float *logits = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *logits);
    if (logits == nullptr || !RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        free(logits);
        return (double)INFINITY;
    }
    double worst = 0.0;
    bool ok = true;
    size_t pos = 0;
    for (int step = 0; step < g->steps && ok; step++) {
        r->step = step;
        r->step_pos = pos;
        const size_t tokens = g->input_tokens[step];
        pos += tokens;
        for (size_t t = 0; t < tokens && ok;) {
            const size_t left = tokens - t;
            const size_t most = how.batched ? RF_QWEN4_BATCH_MAX : 1;
            const size_t batch = left < most ? left : most;
            r->token = t;
            r->batch = batch;
            const bool last = batch == left;
            int32_t next[RF_QWEN4_BATCH_MAX];
            ok = RF_CHECK(rf_qwen4_forward_batch(f, g->tokens[step] + t, (uint32_t)batch,
                                                 last ? logits : nullptr, last ? next : nullptr));
            if (ok && last) {
                const size_t at = batch - 1;
                const double d = check_step(g, step, next[at], logits + at * RF_QWEN4_VOCAB);
                worst = d > worst ? d : worst;
            }
            t += batch;
        }
    }
    free(logits);
    rf_qwen4_forward_free(f);
    return ok ? worst : (double)INFINITY;
}

static const struct golden *golden(void)
{
#ifdef QWEN4_QSA
    return require_golden_from("RIFOSH_QWEN4_QSA_GOLDEN_DIR",
                               "tools/golden.sh with llama.cpp master, Qwen4 and a long prompt");
#elifdef QWEN4_MTP
    return require_golden_from("RIFOSH_QWEN4_MTP_GOLDEN_DIR",
                               "tools/golden.sh with llama.cpp master, Qwen4 and --mtp");
#else
    return require_golden_from("RIFOSH_QWEN4_GOLDEN_DIR",
                               "tools/golden.sh with llama.cpp master and Qwen4");
#endif
}

/* The last token's logits (and argmax) after n prompt tokens, in batches of
 * RF_QWEN4_BATCH_MAX or in prefill passes, untraced, in f32. */
static bool prompt_logits(const struct rf_qwen4_model *m, const int32_t *tokens, size_t n,
                          bool prefill, float *logits, int32_t *next)
{
    const struct rf_qwen4_forward_options o = {.max_context = (uint32_t)n + 1};
    struct rf_qwen4_forward *f = nullptr;
    float *batch = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *batch);
    if (batch == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return false;
    }
    bool ok = RF_CHECK(rf_qwen4_forward_create(m, &o, &f));
    const size_t most = prefill ? RF_QWEN4_PREFILL_MAX : RF_QWEN4_BATCH_MAX;
    for (size_t at = 0; at < n && ok;) {
        const uint32_t k = (uint32_t)(n - at < most ? n - at : most);
        const bool last = at + k == n;
        int32_t picks[RF_QWEN4_BATCH_MAX] = {0};
        if (prefill) {
            ok = RF_CHECK(rf_qwen4_forward_prefill(f, tokens + at, k, last ? logits : nullptr,
                                                   last ? next : nullptr));
        } else {
            ok = RF_CHECK(rf_qwen4_forward_batch(f, tokens + at, k, last ? batch : nullptr,
                                                 last ? picks : nullptr));
            if (ok && last) {
                memcpy(logits, batch + (size_t)(k - 1) * RF_QWEN4_VOCAB,
                       RF_QWEN4_VOCAB * sizeof *logits);
                *next = picks[k - 1];
            }
        }
        at += k;
    }
    rf_qwen4_forward_free(f);
    free(batch);
    return ok;
}

/*
 * A prompt in prefill passes against batches of RF_QWEN4_BATCH_MAX: the last token's argmax
 * the same, its distribution within KL divergence `bound` (prefill's products take f16
 * weights and inputs, and sum in another order).
 */
[[maybe_unused]] static void check_prefill(const struct rf_qwen4_model *m, const int32_t *tokens,
                                           size_t n, double bound)
{
    float *want = calloc(RF_QWEN4_VOCAB, sizeof *want);
    float *got = calloc(RF_QWEN4_VOCAB, sizeof *got);
    int32_t want_next = -1;
    int32_t got_next = -2;
    if (want == nullptr || got == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
    } else if (prompt_logits(m, tokens, n, false, want, &want_next) &&
               prompt_logits(m, tokens, n, true, got, &got_next)) {
        double worst = 0.0;
        bool same = true;
        for (size_t i = 0; i < RF_QWEN4_VOCAB; i++) {
            uint32_t a = 0;
            uint32_t b = 0;
            memcpy(&a, &got[i], sizeof a);
            memcpy(&b, &want[i], sizeof b);
            same = same && a == b;
            const double d = fabs((double)got[i] - (double)want[i]);
            worst = d > worst ? d : worst;
        }
        const double kl = kl_divergence(want, got, RF_QWEN4_VOCAB);
        printf("  prefill of %zu tokens against batches: KL divergence %.3g, logits max "
               "|difference| %.3g%s, next %d / %d\n",
               n, kl, worst, same ? " (the same bits)" : "", got_next, want_next);
        RF_CHECK_INT_EQ(got_next, want_next);
        RF_CHECK(kl <= bound);
    }
    free(want);
    free(got);
}

#ifdef QWEN4_QSA

enum {
    QSA_FROM = 2040 /* QSA leaves blocks out from position 2048 on */
};

/* ---- QSA's ops on llama.cpp's own inputs (the dump's prompt step) */

/* Device copies and results of one layer's check; everything null-initialized. */
struct qsa_check {
    int layer;
    size_t tokens, blocks, stride; /* stride: llama.cpp's scores a token (its padded blocks) */
    uint16_t *raw16, *pooled16, *k16, *v16;
    float *pooled, *q_idx, *score, *q, *scores, *out;
    uint8_t *pick;
    uint32_t *visible; /* the positions each token sees, VISIBLE_STRIDE apart */
};

#define VISIBLE_STRIDE rf_qwen4_index_visible_stride(RF_QWEN4_INDEXER_TOP_K / RF_QWEN4_KPOOL)

/* The prompt step's `name`-layer tensor (occurrence nth), loaded; false if absent. */
static bool load_layer(const struct golden *g, const char *name, int layer, int nth,
                       struct rf_tensor *t)
{
    char full[64];
    (void)snprintf(full, sizeof full, "%s-%d", name, layer);
    const struct entry *e = golden_find_nth(g, 0, full, nth);
    if (!RF_CHECK(e != nullptr)) {
        printf("    no %s#%d in the dump\n", full, nth);
        return false;
    }
    return golden_load(g, e, t);
}

/* A device copy of the first `count` values of a host tensor (count 0: all). */
static void *upload(const struct rf_tensor *t, size_t count)
{
    const size_t n = count != 0 ? count : t->count;
    void *d = nullptr;
    if (n > t->count || !RF_HIP_CHECK(hipMalloc(&d, n * sizeof(float)))) {
        return nullptr;
    }
    (void)RF_HIP_CHECK(hipMemcpy(d, t->data, n * sizeof(float), hipMemcpyHostToDevice));
    return d;
}

/* Relative error of device values against host ones (n of them). */
static double rel_err(const float *device, const float *want, size_t n)
{
    float *got = calloc(n, sizeof *got);
    double err2 = 0.0;
    double ref2 = 0.0;
    if (got != nullptr &&
        RF_HIP_CHECK(hipMemcpy(got, device, n * sizeof *got, hipMemcpyDeviceToHost))) {
        for (size_t i = 0; i < n; i++) {
            const double d = (double)got[i] - (double)want[i];
            err2 += d * d;
            ref2 += (double)want[i] * (double)want[i];
        }
    }
    free(got);
    return sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
}

/* An IEEE binary16 value. */
static float half_to_float(uint16_t h)
{
    const unsigned bits = h;
    const unsigned exponent = (bits >> 10U) & 31U;
    const unsigned mantissa = bits & 1023U;
    float v = 0.0f;
    if (exponent == 0) {
        v = ldexpf((float)mantissa, -24);
    } else if (exponent == 31) {
        v = mantissa != 0 ? NAN : INFINITY;
    } else {
        v = ldexpf((float)(mantissa | 1024U), (int)exponent - 25);
    }
    return (bits & 0x8000U) != 0 ? -v : v;
}

/* Pooled keys from llama.cpp's raw keys: against its pooled keys, before and after the f16
 * cache. */
static void check_pooling(const struct rf_qwen4_model *m, const struct golden *g,
                          struct qsa_check *c)
{
    const struct rf_qwen4_layer *y = &m->layers[c->layer];
    const uint32_t dim = RF_QWEN4_INDEXER_DIM;
    struct rf_tensor raw = {0};
    struct rf_tensor fresh = {0};
    struct rf_tensor cached = {0};
    if (load_layer(g, "indexer_k_raw", c->layer, 0, &raw) &&
        load_layer(g, "indexer_pool_k_new", c->layer, 0, &fresh) &&
        load_layer(g, "indexer_k", c->layer, 0, &cached) &&
        RF_CHECK(raw.count == c->tokens * dim && fresh.count >= c->blocks * dim)) {
        float *raw32 = upload(&raw, 0);
        const uint32_t n = (uint32_t)(c->blocks * dim);
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->raw16, raw.count * sizeof(uint16_t)));
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->pooled, n * sizeof(float)));
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->pooled16, n * sizeof(uint16_t)));
        const struct rf_qwen4_norm_args norm = {.x = c->pooled,
                                                .x_token = dim,
                                                .weight = y->index_k_norm,
                                                .y = c->pooled,
                                                .y_token = dim,
                                                .rows = 1,
                                                .tokens = (uint32_t)c->blocks,
                                                .n = dim,
                                                .eps = m->rms_eps,
                                                .post = 1.0f};
        RF_CHECK(
            RF_HIP_CHECK(rf_to_f16(raw32, raw.count, 1, (uint32_t)raw.count, c->raw16, raw.count,
                                   nullptr)) &&
            RF_HIP_CHECK(
                rf_qwen4_pool_mean(c->raw16, dim, 0, (uint32_t)c->blocks, c->pooled, nullptr)) &&
            RF_HIP_CHECK(rf_qwen4_norm(&norm, nullptr)) &&
            RF_HIP_CHECK(rf_qwen4_rope(c->pooled, 1, dim, RF_QWEN4_ROPE_DIMS, 0, RF_QWEN4_KPOOL,
                                       (uint32_t)c->blocks, m->rope_base, nullptr)) &&
            RF_HIP_CHECK(rf_to_f16(c->pooled, n, 1, n, c->pooled16, n, nullptr)));
        const double e_fresh = rel_err(c->pooled, fresh.data, n);
        /* the cached keys, back from f16 */
        float *back = nullptr;
        (void)RF_HIP_CHECK(hipMalloc((void **)&back, n * sizeof(float)));
        uint16_t *host16 = calloc(n, sizeof *host16);
        float *host32 = malloc(n * sizeof *host32);
        double e_cached = 1.0;
        if (host16 != nullptr && host32 != nullptr &&
            RF_HIP_CHECK(
                hipMemcpy(host16, c->pooled16, n * sizeof *host16, hipMemcpyDeviceToHost))) {
            for (size_t i = 0; i < n; i++) {
                host32[i] = half_to_float(host16[i]);
            }
            (void)RF_HIP_CHECK(hipMemcpy(back, host32, n * sizeof *host32, hipMemcpyHostToDevice));
            e_cached = rel_err(back, cached.data, n);
        }
        printf("    layer %d: pooled keys (%zu blocks) rel err %.3g, through f16 %.3g\n", c->layer,
               c->blocks, e_fresh, e_cached);
        RF_CHECK(e_fresh < 1e-5);
        RF_CHECK(e_cached < 1e-3);
        free(host16);
        free(host32);
        (void)RF_HIP_CHECK(hipFree(back));
        (void)RF_HIP_CHECK(hipFree(raw32));
    }
    rf_tensor_free(&raw);
    rf_tensor_free(&fresh);
    rf_tensor_free(&cached);
}

/* Scores from llama.cpp's indexer queries and our pooled keys, against its scores (want:
 * loaded here, kept for the selection). */
static void check_scores(const struct golden *g, struct qsa_check *c, struct rf_tensor *want_out)
{
    const uint32_t dim = RF_QWEN4_INDEXER_DIM;
    struct rf_tensor q = {0};
    struct rf_tensor want = {0};
    if (load_layer(g, "indexer_q", c->layer, 0, &q) &&
        load_layer(g, "indexer_score", c->layer, 0, &want) &&
        RF_CHECK(want.count % c->tokens == 0) && c->pooled16 != nullptr) {
        c->stride = want.count / c->tokens;
        c->q_idx = upload(&q, 0);
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->score, want.count * sizeof(float)));
        const struct rf_qwen4_index_args args = {.q = c->q_idx,
                                                 .keys = c->pooled16,
                                                 .heads = RF_QWEN4_INDEXER_HEADS,
                                                 .dim = dim,
                                                 .pos = 0,
                                                 .tokens = (uint32_t)c->tokens,
                                                 .weight = 1.0f / sqrtf((float)dim),
                                                 .score = c->score,
                                                 .score_stride = c->stride};
        RF_CHECK(RF_HIP_CHECK(rf_qwen4_index_score(&args, nullptr)));
        float *got = calloc(want.count, sizeof *got);
        double err2 = 0.0;
        double ref2 = 0.0;
        if (got != nullptr && RF_HIP_CHECK(hipMemcpy(got, c->score, want.count * sizeof *got,
                                                     hipMemcpyDeviceToHost))) {
            const float *w = want.data;
            for (size_t t = 0; t < c->tokens; t++) {
                const size_t n_vis = (t + 1) / RF_QWEN4_KPOOL;
                for (size_t b = 0; b < n_vis; b++) {
                    const double d = (double)got[t * c->stride + b] - (double)w[t * c->stride + b];
                    err2 += d * d;
                    ref2 += (double)w[t * c->stride + b] * (double)w[t * c->stride + b];
                }
            }
        }
        free(got);
        const double e = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
        printf("    layer %d: scores rel err %.3g\n", c->layer, e);
        RF_CHECK(e < 1e-4);
    }
    rf_tensor_free(&q);
    *want_out = want;
}

/* The smallest score token t's picks hold. */
static float cut_of(const float *score, const uint8_t *pick, size_t n_vis)
{
    float cut = INFINITY;
    for (size_t b = 0; b < n_vis; b++) {
        if (pick[b] != 0 && score[b] < cut) {
            cut = score[b];
        }
    }
    return cut;
}

/* Our selection from llama.cpp's scores, against its top blocks: a block of its that ours
 * leaves out must tie with our cut (equal scores go to the lower block here, to
 * std::partial_sort's heap order there). */
static void check_selection(const struct golden *g, struct qsa_check *c,
                            const struct rf_tensor *llama_scores)
{
    const size_t top = RF_QWEN4_INDEXER_TOP_K / RF_QWEN4_KPOOL;
    if (c->stride == 0 || c->tokens == 0) {
        rf_test_fail(__FILE__, __LINE__, "no scores to select from");
        return;
    }
    struct rf_tensor want = {0};
    uint8_t *picks = malloc(c->tokens * c->stride);
    float *scores = llama_scores->count != 0 ? upload(llama_scores, 0) : nullptr;
    (void)RF_HIP_CHECK(hipMalloc((void **)&c->pick, c->tokens * c->stride));
    (void)RF_HIP_CHECK(
        hipMalloc((void **)&c->visible, c->tokens * VISIBLE_STRIDE * sizeof *c->visible));
    if (picks != nullptr && scores != nullptr && c->pick != nullptr && c->visible != nullptr &&
        load_layer(g, "indexer_top_k", c->layer, 0, &want) &&
        RF_CHECK(want.count == c->tokens * top) &&
        RF_HIP_CHECK(rf_qwen4_index_select(scores, 0, (uint32_t)c->tokens, (uint32_t)top, c->stride,
                                           c->pick, c->visible, VISIBLE_STRIDE, nullptr)) &&
        RF_HIP_CHECK(hipMemcpy(picks, c->pick, c->tokens * c->stride, hipMemcpyDeviceToHost))) {
        size_t sparse = 0;
        size_t missed = 0;
        size_t ties = 0;
        for (size_t t = 0; t < c->tokens; t++) {
            const size_t n_vis = (t + 1) / RF_QWEN4_KPOOL;
            if (n_vis <= top) {
                continue;
            }
            sparse++;
            const int32_t *ids = (const int32_t *)want.data + t * top;
            const float *row = (const float *)llama_scores->data + t * c->stride;
            const uint8_t *ours = picks + t * c->stride;
            const float cut = cut_of(row, ours, n_vis);
            for (size_t i = 0; i < top; i++) {
                const size_t id = (size_t)ids[i];
                if (ids[i] < 0 || id >= n_vis || ours[id] == 0) {
                    missed++;
                    ties += ids[i] >= 0 && id < n_vis && row[id] == cut;
                }
            }
        }
        printf("    layer %d: %zu tokens leave blocks out; %zu of llama.cpp's picks not ours, %zu "
               "of them ties at the cut\n",
               c->layer, sparse, missed, ties);
        RF_CHECK(sparse > 0);
        RF_CHECK(missed == ties);
    }
    if (scores != nullptr) {
        (void)RF_HIP_CHECK(hipFree(scores));
    }
    free(picks);
    rf_tensor_free(&want);
}

/* Attention on llama.cpp's Q, K and V with our picks, against its output; in chunks of
 * tokens, the scratch being tokens x heads x positions. */
static void check_attention(const struct golden *g, struct qsa_check *c)
{
    enum {
        CHUNK = 64
    };
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    const size_t q_width = (size_t)RF_QWEN4_HEADS * dim;
    const size_t kv_width = (size_t)RF_QWEN4_KV_HEADS * dim;
    struct rf_tensor q = {0};
    struct rf_tensor k = {0};
    struct rf_tensor v = {0};
    struct rf_tensor want = {0};
    if (c->pick != nullptr && c->visible != nullptr && load_layer(g, "Qcur", c->layer, 0, &q) &&
        load_layer(g, "Kcur", c->layer, 1, &k) && load_layer(g, "Vcur", c->layer, 0, &v) &&
        load_layer(g, "attn_pregate", c->layer, 0, &want) &&
        RF_CHECK(q.count == c->tokens * q_width && k.count == c->tokens * kv_width &&
                 v.count == c->tokens * kv_width && want.count == c->tokens * q_width)) {
        c->q = upload(&q, 0);
        float *k32 = upload(&k, 0);
        float *v32 = upload(&v, 0);
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->k16, k.count * sizeof(uint16_t)));
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->v16, v.count * sizeof(uint16_t)));
        (void)RF_HIP_CHECK(hipMalloc((void **)&c->out, want.count * sizeof(float)));
        (void)RF_HIP_CHECK(hipMalloc(
            (void **)&c->scores, rf_qwen4_attention_partial_floats(
                                     RF_QWEN4_HEADS, RF_QWEN4_HEAD_DIM, CHUNK, VISIBLE_STRIDE - 1) *
                                     sizeof(float)));
        bool ok =
            RF_HIP_CHECK(rf_to_f16(k32, k.count, 1, (uint32_t)k.count, c->k16, k.count, nullptr)) &&
            RF_HIP_CHECK(rf_to_f16(v32, v.count, 1, (uint32_t)v.count, c->v16, v.count, nullptr));
        for (size_t t0 = 0; t0 < c->tokens && ok; t0 += CHUNK) {
            const size_t n = c->tokens - t0 < CHUNK ? c->tokens - t0 : CHUNK;
            const struct rf_qwen4_attention_args args = {.q = c->q + t0 * q_width,
                                                         .k_cache = c->k16,
                                                         .v_cache = c->v16,
                                                         .heads = RF_QWEN4_HEADS,
                                                         .kv_heads = RF_QWEN4_KV_HEADS,
                                                         .head_dim = dim,
                                                         .n_kv = (uint32_t)t0 + 1,
                                                         .tokens = (uint32_t)n,
                                                         .scale = 1.0f / sqrtf((float)dim),
                                                         .visible =
                                                             c->visible + t0 * VISIBLE_STRIDE,
                                                         .visible_stride = VISIBLE_STRIDE,
                                                         .partial = c->scores,
                                                         .out = c->out + t0 * q_width};
            ok = RF_HIP_CHECK(rf_qwen4_attention(&args, nullptr));
        }
        const size_t from = QSA_FROM < c->tokens ? QSA_FROM : 0;
        const double all = rel_err(c->out, want.data, want.count);
        const double sparse =
            rel_err(c->out + from * q_width, (const float *)want.data + from * q_width,
                    want.count - from * q_width);
        printf("    layer %d: attention rel err %.3g, from position %d %.3g\n", c->layer, all,
               QSA_FROM, sparse);
        RF_CHECK(ok && all < 1e-4 && sparse < 1e-4);
        (void)RF_HIP_CHECK(hipFree(k32));
        (void)RF_HIP_CHECK(hipFree(v32));
    }
    rf_tensor_free(&q);
    rf_tensor_free(&k);
    rf_tensor_free(&v);
    rf_tensor_free(&want);
}

static void free_check(struct qsa_check *c)
{
    void *const all[] = {c->raw16, c->pooled16, c->k16,    c->v16, c->pooled, c->q_idx,
                         c->score, c->q,        c->scores, c->out, c->pick,   c->visible};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        if (all[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(all[i]));
        }
    }
}

RF_TEST(qsa_ops_match_llama_cpp)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    static const int layers[] = {3, 39};
    printf("  QSA's ops on llama.cpp's inputs (the %zu-token prompt):\n", g->input_tokens[0]);
    for (size_t i = 0; i < sizeof layers / sizeof *layers; i++) {
        struct qsa_check c = {.layer = layers[i], .tokens = g->input_tokens[0]};
        c.blocks = c.tokens / RF_QWEN4_KPOOL;
        struct rf_tensor llama_scores = {0};
        check_pooling(m, g, &c);
        check_scores(g, &c, &llama_scores);
        check_selection(g, &c, &llama_scores);
        check_attention(g, &c);
        rf_tensor_free(&llama_scores);
        free_check(&c);
    }
}

/*
 * The whole pass over the long prompt, free-running in batches: QSA's wiring (the cached and
 * pooled keys, the positions, the batches). Not a close comparison: this model's numbers are
 * chaotic over thousands of tokens. llama.cpp itself, on a 139-token prompt in ubatches of 1, 8
 * and all at once, gives final logits 11-14% apart (relative); rifosh, a token at a time with
 * llama.cpp's rounding, is 13-19% from each (notes/2026-12-05-qwen4.md). So the greedy tokens
 * must be llama.cpp's, and most of its picks ours; the errors are printed.
 */
RF_TEST(qsa_long_prompt_matches_llama_cpp)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct run *r = calloc(1, sizeof *r);
    if (r == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    r->g = g;
    r->from = QSA_FROM;
    r->host = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *r->host);
    if (r->host != nullptr) {
        const double logits = run_golden(
            m, r, (struct golden_run){.rounding = true, .traced = true, .batched = true});
        print_stats("free-running in batches, llama.cpp's rounding, from position 2040:", r);
        printf("    logits: max |difference| %.3g\n", logits);
        const struct name_stats *picks = nullptr;
        for (size_t i = 0; i < r->n_names; i++) {
            if (strcmp(r->names[i].name, "indexer_top_k") == 0) {
                picks = &r->names[i];
            }
        }
        /* 0.9% seen; llama.cpp's own picks move as much between ubatch sizes (a guess) */
        RF_CHECK(picks != nullptr && picks->compared > 0 &&
                 (double)picks->mismatches < 0.03 * (double)picks->wanted);
    }
    free(r->host);
    free(r);
}

RF_TEST(qsa_prefill_matches_batches)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    /* 0.006 seen (0.011 with the dense products alone on f16 GEMMs, the mixers' BF16 in f32);
     * llama.cpp's input rounding alone, batches of 8 against batches of 8 in f32, moves this
     * prompt's by 0.024 */
    check_prefill(m, g->tokens[0], g->input_tokens[0], 0.02);
}

/* Grow-on-demand KV across the 4096 initial cap + proportional clone from a grown slot into
 * an ungrown slot: both slots must decode identical greedy tokens after crossing 4096. */
RF_TEST(kv_growth_and_clone_across_4096)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    enum {
        PROMPT_LEN = 4150,
        CHUNK = 512,
        DECODE = 4
    };
    const struct rf_qwen4_forward_options o = {
        .max_context = 8192, .sequences = 2, .snapshot = true};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return;
    }
    int32_t *seq = malloc(PROMPT_LEN * sizeof *seq);
    if (seq == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        rf_qwen4_forward_free(f);
        return;
    }
    const size_t src_n = g->input_tokens[0];
    for (uint32_t i = 0; i < PROMPT_LEN; i++) {
        seq[i] = g->tokens[0][i % src_n];
    }
    int32_t next0 = -1;
    bool ok = true;
    for (uint32_t at = 0; ok && at < PROMPT_LEN;) {
        const uint32_t n = PROMPT_LEN - at < CHUNK ? PROMPT_LEN - at : CHUNK;
        ok = RF_CHECK(rf_qwen4_forward_prefill(f, seq + at, n, nullptr,
                                               at + n == PROMPT_LEN ? &next0 : nullptr));
        at += n;
    }
    int32_t want[DECODE] = {next0};
    if (ok) {
        RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT_LEN);
        ok = RF_CHECK(rf_qwen4_forward_save(f, 2));
    }
    for (int i = 1; ok && i < DECODE; i++) {
        ok = RF_CHECK(rf_qwen4_forward_token(f, want[i - 1], nullptr, &want[i]));
    }
    if (ok && RF_CHECK(rf_qwen4_forward_use(f, 1)) && RF_CHECK(rf_qwen4_forward_clone(f, 0)) &&
        RF_CHECK(rf_qwen4_forward_restore(f, 2))) {
        RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT_LEN);
        int32_t cur = want[0];
        for (int i = 1; i < DECODE; i++) {
            int32_t got = -1;
            if (!RF_CHECK(rf_qwen4_forward_token(f, cur, nullptr, &got))) {
                break;
            }
            RF_CHECK_INT_EQ(got, want[i]);
            cur = got;
        }
    }
    free(seq);
    rf_qwen4_forward_free(f);
}

#elifdef QWEN4_MTP

/* ---- the drafter (RIFOSH_QWEN4_MTP) against llama.cpp's draft-mtp passes */

/* The drafter's passes, told apart by their first trace: pass k is the dump's step k. */
struct mtp_run {
    struct run r;
    int pass; /* -1 while the model runs */
    size_t h_compared;
    double h_worst;
};

/*
 * The residual rows llama.cpp's drafter took at a step (count of them): at step 0 zeros, then
 * the model's rows (h_tgt) but the last; at step 1 the model's last row; later the drafter's
 * own h_nextn of the step before.
 */
static bool mtp_h_want(const struct golden *g, int step, float *host, size_t count)
{
    struct rf_tensor t = {0};
    const struct entry *e =
        step <= 1 ? golden_find(g, 0, "h_tgt") : golden_find(g, step - 1, "h_nextn-40");
    if (!RF_CHECK(e != nullptr) || !golden_load(g, e, &t)) {
        return false;
    }
    const size_t width = RF_QWEN4_HC_WIDTH;
    const size_t rows = t.count / width;
    bool ok = true;
    if (step == 0) {
        ok = RF_CHECK(rows == count);
        memset(host, 0, width * sizeof *host);
        memcpy(host + width, t.data, (count - 1) * width * sizeof *host);
    } else {
        ok = RF_CHECK(count == 1);
        memcpy(host, (const float *)t.data + (rows - 1) * width, width * sizeof *host);
    }
    rf_tensor_free(&t);
    return ok;
}

static void mtp_compare(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    struct mtp_run *mr = ctx;
    struct run *r = &mr->r;
    if (strcmp(name, "mtp_tok_embd") == 0) {
        mr->pass++;
        r->step = mr->pass;
        r->token = 0;
        r->batch = count / RF_QWEN4_HIDDEN;
    }
    if (mr->pass < 0 || mr->pass >= r->g->steps) {
        return;
    }
    if (strcmp(name, "mtp_h_input") != 0) {
        compare(r, name, layer, nth, data, count);
        return;
    }
    float *want = calloc(count, sizeof *want);
    if (want != nullptr && mtp_h_want(r->g, r->step, want, count / RF_QWEN4_HC_WIDTH) &&
        RF_HIP_CHECK(hipMemcpy(r->host, data, count * sizeof(float), hipMemcpyDeviceToHost))) {
        double err2 = 0.0;
        double ref2 = 0.0;
        for (size_t i = 0; i < count; i++) {
            const double d = (double)r->host[i] - (double)want[i];
            err2 += d * d;
            ref2 += (double)want[i] * (double)want[i];
        }
        const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
        mr->h_worst = rel > mr->h_worst ? rel : mr->h_worst;
        mr->h_compared++;
        if (r->force) {
            (void)RF_HIP_CHECK(hipMemcpy(data, want, count * sizeof(float), hipMemcpyHostToDevice));
        }
    }
    free(want);
}

/* The model on the dump's prompt, then the drafter's catch-up and drafts from llama.cpp's next
 * token: each draft must be llama.cpp's. */
static void run_drafter(const struct rf_qwen4_model *m, struct mtp_run *mr, bool rounding)
{
    const struct golden *g = mr->r.g;
    const struct rf_qwen4_forward_options o = {.max_context = 64,
                                               .llama_rounding = rounding,
                                               .trace = mtp_compare,
                                               .trace_ctx = mr,
                                               .drafter = true};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return;
    }
    mr->pass = -1;
    const uint32_t prompt = (uint32_t)g->input_tokens[0];
    int32_t drafts[RF_QWEN4_DRAFT_MAX] = {0};
    uint32_t made = 0;
    const uint32_t steps = (uint32_t)g->steps - 1;
    if (RF_CHECK(prompt <= RF_QWEN4_BATCH_MAX && steps <= RF_QWEN4_DRAFT_MAX) &&
        RF_CHECK(rf_qwen4_forward_batch(f, g->tokens[0], prompt, nullptr, nullptr)) &&
        RF_CHECK(rf_qwen4_forward_draft(f, g->tokens[1][0], steps, 0.0f, drafts, &made))) {
        RF_CHECK_UINT_EQ(made, steps);
        for (uint32_t i = 0; i < made; i++) {
            if (!RF_CHECK(drafts[i] == g->next_token[i + 1])) {
                printf("    draft %u: %d, llama.cpp %lld\n", i, drafts[i], g->next_token[i + 1]);
            }
        }
    }
    RF_CHECK(mr->pass == g->steps - 1);
    rf_qwen4_forward_free(f);
}

static void drafter_against_llama_cpp(bool force, bool rounding)
{
    const struct rf_qwen4_model *m = mtp_model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct mtp_run *mr = calloc(1, sizeof *mr);
    if (mr == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    mr->r.g = g;
    mr->r.force = force;
    mr->r.host = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *mr->r.host);
    if (mr->r.host != nullptr) {
        run_drafter(m, mr, rounding);
        const char *what = "free-running, f32:";
        if (force) {
            what = "teacher-forced, llama.cpp's rounding:";
        } else if (rounding) {
            what = "free-running, llama.cpp's rounding:";
        }
        print_stats(what, &mr->r);
        printf("    %-26s %4zu compared               worst rel err %.3g\n", "mtp_h_input",
               mr->h_compared, mr->h_worst);
        RF_CHECK(mr->h_compared == (size_t)g->steps);
        for (size_t i = 0; i < mr->r.n_names; i++) {
            const struct name_stats *s = &mr->r.names[i];
            RF_CHECK(s->compared > 0);
            if (force) {
                RF_CHECK(s->mismatches == 0);
                if (!RF_CHECK(s->worst < 1e-3)) {
                    printf("    %s: %.3g\n", s->name, s->worst);
                }
            }
        }
    }
    free(mr->r.host);
    free(mr);
}

RF_TEST(teacher_forced_drafter_matches_llama_cpp)
{
    drafter_against_llama_cpp(true, true);
}

RF_TEST(free_running_drafter_drafts_llama_cpp_tokens)
{
    drafter_against_llama_cpp(false, true);
    drafter_against_llama_cpp(false, false);
}

#else

static void teacher_forced(bool batched)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct run *r = calloc(1, sizeof *r);
    if (r == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    r->g = g;
    r->force = true;
    r->host = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *r->host);
    if (r->host != nullptr) {
        const double logits = run_golden(
            m, r, (struct golden_run){.rounding = true, .traced = true, .batched = batched});
        print_stats(batched ? "teacher-forced, llama.cpp's rounding, a batch a step:"
                            : "teacher-forced, llama.cpp's rounding:",
                    r);
        printf("    logits: max |difference| %.3g\n", logits);
        for (size_t i = 0; i < r->n_names; i++) {
            const struct name_stats *s = &r->names[i];
            RF_CHECK(s->compared > 0 && s->missing == 0);
            RF_CHECK(s->mismatches == 0);
            /* most are near 1e-7; the BF16 hc_gate has cancellations (7.6e-5 seen) */
            if (!RF_CHECK(s->worst < 1e-3)) {
                printf("    %s: %.3g\n", s->name, s->worst);
            }
        }
    }
    free(r->host);
    free(r);
}

RF_TEST(teacher_forced_ops_match_llama_cpp)
{
    teacher_forced(false);
}

RF_TEST(teacher_forced_batches_match_llama_cpp)
{
    teacher_forced(true);
}

RF_TEST(free_running_picks_llama_cpp_tokens)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    struct run r = {.g = g};
    const double rounded = run_golden(m, &r, (struct golden_run){.rounding = true});
    const double f32 = run_golden(m, &r, (struct golden_run){0});
    printf("  free-running: logits max |difference| %.3g with llama.cpp's rounding, %.3g in f32\n",
           rounded, f32);
}

enum {
    SEQUENCE = 24 /* tokens of the batch test */
};

/* Greedy decoding from the dump's prompt, a token at a time: the tokens and each one's logits. */
static bool run_single(const struct rf_qwen4_model *m, const struct golden *g, bool rounding,
                       int32_t *tokens, float *logits)
{
    const struct rf_qwen4_forward_options o = {.max_context = SEQUENCE, .llama_rounding = rounding};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return false;
    }
    const size_t prompt = g->input_tokens[0];
    bool ok = RF_CHECK(prompt < SEQUENCE);
    for (size_t i = 0; i < prompt && ok; i++) {
        tokens[i] = (int32_t)g->tokens[0][i];
    }
    for (size_t i = 0; i < SEQUENCE && ok; i++) {
        int32_t next = 0;
        ok = RF_CHECK(rf_qwen4_forward_token(f, tokens[i], logits + i * RF_QWEN4_VOCAB, &next));
        if (i + 1 >= prompt && i + 1 < SEQUENCE) {
            tokens[i + 1] = next;
        }
    }
    rf_qwen4_forward_free(f);
    return ok;
}

/* Whether a and b hold the same n floats, bit for bit. */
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

/* The same tokens in batches of these sizes, over and over: each token's logits and greedy
 * token must be the single run's, bit for bit. */
/* A trace that changes nothing: with one, every step of the pass runs as its own kernel. */
static void ignore_trace(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    (void)ctx;
    (void)name;
    (void)layer;
    (void)nth;
    (void)data;
    (void)count;
}

/* Batches of the tokens, traced (every step its own kernel) or not (fused where it can be),
 * against want, a token at a time untraced. */
static void check_batches(const struct rf_qwen4_model *m, bool rounding, bool traced,
                          const int32_t *tokens, const float *want, float *logits)
{
    static const uint32_t sizes[] = {8, 3, 1, 5, 2, 7, 4, 6};
    const struct rf_qwen4_forward_options o = {.max_context = SEQUENCE,
                                               .llama_rounding = rounding,
                                               .trace = traced ? ignore_trace : nullptr};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return;
    }
    size_t differ = 0;
    size_t at = 0;
    for (size_t b = 0; at < SEQUENCE; b++) {
        uint32_t n = sizes[b % (sizeof sizes / sizeof *sizes)];
        n = n < SEQUENCE - at ? n : (uint32_t)(SEQUENCE - at);
        int32_t next[RF_QWEN4_BATCH_MAX];
        if (!RF_CHECK(rf_qwen4_forward_batch(f, tokens + at, n, logits, next))) {
            break;
        }
        for (uint32_t t = 0; t < n; t++) {
            const size_t i = at + t;
            const float *w = want + i * RF_QWEN4_VOCAB;
            if (!same_bits(logits + (size_t)t * RF_QWEN4_VOCAB, w, RF_QWEN4_VOCAB)) {
                differ++;
                printf("    position %zu (batch of %u): other logits\n", i, n);
            }
            if (i + 1 < SEQUENCE && i + 1 >= 5) {
                RF_CHECK(next[t] == tokens[i + 1]);
            }
        }
        at += n;
    }
    printf("  batches%s%s: %zu of %d positions with other logits\n",
           rounding ? " with llama.cpp's rounding" : "", traced ? ", traced" : "", differ,
           SEQUENCE);
    RF_CHECK(differ == 0);
    rf_qwen4_forward_free(f);
}

RF_TEST(batches_give_single_token_bits)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    int32_t tokens[SEQUENCE] = {0};
    float *want = malloc((size_t)SEQUENCE * RF_QWEN4_VOCAB * sizeof *want);
    float *logits = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *logits);
    for (int rounding = 0; rounding < 2 && want != nullptr && logits != nullptr; rounding++) {
        if (run_single(m, g, rounding != 0, tokens, want)) {
            check_batches(m, rounding != 0, false, tokens, want, logits);
            check_batches(m, rounding != 0, true, tokens, want, logits);
        }
    }
    free(want);
    free(logits);
}

/*
 * Rewinds (options.rewind): batches of the sequence's next tokens padded with other tokens, each
 * taken back to its real ones, as a speculative round is: every kept token's logits must be
 * the single run's, bit for bit, and so the next batch's (the recurrent states went back).
 */
static void check_rewinds(const struct rf_qwen4_model *m, const int32_t *tokens, const float *want,
                          float *logits)
{
    static const uint32_t keeps[] = {1, 3, 2, 1, 4, 1, 5, 2, 1, 3};
    static const uint32_t pads[] = {3, 0, 5, 7, 2, 4, 1, 6, 0, 2};
    const struct rf_qwen4_forward_options o = {.max_context = SEQUENCE + RF_QWEN4_BATCH_MAX,
                                               .rewind = true};
    struct rf_qwen4_forward *f = nullptr;
    if (!RF_CHECK(rf_qwen4_forward_create(m, &o, &f))) {
        return;
    }
    size_t differ = 0;
    size_t at = 0;
    for (size_t b = 0; at < SEQUENCE; b++) {
        const size_t i = b % (sizeof keeps / sizeof *keeps);
        const uint32_t keep = keeps[i] < SEQUENCE - at ? keeps[i] : (uint32_t)(SEQUENCE - at);
        uint32_t n = keep + pads[i];
        n = n < RF_QWEN4_BATCH_MAX ? n : RF_QWEN4_BATCH_MAX;
        int32_t batch[RF_QWEN4_BATCH_MAX] = {0};
        for (uint32_t t = 0; t < n; t++) {
            batch[t] = t < keep ? tokens[at + t] : (int32_t)(1000 + 37 * (at + t));
        }
        if (!RF_CHECK(rf_qwen4_forward_batch(f, batch, n, logits, nullptr)) ||
            !RF_CHECK(rf_qwen4_forward_rewind(f, keep))) {
            break;
        }
        RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), at + keep);
        for (uint32_t t = 0; t < keep; t++) {
            if (!same_bits(logits + (size_t)t * RF_QWEN4_VOCAB, want + (at + t) * RF_QWEN4_VOCAB,
                           RF_QWEN4_VOCAB)) {
                differ++;
                printf("    position %zu (kept %u of %u): other logits\n", at + t, keep, n);
            }
        }
        at += keep;
    }
    printf("  rewound batches: %zu of %d positions with other logits\n", differ, SEQUENCE);
    RF_CHECK(differ == 0);
    /* what cannot be taken back */
    int32_t one = tokens[0];
    RF_CHECK(rf_qwen4_forward_reset(f));
    RF_CHECK(!rf_qwen4_forward_rewind(f, 1)); /* nothing to take back */
    RF_CHECK(rf_qwen4_forward_batch(f, &one, 1, nullptr, nullptr));
    RF_CHECK(!rf_qwen4_forward_rewind(f, 0) && !rf_qwen4_forward_rewind(f, 2));
    RF_CHECK(rf_qwen4_forward_rewind(f, 1) && rf_qwen4_forward_rewind(f, 1));
    /* a rewind keeps no more than the one before it kept */
    RF_CHECK(rf_qwen4_forward_reset(f));
    RF_CHECK(rf_qwen4_forward_batch(f, tokens, 5, nullptr, nullptr));
    RF_CHECK(rf_qwen4_forward_rewind(f, 2) && !rf_qwen4_forward_rewind(f, 5));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 2);
    RF_CHECK(!rf_qwen4_forward_rewind(f, 3) && rf_qwen4_forward_rewind(f, 1));
    RF_CHECK(!rf_qwen4_forward_rewind(f, 2));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 1);
    RF_CHECK(rf_qwen4_forward_prefill(f, tokens, 12, nullptr, nullptr));
    RF_CHECK(!rf_qwen4_forward_rewind(f, 3)); /* more tokens than slots */
    rf_qwen4_forward_free(f);
    /* nor without the option */
    const struct rf_qwen4_forward_options plain = {.max_context = 4};
    if (RF_CHECK(rf_qwen4_forward_create(m, &plain, &f))) {
        RF_CHECK(rf_qwen4_forward_batch(f, &one, 1, nullptr, nullptr));
        RF_CHECK(!rf_qwen4_forward_rewind(f, 1));
        rf_qwen4_forward_free(f);
    }
}

RF_TEST(rewound_batches_give_single_token_bits)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    int32_t tokens[SEQUENCE] = {0};
    float *want = malloc((size_t)SEQUENCE * RF_QWEN4_VOCAB * sizeof *want);
    float *logits = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *logits);
    if (want != nullptr && logits != nullptr && run_single(m, g, false, tokens, want)) {
        check_rewinds(m, tokens, want, logits);
    }
    free(want);
    free(logits);
}

RF_TEST(prefill_matches_batches)
{
    const struct rf_qwen4_model *m = model();
    const struct golden *g = golden();
    if (m == nullptr || g == nullptr) {
        return;
    }
    int32_t tokens[SEQUENCE] = {0};
    float *logits = malloc((size_t)SEQUENCE * RF_QWEN4_VOCAB * sizeof *logits);
    if (logits == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
    } else if (run_single(m, g, false, tokens, logits)) {
        check_prefill(m, tokens, SEQUENCE - 1, 0.01); /* 0.0002 seen */
    }
    free(logits);
}

#endif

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
 * RIFOSH_TRACE_VERBOSE=1 prints every comparison.
 */

#include "golden.h"
#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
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
    size_t mismatches; /* ffn_moe_topk */
};

struct run {
    const struct golden *g;
    int step;
    size_t token; /* the batch's first token in the step */
    size_t batch; /* and its tokens */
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

static void compare(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    struct run *r = ctx;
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
static double run_golden(const struct rf_qwen4_model *m, struct run *r, struct golden_run how)
{
    const struct golden *g = r->g;
    const struct rf_qwen4_forward_options o = {
        .max_context = 64,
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
    for (int step = 0; step < g->steps && ok; step++) {
        r->step = step;
        const size_t tokens = g->input_tokens[step];
        const size_t batch = how.batched ? tokens : 1;
        for (size_t t = 0; t < tokens && ok; t += batch) {
            r->token = t;
            r->batch = batch;
            const bool last = t + batch == tokens;
            int32_t next[RF_QWEN4_BATCH_MAX];
            ok = RF_CHECK(batch <= RF_QWEN4_BATCH_MAX) &&
                 RF_CHECK(rf_qwen4_forward_batch(f, g->tokens[step] + t, (uint32_t)batch,
                                                 last ? logits : nullptr, last ? next : nullptr));
            if (ok && last) {
                const size_t at = batch - 1;
                const double d = check_step(g, step, next[at], logits + at * RF_QWEN4_VOCAB);
                worst = d > worst ? d : worst;
            }
        }
    }
    free(logits);
    rf_qwen4_forward_free(f);
    return ok ? worst : (double)INFINITY;
}

static const struct golden *golden(void)
{
    return require_golden_from("RIFOSH_QWEN4_GOLDEN_DIR",
                               "tools/golden.sh with llama.cpp master and Qwen4");
}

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
static void check_batches(const struct rf_qwen4_model *m, bool rounding, const int32_t *tokens,
                          const float *want, float *logits)
{
    static const uint32_t sizes[] = {8, 3, 1, 5, 2, 7, 4, 6};
    const struct rf_qwen4_forward_options o = {.max_context = SEQUENCE, .llama_rounding = rounding};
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
    printf("  batches%s: %zu of %d positions with other logits\n",
           rounding ? " with llama.cpp's rounding" : "", differ, SEQUENCE);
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
            check_batches(m, rounding != 0, tokens, want, logits);
        }
    }
    free(want);
    free(logits);
}

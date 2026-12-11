/*
 * Model and GPU tiers: the whole forward pass (rf_inkling_forward) against a golden dump of
 * llama.cpp's CPU backend. The dump's prompt is fed token by token; every intermediate tensor
 * the forward pass traces is compared with llama.cpp's tensor of the same name, cache slot and
 * token, and the greedy next token of each step must match.
 *
 * Two runs: with llama.cpp's input rounding (rf_inkling_forward_options.llama_rounding), which
 * should follow the dump closely all the way through, and in f32, as rifosh runs by default, which
 * drifts by about 1% per matmul (notes/2026-12-03-gguf-reader-and-golden-moe.md) but must
 * still pick the same tokens.
 *
 * Needs RIFOSH_GOLDEN_DIR, RIFOSH_MODEL and a GPU. Labels: model, gpu.
 */

#include "golden.h"
#include "rf_gpu.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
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
    MAX_NAMES = 24
};

/* The worst relative error ||ours - golden|| / ||golden|| seen for one tensor name. */
struct name_stats {
    const char *name;
    size_t compared;
    size_t missing;
    double worst;
    char where[64];
    size_t topk_mismatches;
    size_t above; /* comparisons with an error above the run's `tight` */
};

struct run {
    const struct golden *g;
    int step;
    size_t token; /* index within the step */
    struct name_stats names[MAX_NAMES];
    size_t n_names;
    float *host;        /* RF_INKLING_VOCAB_PADDED floats */
    bool force;         /* overwrite each traced tensor with llama.cpp's */
    double tight;       /* the error a comparison is counted against */
    double l_out_first; /* first visit's l_out error of the run's first token */
    double l_out_last;  /* the last visit's */
};

static struct name_stats *stats_for(struct run *r, const char *name)
{
    for (size_t i = 0; i < r->n_names; i++) {
        if (strcmp(r->names[i].name, name) == 0) {
            return &r->names[i];
        }
    }
    if (r->n_names == MAX_NAMES) {
        return nullptr;
    }
    r->names[r->n_names] = (struct name_stats){.name = name};
    return &r->names[r->n_names++];
}

/* Copies count values of the device tensor and returns the golden column to compare, or null. */
static const void *golden_column(struct run *r, const char *name, int slot, size_t count,
                                 struct rf_tensor *t, struct name_stats *s)
{
    char full[96];
    if (slot >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, slot);
    } else {
        (void)snprintf(full, sizeof full, "%s", name);
    }
    const struct entry *e = golden_find(r->g, r->step, full);
    if (e == nullptr) {
        s->missing++;
        return nullptr;
    }
    if (!golden_load(r->g, e, t)) {
        return nullptr;
    }
    const size_t columns = t->count / count;
    const size_t step_tokens = r->g->input_tokens[r->step];
    if (t->count % count != 0 || (columns != step_tokens && columns != 1)) {
        rf_test_fail(__FILE__, __LINE__, "%s: golden has %zu values, not %zu per token", full,
                     t->count, count);
        return nullptr;
    }
    if (columns == 1 && r->token != step_tokens - 1) {
        return nullptr; /* only the last token's output was kept */
    }
    const size_t column = columns == 1 ? 0 : r->token;
    static_assert(sizeof(int32_t) == sizeof(float));
    const size_t size = sizeof(float); /* an int32 or a float */
    return (const uint8_t *)t->data + column * count * size;
}

static void compare(void *ctx, const char *name, int slot, void *data, size_t count)
{
    struct run *r = ctx;
    struct name_stats *s = stats_for(r, name);
    if (s == nullptr) {
        return;
    }
    struct rf_tensor t = {0};
    const void *want = golden_column(r, name, slot, count, &t, s);
    if (want == nullptr ||
        !RF_HIP_CHECK(hipMemcpy(r->host, data, count * sizeof(float), hipMemcpyDeviceToHost))) {
        rf_tensor_free(&t);
        return;
    }
    s->compared++;
    /* Teacher forcing: from here on the pass continues from llama.cpp's value. */
    if (r->force) {
        (void)RF_HIP_CHECK(hipMemcpy(data, want, count * sizeof(float), hipMemcpyHostToDevice));
    }
    if (strcmp(name, "ffn_moe_topk") == 0) {
        s->topk_mismatches += memcmp(r->host, want, count * sizeof(int32_t)) != 0;
        rf_tensor_free(&t);
        return;
    }
    const float *g = want;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < count; i++) {
        const double d = (double)r->host[i] - (double)g[i];
        err2 += d * d;
        ref2 += (double)g[i] * (double)g[i];
    }
    const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
    s->above += rel > r->tight;
    if (!(rel <= s->worst)) { /* NaN counts as worst */
        s->worst = rel;
        (void)snprintf(s->where, sizeof s->where, "step %d token %zu slot %d", r->step, r->token,
                       slot);
    }
    if (getenv("RIFOSH_TRACE_VERBOSE") != nullptr) {
        printf("    step %d token %zu %-20s slot %2d  rel err %.3g\n", r->step, r->token, name,
               slot, rel);
    }
    if (strcmp(name, "l_out") == 0 && r->step == 0 && r->token == 0) {
        if (r->l_out_first == 0.0) {
            r->l_out_first = rel;
        }
        r->l_out_last = rel;
    }
    rf_tensor_free(&t);
}

static size_t argmax(const float *x, size_t n)
{
    size_t best = 0;
    for (size_t i = 1; i < n; i++) {
        if (x[i] > x[best]) {
            best = i;
        }
    }
    return best;
}

static void print_stats(const char *title, const struct run *r)
{
    printf("  %s\n", title);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        if (strcmp(s->name, "ffn_moe_topk") == 0) {
            printf("    %-22s %4zu compared, %zu with other experts\n", s->name, s->compared,
                   s->topk_mismatches);
        } else {
            printf("    %-22s %4zu compared  %3zu above %.0e  worst rel err %.3g  (%s)\n", s->name,
                   s->compared, s->above, r->tight, s->worst, s->where);
        }
    }
    printf("    l_out of the first token: %.3g after the first visit, %.3g after the last\n",
           r->l_out_first, r->l_out_last);
}

/* Feeds the dump's steps; checks every step's greedy token. Returns the last step's logits
 * difference from llama.cpp (max |ours - golden|), or -1. */
static void run_golden(const struct rf_inkling_model *m, const struct golden *g, struct run *r,
                       bool rounding, bool trace)
{
    struct rf_inkling_forward *f = nullptr;
    const struct rf_inkling_forward_options o = {
        .max_context = 64,
        .llama_rounding = rounding,
        .trace = trace ? compare : nullptr,
        .trace_ctx = r,
    };
    float *logits = calloc(RF_INKLING_VOCAB, sizeof *logits);
    r->g = g;
    r->host = calloc(RF_INKLING_VOCAB_PADDED, sizeof *r->host);
    if (logits == nullptr || r->host == nullptr ||
        !RF_CHECK(rf_inkling_forward_create(m, &o, &f))) {
        (void)RF_CHECK(logits != nullptr && r->host != nullptr);
        free(logits);
        free(r->host);
        return;
    }
    for (int step = 0; step < g->steps; step++) {
        r->step = step;
        for (size_t i = 0; i < g->input_tokens[step]; i++) {
            r->token = i;
            const bool last = i + 1 == g->input_tokens[step];
            if (!RF_CHECK(
                    rf_inkling_forward_token(f, g->tokens[step][i], last ? logits : nullptr))) {
                goto done;
            }
        }
        const size_t token = argmax(logits, RF_INKLING_VOCAB);
        RF_CHECK_INT_EQ(token, g->next_token[step]);
        printf("  step %d: next token %zu (llama.cpp %lld), logit %.4f\n", step, token,
               g->next_token[step], (double)logits[token]);
    }
done:
    rf_inkling_forward_free(f);
    free(logits);
    free(r->host);
    r->host = nullptr;
}

static const struct rf_inkling_model *load_model(void)
{
    static struct rf_inkling_model *model = nullptr;
    if (model != nullptr) {
        return model;
    }
    const char *path = getenv("RIFOSH_MODEL");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_MODEL is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256] = "";
    if (!rf_inkling_model_load(path, &model, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading %s: %s", path, error);
        return nullptr;
    }
    return model;
}

/*
 * Every op on llama.cpp's inputs: each traced tensor is compared, then replaced by llama.cpp's.
 * With its input rounding emulated, an op should match to float rounding (~1e-7).
 *
 * A rounding flip can still put a comparison out: an input within ~1e-7 of a Q8 rounding
 * boundary rounds the other way and moves its matmul by up to ~1e-3. Inputs computed here
 * (a norm, a depth mix) differ from llama.cpp's by ~1e-7, so the matmuls after them flip
 * rarely. ffn_moe_out flips often: it re-rounds 8 x 1152 SITU outputs that the fused kernel
 * sums in another order than llama.cpp, and one flip among 9216 is enough. Measured on the
 * stock dump (2026-12-04): ffn_moe_out 61 of 336 above 1e-5, every other name at most 7 of
 * 336, nothing above 4e-3.
 */
RF_TEST(every_op_matches_llama_cpp_on_its_inputs)
{
    const struct golden *g = require_golden();
    const struct rf_inkling_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.force = true, .tight = 1e-5};
    run_golden(m, g, &r, true, true);
    print_stats("llama.cpp's rounding, each op fed llama.cpp's inputs", &r);
    for (size_t i = 0; i < r.n_names; i++) {
        const struct name_stats *s = &r.names[i];
        RF_CHECK_UINT_EQ(s->missing, 0);
        RF_CHECK_UINT_EQ(s->topk_mismatches, 0);
        if (strcmp(s->name, "ffn_moe_topk") == 0) {
            continue;
        }
        /* Flips are rare and bounded: at most 1 in 3 for the MoE, 1 in 20 elsewhere. */
        const size_t limit =
            strcmp(s->name, "ffn_moe_out") == 0 ? s->compared / 3 : s->compared / 20;
        if (!RF_CHECK(s->worst < 1e-2 && s->above <= limit)) {
            printf("    %s: %zu above 1e-5, worst %.3g at %s\n", s->name, s->above, s->worst,
                   s->where);
        }
    }
}

/* Free running, as rifosh runs: llama.cpp's greedy tokens, and how far the tensors drift. */
RF_TEST(forward_with_llama_rounding_picks_llama_cpp_tokens)
{
    const struct golden *g = require_golden();
    const struct rf_inkling_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.tight = 1e-2};
    run_golden(m, g, &r, true, true);
    print_stats("llama.cpp's rounding, free running", &r);
}

RF_TEST(forward_in_f32_picks_llama_cpp_tokens)
{
    const struct golden *g = require_golden();
    const struct rf_inkling_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.tight = 1e-2};
    run_golden(m, g, &r, false, true);
    print_stats("f32, free running", &r);
}

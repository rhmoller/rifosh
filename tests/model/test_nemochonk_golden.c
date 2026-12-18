/*
 * Model and GPU tiers: the NemoChonk forward pass (rf_nemochonk_forward) against a golden dump
 * of llama.cpp's CPU backend (tools/golden.sh). The dump's prompt is fed token by token; every
 * intermediate tensor the pass traces is compared with llama.cpp's tensor of the same name,
 * block and token, and the greedy next token of each step must match.
 *
 * The runs: each op fed llama.cpp's inputs (teacher forcing) with its input rounding, which
 * should match each op to float rounding; free running with the rounding; and in f32, as
 * rifosh runs by default, which drifts further but must still pick the same tokens.
 *
 * Needs RIFOSH_NEMOCHONK_GOLDEN_DIR, RIFOSH_NEMOCHONK (the merged file) and a GPU. Labels:
 * model, gpu.
 */

#include "golden.h"
#include "rf_gpu.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_forward.h"
#include "rf_ops.h"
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
    MAX_NAMES = 16
};

/* The worst relative error ||ours - golden|| / ||golden|| seen for one tensor name. */
struct name_stats {
    const char *name;
    size_t compared;
    size_t missing;
    double worst;
    char where[64];
    size_t topk_mismatches; /* choices with an expert llama.cpp did not choose */
    size_t topk_others;     /* such experts, over all choices */
    size_t above;           /* comparisons with an error above the run's `tight` */
};

struct run {
    const struct golden *g;
    int step;
    size_t first;  /* the pass's first token, within the step */
    uint32_t pass; /* the pass's tokens */
    size_t token;  /* the token compared, within the step */
    struct name_stats names[MAX_NAMES];
    size_t n_names;
    float *host;  /* RF_NEMOCHONK_VOCAB floats */
    bool force;   /* overwrite each traced tensor with llama.cpp's */
    double tight; /* the error a comparison is counted against */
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

/* Loads the golden tensor and returns the token's column to compare, or null. */
static const void *golden_column(struct run *r, const char *name, int layer, size_t count,
                                 struct rf_tensor *t, struct name_stats *s)
{
    char full[96];
    if (layer >= 0) {
        (void)snprintf(full, sizeof full, "%s-%d", name, layer);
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
    return (const uint8_t *)t->data + column * count * sizeof(float);
}

static void compare_token(struct run *r, const char *name, int layer, void *data, size_t count)
{
    struct name_stats *s = stats_for(r, name);
    if (s == nullptr) {
        return;
    }
    struct rf_tensor t = {0};
    const void *want = golden_column(r, name, layer, count, &t, s);
    if (want == nullptr ||
        !RF_HIP_CHECK(hipMemcpy(r->host, data, count * sizeof(float), hipMemcpyDeviceToHost))) {
        rf_tensor_free(&t);
        return;
    }
    s->compared++;
    if (r->force) { /* teacher forcing: the pass goes on from llama.cpp's value */
        (void)RF_HIP_CHECK(hipMemcpy(data, want, count * sizeof(float), hipMemcpyHostToDevice));
    }
    if (strcmp(name, "ffn_moe_topk") == 0) { /* the same experts, in any order */
        const int32_t *ours = (const int32_t *)(const void *)r->host;
        const int32_t *theirs = want;
        size_t others = 0;
        for (size_t i = 0; i < count; i++) {
            bool found = false;
            for (size_t j = 0; j < count; j++) {
                found = found || ours[i] == theirs[j];
            }
            others += !found;
        }
        s->topk_mismatches += others > 0;
        s->topk_others += others;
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
        (void)snprintf(s->where, sizeof s->where, "step %d token %zu layer %d", r->step, r->token,
                       layer);
    }
    if (getenv("RIFOSH_TRACE_VERBOSE") != nullptr) {
        printf("    step %d token %zu %-24s layer %2d  rel err %.3g\n", r->step, r->token, name,
               layer, rel);
    }
    rf_tensor_free(&t);
}

/* A traced tensor of `tokens` tokens: the pass's last ones (all, or only the last for the
 * output of a prefill pass), each compared with its own column. */
static void compare(void *ctx, const char *name, int layer, void *data, size_t count,
                    uint32_t tokens)
{
    struct run *r = ctx;
    const size_t per = count / tokens;
    for (uint32_t t = 0; t < tokens; t++) {
        r->token = r->first + r->pass - tokens + t;
        compare_token(r, name, layer, (float *)data + t * per, per);
    }
}

static void print_stats(const char *title, const struct run *r)
{
    printf("  %s\n", title);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        if (strcmp(s->name, "ffn_moe_topk") == 0) {
            printf("    %-24s %4zu compared, %zu with other experts (%zu of %zu experts)\n",
                   s->name, s->compared, s->topk_mismatches, s->topk_others,
                   s->compared * RF_NEMOCHONK_EXPERTS_USED);
        } else {
            printf("    %-24s %4zu compared  %3zu above %.0e  worst rel err %.3g  (%s)\n", s->name,
                   s->compared, s->above, r->tight, s->worst, s->where);
        }
    }
}

/* Feeds the dump's steps, a token a pass or (prefill) a step a pass; checks every step's greedy
 * token. */
static void run_golden(const struct rf_nemochonk_model *m, const struct golden *g, struct run *r,
                       bool rounding, bool prefill)
{
    struct rf_nemochonk_forward *f = nullptr;
    const struct rf_nemochonk_forward_options o = {
        .max_context = 64,
        .max_tokens = 16,
        .llama_rounding = rounding,
        .trace = compare,
        .trace_ctx = r,
    };
    float *logits = calloc(RF_NEMOCHONK_VOCAB, sizeof *logits);
    r->g = g;
    r->host = calloc(RF_NEMOCHONK_VOCAB, sizeof *r->host);
    if (logits == nullptr || r->host == nullptr ||
        !RF_CHECK(rf_nemochonk_forward_create(m, &o, &f))) {
        (void)RF_CHECK(logits != nullptr && r->host != nullptr);
        free(logits);
        free(r->host);
        return;
    }
    for (int step = 0; step < g->steps; step++) {
        r->step = step;
        int32_t token = -1;
        const size_t n = g->input_tokens[step];
        int32_t ids[16];
        if (!RF_CHECK(n <= sizeof ids / sizeof ids[0])) {
            goto done;
        }
        for (size_t i = 0; i < n; i++) {
            ids[i] = (int32_t)g->tokens[step][i];
        }
        if (prefill) {
            r->first = 0;
            r->pass = (uint32_t)n;
            if (!RF_CHECK(rf_nemochonk_forward_prefill(f, ids, (uint32_t)n, logits, &token))) {
                goto done;
            }
        }
        for (size_t i = 0; i < n && !prefill; i++) {
            r->first = i;
            r->pass = 1;
            const bool last = i + 1 == n;
            if (!RF_CHECK(rf_nemochonk_forward_token(f, ids[i], last ? logits : nullptr,
                                                     last ? &token : nullptr))) {
                goto done;
            }
        }
        RF_CHECK_INT_EQ(token, g->next_token[step]);
        printf("  step %d: next token %d (llama.cpp %lld), logit %.4f\n", step, token,
               g->next_token[step], token >= 0 ? (double)logits[token] : 0.0);
    }
done:
    rf_nemochonk_forward_free(f);
    free(logits);
    free(r->host);
    r->host = nullptr;
}

static const struct rf_nemochonk_model *load_model(void)
{
    static struct rf_nemochonk_model *model = nullptr;
    if (model != nullptr) {
        return model;
    }
    const char *path = getenv("RIFOSH_NEMOCHONK");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_NEMOCHONK is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256] = "";
    if (!rf_nemochonk_load(path, &model, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading %s: %s", path, error);
        return nullptr;
    }
    return model;
}

static const struct golden *load_golden(void)
{
    return require_golden_from("RIFOSH_NEMOCHONK_GOLDEN_DIR",
                               "a dump of NemoChonk Nano by tools/golden.sh");
}

static void check_ops(const struct run *r)
{
    RF_CHECK_UINT_EQ(r->n_names, 11);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        RF_CHECK_UINT_EQ(s->missing, 0);
        RF_CHECK_UINT_EQ(s->topk_mismatches, 0);
        if (strcmp(s->name, "ffn_moe_topk") == 0) {
            continue;
        }
        RF_CHECK(s->compared > 0);
        if (strcmp(s->name, "kqv_out") == 0) {
            RF_CHECK(s->worst < 1e-4);
        } else if (!RF_CHECK(s->worst < 1e-2 && s->above <= s->compared / 10)) {
            printf("    %s: %zu above 1e-5, worst %.3g at %s\n", s->name, s->above, s->worst,
                   s->where);
        }
    }
}

/*
 * Every op on llama.cpp's inputs: each traced tensor is compared, then replaced by
 * llama.cpp's. With its input rounding emulated, an op should match to float rounding.
 *
 * Between two traces an input within ~1e-7 of a Q8_0 rounding boundary can round the other
 * way and move a product by up to ~1e-3: l_out comes after several untraced products (the
 * shared expert, the latent up, GDP's), ffn_moe_up after one. Attention adds its softmax in
 * another order, through exp. Measured on the dump of 2026-12-18 (cpu-france): l_out 19 of
 * 360 above 1e-5, worst 3.0e-3; ffn_moe_up 2 of 252, worst 7.7e-4; kqv_out 7 of 72, worst
 * 2.7e-5; every other name 0 above 1e-5.
 */
RF_TEST(every_op_matches_llama_cpp_on_its_inputs)
{
    const struct golden *g = load_golden();
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.force = true, .tight = 1e-5};
    run_golden(m, g, &r, true, false);
    print_stats("llama.cpp's rounding, each op fed llama.cpp's inputs", &r);
    check_ops(&r);
}

/* The same with each step's tokens in one pass: the prompt's 6 tokens attend to each other,
 * and the convolutions and delta rules go through them, within the pass. */
RF_TEST(a_prompt_pass_matches_llama_cpp_on_its_inputs)
{
    const struct golden *g = load_golden();
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.force = true, .tight = 1e-5};
    run_golden(m, g, &r, true, true);
    print_stats("llama.cpp's rounding, each op fed llama.cpp's inputs, a step a pass", &r);
    check_ops(&r);
}

/* Free running, each token's choices of experts against llama.cpp's: a near tie between two
 * experts' scores can go the other way, and the drift grows from there. Measured on the dump
 * of 2026-12-18: 59 of 2520 with the rounding, 52 in f32. A wrong router or a wrong mixer
 * before it misses far more. */
static void check_experts(const struct run *r)
{
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        if (strcmp(s->name, "ffn_moe_topk") == 0) {
            RF_CHECK(s->compared > 0 &&
                     s->topk_others <= s->compared * RF_NEMOCHONK_EXPERTS_USED / 20);
        }
    }
}

/* Free running with llama.cpp's rounding: its greedy tokens, and how far the tensors drift
 * (to ~15% at mid-depth, as some experts differ: check_experts). */
RF_TEST(forward_with_llama_rounding_picks_llama_cpp_tokens)
{
    const struct golden *g = load_golden();
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.tight = 1e-2};
    run_golden(m, g, &r, true, false);
    print_stats("llama.cpp's rounding, free running", &r);
    check_experts(&r);
}

RF_TEST(forward_in_f32_picks_llama_cpp_tokens)
{
    const struct golden *g = load_golden();
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.tight = 1e-2};
    run_golden(m, g, &r, false, false);
    print_stats("f32, free running", &r);
    check_experts(&r);
}

/* n tokens' logits from a pass of one token each, or batches of `batch` (0: a prefill of all,
 * which gives only the last's). */
static bool logits_of(const struct rf_nemochonk_model *m, const int32_t *tokens, uint32_t n,
                      uint32_t batch, float *logits)
{
    const struct rf_nemochonk_forward_options o = {.max_context = 64, .max_tokens = 16};
    struct rf_nemochonk_forward *f = nullptr;
    if (!RF_CHECK(rf_nemochonk_forward_create(m, &o, &f))) {
        return false;
    }
    bool ok = true;
    if (batch == 0) { /* n - 1 tokens at most RF_BATCH_MAX: a batch's bits */
        ok = rf_nemochonk_forward_prefill(f, tokens, n - 1, nullptr, nullptr) &&
             rf_nemochonk_forward_prefill(f, tokens + n - 1, 1,
                                          logits + (size_t)(n - 1) * RF_NEMOCHONK_VOCAB, nullptr);
    }
    for (uint32_t t0 = 0; t0 < n && batch > 0 && ok; t0 += batch) {
        const uint32_t count = n - t0 < batch ? n - t0 : batch;
        ok = rf_nemochonk_forward_batch(f, tokens + t0, count,
                                        logits + (size_t)t0 * RF_NEMOCHONK_VOCAB, nullptr);
    }
    rf_nemochonk_forward_free(f);
    return RF_CHECK(ok);
}

/* A batch gives each token the bits it gets in a pass of its own, as speculative decoding's
 * check of a draft needs; so does a prefill pass of up to RF_BATCH_MAX tokens, for its last
 * token. In f32, the default. */
RF_TEST(a_batch_gives_each_token_the_bits_it_gets_alone)
{
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(m != nullptr);
    /* "The capital of France is" and llama.cpp's three next tokens (the golden dump's) */
    const int32_t tokens[] = {1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 3339};
    enum : uint32_t {
        N = sizeof tokens / sizeof tokens[0]
    };
    const size_t bytes = (size_t)N * RF_NEMOCHONK_VOCAB * sizeof(float);
    float *alone = calloc(1, bytes);
    float *other = calloc(1, bytes);
    if (alone == nullptr || other == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        free(other);
        free(alone);
        return;
    }
    if (logits_of(m, tokens, N, 1, alone)) {
        /* 0: a prefill of the first RF_BATCH_MAX, the last token alone */
        const uint32_t batches[] = {RF_BATCH_MAX, 3, 0};
        for (size_t b = 0; b < sizeof batches / sizeof batches[0]; b++) {
            memset(other, 0, bytes);
            if (!logits_of(m, tokens, N, batches[b], other)) {
                continue;
            }
            const uint32_t from = batches[b] == 0 ? N - 1 : 0;
            const size_t row = RF_NEMOCHONK_VOCAB * sizeof(float);
            for (uint32_t t = from; t < N; t++) {
                if (!RF_CHECK_MEM_EQ(other + (size_t)t * RF_NEMOCHONK_VOCAB,
                                     alone + (size_t)t * RF_NEMOCHONK_VOCAB, row)) {
                    printf("    batches of %u: token %u differs\n", batches[b], t);
                }
            }
        }
    }
    free(other);
    free(alone);
}

/*
 * A prefill pass of more than RF_BATCH_MAX tokens, on the matrix instructions, against batches
 * of RF_BATCH_MAX: the last token's argmax the same, its distribution within KL divergence
 * 1e-6 (the GEMMs take f16 inputs, and sum in another order). The prompt: the golden
 * one, then the model's own greedy tokens, PREFILL_TOKENS in all.
 */
RF_TEST(a_prefill_pass_matches_batches)
{
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(m != nullptr);
    enum : uint32_t {
        PROMPT = 6,
        PREFILL_TOKENS = 40
    };

    int32_t tokens[PREFILL_TOKENS] = {1, 2599, 9056, 1398, 10188, 1460};
    const struct rf_nemochonk_forward_options o = {.max_context = 64, .max_tokens = PREFILL_TOKENS};
    struct rf_nemochonk_forward *f = nullptr;
    RF_REQUIRE(RF_CHECK(rf_nemochonk_forward_create(m, &o, &f)));
    /* the greedy tokens: each a token's argmax, one pass a token */
    bool ok = rf_nemochonk_forward_prefill(f, tokens, PROMPT, nullptr, &tokens[PROMPT]);
    for (uint32_t t = PROMPT; t + 1 < PREFILL_TOKENS && ok; t++) {
        ok = rf_nemochonk_forward_token(f, tokens[t], nullptr, &tokens[t + 1]);
    }
    rf_nemochonk_forward_free(f);
    RF_REQUIRE(RF_CHECK(ok));
    float *want = calloc((size_t)PREFILL_TOKENS * RF_NEMOCHONK_VOCAB, sizeof *want);
    float *got = calloc(RF_NEMOCHONK_VOCAB, sizeof *got);
    if (want == nullptr || got == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        free(got);
        free(want);
        return;
    }
    int32_t got_next = -2;
    if (logits_of(m, tokens, PREFILL_TOKENS, RF_BATCH_MAX, want) &&
        RF_CHECK(rf_nemochonk_forward_create(m, &o, &f))) {
        ok = RF_CHECK(rf_nemochonk_forward_prefill(f, tokens, PREFILL_TOKENS, got, &got_next));
        rf_nemochonk_forward_free(f);
        const float *last = want + (size_t)(PREFILL_TOKENS - 1) * RF_NEMOCHONK_VOCAB;
        double worst = 0.0;
        int32_t want_next = 0;
        for (size_t i = 0; i < RF_NEMOCHONK_VOCAB; i++) {
            const double d = fabs((double)got[i] - (double)last[i]);
            worst = d > worst ? d : worst;
            want_next = last[i] > last[want_next] ? (int32_t)i : want_next;
        }
        const double kl = kl_divergence(last, got, RF_NEMOCHONK_VOCAB);
        printf("  prefill of %u tokens against batches: KL divergence %.3g, logits max "
               "|difference| %.3g, next %d / %d\n",
               PREFILL_TOKENS, kl, worst, got_next, want_next);
        RF_CHECK(ok);
        RF_CHECK_INT_EQ(got_next, want_next);
        /* 9.4e-9 with the Q8_0 and expert GEMMs, 9.8e-8 with the router's too, the next token
         * the same; a wrong decode, an expert picked otherwise, is orders of magnitude more */
        RF_CHECK(kl <= 1e-6);
    }
    free(got);
    free(want);
}

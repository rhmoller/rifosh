/*
 * Model and GPU tiers: the NemoChonk forward pass (rf_nemochonk_forward) against a golden dump
 * of llama.cpp's CPU backend (tools/golden.sh). The dump's prompt is fed token by token; every
 * intermediate tensor the pass traces is compared with llama.cpp's tensor of the same name,
 * block and token, and the greedy next token of each step must match.
 *
 * Three runs: each op fed llama.cpp's inputs (teacher forcing) with its input rounding, which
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
    size_t token; /* index within the step */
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

static void compare(void *ctx, const char *name, int layer, void *data, size_t count)
{
    struct run *r = ctx;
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

/* Feeds the dump's steps; checks every step's greedy token. */
static void run_golden(const struct rf_nemochonk_model *m, const struct golden *g, struct run *r,
                       bool rounding)
{
    struct rf_nemochonk_forward *f = nullptr;
    const struct rf_nemochonk_forward_options o = {
        .max_context = 64,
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
        for (size_t i = 0; i < g->input_tokens[step]; i++) {
            r->token = i;
            const bool last = i + 1 == g->input_tokens[step];
            if (!RF_CHECK(rf_nemochonk_forward_token(f, g->tokens[step][i], last ? logits : nullptr,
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
    run_golden(m, g, &r, true);
    print_stats("llama.cpp's rounding, each op fed llama.cpp's inputs", &r);
    RF_CHECK_UINT_EQ(r.n_names, 11);
    for (size_t i = 0; i < r.n_names; i++) {
        const struct name_stats *s = &r.names[i];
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
    run_golden(m, g, &r, true);
    print_stats("llama.cpp's rounding, free running", &r);
    check_experts(&r);
}

RF_TEST(forward_in_f32_picks_llama_cpp_tokens)
{
    const struct golden *g = load_golden();
    const struct rf_nemochonk_model *m = load_model();
    RF_REQUIRE(g != nullptr && m != nullptr);
    static struct run r = {.tight = 1e-2};
    run_golden(m, g, &r, false);
    print_stats("f32, free running", &r);
    check_experts(&r);
}

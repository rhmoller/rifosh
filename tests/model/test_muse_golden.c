/*
 * Model and GPU tiers: Muse Glimmer 1.5 30B forward pass (rf_muse_forward) against llama.cpp's
 * CPU golden dumps (tools/golden.sh), plus WMMA16 T=1..16 bit-invariance, prefill equivalence,
 * zero-copy SWA rewind, save/restore, clone, and DFlash-2 speculative verification equivalence.
 *
 * Needs RIFOSH_MUSE and RIFOSH_MUSE_GOLDEN_DIR (or RIFOSH_MUSE_SWA_GOLDEN_DIR with MUSE_SWA).
 * Optionally tests DFlash-2 when RIFOSH_MUSE_DFLASH is set.
 */

#include "golden.h"
#include "rf_gpu.h"
#include "rf_muse.h"
#include "rf_muse_forward.h"
#ifndef MUSE_SWA
#include "rf_muse_spec.h"
#include "rf_spec.h"
#include <hip/hip_runtime_api.h>
#include <string.h>
#endif
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef MUSE_SWA
enum {
    MAX_NAMES = 24
};

struct name_stats {
    const char *name;
    size_t compared;
    size_t missing;
    double worst;
    char where[64];
    size_t above;
};

struct run {
    const struct golden *g;
    int step;
    size_t first;
    uint32_t pass;
    size_t token;
    struct name_stats names[MAX_NAMES];
    size_t n_names;
    float *host;
    bool force;
    double worst_kl;
    double tight;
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
        return nullptr;
    }
    const size_t column = columns == 1 ? 0 : r->token;
    return (const uint8_t *)t->data + column * count * sizeof(float);
}

static void on_trace(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    (void)nth;
    struct run *r = ctx;
    const uint32_t tokens =
        strcmp(name, "result_output") == 0 && r->pass > RF_MUSE_BATCH_MAX ? 1 : r->pass;
    const size_t per = count / tokens;
    struct name_stats *s = stats_for(r, name);
    if (s == nullptr) {
        return;
    }
    for (uint32_t ti = 0; ti < tokens; ti++) {
        r->token = r->first + r->pass - tokens + ti;
        struct rf_tensor t = {0};
        const void *want = golden_column(r, name, layer, per, &t, s);
        if (want == nullptr ||
            !RF_HIP_CHECK(hipMemcpy(r->host, (float *)data + (size_t)ti * per, per * sizeof(float),
                                    hipMemcpyDeviceToHost))) {
            rf_tensor_free(&t);
            continue;
        }
        s->compared++;
        if (r->force) {
            (void)RF_HIP_CHECK(hipMemcpy((float *)data + (size_t)ti * per, want,
                                         per * sizeof(float), hipMemcpyHostToDevice));
        }
        const float *g = want;
        double err2 = 0.0;
        double ref2 = 0.0;
        for (size_t i = 0; i < per; i++) {
            const double d = (double)r->host[i] - (double)g[i];
            err2 += d * d;
            ref2 += (double)g[i] * (double)g[i];
        }
        const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
        if (strcmp(name, "result_output") == 0) {
            const double kl = kl_divergence(g, r->host, per);
            if (kl > r->worst_kl) {
                r->worst_kl = kl;
            }
        }
        s->above += rel > r->tight;
        if (!(rel <= s->worst)) {
            s->worst = rel;
            (void)snprintf(s->where, sizeof s->where, "step %d token %zu layer %d", r->step,
                           r->token, layer);
        }
        rf_tensor_free(&t);
    }
}

static void print_stats(const char *title, const struct run *r)
{
    printf("  %s\n", title);
    for (size_t i = 0; i < r->n_names; i++) {
        const struct name_stats *s = &r->names[i];
        if (s->compared == 0) {
            continue;
        }
        printf("    %-20s %4zu compared  %3zu above %.0e  worst rel err %.3g  (%s)\n", s->name,
               s->compared, s->above, r->tight, s->worst, s->where);
    }
    if (r->worst_kl > 0.0) {
        printf("    result_output worst KL(golden || ours): %.3g\n", r->worst_kl);
    }
}
#endif

static struct rf_muse_model *g_model = nullptr;

static void free_model(void)
{
    rf_muse_free(g_model);
    g_model = nullptr;
}

static const struct rf_muse_model *require_muse(void)
{
    if (g_model != nullptr) {
        return g_model;
    }
    const char *path = getenv("RIFOSH_MUSE");
    if (path == nullptr || path[0] == '\0') {
        RF_SKIP("set RIFOSH_MUSE to Muse-Glimmer-1.5-30B-NVFP4.gguf");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU available");
    }
    char error[256] = {0};
    struct rf_muse_model *m = nullptr;
    if (!rf_muse_load(path, &m, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "rf_muse_load(%s): %s", path, error);
        return nullptr;
    }
    const char *dflash_path = getenv("RIFOSH_MUSE_DFLASH");
    if (dflash_path != nullptr && dflash_path[0] != '\0' &&
        !rf_muse_load_dflash(m, dflash_path, error, sizeof error)) {
        rf_muse_free(m);
        rf_test_fail(__FILE__, __LINE__, "rf_muse_load_dflash(%s): %s", dflash_path, error);
        return nullptr;
    }
    g_model = m;
    (void)atexit(free_model);
    return g_model;
}

static void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (p == nullptr) {
        abort();
    }
    return p;
}

#ifndef MUSE_SWA
static size_t float_bits_diffs(const float *a, const float *b, size_t n)
{
    size_t diffs = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua = 0;
        uint32_t ub = 0;
        memcpy(&ua, &a[i], sizeof ua);
        memcpy(&ub, &b[i], sizeof ub);
        if (ua != ub) {
            diffs++;
        }
    }
    return diffs;
}
static void run_golden_pass(const struct golden *g, const struct rf_muse_model *m, bool force,
                            bool llama_rounding, double max_rel, const char *title)
{
    float *host = xcalloc((size_t)RF_MUSE_VOCAB, sizeof *host);

    struct run r = {
        .g = g,
        .host = host,
        .force = force,
        .tight = max_rel,
    };

    uint32_t total_toks = 0;
    for (int step = 0; step < g->steps; step++) {
        total_toks += (uint32_t)g->input_tokens[step];
    }
    const struct rf_muse_forward_options opt = {
        .max_context = total_toks + 32,
        .llama_rounding = llama_rounding,
        .trace = on_trace,
        .trace_ctx = &r,
    };
    struct rf_muse_forward *f = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &opt, &f));

    for (int step = 0; step < g->steps; step++) {
        r.step = step;
        const size_t n = g->input_tokens[step];
        int32_t argmax = -1;
        for (size_t off = 0; off < n;) {
            const size_t rem = n - off;
            const uint32_t chunk = rem > RF_MUSE_PREFILL_MAX ? RF_MUSE_PREFILL_MAX : (uint32_t)rem;
            r.first = off;
            r.pass = chunk;
            const bool is_last = off + chunk == n;
            if (chunk <= RF_MUSE_BATCH_MAX && n <= RF_MUSE_BATCH_MAX) {
                int32_t picks[RF_MUSE_BATCH_MAX] = {0};
                RF_REQUIRE(rf_muse_forward_batch(f, g->tokens[step] + off, chunk, nullptr,
                                                 is_last ? picks : nullptr));
                if (is_last) {
                    argmax = picks[chunk - 1];
                }
            } else {
                RF_REQUIRE(rf_muse_forward_prompt(f, g->tokens[step] + off, chunk, nullptr,
                                                  is_last ? &argmax : nullptr));
            }
            off += chunk;
        }
        RF_CHECK_INT_EQ(argmax, (int32_t)g->next_token[step]);
    }
    print_stats(title, &r);

    for (size_t i = 0; i < r.n_names; i++) {
        if (r.names[i].compared > 0) {
            RF_CHECK(r.names[i].worst <= max_rel);
        }
    }

    rf_muse_forward_free(f);
    free(host);
}

RF_TEST(golden_teacher_forced)
{
    const struct golden *g = require_golden_from("RIFOSH_MUSE_GOLDEN_DIR", "Muse Glimmer golden");
    const struct rf_muse_model *m = require_muse();
    if (g == nullptr || m == nullptr) {
        return;
    }
    run_golden_pass(g, m, true, true, 5e-4, "teacher-forced (--llama-rounding)");
}

RF_TEST(golden_free_running)
{
    const struct golden *g = require_golden_from("RIFOSH_MUSE_GOLDEN_DIR", "Muse Glimmer golden");
    const struct rf_muse_model *m = require_muse();
    if (g == nullptr || m == nullptr) {
        return;
    }
    run_golden_pass(g, m, false, true, 5e-2, "free-running (--llama-rounding)");
}

static void run_wmma16_checks(struct rf_muse_forward *f, const struct golden *g, size_t n_prompt,
                              float *logits_seq, float *logits_batch, float *logits_chk)
{
    /* Run prompt token-by-token on sequence 0. */
    int32_t tok_seq = -1;
    for (size_t i = 0; i < n_prompt; i++) {
        RF_REQUIRE(rf_muse_forward_token(f, g->tokens[0][i],
                                         i + 1 == n_prompt ? logits_seq : nullptr,
                                         i + 1 == n_prompt ? &tok_seq : nullptr));
    }
    RF_CHECK_INT_EQ(tok_seq, (int32_t)g->next_token[0]);

    /* Run prompt as a single batch on sequence 1. */
    RF_REQUIRE(rf_muse_forward_use(f, 1));
    int32_t picks_batch[RF_MUSE_BATCH_MAX] = {0};
    RF_REQUIRE(
        rf_muse_forward_batch(f, g->tokens[0], (uint32_t)n_prompt, logits_batch, picks_batch));
    RF_CHECK_INT_EQ(picks_batch[n_prompt - 1], tok_seq);

    /* Every single logit bit of the last token must be 100% bit-identical! */
    const float *last_batch = logits_batch + (n_prompt - 1) * RF_MUSE_VOCAB;
    const size_t bit_diffs = float_bits_diffs(logits_seq, last_batch, RF_MUSE_VOCAB);
    printf("  WMMA16 T=%zu vs T=1 bit diffs: %zu / %u\n", n_prompt, bit_diffs,
           (unsigned)RF_MUSE_VOCAB);
    RF_CHECK_UINT_EQ(bit_diffs, 0U);

    /* Test zero-copy rewind on sequence 1: rewind to n_prompt - 2, then re-feed last 2 tokens. */
    RF_REQUIRE(rf_muse_forward_rewind(f, (uint32_t)(n_prompt - 2)));
    RF_CHECK_UINT_EQ(rf_muse_forward_position(f), (uint32_t)(n_prompt - 2));
    int32_t picks2[2] = {0};
    RF_REQUIRE(rf_muse_forward_batch(f, g->tokens[0] + n_prompt - 2, 2, logits_batch, picks2));
    RF_CHECK_INT_EQ(picks2[1], tok_seq);
    RF_CHECK_UINT_EQ(float_bits_diffs(logits_seq, logits_batch + RF_MUSE_VOCAB, RF_MUSE_VOCAB), 0U);

    /* Test save/restore and clone. */
    RF_REQUIRE(rf_muse_forward_save(f, 0));
    int32_t next1 = -1;
    RF_REQUIRE(rf_muse_forward_token(f, tok_seq, logits_chk, &next1));
    RF_CHECK_INT_EQ(next1, (int32_t)g->next_token[1]);
    RF_REQUIRE(rf_muse_forward_restore(f, 0));
    RF_CHECK_UINT_EQ(rf_muse_forward_position(f), (uint32_t)n_prompt);
    RF_REQUIRE(rf_muse_forward_use(f, 0));
    RF_REQUIRE(rf_muse_forward_clone(f, 1));
    int32_t next1_clone = -1;
    RF_REQUIRE(rf_muse_forward_token(f, tok_seq, nullptr, &next1_clone));
    RF_CHECK_INT_EQ(next1_clone, next1);

    /* Test prefill path agrees on greedy next token. */
    RF_REQUIRE(rf_muse_forward_reset(f));
    int32_t next_pf = -1;
    RF_REQUIRE(rf_muse_forward_prompt(f, g->tokens[0], n_prompt, nullptr, &next_pf));
    RF_CHECK_INT_EQ(next_pf, (int32_t)g->next_token[0]);
}

RF_TEST(wmma16_batch_invariance_and_state)
{
    const struct golden *g = require_golden_from("RIFOSH_MUSE_GOLDEN_DIR", "Muse Glimmer golden");
    const struct rf_muse_model *m = require_muse();
    if (g == nullptr || m == nullptr) {
        return;
    }
    const size_t n_prompt = g->input_tokens[0];
    RF_REQUIRE(n_prompt >= 4 && n_prompt <= RF_MUSE_BATCH_MAX);

    const struct rf_muse_forward_options opt = {
        .max_context = 128,
        .rewind = true,
        .snapshot = true,
        .sequences = 2,
    };
    struct rf_muse_forward *f = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &opt, &f));

    float *logits_seq = xcalloc((size_t)RF_MUSE_VOCAB, sizeof *logits_seq);
    float *logits_batch = xcalloc((size_t)n_prompt * RF_MUSE_VOCAB, sizeof *logits_batch);
    float *logits_chk = xcalloc((size_t)RF_MUSE_VOCAB, sizeof *logits_chk);
    run_wmma16_checks(f, g, n_prompt, logits_seq, logits_batch, logits_chk);
    free(logits_chk);
    free(logits_batch);
    free(logits_seq);
    rf_muse_forward_free(f);
}

struct spec_rec {
    int32_t *out;
    size_t n;
    size_t cap;
};

static bool emit_record(void *ctx, int32_t token)
{
    struct spec_rec *r = ctx;
    if (r->n < r->cap) {
        r->out[r->n++] = token;
    }
    return true;
}

RF_TEST(dflash_speculative_equivalence)
{
    const struct golden *g = require_golden_from("RIFOSH_MUSE_GOLDEN_DIR", "Muse Glimmer golden");
    const struct rf_muse_model *m = require_muse();
    if (g == nullptr || m == nullptr) {
        return;
    }
    if (m->dflash == nullptr) {
        RF_SKIP("set RIFOSH_MUSE_DFLASH to test DFlash-2 speculative decoding");
    }
    const size_t n_prompt = g->input_tokens[0];
    enum {
        GEN = 32
    };

    /* 1. Plain greedy reference (WMMA16 speculative regime, token-by-token). */
    const struct rf_muse_forward_options opt_plain = {
        .max_context = 256,
        .rewind = true,
    };
    struct rf_muse_forward *fp = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &opt_plain, &fp));
    int32_t plain_toks[GEN];
    int32_t cur = -1;
    for (size_t i = 0; i < n_prompt; i++) {
        RF_REQUIRE(rf_muse_forward_token(fp, g->tokens[0][i], nullptr,
                                         i + 1 == n_prompt ? &cur : nullptr));
    }
    plain_toks[0] = cur;
    for (int i = 1; i < GEN; i++) {
        RF_REQUIRE(rf_muse_forward_token(fp, cur, nullptr, &cur));
        plain_toks[i] = cur;
    }
    rf_muse_forward_free(fp);

    /* 2. DFlash-2 speculative greedy (pruned 40K head). */
    const struct rf_muse_forward_options opt_df = {
        .max_context = 256,
        .drafter = true,
        .rewind = true,
    };
    struct rf_muse_forward *fd = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &opt_df, &fd));
    struct rf_spec_model sm = {0};
    RF_REQUIRE(rf_muse_spec_model(fd, &sm));
    int32_t spec_toks[GEN] = {0};
    struct spec_rec rec = {.out = spec_toks, .n = 0, .cap = GEN};
    struct rf_spec_stats st = {0};
    RF_REQUIRE(rf_spec_run(&sm, g->tokens[0], n_prompt, GEN, RF_MUSE_SPEC_DFLASH_N_DRAFT, 0.0f,
                           nullptr, emit_record, &rec, &st));
    printf("  DFlash-2 (pruned 40K): generated=%zu rounds=%u drafted=%u accepted=%u "
           "(%.2f tok/round)\n",
           rec.n, st.rounds, st.drafted, st.accepted,
           st.rounds > 0 ? (double)rec.n / (double)st.rounds : 0.0);
    RF_CHECK_UINT_EQ(rec.n, (size_t)GEN);
    for (int i = 0; i < GEN; i++) {
        RF_CHECK_INT_EQ(spec_toks[i], plain_toks[i]);
    }
    RF_CHECK(st.accepted > 0);
    rf_muse_forward_free(fd);
}

#else

static void check_swa_step_logits(const struct golden *g, int step, const float *logits,
                                  double *worst_rel, double *worst_kl)
{
    const struct entry *e = golden_find(g, step, "result_output");
    if (e == nullptr) {
        return;
    }
    struct rf_tensor t = {0};
    if (!RF_CHECK(golden_load(g, e, &t))) {
        return;
    }
    if (t.count >= RF_MUSE_VOCAB) {
        const float *want = (const float *)t.data + (t.count - RF_MUSE_VOCAB);
        double err2 = 0.0;
        double ref2 = 0.0;
        for (size_t i = 0; i < RF_MUSE_VOCAB; i++) {
            const double d = (double)logits[i] - (double)want[i];
            err2 += d * d;
            ref2 += (double)want[i] * (double)want[i];
        }
        const double rel = sqrt(err2 / (ref2 > 0.0 ? ref2 : 1.0));
        const double kl = kl_divergence(want, logits, RF_MUSE_VOCAB);
        if (rel > *worst_rel) {
            *worst_rel = rel;
        }
        if (kl > *worst_kl) {
            *worst_kl = kl;
        }
    }
    rf_tensor_free(&t);
}

RF_TEST(golden_swa_long_prompt)
{
    const struct golden *g =
        require_golden_from("RIFOSH_MUSE_SWA_GOLDEN_DIR", "Muse Glimmer SWA golden (>2048 tokens)");
    const struct rf_muse_model *m = require_muse();
    if (g == nullptr || m == nullptr) {
        return;
    }

    uint32_t total = 0;
    for (int step = 0; step < g->steps; step++) {
        total += (uint32_t)g->input_tokens[step];
    }
    const struct rf_muse_forward_options opt = {
        .max_context = total + 32,
        .rewind = true,
    };
    struct rf_muse_forward *f = nullptr;
    RF_REQUIRE(rf_muse_forward_create(m, &opt, &f));

    float *logits = xcalloc((size_t)RF_MUSE_VOCAB, sizeof *logits);
    double worst_rel = 0.0;
    double worst_kl = 0.0;
    for (int step = 0; step < g->steps; step++) {
        int32_t next = -1;
        const bool ok =
            g->input_tokens[step] == 1
                ? rf_muse_forward_token(f, g->tokens[step][0], logits, &next)
                : rf_muse_forward_prompt(f, g->tokens[step], g->input_tokens[step], logits, &next);
        if (!RF_CHECK(ok)) {
            break;
        }
        RF_CHECK_INT_EQ(next, (int32_t)g->next_token[step]);
        check_swa_step_logits(g, step, logits, &worst_rel, &worst_kl);
    }
    printf("  SWA long prompt (>2048 tokens, WMMA prefill+decode): worst rel err %.3g, "
           "worst KL(golden || ours) %.3g\n",
           worst_rel, worst_kl);
    RF_CHECK(worst_rel < 1e-1);
    RF_CHECK(worst_kl < 5e-2);

    free(logits);
    rf_muse_forward_free(f);
}

#endif

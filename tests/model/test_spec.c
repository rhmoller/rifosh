/*
 * Model and GPU tiers: speculative decoding with the DSpark drafter (rf_inkling_spec.h) emits
 * exactly the tokens of plain greedy decoding, for every draft length, and the drafter's guesses
 * are accepted often enough to show that it reads the target's features right (a broken drafter is
 * accepted almost never).
 *
 * Needs RIFOSH_MODEL, RIFOSH_DRAFT (the dspark GGUF) and a GPU. Labels: model, gpu.
 */

#include "rf_gpu.h"
#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_spec.h"
#include "rf_ops.h"
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    STEPS = 48,
    CONTEXT = 128
};

/* rf_spec_run over the target and drafter (rf_inkling_spec_model): greedy, or with a sampler,
 * which spec_sample needs. */
static bool spec_run(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                     const int32_t *tokens, size_t n_tokens, uint32_t steps, uint32_t n_draft,
                     float p_min, const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                     struct rf_spec_stats *stats)
{
    struct rf_inkling_spec k = {.f = f, .d = d};
    struct rf_spec_model m;
    *stats = (struct rf_spec_stats){0};
    return rf_inkling_spec_model(&k, &m) &&
           rf_spec_run(&m, tokens, n_tokens, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

static bool spec_generate(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                          const int32_t *tokens, size_t n_tokens, uint32_t steps, uint32_t n_draft,
                          float p_min, rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    return spec_run(f, d, tokens, n_tokens, steps, n_draft, p_min, nullptr, emit, ctx, stats);
}

static bool spec_sample(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                        const int32_t *tokens, size_t n_tokens, uint32_t steps, uint32_t n_draft,
                        float p_min, const struct rf_spec_sampler *sampler, rf_emit_fn emit,
                        void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    return sampler != nullptr &&
           spec_run(f, d, tokens, n_tokens, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

/* "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using
 * quicksort.\"\"\"\n", tokenized by llama.cpp. Code is what the drafter predicts well. */
static const int32_t prompt[] = {1719,   157021, 2227,   7,      4754,   8,      25,     198,
                                 149862, 172706, 32690,  149878, 150299, 149879, 150920, 149881,
                                 160218, 150410, 150151, 157021, 2227,   13,     70646,  198};
enum {
    PROMPT = sizeof prompt / sizeof prompt[0]
};

static const struct rf_inkling_model *target(void)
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
        exit(1);
    }
    return model;
}

static const struct rf_inkling_draft_model *drafter(void)
{
    static struct rf_inkling_draft_model *model = nullptr;
    if (model != nullptr) {
        return model;
    }
    const char *path = getenv("RIFOSH_DRAFT");
    if (path == nullptr || *path == '\0') {
        RF_SKIP("RIFOSH_DRAFT is not set");
    }
    (void)target();
    char error[256] = "";
    if (!rf_inkling_draft_model_load(path, &model, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading %s: %s", path, error);
        exit(1);
    }
    return model;
}

static void must(bool ok, const char *what)
{
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s failed", what);
        exit(1);
    }
}

static struct rf_inkling_forward *create_target(bool features)
{
    const struct rf_inkling_forward_options o = {.max_context = CONTEXT,
                                                 .features = features,
                                                 .feature_visits = {5, 23, 41, RF_INKLING_VISITS}};
    struct rf_inkling_forward *f = nullptr;
    must(rf_inkling_forward_create(target(), &o, &f), "rf_inkling_forward_create");
    return f;
}

/* Plain greedy decoding, one token at a time. */
static void greedy(int32_t *out)
{
    struct rf_inkling_forward *f = create_target(false);
    int32_t ids[RF_BATCH_MAX] = {0};
    int32_t next = 0;
    for (uint32_t at = 0; at < PROMPT; at += RF_BATCH_MAX) {
        const uint32_t n = PROMPT - at < RF_BATCH_MAX ? PROMPT - at : RF_BATCH_MAX;
        must(rf_inkling_forward_batch(f, prompt + at, n, nullptr, ids), "prompt");
        next = ids[n - 1];
    }
    for (int i = 0; i < STEPS; i++) {
        out[i] = next;
        must(rf_inkling_forward_batch(f, &next, 1, nullptr, &next), "decode");
    }
    rf_inkling_forward_free(f);
}

struct collected {
    int32_t tokens[STEPS];
    uint32_t n;
};

static bool collect(void *ctx, int32_t token)
{
    struct collected *c = ctx;
    if (c->n < STEPS) {
        c->tokens[c->n] = token;
    }
    c->n++;
    return true;
}

static struct rf_spec_stats speculate(uint32_t n_draft, float p_min, struct collected *out)
{
    struct rf_inkling_forward *f = create_target(true);
    struct rf_inkling_draft *d = nullptr;
    must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
    struct rf_spec_stats stats;
    *out = (struct collected){0};
    must(spec_generate(f, d, prompt, PROMPT, STEPS, n_draft, p_min, collect, out, &stats),
         "spec_generate");
    rf_inkling_draft_free(d);
    rf_inkling_forward_free(f);
    return stats;
}

RF_TEST(speculative_decoding_gives_the_greedy_tokens)
{
    (void)drafter();
    int32_t want[STEPS];
    greedy(want);
    /* 1, 3, 5, 7 drafts a round; then 7 with p_min, which drafts fewer, and with 1 */
    static const uint32_t drafts[] = {1, 3, 5, 7, 7, 7};
    static const float p_mins[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 1.0f};
    for (size_t run = 0; run < sizeof drafts / sizeof drafts[0]; run++) {
        const uint32_t n_draft = drafts[run];
        const float p_min = p_mins[run];
        struct collected got;
        const struct rf_spec_stats s = speculate(n_draft, p_min, &got);
        RF_CHECK_UINT_EQ(got.n, STEPS);
        for (uint32_t i = 0; i < STEPS && i < got.n; i++) {
            if (got.tokens[i] != want[i]) {
                rf_test_fail(__FILE__, __LINE__, "n_draft %u: token %u is %d, want %d", n_draft, i,
                             got.tokens[i], want[i]);
                break;
            }
        }
        /* every round emits its accepted drafts and the target's next token, except that the
         * last round may end on its drafts */
        RF_CHECK(s.rounds + s.accepted == STEPS - 1 || s.rounds + s.accepted == STEPS);
        RF_CHECK(s.accepted <= s.drafted);
        printf("n_draft %u, p_min %.1f: %u rounds, %u of %u drafts accepted (%.0f%%)\n", n_draft,
               (double)p_min, s.rounds, s.accepted, s.drafted,
               100.0 * s.accepted / (s.drafted > 0 ? s.drafted : 1));
        if (p_min == 1.0f) {
            RF_CHECK(s.drafted < 8); /* only drafts whose probability rounds to 1 */
            RF_CHECK(s.skipped > 0); /* the drafter makes nothing, so it is left out */
        } else if (p_min > 0.0f) {
            RF_CHECK(s.drafted < s.rounds * n_draft);
        }
    }
}

/* Collects up to `stop_after` tokens, then asks to stop. */
struct stopping {
    int32_t tokens[STEPS];
    uint32_t n;
    uint32_t stop_after;
};

static bool collect_until(void *ctx, int32_t token)
{
    struct stopping *c = ctx;
    c->tokens[c->n++] = token;
    return c->n < c->stop_after;
}

/*
 * What a server does across requests: generation stops early (a stop token, a stop string),
 * and the next request continues from what the target and the drafter hold. Stopped anywhere,
 * at a token of the target's own or at a draft inside a pass, the continuation gives the same
 * tokens as one uninterrupted run.
 */
RF_TEST(stopping_and_going_on_gives_the_same_tokens)
{
    (void)drafter();
    int32_t want[STEPS];
    greedy(want);
    static const uint32_t stops[] = {1, 2, 9, 17, 40};
    for (size_t i = 0; i < sizeof stops / sizeof stops[0]; i++) {
        struct rf_inkling_forward *f = create_target(true);
        struct rf_inkling_draft *d = nullptr;
        must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
        struct rf_spec_stats st;
        struct stopping got = {.stop_after = stops[i]};
        must(spec_generate(f, d, prompt, PROMPT, STEPS, 7, 0.0f, collect_until, &got, &st),
             "first part");
        RF_CHECK_UINT_EQ(got.n, stops[i]);
        /* the target and the drafter hold the prompt and all but the last emitted token */
        RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), PROMPT + got.n - 1);
        RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), rf_inkling_forward_position(f));
        /* go on, with the last one as the prompt */
        const uint32_t first = got.n;
        got.stop_after = STEPS;
        must(spec_generate(f, d, got.tokens + first - 1, 1, STEPS - first, 7, 0.0f, collect_until,
                           &got, &st),
             "the rest");
        RF_CHECK_UINT_EQ(got.n, STEPS);
        for (uint32_t k = 0; k < got.n; k++) {
            if (got.tokens[k] != want[k]) {
                rf_test_fail(__FILE__, __LINE__, "stopped after %u: token %u is %d, want %d",
                             stops[i], k, got.tokens[k], want[k]);
                break;
            }
        }
        rf_inkling_draft_free(d);
        rf_inkling_forward_free(f);
    }
}

/* Both models are on the device and not also resident from their files: the kernel could not
 * take them back when the runtime had pinned the mappings to copy from them. */
RF_TEST(the_files_are_not_resident_after_the_copy)
{
    (void)drafter();
    const size_t resident = rf_test_resident_file_bytes();
    printf("  %zu MiB of files resident, %zu MiB on the device\n", resident >> 20,
           target()->device_size >> 20);
    RF_CHECK(resident < target()->device_size / 8);
}

RF_TEST(the_drafter_is_usually_right)
{
    (void)drafter();
    struct collected got;
    const struct rf_spec_stats s = speculate(3, 0.0f, &got);
    /* llama.cpp's DSpark keeps 85 of 124 3-token drafts on this prompt (128 tokens), rifosh
     * 86 of 125; a drafter that reads its inputs wrong keeps a few percent */
    RF_CHECK(s.drafted > 0 && (double)s.accepted / s.drafted >= 0.5);
}

/* A prefill pass's features injected at once (one wait) and 8 at a time: the same drafts. */
RF_TEST(a_pass_injected_at_once_drafts_as_eight_at_a_time)
{
    enum {
        PASS = 20
    };
    static_assert((size_t)PASS <= (size_t)PROMPT && (size_t)PASS % RF_INKLING_DRAFT_BLOCK != 0);
    struct rf_inkling_forward *f = create_target(true);
    must(rf_inkling_forward_prefill(f, prompt, PASS, nullptr, nullptr), "prefill");
    const float *features = rf_inkling_forward_features(f);
    int32_t drafts[2][RF_INKLING_DRAFT_BLOCK] = {0};
    uint32_t made[2] = {0};
    for (int once = 0; once < 2; once++) {
        struct rf_inkling_draft *d = nullptr;
        must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
        const uint32_t step = once != 0 ? PASS : RF_INKLING_DRAFT_BLOCK;
        for (uint32_t t0 = 0; t0 < PASS; t0 += step) {
            const uint32_t n = PASS - t0 < step ? PASS - t0 : step;
            RF_CHECK(rf_inkling_draft_inject(
                d, features + (size_t)t0 * RF_INKLING_FEATURES * RF_INKLING_HIDDEN, n));
        }
        RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), PASS);
        RF_CHECK(rf_inkling_draft_block(d, prompt[PASS], RF_INKLING_DRAFT_BLOCK - 1, 0.0f,
                                        drafts[once], &made[once]));
        rf_inkling_draft_free(d);
    }
    RF_CHECK_UINT_EQ(made[1], made[0]);
    for (uint32_t i = 0; i < made[0] && i < made[1]; i++) {
        RF_CHECK_UINT_EQ((uint32_t)drafts[1][i], (uint32_t)drafts[0][i]);
    }
    rf_inkling_forward_free(f);
}

/*
 * A block drafts wherever a long context's reply has got to. Its attention's scratch is for the
 * whole context, and fewer keys can take more of it (rf_inkling_draft_attention_partials): a
 * reply failed at token 39681 of a 131072-token context. The keys of a block are those before
 * it and its own, here every whole count of the attention's chunks and one over.
 */
RF_TEST(a_block_drafts_at_every_length_of_a_long_context)
{
    enum {
        LONG = 131072,
        CHUNK = 256
    };
    struct rf_inkling_draft *d = nullptr;
    must(rf_inkling_draft_create(drafter(), target(), LONG, &d), "rf_inkling_draft_create");
    int32_t drafts[RF_INKLING_DRAFT_BLOCK] = {0};
    uint32_t made = 0;
    uint32_t failed = 0;
    uint32_t first = 0;
    for (uint32_t keys = CHUNK; keys <= LONG; keys += CHUNK) {
        for (uint32_t over = 0; over < 2 && keys + over <= LONG; over++) {
            const uint32_t pos = keys + over - RF_INKLING_DRAFT_BLOCK;
            must(rf_inkling_draft_seek(d, pos), "rf_inkling_draft_seek");
            if (!rf_inkling_draft_block(d, 1000, RF_INKLING_DRAFT_BLOCK - 1, 0.0f, drafts, &made)) {
                first = failed == 0 ? pos : first;
                failed++;
            }
        }
    }
    RF_CHECK_UINT_EQ(failed, 0);
    RF_CHECK_UINT_EQ(first, 0); /* (the first position that failed) */
    rf_inkling_draft_free(d);
}

RF_TEST(the_drafter_refuses_bad_calls)
{
    struct rf_inkling_draft *d = nullptr;
    must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
    int32_t drafts[RF_INKLING_DRAFT_BLOCK];
    uint32_t made = 0;
    RF_CHECK(!rf_inkling_draft_block(d, 1000, 3, 0.0f, drafts, &made)); /* nothing injected yet */
    struct rf_inkling_forward *f = create_target(true);
    must(rf_inkling_forward_batch(f, prompt, 5, nullptr, nullptr), "prompt");
    RF_CHECK(rf_inkling_draft_inject(d, rf_inkling_forward_features(f), 5));
    RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), 5);
    RF_CHECK(!rf_inkling_draft_block(d, 1000, 0, 0.0f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, 1000, RF_INKLING_DRAFT_BLOCK, 0.0f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, -1, 3, 0.0f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, RF_INKLING_VOCAB, 3, 0.0f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, 1000, 3, -0.1f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, 1000, 3, 1.5f, drafts, &made));
    RF_CHECK(!rf_inkling_draft_block(d, 1000, 3, 0.0f, drafts, nullptr));
    RF_CHECK(!rf_inkling_draft_inject(d, rf_inkling_forward_features(f), 0));
    RF_CHECK(!rf_inkling_draft_inject(d, rf_inkling_forward_features(f),
                                      CONTEXT - 4)); /* one too many */
    RF_CHECK(rf_inkling_draft_block(d, 1000, 3, 0.0f, drafts, &made));
    RF_CHECK_UINT_EQ(made, 3);
    for (int i = 0; i < 3; i++) {
        RF_CHECK(drafts[i] >= 0 && drafts[i] < RF_INKLING_VOCAB);
    }
    RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), 5); /* a block injects nothing */
    rf_inkling_draft_reset(d);
    RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), 0);
    rf_inkling_forward_free(f);
    rf_inkling_draft_free(d);
    struct rf_inkling_draft_model *wrong = nullptr;
    char error[256] = "";
    RF_CHECK(!rf_inkling_draft_model_load(getenv("RIFOSH_MODEL"), &wrong, error, sizeof error));
    RF_CHECK(strstr(error, "dflash") != nullptr);
}

/* Warm enough that 48 tokens of code are not the greedy ones. */
static const struct rf_sample_params sampling = {.temperature = 1.5f, .top_p = 0.95f, .top_k = 40};

static int32_t pick(void *ctx, float *logits)
{
    struct rf_sampler *s = ctx;
    const int32_t token = rf_sample(s, logits);
    rf_sampler_accept(s, token);
    return token;
}

static float *rows_of_logits(void)
{
    static float *rows = nullptr;
    if (rows == nullptr) {
        rows = malloc((size_t)RF_BATCH_MAX * RF_INKLING_VOCAB * sizeof *rows);
        must(rows != nullptr, "malloc");
    }
    return rows;
}

/* Plain sampled decoding, one token at a time. */
static void sampled(uint64_t seed, int32_t *out)
{
    struct rf_inkling_forward *f = create_target(false);
    struct rf_sampler s;
    must(rf_sampler_init(&s, RF_INKLING_VOCAB, sampling, seed), "rf_sampler_init");
    float *logits = rows_of_logits();
    /* the prompt as the loop feeds it: a prefill pass has other bits than batches */
    must(rf_inkling_forward_prefill(f, prompt, PROMPT, logits, nullptr), "prompt");
    for (int i = 0; i < STEPS; i++) {
        out[i] = pick(&s, logits);
        must(rf_inkling_forward_batch(f, &out[i], 1, logits, nullptr), "decode");
    }
    rf_sampler_free(&s);
    rf_inkling_forward_free(f);
}

/*
 * Drafting while sampling gives the tokens of plain sampling with the same seed: the sampler
 * picks each token from the logits it has alone, and a draft is kept only where it is the pick.
 * For several draft lengths, and stopped (at the target's token or at a draft) and gone on.
 */
RF_TEST(sampled_speculation_gives_the_sampled_tokens)
{
    (void)drafter();
    static const uint32_t drafts[] = {1, 3, RF_INKLING_DRAFT_BLOCK - 1, 7, 7, 7};
    static const uint32_t stops[] = {STEPS, STEPS, STEPS, 1, 9, 22};
    uint32_t accepted = 0;
    uint32_t refused = 0;
    for (uint64_t seed = 1; seed <= 2; seed++) {
        int32_t want[STEPS];
        sampled(seed, want);
        for (size_t run = 0; run < sizeof drafts / sizeof drafts[0]; run++) {
            struct rf_inkling_forward *f = create_target(true);
            struct rf_inkling_draft *d = nullptr;
            must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d),
                 "rf_inkling_draft_create");
            struct rf_sampler s;
            must(rf_sampler_init(&s, RF_INKLING_VOCAB, sampling, seed), "rf_sampler_init");
            const struct rf_spec_sampler sampler = {
                .pick = pick, .ctx = &s, .logits = rows_of_logits()};
            struct rf_spec_stats st;
            struct stopping got = {.stop_after = stops[run]};
            must(spec_sample(f, d, prompt, PROMPT, STEPS, drafts[run], 0.0f, &sampler,
                             collect_until, &got, &st),
                 "spec_sample");
            RF_CHECK_UINT_EQ(got.n, stops[run]);
            RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), PROMPT + got.n - 1);
            RF_CHECK_UINT_EQ(rf_inkling_draft_position(d), rf_inkling_forward_position(f));
            accepted += st.accepted;
            refused += st.drafted - st.accepted;
            if (got.n < STEPS) { /* the rest, from what the target and the sampler hold */
                const uint32_t first = got.n;
                got.stop_after = STEPS;
                must(spec_sample(f, d, got.tokens + first - 1, 1, STEPS - first, drafts[run], 0.0f,
                                 &sampler, collect_until, &got, &st),
                     "the rest");
            }
            RF_CHECK_UINT_EQ(got.n, STEPS);
            for (uint32_t k = 0; k < got.n && k < STEPS; k++) {
                if (got.tokens[k] != want[k]) {
                    rf_test_fail(__FILE__, __LINE__, "seed %u, run %u: token %u is %d, want %d",
                                 (unsigned)seed, (unsigned)run, k, got.tokens[k], want[k]);
                    break;
                }
            }
            rf_sampler_free(&s);
            rf_inkling_draft_free(d);
            rf_inkling_forward_free(f);
        }
        int32_t greedy_tokens[STEPS];
        greedy(greedy_tokens);
        bool differs = false;
        for (int i = 0; i < STEPS; i++) {
            differs = differs || want[i] != greedy_tokens[i];
        }
        RF_CHECK(differs); /* (it is sampling) */
    }
    printf("sampled: %u drafts kept, %u taken back\n", accepted, refused);
    RF_CHECK(accepted > 0 && refused > 0);
    /* a sampler is needed, and its pick and rows */
    struct rf_inkling_forward *f = create_target(true);
    struct rf_inkling_draft *d = nullptr;
    must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
    struct rf_spec_stats st;
    struct stopping got = {.stop_after = STEPS};
    const struct rf_spec_sampler none = {.pick = nullptr, .logits = rows_of_logits()};
    RF_CHECK(!spec_sample(f, d, prompt, PROMPT, 4, 3, 0.0f, nullptr, collect_until, &got, &st));
    RF_CHECK(!spec_sample(f, d, prompt, PROMPT, 4, 3, 0.0f, &none, collect_until, &got, &st));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), 0);
    rf_inkling_draft_free(d);
    rf_inkling_forward_free(f);
}

RF_TEST(generate_checks_its_arguments)
{
    struct rf_inkling_draft *d = nullptr;
    must(rf_inkling_draft_create(drafter(), target(), CONTEXT, &d), "rf_inkling_draft_create");
    struct collected got = {0};
    struct rf_spec_stats s;
    struct rf_inkling_forward *plain = create_target(false);
    RF_CHECK(!spec_generate(plain, d, prompt, PROMPT, 4, 3, 0.0f, collect, &got, &s));
    rf_inkling_forward_free(plain);
    struct rf_inkling_forward *f = create_target(true);
    RF_CHECK(!spec_generate(f, d, prompt, 0, 4, 3, 0.0f, collect, &got, &s));
    RF_CHECK(!spec_generate(f, d, prompt, PROMPT, 4, 0, 0.0f, collect, &got, &s));
    RF_CHECK(
        !spec_generate(f, d, prompt, PROMPT, 4, RF_INKLING_DRAFT_BLOCK, 0.0f, collect, &got, &s));
    /* no steps: the prompt goes in, nothing comes out */
    RF_CHECK(spec_generate(f, d, prompt, PROMPT, 0, 3, 0.0f, collect, &got, &s));
    RF_CHECK_UINT_EQ(got.n, 0);
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), PROMPT);
    /* going on from there is fine; not with the drafter somewhere else */
    rf_inkling_draft_reset(d);
    RF_CHECK(!spec_generate(f, d, prompt, PROMPT, 4, 3, 0.0f, collect, &got, &s));
    /* a bad p_min is the drafter's to refuse */
    rf_inkling_forward_free(f);
    f = create_target(true);
    RF_CHECK(!spec_generate(f, d, prompt, PROMPT, 4, 3, 2.0f, collect, &got, &s));
    rf_inkling_forward_free(f);
    rf_inkling_draft_free(d);
}

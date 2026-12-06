/*
 * Model and GPU tiers: Qwen4's speculative decoding with its MTP drafter (rf_qwen4_spec.h) emits
 * exactly the tokens of plain greedy decoding, for every draft length, stopped and gone on
 * anywhere, up to the end of the context; and the drafts are accepted often enough to show that
 * the drafter reads the model right (a broken one is accepted almost never).
 *
 * Needs RIFOSH_QWEN4, RIFOSH_QWEN4_MTP (the mtp- GGUF) and a GPU. Labels: model, gpu.
 */

#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_forward_internal.h" /* rf_qwen4_launch: a call the test fails */
#include "rf_qwen4_spec.h"
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    STEPS = 48,
    CONTEXT = 256
};

/* "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using
 * quicksort.\"\"\"\n", tokenized by llama.cpp. Code is what the drafter predicts well. */
static const int32_t prompt[] = {727, 3841, 6646, 10620, 1590, 198,  262,  4071, 9927,  264, 1103,
                                 314, 4947, 303,  34217, 1906, 1608, 3841, 6646, 71483, 198};
enum {
    PROMPT = sizeof prompt / sizeof prompt[0]
};

static const struct rf_qwen4_model *model(void)
{
    static struct rf_qwen4_model *m = nullptr;
    if (m != nullptr) {
        return m;
    }
    const char *path = getenv("RIFOSH_QWEN4");
    const char *mtp = getenv("RIFOSH_QWEN4_MTP");
    if (path == nullptr || *path == '\0' || mtp == nullptr || *mtp == '\0') {
        RF_SKIP("RIFOSH_QWEN4 or RIFOSH_QWEN4_MTP is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    char error[256] = "";
    if (!rf_qwen4_load(path, &m, error, sizeof error) ||
        !rf_qwen4_load_mtp(m, mtp, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading: %s", error);
        exit(1);
    }
    return m;
}

static void must(bool ok, const char *what)
{
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s failed", what);
        exit(1);
    }
}

static struct rf_qwen4_forward *create(bool speculating, uint32_t context)
{
    const struct rf_qwen4_forward_options o = {
        .max_context = context, .drafter = speculating, .rewind = speculating};
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    return f;
}

/* Plain greedy decoding, one token at a time. */
static void greedy(int32_t *out)
{
    static int32_t tokens[STEPS];
    static bool done = false;
    if (!done) {
        struct rf_qwen4_forward *f = create(false, CONTEXT);
        int32_t next = 0;
        RF_CHECK(!rf_qwen4_forward_prompt(f, prompt, 0, nullptr, &next)); /* no prompt */
        must(rf_qwen4_forward_prompt(f, prompt, PROMPT, nullptr, &next), "prompt");
        for (int i = 0; i < STEPS; i++) {
            tokens[i] = next;
            must(rf_qwen4_forward_token(f, next, nullptr, &next), "decode");
        }
        rf_qwen4_forward_free(f);
        done = true;
    }
    for (int i = 0; i < STEPS; i++) {
        out[i] = tokens[i];
    }
}

/* Collects up to `stop_after` tokens, then asks to stop. */
struct collected {
    int32_t tokens[STEPS];
    uint32_t n;
    uint32_t stop_after;
};

static bool collect(void *ctx, int32_t token)
{
    struct collected *c = ctx;
    if (c->n < STEPS) {
        c->tokens[c->n] = token;
    }
    c->n++;
    return c->n < c->stop_after;
}

/* Whether got holds want's first n tokens; reports the first that differs. */
static bool same_tokens(const struct collected *got, const int32_t *want, uint32_t n,
                        const char *what, uint32_t value)
{
    for (uint32_t i = 0; i < n && i < got->n; i++) {
        if (got->tokens[i] != want[i]) {
            rf_test_fail(__FILE__, __LINE__, "%s %u: token %u is %d, want %d", what, value, i,
                         got->tokens[i], want[i]);
            return false;
        }
    }
    return true;
}

static struct rf_spec_stats speculate(uint32_t n_draft, float p_min, uint32_t context,
                                      struct collected *out)
{
    struct rf_qwen4_forward *f = create(true, context);
    struct rf_spec_stats stats;
    *out = (struct collected){.stop_after = STEPS};
    must(rf_qwen4_spec_generate(f, prompt, PROMPT, STEPS, n_draft, p_min, collect, out, &stats),
         "rf_qwen4_spec_generate");
    rf_qwen4_forward_free(f);
    return stats;
}

RF_TEST(speculative_decoding_gives_the_greedy_tokens)
{
    int32_t want[STEPS];
    greedy(want);
    /* 1 to 3 and 7 drafts a round; then 3 with p_min, which drafts fewer, and with 1 */
    static const uint32_t drafts[] = {1, 2, 3, RF_QWEN4_DRAFT_MAX, 3, 3};
    static const float p_mins[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 1.0f};
    for (size_t run = 0; run < sizeof drafts / sizeof drafts[0]; run++) {
        const uint32_t n_draft = drafts[run];
        const float p_min = p_mins[run];
        struct collected got;
        const struct rf_spec_stats s = speculate(n_draft, p_min, CONTEXT, &got);
        RF_CHECK_UINT_EQ(got.n, STEPS);
        (void)same_tokens(&got, want, STEPS, "n_draft", n_draft);
        /* every round emits its accepted drafts and the model's next token, except that the
         * last round may end on its drafts */
        RF_CHECK(s.rounds + s.accepted == STEPS - 1 || s.rounds + s.accepted == STEPS);
        RF_CHECK(s.accepted <= s.drafted);
        printf("n_draft %u, p_min %.1f: %u rounds, %u of %u drafts accepted (%.0f%%), %u "
               "skipped\n",
               n_draft, (double)p_min, s.rounds, s.accepted, s.drafted,
               100.0 * s.accepted / (s.drafted > 0 ? s.drafted : 1), s.skipped);
        if (p_min == 1.0f) {
            RF_CHECK(s.skipped > 0); /* the drafter makes (almost) nothing, so it is left out */
        } else if (p_min > 0.0f) {
            RF_CHECK(s.drafted < s.rounds * n_draft);
        }
    }
}

/*
 * What a server does across requests: generation stops early (a stop token, a stop string),
 * and the next request goes on from what the model holds. Stopped anywhere, at a token of the
 * model's own or at a draft inside a pass, the rest is the same as one uninterrupted run.
 */
RF_TEST(stopping_and_going_on_gives_the_same_tokens)
{
    int32_t want[STEPS];
    greedy(want);
    static const uint32_t stops[] = {1, 2, 9, 17, 40};
    for (size_t i = 0; i < sizeof stops / sizeof stops[0]; i++) {
        struct rf_qwen4_forward *f = create(true, CONTEXT);
        struct rf_spec_stats st;
        struct collected got = {.stop_after = stops[i]};
        must(rf_qwen4_spec_generate(f, prompt, PROMPT, STEPS, 3, 0.0f, collect, &got, &st),
             "first part");
        RF_CHECK_UINT_EQ(got.n, stops[i]);
        /* the model holds the prompt and all but the last emitted token */
        RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT + got.n - 1);
        const uint32_t first = got.n;
        got.stop_after = STEPS;
        must(rf_qwen4_spec_generate(f, got.tokens + first - 1, 1, STEPS - first, 3, 0.0f, collect,
                                    &got, &st),
             "the rest");
        RF_CHECK_UINT_EQ(got.n, STEPS);
        (void)same_tokens(&got, want, STEPS, "stopped after", stops[i]);
        rf_qwen4_forward_free(f);
    }
}

/* The model's default sampling (its GGUF's general.sampling.*). */
static const struct rf_sample_params sampling = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 20};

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
        rows = malloc((size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB * sizeof *rows);
        must(rows != nullptr, "malloc");
    }
    return rows;
}

/* Plain sampled decoding, one token at a time. */
static void sampled(uint64_t seed, int32_t *out)
{
    struct rf_qwen4_forward *f = create(false, CONTEXT);
    struct rf_sampler s;
    must(rf_sampler_init(&s, RF_QWEN4_VOCAB, sampling, seed), "rf_sampler_init");
    float *logits = rows_of_logits();
    must(rf_qwen4_forward_prompt(f, prompt, PROMPT, logits, nullptr), "prompt");
    for (int i = 0; i < STEPS; i++) {
        out[i] = pick(&s, logits);
        must(rf_qwen4_forward_token(f, out[i], logits, nullptr), "decode");
    }
    rf_sampler_free(&s);
    rf_qwen4_forward_free(f);
}

/*
 * Drafting while sampling gives the tokens of plain sampling with the same seed: the sampler
 * picks each token from the logits it has alone, and a draft is kept only where it is the pick.
 * For every draft length, and stopped (at the model's token or at a draft) and gone on.
 */
RF_TEST(sampled_speculation_gives_the_sampled_tokens)
{
    static const uint32_t drafts[] = {1, 3, RF_QWEN4_DRAFT_MAX, 3, 3, 3};
    static const uint32_t stops[] = {STEPS, STEPS, STEPS, 1, 9, 22};
    uint32_t accepted = 0;
    uint32_t refused = 0;
    for (uint64_t seed = 1; seed <= 2; seed++) {
        int32_t want[STEPS];
        sampled(seed, want);
        for (size_t run = 0; run < sizeof drafts / sizeof drafts[0]; run++) {
            struct rf_qwen4_forward *f = create(true, CONTEXT);
            struct rf_sampler s;
            must(rf_sampler_init(&s, RF_QWEN4_VOCAB, sampling, seed), "rf_sampler_init");
            const struct rf_spec_sampler sampler = {
                .pick = pick, .ctx = &s, .logits = rows_of_logits()};
            struct rf_spec_stats st;
            struct collected got = {.stop_after = stops[run]};
            must(rf_qwen4_spec_sample(f, prompt, PROMPT, STEPS, drafts[run], 0.0f, &sampler,
                                      collect, &got, &st),
                 "rf_qwen4_spec_sample");
            RF_CHECK_UINT_EQ(got.n, stops[run]);
            RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT + got.n - 1);
            accepted += st.accepted;
            refused += st.drafted - st.accepted;
            if (got.n < STEPS) { /* the rest, from what the model and the sampler hold */
                const uint32_t first = got.n;
                got.stop_after = STEPS;
                must(rf_qwen4_spec_sample(f, got.tokens + first - 1, 1, STEPS - first, drafts[run],
                                          0.0f, &sampler, collect, &got, &st),
                     "the rest");
            }
            RF_CHECK_UINT_EQ(got.n, STEPS);
            (void)same_tokens(&got, want, STEPS, "sampled, run", (uint32_t)run);
            rf_sampler_free(&s);
            rf_qwen4_forward_free(f);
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
    /* its arguments */
    struct rf_qwen4_forward *f = create(true, CONTEXT);
    struct rf_spec_stats st;
    struct collected got = {.stop_after = STEPS};
    const struct rf_spec_sampler none = {.pick = nullptr, .logits = rows_of_logits()};
    RF_CHECK(!rf_qwen4_spec_sample(f, prompt, PROMPT, 4, 3, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK(!rf_qwen4_spec_sample(f, prompt, PROMPT, 4, 3, 0.0f, &none, collect, &got, &st));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 0);
    rf_qwen4_forward_free(f);
}

/* A context with room for exactly the tokens wanted: drafts near its end are cut so that their
 * check still fits, and every token comes out. */
RF_TEST(speculation_runs_to_the_end_of_the_context)
{
    int32_t want[STEPS];
    greedy(want);
    struct collected got;
    /* the model holds all but the last token */
    (void)speculate(RF_QWEN4_DRAFT_MAX, 0.0f, PROMPT + STEPS - 1, &got);
    RF_CHECK_UINT_EQ(got.n, STEPS);
    (void)same_tokens(&got, want, STEPS, "context", PROMPT + STEPS - 1);
}

RF_TEST(the_drafter_is_usually_right)
{
    struct collected got;
    const struct rf_spec_stats s = speculate(3, 0.0f, CONTEXT, &got);
    /* see the test's output for this prompt's rate; a drafter that reads its inputs wrong
     * keeps a few percent */
    RF_CHECK(s.drafted > 0 && (double)s.accepted / s.drafted >= 0.5);
}

RF_TEST(generate_checks_its_arguments)
{
    struct collected got = {.stop_after = STEPS};
    struct rf_spec_stats s;
    struct rf_qwen4_forward *plain = create(false, CONTEXT);
    RF_CHECK(!rf_qwen4_spec_generate(plain, prompt, PROMPT, 4, 3, 0.0f, collect, &got, &s));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(plain), 0); /* refused before the prompt */
    rf_qwen4_forward_free(plain);
    const struct rf_qwen4_forward_options no_rewind = {.max_context = CONTEXT, .drafter = true};
    must(rf_qwen4_forward_create(model(), &no_rewind, &plain), "rf_qwen4_forward_create");
    RF_CHECK(!rf_qwen4_spec_generate(plain, prompt, PROMPT, 4, 3, 0.0f, collect, &got, &s));
    rf_qwen4_forward_free(plain);
    struct rf_qwen4_forward *f = create(true, CONTEXT);
    RF_CHECK(!rf_qwen4_spec_generate(f, prompt, 0, 4, 3, 0.0f, collect, &got, &s));
    RF_CHECK(!rf_qwen4_spec_generate(f, prompt, PROMPT, 4, 0, 0.0f, collect, &got, &s));
    RF_CHECK(!rf_qwen4_spec_generate(f, prompt, PROMPT, 4, RF_QWEN4_DRAFT_MAX + 1, 0.0f, collect,
                                     &got, &s));
    RF_CHECK(!rf_qwen4_spec_generate(f, prompt, PROMPT, 4, 3, -0.1f, collect, &got, &s));
    RF_CHECK(!rf_qwen4_spec_generate(f, prompt, PROMPT, 4, 3, 1.5f, collect, &got, &s));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 0);
    /* no steps: the prompt goes in, nothing comes out */
    RF_CHECK(rf_qwen4_spec_generate(f, prompt, PROMPT, 0, 3, 0.0f, collect, &got, &s));
    RF_CHECK_UINT_EQ(got.n, 0);
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT);
    rf_qwen4_forward_free(f);
}

static bool same_logits(const float *a, const float *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!rf_test_same_float(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

/*
 * A snapshot taken partway into the prompt: speculating from it, from it again after more
 * went in, and after a draft went in, gives the same tokens each time (the state went back
 * exactly, the drafter's too).
 */
RF_TEST(a_snapshot_goes_back_exactly)
{
    enum {
        AT = 12, /* the snapshot's position */
        RUN = 24
    };
    const struct rf_qwen4_forward_options o = {
        .max_context = CONTEXT, .drafter = true, .rewind = true, .snapshot = true};
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    RF_CHECK(!rf_qwen4_forward_restore(f, 0)); /* none yet */
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), UINT32_MAX);
    must(rf_qwen4_forward_prompt(f, prompt, AT, nullptr, nullptr), "prompt");
    must(rf_qwen4_forward_save(f, 0), "save");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), AT);
    /* a batch's logits, then the same batch from the snapshot: the same bits */
    const size_t logit_n = (size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB;
    float *want = malloc(logit_n * sizeof *want);
    float *got = malloc(logit_n * sizeof *got);
    if (want == nullptr || got == nullptr) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    must(rf_qwen4_forward_batch(f, prompt + AT, RF_QWEN4_BATCH_MAX, want, nullptr), "batch");
    must(rf_qwen4_forward_restore(f, 0), "restore");
    must(rf_qwen4_forward_batch(f, prompt + AT, RF_QWEN4_BATCH_MAX, got, nullptr), "batch again");
    RF_CHECK(same_logits(want, got, logit_n));
    must(rf_qwen4_forward_restore(f, 0), "restore");
    struct rf_spec_stats st;
    struct collected first = {.stop_after = RUN};
    must(rf_qwen4_spec_generate(f, prompt + AT, PROMPT - AT, RUN, 3, 0.0f, collect, &first, &st),
         "first run");
    /* again from the snapshot */
    RF_CHECK(rf_qwen4_forward_restore(f, 0));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), AT);
    struct collected again = {.stop_after = RUN};
    must(rf_qwen4_spec_generate(f, prompt + AT, PROMPT - AT, RUN, 3, 0.0f, collect, &again, &st),
         "second run");
    RF_CHECK_UINT_EQ(again.n, first.n);
    (void)same_tokens(&again, first.tokens, RUN, "again, run", RUN);
    /* a snapshot just after a draft: the drafter's next position is the draft's, not the
     * prompt's next token, which must not stay */
    must(rf_qwen4_forward_restore(f, 0), "restore");
    int32_t drafts[3];
    uint32_t made = 0;
    must(rf_qwen4_forward_draft(f, 1000, 3, 0.0f, drafts, &made), "draft");
    must(rf_qwen4_forward_save(f, 0), "save after a draft");
    must(rf_qwen4_forward_batch(f, prompt + AT, RF_QWEN4_BATCH_MAX, got, nullptr), "batch");
    RF_CHECK(same_logits(want, got, logit_n));
    must(rf_qwen4_forward_restore(f, 0), "restore");
    struct collected after = {.stop_after = RUN};
    must(rf_qwen4_spec_generate(f, prompt + AT, PROMPT - AT, RUN, 3, 0.0f, collect, &after, &st),
         "after a draft");
    (void)same_tokens(&after, first.tokens, RUN, "after a draft, run", RUN);
    RF_CHECK(rf_qwen4_forward_restore(f, 0));
    struct collected restored = {.stop_after = RUN};
    must(rf_qwen4_spec_generate(f, prompt + AT, PROMPT - AT, RUN, 3, 0.0f, collect, &restored, &st),
         "restored after a draft");
    (void)same_tokens(&restored, first.tokens, RUN, "restored after a draft, run", RUN);
    /* not below the snapshot, not after a reset */
    RF_CHECK(rf_qwen4_forward_reset(f));
    RF_CHECK(!rf_qwen4_forward_restore(f, 0));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), UINT32_MAX);
    rf_qwen4_forward_free(f);
    free(want);
    free(got);
    /* nor without the option */
    must(
        rf_qwen4_forward_create(model(), &(struct rf_qwen4_forward_options){.max_context = 64}, &f),
        "rf_qwen4_forward_create");
    RF_CHECK(!rf_qwen4_forward_save(f, 0));
    rf_qwen4_forward_free(f);
}

/*
 * Past QSA's 2048 positions, at a position inside a block of 4: other tokens go in after the
 * snapshot (into the caches by position, the pooled keys, the drafter's cache), then back to
 * it, and the first continuation gives the same logits and drafts as the first time.
 */
RF_TEST(a_snapshot_forgets_what_came_after_it)
{
    enum {
        LONG = 2050, /* past QSA's 2048, and 2 into a block of 4 */
        AFTER = RF_QWEN4_BATCH_MAX
    };
    static int32_t tokens[LONG + AFTER];
    static int32_t others[2 * AFTER];
    for (size_t i = 0; i < LONG + AFTER; i++) {
        tokens[i] = prompt[(i * 7) % PROMPT];
    }
    for (size_t i = 0; i < (size_t)2 * AFTER; i++) {
        others[i] = prompt[i % PROMPT] + 1;
    }
    const struct rf_qwen4_forward_options o = {
        .max_context = 4096, .drafter = true, .rewind = true, .snapshot = true};
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    must(rf_qwen4_forward_prompt(f, tokens, LONG, nullptr, nullptr), "prompt");
    must(rf_qwen4_forward_save(f, 0), "save");
    const size_t logit_n = (size_t)AFTER * RF_QWEN4_VOCAB;
    float *want = malloc(logit_n * sizeof *want);
    float *got = malloc(logit_n * sizeof *got);
    if (want == nullptr || got == nullptr) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    int32_t want_drafts[3] = {0};
    int32_t got_drafts[3] = {0};
    uint32_t want_made = 0;
    uint32_t got_made = 0;
    must(rf_qwen4_forward_batch(f, tokens + LONG, AFTER, want, nullptr), "batch");
    must(rf_qwen4_forward_draft(f, tokens[LONG], 3, 0.0f, want_drafts, &want_made), "draft");
    /* other tokens over the same positions and past them, drafted from too */
    must(rf_qwen4_forward_restore(f, 0), "restore");
    must(rf_qwen4_forward_batch(f, others, AFTER, nullptr, nullptr), "other batch");
    must(rf_qwen4_forward_batch(f, others + AFTER, AFTER, nullptr, nullptr), "other batch");
    uint32_t made = 0;
    must(rf_qwen4_forward_draft(f, others[0], 3, 0.0f, got_drafts, &made), "other draft");
    /* back, and the first continuation again */
    must(rf_qwen4_forward_restore(f, 0), "restore");
    must(rf_qwen4_forward_batch(f, tokens + LONG, AFTER, got, nullptr), "batch again");
    must(rf_qwen4_forward_draft(f, tokens[LONG], 3, 0.0f, got_drafts, &got_made), "draft again");
    RF_CHECK(same_logits(want, got, logit_n));
    RF_CHECK_UINT_EQ(got_made, want_made);
    for (uint32_t i = 0; i < want_made && i < got_made; i++) {
        RF_CHECK_INT_EQ(got_drafts[i], want_drafts[i]);
    }
    free(want);
    free(got);
    rf_qwen4_forward_free(f);
}

/*
 * Without drafts the drafter catches up only when enough tokens wait. The same tokens one at a
 * time and in batches of 8 (the same bits for the model) fill its rows differently but catch up
 * at the same positions (512, past RF_QWEN4_CATCH_UP, then 40 more at the draft): the same
 * drafts. (Not those of catching up a token at a time: a catch-up of more than 8 tokens runs on
 * the matrix instructions, with other bits.)
 */
RF_TEST(the_drafter_catches_up_late)
{
    enum {
        LATE = RF_QWEN4_CATCH_UP + 40
    };
    static_assert(LATE % RF_QWEN4_BATCH_MAX == 0);
    static int32_t tokens[LATE];
    for (size_t i = 0; i < LATE; i++) {
        tokens[i] = prompt[(i * 5) % PROMPT];
    }
    const struct rf_qwen4_forward_options o = {
        .max_context = 1024, .drafter = true, .rewind = true};
    int32_t drafts[2][3] = {{0}};
    uint32_t made[2] = {0};
    for (uint32_t way = 0; way < 2; way++) {
        const uint32_t step = way == 0 ? 1 : RF_QWEN4_BATCH_MAX;
        struct rf_qwen4_forward *f = nullptr;
        must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
        for (uint32_t i = 0; i < LATE; i += step) {
            must(rf_qwen4_forward_batch(f, tokens + i, step, nullptr, nullptr), "pass");
        }
        must(rf_qwen4_forward_draft(f, prompt[0], 3, 0.0f, drafts[way], &made[way]), "draft");
        rf_qwen4_forward_free(f);
    }
    RF_CHECK(made[0] > 0);
    RF_CHECK_UINT_EQ(made[0], made[1]);
    for (uint32_t i = 0; i < made[0] && i < made[1]; i++) {
        RF_CHECK_INT_EQ(drafts[0][i], drafts[1][i]);
    }
}

static void no_trace(void *ctx, const char *name, int layer, int nth, void *data, size_t count)
{
    (void)ctx;
    (void)name;
    (void)layer;
    (void)nth;
    (void)data;
    (void)count;
}

/*
 * A draft with a few tokens waiting (a round's: 1 to 7) takes them through the drafter's layer
 * in its first pass, with the token it drafts from. The drafts are those of catching up first,
 * as a traced pass still does, round after round.
 */
RF_TEST(a_round_is_caught_up_with_in_the_first_draft)
{
    enum {
        ROUNDS = 12,
        AGAIN = ROUNDS + 1, /* two more drafts; no pass before the second: nothing waits */
        DRAFTS = 3
    };
    static_assert(PROMPT >= 2 * RF_QWEN4_BATCH_MAX);
    int32_t drafts[2][AGAIN + 1][DRAFTS] = {{{0}}};
    uint32_t made[2][AGAIN + 1] = {{0}};
    for (uint32_t way = 0; way < 2; way++) {
        const struct rf_qwen4_forward_options o = {
            .max_context = 256, .drafter = true, .trace = way == 0 ? nullptr : no_trace};
        struct rf_qwen4_forward *f = nullptr;
        must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
        for (uint32_t i = 0; i < 2; i++) {
            must(rf_qwen4_forward_batch(f, prompt + (size_t)i * RF_QWEN4_BATCH_MAX,
                                        RF_QWEN4_BATCH_MAX, nullptr, nullptr),
                 "prompt");
        }
        uint32_t at = 0;
        for (uint32_t r = 0; r < ROUNDS; r++) {
            /* 1 to 7 tokens wait at each draft but the first, which has the prompt's 16 */
            const uint32_t waiting = 1 + (r * 4) % (RF_QWEN4_BATCH_MAX - 1);
            must(rf_qwen4_forward_draft(f, prompt[at % PROMPT], DRAFTS, 0.0f, drafts[way][r],
                                        &made[way][r]),
                 "draft");
            for (uint32_t i = 0; i < waiting; i++, at++) {
                must(rf_qwen4_forward_batch(f, &prompt[at % PROMPT], 1, nullptr, nullptr), "pass");
            }
        }
        for (uint32_t r = ROUNDS; r <= AGAIN; r++) {
            must(rf_qwen4_forward_draft(f, prompt[r], DRAFTS, 0.0f, drafts[way][r], &made[way][r]),
                 "draft after a draft");
        }
        rf_qwen4_forward_free(f);
    }
    for (uint32_t r = 0; r <= AGAIN; r++) {
        RF_CHECK_UINT_EQ(made[0][r], DRAFTS);
        RF_CHECK_UINT_EQ(made[1][r], DRAFTS);
        for (uint32_t i = 0; i < DRAFTS; i++) {
            if (drafts[0][r][i] != drafts[1][r][i]) {
                rf_test_fail(__FILE__, __LINE__, "round %u: draft %u is %d, want %d", r, i,
                             drafts[0][r][i], drafts[1][r][i]);
            }
        }
    }
}

/*
 * A prompt's pass can leave more tokens waiting for the drafter than a snapshot has rows for
 * (RF_QWEN4_CATCH_UP): the drafter catches up at the end of such a pass. A snapshot can be kept
 * there, and after going on and coming back to it the drafts are those made without it.
 */
RF_TEST(a_long_pass_is_caught_up_with_at_once)
{
    enum {
        LONG = RF_QWEN4_CATCH_UP + 88
    };
    static_assert(RF_QWEN4_PREFILL_MAX - LONG >= 0); /* one pass */
    static int32_t tokens[LONG];
    for (size_t i = 0; i < LONG; i++) {
        tokens[i] = prompt[(i * 5) % PROMPT];
    }
    const struct rf_qwen4_forward_options o = {
        .max_context = 1024, .drafter = true, .rewind = true, .snapshot = true};
    int32_t drafts[2][3] = {{0}};
    uint32_t made[2] = {0};
    for (uint32_t way = 0; way < 2; way++) {
        struct rf_qwen4_forward *f = nullptr;
        must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
        must(rf_qwen4_forward_prefill(f, tokens, LONG, nullptr, nullptr), "prefill");
        if (way == 1) {
            must(rf_qwen4_forward_save(f, 0), "save after a long pass");
            must(rf_qwen4_forward_batch(f, tokens, RF_QWEN4_BATCH_MAX, nullptr, nullptr), "pass");
            must(rf_qwen4_forward_restore(f, 0), "restore");
        }
        must(rf_qwen4_forward_draft(f, prompt[0], 3, 0.0f, drafts[way], &made[way]), "draft");
        rf_qwen4_forward_free(f);
    }
    RF_CHECK(made[0] > 0);
    RF_CHECK_UINT_EQ(made[0], made[1]);
    for (uint32_t i = 0; i < made[0] && i < made[1]; i++) {
        RF_CHECK_INT_EQ(drafts[0][i], drafts[1][i]);
    }
}

/* Logits of `rounds` batches of `per` tokens, then 3 drafts after them, of tokens on f. */
struct seq_result {
    float *logits;
    int32_t drafts[3];
    uint32_t made;
};

enum {
    SEQ_PER = RF_QWEN4_BATCH_MAX,
    SEQ_ROUNDS = 3
};

static void seq_round(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t round,
                      struct seq_result *r)
{
    must(rf_qwen4_forward_batch(f, tokens + (size_t)round * SEQ_PER, SEQ_PER,
                                r->logits + (size_t)round * SEQ_PER * RF_QWEN4_VOCAB, nullptr),
         "batch");
    if (round == SEQ_ROUNDS - 1) {
        must(rf_qwen4_forward_draft(f, tokens[0], 3, 0.0f, r->drafts, &r->made), "draft");
    }
}

static bool same_results(const struct seq_result *a, const struct seq_result *b)
{
    bool same = same_logits(a->logits, b->logits, (size_t)SEQ_ROUNDS * SEQ_PER * RF_QWEN4_VOCAB) &&
                a->made == b->made;
    for (uint32_t i = 0; same && i < a->made; i++) {
        same = a->drafts[i] == b->drafts[i];
    }
    return same;
}

/*
 * Two sequences in one forward pass, their batches and drafts interleaved, each give what they
 * give alone; a snapshot and a reset are the current sequence's only.
 */
RF_TEST(sequences_do_not_see_each_other)
{
    static int32_t tokens[2][SEQ_ROUNDS * SEQ_PER];
    for (size_t i = 0; i < (size_t)SEQ_ROUNDS * SEQ_PER; i++) {
        tokens[0][i] = prompt[i % PROMPT];
        tokens[1][i] = prompt[(i * 3 + 1) % PROMPT];
    }
    const size_t floats = (size_t)SEQ_ROUNDS * SEQ_PER * RF_QWEN4_VOCAB;
    struct seq_result alone[2] = {0};
    struct seq_result both[2] = {0};
    for (int k = 0; k < 2; k++) {
        alone[k].logits = malloc(floats * sizeof(float));
        both[k].logits = malloc(floats * sizeof(float));
        if (alone[k].logits == nullptr || both[k].logits == nullptr) {
            fprintf(stderr, "out of memory\n");
            exit(1);
        }
    }
    struct rf_qwen4_forward_options o = {
        .max_context = CONTEXT, .drafter = true, .rewind = true, .snapshot = true};
    for (int k = 0; k < 2; k++) {
        struct rf_qwen4_forward *f = nullptr;
        must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
        for (uint32_t r = 0; r < SEQ_ROUNDS; r++) {
            seq_round(f, tokens[k], r, &alone[k]);
        }
        rf_qwen4_forward_free(f);
    }
    o.sequences = 2;
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_sequences(f), 2);
    RF_CHECK(!rf_qwen4_forward_use(f, 2));
    for (uint32_t r = 0; r < SEQ_ROUNDS; r++) {
        for (uint32_t k = 0; k < 2; k++) {
            must(rf_qwen4_forward_use(f, k), "use");
            seq_round(f, tokens[k], r, &both[k]);
        }
    }
    RF_CHECK(same_results(&both[0], &alone[0]));
    RF_CHECK(same_results(&both[1], &alone[1]));
    /* a snapshot of sequence 0; sequence 1 has none, and its reset leaves 0 as it is */
    must(rf_qwen4_forward_use(f, 0), "use");
    must(rf_qwen4_forward_save(f, 0), "save");
    must(rf_qwen4_forward_use(f, 1), "use");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), UINT32_MAX);
    RF_CHECK(!rf_qwen4_forward_restore(f, 0));
    must(rf_qwen4_forward_reset(f), "reset");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 0);
    must(rf_qwen4_forward_use(f, 0), "use");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), SEQ_ROUNDS * SEQ_PER);
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), SEQ_ROUNDS * SEQ_PER);
    rf_qwen4_forward_free(f);
    for (int k = 0; k < 2; k++) {
        free(alone[k].logits);
        free(both[k].logits);
    }
}

/*
 * A sequence cloned from another and taken back to its earlier snapshot (the head) goes on
 * from there as a fresh one fed the head would, the later snapshot gone; the other sequence
 * stays as it was.
 */
RF_TEST(a_clone_goes_back_to_the_head)
{
    enum {
        HEAD = 12,
        REPLY = 20
    };
    static int32_t other[RF_QWEN4_BATCH_MAX];
    for (size_t i = 0; i < RF_QWEN4_BATCH_MAX; i++) {
        other[i] = prompt[(i * 7 + 3) % PROMPT];
    }
    const size_t logit_n = (size_t)RF_QWEN4_BATCH_MAX * RF_QWEN4_VOCAB;
    float *want = malloc(logit_n * sizeof *want);
    float *got = malloc(logit_n * sizeof *got);
    if (want == nullptr || got == nullptr) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    struct rf_qwen4_forward_options o = {
        .max_context = CONTEXT, .drafter = true, .rewind = true, .snapshot = true};
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    must(rf_qwen4_forward_prompt(f, prompt, HEAD, nullptr, nullptr), "head");
    must(rf_qwen4_forward_batch(f, other, RF_QWEN4_BATCH_MAX, want, nullptr), "fresh");
    rf_qwen4_forward_free(f);
    o.sequences = 2;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    RF_CHECK(!rf_qwen4_forward_save(f, RF_QWEN4_SNAPSHOTS));
    must(rf_qwen4_forward_prompt(f, prompt, HEAD, nullptr, nullptr), "head");
    must(rf_qwen4_forward_save(f, 1), "save the head");
    must(rf_qwen4_forward_prompt(f, prompt + HEAD, REPLY - HEAD, nullptr, nullptr), "on");
    must(rf_qwen4_forward_save(f, 0), "save the reply");
    must(rf_qwen4_forward_prompt(f, prompt + REPLY, PROMPT - REPLY, nullptr, nullptr), "rest");
    must(rf_qwen4_forward_use(f, 1), "use");
    must(rf_qwen4_forward_clone(f, 0), "clone");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT);
    RF_CHECK(rf_qwen4_forward_restore(f, 1));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), HEAD);
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), UINT32_MAX); /* after the head: gone */
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 1), HEAD);
    must(rf_qwen4_forward_batch(f, other, RF_QWEN4_BATCH_MAX, got, nullptr), "from the head");
    RF_CHECK(same_logits(want, got, logit_n));
    must(rf_qwen4_forward_use(f, 0), "use");
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), PROMPT);
    RF_CHECK_UINT_EQ(rf_qwen4_forward_saved(f, 0), REPLY);
    RF_CHECK(rf_qwen4_forward_restore(f, 0));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), REPLY);
    rf_qwen4_forward_free(f);
    free(want);
    free(got);
}

/* Fails the call in progress on the current sequence, as a HIP launch that failed does. */
static void fail_a_launch(struct rf_qwen4_forward *f)
{
    rf_qwen4_launch(f, hipErrorInvalidValue, "a launch (failed by the test)");
}

/*
 * A failed call costs its sequence, and only it: the other goes on with the bits it gives
 * alone, and is not cloned from the failed one. The failed one refuses every call until a
 * reset, then gives what a fresh one gives; a clone of a sound one brings it back too.
 */
RF_TEST(a_failed_call_costs_its_sequence_until_a_reset)
{
    enum {
        N = RF_QWEN4_BATCH_MAX,
        BOTH = 2 * N
    };
    static int32_t tokens[BOTH];
    for (size_t i = 0; i < BOTH; i++) {
        tokens[i] = prompt[(i * 5 + 2) % PROMPT];
    }
    const size_t logit_n = (size_t)N * RF_QWEN4_VOCAB;
    float *first = malloc(logit_n * sizeof *first);
    float *second = malloc(logit_n * sizeof *second);
    float *got = malloc(logit_n * sizeof *got);
    if (first == nullptr || second == nullptr || got == nullptr) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    const struct rf_qwen4_forward_options o = {
        .max_context = CONTEXT, .drafter = true, .rewind = true, .snapshot = true, .sequences = 2};
    struct rf_qwen4_forward *f = nullptr;
    must(rf_qwen4_forward_create(model(), &o, &f), "rf_qwen4_forward_create");
    /* what two batches give, on a sequence nothing went wrong with */
    must(rf_qwen4_forward_batch(f, tokens, N, first, nullptr), "the first batch");
    must(rf_qwen4_forward_batch(f, tokens + N, N, second, nullptr), "the second batch");
    must(rf_qwen4_forward_reset(f), "reset");

    must(rf_qwen4_forward_use(f, 1), "use");
    must(rf_qwen4_forward_batch(f, tokens, N, got, nullptr), "sequence 1's first batch");
    RF_CHECK(same_logits(first, got, logit_n));
    must(rf_qwen4_forward_use(f, 0), "use");
    must(rf_qwen4_forward_batch(f, tokens, N, nullptr, nullptr), "sequence 0's first batch");
    must(rf_qwen4_forward_save(f, 0), "save");
    fail_a_launch(f);
    int32_t drafts[RF_QWEN4_DRAFT_MAX];
    uint32_t made = 0;
    RF_CHECK(!rf_qwen4_forward_batch(f, tokens + N, N, got, nullptr));
    RF_CHECK(!rf_qwen4_forward_prompt(f, tokens + N, N, got, nullptr));
    RF_CHECK(!rf_qwen4_forward_rewind(f, 1));
    RF_CHECK(!rf_qwen4_forward_draft(f, tokens[0], 3, 0.0f, drafts, &made));
    RF_CHECK(!rf_qwen4_forward_save(f, 1));
    RF_CHECK(!rf_qwen4_forward_restore(f, 0));

    /* sequence 1 goes on as if nothing happened, and takes nothing from sequence 0 */
    must(rf_qwen4_forward_use(f, 1), "use");
    RF_CHECK(!rf_qwen4_forward_clone(f, 0));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), N);
    RF_CHECK(rf_qwen4_forward_batch(f, tokens + N, N, got, nullptr));
    RF_CHECK(same_logits(second, got, logit_n));

    /* sequence 0 is still failed after the other's calls; a reset starts it again */
    must(rf_qwen4_forward_use(f, 0), "use");
    RF_CHECK(!rf_qwen4_forward_batch(f, tokens + N, N, got, nullptr));
    RF_CHECK(rf_qwen4_forward_reset(f));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), 0);
    RF_CHECK(rf_qwen4_forward_batch(f, tokens, N, got, nullptr));
    RF_CHECK(same_logits(first, got, logit_n));

    /* and so does a clone of a sound sequence: it goes on where that one is */
    fail_a_launch(f);
    RF_CHECK(!rf_qwen4_forward_batch(f, tokens + N, N, got, nullptr));
    RF_CHECK(rf_qwen4_forward_clone(f, 1));
    RF_CHECK_UINT_EQ(rf_qwen4_forward_position(f), BOTH);
    RF_CHECK(rf_qwen4_forward_batch(f, tokens, N, nullptr, nullptr));
    rf_qwen4_forward_free(f);
    free(first);
    free(second);
    free(got);
}

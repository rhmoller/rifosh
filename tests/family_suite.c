/*
 * The family suite: what the engine promises of any model family, checked through rf_engine.h
 * alone. One engine, with the family's drafter if it has one:
 *
 * - drafted decoding gives plain decoding's tokens, greedy or sampled, stopped and gone on
 *   anywhere, up to the end of the context (a family without a drafter: plain decoding does,
 *   to the end of the context);
 * - a reset starts over, and a prefill of nothing is refused;
 * - where the family keeps snapshots: one goes back exactly, and forgets what came after it;
 * - where it holds several sequences: they do not see each other, and a clone is a copy;
 * - where it can be told to fail: a failed pass costs its sequence, and no other, until a
 *   reset.
 *
 * family_suite.h says how a family is named. The toy's build (tests/toy/suite_toy.c) needs no
 * GPU and runs everywhere; a model's needs its files and a GPU (labels model, gpu).
 */

#include "family_suite.h"
#include "rf_engine.h"
#include "rf_kvcache.h"
#include "rf_sample.h"
#include "rf_sha256.h"
#include "rf_spec.h"
#include "rf_test.h"
#include "rf_tokenizer.h"

#include <dirent.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    STEPS = 40,
    CONTEXT = 256,
    PROMPT_MAX = 64,
    SEQUENCES = 2 /* asked for; a family may hold one */
};

static int32_t prompt[PROMPT_MAX];
static uint32_t n_prompt;

static void must(bool ok, const char *what)
{
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s failed", what);
        exit(1);
    }
}

static struct rf_engine *engine(void)
{
    static struct rf_engine e;
    static bool open = false;
    if (open) {
        return &e;
    }
    const char *model = suite_family.model();
    const char *draft = suite_family.draft != nullptr ? suite_family.draft() : nullptr;
    if (model == nullptr || *model == '\0' ||
        (suite_family.draft != nullptr && (draft == nullptr || *draft == '\0'))) {
        RF_SKIP(suite_family.needs);
    }
    if (suite_family.available != nullptr && !suite_family.available()) {
        RF_SKIP("no GPU");
    }
    const struct rf_engine_options o = {
        .model = model, .draft = draft, .context = CONTEXT, .p_min = -1.0f, .sequences = SEQUENCES};
    char error[256] = "";
    if (!rf_engine_open(suite_family.families, &o, &e, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "opening %s: %s", model, error);
        exit(1);
    }
    const size_t n = rf_tokenize(&e.tokenizer, suite_family.prompt, strlen(suite_family.prompt),
                                 false, prompt, PROMPT_MAX);
    must(n >= 4 && n <= PROMPT_MAX, "the prompt's tokens");
    n_prompt = (uint32_t)n;
    if (suite_family.opened != nullptr) {
        suite_family.opened(&e);
    }
    open = true;
    return &e;
}

/* Plain greedy decoding: `steps` tokens after n of `tokens`, one a pass. The model then holds
 * all but the last, as after drafted decoding. */
static void greedy(struct rf_engine *e, const int32_t *tokens, uint32_t n, int32_t *out,
                   uint32_t steps)
{
    int32_t next = 0;
    must(rf_engine_prefill(e, tokens, n, nullptr, &next), "prefill");
    for (uint32_t i = 0; i < steps; i++) {
        out[i] = next;
        if (i + 1 < steps) {
            must(rf_engine_step(e, out[i], nullptr, &next), "step");
        }
    }
}

/* The tokens plain greedy decoding gives after the prompt, from the start. */
static const int32_t *reference(void)
{
    static int32_t plain[STEPS];
    static bool have = false;
    if (!have) {
        struct rf_engine *e = engine();
        must(rf_engine_reset(e), "reset");
        greedy(e, prompt, n_prompt, plain, STEPS);
        have = true;
    }
    return plain;
}

/* Feeds the reference's tokens [from, to) one a pass, and checks each one's pick is the next. */
static void follows(struct rf_engine *e, uint32_t from, uint32_t to)
{
    const int32_t *want = reference();
    for (uint32_t i = from; i < to && i + 1 < STEPS; i++) {
        int32_t next = -1;
        must(rf_engine_step(e, want[i], nullptr, &next), "step");
        if (!RF_CHECK_INT_EQ(next, want[i + 1])) {
            rf_test_fail(__FILE__, __LINE__, "at token %u of the reference", i + 1);
            return;
        }
    }
}

struct collected {
    int32_t tokens[CONTEXT];
    uint32_t n;
    uint32_t stop_after; /* tokens; 0: never */
};

static bool collect(void *ctx, int32_t token)
{
    struct collected *c = ctx;
    if (c->n < CONTEXT) {
        c->tokens[c->n] = token;
    }
    c->n++;
    return c->n != c->stop_after;
}

static bool same_tokens(const int32_t *got, const int32_t *want, uint32_t n, const char *what)
{
    for (uint32_t i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            rf_test_fail(__FILE__, __LINE__, "%s: token %u is %d, plain decoding's is %d", what, i,
                         got[i], want[i]);
            return false;
        }
    }
    return true;
}

RF_TEST(drafted_decoding_gives_the_plain_tokens)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    RF_CHECK(e->drafter == (suite_family.draft != nullptr));
    if (!e->drafter) {
        RF_CHECK(e->sample_rows == 0);
        return; /* (this family has none) */
    }
    must(rf_engine_reset(e), "reset");
    struct collected got = {0};
    struct rf_spec_stats stats;
    must(rf_engine_speculate(e, prompt, n_prompt, STEPS, collect, &got, &stats), "speculate");
    RF_CHECK_UINT_EQ(got.n, STEPS);
    (void)same_tokens(got.tokens, want, STEPS, "drafted");
    /* the model holds the prompt and every token but the last */
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + STEPS - 1);
    RF_CHECK(stats.rounds > 0 && stats.rounds <= STEPS);
    RF_CHECK(stats.accepted <= stats.drafted);
    /* every round gives its own token and the drafts it kept */
    RF_CHECK(stats.rounds + stats.accepted >= STEPS - 1);
}

RF_TEST(stopping_and_going_on_gives_the_same_tokens)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    if (!e->drafter) {
        return;
    }
    static const uint32_t stops[] = {1, 2, 5, STEPS / 2, STEPS - 1};
    for (size_t s = 0; s < sizeof stops / sizeof *stops; s++) {
        must(rf_engine_reset(e), "reset");
        struct collected got = {.stop_after = stops[s]};
        struct rf_spec_stats stats;
        must(rf_engine_speculate(e, prompt, n_prompt, STEPS, collect, &got, &stats), "speculate");
        RF_REQUIRE(RF_CHECK_UINT_EQ(got.n, stops[s]));
        RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + stops[s] - 1);
        /* on with the last token as the prompt */
        struct collected rest = {0};
        const int32_t last = got.tokens[got.n - 1];
        must(rf_engine_speculate(e, &last, 1, STEPS - stops[s], collect, &rest, &stats), "go on");
        RF_REQUIRE(RF_CHECK_UINT_EQ(rest.n, STEPS - stops[s]));
        if (!same_tokens(got.tokens, want, got.n, "before the stop") ||
            !same_tokens(rest.tokens, want + stops[s], rest.n, "after the stop")) {
            rf_test_fail(__FILE__, __LINE__, "stopped after %u tokens", stops[s]);
            return;
        }
    }
}

static const struct rf_sample_params sampling = {.temperature = 0.9f, .top_p = 1.0f, .top_k = 40};

static int32_t pick(void *ctx, float *logits)
{
    struct rf_sampler *s = ctx;
    const int32_t token = rf_sample(s, logits);
    rf_sampler_accept(s, token);
    return token;
}

/* Drafting while sampling gives plain sampling's tokens by the same seed: the sampler picks
 * each token from the logits it has alone, and a draft is kept only where it is the pick. */
RF_TEST(sampled_drafting_gives_the_sampled_tokens)
{
    struct rf_engine *e = engine();
    if (!e->drafter) {
        return;
    }
    RF_REQUIRE(e->sample_rows >= e->o.n_draft + 1);
    float *logits = malloc((size_t)e->sample_rows * e->vocab * sizeof *logits);
    must(logits != nullptr, "malloc");
    for (uint64_t seed = 1; seed <= 3; seed++) {
        struct rf_sampler s;
        must(rf_sampler_init(&s, e->vocab, sampling, seed), "rf_sampler_init");
        must(rf_engine_reset(e), "reset");
        int32_t want[STEPS];
        must(rf_engine_prefill(e, prompt, n_prompt, logits, nullptr), "prefill");
        for (uint32_t i = 0; i < STEPS; i++) {
            want[i] = pick(&s, logits);
            if (i + 1 < STEPS) {
                must(rf_engine_step(e, want[i], logits, nullptr), "step");
            }
        }
        rf_sampler_free(&s);

        must(rf_sampler_init(&s, e->vocab, sampling, seed), "rf_sampler_init");
        must(rf_engine_reset(e), "reset");
        const struct rf_spec_sampler sampler = {.pick = pick, .ctx = &s, .logits = logits};
        struct collected got = {0};
        struct rf_spec_stats stats;
        must(rf_engine_speculate_sampled(e, prompt, n_prompt, STEPS, &sampler, collect, &got,
                                         &stats),
             "speculate");
        rf_sampler_free(&s);
        RF_CHECK_UINT_EQ(got.n, STEPS);
        if (!same_tokens(got.tokens, want, STEPS, "sampled")) {
            rf_test_fail(__FILE__, __LINE__, "seed %u", (unsigned)seed);
            break;
        }
    }
    free(logits);
}

/*
 * A context of n tokens gives n - prompt + 1 tokens drafted, as it does a token at a time:
 * the model holds all of them but the last, and no pass held more (rf_spec_run drafts no row
 * it does not read). The last token does not fit after them.
 */
RF_TEST(drafting_runs_to_the_end_of_the_context)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    must(rf_engine_reset(e), "reset");
    const uint32_t steps = CONTEXT - n_prompt + 1;
    struct collected got = {0};
    if (e->drafter) {
        struct rf_spec_stats stats;
        must(rf_engine_speculate(e, prompt, n_prompt, steps, collect, &got, &stats), "speculate");
    } else {
        greedy(e, prompt, n_prompt, got.tokens, steps);
        got.n = steps;
    }
    RF_CHECK_UINT_EQ(got.n, steps);
    (void)same_tokens(got.tokens, want, STEPS, "to the end of the context");
    RF_CHECK_UINT_EQ(rf_engine_position(e), CONTEXT);
    /* nothing more goes in */
    int32_t next = 0;
    RF_CHECK(!rf_engine_step(e, got.tokens[steps - 1], nullptr, &next));
    RF_CHECK(!rf_engine_prefill(e, prompt, 1, nullptr, &next));
    RF_CHECK_UINT_EQ(rf_engine_position(e), CONTEXT);
    must(rf_engine_reset(e), "reset");
}

RF_TEST(a_reset_starts_over)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);
    int32_t again[STEPS];
    greedy(e, prompt, n_prompt, again, STEPS);
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + STEPS - 1);
    (void)same_tokens(again, want, STEPS, "after a reset");
    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);
}

RF_TEST(a_prefill_of_nothing_is_refused)
{
    struct rf_engine *e = engine();
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    RF_CHECK(!rf_engine_prefill(e, prompt, 0, nullptr, &next));
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);
}

/* A snapshot at the end of the prompt: whatever ran since, the model goes on from it as it
 * did the first time. */
RF_TEST(a_snapshot_goes_back_exactly)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    if (!e->snapshots) {
        return; /* (this family keeps none) */
    }
    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), UINT32_MAX);
    RF_CHECK(!rf_engine_restore(e, RF_SNAPSHOT_REPLY));
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "prefill");
    RF_CHECK_INT_EQ(next, want[0]);
    must(rf_engine_save(e, RF_SNAPSHOT_REPLY), "save");
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), n_prompt);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), UINT32_MAX);
    follows(e, 0, 12);
    /* back, and the same again */
    must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt);
    follows(e, 0, 12);
    /* back after other tokens than the model's, and after drafted decoding */
    must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore");
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "other tokens");
    must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore");
    if (e->drafter) {
        struct collected got = {0};
        struct rf_spec_stats stats;
        must(rf_engine_speculate(e, want, 1, STEPS - 1, collect, &got, &stats), "speculate");
        (void)same_tokens(got.tokens, want + 1, STEPS - 1, "drafted from the snapshot");
        must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore");
    }
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt);
    follows(e, 0, STEPS);
    /* a reset drops it */
    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), UINT32_MAX);
    RF_CHECK(!rf_engine_restore(e, RF_SNAPSHOT_REPLY));
}

/* Two snapshots: going back to the earlier one drops the later, and the earlier stays. */
RF_TEST(a_snapshot_forgets_what_came_after_it)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    if (!e->snapshots) {
        return;
    }
    const uint32_t head = n_prompt / 2;
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, head, nullptr, nullptr), "the head");
    must(rf_engine_save(e, RF_SNAPSHOT_HEAD), "save");
    must(rf_engine_prefill(e, prompt + head, n_prompt - head, nullptr, &next), "the rest");
    must(rf_engine_save(e, RF_SNAPSHOT_REPLY), "save");
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), n_prompt);
    follows(e, 0, 6);
    must(rf_engine_restore(e, RF_SNAPSHOT_HEAD), "restore");
    RF_CHECK_UINT_EQ(rf_engine_position(e), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), UINT32_MAX);
    RF_CHECK(!rf_engine_restore(e, RF_SNAPSHOT_REPLY));
    /* and the prompt's rest from the head gives what it gave */
    must(rf_engine_prefill(e, prompt + head, n_prompt - head, nullptr, &next), "the rest again");
    RF_CHECK_INT_EQ(next, want[0]);
    follows(e, 0, 6);
    must(rf_engine_reset(e), "reset");
}

/* All four snapshot slots hold independent checkpoints; restoring an earlier one drops later
 * checkpoints while preserving earlier ones. */
RF_TEST(four_snapshots_keep_independent_checkpoints)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    if (!e->snapshots) {
        return;
    }
    const uint32_t head = n_prompt / 2;
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, head, nullptr, nullptr), "head");
    must(rf_engine_save(e, RF_SNAPSHOT_HEAD), "save head");
    must(rf_engine_prefill(e, prompt + head, n_prompt - head, nullptr, &next), "rest");
    RF_CHECK_INT_EQ(next, want[0]);
    must(rf_engine_save(e, RF_SNAPSHOT_REPLY), "save reply");
    follows(e, 0, 4);
    must(rf_engine_save(e, RF_SNAPSHOT_TURN0), "save turn0");
    follows(e, 4, 8);
    must(rf_engine_save(e, RF_SNAPSHOT_TURN1), "save turn1");
    follows(e, 8, 12);

    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), n_prompt);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_TURN0), n_prompt + 4);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_TURN1), n_prompt + 8);

    must(rf_engine_restore(e, RF_SNAPSHOT_TURN0), "restore turn0");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + 4);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), n_prompt);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_TURN0), n_prompt + 4);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_TURN1), UINT32_MAX);
    follows(e, 4, 12);

    must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore reply");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_HEAD), head);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_TURN0), UINT32_MAX);
    follows(e, 0, 8);
    must(rf_engine_reset(e), "reset");
}

/* A sequence goes on as if the other had not run in between. */
RF_TEST(sequences_do_not_see_each_other)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    RF_CHECK(!rf_engine_use(e, e->sequences));
    RF_CHECK(rf_engine_use(e, 0));
    if (e->sequences < 2) {
        return; /* (this family holds one) */
    }
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "prefill");
    RF_CHECK_INT_EQ(next, want[0]);
    follows(e, 0, 10);
    must(rf_engine_use(e, 1), "use");
    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);
    int32_t other[STEPS / 2];
    greedy(e, prompt + 1, n_prompt - 1, other, STEPS / 2); /* another text */
    must(rf_engine_use(e, 0), "use");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + 10);
    follows(e, 10, STEPS);
    /* and the other one in turn */
    must(rf_engine_use(e, 1), "use");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt - 1 + STEPS / 2 - 1);
    int32_t again[STEPS / 2];
    must(rf_engine_reset(e), "reset");
    greedy(e, prompt + 1, n_prompt - 1, again, STEPS / 2);
    (void)same_tokens(again, other, STEPS / 2, "the other sequence");
    must(rf_engine_reset(e), "reset");
    must(rf_engine_use(e, 0), "use");
    must(rf_engine_reset(e), "reset");
}

/* A clone holds the tokens, the state and the snapshots of the sequence it copies, and the
 * two go their own ways after. */
RF_TEST(a_clone_is_a_copy)
{
    struct rf_engine *e = engine();
    if (!e->snapshots || e->sequences < 2) {
        return;
    }
    must(rf_engine_use(e, 0), "use");
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "prefill");
    must(rf_engine_save(e, RF_SNAPSHOT_REPLY), "save");
    follows(e, 0, 8);
    must(rf_engine_use(e, 1), "use");
    RF_CHECK(!rf_engine_clone(e, e->sequences));
    must(rf_engine_clone(e, 0), "clone");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + 8);
    RF_CHECK_UINT_EQ(rf_engine_saved(e, RF_SNAPSHOT_REPLY), n_prompt);
    follows(e, 8, 20);
    must(rf_engine_restore(e, RF_SNAPSHOT_REPLY), "restore");
    follows(e, 0, 8);
    /* the one it was copied from is where it was */
    must(rf_engine_use(e, 0), "use");
    RF_CHECK_UINT_EQ(rf_engine_position(e), n_prompt + 8);
    follows(e, 8, STEPS);
    must(rf_engine_reset(e), "reset");
    must(rf_engine_use(e, 1), "use");
    must(rf_engine_reset(e), "reset");
    must(rf_engine_use(e, 0), "use");
}

/* A pass that fails leaves its sequence's state unknown: every call about it is refused until
 * a reset, and the other sequences go on. */
RF_TEST(a_failed_pass_costs_its_sequence_until_a_reset)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    if (suite_family.fail_pass == nullptr) {
        return; /* (this family cannot be told to fail) */
    }
    must(rf_engine_use(e, 0), "use");
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "prefill");
    suite_family.fail_pass(e, 2);
    RF_CHECK(rf_engine_step(e, want[0], nullptr, &next));
    RF_CHECK(!rf_engine_step(e, want[1], nullptr, &next));
    suite_family.fail_pass(e, 0);
    RF_CHECK(!rf_engine_step(e, want[1], nullptr, &next));
    RF_CHECK(!rf_engine_prefill(e, prompt, n_prompt, nullptr, &next));
    if (e->snapshots) {
        RF_CHECK(!rf_engine_save(e, RF_SNAPSHOT_REPLY));
    }
    if (e->sequences >= 2) {
        must(rf_engine_use(e, 1), "use");
        must(rf_engine_reset(e), "reset");
        int32_t other[STEPS];
        greedy(e, prompt, n_prompt, other, STEPS);
        (void)same_tokens(other, want, STEPS, "the other sequence");
        if (e->snapshots) {
            RF_CHECK(!rf_engine_clone(e, 0)); /* not from the failed one */
        }
        must(rf_engine_reset(e), "reset");
        must(rf_engine_use(e, 0), "use");
        RF_CHECK(!rf_engine_step(e, want[1], nullptr, &next));
    }
    must(rf_engine_reset(e), "reset");
    int32_t again[STEPS];
    greedy(e, prompt, n_prompt, again, STEPS);
    (void)same_tokens(again, want, STEPS, "after the reset");

    /* drafted: the run fails, and the tokens it gave until then stand */
    must(rf_engine_reset(e), "reset");
    if (!e->drafter) {
        return;
    }
    suite_family.fail_pass(e, 3);
    struct collected got = {0};
    struct rf_spec_stats stats;
    RF_CHECK(!rf_engine_speculate(e, prompt, n_prompt, STEPS, collect, &got, &stats));
    suite_family.fail_pass(e, 0);
    RF_CHECK(got.n >= 1 && got.n < STEPS);
    (void)same_tokens(got.tokens, want, got.n < STEPS ? got.n : STEPS, "before the failure");
    must(rf_engine_reset(e), "reset");
}

static bool suite_save_cb(void *ctx, struct rf_kvcache_io *io)
{
    return rf_engine_save_state(ctx, io);
}

static bool suite_load_cb(void *ctx, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    return rf_engine_load_state(ctx, io, pos_out);
}

static void remove_temp_kv_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (d != nullptr) {
        const struct dirent *de = nullptr;
        while ((de = readdir(d)) != nullptr) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) {
                continue;
            }
            char full[512];
            (void)snprintf(full, sizeof full, "%s/%s", dir, de->d_name);
            (void)unlink(full);
        }
        (void)closedir(d);
    }
    (void)rmdir(dir);
}

/* Shared-prefix KV slab invariant: cloning past the slab alignment (64+ tokens) shares the
 * immutable prefix slab across slots while allowing independent divergence, restore below
 * prefix_len, and split-slab NVMe state persistence. */
RF_TEST(a_long_clone_shares_prefix_and_diverges_independently)
{
    struct rf_engine *e = engine();
    if (!e->snapshots || e->sequences < 2) {
        return;
    }
    enum : uint32_t {
        HEAD = 40,
        LONG_P = 96,
        TAIL = 5,
        DIV = 6
    };
    int32_t long_p[LONG_P] = {0};
    for (uint32_t i = 0; i < LONG_P; i++) {
        long_p[i] = prompt[i % n_prompt];
    }

    /* Reference uncloned sequence: long_p[0..96) + long_p[0..5) + long_p[20..26). */
    must(rf_engine_use(e, 0), "use 0");
    must(rf_engine_reset(e), "reset 0");
    int32_t next_96 = -1;
    must(rf_engine_prefill(e, long_p, LONG_P, nullptr, &next_96), "ref prefill");
    int32_t dummy = -1;
    for (uint32_t i = 0; i < TAIL; i++) {
        must(rf_engine_step(e, long_p[i], nullptr, &dummy), "ref tail");
    }
    int32_t want0[DIV] = {0};
    for (uint32_t i = 0; i < DIV; i++) {
        must(rf_engine_step(e, long_p[20 + i], nullptr, &want0[i]), "ref div0");
    }

    /* Now build shared prefix on seq 0 (with a snapshot at HEAD < 64) and clone to seq 1 at 101. */
    must(rf_engine_reset(e), "reset 0");
    must(rf_engine_prefill(e, long_p, HEAD, nullptr, &dummy), "head prefill");
    must(rf_engine_save(e, RF_SNAPSHOT_HEAD), "save head");
    int32_t got_96 = -1;
    must(rf_engine_prefill(e, long_p + HEAD, LONG_P - HEAD, nullptr, &got_96), "rest prefill");
    RF_CHECK_INT_EQ(got_96, next_96);
    for (uint32_t i = 0; i < TAIL; i++) {
        must(rf_engine_step(e, long_p[i], nullptr, &dummy), "seq0 tail");
    }
    must(rf_engine_use(e, 1), "use 1");
    must(rf_engine_clone(e, 0), "clone long");
    RF_CHECK_UINT_EQ(rf_engine_position(e), LONG_P + TAIL);

    /* Diverge seq 1 independently. */
    int32_t s1_last = -1;
    for (uint32_t i = 0; i < DIV; i++) {
        must(rf_engine_step(e, long_p[10 + i], nullptr, &s1_last), "seq1 div");
    }
    int32_t s1_after = -1;
    must(rf_engine_step(e, s1_last, nullptr, &s1_after), "seq1 after");

    /* Restore seq 1 to HEAD (below prefix_len) and verify exact prefill parity. */
    must(rf_engine_restore(e, RF_SNAPSHOT_HEAD), "restore below prefix");
    RF_CHECK_UINT_EQ(rf_engine_position(e), HEAD);
    int32_t got_96_again = -1;
    must(rf_engine_prefill(e, long_p + HEAD, LONG_P - HEAD, nullptr, &got_96_again),
         "re-prefill after trim");
    RF_CHECK_INT_EQ(got_96_again, next_96);

    /* Verify seq 0 was untouched by seq 1's divergence and trim. */
    must(rf_engine_use(e, 0), "use 0");
    RF_CHECK_UINT_EQ(rf_engine_position(e), LONG_P + TAIL);
    for (uint32_t i = 0; i < DIV; i++) {
        int32_t got = -1;
        must(rf_engine_step(e, long_p[20 + i], nullptr, &got), "seq0 div");
        RF_CHECK_INT_EQ(got, want0[i]);
    }
    if (e->state_io) {
        /* Save seq 0 while it still holds a shared prefix slab, reset, reload, and verify. */
        char dir[256];
        (void)snprintf(dir, sizeof dir, "/tmp/rifosh-suite-pfx-XXXXXX");
        RF_REQUIRE(mkdtemp(dir) != nullptr);
        const uint32_t saved_pos = rf_engine_position(e);
        int32_t full_seq[LONG_P + TAIL + DIV + 1];
        memcpy(full_seq, long_p, sizeof long_p);
        for (uint32_t i = 0; i < TAIL; i++) {
            full_seq[LONG_P + i] = long_p[i];
        }
        for (uint32_t i = 0; i < DIV; i++) {
            full_seq[LONG_P + TAIL + i] = long_p[20 + i];
        }
        full_seq[saved_pos] = want0[DIV - 1];
        uint8_t fp[RF_SHA256_BYTES];
        rf_kvcache_fingerprint(e->architecture, suite_family.model(),
                               suite_family.draft != nullptr ? suite_family.draft() : nullptr,
                               false, 0, false, fp);
        uint64_t written = 0;
        const bool saved_ok = rf_kvcache_save(dir, 0, fp, full_seq, saved_pos, nullptr, 0,
                                              suite_save_cb, e, &written);
        RF_CHECK(saved_ok && written > 0);
        int32_t expect_next = -1;
        must(rf_engine_step(e, want0[DIV - 1], nullptr, &expect_next), "expect next");
        must(rf_engine_reset(e), "reset before load");
        uint32_t restored = 0;
        const bool loaded_ok = rf_kvcache_restore_best(dir, fp, full_seq, saved_pos + 1, nullptr, 0,
                                                       1, suite_load_cb, e, &restored);
        RF_CHECK(loaded_ok && restored == saved_pos);
        if (loaded_ok && restored == saved_pos) {
            int32_t loaded_next = -1;
            must(rf_engine_step(e, want0[DIV - 1], nullptr, &loaded_next), "loaded next");
            RF_CHECK_INT_EQ(loaded_next, expect_next);
        }
        remove_temp_kv_dir(dir);
    }

    must(rf_engine_reset(e), "reset 0");
    must(rf_engine_use(e, 1), "use 1");
    must(rf_engine_reset(e), "reset 1");
    must(rf_engine_use(e, 0), "use 0");
}

/* NVMe state persistence: saving mid-sequence, resetting, and restoring reproduces exact plain
 * and (when present) drafted continuation tokens. */
RF_TEST(state_io_roundtrip_gives_the_same_tokens)
{
    const int32_t *want = reference();
    struct rf_engine *e = engine();
    RF_REQUIRE(e->state_io);

    char dir[256];
    (void)snprintf(dir, sizeof dir, "/tmp/rifosh-suite-kv-XXXXXX");
    RF_REQUIRE(mkdtemp(dir) != nullptr);

    must(rf_engine_use(e, 0), "use");
    must(rf_engine_reset(e), "reset");
    int32_t next = -1;
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &next), "prefill");
    RF_CHECK_INT_EQ(next, want[0]);
    const uint32_t split = 6;
    follows(e, 0, split); /* sequence now holds prompt[0..n_prompt) + want[0..split) */

    const uint32_t saved_n = n_prompt + split;
    int32_t full_seq[PROMPT_MAX + STEPS];
    memcpy(full_seq, prompt, (size_t)n_prompt * sizeof *full_seq);
    memcpy(full_seq + n_prompt, want, (size_t)(split + 1) * sizeof *full_seq);

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint(e->architecture, suite_family.model(),
                           suite_family.draft != nullptr ? suite_family.draft() : nullptr, false, 0,
                           false, fp);
    uint64_t written = 0;
    const bool saved_ok =
        rf_kvcache_save(dir, 0, fp, full_seq, saved_n, nullptr, 0, suite_save_cb, e, &written);
    RF_CHECK(saved_ok && written > 0);

    must(rf_engine_reset(e), "reset");
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);

    uint32_t restored = 0;
    const bool loaded_ok = rf_kvcache_restore_best(dir, fp, full_seq, saved_n + 1, nullptr, 0, 1,
                                                   suite_load_cb, e, &restored);
    RF_CHECK(loaded_ok);
    RF_CHECK_UINT_EQ(restored, saved_n);
    RF_CHECK_UINT_EQ(rf_engine_position(e), saved_n);
    if (loaded_ok && restored == saved_n) {
        follows(e, split, STEPS);
    }

    if (e->drafter && loaded_ok && restored == saved_n) {
        must(rf_engine_reset(e), "reset");
        restored = 0;
        const bool reloaded = rf_kvcache_restore_best(dir, fp, full_seq, saved_n + 1, nullptr, 0, 1,
                                                      suite_load_cb, e, &restored);
        RF_CHECK(reloaded && restored == saved_n);
        if (reloaded && restored == saved_n) {
            struct collected got = {0};
            struct rf_spec_stats stats;
            must(rf_engine_speculate(e, &want[split], 1, STEPS - split - 1, collect, &got, &stats),
                 "speculate after disk restore");
            RF_CHECK_UINT_EQ(got.n, STEPS - split - 1);
            (void)same_tokens(got.tokens, want + split + 1, STEPS - split - 1,
                              "drafted after disk restore");
        }
    }
    must(rf_engine_reset(e), "reset");
    remove_temp_kv_dir(dir);
}

/* Multi-sequence continuous batching: advancing two independent sequences in one
 * rf_engine_step_batch() pass matches running each sequence alone, bit for bit, both for n=1
 * plain decode and n>1 multi-token slices, and leaves drafter state intact afterwards. */
RF_TEST(step_batch_matches_single_sequences)
{
    const int32_t *want0 = reference();
    struct rf_engine *e = engine();
    RF_REQUIRE(e->batch_max >= 2);
    if (e->sequences < 2) {
        return;
    }
    /* Compute solo reference for sequence 1 on a different prompt (prompt + 1). */
    int32_t want1[STEPS];
    must(rf_engine_use(e, 1), "use 1");
    must(rf_engine_reset(e), "reset 1");
    greedy(e, prompt + 1, n_prompt - 1, want1, STEPS);

    /* Prefill both sequences independently. */
    int32_t got0[STEPS] = {0};
    int32_t got1[STEPS] = {0};
    must(rf_engine_use(e, 0), "use 0");
    must(rf_engine_reset(e), "reset 0");
    must(rf_engine_prefill(e, prompt, n_prompt, nullptr, &got0[0]), "prefill 0");
    must(rf_engine_use(e, 1), "use 1");
    must(rf_engine_reset(e), "reset 1");
    must(rf_engine_prefill(e, prompt + 1, n_prompt - 1, nullptr, &got1[0]), "prefill 1");

    /* Step both together with n=1 per slot for half the steps. */
    const uint32_t mid = 8;
    for (uint32_t i = 1; i < mid; i++) {
        int32_t p0 = -1;
        int32_t p1 = -1;
        const struct rf_batch_slot slots[2] = {
            {.seq = 0, .tokens = &got0[i - 1], .n = 1, .argmax = &p0},
            {.seq = 1, .tokens = &got1[i - 1], .n = 1, .argmax = &p1},
        };
        must(rf_engine_step_batch(e, slots, 2), "step_batch n=1");
        got0[i] = p0;
        got1[i] = p1;
    }
    (void)same_tokens(got0, want0, mid, "step_batch seq 0");
    (void)same_tokens(got1, want1, mid, "step_batch seq 1");

    /* Also exercise n=2 per slot when batch_max >= 4, plus logits output on seq 0. */
    if (e->batch_max >= 4) {
        float *lo0 = malloc((size_t)2 * e->vocab * sizeof *lo0);
        RF_REQUIRE(lo0 != nullptr);
        if (lo0 == nullptr) {
            return;
        }
        int32_t p1[2] = {-1, -1};
        const int32_t t0[2] = {want0[mid - 1], want0[mid]};
        const int32_t t1[2] = {want1[mid - 1], want1[mid]};
        const struct rf_batch_slot slots[2] = {
            {.seq = 0, .tokens = t0, .n = 2, .logits = lo0},
            {.seq = 1, .tokens = t1, .n = 2, .argmax = p1},
        };
        must(rf_engine_step_batch(e, slots, 2), "step_batch n=2");
        for (uint32_t r = 0; r < 2; r++) {
            const float *row = lo0 + (size_t)r * e->vocab;
            int32_t best = 0;
            for (uint32_t v = 1; v < e->vocab; v++) {
                if (row[v] > row[best]) {
                    best = (int32_t)v;
                }
            }
            RF_CHECK_INT_EQ(best, want0[mid + r]);
            RF_CHECK_INT_EQ(p1[r], want1[mid + r]);
        }
        free(lo0);
        /* Speculation after continuous batching must keep exact parity on both sequences. */
        if (e->drafter) {
            for (uint32_t sq = 0; sq < 2; sq++) {
                const int32_t *w = sq == 0 ? want0 : want1;
                struct collected got = {0};
                struct rf_spec_stats stats;
                must(rf_engine_use(e, sq), "use after batch");
                must(rf_engine_speculate(e, &w[mid + 1], 1, STEPS - mid - 2, collect, &got, &stats),
                     "speculate after step_batch");
                (void)same_tokens(got.tokens, w + mid + 2, STEPS - mid - 2,
                                  "drafted after step_batch");
            }
        }
    }
    must(rf_engine_use(e, 0), "use 0");
    must(rf_engine_reset(e), "reset 0");
    must(rf_engine_use(e, 1), "use 1");
    must(rf_engine_reset(e), "reset 1");
    must(rf_engine_use(e, 0), "use 0");
}

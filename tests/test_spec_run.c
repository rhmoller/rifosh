/*
 * rf_spec_run on a model of its own making: a next token that is a function of everything
 * before it, and a drafter that knows the function but gets every few drafts wrong. The loop
 * must emit plain decoding's tokens, greedy or sampled, whatever the drafter does, and leave
 * the model holding all of them but the last.
 */

#include "rf_spec.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    VOCAB = 13,
    HELD_MAX = 256,
    STEPS = 60,
    PROMPT = 5
};

static constexpr uint32_t never = UINT32_MAX; /* a stop_after that does not come */

static const int32_t prompt[PROMPT] = {3, 1, 4, 1, 5};

/* The pretend model and drafter, and what the test makes them do wrong. */
struct fake {
    int32_t held[HELD_MAX];
    uint32_t n;             /* tokens the model holds */
    uint32_t drafter;       /* tokens the drafter was told to keep */
    uint32_t drafts;        /* made so far */
    uint32_t wrong_every;   /* a wrong draft every so many */
    uint32_t nothing_every; /* a round of no drafts every so many calls; 1: always */
    uint32_t draft_calls;
    uint32_t extra;                                          /* drafts more than asked for */
    uint32_t fail_prompt, fail_draft, fail_batch, fail_keep; /* the call to fail, from 1 */
    uint32_t batch_calls, keep_calls;
    uint32_t peak; /* the most tokens the model held at once */
    float p_min_seen;
};

/* The token after `n` tokens ending in `last`. */
static int32_t following(int32_t last, uint32_t n)
{
    return (int32_t)(((uint32_t)last * 7 + n * 3 + 1) % (uint32_t)VOCAB);
}

/* Its logits: the token first, the one after it second, the rest far behind. */
static void logits_after(int32_t last, uint32_t n, float *logits)
{
    const int32_t top = following(last, n);
    for (int32_t v = 0; v < VOCAB; v++) {
        logits[v] = v == top ? 5.0f : 0.0f;
    }
    logits[(top + 1) % VOCAB] = 4.0f;
}

static bool take(struct fake *k, const int32_t *tokens, size_t n, float *logits, int32_t *picks,
                 bool last_only)
{
    if (n == 0 || k->n + n > HELD_MAX) {
        return false;
    }
    for (size_t t = 0; t < n; t++) {
        k->held[k->n++] = tokens[t];
        k->peak = k->n > k->peak ? k->n : k->peak;
        const bool out = !last_only || t == n - 1;
        const size_t row = last_only ? 0 : t;
        if (out && logits != nullptr) {
            logits_after(tokens[t], k->n, logits + row * VOCAB);
        }
        if (out && picks != nullptr) {
            picks[row] = following(tokens[t], k->n);
        }
    }
    return true;
}

static bool fake_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    struct fake *k = ctx;
    if (k->fail_prompt == 1 || (logits == nullptr) == (next == nullptr)) {
        return false;
    }
    const bool ok = take(k, tokens, n, logits, next, true);
    k->drafter = k->n;
    return ok;
}

static bool fake_draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                       uint32_t *made)
{
    struct fake *k = ctx;
    k->draft_calls++;
    k->p_min_seen = p_min;
    *made = 0;
    if (k->draft_calls == k->fail_draft || k->drafter != k->n) {
        return false; /* (a drafter that was not told what was kept is the loop's error) */
    }
    if (k->nothing_every != 0 && k->draft_calls % k->nothing_every == 0) {
        return true;
    }
    int32_t last = next;
    for (uint32_t i = 0; i < most + k->extra; i++) {
        last = following(last, k->n + 1 + i);
        k->drafts++;
        if (k->wrong_every != 0 && k->drafts % k->wrong_every == 0) {
            last = (last + 2) % VOCAB; /* neither the first nor the second choice */
        }
        drafts[i] = last;
        (*made)++;
    }
    return true;
}

static bool fake_batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    struct fake *k = ctx;
    k->batch_calls++;
    if (k->batch_calls == k->fail_batch || n > RF_SPEC_BATCH_MAX ||
        (logits == nullptr) == (picks == nullptr)) {
        return false;
    }
    return take(k, tokens, n, logits, picks, false);
}

static bool fake_keep(void *ctx, uint32_t keep, uint32_t n)
{
    struct fake *k = ctx;
    k->keep_calls++;
    if (k->keep_calls == k->fail_keep || keep == 0 || keep > n || n > k->n) {
        return false;
    }
    k->n -= n - keep;
    k->drafter = k->n;
    return true;
}

static struct rf_spec_model model_of(struct fake *k)
{
    return (struct rf_spec_model){.ctx = k,
                                  .vocab = VOCAB,
                                  .n_draft_max = RF_SPEC_BATCH_MAX - 1,
                                  .prompt = fake_prompt,
                                  .draft = fake_draft,
                                  .batch = fake_batch,
                                  .keep = fake_keep};
}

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

/* A sampler that takes the second choice every third pick, and counts its picks. */
struct second {
    uint32_t picks;
};

// cppcheck-suppress constParameterCallback ; an rf_pick_fn
// NOLINTNEXTLINE(readability-non-const-parameter): rf_pick_fn's signature
static int32_t pick(void *ctx, float *logits)
{
    struct second *s = ctx;
    int32_t top = 0;
    for (int32_t v = 1; v < VOCAB; v++) {
        top = logits[v] > logits[top] ? v : top;
    }
    s->picks++;
    return s->picks % 3 == 0 ? (top + 1) % VOCAB : top;
}

/* Plain decoding, a token a pass: greedy, or with the sampler. */
static void plain(bool sampled, int32_t *out)
{
    struct fake k = {0};
    struct second s = {0};
    float logits[VOCAB];
    int32_t next = 0;
    RF_REQUIRE(take(&k, prompt, PROMPT, logits, &next, true));
    for (int i = 0; i < STEPS; i++) {
        out[i] = sampled ? pick(&s, logits) : next;
        RF_REQUIRE(take(&k, &out[i], 1, logits, &next, true));
    }
}

static void check_tokens(const struct collected *got, const int32_t *want, uint32_t n,
                         uint32_t n_draft)
{
    RF_CHECK_UINT_EQ(got->n, n);
    for (uint32_t i = 0; i < n && i < got->n; i++) {
        if (got->tokens[i] != want[i]) {
            rf_test_fail(__FILE__, __LINE__, "n_draft %u: token %u is %d, want %d", n_draft, i,
                         got->tokens[i], want[i]);
            return;
        }
    }
}

RF_TEST(greedy_runs_give_the_plain_tokens)
{
    int32_t want[STEPS] = {0};
    plain(false, want);
    for (uint32_t n_draft = 1; n_draft < RF_SPEC_BATCH_MAX; n_draft++) {
        for (uint32_t wrong = 0; wrong <= 5; wrong++) { /* never, always, every 2nd to 5th */
            struct fake k = {.wrong_every = wrong, .nothing_every = 7};
            const struct rf_spec_model m = model_of(&k);
            struct collected got = {.stop_after = never};
            struct rf_spec_stats st;
            RF_CHECK(rf_spec_run(&m, prompt, PROMPT, STEPS, n_draft, 0.25f, nullptr, collect, &got,
                                 &st));
            check_tokens(&got, want, STEPS, n_draft);
            /* the model holds all but the last, and the drafter was told */
            RF_CHECK_UINT_EQ(k.n, PROMPT + STEPS - 1);
            RF_CHECK_UINT_EQ(k.drafter, k.n);
            RF_CHECK(memcmp(k.held + PROMPT, want, (STEPS - 1) * sizeof want[0]) == 0);
            RF_CHECK(k.p_min_seen == 0.25f);
            /* every token but the first comes from a round, its pick or a draft kept; the
             * last round's pick is not emitted when the steps run out on a draft */
            RF_CHECK(st.rounds + st.accepted == STEPS - 1 || st.rounds + st.accepted == STEPS);
            RF_CHECK_UINT_EQ(st.rounds, k.batch_calls);
            RF_CHECK_UINT_EQ(st.rounds, k.keep_calls);
            RF_CHECK_UINT_EQ(st.drafted, k.drafts);
            RF_CHECK(st.accepted <= st.drafted);
            if (wrong == 0) { /* a drafter that is always right: all kept */
                RF_CHECK_UINT_EQ(st.accepted, st.drafted);
            }
            if (wrong == 1) { /* and one that never is: none */
                RF_CHECK_UINT_EQ(st.accepted, 0);
            }
        }
    }
}

RF_TEST(a_sampler_picks_once_for_each_token)
{
    int32_t want[STEPS] = {0};
    int32_t greedy[STEPS] = {0};
    plain(true, want);
    plain(false, greedy);
    RF_CHECK(memcmp(want, greedy, sizeof want) != 0);
    for (uint32_t n_draft = 1; n_draft < RF_SPEC_BATCH_MAX; n_draft++) {
        for (uint32_t wrong = 0; wrong <= 5; wrong++) {
            struct fake k = {.wrong_every = wrong};
            const struct rf_spec_model m = model_of(&k);
            struct second s = {0};
            float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
            const struct rf_spec_sampler sampler = {.pick = pick, .ctx = &s, .logits = logits};
            struct collected got = {.stop_after = never};
            struct rf_spec_stats st;
            RF_CHECK(rf_spec_run(&m, prompt, PROMPT, STEPS, n_draft, 0.0f, &sampler, collect, &got,
                                 &st));
            check_tokens(&got, want, STEPS, n_draft);
            RF_CHECK_UINT_EQ(s.picks, STEPS);
            RF_CHECK_UINT_EQ(k.n, PROMPT + STEPS - 1);
            RF_CHECK(st.rounds + st.accepted == STEPS - 1 || st.rounds + st.accepted == STEPS);
            /* a drafter that is always right for greedy is wrong where the sampler is not */
            RF_CHECK(st.accepted < st.drafted);
        }
    }
    /* no steps: the prompt goes in and nothing is picked */
    struct fake k = {0};
    const struct rf_spec_model m = model_of(&k);
    struct second s = {0};
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    const struct rf_spec_sampler sampler = {.pick = pick, .ctx = &s, .logits = logits};
    struct collected got = {.stop_after = never};
    struct rf_spec_stats st;
    RF_CHECK(rf_spec_run(&m, prompt, PROMPT, 0, 3, 0.0f, &sampler, collect, &got, &st));
    RF_CHECK_UINT_EQ(got.n, 0);
    RF_CHECK_UINT_EQ(s.picks, 0);
    RF_CHECK_UINT_EQ(k.n, PROMPT);
}

/* Stopped anywhere, at the model's own token or at a draft inside a batch, and gone on with
 * the last token as the prompt: the tokens of one run, for both ways of picking. */
RF_TEST(stopping_and_going_on_gives_the_same_tokens)
{
    for (int sampled = 0; sampled < 2; sampled++) {
        int32_t want[STEPS] = {0};
        plain(sampled != 0, want);
        for (uint32_t stop = 1; stop < STEPS; stop++) {
            struct fake k = {.wrong_every = 4};
            const struct rf_spec_model m = model_of(&k);
            struct second s = {0};
            float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
            const struct rf_spec_sampler sampler = {.pick = pick, .ctx = &s, .logits = logits};
            const struct rf_spec_sampler *with = sampled != 0 ? &sampler : nullptr;
            struct collected got = {.stop_after = stop};
            struct rf_spec_stats st;
            RF_CHECK(rf_spec_run(&m, prompt, PROMPT, STEPS, 5, 0.0f, with, collect, &got, &st));
            RF_CHECK_UINT_EQ(got.n, stop);
            RF_CHECK_UINT_EQ(k.n, PROMPT + stop - 1);
            RF_CHECK_UINT_EQ(k.drafter, k.n);
            if (sampled != 0) {
                RF_CHECK_UINT_EQ(s.picks, stop); /* no pick past the stop */
            }
            got.stop_after = never;
            RF_CHECK(rf_spec_run(&m, got.tokens + stop - 1, 1, STEPS - stop, 5, 0.0f, with, collect,
                                 &got, &st));
            check_tokens(&got, want, STEPS, stop);
        }
    }
}

/* The steps run out on a draft: no more is emitted, and the model holds all but the last. No
 * pass held more than that, as plain decoding's last: no draft is made whose row is not read
 * (a round with one token to go is a plain pass). */
RF_TEST(no_token_past_the_steps)
{
    int32_t want[STEPS] = {0};
    plain(false, want);
    for (uint32_t steps = 1; steps <= 20; steps++) {
        struct fake k = {0};
        const struct rf_spec_model m = model_of(&k);
        struct collected got = {.stop_after = never};
        struct rf_spec_stats st;
        RF_CHECK(rf_spec_run(&m, prompt, PROMPT, steps, 7, 0.0f, nullptr, collect, &got, &st));
        check_tokens(&got, want, steps, 7);
        RF_CHECK_UINT_EQ(k.n, PROMPT + steps - 1);
        RF_CHECK_UINT_EQ(k.peak, PROMPT + steps - 1);
        RF_CHECK_UINT_EQ(st.accepted, st.drafted); /* none drafted past the last one wanted */
    }
}

RF_TEST(bad_arguments_and_failures_end_the_run)
{
    struct fake k = {0};
    struct rf_spec_model m = model_of(&k);
    struct collected got = {.stop_after = never};
    struct rf_spec_stats st;
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    struct second s = {0};
    const struct rf_spec_sampler no_pick = {.ctx = &s, .logits = logits};
    const struct rf_spec_sampler no_rows = {.pick = pick, .ctx = &s};
    RF_CHECK(!rf_spec_run(&m, prompt, 0, 4, 3, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 0, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK(
        !rf_spec_run(&m, prompt, PROMPT, 4, RF_SPEC_BATCH_MAX, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, -0.1f, nullptr, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, 1.5f, nullptr, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, NAN, nullptr, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, 0.0f, &no_pick, collect, &got, &st));
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, 0.0f, &no_rows, collect, &got, &st));
    m.n_draft_max = 2; /* the model's own limit */
    RF_CHECK(!rf_spec_run(&m, prompt, PROMPT, 4, 3, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK_UINT_EQ(k.n, 0); /* none of them reached the model */
    RF_CHECK_UINT_EQ(got.n, 0);

    /* each of the model's calls failing, the first time and later; the tokens until then stand */
    static const struct fake failing[] = {
        {.fail_prompt = 1}, {.fail_draft = 1}, {.fail_draft = 3}, {.fail_batch = 1},
        {.fail_batch = 4},  {.fail_keep = 1},  {.fail_keep = 2},  {.extra = 1},
    };
    int32_t want[STEPS] = {0};
    plain(false, want);
    for (size_t i = 0; i < sizeof failing / sizeof failing[0]; i++) {
        struct fake f = failing[i];
        const struct rf_spec_model fm = model_of(&f);
        struct collected some = {.stop_after = never};
        RF_CHECK(!rf_spec_run(&fm, prompt, PROMPT, STEPS, 3, 0.0f, nullptr, collect, &some, &st));
        RF_CHECK(some.n < STEPS);
        RF_CHECK(memcmp(some.tokens, want, some.n * sizeof want[0]) == 0);
    }
}

/* A drafter that makes nothing is asked less and less: after 2 misses in a row 1 round goes
 * without it, then 2, 4 and 8 at most; one draft and it is asked every round again. */
RF_TEST(rounds_back_off_from_a_drafter_that_makes_nothing)
{
    struct rf_spec_backoff b = {0};
    struct rf_spec_stats st = {0};
    static const uint32_t skips[] = {0, 1, 2, 4, 8, 8, 8, 8, 8};
    for (size_t miss = 0; miss < sizeof skips / sizeof skips[0]; miss++) {
        RF_CHECK(rf_spec_backoff_ask(&b, &st));
        rf_spec_backoff_made(&b, 0);
        for (uint32_t i = 0; i < skips[miss]; i++) {
            RF_CHECK(!rf_spec_backoff_ask(&b, &st));
        }
    }
    RF_CHECK_UINT_EQ(st.skipped, 0 + 1 + 2 + 4 + 8 * 5);
    RF_CHECK(rf_spec_backoff_ask(&b, &st));
    rf_spec_backoff_made(&b, 1);
    RF_CHECK(rf_spec_backoff_ask(&b, &st));
    rf_spec_backoff_made(&b, 0);
    RF_CHECK(rf_spec_backoff_ask(&b, &st)); /* one miss skips nothing */

    /* in a run: the drafter is not asked in the skipped rounds, and the tokens are the same */
    int32_t want[STEPS] = {0};
    plain(false, want);
    struct fake k = {.nothing_every = 1};
    const struct rf_spec_model m = model_of(&k);
    struct collected got = {.stop_after = never};
    RF_CHECK(rf_spec_run(&m, prompt, PROMPT, STEPS, 3, 0.0f, nullptr, collect, &got, &st));
    check_tokens(&got, want, STEPS, 3);
    RF_CHECK_UINT_EQ(st.rounds, STEPS - 1);
    RF_CHECK_UINT_EQ(st.drafted, 0);
    RF_CHECK_UINT_EQ(st.skipped + k.draft_calls, st.rounds);
    RF_CHECK(st.skipped > st.rounds * 3 / 4);
}

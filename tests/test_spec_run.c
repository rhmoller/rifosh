/*
 * rf_spec_run on a model of its own making: a next token that is a function of everything
 * before it, and a drafter that knows the function but gets every few drafts wrong. The loop
 * must emit plain decoding's tokens, greedy or sampled, whatever the drafter does, and leave
 * the model holding all of them but the last.
 */

#include "rf_lookup.h"
#include "rf_sample.h"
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

RF_TEST(lookup_finds_longest_most_recent_match_and_skips_images)
{
    /* Two occurrences of [10, 11, 12]: an earlier 4-token match [9, 10, 11, 12] -> [50, 51, 52],
     * and a later 3-token match [8, 10, 11, 12] -> [60, 61], plus an image span (-1) right after
     * a match that must not be proposed. */
    const int32_t hist[] = {9, 10, 11, 12, 50, 51, 52, 8,  10, 11, 12, 60, 61,
                            7, 10, 11, 12, -1, 70, 8,  10, 11, 12, 80, 81};
    struct rf_lookup l = {0};
    RF_REQUIRE(rf_lookup_init(&l, hist, sizeof hist / sizeof hist[0]));

    /* End with [9, 10, 11, 12]: longest match is length 4 -> [50, 51, 52] */
    rf_lookup_push(&l, 9);
    rf_lookup_push(&l, 10);
    rf_lookup_push(&l, 11);
    rf_lookup_push(&l, 12);
    int32_t out[7] = {0};
    uint32_t mlen = 0;
    const uint32_t n4 = rf_lookup_propose(&l, 5, 4, out, &mlen);
    RF_CHECK_UINT_EQ(mlen, 4);
    RF_CHECK_UINT_EQ(n4, 4);
    RF_CHECK_INT_EQ(out[0], 50);
    RF_CHECK_INT_EQ(out[1], 51);
    RF_CHECK_INT_EQ(out[2], 52);

    /* End with [8, 10, 11, 12]: two length-4 matches exist; most recent wins -> [80, 81] */
    rf_lookup_push(&l, 8);
    rf_lookup_push(&l, 10);
    rf_lookup_push(&l, 11);
    rf_lookup_push(&l, 12);
    const uint32_t n_rec = rf_lookup_propose(&l, 2, 4, out, &mlen);
    RF_CHECK_UINT_EQ(mlen, 4);
    RF_CHECK_UINT_EQ(n_rec, 2);
    RF_CHECK_INT_EQ(out[0], 80);
    RF_CHECK_INT_EQ(out[1], 81);

    /* End with [7, 10, 11, 12] on a fresh index: that occurrence is followed by image token -1,
     * so it is skipped and falls back to the most recent 3-gram [10, 11, 12] -> [80, 81]. */
    rf_lookup_free(&l);
    RF_REQUIRE(rf_lookup_init(&l, hist, sizeof hist / sizeof hist[0]));
    rf_lookup_push(&l, 7);
    rf_lookup_push(&l, 10);
    rf_lookup_push(&l, 11);
    rf_lookup_push(&l, 12);
    RF_CHECK_UINT_EQ(rf_lookup_propose(&l, 5, 4, out, &mlen), 0);
    const uint32_t n3 = rf_lookup_propose(&l, 5, 3, out, &mlen);
    RF_CHECK_UINT_EQ(mlen, 3);
    RF_CHECK(n3 >= 2 && n3 <= 3);
    RF_CHECK_INT_EQ(out[0], 80);
    rf_lookup_free(&l);
}

/* Lookup-only drafting (m.draft == nullptr) and hybrid drafting (lookup ahead of m.draft)
 * both match plain decoding bit-for-bit, and sampled adaptive drafting shrinks wasted drafts
 * when the sampler disagrees with the drafter. */
RF_TEST(lookup_and_sampled_policy_match_plain_and_save_work)
{
    int32_t want[STEPS] = {0};
    plain(false, want);
    /* Build a history containing the exact target sequence after a 4-token prefix. */
    int32_t history[PROMPT + STEPS];
    memcpy(history, prompt, PROMPT * sizeof history[0]);
    memcpy(history + PROMPT, want, STEPS * sizeof history[0]);

    /* 1. Lookup-only (m.draft == nullptr) */
    struct fake k_only = {0};
    struct rf_spec_model m_only = model_of(&k_only);
    m_only.draft = nullptr;
    m_only.lookup_tokens = history;
    m_only.n_lookup_tokens = PROMPT + STEPS;
    struct collected got_only = {.stop_after = never};
    struct rf_spec_stats st_only = {0};
    RF_CHECK(rf_spec_run(&m_only, prompt, PROMPT, STEPS, 5, 0.0f, nullptr, collect, &got_only,
                         &st_only));
    check_tokens(&got_only, want, STEPS, 5);
    RF_CHECK_UINT_EQ(k_only.draft_calls, 0);
    RF_CHECK(st_only.lookup_drafted > 0);
    RF_CHECK_UINT_EQ(st_only.lookup_accepted, st_only.lookup_drafted);

    /* 2. Hybrid (lookup + neural drafter): lookup pre-empts neural drafter on 5+ matches,
     * and bursts up to 5 drafts per round even when neural n_draft is smaller (3). */
    struct fake k_hyb = {0};
    struct rf_spec_model m_hyb = model_of(&k_hyb);
    m_hyb.lookup_tokens = history;
    m_hyb.n_lookup_tokens = PROMPT + STEPS;
    struct collected got_hyb = {.stop_after = never};
    struct rf_spec_stats st_hyb = {0};
    RF_CHECK(
        rf_spec_run(&m_hyb, prompt, PROMPT, STEPS, 3, 0.0f, nullptr, collect, &got_hyb, &st_hyb));
    check_tokens(&got_hyb, want, STEPS, 3);
    RF_CHECK(st_hyb.lookup_accepted > STEPS / 2);
    RF_CHECK(k_hyb.draft_calls < 3);
    RF_CHECK(st_hyb.rounds < STEPS / 4); /* > 4 tokens/round proves lookup burst past n_draft=3 */

    /* 3. Sampled adaptive policy: on 0% acceptance, shrinks draft count and skips rounds */
    int32_t want_s[STEPS] = {0};
    plain(true, want_s);
    struct fake k_bad = {.wrong_every = 1};
    const struct rf_spec_model m_bad = model_of(&k_bad);
    struct second s = {0};
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    const struct rf_spec_sampler sampler = {.pick = pick, .ctx = &s, .logits = logits};
    struct collected got_s = {.stop_after = never};
    struct rf_spec_stats st_s = {0};
    RF_CHECK(rf_spec_run(&m_bad, prompt, PROMPT, STEPS, 7, 0.0f, &sampler, collect, &got_s, &st_s));
    check_tokens(&got_s, want_s, STEPS, 7);
    RF_CHECK_UINT_EQ(s.picks, STEPS);
    RF_CHECK(st_s.skipped > 0);
    RF_CHECK(st_s.drafted < st_s.rounds * 2);

    /* 4. cheap_verify (dense models): keeps full n_draft under sampling without shrinking
     * (only the final 1-token round with left == 0 skips drafting). */
    struct fake k_dense = {.wrong_every = 1};
    struct rf_spec_model m_dense = model_of(&k_dense);
    m_dense.cheap_verify = true;
    struct second s_dense = {0};
    const struct rf_spec_sampler sampler_dense = {.pick = pick, .ctx = &s_dense, .logits = logits};
    struct collected got_dense = {.stop_after = never};
    struct rf_spec_stats st_dense = {0};
    RF_CHECK(rf_spec_run(&m_dense, prompt, PROMPT, STEPS, 15, 0.0f, &sampler_dense, collect,
                         &got_dense, &st_dense));
    check_tokens(&got_dense, want_s, STEPS, 15);
    RF_CHECK_UINT_EQ(s_dense.picks, STEPS);
    RF_CHECK_UINT_EQ(st_dense.skipped, 1);
    RF_CHECK(st_dense.drafted > st_dense.rounds * 8);

    /* 5. cheap_verify + hybrid lookup: strong lookup hits burst all the way to n_draft_max (15)
     * even when neural n_draft is smaller (7). */
    struct fake k_dburst = {0};
    struct rf_spec_model m_dburst = model_of(&k_dburst);
    m_dburst.cheap_verify = true;
    m_dburst.lookup_tokens = history;
    m_dburst.n_lookup_tokens = PROMPT + STEPS;
    struct collected got_dburst = {.stop_after = never};
    struct rf_spec_stats st_dburst = {0};
    RF_CHECK(rf_spec_run(&m_dburst, prompt, PROMPT, STEPS, 7, 0.0f, nullptr, collect, &got_dburst,
                         &st_dburst));
    check_tokens(&got_dburst, want, STEPS, 7);
    RF_CHECK(st_dburst.lookup_accepted > STEPS * 2 / 3);
    RF_CHECK(st_dburst.rounds <= 6); /* > 10 tokens/round proves burst past n_draft=7 up to 15 */
}

static int32_t pick_fail_on(void *ctx, float *logits)
{
    uint32_t *left = ctx;
    if (*left == 0) {
        return -1;
    }
    (*left)--;
    struct second s = {0};
    return pick(&s, logits);
}

static bool greedy_bad_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits,
                              int32_t *next)
{
    if (!fake_prompt(ctx, tokens, n, logits, next)) {
        return false;
    }
    if (next != nullptr) {
        *next = -1;
    }
    return true;
}

RF_TEST(invalid_token_from_pick_or_greedy_fails_without_emitting)
{
    /* Sampler pick returning -1 on first token */
    struct fake k1 = {0};
    const struct rf_spec_model m1 = model_of(&k1);
    uint32_t left1 = 0;
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    const struct rf_spec_sampler s1 = {.pick = pick_fail_on, .ctx = &left1, .logits = logits};
    struct collected got1 = {.stop_after = never};
    struct rf_spec_stats st1 = {0};
    RF_CHECK(!rf_spec_run(&m1, prompt, PROMPT, STEPS, 3, 0.0f, &s1, collect, &got1, &st1));
    RF_CHECK_UINT_EQ(got1.n, 0);

    /* Sampler pick returning -1 during verify */
    struct fake k2 = {0};
    const struct rf_spec_model m2 = model_of(&k2);
    uint32_t left2 = 2;
    const struct rf_spec_sampler s2 = {.pick = pick_fail_on, .ctx = &left2, .logits = logits};
    struct collected got2 = {.stop_after = never};
    struct rf_spec_stats st2 = {0};
    RF_CHECK(!rf_spec_run(&m2, prompt, PROMPT, STEPS, 3, 0.0f, &s2, collect, &got2, &st2));
    RF_CHECK_UINT_EQ(got2.n, 2);

    /* Greedy prompt returning -1 (e.g. GPU argmax on all-NaN logits) */
    struct fake k3 = {0};
    struct rf_spec_model m3 = model_of(&k3);
    m3.prompt = greedy_bad_prompt;
    struct collected got3 = {.stop_after = never};
    struct rf_spec_stats st3 = {0};
    RF_CHECK(!rf_spec_run(&m3, prompt, PROMPT, STEPS, 3, 0.0f, nullptr, collect, &got3, &st3));
    RF_CHECK_UINT_EQ(got3.n, 0);
}

/* Rejection-sampling harness: a uniform 4-token target distribution (0..3) where greedy
 * exact-match accepts only ~25% of drafts, while an exact sampled drafter accepts 100%. */
struct rej_model {
    uint32_t pos;
    uint32_t draft_calls;
    bool mismatch; /* when true, drafter skews heavily away from target */
};

static void fill_uniform4(float *logits)
{
    for (int i = 0; i < VOCAB; i++) {
        logits[i] = i < 4 ? 0.0f : -1e9f;
    }
}

static bool rej_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    (void)tokens;
    struct rej_model *r = ctx;
    r->pos += (uint32_t)n;
    if (logits != nullptr) {
        fill_uniform4(logits);
    }
    if (next != nullptr) {
        *next = 0;
    }
    return true;
}

static bool rej_batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    (void)tokens;
    struct rej_model *r = ctx;
    r->pos += n;
    for (uint32_t i = 0; i < n; i++) {
        if (logits != nullptr) {
            fill_uniform4(logits + (size_t)i * VOCAB);
        }
        if (picks != nullptr) {
            picks[i] = 0;
        }
    }
    return true;
}

static bool rej_keep(void *ctx, uint32_t kept, uint32_t n)
{
    struct rej_model *r = ctx;
    r->pos -= n - kept;
    return true;
}

static bool rej_draft_sample(void *ctx, int32_t next, uint32_t most, float p_min,
                             const struct rf_sample_params *sp, rf_uniform_fn uniform,
                             void *rng_ctx, int32_t *drafts, struct rf_draft_dist *dists,
                             uint32_t *made)
{
    (void)next;
    (void)p_min;
    (void)sp;
    struct rej_model *r = ctx;
    r->draft_calls++;
    const float probs[4] = {r->mismatch ? 0.85f : 0.25f, r->mismatch ? 0.05f : 0.25f,
                            r->mismatch ? 0.05f : 0.25f, r->mismatch ? 0.05f : 0.25f};
    for (uint32_t i = 0; i < most; i++) {
        dists[i] = (struct rf_draft_dist){
            .ids = {0, 1, 2, 3}, .probs = {probs[0], probs[1], probs[2], probs[3]}, .count = 4};
        const double u = uniform(rng_ctx);
        double cum = 0.0;
        int32_t pick_id = 3;
        for (int c = 0; c < 4; c++) {
            cum += (double)probs[c];
            if (u < cum) {
                pick_id = c;
                break;
            }
        }
        drafts[i] = pick_id;
    }
    *made = most;
    return true;
}

static int32_t rej_pick(void *ctx, float *logits)
{
    return rf_sample(ctx, logits);
}

static int32_t rej_verify(void *ctx, float *logits, int32_t draft, const struct rf_draft_dist *q,
                          bool *accepted)
{
    return rf_sample_verify(ctx, logits, draft, q, accepted);
}

static double rej_uniform(void *ctx)
{
    return rf_sampler_uniform(ctx);
}

RF_TEST(rejection_sampling_loop_accepts_exact_drafter_and_preserves_target_distribution)
{
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    const struct rf_sample_params sp = {.temperature = 1.0f, .top_p = 1.0f};

    /* 1. Exact drafter (q == p on uniform 4-token target): 100% of drafts accepted across
     * multiple rounds, and final model position is prompt + steps - 1. */
    struct rej_model r1 = {0};
    const struct rf_spec_model m1 = {.ctx = &r1,
                                     .vocab = VOCAB,
                                     .n_draft_max = 7,
                                     .cheap_verify = true,
                                     .prompt = rej_prompt,
                                     .draft_sample = rej_draft_sample,
                                     .batch = rej_batch,
                                     .keep = rej_keep};
    struct rf_sampler s1 = {0};
    RF_REQUIRE(rf_sampler_init(&s1, VOCAB, sp, 77));
    const struct rf_spec_sampler ss1 = {.pick = rej_pick,
                                        .verify = rej_verify,
                                        .uniform = rej_uniform,
                                        .p = sp,
                                        .ctx = &s1,
                                        .logits = logits};
    struct collected g1 = {.stop_after = never};
    struct rf_spec_stats st1 = {0};
    RF_REQUIRE(rf_spec_run(&m1, prompt, PROMPT, 32, 7, 0.0f, &ss1, collect, &g1, &st1));
    RF_CHECK_UINT_EQ(g1.n, 32);
    RF_CHECK_UINT_EQ(st1.accepted, st1.drafted);
    RF_CHECK(st1.drafted >= 24);
    RF_CHECK_UINT_EQ(r1.pos, PROMPT + 31);
    rf_sampler_free(&s1);

    /* 2. Skewed drafter (85% on token 0 vs uniform 25% target): rejection + residual sampling
     * still produces exact uniform 25% frequencies across 4000 emitted tokens (in 100 runs of 40)
     * and keeps model position exact. */
    uint32_t hist[4] = {0};
    struct rf_sampler s2 = {0};
    RF_REQUIRE(rf_sampler_init(&s2, VOCAB, sp, 101));
    const struct rf_spec_sampler ss2 = {.pick = rej_pick,
                                        .verify = rej_verify,
                                        .uniform = rej_uniform,
                                        .p = sp,
                                        .ctx = &s2,
                                        .logits = logits};
    for (int run = 0; run < 100; run++) {
        struct rej_model r2 = {.mismatch = true};
        const struct rf_spec_model m2 = {.ctx = &r2,
                                         .vocab = VOCAB,
                                         .n_draft_max = 7,
                                         .cheap_verify = true,
                                         .prompt = rej_prompt,
                                         .draft_sample = rej_draft_sample,
                                         .batch = rej_batch,
                                         .keep = rej_keep};
        struct collected g2 = {.stop_after = never};
        struct rf_spec_stats st2 = {0};
        RF_REQUIRE(rf_spec_run(&m2, prompt, PROMPT, 40, 7, 0.0f, &ss2, collect, &g2, &st2));
        RF_CHECK_UINT_EQ(g2.n, 40);
        RF_CHECK_UINT_EQ(r2.pos, PROMPT + 39);
        for (uint32_t i = 0; i < g2.n; i++) {
            RF_REQUIRE(g2.tokens[i] >= 0 && g2.tokens[i] < 4);
            if (g2.tokens[i] >= 0 && g2.tokens[i] < 4) {
                hist[g2.tokens[i]]++;
            }
        }
    }
    for (int c = 0; c < 4; c++) {
        const double p_got = (double)hist[c] / 4000.0;
        RF_CHECK(fabs(p_got - 0.25) < 0.03);
    }
    rf_sampler_free(&s2);

    /* 3. Under cheap_verify + rejection sampling, a short lookup continuation (< 6 drafts)
     * must not preempt the neural rejection-sampling drafter. */
    const int32_t short_hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2};
    struct rej_model r3 = {0};
    const struct rf_spec_model m3 = {.ctx = &r3,
                                     .vocab = VOCAB,
                                     .n_draft_max = 15,
                                     .cheap_verify = true,
                                     .lookup_tokens = short_hist,
                                     .n_lookup_tokens = sizeof short_hist / sizeof short_hist[0],
                                     .prompt = rej_prompt,
                                     .draft_sample = rej_draft_sample,
                                     .batch = rej_batch,
                                     .keep = rej_keep};
    struct rf_sampler s3 = {0};
    RF_REQUIRE(rf_sampler_init(&s3, VOCAB, sp, 55));
    const struct rf_spec_sampler ss3 = {.pick = rej_pick,
                                        .verify = rej_verify,
                                        .uniform = rej_uniform,
                                        .p = sp,
                                        .ctx = &s3,
                                        .logits = logits};
    struct collected g3 = {.stop_after = never};
    struct rf_spec_stats st3 = {0};
    RF_REQUIRE(rf_spec_run(&m3, prompt, PROMPT, 20, 15, 0.0f, &ss3, collect, &g3, &st3));
    RF_CHECK_UINT_EQ(g3.n, 20);
    RF_CHECK_UINT_EQ(st3.lookup_drafted, 0);
    RF_CHECK(r3.draft_calls > 0);
    rf_sampler_free(&s3);
}

/* --- Tree drafting & verification in rf_spec_run ----------------------------------------- */

struct tree_toy {
    uint32_t pos;
    uint32_t tree_batches;
    uint32_t linear_batches;
    uint32_t branch_wins;
    bool linear_only;
    int32_t last_tokens[RF_SPEC_BATCH_MAX];
    int8_t last_parents[RF_SPEC_BATCH_MAX];
    uint32_t last_n;
    int32_t hist[256];
};

static int32_t tree_target_next(uint32_t depth_pos)
{
    return (int32_t)((depth_pos * 3U + 1U) % VOCAB);
}

static bool tree_toy_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits,
                            int32_t *next)
{
    struct tree_toy *t = ctx;
    for (size_t i = 0; i < n; i++) {
        t->hist[t->pos++] = tokens[i];
    }
    const int32_t want = tree_target_next(t->pos);
    if (next != nullptr) {
        *next = want;
    }
    if (logits != nullptr) {
        for (uint32_t v = 0; v < VOCAB; v++) {
            logits[v] = v == (uint32_t)want ? 10.0f : 0.0f;
        }
    }
    return true;
}

// cppcheck-suppress constParameterCallback ; an rf_spec_model callback
static bool tree_toy_draft_tree(void *ctx, int32_t next, uint32_t most, float p_min,
                                const struct rf_sample_params *sp, rf_uniform_fn uniform,
                                void *rng_ctx, int32_t *drafts, int8_t *parents,
                                struct rf_draft_dist *dists, uint32_t *made)
{
    const struct tree_toy *t = ctx;
    (void)next;
    (void)p_min;
    if (t->linear_only || most < 3) {
        const uint32_t k = most < 2 ? most : 2;
        for (uint32_t i = 0; i < k; i++) {
            drafts[i] = tree_target_next(t->pos + 1U + i);
            parents[i] = (int8_t)i;
            if (dists != nullptr) {
                dists[i] = (struct rf_draft_dist){.ids = {drafts[i]}, .probs = {1.0f}, .count = 1};
            }
        }
        *made = k;
        return true;
    }
    /* Branching 4-draft tree where sibling 2 (node 2, parent 0) -> child 4 (node 4, parent 2)
     * carries the winning tokens, while node 1 (parent 0) -> node 3 (parent 1) is wrong! */
    const int32_t win1 = tree_target_next(t->pos + 1U);
    const int32_t win2 = tree_target_next(t->pos + 2U);
    const int32_t wrong1 = (win1 + 1) % VOCAB;
    const int32_t wrong2 = (win2 + 1) % VOCAB;
    drafts[0] = wrong1;
    parents[0] = 0;
    drafts[1] = win1;
    parents[1] = 0;
    uint32_t k = 2;
    if (most >= 4) {
        drafts[2] = wrong2;
        parents[2] = 1;
        drafts[3] = win2;
        parents[3] = 2;
        k = 4;
    } else {
        drafts[2] = win2;
        parents[2] = 2;
        k = 3;
    }
    if (sp != nullptr && dists != nullptr && uniform != nullptr) {
        (void)uniform(rng_ctx);
        for (uint32_t i = 0; i < k; i++) {
            dists[i] = (struct rf_draft_dist){
                .ids = {drafts[i], (drafts[i] + 2) % VOCAB},
                .probs = {0.75f, 0.25f},
                .count = 2,
            };
        }
    }
    *made = k;
    return true;
}

static bool tree_toy_batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits,
                           int32_t *picks)
{
    struct tree_toy *t = ctx;
    t->linear_batches++;
    for (uint32_t i = 0; i < n; i++) {
        t->hist[t->pos + i] = tokens[i];
        const int32_t want = tree_target_next(t->pos + 1U + i);
        if (picks != nullptr) {
            picks[i] = want;
        }
        if (logits != nullptr) {
            float *row = logits + (size_t)i * VOCAB;
            for (uint32_t v = 0; v < VOCAB; v++) {
                row[v] = v == (uint32_t)want ? 10.0f : 0.0f;
            }
        }
    }
    t->pos += n;
    return true;
}

static bool tree_toy_keep(void *ctx, uint32_t kept, uint32_t n)
{
    struct tree_toy *t = ctx;
    t->pos = t->pos - n + kept;
    return true;
}

static bool tree_toy_batch_tree(void *ctx, const int32_t *tokens, const int8_t *parents, uint32_t n,
                                float *logits, int32_t *picks)
{
    struct tree_toy *t = ctx;
    t->tree_batches++;
    t->last_n = n;
    uint32_t depth[RF_SPEC_BATCH_MAX] = {0};
    for (uint32_t i = 0; i < n; i++) {
        t->last_tokens[i] = tokens[i];
        t->last_parents[i] = parents[i];
        depth[i] = i == 0 ? 0U : depth[parents[i]] + 1U;
        const int32_t want = tree_target_next(t->pos + 1U + depth[i]);
        if (picks != nullptr) {
            picks[i] = want;
        }
        if (logits != nullptr) {
            float *row = logits + (size_t)i * VOCAB;
            for (uint32_t v = 0; v < VOCAB; v++) {
                row[v] = v == (uint32_t)want ? 10.0f : -20.0f;
            }
        }
    }
    t->pos += n;
    return true;
}

static bool tree_toy_keep_tree(void *ctx, const uint32_t *path, uint32_t kept, uint32_t n)
{
    struct tree_toy *t = ctx;
    if (n != t->last_n || kept == 0 || kept > n || path[0] != 0) {
        return false;
    }
    const uint32_t base = t->pos - n;
    for (uint32_t i = 0; i < kept; i++) {
        if (i > 0 && t->last_parents[path[i]] != (int8_t)path[i - 1]) {
            return false;
        }
        if (path[i] != i) {
            t->branch_wins++;
        }
        t->hist[base + i] = t->last_tokens[path[i]];
    }
    t->pos = base + kept;
    return true;
}

static int32_t rej_verify_tree(void *ctx, float *logits, const int32_t *drafts,
                               const struct rf_draft_dist *qs, uint32_t n_drafts,
                               int32_t *accepted_index)
{
    return rf_sample_verify_tree(ctx, logits, drafts, qs, n_drafts, accepted_index);
}

RF_TEST(tree_spec_run_verifies_branches_and_falls_back_to_linear_when_unbranched)
{
    /* 1. Greedy branching tree: 2nd sibling & its child win every round; tokens match plain. */
    struct tree_toy ty = {0};
    const struct rf_spec_model m = {.ctx = &ty,
                                    .vocab = VOCAB,
                                    .n_draft_max = 5,
                                    .cheap_verify = true,
                                    .prompt = tree_toy_prompt,
                                    .batch = tree_toy_batch,
                                    .keep = tree_toy_keep,
                                    .draft_tree = tree_toy_draft_tree,
                                    .batch_tree = tree_toy_batch_tree,
                                    .keep_tree = tree_toy_keep_tree};
    struct collected got = {.stop_after = never};
    struct rf_spec_stats st = {0};
    RF_REQUIRE(rf_spec_run(&m, prompt, PROMPT, 16, 4, 0.0f, nullptr, collect, &got, &st));
    RF_CHECK_UINT_EQ(got.n, 16);
    RF_CHECK_UINT_EQ(ty.pos, PROMPT + 15);
    RF_CHECK(ty.tree_batches > 0);
    RF_CHECK(ty.branch_wins > 0);
    for (uint32_t i = 0; i < got.n; i++) {
        RF_CHECK_INT_EQ(got.tokens[i], tree_target_next(PROMPT + i));
    }

    /* 2. Unbranched tree output uses zero-overhead linear batch/keep instead of batch_tree. */
    struct tree_toy lin = {.linear_only = true};
    struct rf_spec_model m_lin = m;
    m_lin.ctx = &lin;
    struct collected got_lin = {.stop_after = never};
    struct rf_spec_stats st_lin = {0};
    RF_REQUIRE(
        rf_spec_run(&m_lin, prompt, PROMPT, 12, 4, 0.0f, nullptr, collect, &got_lin, &st_lin));
    RF_CHECK_UINT_EQ(got_lin.n, 12);
    RF_CHECK_UINT_EQ(lin.tree_batches, 0);
    RF_CHECK(lin.linear_batches > 0);

    /* 3. Sampled multi-child verify_tree + mid-branch stop (emit returns false at step 5). */
    struct tree_toy smp = {0};
    struct rf_spec_model m_smp = m;
    m_smp.ctx = &smp;
    float logits[RF_SPEC_BATCH_MAX * VOCAB] = {0};
    const struct rf_sample_params sp = {.temperature = 1.0f, .top_p = 1.0f};
    struct rf_sampler s = {0};
    RF_REQUIRE(rf_sampler_init(&s, VOCAB, sp, 42));
    const struct rf_spec_sampler ss = {.pick = rej_pick,
                                       .verify = rej_verify,
                                       .verify_tree = rej_verify_tree,
                                       .uniform = rej_uniform,
                                       .p = sp,
                                       .ctx = &s,
                                       .logits = logits};
    struct collected got_smp = {.stop_after = 5};
    struct rf_spec_stats st_smp = {0};
    RF_REQUIRE(rf_spec_run(&m_smp, prompt, PROMPT, 16, 4, 0.0f, &ss, collect, &got_smp, &st_smp));
    RF_CHECK_UINT_EQ(got_smp.n, 5);
    RF_CHECK_UINT_EQ(smp.pos, PROMPT + 4);
    RF_CHECK(smp.tree_batches > 0);
    RF_CHECK(smp.branch_wins > 0);
    for (uint32_t i = 0; i < got_smp.n; i++) {
        RF_CHECK_INT_EQ(got_smp.tokens[i], tree_target_next(PROMPT + i));
    }
    rf_sampler_free(&s);
}

/* Stateful stepper matches rf_spec_run both via rf_spec_stepper_round() and via
 * propose_linear()/commit_linear() (as used by multi-slot continuous batching). */
RF_TEST(stepper_matches_spec_run)
{
    int32_t want[STEPS] = {0};
    plain(false, want);

    /* 1. Single-round stepper (rf_spec_stepper_round). */
    struct fake k1 = {.wrong_every = 4};
    const struct rf_spec_model m1 = model_of(&k1);
    int32_t first = -1;
    RF_REQUIRE(m1.prompt(m1.ctx, prompt, PROMPT, nullptr, &first));
    struct collected got1 = {.stop_after = never};
    RF_REQUIRE(collect(&got1, first));
    struct rf_spec_stats st1 = {0};
    struct rf_spec_stepper *sp1 = nullptr;
    RF_REQUIRE(
        rf_spec_stepper_create(&m1, STEPS, 5, 0.0f, nullptr, collect, &got1, &st1, first, &sp1));
    bool done = false;
    while (!done) {
        RF_REQUIRE(rf_spec_stepper_round(sp1, &done));
    }
    rf_spec_stepper_free(sp1);
    check_tokens(&got1, want, STEPS, 5);
    RF_CHECK_UINT_EQ(k1.n, PROMPT + STEPS - 1);

    /* 2. Batched linear propose/commit (alternating max_drafts = 3 and max_drafts = 0). */
    struct fake k2 = {.wrong_every = 3};
    const struct rf_spec_model m2 = model_of(&k2);
    first = -1;
    RF_REQUIRE(m2.prompt(m2.ctx, prompt, PROMPT, nullptr, &first));
    struct collected got2 = {.stop_after = never};
    RF_REQUIRE(collect(&got2, first));
    struct rf_spec_stats st2 = {0};
    struct rf_spec_stepper *sp2 = nullptr;
    RF_REQUIRE(
        rf_spec_stepper_create(&m2, STEPS, 5, 0.0f, nullptr, collect, &got2, &st2, first, &sp2));
    done = false;
    uint32_t turn = 0;
    while (!done) {
        int32_t toks[RF_SPEC_BATCH_MAX] = {0};
        int32_t picks[RF_SPEC_BATCH_MAX] = {0};
        uint32_t n = 0;
        const uint32_t cap = (turn++ % 2u == 0u) ? 3u : 0u;
        RF_REQUIRE(rf_spec_stepper_propose_linear(sp2, cap, toks, &n));
        RF_REQUIRE(m2.batch(m2.ctx, toks, n, nullptr, picks));
        RF_REQUIRE(rf_spec_stepper_commit_linear(sp2, nullptr, picks, &done));
    }
    rf_spec_stepper_free(sp2);
    check_tokens(&got2, want, STEPS, 3);
    RF_CHECK_UINT_EQ(k2.n, PROMPT + STEPS - 1);
}

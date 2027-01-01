/*
 * rf_sample: the filters on small hand-made distributions, and draw for draw against a plain
 * reference (the whole vocabulary sorted) on a large random one.
 */

#include "rf_sample.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DRAWS 20000

/* Logits for the given probabilities (softmax gives them back). */
static void logits_of(const double *probs, uint32_t n, float *logits)
{
    for (uint32_t i = 0; i < n; i++) {
        logits[i] = (float)log(probs[i]);
    }
}

/* How often each token comes out in DRAWS draws. */
static void histogram(struct rf_sample_params p, const float *logits, uint32_t n, uint32_t *hits)
{
    memset(hits, 0, n * sizeof *hits);
    struct rf_sampler s;
    if (!rf_sampler_init(&s, n, p, 42)) {
        rf_test_fail(__FILE__, __LINE__, "init");
        return;
    }
    float *work = malloc(n * sizeof *work);
    for (int d = 0; d < DRAWS && work != nullptr; d++) {
        memcpy(work, logits, n * sizeof *work);
        const int32_t t = rf_sample(&s, work);
        if (t >= 0 && (uint32_t)t < n) {
            hits[t]++;
        }
    }
    free(work);
    rf_sampler_free(&s);
}

static const double four[4] = {0.5, 0.3, 0.15, 0.05};

RF_TEST(greedy_is_the_argmax)
{
    /* the first of tied maxima, past the vectorized part (and a NaN never) */
    float tied[40] = {0};
    tied[3] = NAN;
    tied[21] = 5.0f;
    tied[37] = 5.0f;
    struct rf_sampler g;
    RF_REQUIRE(rf_sampler_init(&g, 40, (struct rf_sample_params){.top_p = 1.0f}, 1));
    RF_CHECK_INT_EQ(rf_sample(&g, tied), 21);
    tied[38] = 6.0f; /* in the tail after the last 16 */
    RF_CHECK_INT_EQ(rf_sample(&g, tied), 38);
    rf_sampler_free(&g);
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    histogram((struct rf_sample_params){.temperature = 0.0f, .top_p = 1.0f}, logits, 4, hits);
    RF_CHECK_UINT_EQ(hits[0], DRAWS);
    struct rf_sampler s;
    RF_REQUIRE(rf_sampler_init(&s, 4, (struct rf_sample_params){.top_p = 1.0f}, 1));
    RF_CHECK(rf_sampler_greedy(&s));
    rf_sampler_free(&s);
}

RF_TEST(temperature_one_follows_the_softmax)
{
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    histogram(rf_sample_defaults(), logits, 4, hits);
    for (int i = 0; i < 4; i++) {
        RF_CHECK_NEAR((double)hits[i] / (double)DRAWS, four[i], 0.015, 0.0);
    }
}

RF_TEST(no_filter_never_draws_a_nan_or_minus_infinity)
{
    /* the draw with no filter weighs every logit where it is: those two weigh nothing, even
     * last, where rounding could take a draw past the rest */
    float logits[24];
    for (int i = 0; i < 24; i++) {
        logits[i] = (float)(i % 3);
    }
    logits[1] = NAN; /* (not 0: argmax takes a NaN there for the max) */
    logits[5] = -INFINITY;
    logits[22] = NAN;
    logits[23] = -INFINITY;
    uint32_t hits[24];
    histogram(rf_sample_defaults(), logits, 24, hits);
    RF_CHECK_UINT_EQ(hits[1] + hits[5] + hits[22] + hits[23], 0);
    RF_CHECK(hits[20] > 0); /* the last that can come out does */
}

RF_TEST(top_p_keeps_the_token_that_crosses)
{
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    /* 0.5 then 0.8: the second token crosses 0.7 and stays; renormalized 0.625 / 0.375 */
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 0.7f}, logits, 4, hits);
    RF_CHECK_UINT_EQ(hits[2] + hits[3], 0);
    RF_CHECK_NEAR((double)hits[0] / (double)DRAWS, 0.625, 0.015, 0.0);
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 0.79f}, logits, 4, hits);
    RF_CHECK_UINT_EQ(hits[2] + hits[3], 0);
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 0.81f}, logits, 4, hits);
    RF_CHECK(hits[2] > 0);
    RF_CHECK_UINT_EQ(hits[3], 0);
}

RF_TEST(top_p_after_top_k_is_of_what_top_k_kept)
{
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    /* top 2 renormalized: 0.625, 0.375; top_p 0.6 then keeps the first alone */
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 0.6f, .top_k = 2}, logits, 4,
              hits);
    RF_CHECK_UINT_EQ(hits[0], DRAWS);
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 1.0f, .top_k = 3}, logits, 4,
              hits);
    RF_CHECK_UINT_EQ(hits[3], 0);
    RF_CHECK_NEAR((double)hits[2] / (double)DRAWS, 0.15 / 0.95, 0.015, 0.0);
}

/*
 * Top-k cuts the raw logits, before the temperature: with only 3 tokens near the best and the
 * rest 34 nats below, top-k of 10 keeps 7 of those (the first ids of the tie), and at temperature
 * 10 each comes out about 1% of the time; no other does.
 */
RF_TEST(top_k_reaches_past_the_tokens_near_the_best)
{
    enum {
        N = 1000
    };
    static float logits[N];
    static uint32_t hits[N];
    for (uint32_t i = 0; i < N; i++) {
        logits[i] = -20.0f;
    }
    logits[500] = 14.0f;
    logits[600] = 13.0f;
    logits[700] = 12.0f;
    histogram((struct rf_sample_params){.temperature = 10.0f, .top_p = 1.0f, .top_k = 10}, logits,
              N, hits);
    uint32_t tail = 0;
    uint32_t others = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (i < 7) {
            RF_CHECK(hits[i] > 0);
            tail += hits[i];
        } else if (i != 500 && i != 600 && i != 700) {
            others += hits[i];
        }
    }
    RF_CHECK(tail > DRAWS / 20);
    RF_CHECK_UINT_EQ(others, 0);
}

RF_TEST(min_p_is_relative_to_the_best)
{
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    /* at least 0.5 * 0.5 = 0.25: the first two */
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.5f}, logits,
              4, hits);
    RF_CHECK_UINT_EQ(hits[2] + hits[3], 0);
    RF_CHECK(hits[1] > 0);
    /* the same after top-p */
    histogram((struct rf_sample_params){.temperature = 1.0f, .top_p = 0.99f, .min_p = 0.5f}, logits,
              4, hits);
    RF_CHECK_UINT_EQ(hits[2] + hits[3], 0);
}

RF_TEST(temperature_sharpens_and_flattens)
{
    float logits[4];
    logits_of(four, 4, logits);
    uint32_t hits[4];
    histogram((struct rf_sample_params){.temperature = 0.1f, .top_p = 1.0f}, logits, 4, hits);
    RF_CHECK(hits[0] > DRAWS * 99 / 100);
    histogram((struct rf_sample_params){.temperature = 100.0f, .top_p = 1.0f}, logits, 4, hits);
    RF_CHECK(hits[3] > DRAWS / 5);
}

RF_TEST(penalties_lower_generated_tokens)
{
    struct rf_sampler s;
    RF_REQUIRE(rf_sampler_init(&s, 3,
                               (struct rf_sample_params){.top_p = 1.0f,
                                                         .presence_penalty = 1.0f,
                                                         .frequency_penalty = 0.5f},
                               1));
    RF_CHECK(!rf_sampler_greedy(&s));
    rf_sampler_accept(&s, 0);
    rf_sampler_accept(&s, 0);
    rf_sampler_accept(&s, 1);
    rf_sampler_accept(&s, 7); /* out of range: ignored */
    float logits[3] = {3.0f, 2.0f, 1.2f};
    /* 3 - 1 - 2 * 0.5 = 1; 2 - 1 - 0.5 = 0.5; 1.2 untouched */
    RF_CHECK_INT_EQ(rf_sample(&s, logits), 2);
    RF_CHECK_NEAR(logits[0], 1.0, 1e-6, 0.0);
    RF_CHECK_NEAR(logits[1], 0.5, 1e-6, 0.0);
    RF_CHECK_NEAR(logits[2], 1.2, 1e-6, 0.0);
    rf_sampler_free(&s);
}

/* ------------------------------------------------ against a plain reference, draw for draw */

struct ref {
    float logit;
    int32_t id;
};

static int ref_order(const void *pa, const void *pb)
{
    const struct ref *a = pa;
    const struct ref *b = pb;
    if (a->logit != b->logit) {
        return a->logit < b->logit ? 1 : -1;
    }
    return (a->id > b->id) - (a->id < b->id);
}

/* The filters by their definitions over the whole sorted vocabulary, then the draw with u. */
static int32_t reference(const float *logits, uint32_t n, struct rf_sample_params p, double u,
                         struct ref *r)
{
    for (uint32_t i = 0; i < n; i++) {
        r[i] = (struct ref){logits[i], (int32_t)i};
    }
    const bool sorted = (p.top_k > 0 && p.top_k < n) || p.top_p < 1.0f;
    if (sorted) {
        qsort(r, n, sizeof *r, ref_order);
    }
    float max = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        max = fmaxf(max, logits[i]);
    }
    uint32_t keep = n;
    if (p.top_k > 0 && p.top_k < keep) {
        keep = p.top_k;
    }
    if (p.top_p < 1.0f) {
        double z = 0.0;
        for (uint32_t i = 0; i < keep; i++) {
            z += exp((double)(r[i].logit - max));
        }
        double cum = 0.0;
        for (uint32_t i = 0; i < keep; i++) {
            cum += exp((double)(r[i].logit - max)) / z;
            if (cum >= (double)p.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    uint32_t m = 0;
    for (uint32_t i = 0; i < keep; i++) {
        if (p.min_p <= 0.0f || r[i].logit >= max + logf(p.min_p) || (sorted && i == 0)) {
            r[m++] = r[i];
        }
    }
    double z = 0.0;
    for (uint32_t i = 0; i < m; i++) {
        z += exp((double)(r[i].logit - max) / (double)p.temperature);
    }
    const double target = u * z;
    double cum = 0.0;
    for (uint32_t i = 0; i < m; i++) {
        cum += exp((double)(r[i].logit - max) / (double)p.temperature);
        if (target < cum) {
            return r[i].id;
        }
    }
    return r[m - 1].id;
}

enum {
    REF_N = 50000,
    REF_ROUNDS = 200
};

/* REF_ROUNDS draws from random logits by s and by the reference with twin's uniforms: how many
 * agree. */
static uint32_t draws_agreeing(struct rf_sample_params p, float *logits, float *work, struct ref *r,
                               struct rf_sampler *s, struct rf_sampler *twin,
                               struct rf_sampler *noise)
{
    enum {
        N = REF_N,
        ROUNDS = REF_ROUNDS
    };
    uint32_t same = 0;
    for (int round = 0; round < ROUNDS; round++) {
        /* a peaked head over a long flat tail, as language models give; every other round the
         * tail deep below it, so that top-k finds k near the max in one pass (k 20 of the
         * head's 30) or has to count (more than 30) */
        const float tail = round % 2 == 0 ? 0.0f : -40.0f; /* the head at 8 to 14 */
        for (uint32_t i = 0; i < N; i++) {
            logits[i] = tail + (float)rf_sampler_uniform(noise) * 4.0f;
        }
        for (int h = 0; h < 30; h++) {
            const uint32_t at = (uint32_t)(rf_sampler_uniform(noise) * (double)N);
            logits[at] = (round % 2 == 0 ? logits[at] : 0.0f) + 8.0f + (float)(h % 7);
        }
        memcpy(work, logits, N * sizeof *work);
        const int32_t got = rf_sample(s, work);
        const int32_t want = reference(logits, N, p, rf_sampler_uniform(twin), r);
        same += got == want;
    }
    return same;
}

static void check_against_reference(struct rf_sample_params p)
{
    float *logits = malloc(REF_N * sizeof *logits);
    float *work = malloc(REF_N * sizeof *work);
    struct ref *r = malloc(REF_N * sizeof *r);
    struct rf_sampler s = {0};
    struct rf_sampler twin = {0};  /* the same seed: its uniforms are the draws' */
    struct rf_sampler noise = {0}; /* the random logits' source */
    if (logits == nullptr || work == nullptr || r == nullptr || !rf_sampler_init(&s, REF_N, p, 7) ||
        !rf_sampler_init(&twin, REF_N, p, 7) || !rf_sampler_init(&noise, 1, p, 3)) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
    } else {
        const uint32_t same = draws_agreeing(p, logits, work, r, &s, &twin, &noise);
        /* exact but for the sums' rounding, which can move a draw that lands on a boundary */
        if (!RF_CHECK(same >= REF_ROUNDS - 1)) {
            (void)fprintf(stderr, "  t %g p %g k %u min_p %g: %u of %d\n", (double)p.temperature,
                          (double)p.top_p, p.top_k, (double)p.min_p, same, REF_ROUNDS);
        }
    }
    rf_sampler_free(&noise);
    rf_sampler_free(&s);
    rf_sampler_free(&twin);
    free(logits);
    free(work);
    free(r);
}

RF_TEST(draws_match_a_full_sort_reference)
{
    check_against_reference((struct rf_sample_params){.temperature = 1.0f, .top_p = 1.0f});
    /* the weights' exponents down to -2700: most underflow to 0, in libm's exp and the
     * sampler's own */
    check_against_reference((struct rf_sample_params){.temperature = 0.02f, .top_p = 1.0f});
    check_against_reference((struct rf_sample_params){.temperature = 0.7f, .top_p = 0.9f});
    check_against_reference(
        (struct rf_sample_params){.temperature = 1.0f, .top_p = 0.95f, .top_k = 20});
    check_against_reference(
        (struct rf_sample_params){.temperature = 0.8f, .top_p = 1.0f, .top_k = 40});
    check_against_reference(
        (struct rf_sample_params){.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.05f});
    check_against_reference(
        (struct rf_sample_params){.temperature = 1.3f, .top_p = 0.5f, .top_k = 100, .min_p = 0.1f});
}

RF_TEST(a_seed_repeats)
{
    struct rf_sampler a;
    struct rf_sampler b;
    RF_REQUIRE(rf_sampler_init(&a, 4, rf_sample_defaults(), 99));
    RF_REQUIRE(rf_sampler_init(&b, 4, rf_sample_defaults(), 99));
    for (int i = 0; i < 100; i++) {
        RF_CHECK(rf_sampler_uniform(&a) == rf_sampler_uniform(&b));
    }
    rf_sampler_free(&a);
    rf_sampler_free(&b);
}

/* Draws a token from a sparse draft distribution q using u01 in [0, 1). */
static int32_t sample_from_q(const struct rf_draft_dist *q, double u01)
{
    const uint32_t n = q->count <= RF_DRAFT_DIST_MAX ? q->count : RF_DRAFT_DIST_MAX;
    if (n == 0) {
        return 0;
    }
    double cum = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        cum += (double)q->probs[i];
        if (u01 < cum) {
            return q->ids[i];
        }
    }
    return q->ids[n - 1];
}

/* Computes exact normalized target probabilities over `logits` (length N) under `p`. */
static void exact_target_probs(const float *logits, uint32_t n, struct rf_sample_params p,
                               double *out)
{
    struct ref r[16] = {0};
    for (uint32_t i = 0; i < n; i++) {
        r[i] = (struct ref){.logit = logits[i], .id = (int32_t)i};
        out[i] = 0.0;
    }
    qsort(r, n, sizeof *r, ref_order);
    uint32_t m = p.top_k > 0 && p.top_k < n ? p.top_k : n;
    const float max = r[0].logit;
    if (p.top_p < 1.0f) {
        double z = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            z += exp((double)(r[i].logit - max));
        }
        double cum = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            cum += exp((double)(r[i].logit - max)) / z;
            if (cum >= (double)p.top_p) {
                m = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f) {
        const float floor = max + logf(p.min_p);
        uint32_t keep = 1;
        while (keep < m && r[keep].logit >= floor) {
            keep++;
        }
        m = keep;
    }
    double z = 0.0;
    for (uint32_t i = 0; i < m; i++) {
        if (isfinite(r[i].logit)) {
            out[r[i].id] = exp((double)(r[i].logit - max) / (double)p.temperature);
            z += out[r[i].id];
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        out[i] /= z;
    }
}

static void check_verify_distribution(const float *logits, uint32_t n, struct rf_sample_params p,
                                      const struct rf_draft_dist *q, bool expect_all_accept)
{
    enum {
        TRIALS = 80000
    };
    double target[16] = {0};
    exact_target_probs(logits, n, p, target);

    struct rf_sampler s = {0};
    struct rf_sampler qrng = {0};
    RF_REQUIRE(rf_sampler_init(&s, n, p, 12345));
    RF_REQUIRE(rf_sampler_init(&qrng, 1, p, 54321));

    uint32_t counts[16] = {0};
    uint32_t accepted_n = 0;
    float work[16];
    for (int t = 0; t < TRIALS; t++) {
        const int32_t draft = sample_from_q(q, rf_sampler_uniform(&qrng));
        memcpy(work, logits, n * sizeof *work);
        bool acc = false;
        const int32_t tok = rf_sample_verify(&s, work, draft, q, &acc);
        RF_REQUIRE(tok >= 0 && (uint32_t)tok < n);
        if (tok >= 0 && (uint32_t)tok < n) {
            counts[tok]++;
        }
        if (acc) {
            RF_CHECK_INT_EQ(tok, draft);
            accepted_n++;
        }
    }
    if (expect_all_accept) {
        RF_CHECK_UINT_EQ(accepted_n, TRIALS);
    }
    for (uint32_t i = 0; i < n; i++) {
        const double got = (double)counts[i] / (double)TRIALS;
        if (target[i] == 0.0) {
            RF_CHECK_UINT_EQ(counts[i], 0);
        } else {
            const double se = sqrt(target[i] * (1.0 - target[i]) / (double)TRIALS);
            const double tol = 4.5 * se + 1e-4;
            RF_CHECK(fabs(got - target[i]) <= tol);
        }
    }
    rf_sampler_free(&s);
    rf_sampler_free(&qrng);
}

RF_TEST(verify_rejection_sampling_is_lossless)
{
    /* High-entropy 8-token distribution where greedy exact-match would accept only ~25%. */
    const float logits[8] = {2.0f, 1.8f, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f};
    const struct rf_sample_params unfilt = {.temperature = 1.0f, .top_p = 1.0f};
    const struct rf_sample_params filt = {.temperature = 1.0f, .top_p = 0.9f, .top_k = 5};

    /* 1. Exact drafter (q == p): 100% acceptance and exact marginal distribution. */
    double p_unfilt[16] = {0};
    exact_target_probs(logits, 8, unfilt, p_unfilt);
    struct rf_draft_dist q_exact = {.count = 8};
    for (uint32_t i = 0; i < 8; i++) {
        q_exact.ids[i] = (int32_t)i;
        q_exact.probs[i] = (float)p_unfilt[i];
    }
    check_verify_distribution(logits, 8, unfilt, &q_exact, true);

    /* 2. Skewed sparse drafter missing tail tokens (only 4 of 8 tokens in q): both unfiltered
     * and filtered (top_k=5, top_p=0.9) recover exact target distribution p. */
    const struct rf_draft_dist q_skew = {
        .ids = {0, 1, 2, 7},
        .probs = {0.10f, 0.50f, 0.25f, 0.15f},
        .count = 4,
    };
    check_verify_distribution(logits, 8, unfilt, &q_skew, false);
    check_verify_distribution(logits, 8, filt, &q_skew, false);

    /* 3. Constrained logits (-INFINITY on tokens 0 and 1, which q heavily proposes): masked
     * tokens are never accepted or emitted, and surviving tokens follow exact p. */
    const float masked[8] = {-INFINITY, -INFINITY, 1.5f, 1.0f, 0.5f, 0.0f, -0.5f, -1.0f};
    check_verify_distribution(masked, 8, unfilt, &q_skew, false);
    check_verify_distribution(masked, 8, filt, &q_skew, false);

    /* 4. Greedy mode, null/empty q fallback, and single-candidate forced draft matching. */
    struct rf_sampler sg = {0};
    RF_REQUIRE(rf_sampler_init(&sg, 8, (struct rf_sample_params){.temperature = 0.0f}, 1));
    float work[8];
    memcpy(work, logits, sizeof work);
    bool acc = false;
    RF_CHECK_INT_EQ(rf_sample_verify(&sg, work, 0, &q_skew, &acc), 0);
    RF_CHECK(acc);
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify(&sg, work, 3, &q_skew, &acc), 0);
    RF_CHECK(!acc);
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify(&sg, work, 0, nullptr, &acc), 0);
    RF_CHECK(acc);
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify(&sg, work, 3, nullptr, &acc), 0);
    RF_CHECK(!acc);
    int32_t acc_idx = -2;
    const int32_t greedy_drafts[2] = {3, 0};
    const struct rf_draft_dist greedy_qs[2] = {q_skew, q_skew};
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify_tree(&sg, work, greedy_drafts, greedy_qs, 2, &acc_idx), 0);
    RF_CHECK_INT_EQ(acc_idx, 1);
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify_tree(&sg, work, nullptr, nullptr, 0, &acc_idx), 0);
    RF_CHECK_INT_EQ(acc_idx, -1);
    rf_sampler_free(&sg);

    /* Single surviving candidate (top_k=1) exercises match_forced_draft (check_q=true). */
    struct rf_sampler s1 = {0};
    RF_REQUIRE(rf_sampler_init(
        &s1, 8, (struct rf_sample_params){.temperature = 1.0f, .top_k = 1, .top_p = 1.0f}, 7));
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify_tree(&s1, work, greedy_drafts, greedy_qs, 2, &acc_idx), 0);
    RF_CHECK_INT_EQ(acc_idx, 1);
    const struct rf_draft_dist q_no0 = {.ids = {1, 2}, .probs = {0.6f, 0.4f}, .count = 2};
    const struct rf_draft_dist no0_qs[2] = {q_no0, q_no0};
    memcpy(work, logits, sizeof work);
    RF_CHECK_INT_EQ(rf_sample_verify_tree(&s1, work, greedy_drafts, no0_qs, 2, &acc_idx), 0);
    RF_CHECK_INT_EQ(acc_idx, -1); /* draft 0 has q_prob == 0 -> not accepted */
    rf_sampler_free(&s1);
}

static double sampler_uniform_cb(void *ctx)
{
    return rf_sampler_uniform(ctx);
}

RF_TEST(topk_draft_shapes_filters_and_skips_padding)
{
    struct rf_sampler rng = {0};
    RF_REQUIRE(rf_sampler_init(&rng, 1, rf_sample_defaults(), 77));

    /* Unsorted candidates with rf_top_k padding (-1 / -INFINITY) and NaN. */
    const int32_t ids[6] = {10, -1, 4, 2, 7, 9};
    const float logits[6] = {1.0f, -INFINITY, 3.0f, 3.0f, NAN, -5.0f};
    const struct rf_sample_params sp = {
        .temperature = 1.0f, .top_p = 0.95f, .top_k = 3, .min_p = 0.05f};
    int32_t pick = -1;
    struct rf_draft_dist dist = {0};
    RF_REQUIRE(
        rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp, sampler_uniform_cb, &rng, &pick, &dist));
    /* Valid finite entries: (2, 3.0), (4, 3.0), (10, 1.0), (9, -5.0).
     * Tie-break puts id 2 before id 4; top_k=3 drops id 9; min_p=0.05 keeps exp(-2)=0.135. */
    RF_CHECK_UINT_EQ(dist.count, 3);
    RF_CHECK_INT_EQ(dist.ids[0], 2);
    RF_CHECK_INT_EQ(dist.ids[1], 4);
    RF_CHECK_INT_EQ(dist.ids[2], 10);
    double sum = 0.0;
    for (uint32_t i = 0; i < dist.count; i++) {
        sum += (double)dist.probs[i];
    }
    RF_CHECK_NEAR(sum, 1.0, 1e-5, 0.0);
    RF_CHECK(pick == 2 || pick == 4 || pick == 10);

    /* p_min below top probability (~0.468) passes; above stops drafting. */
    RF_CHECK(
        rf_sample_topk_draft(ids, logits, 6, 0.40f, &sp, sampler_uniform_cb, &rng, &pick, &dist));
    RF_CHECK(
        !rf_sample_topk_draft(ids, logits, 6, 0.6f, &sp, sampler_uniform_cb, &rng, &pick, &dist));
    /* Non-unit temperature, top_p cut, and min_p cut alter dist.probs and count as expected. */
    const struct rf_sample_params sp_temp = {.temperature = 0.5f, .top_p = 1.0f, .top_k = 3};
    RF_REQUIRE(rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp_temp, sampler_uniform_cb, &rng, &pick,
                                    &dist));
    RF_CHECK_UINT_EQ(dist.count, 3);
    /* Weights at T=0.5: exp(0)=1, exp(0)=1, exp(-2/0.5)=exp(-4)=0.0183156 -> p2 ~= 0.009075. */
    RF_CHECK_NEAR((double)dist.probs[0], 1.0 / (2.0 + exp(-4.0)), 1e-4, 0.0);
    RF_CHECK_NEAR((double)dist.probs[2], exp(-4.0) / (2.0 + exp(-4.0)), 1e-4, 0.0);
    /* top_p=0.50 cuts (2, 4, 10) down to (2, 4) (0.468 + 0.468 >= 0.50). */
    const struct rf_sample_params sp_topp = {.temperature = 1.0f, .top_p = 0.50f, .top_k = 3};
    RF_REQUIRE(rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp_topp, sampler_uniform_cb, &rng, &pick,
                                    &dist));
    RF_CHECK_UINT_EQ(dist.count, 2);
    /* min_p=0.20 drops id 10 (exp(-2)=0.135 < 0.20) while keeping tied ids 2 and 4. */
    const struct rf_sample_params sp_minp = {.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.20f};
    RF_REQUIRE(rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp_minp, sampler_uniform_cb, &rng, &pick,
                                    &dist));
    RF_CHECK_UINT_EQ(dist.count, 2);
    /* All padded/invalid, bad args, or greedy temperature returns false. */
    const int32_t bad_ids[2] = {-1, -1};
    const float bad_logits[2] = {-INFINITY, -INFINITY};
    RF_CHECK(!rf_sample_topk_draft(bad_ids, bad_logits, 2, 0.0f, &sp, sampler_uniform_cb, &rng,
                                   &pick, &dist));
    RF_CHECK(!rf_sample_topk_draft(nullptr, logits, 6, 0.0f, &sp, sampler_uniform_cb, &rng, &pick,
                                   &dist));
    RF_CHECK(
        !rf_sample_topk_draft(ids, nullptr, 6, 0.0f, &sp, sampler_uniform_cb, &rng, &pick, &dist));
    RF_CHECK(
        !rf_sample_topk_draft(ids, logits, 0, 0.0f, &sp, sampler_uniform_cb, &rng, &pick, &dist));
    RF_CHECK(!rf_sample_topk_draft(ids, logits, RF_DRAFT_DIST_MAX + 1, 0.0f, &sp,
                                   sampler_uniform_cb, &rng, &pick, &dist));
    RF_CHECK(!rf_sample_topk_draft(ids, logits, 6, 0.0f, nullptr, sampler_uniform_cb, &rng, &pick,
                                   &dist));
    RF_CHECK(!rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp, nullptr, &rng, &pick, &dist));
    RF_CHECK(
        !rf_sample_topk_draft(ids, logits, 6, 0.0f, &sp, sampler_uniform_cb, &rng, nullptr, &dist));
    const struct rf_sample_params greedy = {.temperature = 0.0f, .top_p = 1.0f};
    RF_CHECK(!rf_sample_topk_draft(ids, logits, 6, 0.0f, &greedy, sampler_uniform_cb, &rng, &pick,
                                   &dist));

    /* End-to-end with rf_sample_verify: top-4 draft logits from a 6-token target distribution
     * preserve the exact target distribution under min_p=0.05. */
    const float target_logits[6] = {2.5f, 2.2f, 1.6f, 0.9f, 0.2f, -0.5f};
    const struct rf_sample_params mp = {.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.05f};
    const int32_t top4_ids[4] = {0, 1, 2, 3};
    const float top4_logits[4] = {2.5f, 2.2f, 1.6f, 0.9f};
    struct rf_draft_dist q = {0};
    RF_REQUIRE(rf_sample_topk_draft(top4_ids, top4_logits, 4, 0.0f, &mp, sampler_uniform_cb, &rng,
                                    &pick, &q));
    check_verify_distribution(target_logits, 6, mp, &q, false);

    rf_sampler_free(&rng);
}

static void check_verify_tree_distribution(const float *logits, uint32_t n_vocab,
                                           struct rf_sample_params p,
                                           const struct rf_draft_dist *q_base)
{
    enum : uint32_t {
        TREE_DRAWS = 40000
    };
    double want[16] = {0};
    exact_target_probs(logits, n_vocab, p, want);
    struct rf_sampler s = {0};
    struct rf_sampler rng = {0};
    RF_REQUIRE(rf_sampler_init(&s, n_vocab, p, 314159));
    RF_REQUIRE(rf_sampler_init(&rng, 1, rf_sample_defaults(), 271828));

    uint32_t counts[16] = {0};
    uint32_t acc0 = 0;
    uint32_t acc1 = 0;
    float work[16];
    for (uint32_t i = 0; i < TREE_DRAWS; i++) {
        int32_t drafts[2] = {0};
        struct rf_draft_dist qs[2] = {0};
        uint32_t n_drafts = 1;
        qs[0] = *q_base;
        const double u0 = rf_sampler_uniform(&rng);
        double cum = 0.0;
        drafts[0] = q_base->ids[q_base->count - 1];
        for (uint32_t c = 0; c < q_base->count; c++) {
            cum += (double)q_base->probs[c];
            if (u0 < cum) {
                drafts[0] = q_base->ids[c];
                break;
            }
        }
        if (rf_sample_topk_draft_next(q_base, &drafts[0], 1, 0.05f, sampler_uniform_cb, &rng,
                                      &drafts[1], &qs[1])) {
            n_drafts = 2;
        }
        memcpy(work, logits, n_vocab * sizeof(float));
        int32_t acc_idx = -1;
        const int32_t tok = rf_sample_verify_tree(&s, work, drafts, qs, n_drafts, &acc_idx);
        RF_REQUIRE(tok >= 0 && (uint32_t)tok < n_vocab);
        if (tok >= 0 && (uint32_t)tok < n_vocab) {
            counts[tok]++;
        }
        if (acc_idx == 0) {
            acc0++;
        } else if (acc_idx == 1) {
            acc1++;
        }
    }
    RF_CHECK(acc0 > 0);
    RF_CHECK(acc1 > 0); /* 2nd sibling measurably rescues rejected 1st drafts */
    for (uint32_t i = 0; i < n_vocab; i++) {
        const double got = (double)counts[i] / (double)TREE_DRAWS;
        const double tol =
            want[i] == 0.0 ? 0.0 : 5.0 * sqrt(want[i] * (1.0 - want[i]) / (double)TREE_DRAWS);
        RF_CHECK(fabs(got - want[i]) <= tol + 1e-6);
    }
    rf_sampler_free(&rng);
    rf_sampler_free(&s);
}

RF_TEST(verify_tree_multi_child_rejection_sampling_is_lossless)
{
    const float logits[8] = {2.0f, 1.8f, 1.5f, 1.2f, 0.9f, 0.4f, -0.3f, -1.0f};
    const struct rf_sample_params unfilt = {.temperature = 1.0f, .top_p = 1.0f};
    const struct rf_sample_params filt = {
        .temperature = 0.8f, .top_p = 0.9f, .top_k = 5, .min_p = 0.05f};
    const struct rf_draft_dist q_skew = {
        .ids = {0, 1, 2, 7},
        .probs = {0.15f, 0.45f, 0.25f, 0.15f},
        .count = 4,
    };
    check_verify_tree_distribution(logits, 8, unfilt, &q_skew);
    check_verify_tree_distribution(logits, 8, filt, &q_skew);

    const float masked[8] = {-INFINITY, -INFINITY, 1.6f, 1.1f, 0.6f, 0.1f, -0.4f, -1.0f};
    check_verify_tree_distribution(masked, 8, unfilt, &q_skew);
    check_verify_tree_distribution(masked, 8, filt, &q_skew);

    /* rf_sample_topk_draft_next validation, multi-exclude, and min_mass gate. */
    struct rf_sampler rng = {0};
    RF_REQUIRE(rf_sampler_init(&rng, 1, rf_sample_defaults(), 99));
    int32_t pick = -1;
    struct rf_draft_dist next = {0};
    const int32_t excl1[1] = {1}; /* remaining mass = 0.55 */
    RF_REQUIRE(rf_sample_topk_draft_next(&q_skew, excl1, 1, 0.50f, sampler_uniform_cb, &rng, &pick,
                                         &next));
    RF_CHECK(pick != 1);
    RF_CHECK_UINT_EQ(next.count, 3);
    RF_CHECK_NEAR((double)next.probs[0], 0.15 / 0.55, 1e-4, 0.0);
    const int32_t excl2[2] = {1, 2}; /* excludes 2nd entry too: remaining mass = 0.30 */
    RF_REQUIRE(rf_sample_topk_draft_next(&q_skew, excl2, 2, 0.25f, sampler_uniform_cb, &rng, &pick,
                                         &next));
    RF_CHECK(pick == 0 || pick == 7);
    RF_CHECK_UINT_EQ(next.count, 2);
    RF_CHECK_NEAR((double)next.probs[0], 0.5, 1e-4, 0.0);
    RF_CHECK(!rf_sample_topk_draft_next(&q_skew, excl1, 1, 0.60f, sampler_uniform_cb, &rng, &pick,
                                        &next));
    RF_CHECK(!rf_sample_topk_draft_next(nullptr, excl1, 1, 0.10f, sampler_uniform_cb, &rng, &pick,
                                        &next));
    const struct rf_draft_dist q_empty = {.count = 0};
    RF_CHECK(!rf_sample_topk_draft_next(&q_empty, excl1, 1, 0.10f, sampler_uniform_cb, &rng, &pick,
                                        &next));
    const struct rf_draft_dist q_over = {.count = RF_DRAFT_DIST_MAX + 1};
    RF_CHECK(!rf_sample_topk_draft_next(&q_over, excl1, 1, 0.10f, sampler_uniform_cb, &rng, &pick,
                                        &next));
    RF_CHECK(!rf_sample_topk_draft_next(&q_skew, excl1, 1, 0.10f, nullptr, &rng, &pick, &next));
    RF_CHECK(!rf_sample_topk_draft_next(&q_skew, excl1, 1, 0.10f, sampler_uniform_cb, &rng, nullptr,
                                        &next));
    rf_sampler_free(&rng);
}

RF_TEST(sparse_logits_match_dense_bit_for_bit)
{
    enum : uint32_t {
        VOCAB = 1024
    };
    const struct rf_sample_params p = {.temperature = 0.7f, .top_p = 1.0f, .min_p = 0.005f};
    const float margin = logf(p.min_p) - 1e-2f;
    float dense[VOCAB];
    for (uint32_t i = 0; i < VOCAB; i++) {
        dense[i] = -1e30f;
    }
    /* Unsorted sparse survivors (including out-of-order IDs and values below min_p floor). */
    struct rf_sparse_logits sp = {0};
    const int32_t ids[] = {900, 12, 513, 7, 300, 999, 42, 100};
    const float vals[] = {8.5f, 9.2f, 6.1f, 9.2f, 3.0f, 8.9f, 7.4f, 4.1f};
    for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++) {
        dense[ids[i]] = vals[i];
        if (vals[i] >= 9.2f + margin) {
            sp.ids[sp.count] = ids[i];
            sp.vals[sp.count] = vals[i];
            sp.count++;
        }
    }
    const int32_t drafts[2] = {12, 999};
    const struct rf_draft_dist qs[2] = {
        {.ids = {12, 7, 900}, .probs = {0.4f, 0.4f, 0.2f}, .count = 3},
        {.ids = {999, 900}, .probs = {0.6f, 0.4f}, .count = 2},
    };
    for (uint64_t seed = 1; seed <= 200; seed++) {
        struct rf_sampler sd = {0};
        struct rf_sampler ss = {0};
        RF_REQUIRE(rf_sampler_init(&sd, VOCAB, p, seed));
        RF_REQUIRE(rf_sampler_init(&ss, VOCAB, p, seed));
        RF_CHECK_INT_EQ(rf_sample(&sd, dense), rf_sample_sparse(&ss, &sp));

        bool ad = false;
        bool as = false;
        RF_CHECK_INT_EQ(rf_sample_verify(&sd, dense, drafts[0], &qs[0], &ad),
                        rf_sample_verify_sparse(&ss, &sp, drafts[0], &qs[0], &as));
        RF_CHECK(ad == as);

        int32_t idxd = -2;
        int32_t idxs = -2;
        RF_CHECK_INT_EQ(rf_sample_verify_tree(&sd, dense, drafts, qs, 2, &idxd),
                        rf_sample_verify_tree_sparse(&ss, &sp, drafts, qs, 2, &idxs));
        RF_CHECK_INT_EQ(idxd, idxs);
        rf_sampler_free(&sd);
        rf_sampler_free(&ss);
    }

    /* Greedy sparse, null/empty q fallback, and invalid sparse input rejection. */
    struct rf_sampler sg = {0};
    RF_REQUIRE(rf_sampler_init(&sg, VOCAB, (struct rf_sample_params){.temperature = 0.0f}, 1));
    /* Tied max 9.2 at ids 12 and 7 -> lowest id 7 wins. */
    RF_CHECK_INT_EQ(rf_sample_sparse(&sg, &sp), 7);
    bool acc = false;
    RF_CHECK_INT_EQ(rf_sample_verify_sparse(&sg, &sp, 7, nullptr, &acc), 7);
    RF_CHECK(acc);
    RF_CHECK_INT_EQ(rf_sample_verify_sparse(&sg, &sp, 12, nullptr, &acc), 7);
    RF_CHECK(!acc);
    const int32_t gdrafts[2] = {12, 7};
    int32_t gidx = -2;
    RF_CHECK_INT_EQ(rf_sample_verify_tree_sparse(&sg, &sp, gdrafts, qs, 2, &gidx), 7);
    RF_CHECK_INT_EQ(gidx, 1);
    RF_CHECK_INT_EQ(rf_sample_verify_tree_sparse(&sg, &sp, nullptr, nullptr, 0, &gidx), 7);
    RF_CHECK_INT_EQ(gidx, -1);
    rf_sampler_free(&sg);

    struct rf_sampler s = {0};
    RF_REQUIRE(rf_sampler_init(&s, VOCAB, p, 1));
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, nullptr), -1);
    struct rf_sparse_logits bad = {.count = 1, .ids = {5}, .vals = {NAN}};
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, &bad), -1);
    RF_CHECK_INT_EQ(rf_sample_verify_tree_sparse(&s, &bad, drafts, qs, 2, &gidx), -1);
    bad = (struct rf_sparse_logits){.count = 1, .ids = {-1}, .vals = {1.0f}};
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, &bad), -1);
    bad = (struct rf_sparse_logits){.count = 1, .ids = {VOCAB}, .vals = {1.0f}};
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, &bad), -1);
    bad.count = 0;
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, &bad), -1);
    bad.count = RF_SPARSE_LOGITS_MAX + 1;
    RF_CHECK_INT_EQ(rf_sample_sparse(&s, &bad), -1);
    rf_sampler_free(&s);
}

/* Exercises top_k's bucket-counting fallback (gather_near returns 0 both when fewer than k tokens
 * fall inside NEAR_BUCKET and when more than NEAR_MAX tokens cluster near max). */
RF_TEST(top_k_bucket_fallback_matches_reference)
{
    enum : uint32_t {
        VOCAB = 4096
    };
    static float logits[VOCAB];
    static float copy[VOCAB];

    /* Case 1: 1 outlier near max, rest far below NEAR_BUCKET -> gather_near has n=1 < k=5. */
    for (uint32_t i = 0; i < VOCAB; i++) {
        logits[i] = -50.0f - 0.01f * (float)i;
    }
    logits[17] = 100.0f;
    logits[500] = 40.0f;
    logits[501] = 39.5f;
    logits[502] = 39.0f;
    logits[503] = 38.5f;
    logits[504] = 38.0f;
    const struct rf_sample_params p1 = {
        .temperature = 100.0f, .top_k = 5, .top_p = 1.0f, .min_p = 0.0f};
    for (uint64_t seed = 1; seed <= 12; seed++) {
        memcpy(copy, logits, VOCAB * sizeof *logits);
        struct rf_sampler s = {0};
        RF_REQUIRE(rf_sampler_init(&s, VOCAB, p1, seed));
        const int32_t got = rf_sample(&s, copy);
        RF_CHECK(got == 17 || (got >= 500 && got <= 503));
        rf_sampler_free(&s);
    }

    /* Case 2: > NEAR_MAX (2048) tokens near max -> gather_near overflows and falls back to
     * full bucket counting; top-k=5 must still pick strictly from the top 5 tokens. */
    for (uint32_t i = 0; i < VOCAB; i++) {
        logits[i] = 1.0f - 0.0001f * (float)i;
    }
    logits[3000] = 2.00f;
    logits[3001] = 1.99f;
    logits[3002] = 1.98f;
    logits[3003] = 1.97f;
    logits[3004] = 1.96f;
    const struct rf_sample_params p2 = {
        .temperature = 1.0f, .top_k = 5, .top_p = 0.99f, .min_p = 0.0f};
    for (uint64_t seed = 1; seed <= 20; seed++) {
        memcpy(copy, logits, VOCAB * sizeof *logits);
        struct rf_sampler s = {0};
        RF_REQUIRE(rf_sampler_init(&s, VOCAB, p2, seed));
        const int32_t got = rf_sample(&s, copy);
        RF_CHECK(got >= 3000 && got <= 3004);
        rf_sampler_free(&s);
    }
}

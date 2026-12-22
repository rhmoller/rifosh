/*
 * The DFlash2 drafter's selector walk (rf_dflash_walk.h) against the whole lattice that
 * llama.cpp scores and then walks, on generated tables, candidates and gates.
 */

#include "rf_dflash_walk.h"
#include "rf_quant.h"
#include "rf_sample.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Uniform in [-scale, scale). */
static float gen_float(struct rf_gen *g, float scale)
{
    const double unit = (double)(rf_gen_u64(g) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

/* Zeroed host memory; a test cannot go on without it, so failure aborts. */
static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        (void)fputs("test_dflash_walk: out of memory\n", stderr);
        abort();
    }
    return p;
}

enum {
    WALK_VOCAB = 40,
    WALK_ROWS = 7,
    MAX_K = RF_DFLASH_TOP_K_MAX,
    MAX_RANK = RF_DFLASH_RANK_MAX,
};

/* A walk's inputs: tables of WALK_VOCAB rows of rank (f32, bf16 or q8_0), and the positions'
 * candidates (distinct tokens), logits and gates. */
struct walk_case {
    struct rf_dflash_tables t;
    float prev[WALK_VOCAB][MAX_RANK]; /* the tables' values, as floats */
    float next[WALK_VOCAB][MAX_RANK];
    uint8_t prev_bytes[(size_t)WALK_VOCAB * MAX_RANK * sizeof(float)];
    uint8_t next_bytes[(size_t)WALK_VOCAB * MAX_RANK * sizeof(float)];
    int32_t anchor;
    int32_t ids[WALK_ROWS * MAX_K];
    float unary[WALK_ROWS * MAX_K];
    float gate[WALK_ROWS * MAX_RANK];
};

enum {
    Q8_BLOCK = 32,     /* weights of a q8_0 block, after its scale */
    Q8_SCALE = 0x2800, /* 1/32 as f16: every block's scale here */
    Q8_MOST = 48       /* the largest value's 8 bits: 1.5 */
};

/* A table's value: a float that the table's type holds, so that the table has these floats. */
static float table_value(struct rf_gen *gen, enum rf_qtype type)
{
    if (type == RF_Q8_0) {
        const int q = (int)rf_gen_below(gen, 2 * Q8_MOST + 1) - Q8_MOST;
        return (float)q / (float)Q8_BLOCK;
    }
    return rf_round_bf16(gen_float(gen, 1.5f));
}

static void store_table(struct walk_case *w, float rows[WALK_VOCAB][MAX_RANK], uint8_t *bytes)
{
    const uint32_t rank = w->t.rank;
    for (uint32_t v = 0; v < WALK_VOCAB; v++) {
        for (uint32_t r = 0; r < rank; r++) {
            const size_t at = (size_t)v * rank + r;
            if (w->t.type == RF_F32) {
                memcpy(bytes + at * 4, &rows[v][r], 4);
            } else if (w->t.type == RF_Q8_0) { /* blocks of a scale and 32 times 8 bits */
                uint8_t *block = bytes + at / Q8_BLOCK * (2 + Q8_BLOCK);
                const uint16_t scale = Q8_SCALE;
                const int8_t q = (int8_t)(rows[v][r] * (float)Q8_BLOCK);
                memcpy(block, &scale, 2);
                memcpy(block + 2 + at % Q8_BLOCK, &q, 1);
            } else { /* bf16: the float's upper half */
                uint32_t bits = 0;
                memcpy(&bits, &rows[v][r], 4);
                const uint16_t half = (uint16_t)(bits >> 16);
                memcpy(bytes + at * 2, &half, 2);
            }
        }
    }
}

static void make_walk_case(struct rf_gen *gen, struct walk_case *w)
{
    static const enum rf_qtype types[] = {RF_F32, RF_BF16, RF_Q8_0};
    w->t = (struct rf_dflash_tables){.prev = w->prev_bytes,
                                     .next = w->next_bytes,
                                     .type = types[rf_gen_below(gen, 3)],
                                     .rank = 1 + (uint32_t)rf_gen_below(gen, 24),
                                     .top_k = 1 + (uint32_t)rf_gen_below(gen, MAX_K),
                                     .vocab = WALK_VOCAB,
                                     .softcap = rf_gen_chance(gen, 4) ? 30.0f : 0.0f};
    if (w->t.type == RF_Q8_0) { /* whole blocks */
        w->t.rank = Q8_BLOCK * (1 + (uint32_t)rf_gen_below(gen, 3));
    }
    if (rf_gen_chance(gen, 10)) {
        w->t.rank = MAX_RANK;
    }
    for (uint32_t v = 0; v < WALK_VOCAB; v++) {
        for (uint32_t r = 0; r < w->t.rank; r++) {
            w->prev[v][r] = table_value(gen, w->t.type);
            w->next[v][r] = table_value(gen, w->t.type);
        }
    }
    store_table(w, w->prev, w->prev_bytes);
    store_table(w, w->next, w->next_bytes);
    w->anchor = (int32_t)rf_gen_below(gen, WALK_VOCAB);
    for (uint32_t i = 0; i < WALK_ROWS; i++) {
        const uint32_t first = (uint32_t)rf_gen_below(gen, WALK_VOCAB);
        for (uint32_t c = 0; c < w->t.top_k; c++) {
            /* distinct: a stride that shares no factor with the vocabulary */
            w->ids[i * w->t.top_k + c] = (int32_t)((first + c * 7) % WALK_VOCAB);
            w->unary[i * w->t.top_k + c] = gen_float(gen, 4.0f);
        }
        for (uint32_t r = 0; r < w->t.rank; r++) {
            w->gate[i * w->t.rank + r] = gen_float(gen, 1.0f);
        }
    }
}

static float lattice_score(const struct walk_case *w, uint32_t row, int32_t token, uint32_t cand)
{
    const uint32_t k = w->t.top_k;
    const uint32_t rank = w->t.rank;
    float sum = 0.0f;
    for (uint32_t r = 0; r < rank; r++) {
        const float cond = w->prev[token][r] * w->gate[row * rank + r];
        sum += w->next[w->ids[row * k + cand]][r] * cond;
    }
    const float s = sum + w->unary[row * k + cand];
    return w->t.softcap > 0.0f ? tanhf(s / w->t.softcap) * w->t.softcap : s;
}

/*
 * The walk as llama.cpp does it: every score of a position first, for each token that could
 * come before it (the anchor, or the candidates of the position before), then the walk over
 * that lattice. Returns the picks and their probabilities for all WALK_ROWS positions.
 */
static void lattice_walk(const struct walk_case *w, int32_t *drafts, float *p)
{
    const uint32_t k = w->t.top_k;
    uint32_t before = 0; /* the index, in the lattice's rows, of the pick before */
    for (uint32_t i = 0; i < WALK_ROWS; i++) {
        float lattice[MAX_K][MAX_K]; /* [the token before][candidate] */
        const uint32_t n_before = i == 0 ? 1 : k;
        for (uint32_t b = 0; b < n_before; b++) {
            const int32_t token = i == 0 ? w->anchor : w->ids[(i - 1) * k + b];
            for (uint32_t c = 0; c < k; c++) {
                lattice[b][c] = lattice_score(w, i, token, c);
            }
        }
        const float *row = lattice[i == 0 ? 0 : before];
        uint32_t best = 0;
        float sum = 0.0f;
        for (uint32_t c = 1; c < k; c++) {
            best = row[c] > row[best] ? c : best;
        }
        for (uint32_t c = 0; c < k; c++) {
            sum += expf(row[c] - row[best]);
        }
        drafts[i] = w->ids[i * k + best];
        p[i] = 1.0f / sum;
        before = best;
    }
}

RF_PROPERTY(the_walk_is_llama_cpp_walk_of_the_whole_lattice, 400)
{
    struct walk_case *w = zalloc(sizeof *w);
    make_walk_case(gen, w);
    int32_t want[WALK_ROWS];
    float want_p[WALK_ROWS];
    lattice_walk(w, want, want_p);
    const uint32_t rows = (uint32_t)rf_gen_below(gen, WALK_ROWS + 1);
    int32_t drafts[WALK_ROWS] = {0};
    float p[WALK_ROWS] = {0};
    const uint32_t made =
        rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, rows, 0.0f, drafts, p);
    RF_CHECK_UINT_EQ(made, rows);
    for (uint32_t i = 0; i < made; i++) {
        RF_CHECK_INT_EQ(drafts[i], want[i]);
        RF_CHECK_NEAR(p[i], want_p[i], 0.0, 1e-5);
    }
    /* with a cut: the picks before the first whose probability is under it, and no more */
    const uint64_t percent = rf_gen_below(gen, 101);
    const float p_min = (float)percent / 100.0f;
    uint32_t want_made = 0;
    while (want_made < rows && want_p[want_made] >= p_min) {
        want_made++;
    }
    int32_t cut[WALK_ROWS + 1];
    memset(cut, 0x55, sizeof cut);
    const uint32_t cut_made =
        rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, rows, p_min, cut, nullptr);
    RF_CHECK_UINT_EQ(cut_made, want_made);
    RF_CHECK_MEM_EQ(cut, want, cut_made * sizeof *cut);
    RF_CHECK_INT_EQ(cut[cut_made], 0x55555555); /* nothing written past them */
    free(w);
}

RF_PROPERTY(the_walk_stops_at_what_is_no_token, 200)
{
    struct walk_case *w = zalloc(sizeof *w);
    make_walk_case(gen, w);
    int32_t want[WALK_ROWS];
    float want_p[WALK_ROWS];
    lattice_walk(w, want, want_p);
    /* a candidate of one position is no token: the walk ends before that position */
    const uint32_t bad_row = (uint32_t)rf_gen_below(gen, WALK_ROWS);
    const uint32_t bad = bad_row * w->t.top_k + (uint32_t)rf_gen_below(gen, w->t.top_k);
    static const int32_t no_token[] = {-1, WALK_VOCAB, INT32_MAX, INT32_MIN};
    w->ids[bad] = no_token[rf_gen_below(gen, 4)];
    int32_t drafts[WALK_ROWS] = {0};
    const uint32_t made = rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, WALK_ROWS,
                                         0.0f, drafts, nullptr);
    RF_CHECK_UINT_EQ(made, bad_row);
    RF_CHECK_MEM_EQ(drafts, want, made * sizeof *drafts);
    /* an anchor that is no token: no pick at all */
    RF_CHECK_UINT_EQ(rf_dflash_walk(&w->t, no_token[rf_gen_below(gen, 4)], w->ids, w->unary,
                                    w->gate, WALK_ROWS, 0.0f, drafts, nullptr),
                     0);
    free(w);
}

/* Two candidates that score the same, far above the others: the first is the pick, at a
 * probability of exactly one half, which a cut of one half keeps and any cut above it does not. */
RF_TEST(equal_scores_pick_the_first_and_a_probability_at_the_cut_is_kept)
{
    struct rf_gen gen = {.state = 5, .size = 100};
    struct walk_case *w = zalloc(sizeof *w);
    do {
        make_walk_case(&gen, w);
    } while (w->t.top_k < 3);
    w->t.softcap = 0.0f;
    const uint32_t a = 1; /* not the first candidate: a scan from it must still move to a */
    const uint32_t b = 2;
    memcpy(w->next[w->ids[b]], w->next[w->ids[a]], sizeof w->next[0]);
    store_table(w, w->next, w->next_bytes);
    w->unary[a] = 1000.0f;
    w->unary[b] = 1000.0f;
    int32_t draft = -1;
    float p = 0.0f;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, 1, 0.5f, &draft, &p), 1);
    RF_CHECK_INT_EQ(draft, w->ids[a]);
    RF_CHECK(p == 0.5f);
    RF_CHECK_UINT_EQ(rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, 1,
                                    nextafterf(0.5f, 1.0f), &draft, &p),
                     0);
    free(w);
}

/* Post-correction softcap compresses large score gaps into lower softmax confidence. */
RF_TEST(softcap_compresses_large_score_gaps)
{
    struct rf_gen gen = {.state = 9, .size = 100};
    struct walk_case *w = zalloc(sizeof *w);
    make_walk_case(&gen, w);
    w->t.top_k = 2;
    w->t.rank = 4;
    w->t.type = RF_F32;
    memset(w->prev, 0, sizeof w->prev);
    memset(w->next, 0, sizeof w->next);
    store_table(w, w->prev, w->prev_bytes);
    store_table(w, w->next, w->next_bytes);
    w->unary[0] = 60.0f;
    w->unary[1] = 50.0f;
    int32_t draft = -1;
    float p_uncapped = 0.0f;
    float p_capped = 0.0f;
    w->t.softcap = 0.0f;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, 1, 0.0f, &draft, &p_uncapped),
        1);
    w->t.softcap = 20.0f;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, 1, 0.0f, &draft, &p_capped), 1);
    /* Without cap: gap=10 -> p ~ 0.99995; with cap=20: 20*(tanh(3)-tanh(2.5)) ~ 0.17 -> p ~ 0.54 */
    RF_CHECK(p_uncapped > 0.999f && p_capped > 0.52f && p_capped < 0.58f);
    free(w);
}

RF_TEST(the_walk_refuses_tables_it_cannot_hold_and_stops_at_nan)
{
    struct rf_gen gen = {.state = 3, .size = 100};
    struct walk_case *w = zalloc(sizeof *w);
    make_walk_case(&gen, w);
    int32_t drafts[WALK_ROWS] = {0};
    struct rf_dflash_tables t = w->t;
    t.rank = 0;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&t, w->anchor, w->ids, w->unary, w->gate, 3, 0.0f, drafts, nullptr), 0);
    t.rank = MAX_RANK + 1;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&t, w->anchor, w->ids, w->unary, w->gate, 3, 0.0f, drafts, nullptr), 0);
    t = w->t;
    t.top_k = 0;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&t, w->anchor, w->ids, w->unary, w->gate, 3, 0.0f, drafts, nullptr), 0);
    t.top_k = MAX_K + 1;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&t, w->anchor, w->ids, w->unary, w->gate, 3, 0.0f, drafts, nullptr), 0);
    t = w->t;
    t.type = RF_Q4_K; /* a type whose rows are not of this rank */
    t.rank = 8;
    RF_CHECK_UINT_EQ(
        rf_dflash_walk(&t, w->anchor, w->ids, w->unary, w->gate, 3, 0.0f, drafts, nullptr), 0);
    /* a NaN among a position's scores makes its probability one: the walk ends there, even
     * with no cut */
    w->unary[w->t.top_k] = NAN;
    RF_CHECK_UINT_EQ(rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, WALK_ROWS, 0.0f,
                                    drafts, nullptr),
                     1);
    free(w);
}

static double seq_rng(void *ctx)
{
    uint32_t *step = ctx;
    const double u = (double)((*step * 37u + 13u) % 100u) / 100.0;
    (*step)++;
    return u;
}

RF_TEST(sampled_walk_emits_valid_distributions_and_respects_filters)
{
    struct rf_gen gen = {.state = 17, .size = 100};
    struct walk_case *w = zalloc(sizeof *w);
    do {
        make_walk_case(&gen, w);
    } while (w->t.top_k < 4);
    w->t.softcap = 0.0f;

    int32_t greedy_ids[WALK_ROWS] = {0};
    const uint32_t n_greedy = rf_dflash_walk(&w->t, w->anchor, w->ids, w->unary, w->gate, WALK_ROWS,
                                             0.0f, greedy_ids, nullptr);
    RF_REQUIRE(n_greedy == WALK_ROWS);

    /* Greedy fallback when sp == nullptr or temperature <= 0 produces point-mass dists. */
    int32_t fb_ids[WALK_ROWS] = {0};
    struct rf_draft_dist fb_dists[WALK_ROWS] = {0};
    RF_CHECK_UINT_EQ(rf_dflash_walk_sample(&w->t, w->anchor, w->ids, w->unary, w->gate, WALK_ROWS,
                                           0.0f, nullptr, nullptr, nullptr, fb_ids, fb_dists),
                     WALK_ROWS);
    RF_CHECK_MEM_EQ(fb_ids, greedy_ids, WALK_ROWS * sizeof *fb_ids);
    for (uint32_t i = 0; i < WALK_ROWS; i++) {
        RF_CHECK_UINT_EQ(fb_dists[i].count, 1);
        RF_CHECK_INT_EQ(fb_dists[i].ids[0], greedy_ids[i]);
        RF_CHECK_NEAR(fb_dists[i].probs[0], 1.0f, 1e-6, 1e-6);
    }

    /* Sampled walk with top_k=3 and temp=1.0: distributions have <= 3 entries, sum to 1, and
     * include the sampled draft token with positive probability. */
    const struct rf_sample_params sp = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 3};
    uint32_t rng_step = 0;
    int32_t s_ids[WALK_ROWS] = {0};
    struct rf_draft_dist s_dists[WALK_ROWS] = {0};
    const uint32_t n_s =
        rf_dflash_walk_sample(&w->t, w->anchor, w->ids, w->unary, w->gate, WALK_ROWS, 0.0f, &sp,
                              seq_rng, &rng_step, s_ids, s_dists);
    RF_REQUIRE(n_s == WALK_ROWS);
    for (uint32_t i = 0; i < n_s; i++) {
        RF_CHECK(s_dists[i].count >= 1 && s_dists[i].count <= 3);
        double sum = 0.0;
        bool found = false;
        for (uint32_t c = 0; c < s_dists[i].count; c++) {
            RF_CHECK(s_dists[i].probs[c] >= 0.0f);
            sum += (double)s_dists[i].probs[c];
            if (s_dists[i].ids[c] == s_ids[i]) {
                found = true;
            }
        }
        RF_CHECK(found);
        RF_CHECK_NEAR(sum, 1.0, 1e-5, 1e-5);
    }
    free(w);
}

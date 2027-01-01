/*
 * Model and GPU tiers: NemoChonk's MTP drafter in its forward pass (rf_nemochonk_spec.h), what
 * the family suite (suite_nemochonk.c: drafted decoding gives the plain tokens) does not see:
 * the drafter's rows of hidden states kept right round after round and across a snapshot, its
 * picks from the short vocabulary and the context's tokens, its arguments, and a rate of accepted
 * drafts that shows it reads the model right (a broken one is accepted almost never).
 *
 * Needs RIFOSH_NEMOCHONK (loaded once), RIFOSH_NEMOCHONK_MTP, RIFOSH_NEMOCHONK_DFLASH, and a GPU.
 * Labels: model, gpu, slow.
 */

#include "rf_gpu.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_forward.h"
#include "rf_nemochonk_spec.h"
#include "rf_ops.h"
#include "rf_spec.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum {
    STEPS = 48,
    CONTEXT = 256,
    DRAFTS = 3
};

/* "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using
 * quicksort.\"\"\"\n", tokenized by llama.cpp. Code is what the drafter predicts well. */
static const int32_t prompt[] = {2884,  1425,  18158, 1449, 31308, 3620,  1284,
                                 19475, 21194, 1263,  3381, 1398,  10329, 1320,
                                 88450, 5706,  3965,  1425, 18158, 1449,  56731};
enum {
    PROMPT = sizeof prompt / sizeof prompt[0]
};

enum drafter_kind {
    DRAFTER_NONE = 0,
    DRAFTER_MTP = 1,
    DRAFTER_DFLASH = 2
};

static const struct rf_nemochonk_model *model_for(enum drafter_kind kind)
{
    static struct rf_nemochonk_model *m = nullptr;
    static enum drafter_kind loaded = DRAFTER_NONE;
    if (m == nullptr) {
        const char *path = getenv("RIFOSH_NEMOCHONK");
        if (path == nullptr || *path == '\0') {
            RF_SKIP("RIFOSH_NEMOCHONK is not set");
        }
        if (!rf_gpu_available()) {
            RF_SKIP("no GPU");
        }
        char error[256] = "";
        if (!rf_nemochonk_load(path, &m, error, sizeof error)) {
            rf_test_fail(__FILE__, __LINE__, "loading %s: %s", path, error);
            exit(1);
        }
    }
    if (loaded == kind) {
        return m;
    }
    const char *env = kind == DRAFTER_DFLASH ? "RIFOSH_NEMOCHONK_DFLASH" : "RIFOSH_NEMOCHONK_MTP";
    const char *drafter = getenv(env);
    if (drafter == nullptr || *drafter == '\0') {
        static char reason[128];
        (void)snprintf(reason, sizeof reason, "%s is not set", env);
        RF_SKIP(reason);
    }
    char error[256] = "";
    if (!rf_nemochonk_load_drafter(m, drafter, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "loading %s: %s", drafter, error);
        exit(1);
    }
    loaded = kind;
    return m;
}

static void must(bool ok, const char *what)
{
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s failed", what);
        exit(1);
    }
}

static struct rf_nemochonk_forward *create_with(const struct rf_nemochonk_model *m,
                                                struct rf_nemochonk_forward_options o)
{
    struct rf_nemochonk_forward *f = nullptr;
    must(rf_nemochonk_forward_create(m, &o, &f), "rf_nemochonk_forward_create");
    return f;
}

/* A drafting forward pass: passes of up to `tokens`, the drafter's picks from `vocab` rows. */
static struct rf_nemochonk_forward *create(const struct rf_nemochonk_model *m, uint32_t tokens,
                                           uint32_t vocab)
{
    return create_with(m, (struct rf_nemochonk_forward_options){.max_context = CONTEXT,
                                                                .max_tokens = tokens,
                                                                .rewind = true,
                                                                .drafter = true,
                                                                .draft_vocab = vocab});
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

/* rf_spec_run greedy, n_draft 3, p_min 0. */
static struct rf_spec_stats speculate(struct rf_nemochonk_forward *f, const int32_t *tokens,
                                      size_t n, uint32_t steps, struct collected *out)
{
    struct rf_spec_model m;
    struct rf_spec_stats stats = {0};
    *out = (struct collected){0};
    must(rf_nemochonk_spec_model(f, &m), "rf_nemochonk_spec_model");
    must(rf_spec_run(&m, tokens, n, steps, DRAFTS, 0.0f, nullptr, collect, out, &stats),
         "rf_spec_run");
    return stats;
}

static void same_tokens(const struct collected *got, const struct collected *want, const char *what)
{
    RF_CHECK_UINT_EQ(got->n, want->n);
    for (uint32_t i = 0; i < got->n && i < want->n && i < STEPS; i++) {
        if (got->tokens[i] != want->tokens[i]) {
            rf_test_fail(__FILE__, __LINE__, "%s: token %u is %d, want %d", what, i, got->tokens[i],
                         want->tokens[i]);
            return;
        }
    }
}

/*
 * The prompt in passes of 8, which have the drafter catch up as they go (its room is one pass
 * and a token), then drafted decoding: most drafts are kept, with the whole vocabulary and with
 * the default short one.
 */
static void check_drafter_usually_right(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    static const uint32_t vocabs[] = {RF_NEMOCHONK_VOCAB, RF_NEMOCHONK_SPEC_VOCAB};
    for (size_t i = 0; i < sizeof vocabs / sizeof vocabs[0]; i++) {
        struct rf_nemochonk_forward *f = create(m, RF_BATCH_MAX, vocabs[i]);
        struct collected got;
        const struct rf_spec_stats s = speculate(f, prompt, PROMPT, STEPS, &got);
        printf("draft vocabulary %u: %u of %u drafts accepted (%.0f%%), %u rounds\n", vocabs[i],
               s.accepted, s.drafted, 100.0 * s.accepted / (s.drafted > 0 ? s.drafted : 1),
               s.rounds);
        /* a drafter that reads its inputs wrong keeps a few percent */
        RF_CHECK(s.drafted > 0 && (double)s.accepted / s.drafted >= 0.5);
        rf_nemochonk_forward_free(f);
    }
}

static void no_trace(void *ctx, const char *name, int layer, void *data, size_t count,
                     uint32_t tokens)
{
    (void)ctx;
    (void)name;
    (void)layer;
    (void)data;
    (void)count;
    (void)tokens;
}

/*
 * A draft with a few tokens waiting (a round's: 1 to 7) takes them through the drafter's layer
 * in its first pass, with the token it drafts from. The drafts are those of catching up first,
 * as a traced draft does (a pass of up to 8 gives each token the bits it gets alone), round
 * after round; and two drafts with nothing between them are the same.
 */
static void check_round_caught_up(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    enum {
        ROUNDS = 10
    };
    int32_t drafts[2][ROUNDS + 1][DRAFTS] = {{{0}}};
    uint32_t made[2][ROUNDS + 1] = {{0}};
    for (uint32_t way = 0; way < 2; way++) {
        struct rf_nemochonk_forward *f = create_with(
            m, (struct rf_nemochonk_forward_options){.max_context = CONTEXT,
                                                     .max_tokens = RF_BATCH_MAX,
                                                     .rewind = true,
                                                     .drafter = true,
                                                     .draft_vocab = RF_NEMOCHONK_VOCAB,
                                                     .trace = way == 0 ? nullptr : no_trace});
        must(rf_nemochonk_forward_batch(f, prompt, RF_BATCH_MAX, nullptr, nullptr), "prompt");
        uint32_t at = RF_BATCH_MAX;
        for (uint32_t r = 0; r < ROUNDS; r++) {
            const uint32_t waiting = 1 + (r * 4) % (RF_BATCH_MAX - 1);
            must(rf_nemochonk_forward_draft(f, prompt[at % PROMPT], DRAFTS, 0.0f, drafts[way][r],
                                            &made[way][r]),
                 "draft");
            for (uint32_t i = 0; i < waiting; i++, at++) {
                must(rf_nemochonk_forward_batch(f, &prompt[at % PROMPT], 1, nullptr, nullptr),
                     "pass");
            }
        }
        must(rf_nemochonk_forward_draft(f, prompt[at % PROMPT], DRAFTS, 0.0f, drafts[way][ROUNDS],
                                        &made[way][ROUNDS]),
             "draft");
        int32_t again[DRAFTS] = {0};
        uint32_t again_made = 0;
        must(rf_nemochonk_forward_draft(f, prompt[at % PROMPT], DRAFTS, 0.0f, again, &again_made),
             "draft again");
        RF_CHECK_UINT_EQ(again_made, made[way][ROUNDS]);
        for (uint32_t i = 0; i < again_made && i < made[way][ROUNDS]; i++) {
            RF_CHECK_INT_EQ(again[i], drafts[way][ROUNDS][i]);
        }
        rf_nemochonk_forward_free(f);
    }
    for (uint32_t r = 0; r <= ROUNDS; r++) {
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

/* With a short vocabulary every draft is one of its tokens. */
static void check_short_vocab(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    enum {
        SHORT = 1000
    };
    struct rf_nemochonk_forward *f = create(m, RF_BATCH_MAX, SHORT);
    must(rf_nemochonk_forward_prompt(f, prompt, PROMPT, nullptr, nullptr), "prompt");
    for (uint32_t i = 0; i < PROMPT; i++) {
        int32_t drafts[RF_NEMOCHONK_DRAFT_MAX] = {0};
        uint32_t made = 0;
        must(rf_nemochonk_forward_draft(f, prompt[i], RF_NEMOCHONK_DRAFT_MAX, 0.0f, drafts, &made),
             "draft");
        RF_CHECK_UINT_EQ(made, RF_NEMOCHONK_DRAFT_MAX);
        for (uint32_t d = 0; d < made; d++) {
            RF_CHECK(drafts[d] >= 0 && drafts[d] < SHORT);
        }
    }
    rf_nemochonk_forward_free(f);
}

/* The context's tokens past the short vocabulary, n of them from `from`, the first `most`. */
static uint32_t context_tokens(const int32_t *from, uint32_t n, uint32_t short_vocab, uint32_t most,
                               int32_t *out)
{
    uint32_t count = 0;
    for (uint32_t i = 0; i < n && count < most; i++) {
        bool seen = (uint32_t)from[i] < short_vocab;
        for (uint32_t j = 0; j < count && !seen; j++) {
            seen = out[j] == from[i];
        }
        if (!seen) {
            out[count++] = from[i];
        }
    }
    return count;
}

/* Whether a draft is one of the short vocabulary's or of the context's. */
static bool draftable(int32_t token, uint32_t short_vocab, const int32_t *context, uint32_t n)
{
    bool in = token >= 0 && (uint32_t)token < short_vocab;
    for (uint32_t i = 0; i < n && !in; i++) {
        in = context[i] == token;
    }
    return in;
}

enum {
    SHORT_OF_CODE = 4000 /* the prompt has 8 tokens past it */
};

/*
 * The context's tokens past the short vocabulary join its picks: as long as the whole
 * vocabulary's picks are of the short one or the context's, drafts from both are the same
 * tokens (each row's logit has the same bits in both), some of them the context's.
 */
static void check_context_tokens(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    struct rf_nemochonk_forward *all = create(m, RF_BATCH_MAX, RF_NEMOCHONK_VOCAB);
    struct rf_nemochonk_forward *some =
        create_with(m, (struct rf_nemochonk_forward_options){.max_context = CONTEXT,
                                                             .max_tokens = RF_BATCH_MAX,
                                                             .rewind = true,
                                                             .drafter = true,
                                                             .draft_vocab = SHORT_OF_CODE,
                                                             .draft_context = PROMPT});
    int32_t context[PROMPT];
    const uint32_t n = context_tokens(prompt, PROMPT, SHORT_OF_CODE, PROMPT, context);
    must(rf_nemochonk_forward_prompt(all, prompt, PROMPT, nullptr, nullptr), "prompt");
    must(rf_nemochonk_forward_prompt(some, prompt, PROMPT, nullptr, nullptr), "prompt");
    uint32_t compared = 0;
    uint32_t of_context = 0;
    for (uint32_t i = 0; i < PROMPT; i++) {
        int32_t want[RF_NEMOCHONK_DRAFT_MAX] = {0};
        int32_t got[RF_NEMOCHONK_DRAFT_MAX] = {0};
        uint32_t made_all = 0;
        uint32_t made = 0;
        must(rf_nemochonk_forward_draft(all, prompt[i], RF_NEMOCHONK_DRAFT_MAX, 0.0f, want,
                                        &made_all),
             "draft");
        must(rf_nemochonk_forward_draft(some, prompt[i], RF_NEMOCHONK_DRAFT_MAX, 0.0f, got, &made),
             "draft");
        RF_CHECK_UINT_EQ(made, RF_NEMOCHONK_DRAFT_MAX);
        for (uint32_t d = 0; d < made; d++) {
            RF_CHECK(draftable(got[d], SHORT_OF_CODE, context, n));
        }
        for (uint32_t d = 0; d < made && draftable(want[d], SHORT_OF_CODE, context, n); d++) {
            RF_CHECK_INT_EQ(got[d], want[d]);
            compared++;
            of_context += (uint32_t)want[d] >= SHORT_OF_CODE;
        }
    }
    RF_CHECK(compared > PROMPT);
    RF_CHECK(of_context > 0);
    rf_nemochonk_forward_free(all);
    rf_nemochonk_forward_free(some);
}

/* draft_context caps the context's tokens, the first that come; a reset forgets them. */
static void check_context_capped_and_reset(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    enum {
        MOST = 2,
        LATER = 5 /* the second prompt starts there: none of its first two is the first's */
    };
    struct rf_nemochonk_forward *f =
        create_with(m, (struct rf_nemochonk_forward_options){.max_context = CONTEXT,
                                                             .max_tokens = RF_BATCH_MAX,
                                                             .rewind = true,
                                                             .drafter = true,
                                                             .draft_vocab = SHORT_OF_CODE,
                                                             .draft_context = MOST});
    for (int round = 0; round < 2; round++) {
        const int32_t *from = round == 0 ? prompt : prompt + LATER;
        const uint32_t n = round == 0 ? PROMPT : PROMPT - LATER;
        int32_t context[MOST];
        RF_REQUIRE(context_tokens(from, n, SHORT_OF_CODE, MOST, context) == MOST);
        must(rf_nemochonk_forward_reset(f), "reset");
        must(rf_nemochonk_forward_prompt(f, from, n, nullptr, nullptr), "prompt");
        for (uint32_t i = 0; i < n; i++) {
            int32_t drafts[RF_NEMOCHONK_DRAFT_MAX] = {0};
            uint32_t made = 0;
            must(
                rf_nemochonk_forward_draft(f, from[i], RF_NEMOCHONK_DRAFT_MAX, 0.0f, drafts, &made),
                "draft");
            for (uint32_t d = 0; d < made; d++) {
                RF_CHECK(draftable(drafts[d], SHORT_OF_CODE, context, MOST));
            }
        }
    }
    rf_nemochonk_forward_free(f);
}

/*
 * A snapshot partway into the prompt: drafted decoding from it, from it again, and from it
 * after a draft (a snapshot taken just after one too), gives the same tokens each time; the
 * drafter's rows went back with the model.
 */
static void check_snapshot_takes_drafter_back(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    enum {
        AT = 12,
        RUN = 24
    };
    struct rf_nemochonk_forward *f = create(m, RF_BATCH_MAX, RF_NEMOCHONK_SPEC_VOCAB);
    must(rf_nemochonk_forward_prompt(f, prompt, AT, nullptr, nullptr), "prompt");
    must(rf_nemochonk_forward_save(f, 0), "save");
    struct collected first;
    struct collected again;
    (void)speculate(f, prompt + AT, PROMPT - AT, RUN, &first);
    must(rf_nemochonk_forward_restore(f, 0), "restore");
    (void)speculate(f, prompt + AT, PROMPT - AT, RUN, &again);
    same_tokens(&again, &first, "again");
    must(rf_nemochonk_forward_restore(f, 0), "restore");
    int32_t drafts[DRAFTS];
    uint32_t made = 0;
    must(rf_nemochonk_forward_draft(f, 1000, DRAFTS, 0.0f, drafts, &made), "draft");
    must(rf_nemochonk_forward_save(f, 0), "save after a draft");
    (void)speculate(f, prompt + AT, PROMPT - AT, RUN, &again);
    same_tokens(&again, &first, "after a draft");
    must(rf_nemochonk_forward_restore(f, 0), "restore");
    (void)speculate(f, prompt + AT, PROMPT - AT, RUN, &again);
    same_tokens(&again, &first, "restored after a draft");
    rf_nemochonk_forward_free(f);
}

/*
 * A forward pass without the drafter, of a model that has one loaded, as the engine runs one
 * without --draft: a snapshot after a batch, the batch again from it, the same logits (a save
 * once had the absent drafter catch up).
 */
static void check_pass_without_drafter_keeps_snapshots(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    const size_t count = (size_t)RF_BATCH_MAX * RF_NEMOCHONK_VOCAB;
    float *want = malloc(count * sizeof *want);
    float *got = malloc(count * sizeof *got);
    if (want == nullptr || got == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        free(want);
        free(got);
        return;
    }
    for (int rewind = 0; rewind < 2; rewind++) {
        struct rf_nemochonk_forward *f = create_with(
            m, (struct rf_nemochonk_forward_options){
                   .max_context = CONTEXT, .max_tokens = RF_BATCH_MAX, .rewind = rewind == 1});
        must(rf_nemochonk_forward_prompt(f, prompt, 12, nullptr, nullptr), "prompt");
        must(rf_nemochonk_forward_save(f, 0), "save");
        must(rf_nemochonk_forward_batch(f, prompt + 12, RF_BATCH_MAX, want, nullptr), "batch");
        must(rf_nemochonk_forward_restore(f, 0), "restore");
        RF_CHECK_UINT_EQ(rf_nemochonk_forward_position(f), 12);
        must(rf_nemochonk_forward_batch(f, prompt + 12, RF_BATCH_MAX, got, nullptr), "again");
        RF_CHECK_MEM_EQ(got, want, count * sizeof *got);
        rf_nemochonk_forward_free(f);
    }
    free(want);
    free(got);
}

static void check_drafting_arguments(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    struct rf_nemochonk_forward *f = nullptr;
    const struct rf_nemochonk_forward_options good = {.max_context = CONTEXT,
                                                      .max_tokens = RF_BATCH_MAX,
                                                      .rewind = true,
                                                      .drafter = true,
                                                      .draft_vocab = 1};
    must(rf_nemochonk_forward_create(m, &good, &f), "a vocabulary of one");
    rf_nemochonk_forward_free(f);
    struct rf_nemochonk_forward_options o = good;
    o.rewind = false;
    RF_CHECK(!rf_nemochonk_forward_create(m, &o, &f));
    o = good;
    o.draft_vocab = 0;
    RF_CHECK(!rf_nemochonk_forward_create(m, &o, &f));
    o.draft_vocab = RF_NEMOCHONK_VOCAB + 1;
    RF_CHECK(!rf_nemochonk_forward_create(m, &o, &f));
    o = good; /* the short vocabulary and the context's tokens, together the whole at most */
    o.draft_vocab = RF_NEMOCHONK_VOCAB - 10;
    o.draft_context = 11;
    RF_CHECK(!rf_nemochonk_forward_create(m, &o, &f));
    o.draft_context = 10;
    must(rf_nemochonk_forward_create(m, &o, &f), "the whole vocabulary");
    rf_nemochonk_forward_free(f);
    /* without the drafter */
    struct rf_nemochonk_forward *plain =
        create_with(m, (struct rf_nemochonk_forward_options){
                           .max_context = CONTEXT, .max_tokens = RF_BATCH_MAX, .rewind = true});
    struct rf_spec_model sm;
    RF_CHECK(!rf_nemochonk_spec_model(plain, &sm));
    int32_t drafts[RF_NEMOCHONK_DRAFT_MAX + 1] = {0};
    uint32_t made = 0;
    must(rf_nemochonk_forward_batch(plain, prompt, 2, nullptr, nullptr), "pass");
    RF_CHECK(!rf_nemochonk_forward_draft(plain, prompt[2], 1, 0.0f, drafts, &made));
    rf_nemochonk_forward_free(plain);
    /* the draft's own */
    f = create(m, RF_BATCH_MAX, RF_NEMOCHONK_SPEC_VOCAB);
    RF_CHECK(!rf_nemochonk_forward_draft(f, prompt[0], 1, 0.0f, drafts, &made)); /* position 0 */
    must(rf_nemochonk_forward_batch(f, prompt, 2, nullptr, nullptr), "pass");
    RF_CHECK(!rf_nemochonk_forward_draft(f, prompt[2], 0, 0.0f, drafts, &made));
    RF_CHECK(
        !rf_nemochonk_forward_draft(f, prompt[2], RF_NEMOCHONK_DRAFT_MAX + 1, 0.0f, drafts, &made));
    RF_CHECK(!rf_nemochonk_forward_draft(f, prompt[2], 1, -0.1f, drafts, &made));
    RF_CHECK(!rf_nemochonk_forward_draft(f, prompt[2], 1, 1.5f, drafts, &made));
    RF_CHECK(!rf_nemochonk_forward_draft(f, -1, 1, 0.0f, drafts, &made));
    RF_CHECK(!rf_nemochonk_forward_draft(f, RF_NEMOCHONK_VOCAB, 1, 0.0f, drafts, &made));
    RF_CHECK_UINT_EQ(rf_nemochonk_forward_position(f), 2);
    /* a draft ends the pass's rewind */
    must(rf_nemochonk_forward_draft(f, prompt[2], DRAFTS, 0.0f, drafts, &made), "draft");
    RF_CHECK(!rf_nemochonk_forward_rewind(f, 1));
    rf_nemochonk_forward_free(f);
}

/*
 * Tree batch verification & compaction on the real model: every node in a 6-node branching tree
 * produces bit-identical logits to running its root-to-leaf path one token at a time, and after
 * compacting a non-contiguous winning branch (0 -> 2 -> 4), subsequent token decode matches plain
 * single-token decode bit-for-bit.
 */
static void check_tree_batch_and_keep(enum drafter_kind kind)
{
    const struct rf_nemochonk_model *m = model_for(kind);
    enum {
        N = 6
    };
    const int32_t tree_tokens[N] = {prompt[10], prompt[11], prompt[12],
                                    prompt[13], prompt[14], prompt[15]};
    const int8_t tree_parents[N] = {-1, 0, 0, 1, 2, 3};
    const uint32_t win_path[3] = {0, 2, 4};
    const int32_t follow_tok = prompt[16];

    float *tree_logits = malloc((size_t)N * RF_NEMOCHONK_VOCAB * sizeof(float));
    float *ref_logits = malloc(RF_NEMOCHONK_VOCAB * sizeof(float));
    float *after_tree = malloc(RF_NEMOCHONK_VOCAB * sizeof(float));
    float *after_ref = malloc(RF_NEMOCHONK_VOCAB * sizeof(float));
    if (tree_logits == nullptr || ref_logits == nullptr || after_tree == nullptr ||
        after_ref == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        free(after_ref);
        free(after_tree);
        free(ref_logits);
        free(tree_logits);
        return;
    }

    struct rf_nemochonk_forward *f = create(m, RF_BATCH_MAX, RF_NEMOCHONK_SPEC_VOCAB);
    must(rf_nemochonk_forward_prompt(f, prompt, 10, nullptr, nullptr), "prompt");
    must(rf_nemochonk_forward_save(f, 0), "save");
    must(rf_nemochonk_forward_batch_tree(f, tree_tokens, tree_parents, N, tree_logits, nullptr),
         "batch_tree");
    RF_CHECK(!rf_nemochonk_forward_rewind(f, 1)); /* linear rewind rejected on tree batch */
    must(rf_nemochonk_forward_keep_tree(f, win_path, 3, N), "keep_tree");
    RF_CHECK_UINT_EQ(rf_nemochonk_forward_position(f), 13);
    must(rf_nemochonk_forward_token(f, follow_tok, after_tree, nullptr), "follow after keep_tree");

    for (uint32_t node = 0; node < N; node++) {
        uint32_t rev[N];
        uint32_t len = 0;
        for (int8_t cur = (int8_t)node; cur >= 0; cur = tree_parents[(uint32_t)cur]) {
            rev[len++] = (uint32_t)cur;
        }
        must(rf_nemochonk_forward_restore(f, 0), "restore");
        for (uint32_t k = len; k-- > 0;) {
            must(rf_nemochonk_forward_token(f, tree_tokens[rev[k]], k == 0 ? ref_logits : nullptr,
                                            nullptr),
                 "single path token");
        }
        RF_CHECK_MEM_EQ(tree_logits + (size_t)node * RF_NEMOCHONK_VOCAB, ref_logits,
                        RF_NEMOCHONK_VOCAB * sizeof(float));
        if (node == 4) {
            must(rf_nemochonk_forward_token(f, follow_tok, after_ref, nullptr),
                 "follow after single path");
            RF_CHECK_MEM_EQ(after_tree, after_ref, RF_NEMOCHONK_VOCAB * sizeof(float));
        }
    }

    if (kind == DRAFTER_MTP) {
        /* Greedy Tree-MTP speculative run matches plain single-token decode token-for-token. */
        must(rf_nemochonk_forward_reset(f), "reset");
        struct collected tree_out = {0};
        (void)speculate(f, prompt, PROMPT, 32, &tree_out);
        must(rf_nemochonk_forward_reset(f), "reset plain");
        int32_t next = -1;
        must(rf_nemochonk_forward_prompt(f, prompt, PROMPT, nullptr, &next), "plain prompt");
        struct collected plain_out = {0};
        for (uint32_t i = 0; i < 32; i++) {
            plain_out.tokens[plain_out.n++] = next;
            if (i + 1 < 32) {
                must(rf_nemochonk_forward_token(f, next, nullptr, &next), "plain token");
            }
        }
        same_tokens(&tree_out, &plain_out, "tree_mtp vs plain");
    }

    rf_nemochonk_forward_free(f);
    free(after_ref);
    free(after_tree);
    free(ref_logits);
    free(tree_logits);
}

/* MTP drafter (loaded first on the shared 55 GiB base model). */
RF_TEST(the_drafter_is_usually_right)
{
    check_drafter_usually_right(DRAFTER_MTP);
}
RF_TEST(a_round_is_caught_up_with_in_the_first_draft)
{
    check_round_caught_up(DRAFTER_MTP);
}
RF_TEST(drafts_come_from_the_short_vocabulary)
{
    check_short_vocab(DRAFTER_MTP);
}
RF_TEST(drafts_come_from_the_context_too)
{
    check_context_tokens(DRAFTER_MTP);
}
RF_TEST(the_context_tokens_are_capped_and_reset)
{
    check_context_capped_and_reset(DRAFTER_MTP);
}
RF_TEST(a_snapshot_takes_the_drafter_back)
{
    check_snapshot_takes_drafter_back(DRAFTER_MTP);
}
RF_TEST(a_pass_without_the_drafter_keeps_snapshots)
{
    check_pass_without_drafter_keeps_snapshots(DRAFTER_MTP);
}
RF_TEST(drafting_checks_its_arguments)
{
    check_drafting_arguments(DRAFTER_MTP);
}
RF_TEST(tree_batch_and_keep_match_single_token_decode_bit_for_bit)
{
    check_tree_batch_and_keep(DRAFTER_MTP);
}

/* DFlash2 drafter (swapped in place onto the already-loaded base model). */
RF_TEST(dflash_the_drafter_is_usually_right)
{
    check_drafter_usually_right(DRAFTER_DFLASH);
}
RF_TEST(dflash_a_round_is_caught_up_with_in_the_first_draft)
{
    check_round_caught_up(DRAFTER_DFLASH);
}
RF_TEST(dflash_drafts_come_from_the_short_vocabulary)
{
    check_short_vocab(DRAFTER_DFLASH);
}
RF_TEST(dflash_drafts_come_from_the_context_too)
{
    check_context_tokens(DRAFTER_DFLASH);
}
RF_TEST(dflash_the_context_tokens_are_capped_and_reset)
{
    check_context_capped_and_reset(DRAFTER_DFLASH);
}
RF_TEST(dflash_a_snapshot_takes_the_drafter_back)
{
    check_snapshot_takes_drafter_back(DRAFTER_DFLASH);
}
RF_TEST(dflash_a_pass_without_the_drafter_keeps_snapshots)
{
    check_pass_without_drafter_keeps_snapshots(DRAFTER_DFLASH);
}
RF_TEST(dflash_drafting_checks_its_arguments)
{
    check_drafting_arguments(DRAFTER_DFLASH);
}
RF_TEST(dflash_tree_batch_and_keep_match_single_token_decode_bit_for_bit)
{
    check_tree_batch_and_keep(DRAFTER_DFLASH);
}

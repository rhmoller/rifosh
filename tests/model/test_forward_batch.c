/*
 * Model and GPU tiers: batches through the whole forward pass (rf_inkling_forward_batch) give each
 * token the same bits as feeding the tokens one at a time, with and without llama.cpp's input
 * rounding; rf_inkling_forward_rewind undoes the tail of a batch; argmax and the drafter's target
 * features come out right; a snapshot and a clone keep the window rings.
 *
 * Needs RIFOSH_MODEL and a GPU. Labels: model, gpu.
 */

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_ops.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    TOKENS = 20,
    CONTEXT = 64
};

/* The golden prompt, then arbitrary tokens. */
static const int32_t tokens[TOKENS] = {371,    151451, 149879, 151194, 149884, 1000,  2000,
                                       3000,   4000,   5000,   6000,   7000,   8000,  9000,
                                       100000, 120000, 140000, 160000, 180000, 199999};

static const struct rf_inkling_model *load_model(void)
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
        return nullptr;
    }
    return model;
}

static float *logits_for(size_t n)
{
    float *x = calloc(n * RF_INKLING_VOCAB, sizeof *x);
    if (x == nullptr) {
        abort();
    }
    return x;
}

/* Ends the test executable: what follows cannot run without it. */
static void must(bool ok, const char *what)
{
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s failed", what);
        exit(1);
    }
}

static struct rf_inkling_forward *create(const struct rf_inkling_model *m, bool llama_rounding)
{
    const struct rf_inkling_forward_options o = {.max_context = CONTEXT,
                                                 .llama_rounding = llama_rounding};
    struct rf_inkling_forward *f = nullptr;
    must(rf_inkling_forward_create(m, &o, &f), "rf_inkling_forward_create");
    return f;
}

/* The logits of every token fed one at a time. */
static float *one_at_a_time(const struct rf_inkling_model *m, bool llama_rounding)
{
    struct rf_inkling_forward *f = create(m, llama_rounding);
    float *want = logits_for(TOKENS);
    for (size_t t = 0; t < TOKENS; t++) {
        must(rf_inkling_forward_token(f, tokens[t], want + t * RF_INKLING_VOCAB),
             "rf_inkling_forward_token");
    }
    rf_inkling_forward_free(f);
    return want;
}

static uint32_t bits(float x)
{
    uint32_t b = 0;
    memcpy(&b, &x, sizeof b);
    return b;
}

static void same_logits(const char *what, size_t token, const float *got, const float *want)
{
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        if (bits(got[i]) != bits(want[i])) {
            rf_test_fail(__FILE__, __LINE__,
                         "%s: token %zu differs first at logit %zu: %.9g vs %.9g", what, token, i,
                         (double)got[i], (double)want[i]);
            return;
        }
    }
}

/* Batches of every size from 1 to RF_BATCH_MAX, against one token at a time. */
static void check_batches(bool llama_rounding)
{
    const struct rf_inkling_model *m = load_model();
    float *want = one_at_a_time(m, llama_rounding);
    static const uint32_t sizes[] = {8, 1, 5, 2, 4}; /* 20 tokens; 3, 6, 7 below */
    static const uint32_t more[] = {3, 7, 6, 4};
    float *got = logits_for(TOKENS);
    for (int round = 0; round < 2; round++) {
        const uint32_t *s = round == 0 ? sizes : more;
        const size_t count =
            round == 0 ? sizeof sizes / sizeof sizes[0] : sizeof more / sizeof more[0];
        struct rf_inkling_forward *f = create(m, llama_rounding);
        size_t at = 0;
        for (size_t i = 0; i < count; i++) {
            RF_REQUIRE(rf_inkling_forward_batch(f, tokens + at, s[i], got + at * RF_INKLING_VOCAB,
                                                nullptr));
            at += s[i];
        }
        RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), at);
        for (size_t t = 0; t < at; t++) {
            same_logits(llama_rounding ? "batch, llama rounding" : "batch", t,
                        got + t * RF_INKLING_VOCAB, want + t * RF_INKLING_VOCAB);
        }
        rf_inkling_forward_free(f);
    }
    free(got);
    free(want);
}

/* How many of the n BF16 weights are not the upper halves of the file's F32 tensor `name`
 * (all of them if it is not there, or not n weights). */
static size_t not_upper_halves(const struct rf_inkling_model *m, const char *name,
                               const uint16_t *got, size_t n)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&m->gguf, name);
    if (t == nullptr || t->size != n * sizeof(uint32_t)) {
        return n;
    }
    size_t wrong = 0;
    for (size_t w = 0; w < n; w++) {
        uint32_t whole;
        memcpy(&whole, t->data + w * sizeof whole, sizeof whole);
        wrong += whole != (uint32_t)got[w] << 16;
    }
    return wrong;
}

/* Layer i's BF16 copy of controller c against the file's three tensors; got is scratch. */
static void check_narrow_controller(const struct rf_inkling_model *m, int i, int c, uint16_t *got)
{
    static const char *const names[RF_INKLING_CTRL_NARROW] = {"q", "k", "v"};
    static const char *const parts[3] = {"down", "gain", "forget"};
    static const size_t at[4] = {0, RF_INKLING_CTRL_GAIN_AT, RF_INKLING_CTRL_FORGET_AT,
                                 RF_INKLING_CTRL_WEIGHTS};
    const uint16_t *narrow = m->layers[i].ctrl_bf16[c];
    if (!RF_CHECK(narrow != nullptr) ||
        !RF_CHECK(RF_HIP_CHECK(hipMemcpy(got, narrow, (size_t)RF_INKLING_CTRL_WEIGHTS * sizeof *got,
                                         hipMemcpyDeviceToHost)))) {
        return;
    }
    for (size_t p = 0; p < 3; p++) {
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_%s.weight", i, names[c], parts[p]);
        const size_t wrong = not_upper_halves(m, name, got + at[p], at[p + 1] - at[p]);
        if (wrong != 0) {
            rf_test_fail(__FILE__, __LINE__, "%s: %zu weights differ", name, wrong);
        }
    }
}

/* The loader's BF16 copies of q's, k's and v's loop controllers hold the file's F32 weights:
 * each one's upper half, the lower being zero. */
RF_TEST(loop_controllers_are_kept_as_bf16_too)
{
    const struct rf_inkling_model *m = load_model();
    if (m == nullptr) {
        return;
    }
    uint16_t *got = malloc((size_t)RF_INKLING_CTRL_WEIGHTS * sizeof *got);
    if (got == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        return;
    }
    unsigned controllers = 0;
    for (int i = 0; i < RF_INKLING_LAYERS; i++) {
        for (int c = 0; c < RF_INKLING_CTRL_NARROW; c++) {
            if (m->layers[i].msg_query == nullptr) {
                RF_CHECK(m->layers[i].ctrl_bf16[c] == nullptr); /* not a core layer */
                continue;
            }
            check_narrow_controller(m, i, c, got);
            controllers++;
        }
    }
    RF_CHECK_UINT_EQ(controllers, 12 * RF_INKLING_CTRL_NARROW);
    free(got);
}

RF_TEST(a_batch_gives_the_same_bits_as_one_token_at_a_time)
{
    check_batches(false);
}

RF_TEST(a_batch_with_llama_rounding_gives_the_same_bits)
{
    check_batches(true);
}

/*
 * A speculative step: the batch holds the next real token and three wrong guesses; keeping
 * only the real one and going on must give what feeding the real tokens did.
 */
RF_TEST(rewind_keeps_a_prefix_of_the_batch)
{
    const struct rf_inkling_model *m = load_model();
    float *want = one_at_a_time(m, false);
    float *got = logits_for(TOKENS);
    for (uint32_t keep = 0; keep <= 3; keep++) {
        struct rf_inkling_forward *f = create(m, false);
        RF_REQUIRE(rf_inkling_forward_batch(f, tokens, 5, got, nullptr));
        /* tokens 5 .. 5 + keep, then guesses that are wrong */
        int32_t guess[4] = {tokens[5], tokens[6], tokens[7], 424242};
        for (uint32_t i = keep; i < 4; i++) {
            guess[i] = 77 + (int32_t)i;
        }
        RF_REQUIRE(
            rf_inkling_forward_batch(f, guess, 4, got + (size_t)5 * RF_INKLING_VOCAB, nullptr));
        RF_CHECK(!rf_inkling_forward_rewind(f, 5));
        RF_REQUIRE(rf_inkling_forward_rewind(f, keep));
        RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), 5 + keep);
        RF_CHECK(rf_inkling_forward_rewind(f, keep)); /* nothing more to undo */
        RF_CHECK(!rf_inkling_forward_rewind(f, keep + 1));
        const uint32_t next = 5 + keep;
        for (uint32_t at = next; at < TOKENS;) {
            const uint32_t n = TOKENS - at < 6 ? TOKENS - at : 6;
            RF_REQUIRE(rf_inkling_forward_batch(f, tokens + at, n,
                                                got + (size_t)at * RF_INKLING_VOCAB, nullptr));
            at += n;
        }
        for (size_t t = 0; t < TOKENS; t++) {
            same_logits("after rewind", t, got + t * RF_INKLING_VOCAB, want + t * RF_INKLING_VOCAB);
        }
        rf_inkling_forward_free(f);
    }
    free(got);
    free(want);
}

/* The embedding is read a row a token on the host, from the file: the device copy is the
 * data section without it (260 MiB less). */
RF_TEST(the_token_embedding_stays_in_the_file)
{
    const struct rf_inkling_model *m = load_model();
    if (m == nullptr) {
        return; /* (the load failed, and said so) */
    }
    const struct rf_gguf_tensor *embd = rf_gguf_find_tensor(&m->gguf, "token_embd.weight");
    const struct rf_gguf_tensor *out = rf_gguf_find_tensor(&m->gguf, "output.weight");
    if (embd == nullptr || out == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "the embedding or the output head is missing");
        return;
    }
    RF_CHECK(m->token_embd == embd->data);
    RF_CHECK_UINT_EQ(m->device_size,
                     m->gguf.file_size - (size_t)(m->gguf.data - m->gguf.file) - embd->size);
    /* the tensor after it is where the kernels read it: the output head, by its last bytes */
    RF_REQUIRE(out->size >= 64);
    uint8_t got[64];
    RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(got, m->output.data + out->size - sizeof got, sizeof got,
                                      hipMemcpyDeviceToHost)));
    RF_CHECK(memcmp(got, out->data + out->size - sizeof got, sizeof got) == 0);
}

RF_TEST(a_single_token_cannot_be_rewound)
{
    struct rf_inkling_forward *f = create(load_model(), false);
    RF_REQUIRE(rf_inkling_forward_token(f, tokens[0], nullptr));
    RF_CHECK(rf_inkling_forward_rewind(f, 1));
    RF_CHECK(!rf_inkling_forward_rewind(f, 0));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), 1);
    rf_inkling_forward_free(f);
}

RF_TEST(argmax_is_the_first_largest_logit)
{
    const struct rf_inkling_model *m = load_model();
    struct rf_inkling_forward *f = create(m, false);
    float *logits = logits_for(RF_BATCH_MAX);
    int32_t ids[RF_BATCH_MAX] = {0};
    RF_REQUIRE(rf_inkling_forward_batch(f, tokens, RF_BATCH_MAX, logits, ids));
    for (size_t t = 0; t < RF_BATCH_MAX; t++) {
        const float *row = logits + t * RF_INKLING_VOCAB;
        size_t best = 0;
        for (size_t i = 1; i < RF_INKLING_VOCAB; i++) {
            best = row[i] > row[best] ? i : best;
        }
        RF_CHECK_INT_EQ(ids[t], (int32_t)best);
    }
    /* argmax alone, without the logits copied out */
    int32_t again[RF_BATCH_MAX] = {0};
    RF_REQUIRE(rf_inkling_forward_reset(f));
    RF_REQUIRE(rf_inkling_forward_batch(f, tokens, RF_BATCH_MAX, nullptr, again));
    RF_CHECK_MEM_EQ(again, ids, sizeof ids);
    free(logits);
    rf_inkling_forward_free(f);
}

RF_TEST(bad_batches_are_refused)
{
    struct rf_inkling_forward *f = create(load_model(), false);
    const int32_t bad[2] = {1, RF_INKLING_VOCAB_PADDED};
    const int32_t negative[1] = {-1};
    RF_CHECK(!rf_inkling_forward_batch(f, tokens, 0, nullptr, nullptr));
    RF_CHECK(!rf_inkling_forward_batch(f, tokens, RF_BATCH_MAX + 1, nullptr, nullptr));
    RF_CHECK(!rf_inkling_forward_batch(f, bad, 2, nullptr, nullptr));
    RF_CHECK(!rf_inkling_forward_batch(f, negative, 1, nullptr, nullptr));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), 0);
    /* the context ends at CONTEXT: a batch must fit */
    for (uint32_t at = 0; at + RF_BATCH_MAX < CONTEXT - 4; at += RF_BATCH_MAX) { /* to 56 */
        RF_REQUIRE(rf_inkling_forward_batch(f, tokens, RF_BATCH_MAX, nullptr, nullptr));
    }
    RF_REQUIRE(rf_inkling_forward_batch(f, tokens, 4, nullptr, nullptr));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), CONTEXT - 4);
    RF_CHECK(!rf_inkling_forward_batch(f, tokens, 5, nullptr, nullptr));
    RF_CHECK(rf_inkling_forward_batch(f, tokens, 4, nullptr, nullptr));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), CONTEXT);
    rf_inkling_forward_free(f);
}

/* The trace of one tensor, kept on the host. */
struct capture {
    const char *name;
    int slot;
    float *host;
    size_t count;
};

static void capture_trace(void *ctx, const char *name, int slot, void *data, size_t count)
{
    struct capture *c = ctx;
    for (; c->name != nullptr; c++) {
        if (strcmp(c->name, name) == 0 && c->slot == slot) {
            c->count = count;
            RF_CHECK(RF_HIP_CHECK(
                hipMemcpy(c->host, data, count * sizeof(float), hipMemcpyDeviceToHost)));
        }
    }
}

/*
 * The features are the inputs of the chosen visits: visit 5's is the prelude's last l_out
 * (slot 4), visit 17's the first core pass's next to last (slot 16), RF_INKLING_VISITS the final
 * norm. (Visit 18's would be the prelude's output again: each pass starts from it.)
 */
RF_TEST(features_are_the_chosen_visit_inputs)
{
    const struct rf_inkling_model *m = load_model();
    enum {
        N = 3
    };
    static float l_out4[N * RF_INKLING_HIDDEN];
    static float l_out16[N * RF_INKLING_HIDDEN];
    static float norm[N * RF_INKLING_HIDDEN];
    struct capture want[] = {
        {.name = "l_out", .slot = 4, .host = l_out4},
        {.name = "l_out", .slot = 16, .host = l_out16},
        {.name = "result_norm", .slot = -1, .host = norm},
        {0},
    };
    const struct rf_inkling_forward_options o = {.max_context = CONTEXT,
                                                 .trace = capture_trace,
                                                 .trace_ctx = want,
                                                 .features = true,
                                                 .feature_visits = {5, 17, 0, RF_INKLING_VISITS}};
    struct rf_inkling_forward *f = nullptr;
    RF_REQUIRE(rf_inkling_forward_create(m, &o, &f));
    RF_REQUIRE(rf_inkling_forward_batch(f, tokens, N, nullptr, nullptr));
    static float got[RF_BATCH_MAX * RF_INKLING_FEATURES * RF_INKLING_HIDDEN];
    RF_REQUIRE(rf_inkling_forward_features(f) != nullptr);
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(got, rf_inkling_forward_features(f), sizeof got, hipMemcpyDeviceToHost)));
    for (size_t t = 0; t < N; t++) {
        const float *row = got + t * RF_INKLING_FEATURES * RF_INKLING_HIDDEN;
        RF_CHECK_MEM_EQ(row, l_out4 + t * RF_INKLING_HIDDEN, RF_INKLING_HIDDEN * sizeof(float));
        RF_CHECK_MEM_EQ(row + RF_INKLING_HIDDEN, l_out16 + t * RF_INKLING_HIDDEN,
                        RF_INKLING_HIDDEN * sizeof(float));
        RF_CHECK(row[(size_t)2 * RF_INKLING_HIDDEN] !=
                 0.0f); /* visit 0: the normalized embedding */
        RF_CHECK_MEM_EQ(row + (size_t)3 * RF_INKLING_HIDDEN, norm + t * RF_INKLING_HIDDEN,
                        RF_INKLING_HIDDEN * sizeof(float));
    }
    RF_CHECK_UINT_EQ(want[0].count, (size_t)N * RF_INKLING_HIDDEN);
    rf_inkling_forward_free(f);

    struct rf_inkling_forward *plain = create(m, false);
    RF_CHECK(rf_inkling_forward_features(plain) == nullptr);
    rf_inkling_forward_free(plain);
}

/* Past the window: the window layers' rings (RF_INKLING_WINDOW + RF_BATCH_MAX rows) wrap around,
 * and the logits stay those of full caches, bit for bit. Both start at position START with zeroed
 * caches (rf_inkling_forward_seek), which both layouts hold alike, so the ring wraps in a few
 * batches. */
RF_TEST(window_rings_give_the_bits_of_full_caches)
{
    const struct rf_inkling_model *m = load_model();
    enum {
        /* a window layer has a ring past this context (rf_inkling_forward.c) */
        RING = RF_INKLING_WINDOW + RF_INKLING_PREFILL_MAX,
        START = RING - 24,
        LONG = RING + 4 * RF_BATCH_MAX + 5 /* the last batches straddle the ring's end */
    };
    struct rf_inkling_forward *f[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; i++) {
        const struct rf_inkling_forward_options o = {.max_context = LONG,
                                                     .full_window_caches = i == 1};
        must(rf_inkling_forward_create(m, &o, &f[i]) && rf_inkling_forward_seek(f[i], START),
             "create and seek");
    }
    float *got[2] = {logits_for(RF_BATCH_MAX), logits_for(RF_BATCH_MAX)};
    int32_t seq[RF_BATCH_MAX] = {0};
    uint32_t n = 0;
    for (uint32_t at = START; at < LONG; at += n) {
        n = LONG - at < RF_BATCH_MAX ? LONG - at : RF_BATCH_MAX;
        for (uint32_t i = 0; i < n; i++) {
            seq[i] = (int32_t)(((at + i) * 7919U) % 150000U + 1000U);
        }
        for (int i = 0; i < 2; i++) {
            must(rf_inkling_forward_batch(f[i], seq, n, got[i], nullptr),
                 "rf_inkling_forward_batch");
        }
        for (uint32_t t = 0; t < n; t++) {
            same_logits("ring", at + t, got[0] + (size_t)t * RF_INKLING_VOCAB,
                        got[1] + (size_t)t * RF_INKLING_VOCAB);
        }
    }
    free(got[1]);
    free(got[0]);
    rf_inkling_forward_free(f[1]);
    rf_inkling_forward_free(f[0]);
}

/* n tokens of a made-up text from position `at`. */
static void text_at(uint32_t at, uint32_t n, int32_t *out)
{
    for (uint32_t i = 0; i < n; i++) {
        out[i] = (int32_t)(((at + i) * 7919U) % 150000U + 1000U);
    }
}

/* The next RF_BATCH_MAX tokens of the text, as one batch, into logits. */
static void batch_at(struct rf_inkling_forward *f, float *logits)
{
    int32_t seq[RF_BATCH_MAX];
    text_at(rf_inkling_forward_position(f), RF_BATCH_MAX, seq);
    must(rf_inkling_forward_batch(f, seq, RF_BATCH_MAX, logits, nullptr), "a batch");
}

/* The next n tokens of the text, in prefill passes. */
static void prefill_text(struct rf_inkling_forward *f, uint32_t n)
{
    static int32_t seq[RF_INKLING_PREFILL_MAX];
    for (uint32_t done = 0; done < n;) {
        const uint32_t k = n - done < RF_INKLING_PREFILL_MAX ? n - done : RF_INKLING_PREFILL_MAX;
        text_at(rf_inkling_forward_position(f), k, seq);
        must(rf_inkling_forward_prefill(f, seq, k, nullptr, nullptr), "a prefill");
        done += k;
    }
}

/* A snapshot whose window wraps the rings goes back exactly: after enough tokens to write every
 * ring row again, a restore and the same tokens give the same bits. A clone of the sequence
 * holds the snapshot too, and a restore drops the snapshots past it. */
RF_TEST(a_snapshot_keeps_the_window_rings)
{
    const struct rf_inkling_model *m = load_model();
    enum {
        RING = RF_INKLING_WINDOW + RF_INKLING_PREFILL_MAX,
        AT = RING + RF_INKLING_WINDOW / 2, /* its window wraps the ring */
        LONG = AT + RF_BATCH_MAX + RING + RF_BATCH_MAX
    };
    const struct rf_inkling_forward_options o = {
        .max_context = LONG, .sequences = 2, .snapshot = true};
    struct rf_inkling_forward *f = nullptr;
    must(rf_inkling_forward_create(m, &o, &f), "create");
    RF_CHECK_UINT_EQ(rf_inkling_forward_sequences(f), 2);
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 0), UINT32_MAX);
    RF_CHECK(!rf_inkling_forward_restore(f, 0));
    RF_CHECK(!rf_inkling_forward_save(f, RF_INKLING_SNAPSHOTS));
    must(rf_inkling_forward_seek(f, AT - RF_INKLING_WINDOW - RF_BATCH_MAX), "seek");
    prefill_text(f, RF_INKLING_WINDOW + RF_BATCH_MAX);
    must(rf_inkling_forward_save(f, 0), "save");
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 0), AT);
    RF_CHECK(!rf_inkling_forward_rewind(f, 1)); /* a snapshot ends the pass before it */
    float *want = logits_for(RF_BATCH_MAX);
    float *got = logits_for(RF_BATCH_MAX);
    batch_at(f, want);
    prefill_text(f, RING); /* every ring row again */
    must(rf_inkling_forward_save(f, 1), "save");
    must(rf_inkling_forward_restore(f, 0), "restore");
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), AT);
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 0), AT);
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 1), UINT32_MAX);
    batch_at(f, got);
    for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
        same_logits("restored", AT + t, got + (size_t)t * RF_INKLING_VOCAB,
                    want + (size_t)t * RF_INKLING_VOCAB);
    }
    /* a clone holds it: the other sequence goes back to it as this one did */
    must(rf_inkling_forward_use(f, 1), "use");
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), 0);
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 0), UINT32_MAX);
    must(rf_inkling_forward_clone(f, 0), "clone");
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), AT + RF_BATCH_MAX);
    prefill_text(f, RING);
    must(rf_inkling_forward_restore(f, 0), "restore the clone");
    batch_at(f, got);
    for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
        same_logits("cloned", AT + t, got + (size_t)t * RF_INKLING_VOCAB,
                    want + (size_t)t * RF_INKLING_VOCAB);
    }
    must(rf_inkling_forward_use(f, 0), "use");
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), AT + RF_BATCH_MAX);
    RF_CHECK(!rf_inkling_forward_use(f, 2));
    must(rf_inkling_forward_reset(f), "reset");
    RF_CHECK_UINT_EQ(rf_inkling_forward_saved(f, 0), UINT32_MAX);
    free(got);
    free(want);
    rf_inkling_forward_free(f);
}

/* rf_inkling_forward_seek moves the position (for benchmarks), within the context only. */
RF_TEST(seek_moves_the_position)
{
    struct rf_inkling_forward *f = create(load_model(), false);
    RF_CHECK(!rf_inkling_forward_set_tier_top(f, 1)); /* created without a tier */
    RF_CHECK(rf_inkling_forward_set_tier_top(f, 0));
    RF_CHECK(!rf_inkling_forward_set_tier_tail(f, true));
    RF_CHECK(rf_inkling_forward_set_tier_tail(f, false));
    RF_CHECK(rf_inkling_forward_seek(f, CONTEXT - 1));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), CONTEXT - 1);
    RF_CHECK(!rf_inkling_forward_seek(f, CONTEXT));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), CONTEXT - 1);
    RF_CHECK(rf_inkling_forward_batch(f, tokens, 1, nullptr, nullptr));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), CONTEXT);
    rf_inkling_forward_free(f);
}

enum {
    TIER_TOP = 8,
    TIER_AT = RF_INKLING_REL_EXTENT + 3 * TIER_TOP, /* every query has more than TOP old keys */
    TIER_LONG = TIER_AT + 2 * RF_BATCH_MAX
};

/* A batch with the tier (and its tail if `tail`) from position TIER_AT into batch, and the
 * same batch exactly into exact; the first TIER_AT tokens exact. f is left at TIER_AT. */
static struct rf_inkling_forward *two_tier_batch(const int32_t *seq, bool tail, float *batch,
                                                 float *exact)
{
    const struct rf_inkling_forward_options o = {
        .max_context = TIER_LONG, .tier_top = TIER_TOP, .tier_tail = tail};
    struct rf_inkling_forward *f = nullptr;
    must(rf_inkling_forward_create(load_model(), &o, &f) && rf_inkling_forward_set_tier_top(f, 0),
         "create");
    for (uint32_t at = 0; at < TIER_AT; at += RF_BATCH_MAX) {
        const uint32_t n = TIER_AT - at < RF_BATCH_MAX ? TIER_AT - at : RF_BATCH_MAX;
        must(rf_inkling_forward_batch(f, seq + at, n, nullptr, nullptr), "prefill");
    }
    must(rf_inkling_forward_set_tier_top(f, TIER_TOP) &&
             rf_inkling_forward_batch(f, seq + TIER_AT, RF_BATCH_MAX, batch, nullptr) &&
             rf_inkling_forward_rewind(f, 0) && rf_inkling_forward_set_tier_top(f, 0) &&
             rf_inkling_forward_batch(f, seq + TIER_AT, RF_BATCH_MAX, exact, nullptr) &&
             rf_inkling_forward_rewind(f, 0) && rf_inkling_forward_set_tier_top(f, TIER_TOP),
         "batches");
    return f;
}

static bool any_bits_differ(const float *a, const float *b)
{
    for (size_t i = 0; i < (size_t)RF_BATCH_MAX * RF_INKLING_VOCAB; i++) {
        if (bits(a[i]) != bits(b[i])) {
            return true;
        }
    }
    return false;
}

/* Two-tier attention (rf_inkling_tier.h) past the bias extent: each query takes its own top keys,
 * so a batch still gives each token the bits it gets alone; and the tier does change the logits.
 * The same with the tail (rf_inkling_tier_tail), which changes them again. */
RF_TEST(two_tier_batches_give_the_bits_of_single_tokens)
{
    int32_t seq[TIER_LONG];
    for (uint32_t i = 0; i < TIER_LONG; i++) {
        seq[i] = (int32_t)((i * 7919U) % 150000U + 1000U);
    }
    float *batch[2] = {logits_for(RF_BATCH_MAX), logits_for(RF_BATCH_MAX)};
    float *exact = logits_for(RF_BATCH_MAX);
    float *one = logits_for(1);
    for (int tail = 0; tail < 2; tail++) {
        struct rf_inkling_forward *f = two_tier_batch(seq, tail == 1, batch[tail], exact);
        RF_CHECK(any_bits_differ(batch[tail], exact));
        for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
            must(rf_inkling_forward_batch(f, seq + TIER_AT + t, 1, one, nullptr), "one token");
            same_logits(tail == 1 ? "two-tier and tail" : "two-tier", t, one,
                        batch[tail] + (size_t)t * RF_INKLING_VOCAB);
        }
        rf_inkling_forward_free(f);
    }
    RF_CHECK(any_bits_differ(batch[0], batch[1]));
    free(one);
    free(exact);
    free(batch[1]);
    free(batch[0]);
}

/* Largest |a - b| over a token's logits, and whether their argmaxes agree. */
static double logit_gap(const float *a, const float *b, bool *same_top)
{
    double gap = 0.0;
    size_t top_a = 0;
    size_t top_b = 0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        gap = fmax(gap, fabs((double)a[i] - (double)b[i]));
        top_a = a[i] > a[top_a] ? i : top_a;
        top_b = b[i] > b[top_b] ? i : top_b;
    }
    *same_top = top_a == top_b;
    return gap;
}

/* A prompt of 37 tokens in one prefill (tiles of 8, 8, 8, 8, 5), then a token, against the
 * same in batches of RF_BATCH_MAX: the last prompt token's logits and the next one's. */
RF_TEST(prefill_matches_batches)
{
    enum {
        PROMPT = 37
    };
    const struct rf_inkling_model *m = load_model();
    int32_t seq[PROMPT + 1];
    for (uint32_t i = 0; i <= PROMPT; i++) {
        seq[i] = tokens[i % TOKENS] + (int32_t)i;
    }
    float *want = logits_for(2);
    float *got = logits_for(2);
    float *batch = logits_for(RF_BATCH_MAX);
    struct rf_inkling_forward *f = create(m, false);
    for (uint32_t at = 0; at < PROMPT; at += RF_BATCH_MAX) {
        const uint32_t n = PROMPT - at < RF_BATCH_MAX ? PROMPT - at : RF_BATCH_MAX;
        must(rf_inkling_forward_batch(f, seq + at, n, batch, nullptr), "batch");
        memcpy(want, batch + (size_t)(n - 1) * RF_INKLING_VOCAB, RF_INKLING_VOCAB * sizeof *want);
    }
    must(rf_inkling_forward_batch(f, seq + PROMPT, 1, want + RF_INKLING_VOCAB, nullptr), "next");
    rf_inkling_forward_free(f);

    f = create(m, false);
    int32_t top = -1;
    RF_REQUIRE(rf_inkling_forward_prefill(f, seq, PROMPT, got, &top));
    RF_CHECK_UINT_EQ(rf_inkling_forward_position(f), PROMPT);
    RF_CHECK(!rf_inkling_forward_rewind(f, PROMPT - 1)); /* a prefill is not rewound */
    RF_REQUIRE(rf_inkling_forward_batch(f, seq + PROMPT, 1, got + RF_INKLING_VOCAB, nullptr));
    for (uint32_t t = 0; t < 2; t++) {
        bool same = false;
        const double gap = logit_gap(got + (size_t)t * RF_INKLING_VOCAB,
                                     want + (size_t)t * RF_INKLING_VOCAB, &same);
        (void)fprintf(stderr, "prefill: token %u, largest logit difference %.3g\n", t, gap);
        RF_CHECK(same);
        /* logits span ~30; f16 matrix products (prefill) moved them by up to 0.5 here, on
         * arbitrary tokens; on real text the KLD is ~5e-4 (bench_prefill --compare) */
        RF_CHECK(gap < 1.0);
    }
    size_t top_want = 0;
    for (size_t i = 0; i < RF_INKLING_VOCAB; i++) {
        top_want = want[i] > want[top_want] ? i : top_want;
    }
    RF_CHECK_UINT_EQ((uint32_t)top, (uint32_t)top_want);
    RF_CHECK(!rf_inkling_forward_prefill(f, seq, RF_INKLING_PREFILL_MAX + 1, nullptr, nullptr));
    RF_CHECK(!rf_inkling_forward_prefill(f, seq, 0, nullptr, nullptr));
    rf_inkling_forward_free(f);
    free(batch);
    free(got);
    free(want);
}

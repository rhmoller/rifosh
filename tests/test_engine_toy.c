// cppcheck-suppress-file constParameterCallback
/*
 * The engine (rf_engine.h) on the toy family and on a family of the test's own making that
 * records what the engine asks of it: which family a file gets, what the engine says when none
 * runs it, the drafting defaults and their limits, and what the engine answers itself for a
 * family that leaves the optional calls out. The passes themselves are the family suite's
 * (family_suite.c).
 */

#include "rf_engine.h"
#include "rf_engine_model.h"
#include "rf_gguf.h"
#include "rf_spec.h"
#include "rf_test.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"
#include "toy_family.h"
#include "toy_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- a family that records */

/* What the engine last asked of the spy, and what the spy answers. */
static struct {
    struct rf_gguf gguf;
    bool mapped;
    bool refuse_open;
    uint32_t closed;
    uint32_t n_draft;
    float p_min;
    bool sampled;
    uint32_t prefills;
    int eos; /* what its open sets, as a family's fallback */
} spy;

static bool spy_open(struct rf_engine *e, char *error, size_t error_size)
{
    if (spy.refuse_open) {
        (void)snprintf(error, error_size, "the spy refuses");
        return false; /* (with impl null: close must take that) */
    }
    if (!rf_gguf_open(e->o.model, &spy.gguf, error, error_size)) {
        return false;
    }
    spy.mapped = true;
    e->impl = &spy;
    e->gguf = &spy.gguf;
    e->eos = spy.eos;
    e->vocab = TOY_COUNT;
    e->drafter = e->o.draft != nullptr;
    e->sample_rows = e->drafter ? RF_SPEC_BATCH_MAX : 0;
    e->sequences = 1;
    return true;
}

static void spy_close(void *impl)
{
    spy.closed++;
    if (impl != nullptr && spy.mapped) {
        rf_gguf_free(&spy.gguf);
        spy.mapped = false;
    }
}

static uint32_t spy_position(const void *impl)
{
    (void)impl;
    return 7;
}

static bool spy_reset(void *impl)
{
    (void)impl;
    return true;
}

/* What a pass of the spy gives: token 0, and a logit for it alone. */
static void spy_answer(float *logits, int32_t *argmax)
{
    if (logits != nullptr) {
        logits[0] = 0.0f;
    }
    if (argmax != nullptr) {
        *argmax = 0;
    }
}

static bool spy_prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits,
                        int32_t *argmax)
{
    (void)impl;
    (void)tokens;
    (void)n;
    spy_answer(logits, argmax);
    spy.prefills++;
    return true;
}

static bool spy_step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    (void)impl;
    (void)token;
    spy_answer(logits, argmax);
    return true;
}

/* The spy's drafter, as rf_spec_run asks it: the prompt's logits (sampled) or pick (greedy),
 * and a round's most drafts and least probability. It drafts nothing. */
static bool spy_spec_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits,
                            int32_t *next)
{
    (void)ctx;
    (void)tokens;
    (void)n;
    spy.sampled = logits != nullptr;
    spy_answer(logits, next);
    return true;
}

/* (drafts and logits below are not const: the callbacks' types, rf_spec_model's and
 * rf_pick_fn's, are a family's and a sampler's, which write them) */
static bool spy_spec_draft(void *ctx, int32_t next, uint32_t most, float p_min,
                           int32_t *drafts, // NOLINT(readability-non-const-parameter)
                           uint32_t *made)
{
    (void)ctx;
    (void)next;
    (void)drafts;
    spy.n_draft = most;
    spy.p_min = p_min;
    *made = 0;
    return true;
}

static bool spy_spec_batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits,
                           int32_t *picks)
{
    (void)ctx;
    (void)tokens;
    for (uint32_t i = 0; i < n; i++) {
        spy_answer(logits != nullptr ? logits + (size_t)i * TOY_COUNT : nullptr,
                   picks != nullptr ? picks + i : nullptr);
    }
    return true;
}

static bool spy_spec_keep(void *ctx, uint32_t keep, uint32_t n)
{
    (void)ctx;
    return keep == n;
}

static bool spy_spec(void *impl, struct rf_spec_model *m)
{
    (void)impl;
    *m = (struct rf_spec_model){.vocab = TOY_COUNT,
                                .n_draft_max = RF_ENGINE_DRAFT_MAX,
                                .prompt = spy_spec_prompt,
                                .draft = spy_spec_draft,
                                .batch = spy_spec_batch,
                                .keep = spy_spec_keep};
    return true;
}

/* No optional call: one sequence, no snapshots. */
static const struct rf_engine_model spy_family = {
    .architecture = "spy",
    .n_draft = 3,
    .p_min = 0.25f,
    .n_draft_max = 5,
    .open = spy_open,
    .close = spy_close,
    .position = spy_position,
    .reset = spy_reset,
    .prefill = spy_prefill,
    .step = spy_step,
    .spec = spy_spec,
};

/* The same, with no most drafts a round. */
static const struct rf_engine_model unlimited_family = {
    .architecture = "unlimited",
    .n_draft = 3,
    .p_min = 0.25f,
    .open = spy_open,
    .close = spy_close,
    .position = spy_position,
    .reset = spy_reset,
    .prefill = spy_prefill,
    .step = spy_step,
    .spec = spy_spec,
};

static const struct rf_engine_model *const families[] = {&spy_family, &toy_family,
                                                         &unlimited_family, nullptr};
static const struct rf_engine_model *const no_families[] = {nullptr};

/* ---------------------------------------------------------------- files */

/* The image as a file beside the toy's, named by `what`; the image is freed. The file's path,
 * good until the next call. */
static const char *file_with(const char *what, struct toy_image image)
{
    static char path[512];
    (void)snprintf(path, sizeof path, "%s.%.200s.gguf", TOY_MODEL_FILE, what);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "cannot write %s", path);
        exit(1);
    }
    const bool written = fwrite(image.bytes, 1, image.size, f) == image.size;
    const bool closed = fclose(f) == 0;
    free(image.bytes);
    if (!written || !closed) {
        rf_test_fail(__FILE__, __LINE__, "cannot write %s", path);
        exit(1);
    }
    return path;
}

/* A file of the toy tokenizer's image with this architecture (null: none named). */
static const char *file_of(const char *architecture)
{
    return file_with(architecture != nullptr ? architecture : "none",
                     toy_build((struct toy_options){.architecture = architecture}));
}

static bool open_with(const struct rf_engine_model *const *list, const struct rf_engine_options *o,
                      struct rf_engine *e, char *error, size_t error_size)
{
    memset(error, 0, error_size);
    return rf_engine_open(list, o, e, error, error_size);
}

/* ---------------------------------------------------------------- which family */

RF_TEST(a_file_gets_the_family_of_its_architecture)
{
    struct rf_engine e;
    char error[256];
    const struct rf_engine_options toy = {.model = TOY_MODEL_FILE, .context = 64, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &toy, &e, error, sizeof error));
    RF_CHECK(e.model == &toy_family);
    RF_CHECK_UINT_EQ(e.vocab, TOY_MODEL_COUNT);
    RF_CHECK_INT_EQ(e.eos, TOY_IM_END);
    RF_CHECK_INT_EQ(e.reply_header, TOY_IM_START);
    RF_CHECK(e.snapshots && !e.drafter);
    RF_CHECK_UINT_EQ(e.sequences, 1);
    RF_CHECK_UINT_EQ(e.sample_rows, 0);
    RF_CHECK_UINT_EQ(e.tokenizer.vocab.count, TOY_MODEL_COUNT);
    rf_engine_close(&e);
    RF_CHECK(e.model == nullptr && e.impl == nullptr);

    const struct rf_engine_options o = {.model = file_of("spy"), .context = 64, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    RF_CHECK(e.model == &spy_family);
    RF_CHECK_UINT_EQ(rf_engine_position(&e), 7);
    rf_engine_close(&e);
}

RF_TEST(a_file_no_family_runs_is_refused_with_their_names)
{
    struct rf_engine e;
    char error[256];
    struct rf_engine_options o = {.model = file_of("spyware"), .context = 64, .p_min = -1.0f};
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "architecture spyware: rifosh runs spy, toy, unlimited");
    RF_CHECK(e.model == nullptr);
    o.model = file_of("sp"); /* a name one of theirs starts with */
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "architecture sp: rifosh runs spy, toy, unlimited");
    o.model = file_of("toy");
    RF_CHECK(!open_with(no_families, &o, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "architecture toy: rifosh runs no model");
    o.model = file_of(nullptr);
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "the file names no general.architecture");
    o.model = "/nonexistent/model.gguf";
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    RF_CHECK(strlen(error) > 0);
    /* a long name is cut in the message, not copied whole */
    char name[200];
    memset(name, 'x', sizeof name - 1);
    name[sizeof name - 1] = '\0';
    o.model = file_of(name);
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    RF_CHECK(strncmp(error, "architecture xxxx", 17) == 0);
    RF_CHECK(strstr(error, ": rifosh runs spy, toy, unlimited") == error + 13 + 64);
}

/* More families than the message has room for: it is cut, and still a string. */
RF_TEST(a_long_list_of_families_is_cut_in_the_message)
{
    static const struct rf_engine_model long_name = {.architecture = "a_family_of_a_long_name"};
    const struct rf_engine_model *many[41];
    for (size_t i = 0; i < 40; i++) {
        many[i] = &long_name;
    }
    many[40] = nullptr;
    struct rf_engine e;
    char error[1024];
    const struct rf_engine_options o = {.model = file_of("spy"), .context = 64, .p_min = -1.0f};
    RF_CHECK(!open_with(many, &o, &e, error, sizeof error));
    static const char start[] = "architecture spy: rifosh runs a_family_of_a_long_name, a_fam";
    RF_CHECK(strncmp(error, start, sizeof start - 1) == 0);
    RF_CHECK_UINT_EQ(strlen(error), strlen("architecture spy: rifosh runs ") + 255);
}

RF_TEST(a_family_that_cannot_open_leaves_nothing_open)
{
    struct rf_engine e;
    char error[256];
    const struct rf_engine_options o = {.model = file_of("spy"), .context = 64, .p_min = -1.0f};
    spy.refuse_open = true;
    const uint32_t closed = spy.closed;
    RF_CHECK(!open_with(families, &o, &e, error, sizeof error));
    spy.refuse_open = false;
    RF_CHECK_STR_EQ(error, "the spy refuses");
    RF_CHECK_UINT_EQ(spy.closed, closed + 1);
    RF_CHECK(e.model == nullptr && e.impl == nullptr && !spy.mapped);
    /* the toy's own refusals */
    struct rf_engine_options toy = {.model = TOY_MODEL_FILE, .context = 1, .p_min = -1.0f};
    RF_CHECK(!open_with(families, &toy, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "the toy's context is 2 to 65536 tokens");
    toy.context = 64;
    toy.draft = file_of("spy");
    RF_CHECK(!open_with(families, &toy, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "the drafter is not a toy's");
    toy.draft = nullptr;
    toy.tier_top = 8;
    RF_CHECK(!open_with(families, &toy, &e, error, sizeof error));
    RF_CHECK_STR_EQ(error, "the toy has neither that rounding nor tiers");
}

/* ---------------------------------------------------------------- drafting */

static bool nothing(void *ctx, int32_t token)
{
    (void)ctx;
    (void)token;
    return false;
}

/* Takes two tokens: the prompt's next, and the first round's. */
static bool two(void *ctx, int32_t token)
{
    (void)token;
    uint32_t *n = ctx;
    return ++*n < 2;
}

static int32_t pick_first(void *ctx, float *logits) // NOLINT(readability-non-const-parameter)
{
    (void)ctx;
    (void)logits;
    return 0;
}

/* What the family's drafter is asked for these options: its drafts a round. */
static uint32_t drafts_for(const char *architecture, uint32_t n_draft, float p_min, float *p_seen)
{
    struct rf_engine e;
    char error[256];
    const char *path = file_of(architecture);
    const struct rf_engine_options o = {
        .model = path, .draft = path, .context = 64, .n_draft = n_draft, .p_min = p_min};
    if (!open_with(families, &o, &e, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "opening %s: %s", path, error);
        return UINT32_MAX;
    }
    const int32_t prompt = 1;
    struct rf_spec_stats stats;
    spy.n_draft = UINT32_MAX;
    uint32_t taken = 0;
    RF_CHECK(rf_engine_speculate(&e, &prompt, 1, 20, two, &taken, &stats));
    RF_CHECK(!spy.sampled);
    *p_seen = spy.p_min;
    rf_engine_close(&e);
    return spy.n_draft;
}

RF_TEST(the_drafting_defaults_are_the_familys_and_its_most_holds)
{
    float p = 0.0f;
    RF_CHECK_UINT_EQ(drafts_for("spy", 0, -1.0f, &p), 3); /* the default */
    RF_CHECK(p == 0.25f);
    RF_CHECK_UINT_EQ(drafts_for("spy", 1, 0.0f, &p), 1);
    RF_CHECK(p == 0.0f); /* 0 is a choice, not the default */
    RF_CHECK_UINT_EQ(drafts_for("spy", 5, 0.75f, &p), 5);
    RF_CHECK(p == 0.75f);
    RF_CHECK_UINT_EQ(drafts_for("spy", 6, -0.5f, &p), 5); /* cut to its most */
    RF_CHECK(p == 0.25f);
    RF_CHECK_UINT_EQ(drafts_for("spy", 100, 1.0f, &p), 5);
    /* a family that names no most is cut to its drafter's (rf_spec_model.n_draft_max) */
    RF_CHECK_UINT_EQ(drafts_for("unlimited", 100, -1.0f, &p), RF_ENGINE_DRAFT_MAX);
    RF_CHECK_UINT_EQ(drafts_for("unlimited", 0, -1.0f, &p), 3);
}

RF_TEST(drafting_needs_a_drafter_and_sampling_a_sampler)
{
    struct rf_engine e;
    char error[256];
    const char *path = file_of("spy");
    struct rf_engine_options o = {.model = path, .context = 64, .p_min = -1.0f};
    const int32_t prompt = 1;
    struct rf_spec_stats stats;
    float rows[RF_SPEC_BATCH_MAX * TOY_COUNT] = {0};
    const struct rf_spec_sampler sampler = {.pick = pick_first, .logits = rows};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    spy.n_draft = UINT32_MAX;
    RF_CHECK(!rf_engine_speculate(&e, &prompt, 1, 1, nothing, nullptr, &stats));
    RF_CHECK(!rf_engine_speculate_sampled(&e, &prompt, 1, 1, &sampler, nothing, nullptr, &stats));
    RF_CHECK_UINT_EQ(spy.n_draft, UINT32_MAX); /* the family was not asked */
    rf_engine_close(&e);

    o.draft = path;
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    RF_CHECK(!rf_engine_speculate_sampled(&e, &prompt, 1, 1, nullptr, nothing, nullptr, &stats));
    RF_CHECK_UINT_EQ(spy.n_draft, UINT32_MAX);
    uint32_t taken = 0;
    RF_CHECK(rf_engine_speculate_sampled(&e, &prompt, 1, 20, &sampler, two, &taken, &stats));
    RF_CHECK(spy.sampled);
    RF_CHECK_UINT_EQ(spy.n_draft, 3);
    rf_engine_close(&e);
}

/* ---------------------------------------------------------------- what a family leaves out */

RF_TEST(a_family_without_the_optional_calls_has_one_sequence_and_no_snapshot)
{
    struct rf_engine e;
    char error[256];
    const struct rf_engine_options o = {.model = file_of("spy"), .context = 64, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    RF_CHECK(rf_engine_use(&e, 0));
    RF_CHECK(!rf_engine_use(&e, 1));
    RF_CHECK(!rf_engine_save(&e, RF_SNAPSHOT_REPLY));
    RF_CHECK(!rf_engine_restore(&e, RF_SNAPSHOT_REPLY));
    RF_CHECK_UINT_EQ(rf_engine_saved(&e, RF_SNAPSHOT_REPLY), UINT32_MAX);
    RF_CHECK(!rf_engine_clone(&e, 0));
    RF_CHECK(rf_engine_reset(&e));
    /* a prefill of nothing does not reach the family */
    const int32_t token = 1;
    spy.prefills = 0;
    RF_CHECK(!rf_engine_prefill(&e, &token, 0, nullptr, nullptr));
    RF_CHECK_UINT_EQ(spy.prefills, 0);
    RF_CHECK(rf_engine_prefill(&e, &token, 1, nullptr, nullptr));
    RF_CHECK_UINT_EQ(spy.prefills, 1);
    RF_CHECK(rf_engine_step(&e, token, nullptr, nullptr));
    rf_engine_close(&e);
}

/* The file's tokenizer.ggml.eos_token_id rules; without it, what the family's open set. */
RF_TEST(the_end_token_is_the_files_or_else_the_familys)
{
    struct rf_engine e;
    char error[256];
    spy.eos = 5;
    struct rf_engine_options o = {.model = file_of("spy"), .context = 64, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    RF_CHECK_INT_EQ(e.eos, TOY_IM_END); /* a model file names it */
    rf_engine_close(&e);

    /* a file that names the architecture and no end token */
    struct toy_image image = {0};
    toy_put(&image, "GGUF", 4);
    toy_u32(&image, 3);
    toy_u64(&image, 0);
    toy_u64(&image, 1);
    toy_key_string(&image, "general.architecture", "spy");
    while (image.size % 32 != 0) {
        toy_put(&image, "", 1);
    }
    o.model = file_with("noeos", image);
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    RF_CHECK_INT_EQ(e.eos, 5);
    rf_engine_close(&e);
    spy.eos = 0;
}

/* ---------------------------------------------------------------- the toy's own */

/* Greedy decoding by the engine: the text of `steps` tokens after the prompt's text. */
static size_t reply(struct rf_engine *e, const char *text, uint32_t steps, char *out, size_t size)
{
    int32_t ids[256];
    const size_t n = rf_tokenize(&e->tokenizer, text, strlen(text), true, ids, 256);
    RF_CHECK(n > 0 && n <= 256);
    RF_CHECK(rf_engine_reset(e));
    int32_t next = -1;
    RF_CHECK(rf_engine_prefill(e, ids, (uint32_t)n, nullptr, &next));
    size_t at = 0;
    for (uint32_t i = 0; i < steps && next != e->eos; i++) {
        at += rf_vocab_decode(&e->tokenizer.vocab, next, out + at, size - 1 - at);
        const int32_t token = next;
        RF_CHECK(rf_engine_step(e, token, nullptr, &next));
    }
    out[at] = '\0';
    return at;
}

RF_TEST(the_toy_says_what_its_script_says)
{
    struct rf_engine e;
    char error[256];
    const struct rf_engine_options o = {.model = TOY_MODEL_FILE, .context = 256, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    char text[512];
    (void)reply(&e, "say:hello, world. wow<|im_end|>\n<|im_start|>assistant\n", 64, text,
                sizeof text);
    RF_CHECK_STR_EQ(text, "hello, world. wow");
    /* the last script before the turn rules, and a turn that started as it says goes on */
    (void)reply(&e, "say:one<|im_end|>say:two three<|im_end|>\n<|im_start|>assistant\ntwo", 64,
                text, sizeof text);
    RF_CHECK_STR_EQ(text, " three");
    /* control tokens a script spells are the tokens */
    (void)reply(&e, "say:<think>a</think>b<|im_end|><|im_start|>assistant\n", 64, text,
                sizeof text);
    RF_CHECK_STR_EQ(text, "<think>a</think>b");
    int32_t next = -1;
    int32_t ids[64];
    const char *open = "say:<think>a<|im_end|><|im_start|>assistant\n";
    const size_t n = rf_tokenize(&e.tokenizer, open, strlen(open), true, ids, 64);
    RF_CHECK(rf_engine_reset(&e));
    RF_CHECK(rf_engine_prefill(&e, ids, (uint32_t)n, nullptr, &next));
    RF_CHECK_INT_EQ(next, TOY_THINK);
    /* a character of several bytes, and a turn cut inside a token of several */
    (void)reply(&e, "say:caf\xC3\xA9 \xE2\x98\x83<|im_end|><|im_start|>assistant\n", 64, text,
                sizeof text);
    RF_CHECK_STR_EQ(text, "caf\xC3\xA9 \xE2\x98\x83");
    (void)reply(&e, "say:hello<|im_end|><|im_start|>assistant\nhel", 64, text, sizeof text);
    RF_CHECK_STR_EQ(text, "lo");
    /* without a script, or off it, the text goes on by all of it: the same again, and other
     * text after another start */
    char first[512];
    char second[512];
    const size_t a = reply(&e, "ramble: once upon a time", 80, first, sizeof first);
    const size_t b = reply(&e, "ramble: once upon a time", 80, second, sizeof second);
    RF_CHECK_UINT_EQ(a, 80); /* it rambles: no end */
    RF_CHECK(a == b && memcmp(first, second, a) == 0);
    (void)reply(&e, "ramble: once upon a tim", 80, second, sizeof second);
    RF_CHECK(memcmp(first, second, a) != 0);
    (void)reply(&e, "say:abc<|im_end|><|im_start|>assistant\nabd", 20, text, sizeof text);
    RF_CHECK(strlen(text) > 0 && text[0] != 'c');
    rf_engine_close(&e);
}

RF_TEST(the_toys_logits_put_its_token_first_and_a_letter_second)
{
    struct rf_engine e;
    char error[256];
    const struct rf_engine_options o = {.model = TOY_MODEL_FILE, .context = 64, .p_min = -1.0f};
    RF_REQUIRE(open_with(families, &o, &e, error, sizeof error));
    float logits[TOY_MODEL_COUNT];
    const int32_t prompt[] = {'r', 'a', 'm', 'b', 'l', 'e', ':'};
    int32_t next = -1;
    RF_CHECK(rf_engine_prefill(&e, prompt, 7, logits, &next));
    uint32_t above = 0;
    int32_t second = -1;
    for (int32_t v = 0; v < TOY_MODEL_COUNT; v++) {
        above += logits[v] > 0.0f ? 1 : 0;
        if (logits[v] == 4.0f) {
            second = v;
        }
    }
    RF_CHECK_UINT_EQ(above, 2);
    RF_CHECK(logits[next] == 5.0f);
    RF_CHECK(second >= 0 && second != next && second < 256);
    /* a token outside the vocabulary is refused, and nothing moves */
    const int32_t outside = TOY_MODEL_COUNT;
    RF_CHECK(!rf_engine_prefill(&e, &outside, 1, nullptr, &next));
    RF_CHECK(!rf_engine_step(&e, -1, nullptr, &next));
    RF_CHECK_UINT_EQ(rf_engine_position(&e), 7);
    rf_engine_close(&e);
}

// cppcheck-suppress-file constParameterCallback
// (the calls take the family's state as the engine's void *impl, as every family's do)
/*
 * The toy family (toy_family.h): a sequence is its tokens, and every output is computed again
 * from them. A snapshot is a position, since the tokens before it stay; a pass taken back is a
 * shorter count.
 */
#include "toy_family.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_engine.h"
#include "rf_engine_model.h"
#include "rf_gguf.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    SNAPSHOTS = 2,
    TOKEN_TEXT_MAX = 16 /* bytes a token of the toy's vocabulary spells, at most */
};

static constexpr uint32_t none = UINT32_MAX;
static constexpr float sure = 0.9f; /* the drafter's probability for a draft */
static constexpr float unsure = 0.3f;

static const char architecture[] = "toy";
static const char turn_start[] = "<|im_start|>";
static const char turn_end[] = "<|im_end|>";
static const char header[] = "assistant\n";
static const char say[] = "say:";
static const char ramble[] = "ramble:";
/* The hash's letters: none that the toy vocabulary merges with another (h, l, w), so that the
 * text tokenizes back to the tokens the model gave. */
static const char letters[] = "etaoinsrdcumfypgbvk ,.\n";
enum {
    LETTERS = sizeof letters - 1,
    END_ONE_IN = 31
};

struct sequence {
    int32_t *tokens; /* context of them; past n, scratch */
    uint32_t n;
    uint32_t last_n;           /* the last pass's tokens while it can be taken back; else 0 */
    uint32_t saved[SNAPSHOTS]; /* positions, or none */
    bool failed;
    bool behind; /* toy_controls.lags: the drafter has not seen all of it */
};

struct toy {
    struct rf_gguf gguf;
    bool mapped;
    struct rf_tokenizer tokenizer; /* its own: the engine's struct may move */
    bool tokenizing;
    uint32_t vocab;
    uint32_t context;
    int32_t end; /* <|im_end|> */
    bool drafter;
    struct sequence *sequences;
    uint32_t n_sequences;
    struct sequence *seq; /* the current one */
    char *text;           /* scratch: a sequence as text, and a turn as it should be */
    size_t text_size;
    int32_t *ids; /* scratch: a scripted turn's tokens */
    size_t n_ids;
    uint32_t since_prompt; /* the model's passes since the last prefill */
    uint32_t drafts_since; /* and the drafter's calls */
    struct toy_controls c;
};

static struct toy *of(void *impl)
{
    return impl;
}

struct toy_controls *toy_controls(struct rf_engine *e)
{
    return &of(e->impl)->c;
}

static bool fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

/* ---------------------------------------------------------------- the function */

/* The last place `what` starts in the n bytes of text, or SIZE_MAX. */
static size_t last_of(const char *text, size_t n, const char *what)
{
    const size_t m = strlen(what);
    for (size_t i = n; i-- > 0;) {
        if (i + m <= n && memcmp(text + i, what, m) == 0) {
            return i;
        }
    }
    return SIZE_MAX;
}

static uint64_t hash_of(const char *text, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ULL; /* FNV-1a */
    for (size_t i = 0; i < n; i++) {
        h = (h ^ (unsigned char)text[i]) * 0x100000001B3ULL;
    }
    return h ^ (h >> 29); /* its low bits alone repeat with the last byte */
}

/*
 * How the turn goes on by its script, or -1 when the text (n bytes in k->text) is in no
 * scripted turn: see toy_family.h. The script's turn is written after the text, in the
 * scratch.
 */
static int32_t scripted(struct toy *k, size_t n)
{
    const size_t start = last_of(k->text, n, turn_start);
    const size_t said = start != SIZE_MAX ? last_of(k->text, start, say) : SIZE_MAX;
    if (said == SIZE_MAX) {
        return -1;
    }
    const char *script = k->text + said + strlen(say);
    size_t script_size = start - (said + strlen(say));
    for (size_t i = 0; i + strlen(turn_end) <= script_size; i++) {
        if (memcmp(script + i, turn_end, strlen(turn_end)) == 0) {
            script_size = i;
            break;
        }
    }
    char *turn = k->text + n; /* (the scratch holds the text twice over, and the ends) */
    size_t turn_size = 0;
    memcpy(turn, header, strlen(header));
    turn_size += strlen(header);
    memcpy(turn + turn_size, script, script_size);
    turn_size += script_size;
    memcpy(turn + turn_size, turn_end, strlen(turn_end));
    turn_size += strlen(turn_end);
    const char *so_far = k->text + start + strlen(turn_start);
    const size_t so_far_size = n - (start + strlen(turn_start));
    if (so_far_size >= turn_size || memcmp(so_far, turn, so_far_size) != 0) {
        return -1;
    }
    /* The whole turn's tokens, and the one that starts where the turn has got to. (Not the
     * rest's first token: the rest may start inside a character.) */
    const size_t made = rf_tokenize(&k->tokenizer, turn, turn_size, true, k->ids, k->n_ids);
    if (made == SIZE_MAX) {
        return -1;
    }
    size_t at = 0;
    for (size_t i = 0; i < made && i < k->n_ids && at < so_far_size; i++) {
        char spelled[TOKEN_TEXT_MAX];
        at += rf_vocab_decode(&k->tokenizer.vocab, k->ids[i], spelled, sizeof spelled);
        if (at == so_far_size && i + 1 < made && i + 1 < k->n_ids) {
            return k->ids[i + 1];
        }
    }
    /* at its start; or inside a token (the text so far was not cut at one): a byte on, the
     * bytes being the toy's first 256 tokens */
    return so_far_size == 0 ? k->ids[0] : (unsigned char)turn[so_far_size];
}

/* The token after the n tokens, and the second choice: a letter that is not it. */
static int32_t next_of(struct toy *k, const int32_t *tokens, uint32_t n, int32_t *second)
{
    size_t size = 0;
    for (uint32_t i = 0; i < n; i++) {
        const size_t spelled =
            rf_vocab_decode(&k->tokenizer.vocab, tokens[i], k->text + size, TOKEN_TEXT_MAX);
        size += spelled < TOKEN_TEXT_MAX ? spelled : TOKEN_TEXT_MAX;
    }
    const uint64_t h = hash_of(k->text, size);
    const size_t letter = (size_t)(h % LETTERS);
    const size_t other = (letter + 1 + (size_t)((h >> 8) % (LETTERS - 1))) % LETTERS;
    *second = (unsigned char)letters[other];
    const int32_t by_script = scripted(k, size);
    if (by_script >= 0) {
        return by_script;
    }
    const bool ends = (h >> 16) % END_ONE_IN == 0 && last_of(k->text, size, ramble) == SIZE_MAX;
    return ends ? k->end : (unsigned char)letters[letter];
}

/* A token's outputs, each if not null: the logits of the vocabulary, the most likely next. */
static void outputs(struct toy *k, const int32_t *tokens, uint32_t n, float *logits, int32_t *pick)
{
    int32_t second = 0;
    const int32_t next = next_of(k, tokens, n, &second);
    if (logits != nullptr) {
        for (uint32_t v = 0; v < k->vocab; v++) {
            logits[v] = -20.0f;
        }
        logits[second] = 4.0f;
        logits[next] = 5.0f;
    }
    if (pick != nullptr) {
        *pick = next;
    }
}

/* ---------------------------------------------------------------- passes */

static void nap(uint32_t ms)
{
    if (ms > 0) {
        const struct timespec t = {.tv_sec = ms / 1000, .tv_nsec = (long)(ms % 1000) * 1000000L};
        (void)nanosleep(&t, nullptr);
    }
}

/* Whether the pass fails, as told (toy_controls): its sequence is over then. */
static bool pass_fails(struct toy *k, bool prefill)
{
    k->c.passes++;
    bool fails = false;
    if (prefill) {
        k->since_prompt = 0;
        k->drafts_since = 0;
        fails = k->c.fail_prefill;
        k->c.fail_prefill = false;
    } else {
        k->since_prompt++;
        fails = k->since_prompt == k->c.fail_pass;
        if (k->since_prompt == k->c.fail_buffer) {
            struct rf_buf lost = {0};
            rf_buf_fail(&lost);
        }
    }
    k->seq->failed = k->seq->failed || fails;
    return fails;
}

/*
 * n tokens at the next positions. rows: each token's outputs (n of them), or else the last
 * one's alone. Refused, with nothing changed, for no tokens, a token outside the vocabulary,
 * more than the context holds, or a sequence a call failed on.
 */
static bool pass(struct toy *k, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks,
                 bool rows, bool prefill)
{
    struct sequence *q = k->seq;
    if (q->failed || n == 0 || n > k->context - q->n) {
        return false;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= k->vocab) {
            return false;
        }
    }
    if (pass_fails(k, prefill)) {
        return false;
    }
    nap(k->c.pass_ms);
    memcpy(q->tokens + q->n, tokens, n * sizeof *tokens);
    for (uint32_t i = rows ? 0 : n - 1; i < n; i++) {
        const uint32_t row = rows ? i : 0;
        outputs(k, q->tokens, q->n + i + 1,
                logits != nullptr ? logits + (size_t)row * k->vocab : nullptr,
                picks != nullptr ? picks + row : nullptr);
    }
    q->n += n;
    q->last_n = prefill ? 0 : n;
    return true;
}

/* A pass the drafter has no part in: with toy_controls.lags it is behind from then on. */
static bool plain(struct toy *k, bool passed)
{
    k->seq->behind = k->seq->behind || (passed && k->c.lags && k->drafter);
    return passed;
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    return plain(of(impl), pass(of(impl), tokens, n, logits, argmax, false, true));
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    return plain(of(impl), pass(of(impl), &token, 1, logits, argmax, false, false));
}

static bool draft_in_step(const void *impl)
{
    return !((const struct toy *)impl)->seq->behind;
}

/* ---------------------------------------------------------------- with the drafter */

static bool spec_prompt(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    struct toy *k = ctx;
    return k->drafter && (logits == nullptr) != (next == nullptr) && n <= UINT32_MAX &&
           pass(k, tokens, (uint32_t)n, logits, next, false, true);
}

static bool spec_batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    return n <= RF_SPEC_BATCH_MAX && (logits == nullptr) != (picks == nullptr) &&
           pass(ctx, tokens, n, logits, picks, true, false);
}

/* Takes back the end of the last pass: its first `keep` tokens stay. Snapshots past them go. */
static bool spec_keep(void *ctx, uint32_t keep, uint32_t n)
{
    struct toy *k = ctx;
    struct sequence *q = k->seq;
    if (q->failed || keep == 0 || keep > n || n != q->last_n) {
        return false;
    }
    q->n -= n - keep;
    q->last_n = keep;
    for (uint32_t i = 0; i < SNAPSHOTS; i++) {
        if (q->saved[i] != none && q->saved[i] > q->n) {
            q->saved[i] = none;
        }
    }
    return true;
}

/* The drafts are the model's own tokens after `next`, but where toy_controls says otherwise. */
static bool spec_draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                       uint32_t *made)
{
    struct toy *k = ctx;
    struct sequence *q = k->seq;
    *made = 0;
    if (!k->drafter || q->failed || next < 0 || (uint32_t)next >= k->vocab) {
        return false;
    }
    k->c.draft_calls++;
    k->drafts_since++;
    if (k->drafts_since == k->c.fail_draft) {
        q->failed = true;
        return false;
    }
    if (k->c.nothing_every != 0 && k->c.draft_calls % k->c.nothing_every == 0) {
        return true;
    }
    /* The tokens past the sequence's are scratch. Like the models' drafters this one does not
     * know the context: a round that does not fit fails in its pass. */
    uint32_t n = q->n;
    q->tokens[n++] = next;
    while (*made < most && *made < RF_SPEC_BATCH_MAX - 1) {
        int32_t second = 0;
        int32_t draft = next_of(k, q->tokens, n, &second);
        k->c.drafts++;
        if (k->c.wrong_every != 0 && k->c.drafts % k->c.wrong_every == 0) {
            draft = second;
        }
        const bool doubts = k->c.unsure_every != 0 && k->c.drafts % k->c.unsure_every == 0;
        if ((doubts ? unsure : sure) < p_min) {
            break;
        }
        drafts[(*made)++] = draft;
        q->tokens[n++] = draft;
    }
    return true;
}

static bool speculate(void *impl, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      uint32_t n_draft, float p_min, const struct rf_spec_sampler *sampler,
                      rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    struct toy *k = impl;
    const struct rf_spec_model m = {.ctx = k,
                                    .vocab = k->vocab,
                                    .n_draft_max = TOY_DRAFT_MAX,
                                    .prompt = spec_prompt,
                                    .draft = spec_draft,
                                    .batch = spec_batch,
                                    .keep = spec_keep};
    return !k->seq->behind &&
           rf_spec_run(&m, prompt, n_prompt, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

/* ---------------------------------------------------------------- sequences and snapshots */

static uint32_t position(const void *impl)
{
    return ((const struct toy *)impl)->seq->n;
}

static void start_over(struct sequence *q)
{
    q->n = 0;
    q->last_n = 0;
    q->failed = false;
    q->behind = false;
    for (uint32_t i = 0; i < SNAPSHOTS; i++) {
        q->saved[i] = none;
    }
}

static bool reset(void *impl)
{
    start_over(of(impl)->seq);
    return true;
}

static bool use(void *impl, uint32_t i)
{
    struct toy *k = impl;
    if (i >= k->n_sequences) {
        return false;
    }
    k->seq = &k->sequences[i];
    return true;
}

static_assert((unsigned)RF_SNAPSHOT_HEAD < (unsigned)SNAPSHOTS, "a toy sequence keeps each kind");

static bool save(void *impl, enum rf_engine_snapshot which)
{
    struct sequence *q = of(impl)->seq;
    if (q->failed || (unsigned)which >= (unsigned)SNAPSHOTS) {
        return false;
    }
    q->saved[which] = q->n;
    q->last_n = 0; /* a snapshot ends the taking back */
    return true;
}

static uint32_t saved(const void *impl, enum rf_engine_snapshot which)
{
    const struct sequence *q = ((const struct toy *)impl)->seq;
    return (unsigned)which < (unsigned)SNAPSHOTS ? q->saved[which] : none;
}

/* Back to the snapshot, while the sequence is at or past it; the snapshots past it go. */
static bool restore(void *impl, enum rf_engine_snapshot which)
{
    struct sequence *q = of(impl)->seq;
    const uint32_t at = saved(impl, which);
    if (q->failed || at == none || at > q->n) {
        return false;
    }
    q->n = at;
    q->last_n = 0;
    for (uint32_t i = 0; i < SNAPSHOTS; i++) {
        if (q->saved[i] != none && q->saved[i] > at) {
            q->saved[i] = none;
        }
    }
    return true;
}

static bool clone(void *impl, uint32_t from)
{
    struct toy *k = impl;
    if (from >= k->n_sequences || k->sequences[from].failed) {
        return false;
    }
    const struct sequence *source = &k->sequences[from];
    struct sequence *q = k->seq;
    if (q != source) {
        memcpy(q->tokens, source->tokens, source->n * sizeof *q->tokens);
        q->n = source->n;
        q->behind = source->behind;
        memcpy(q->saved, source->saved, sizeof q->saved);
    }
    q->last_n = 0;
    q->failed = false;
    return true;
}

/* ---------------------------------------------------------------- opening */

static uint32_t from_environment(const char *name)
{
    const char *value = getenv(name);
    return value != nullptr ? (uint32_t)strtoul(value, nullptr, 10) : 0;
}

/* Whether the file at path is a toy's. */
static bool is_toy(const char *path, char *error, size_t error_size)
{
    struct rf_gguf g;
    if (!rf_gguf_open(path, &g, error, error_size)) {
        return false;
    }
    struct rf_gguf_string arch = {0};
    const bool toy = rf_gguf_get_string(&g, "general.architecture", &arch) &&
                     arch.size == strlen(architecture) &&
                     memcmp(arch.data, architecture, arch.size) == 0;
    rf_gguf_free(&g);
    if (!toy) {
        return fail(error, error_size, "the drafter is not a toy's");
    }
    return true;
}

static int32_t find(const struct rf_tokenizer *t, const char *text)
{
    return rf_tokenizer_find(t, text, strlen(text));
}

static bool specials(struct rf_engine *e)
{
    const struct rf_tokenizer *t = &e->tokenizer;
    struct rf_chat_specials *sp = &e->specials;
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_QWEN4, /* ChatML, as text: nothing of that model */
        .think = find(t, "<think>"),
        .think_end = find(t, "</think>"),
        .call = find(t, "<tool_call>"),
        .call_end = find(t, "</tool_call>"),
        .turn_ends = {find(t, turn_end), find(t, "<|endoftext|>"), find(t, turn_start)}};
    return sp->think >= 0 && sp->think_end >= 0 && sp->call >= 0 && sp->call_end >= 0 &&
           sp->turn_ends[0] >= 0 && sp->turn_ends[1] >= 0 && sp->turn_ends[2] >= 0;
}

static bool allocate(struct toy *k, uint32_t sequences)
{
    k->n_sequences = sequences == 0 ? 1 : sequences;
    k->sequences = calloc(k->n_sequences, sizeof *k->sequences);
    /* the text of a full context, then a turn of its script, its header and its end */
    k->text_size = 2 * ((size_t)k->context + RF_SPEC_BATCH_MAX + 2) * TOKEN_TEXT_MAX;
    k->text = malloc(k->text_size);
    k->n_ids = (size_t)k->context + TOKEN_TEXT_MAX; /* a script, its header and its end */
    k->ids = malloc(k->n_ids * sizeof *k->ids);
    bool ok = k->sequences != nullptr && k->text != nullptr && k->ids != nullptr;
    for (uint32_t i = 0; ok && i < k->n_sequences; i++) {
        /* the context, and a round's drafts past it */
        k->sequences[i].tokens =
            malloc(((size_t)k->context + RF_SPEC_BATCH_MAX) * sizeof *k->sequences[i].tokens);
        ok = k->sequences[i].tokens != nullptr;
        start_over(&k->sequences[i]);
    }
    k->seq = k->sequences;
    return ok;
}

static bool open_toy(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.llama_rounding || e->o.tier_top != 0 || e->o.tier_tail) {
        return fail(error, error_size, "the toy has neither that rounding nor tiers");
    }
    if (e->o.context < 2 || e->o.context > TOY_CONTEXT_MAX) {
        return fail(error, error_size, "the toy's context is 2 to 65536 tokens");
    }
    struct toy *k = calloc(1, sizeof *k);
    if (k == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    e->impl = k;
    if (!rf_gguf_open(e->o.model, &k->gguf, error, error_size)) {
        return false;
    }
    k->mapped = true;
    e->gguf = &k->gguf;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size) ||
        !rf_tokenizer_load(e->gguf, &k->tokenizer, error, error_size)) {
        return false;
    }
    k->tokenizing = true;
    if (!specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    if (e->o.draft != nullptr && !is_toy(e->o.draft, error, error_size)) {
        return false;
    }
    k->vocab = (uint32_t)e->tokenizer.vocab.count;
    k->context = e->o.context;
    k->end = e->specials.turn_ends[0];
    k->drafter = e->o.draft != nullptr;
    if (!allocate(k, e->o.sequences)) {
        return fail(error, error_size, "out of memory");
    }
    k->c = (struct toy_controls){.wrong_every = from_environment("TOY_WRONG_EVERY"),
                                 .unsure_every = from_environment("TOY_UNSURE_EVERY"),
                                 .nothing_every = from_environment("TOY_NOTHING_EVERY"),
                                 .fail_pass = from_environment("TOY_FAIL_PASS"),
                                 .fail_prefill = from_environment("TOY_FAIL_PREFILL") != 0,
                                 .fail_buffer = from_environment("TOY_FAIL_BUFFER"),
                                 .pass_ms = from_environment("TOY_PASS_MS"),
                                 .lags = from_environment("TOY_DRAFT_LAGS") != 0};
    e->vocab = k->vocab;
    e->eos = k->end;
    e->drafter = k->drafter;
    e->sample_rows = k->drafter && !k->c.lags ? RF_SPEC_BATCH_MAX : 0;
    e->snapshots = !k->c.lags;
    e->sequences = k->n_sequences;
    e->reply_header = e->specials.turn_ends[2]; /* <|im_start|> */
    return true;
}

static void close_toy(void *impl)
{
    struct toy *k = impl;
    if (k == nullptr) {
        return;
    }
    for (uint32_t i = 0; k->sequences != nullptr && i < k->n_sequences; i++) {
        free(k->sequences[i].tokens);
    }
    free(k->sequences);
    free(k->text);
    free(k->ids);
    if (k->tokenizing) {
        rf_tokenizer_free(&k->tokenizer);
    }
    if (k->mapped) {
        rf_gguf_free(&k->gguf);
    }
    free(k);
}

static_assert((uint32_t)TOY_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);
static_assert((uint32_t)TOY_DRAFT_MAX < (uint32_t)RF_SPEC_BATCH_MAX);

const struct rf_engine_model toy_family = {
    .architecture = architecture,
    .n_draft = TOY_N_DRAFT,
    .p_min = 0.5f,
    .n_draft_max = TOY_DRAFT_MAX,
    .open = open_toy,
    .close = close_toy,
    .position = position,
    .reset = reset,
    .prefill = prefill,
    .step = step,
    .speculate = speculate,
    .draft_in_step = draft_in_step,
    .use = use,
    .save = save,
    .restore = restore,
    .saved = saved,
    .clone = clone,
};

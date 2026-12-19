// cppcheck-suppress-file constParameterCallback
// (the calls take the family's state as the engine's void *impl; cppcheck would have those that
// only use its handles take a const one, though they change what the handles point to)
/*
 * NemoChonk behind the engine (rf_engine_model.h): rf_nemochonk_forward, its sequences
 * (o.sequences) and snapshots, with the MTP drafter (a file of its own) if one is given.
 */
#include "rf_engine_nemochonk.h"

#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_chat.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_forward.h"
#include "rf_nemochonk_spec.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    /* the most tokens of a prefill pass: 958 tok/s at 512, 1012 at 1024
     * (notes/2026-12-18-nemochonk-prefill.md); the scratch grows with it, attention's scores
     * with the context too (4 GiB at 131072) */
    PREFILL_TOKENS = 512
};

struct nemochonk {
    struct rf_nemochonk_model *m;
    struct rf_nemochonk_forward *f;
};

/* The family's state, the engine's impl: its handles (pointers) are used, never replaced. */
static const struct nemochonk *of(const void *impl)
{
    return impl;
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
        .format = RF_CHAT_NEMOCHONK,
        .think = find(t, "[THINK]"),
        .think_end = find(t, "[/THINK]"),
        .call = find(t, "[TOOL_CALLS]"),
        .args = find(t, "[ARGS]"),
        .turn_ends = {find(t, "</s>"), find(t, "[INST]"), find(t, "[TOOL_RESULTS]")}};
    return sp->think >= 0 && sp->think_end >= 0 && sp->call >= 0 && sp->args >= 0 &&
           sp->turn_ends[0] >= 0 && sp->turn_ends[1] >= 0 && sp->turn_ends[2] >= 0;
}

static bool fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.tier_top != 0 || e->o.tier_tail) {
        return fail(error, error_size, "NemoChonk runs without tiers");
    }
    struct nemochonk *n = calloc(1, sizeof *n);
    if (n == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    e->impl = n;
    if (!rf_nemochonk_load(e->o.model, &n->m, error, error_size)) {
        return false;
    }
    if (e->o.draft != nullptr && !rf_nemochonk_load_drafter(n->m, e->o.draft, error, error_size)) {
        return false;
    }
    e->gguf = &n->m->gguf;
    e->vocab = RF_NEMOCHONK_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    const bool drafter = n->m->mtp != nullptr;
    const struct rf_nemochonk_forward_options fo = {.max_context = e->o.context,
                                                    .max_tokens = PREFILL_TOKENS,
                                                    .llama_rounding = e->o.llama_rounding,
                                                    .rewind = drafter,
                                                    .drafter = drafter,
                                                    .draft_vocab = RF_NEMOCHONK_SPEC_VOCAB,
                                                    .draft_context = RF_NEMOCHONK_SPEC_CONTEXT,
                                                    .sequences = e->o.sequences};
    if (!rf_nemochonk_forward_create(n->m, &fo, &n->f)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->eos = e->specials.turn_ends[0]; /* </s> */
    e->drafter = drafter;
    e->sample_rows = drafter ? RF_SPEC_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_nemochonk_forward_sequences(n->f);
    e->reply_header = find(&e->tokenizer, "[/INST]");
    if (e->reply_header < 0) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    return true;
}

static void close_model(void *impl)
{
    struct nemochonk *n = impl;
    if (n != nullptr) {
        rf_nemochonk_forward_free(n->f);
        rf_nemochonk_free(n->m);
        free(n);
    }
}

static uint32_t position(const void *impl)
{
    return rf_nemochonk_forward_position(of(impl)->f);
}

static bool reset(void *impl)
{
    return rf_nemochonk_forward_reset(of(impl)->f);
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    return rf_nemochonk_forward_prompt(of(impl)->f, tokens, n, logits, argmax);
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    return rf_nemochonk_forward_token(of(impl)->f, token, logits, argmax);
}

static bool spec(void *impl, struct rf_spec_model *m)
{
    return rf_nemochonk_spec_model(of(impl)->f, m);
}

static bool use(void *impl, uint32_t i)
{
    return rf_nemochonk_forward_use(of(impl)->f, i);
}

static_assert((unsigned)RF_SNAPSHOT_HEAD < (unsigned)RF_NEMOCHONK_SNAPSHOTS,
              "a NemoChonk sequence keeps each kind");

static bool save(void *impl, enum rf_engine_snapshot which)
{
    return rf_nemochonk_forward_save(of(impl)->f, (uint32_t)which);
}

static bool restore(void *impl, enum rf_engine_snapshot which)
{
    return rf_nemochonk_forward_restore(of(impl)->f, (uint32_t)which);
}

static uint32_t saved(const void *impl, enum rf_engine_snapshot which)
{
    return rf_nemochonk_forward_saved(of(impl)->f, (uint32_t)which);
}

static bool clone(void *impl, uint32_t from)
{
    return rf_nemochonk_forward_clone(of(impl)->f, from);
}

/* the command line's limit (rf_engine.h) */
static_assert((uint32_t)RF_NEMOCHONK_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

const struct rf_engine_model rf_engine_nemochonk = {
    .architecture = "nemochonk",
    .n_draft = RF_NEMOCHONK_SPEC_N_DRAFT,
    .p_min = RF_NEMOCHONK_SPEC_P_MIN,
    .n_draft_max = RF_NEMOCHONK_DRAFT_MAX,
    .open = open_model,
    .close = close_model,
    .position = position,
    .reset = reset,
    .prefill = prefill,
    .step = step,
    .spec = spec,
    .use = use,
    .save = save,
    .restore = restore,
    .saved = saved,
    .clone = clone,
};

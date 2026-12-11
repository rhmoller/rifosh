// cppcheck-suppress-file constParameterCallback
// (the calls take the family's state as the engine's void *impl; cppcheck would have those that
// only use its handles take a const one, though they change what the handles point to)
/*
 * Qwen4 behind the engine (rf_engine_model.h): rf_qwen4_forward, with the drafter if one is
 * given (MTP or DFlash2, by its file), its sequences (o.sequences) and snapshots.
 */
#include "rf_engine_qwen4.h"

#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_chat.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_spec.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qwen4 {
    struct rf_qwen4_model *m;
    struct rf_qwen4_forward *f;
};

/* The family's state, the engine's impl: its handles (pointers) are used, never replaced. */
static const struct qwen4 *of(const void *impl)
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
        .format = RF_CHAT_QWEN4,
        .think = find(t, "<think>"),
        .think_end = find(t, "</think>"),
        .call = find(t, "<tool_call>"),
        .call_end = find(t, "</tool_call>"),
        .turn_ends = {find(t, "<|im_end|>"), find(t, "<|endoftext|>"), find(t, "<|im_start|>")}};
    return sp->think >= 0 && sp->think_end >= 0 && sp->call >= 0 && sp->call_end >= 0 &&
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
        return fail(error, error_size, "Qwen4 runs without tiers");
    }
    struct qwen4 *q = calloc(1, sizeof *q);
    if (q == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    e->impl = q;
    if (!rf_qwen4_load(e->o.model, &q->m, error, error_size)) {
        return false;
    }
    if (e->o.draft != nullptr && !rf_qwen4_load_drafter(q->m, e->o.draft, error, error_size)) {
        return false;
    }
    if (q->m->dflash != nullptr) { /* its own defaults in place of the MTP drafter's */
        e->o.n_draft = e->o.n_draft == 0 ? RF_QWEN4_SPEC_DFLASH_N_DRAFT : e->o.n_draft;
        e->o.p_min = e->o.p_min < 0.0f ? RF_QWEN4_SPEC_DFLASH_P_MIN : e->o.p_min;
    }
    e->gguf = &q->m->gguf;
    e->vocab = RF_QWEN4_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    const bool drafter = q->m->mtp != nullptr || q->m->dflash != nullptr;
    const struct rf_qwen4_forward_options fo = {.max_context = e->o.context,
                                                .llama_rounding = e->o.llama_rounding,
                                                .drafter = drafter,
                                                .rewind = drafter,
                                                .snapshot = true,
                                                .sequences = e->o.sequences};
    if (!rf_qwen4_forward_create(q->m, &fo, &q->f)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->eos = e->specials.turn_ends[0]; /* <|im_end|> */
    e->drafter = drafter;
    e->sample_rows = drafter ? RF_SPEC_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_qwen4_forward_sequences(q->f);
    e->reply_header = e->specials.turn_ends[2]; /* <|im_start|> */
    return true;
}

static void close_model(void *impl)
{
    struct qwen4 *q = impl;
    if (q != nullptr) {
        rf_qwen4_forward_free(q->f);
        rf_qwen4_free(q->m);
        free(q);
    }
}

static uint32_t position(const void *impl)
{
    return rf_qwen4_forward_position(of(impl)->f);
}

static bool reset(void *impl)
{
    return rf_qwen4_forward_reset(of(impl)->f);
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    return rf_qwen4_forward_prompt(of(impl)->f, tokens, n, logits, argmax);
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    return rf_qwen4_forward_batch(of(impl)->f, &token, 1, logits, argmax);
}

static bool speculate(void *impl, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      uint32_t n_draft, float p_min, const struct rf_spec_sampler *sampler,
                      rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    struct rf_qwen4_forward *f = of(impl)->f;
    return sampler == nullptr ? rf_qwen4_spec_generate(f, prompt, n_prompt, steps, n_draft, p_min,
                                                       emit, ctx, stats)
                              : rf_qwen4_spec_sample(f, prompt, n_prompt, steps, n_draft, p_min,
                                                     sampler, emit, ctx, stats);
}

static bool use(void *impl, uint32_t i)
{
    return rf_qwen4_forward_use(of(impl)->f, i);
}

static_assert((unsigned)RF_SNAPSHOT_HEAD < (unsigned)RF_QWEN4_SNAPSHOTS,
              "a Qwen4 sequence keeps each kind");

static bool save(void *impl, enum rf_engine_snapshot which)
{
    return rf_qwen4_forward_save(of(impl)->f, (uint32_t)which);
}

static bool restore(void *impl, enum rf_engine_snapshot which)
{
    return rf_qwen4_forward_restore(of(impl)->f, (uint32_t)which);
}

static uint32_t saved(const void *impl, enum rf_engine_snapshot which)
{
    return rf_qwen4_forward_saved(of(impl)->f, (uint32_t)which);
}

static bool clone(void *impl, uint32_t from)
{
    return rf_qwen4_forward_clone(of(impl)->f, from);
}

/* the command line's limit (rf_engine.h) */
static_assert((uint32_t)RF_QWEN4_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

const struct rf_engine_model rf_engine_qwen4 = {
    .architecture = "qwen4exp",
    .n_draft = RF_QWEN4_SPEC_N_DRAFT,
    .p_min = RF_QWEN4_SPEC_P_MIN,
    .n_draft_max = RF_QWEN4_DRAFT_MAX,
    .open = open_model,
    .close = close_model,
    .position = position,
    .reset = reset,
    .prefill = prefill,
    .step = step,
    .speculate = speculate,
    .use = use,
    .save = save,
    .restore = restore,
    .saved = saved,
    .clone = clone,
};

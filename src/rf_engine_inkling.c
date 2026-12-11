// cppcheck-suppress-file constParameterCallback
// (the calls take the family's state as the engine's void *impl; cppcheck would have those that
// only use its handles take a const one, though they change what the handles point to)
/*
 * Inkling-2 behind the engine (rf_engine_model.h): rf_inkling_forward, with the DSpark drafter
 * (rf_inkling_draft) if one is given. One sequence, no snapshots.
 */
#include "rf_engine_inkling.h"

#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_chat.h"
#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_spec.h"
#include "rf_quant.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct inkling {
    struct rf_inkling_model *m;
    struct rf_inkling_forward *f;
    struct rf_inkling_draft_model *dm; /* the drafter, if given */
    struct rf_inkling_draft *d;
};

/* The family's state, the engine's impl: its handles (pointers) are used, never replaced. */
static const struct inkling *of(const void *impl)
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
    *sp = (struct rf_chat_specials){.format = RF_CHAT_INKLING,
                                    .header = find(t, "<|message_model|>"),
                                    .thinking = find(t, "<|content_thinking|>"),
                                    .text = find(t, "<|content_text|>"),
                                    .tool = find(t, "<|content_invoke_tool_json|>"),
                                    .end = find(t, "<|end_message|>"),
                                    .eos = find(t, "<|content_model_end_sampling|>"),
                                    .others = {find(t, "<|message_user|>"),
                                               find(t, "<|message_system|>"),
                                               find(t, "<|message_tool|>")}};
    return sp->header >= 0 && sp->thinking >= 0 && sp->text >= 0 && sp->tool >= 0 && sp->end >= 0 &&
           sp->eos >= 0;
}

static bool fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    struct inkling *k = calloc(1, sizeof *k);
    if (k == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    e->impl = k;
    if (!rf_inkling_model_load(e->o.model, &k->m, error, error_size)) {
        return false;
    }
    e->gguf = &k->m->gguf;
    e->vocab = RF_INKLING_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
    }
    if (e->o.draft != nullptr &&
        !rf_inkling_draft_model_load(e->o.draft, &k->dm, error, error_size)) {
        return false;
    }
    const struct rf_inkling_forward_options fo = {.max_context = e->o.context,
                                                  .llama_rounding = e->o.llama_rounding,
                                                  .tier_top = e->o.tier_top,
                                                  .tier_tail = e->o.tier_tail,
                                                  .features = k->dm != nullptr,
                                                  .feature_visits = {5, 23, 41, RF_INKLING_VISITS}};
    if (!rf_inkling_forward_create(k->m, &fo, &k->f)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    if (k->dm != nullptr && k->m->output.type != RF_Q6_K) {
        return fail(error, error_size, "the drafter reads the model's output.weight as q6_K");
    }
    if (k->dm != nullptr && !rf_inkling_draft_create(k->dm, k->m, e->o.context, &k->d)) {
        return fail(error, error_size, "cannot set up the drafter");
    }
    e->eos = e->specials.eos;
    e->drafter = k->d != nullptr;
    e->sample_rows = e->drafter ? RF_SPEC_BATCH_MAX : 0;
    e->reply_header = e->specials.header;
    e->sequences = 1;
    return true;
}

static void close_model(void *impl)
{
    struct inkling *k = impl;
    if (k != nullptr) {
        rf_inkling_draft_free(k->d);
        rf_inkling_forward_free(k->f);
        rf_inkling_draft_model_free(k->dm);
        rf_inkling_model_free(k->m);
        free(k);
    }
}

static uint32_t position(const void *impl)
{
    return rf_inkling_forward_position(of(impl)->f);
}

static bool draft_in_step(const void *impl)
{
    const struct inkling *k = of(impl);
    return k->d == nullptr || rf_inkling_draft_position(k->d) == rf_inkling_forward_position(k->f);
}

/* The drafter too: its caches are of the tokens that go, and it is in step with the pass
 * again only once it has been given what the pass takes next (draft_in_step). */
static bool reset(void *impl)
{
    const struct inkling *k = of(impl);
    if (k->d != nullptr) {
        rf_inkling_draft_reset(k->d);
    }
    return rf_inkling_forward_reset(k->f);
}

/* In passes of up to RF_INKLING_PREFILL_MAX tokens. */
static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    for (uint32_t at = 0; at < n;) {
        const uint32_t k = n - at < RF_INKLING_PREFILL_MAX ? n - at : RF_INKLING_PREFILL_MAX;
        const bool last = at + k == n;
        if (!rf_inkling_forward_prefill(of(impl)->f, tokens + at, k, last ? logits : nullptr,
                                        last ? argmax : nullptr)) {
            return false;
        }
        at += k;
    }
    return true;
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    return rf_inkling_forward_batch(of(impl)->f, &token, 1, logits, argmax);
}

static bool speculate(void *impl, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      uint32_t n_draft, float p_min, const struct rf_spec_sampler *sampler,
                      rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    const struct inkling *k = of(impl);
    return sampler == nullptr ? rf_inkling_spec_generate(k->f, k->d, prompt, n_prompt, steps,
                                                         n_draft, p_min, emit, ctx, stats)
                              : rf_inkling_spec_sample(k->f, k->d, prompt, n_prompt, steps, n_draft,
                                                       p_min, sampler, emit, ctx, stats);
}

/* the command line's limits (rf_engine.h) are this family's */
static_assert((uint32_t)RF_ENGINE_CONTEXT_MAX == (uint32_t)RF_INKLING_ATTENTION_MAX_KEYS);
static_assert((uint32_t)RF_ENGINE_DRAFT_MAX == (uint32_t)RF_INKLING_DRAFT_BLOCK - 1);

const struct rf_engine_model rf_engine_inkling = {
    .architecture = "inkling2_loop",
    .n_draft = RF_INKLING_SPEC_N_DRAFT,
    .p_min = RF_INKLING_SPEC_P_MIN,
    .n_draft_max = RF_INKLING_DRAFT_BLOCK - 1,
    .open = open_model,
    .close = close_model,
    .position = position,
    .reset = reset,
    .prefill = prefill,
    .step = step,
    .speculate = speculate,
    .draft_in_step = draft_in_step,
};

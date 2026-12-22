// cppcheck-suppress-file constParameterCallback
// (the calls take the family's state as the engine's void *impl; cppcheck would have those that
// only use its handles take a const one, though they change what the handles point to)
/*
 * Inkling-2 behind the engine (rf_engine_model.h): rf_inkling_forward, with the DSpark drafter
 * (rf_inkling_draft) if one is given, a drafter a sequence. Every call that runs the model
 * gives the drafter its features too, so that it is always where the model is.
 */
#include "rf_engine_inkling.h"

#include "rf_engine.h"
#include "rf_engine_model.h"

#include "rf_chat.h"
#include "rf_image.h"
#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_spec.h"
#include "rf_inkling_vision.h"
#include "rf_kvcache.h"
#include "rf_ops.h"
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
    struct rf_inkling_draft_model *dm; /* the drafter, if given */
    struct rf_inkling_vision *v;       /* the vision encoder, if given */
    struct rf_inkling_draft **drafts;  /* one a sequence, with dm */
    uint32_t n_drafts;
    bool lookup_only; /* --draft lookup: suffix-lookup drafting without a neural drafter */
    struct rf_inkling_spec live; /* the model, and the current sequence's drafter */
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
    k->lookup_only = e->o.draft != nullptr && strcmp(e->o.draft, "lookup") == 0;
    if (e->o.draft != nullptr && !k->lookup_only &&
        !rf_inkling_draft_model_load(e->o.draft, &k->dm, error, error_size)) {
        return false;
    }
    if (e->o.mmproj != nullptr &&
        !rf_inkling_vision_load(e->o.mmproj, e->o.image_max_tokens, &k->v, error, error_size)) {
        return false;
    }
    const struct rf_inkling_forward_options fo = {.max_context = e->o.context,
                                                  .llama_rounding = e->o.llama_rounding,
                                                  .tier_top = e->o.tier_top,
                                                  .tier_tail = e->o.tier_tail,
                                                  .features = k->dm != nullptr,
                                                  .feature_visits = {5, 23, 41, RF_INKLING_VISITS},
                                                  .sequences = e->o.sequences,
                                                  .snapshot = true};
    if (!rf_inkling_forward_create(k->m, &fo, &k->live.f)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->sequences = rf_inkling_forward_sequences(k->live.f);
    if (k->dm != nullptr && k->m->output.type != RF_Q6_K) {
        return fail(error, error_size, "the drafter reads the model's output.weight as q6_K");
    }
    if (k->dm != nullptr) {
        k->drafts = (struct rf_inkling_draft **)calloc(e->sequences, sizeof *k->drafts);
        if (k->drafts == nullptr) {
            return fail(error, error_size, "out of memory");
        }
        k->n_drafts = e->sequences;
        for (uint32_t i = 0; i < e->sequences; i++) {
            if (!rf_inkling_draft_create(k->dm, k->m, e->o.context, &k->drafts[i])) {
                return fail(error, error_size, "cannot set up the drafter");
            }
        }
        k->live.d = k->drafts[0];
    }
    e->eos = e->specials.eos;
    e->drafter = k->dm != nullptr || k->lookup_only;
    e->sample_rows = e->drafter ? RF_BATCH_MAX : 0;
    e->reply_header = e->specials.header;
    e->snapshots = true;
    e->vision = k->v != nullptr;
    e->vision_embd = k->v != nullptr ? RF_INKLING_HIDDEN : 0;
    return true;
}

static void close_model(void *impl)
{
    struct inkling *k = impl;
    if (k != nullptr) {
        for (uint32_t i = 0; i < k->n_drafts; i++) {
            rf_inkling_draft_free(k->drafts[i]);
        }
        free((void *)k->drafts);
        rf_inkling_vision_free(k->v);
        rf_inkling_forward_free(k->live.f);
        rf_inkling_draft_model_free(k->dm);
        rf_inkling_model_free(k->m);
        free(k);
    }
}

static uint32_t position(const void *impl)
{
    return rf_inkling_forward_position(of(impl)->live.f);
}

static bool reset(void *impl)
{
    const struct inkling *k = of(impl);
    if (k->live.d != nullptr) {
        rf_inkling_draft_reset(k->live.d);
    }
    return rf_inkling_forward_reset(k->live.f);
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    struct inkling *k = impl;
    return rf_inkling_spec_prompt(&k->live, tokens, n, logits, argmax);
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    const struct inkling *k = of(impl);
    return rf_inkling_forward_batch(k->live.f, &token, 1, logits, argmax) &&
           (k->live.d == nullptr ||
            rf_inkling_draft_inject(k->live.d, rf_inkling_forward_features(k->live.f), 1));
}

static bool spec(void *impl, struct rf_spec_model *m)
{
    struct inkling *k = impl;
    return k->lookup_only ? rf_inkling_lookup_spec_model(&k->live, m)
                          : rf_inkling_spec_model(&k->live, m);
}

static bool use(void *impl, uint32_t i)
{
    struct inkling *k = impl;
    if (!rf_inkling_forward_use(k->live.f, i)) {
        return false;
    }
    k->live.d = k->drafts != nullptr ? k->drafts[i] : nullptr;
    return true;
}

static_assert((unsigned)RF_ENGINE_SNAPSHOTS <= (unsigned)RF_INKLING_SNAPSHOTS &&
                  RF_INKLING_SNAPSHOTS + 0 == RF_INKLING_DRAFT_SNAPSHOTS + 0,
              "an Inkling sequence and its drafter keep each kind");

static bool save(void *impl, enum rf_engine_snapshot which)
{
    const struct inkling *k = of(impl);
    return rf_inkling_forward_save(k->live.f, (uint32_t)which) &&
           (k->live.d == nullptr || rf_inkling_draft_save(k->live.d, (uint32_t)which));
}

static bool restore(void *impl, enum rf_engine_snapshot which)
{
    const struct inkling *k = of(impl);
    return rf_inkling_forward_restore(k->live.f, (uint32_t)which) &&
           (k->live.d == nullptr || rf_inkling_draft_restore(k->live.d, (uint32_t)which));
}

static uint32_t saved(const void *impl, enum rf_engine_snapshot which)
{
    return rf_inkling_forward_saved(of(impl)->live.f, (uint32_t)which);
}

static bool clone(void *impl, uint32_t from)
{
    const struct inkling *k = of(impl);
    return rf_inkling_forward_clone(k->live.f, from) &&
           (k->live.d == nullptr || k->live.d == k->drafts[from] ||
            rf_inkling_draft_copy(k->live.d, k->drafts[from]));
}

static bool save_state(void *impl, struct rf_kvcache_io *io)
{
    const struct inkling *k = of(impl);
    const uint8_t has_draft = k->live.d != nullptr ? 1u : 0u;
    return rf_kvcache_write(io, &has_draft, sizeof has_draft) &&
           rf_inkling_forward_save_state(k->live.f, io) &&
           (k->live.d == nullptr || rf_inkling_draft_save_state(k->live.d, io));
}

static bool load_state(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    const struct inkling *k = of(impl);
    uint8_t has_draft = 0;
    uint32_t fwd_pos = 0;
    if (!rf_kvcache_read(io, &has_draft, sizeof has_draft) ||
        has_draft != (k->live.d != nullptr ? 1u : 0u) ||
        !rf_inkling_forward_load_state(k->live.f, io, &fwd_pos)) {
        return false;
    }
    if (k->live.d != nullptr) {
        uint32_t draft_pos = 0;
        if (!rf_inkling_draft_load_state(k->live.d, io, &draft_pos) || draft_pos != fwd_pos) {
            (void)rf_inkling_forward_reset(k->live.f);
            rf_inkling_draft_reset(k->live.d);
            return false;
        }
    }
    *pos_out = fwd_pos;
    return true;
}

static bool encode_image(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct inkling *k = of(impl);
    if (k->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    if (!rf_inkling_vision_encode(k->v, img, progress, ctx, nullptr, nullptr, &out->embd,
                                  &out->n_tokens, &did_cancel)) {
        return false;
    }
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = RF_INKLING_HIDDEN;
    out->n_pos = out->n_tokens;
    return true;
}

static bool prefill_chunks(void *impl, const struct rf_prefill_chunk *chunks, size_t n_chunks,
                           float *logits, int32_t *argmax)
{
    struct inkling *k = impl;
    for (size_t i = 0; i < n_chunks; i++) {
        const bool last = i + 1 == n_chunks;
        float *lo = last ? logits : nullptr;
        int32_t *am = last ? argmax : nullptr;
        const bool ok =
            chunks[i].embd != nullptr
                ? rf_inkling_spec_embd(&k->live, chunks[i].embd, chunks[i].n, lo, am)
                : rf_inkling_spec_prompt(&k->live, chunks[i].tokens, chunks[i].n, lo, am);
        if (!ok) {
            return false;
        }
    }
    return true;
}

/* the command line's limits (rf_engine.h) fit this family's */
static_assert((uint32_t)RF_ENGINE_CONTEXT_MAX == (uint32_t)RF_INKLING_ATTENTION_MAX_KEYS);
static_assert((uint32_t)RF_INKLING_DRAFT_BLOCK - 1 <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const inkling_efforts[] = {"none", "minimal", "low",  "medium",
                                              "high", "max",     nullptr};

const struct rf_engine_model rf_engine_inkling = {
    .architecture = "inkling2_loop",
    .n_draft = RF_INKLING_SPEC_N_DRAFT,
    .p_min = RF_INKLING_SPEC_P_MIN,
    .n_draft_max = RF_INKLING_DRAFT_BLOCK - 1,
    .reasoning = {.supported_efforts = inkling_efforts,
                  .default_effort = "high",
                  .default_enabled = true,
                  .mandatory = false},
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
    .encode_image = encode_image,
    .prefill_chunks = prefill_chunks,
    .save_state = save_state,
    .load_state = load_state,
};

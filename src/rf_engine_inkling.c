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
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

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

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    struct inkling *k = calloc(1, sizeof *k);
    if (k == nullptr) {
        return rf_engine_fail(error, error_size, "out of memory");
    }
    e->impl = k;
    if (!rf_inkling_model_load(e->o.model, &k->m, error, error_size)) {
        return false;
    }
    e->gguf = k->m->is_exl3 ? nullptr : &k->m->gguf;
    e->vocab = RF_INKLING_VOCAB;
    const bool tok_ok =
        k->m->is_exl3
            ? rf_tokenizer_load_hf(e->o.model, RF_PRE_GPT4O, &e->tokenizer, error, error_size)
            : rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size);
    if (!tok_ok) {
        return false;
    }
    if (!rf_chat_specials_load(RF_CHAT_INKLING, &e->tokenizer, &e->specials, &e->eos,
                               &e->reply_header)) {
        return rf_engine_fail(error, error_size, "the model's chat tokens are missing");
    }
    k->lookup_only = rf_engine_is_lookup(e->o.draft);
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
                                                  .snapshot = true,
                                                  .batch_invariant =
                                                      k->dm != nullptr || k->lookup_only};
    if (!rf_inkling_forward_create(k->m, &fo, &k->live.f)) {
        return rf_engine_fail(error, error_size, "cannot set up the forward pass");
    }
    e->sequences = rf_inkling_forward_sequences(k->live.f);
    if (k->dm != nullptr && !k->m->is_exl3 && k->m->output.type != RF_Q6_K) {
        return rf_engine_fail(error, error_size,
                              "the drafter reads the model's output.weight as q6_K");
    }
    if (k->dm != nullptr) {
        k->drafts = (struct rf_inkling_draft **)calloc(e->sequences, sizeof *k->drafts);
        if (k->drafts == nullptr) {
            return rf_engine_fail(error, error_size, "out of memory");
        }
        k->n_drafts = e->sequences;
        for (uint32_t i = 0; i < e->sequences; i++) {
            if (!rf_inkling_draft_create(k->dm, k->m, e->o.context, &k->drafts[i])) {
                return rf_engine_fail(error, error_size, "cannot set up the drafter");
            }
        }
        k->live.d = k->drafts[0];
    }
    e->drafter = k->dm != nullptr || k->lookup_only;
    e->sample_rows = e->drafter ? RF_BATCH_MAX : 0;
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

/* Injects any deferred features left by an earlier step_batch on the current sequence. */
static bool flush_pending_draft(const struct inkling *k)
{
    if (k->live.d == nullptr) {
        return true;
    }
    const uint32_t fpos = rf_inkling_forward_position(k->live.f);
    const uint32_t dpos = rf_inkling_draft_position(k->live.d);
    if (dpos < fpos) {
        const uint32_t pending = fpos - dpos;
        if (pending > RF_BATCH_MAX ||
            !rf_inkling_draft_inject(k->live.d, rf_inkling_forward_features(k->live.f), pending)) {
            return false;
        }
    }
    return true;
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    struct inkling *k = impl;
    return flush_pending_draft(k) && rf_inkling_spec_prompt(&k->live, tokens, n, logits, argmax);
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    const struct inkling *k = of(impl);
    return flush_pending_draft(k) &&
           rf_inkling_forward_batch(k->live.f, &token, 1, logits, argmax) &&
           (k->live.d == nullptr ||
            rf_inkling_draft_inject(k->live.d, rf_inkling_forward_features(k->live.f), 1));
}

static bool step_batch(void *impl, const struct rf_batch_slot *slots, uint32_t n_slots)
{
    struct inkling *k = impl;
    if (n_slots == 0 || n_slots > RF_BATCH_MAX) {
        return false;
    }
    uint32_t prev_seq = 0;
    struct rf_inkling_draft *const prev_d = k->live.d;
    if (k->drafts != nullptr) {
        for (uint32_t i = 0; i < k->n_drafts; i++) {
            if (k->drafts[i] == prev_d) {
                prev_seq = i;
                break;
            }
        }
    }
    struct rf_inkling_batch_slot is[RF_BATCH_MAX];
    for (uint32_t i = 0; i < n_slots; i++) {
        if (k->drafts != nullptr) {
            if (slots[i].seq >= k->n_drafts || !rf_inkling_forward_use(k->live.f, slots[i].seq)) {
                (void)rf_inkling_forward_use(k->live.f, prev_seq);
                k->live.d = prev_d;
                return false;
            }
            k->live.d = k->drafts[slots[i].seq];
            const bool ok = flush_pending_draft(k);
            if (!ok) {
                (void)rf_inkling_forward_use(k->live.f, prev_seq);
                k->live.d = prev_d;
                return false;
            }
        }
        is[i] = (struct rf_inkling_batch_slot){.seq = slots[i].seq,
                                               .tokens = slots[i].tokens,
                                               .n = slots[i].n,
                                               .logits = slots[i].logits,
                                               .argmax = slots[i].argmax};
    }
    if (k->drafts != nullptr) {
        (void)rf_inkling_forward_use(k->live.f, prev_seq);
        k->live.d = prev_d;
    }
    return rf_inkling_forward_step_batch(k->live.f, is, n_slots);
}

static bool spec(void *impl, struct rf_spec_model *m)
{
    struct inkling *k = impl;
    if (!flush_pending_draft(k)) {
        return false;
    }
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
    return flush_pending_draft(k) && rf_inkling_forward_save(k->live.f, (uint32_t)which) &&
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
    struct inkling *k = impl;
    if (k->drafts != nullptr && from < k->n_drafts) {
        struct rf_inkling_draft *prev_d = k->live.d;
        uint32_t prev_seq = 0;
        for (uint32_t i = 0; i < k->n_drafts; i++) {
            if (k->drafts[i] == prev_d) {
                prev_seq = i;
                break;
            }
        }
        if (prev_seq != from) {
            if (!rf_inkling_forward_use(k->live.f, from)) {
                return false;
            }
            k->live.d = k->drafts[from];
            const bool flushed = flush_pending_draft(k);
            (void)rf_inkling_forward_use(k->live.f, prev_seq);
            k->live.d = prev_d;
            if (!flushed) {
                return false;
            }
        } else if (!flush_pending_draft(k)) {
            return false;
        }
    }
    return rf_inkling_forward_clone(k->live.f, from) &&
           (k->live.d == nullptr || k->drafts == nullptr || k->live.d == k->drafts[from] ||
            rf_inkling_draft_copy(k->live.d, k->drafts[from]));
}

static bool save_state(void *impl, struct rf_kvcache_io *io)
{
    const struct inkling *k = of(impl);
    const uint8_t has_draft = k->live.d != nullptr ? 1u : 0u;
    return flush_pending_draft(k) && rf_kvcache_write(io, &has_draft, sizeof has_draft) &&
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
    return rf_engine_vision_done(out, RF_INKLING_HIDDEN, 0, 0, did_cancel, cancelled);
}

static bool prefill_embd(void *impl, const struct rf_prefill_chunk *chunk, float *logits,
                         int32_t *argmax)
{
    struct inkling *k = impl;
    return flush_pending_draft(k) &&
           rf_inkling_spec_embd(&k->live, chunk->embd, chunk->n, logits, argmax);
}

static void set_screen_margin(void *impl, float margin)
{
    rf_inkling_forward_set_screen_margin(of(impl)->live.f, margin);
}

static void set_sparse_logits(void *impl, struct rf_sparse_logits *out)
{
    rf_inkling_forward_set_sparse_logits(of(impl)->live.f, out);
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
    .batch_max = RF_BATCH_MAX,
    .cheap_verify = false,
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
    .step_batch = step_batch,
    .spec = spec,
    .use = use,
    .save = save,
    .restore = restore,
    .saved = saved,
    .clone = clone,
    .encode_image = encode_image,
    .prefill_embd = prefill_embd,
    .save_state = save_state,
    .load_state = load_state,
    .set_screen_margin = set_screen_margin,
    .set_sparse_logits = set_sparse_logits,
};

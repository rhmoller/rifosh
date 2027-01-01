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
#include "rf_image.h"
#include "rf_nemochonk.h"
#include "rf_nemochonk_forward.h"
#include "rf_nemochonk_ops.h"
#include "rf_nemochonk_spec.h"
#include "rf_nemochonk_vision.h"
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    /* 4096 tokens fits in one rf_moe_sort chunk (40960 <= RF_MOE_SORT_MAX_PICKS) and gives
     * 80 tokens/expert on 512 experts (cutting 44.6 GiB MoE reads 2.7x vs 1536 tokens). */
    PREFILL_TOKENS = 4096
};

struct nemochonk {
    struct rf_nemochonk_model *m;
    struct rf_nemochonk_forward *f;
    struct rf_nemochonk_vision *v;
    bool lookup_only;
};

/* The family's state, the engine's impl: its handles (pointers) are used, never replaced. */
static const struct nemochonk *of(const void *impl)
{
    return impl;
}

static void apply_drafter_defaults(struct rf_engine *e, const struct nemochonk *n)
{
    if (n->lookup_only && e->o.n_draft == 0) {
        e->o.n_draft = RF_NEMOCHONK_DRAFT_MAX;
    }
    if (n->m->dflash != nullptr) {
        if (e->o.n_draft == 0) {
            e->o.n_draft = RF_NEMOCHONK_SPEC_DFLASH_N_DRAFT;
        }
        if (e->o.p_min < 0.0f) {
            e->o.p_min = RF_NEMOCHONK_SPEC_DFLASH_P_MIN;
        }
    }
}

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.tier_top != 0 || e->o.tier_tail) {
        return rf_engine_fail(error, error_size, "NemoChonk runs without tiers");
    }
    struct nemochonk *n = calloc(1, sizeof *n);
    if (n == nullptr) {
        return rf_engine_fail(error, error_size, "out of memory");
    }
    e->impl = n;
    if (!rf_nemochonk_load(e->o.model, &n->m, error, error_size)) {
        return false;
    }
    n->lookup_only = rf_engine_is_lookup(e->o.draft);
    if (e->o.draft != nullptr && !n->lookup_only &&
        !rf_nemochonk_load_drafter(n->m, e->o.draft, error, error_size)) {
        return false;
    }
    apply_drafter_defaults(e, n);
    if (e->o.mmproj != nullptr &&
        !rf_nemochonk_vision_load(e->o.mmproj, e->o.image_max_tokens, &n->v, error, error_size)) {
        return false;
    }
    e->gguf = &n->m->gguf;
    e->vocab = RF_NEMOCHONK_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!rf_chat_specials_load(RF_CHAT_NEMOCHONK, &e->tokenizer, &e->specials, &e->eos,
                               &e->reply_header)) {
        return rf_engine_fail(error, error_size, "the model's chat tokens are missing");
    }
    const bool drafter = n->m->mtp != nullptr || n->m->dflash != nullptr;
    const bool full_draft_vocab = drafter && n->m->has_sign_head;
    const struct rf_nemochonk_forward_options fo = {
        .max_context = e->o.context,
        .max_tokens = PREFILL_TOKENS,
        .llama_rounding = e->o.llama_rounding,
        .rewind = drafter || n->lookup_only,
        .drafter = drafter,
        .draft_vocab = full_draft_vocab ? RF_NEMOCHONK_VOCAB : RF_NEMOCHONK_SPEC_VOCAB,
        .draft_context = full_draft_vocab ? 0 : RF_NEMOCHONK_SPEC_CONTEXT,
        .draft_shortlist = full_draft_vocab,
        .up_screen = n->m->has_up_screen,
        .gdp_q3 = n->m->has_gdp_q3,
        .sequences = e->o.sequences};
    if (!rf_nemochonk_forward_create(n->m, &fo, &n->f)) {
        return rf_engine_fail(error, error_size, "cannot set up the forward pass");
    }
    e->drafter = drafter || n->lookup_only;
    e->sample_rows = e->drafter ? RF_NEMOCHONK_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_nemochonk_forward_sequences(n->f);
    e->vision = n->v != nullptr;
    e->vision_embd = n->v != nullptr ? RF_NEMOCHONK_HIDDEN : 0;
    return true;
}

static void close_model(void *impl)
{
    struct nemochonk *n = impl;
    if (n != nullptr) {
        rf_nemochonk_vision_free(n->v);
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

static bool step_batch(void *impl, const struct rf_batch_slot *slots, uint32_t n_slots)
{
    if (n_slots == 0 || n_slots > RF_NEMOCHONK_BATCH_MAX) {
        return false;
    }
    struct rf_nemochonk_batch_slot ns[RF_NEMOCHONK_BATCH_MAX];
    for (uint32_t i = 0; i < n_slots; i++) {
        ns[i] = (struct rf_nemochonk_batch_slot){.seq = slots[i].seq,
                                                 .tokens = slots[i].tokens,
                                                 .n = slots[i].n,
                                                 .logits = slots[i].logits,
                                                 .argmax = slots[i].argmax};
    }
    return rf_nemochonk_forward_step_batch(of(impl)->f, ns, n_slots);
}

static bool spec(void *impl, struct rf_spec_model *m)
{
    const struct nemochonk *n = of(impl);
    return n->lookup_only ? rf_nemochonk_lookup_spec_model(n->f, m)
                          : rf_nemochonk_spec_model(n->f, m);
}

static bool use(void *impl, uint32_t i)
{
    return rf_nemochonk_forward_use(of(impl)->f, i);
}

static_assert((unsigned)RF_ENGINE_SNAPSHOTS <= (unsigned)RF_NEMOCHONK_SNAPSHOTS,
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

static bool save_state(void *impl, struct rf_kvcache_io *io)
{
    return rf_nemochonk_forward_save_state(of(impl)->f, io);
}

static bool load_state(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    return rf_nemochonk_forward_load_state(of(impl)->f, io, pos_out);
}

static void set_screen_margin(void *impl, float margin)
{
    rf_nemochonk_forward_set_screen_margin(of(impl)->f, margin);
}

static void set_sparse_logits(void *impl, struct rf_sparse_logits *out)
{
    rf_nemochonk_forward_set_sparse_logits(of(impl)->f, out);
}

static bool encode_image(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct nemochonk *n = of(impl);
    if (n->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    if (!rf_nemochonk_vision_encode(n->v, img, progress, ctx, nullptr, nullptr, &out->embd,
                                    &out->n_tokens, &did_cancel)) {
        return false;
    }
    return rf_engine_vision_done(out, RF_NEMOCHONK_HIDDEN, 0, 0, did_cancel, cancelled);
}

static bool prefill_embd(void *impl, const struct rf_prefill_chunk *chunk, float *logits,
                         int32_t *argmax)
{
    return rf_nemochonk_forward_embd(of(impl)->f, chunk->embd, chunk->n, logits, argmax);
}

/* the command line's limit (rf_engine.h) */
static_assert((uint32_t)RF_NEMOCHONK_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const nemochonk_efforts[] = {"low", "high", "max", nullptr};

const struct rf_engine_model rf_engine_nemochonk = {
    .architecture = "nemochonk",
    .n_draft = RF_NEMOCHONK_SPEC_N_DRAFT,
    .p_min = RF_NEMOCHONK_SPEC_P_MIN,
    .n_draft_max = RF_NEMOCHONK_DRAFT_MAX,
    .batch_max = RF_NEMOCHONK_BATCH_MAX,
    .cheap_verify = false,
    .default_min_p = 0.005f, /* Mistral's recommended min_p (omitted in published GGUFs) */
    .prefill_step = PREFILL_TOKENS,
    .reasoning = {.supported_efforts = nemochonk_efforts,
                  .default_effort = "high",
                  .default_enabled = true,
                  .mandatory = true},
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

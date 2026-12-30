// cppcheck-suppress-file constParameterCallback
/*
 * Muse Glimmer 1.5 30B behind the engine (rf_engine_model.h): rf_muse_forward, grow-on-demand
 * Global KV + fixed SWA rings, snapshots, DFlash-2 or lookup speculative decoding, and ATEM chat.
 */
#include "rf_engine_muse.h"

#include "rf_chat.h"
#include "rf_engine.h"
#include "rf_engine_model.h"
#include "rf_image.h"
#include "rf_muse.h"
#include "rf_muse_forward.h"
#include "rf_muse_spec.h"
#include "rf_muse_vision.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

struct muse {
    struct rf_muse_model *m;
    struct rf_muse_forward *f;
    struct rf_muse_vision *v;
    bool lookup_only;
};

static const struct muse *of(const void *impl)
{
    return impl;
}

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.tier_top != 0 || e->o.tier_tail) {
        return rf_engine_fail(error, error_size, "Muse Glimmer runs without tiers");
    }
    struct muse *mu = calloc(1, sizeof *mu);
    if (mu == nullptr) {
        return rf_engine_fail(error, error_size, "out of memory");
    }
    e->impl = mu;
    if (!rf_muse_load(e->o.model, &mu->m, error, error_size)) {
        return false;
    }
    mu->lookup_only = rf_engine_is_lookup(e->o.draft);
    if (e->o.draft != nullptr && !mu->lookup_only &&
        !rf_muse_load_dflash(mu->m, e->o.draft, error, error_size)) {
        return false;
    }
    if (e->o.mmproj != nullptr &&
        !rf_muse_vision_load(e->o.mmproj, e->o.image_max_tokens, &mu->v, error, error_size)) {
        return false;
    }
    if (e->o.draft != nullptr && e->o.n_draft == 0) {
        e->o.n_draft = RF_MUSE_SPEC_DFLASH_N_DRAFT;
    }
    e->gguf = mu->m->is_exl3 ? nullptr : &mu->m->gguf;
    e->vocab = RF_MUSE_VOCAB;
    if (mu->m->is_exl3) {
        if (!rf_tokenizer_load_hf(e->o.model, RF_PRE_GPT4O, &e->tokenizer, error, error_size)) {
            return false;
        }
    } else if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!rf_chat_specials_load(RF_CHAT_MUSE, &e->tokenizer, &e->specials, &e->eos,
                               &e->reply_header)) {
        return rf_engine_fail(error, error_size, "the model's chat tokens are missing");
    }
    if (mu->m->is_exl3 && mu->m->eos_token_id >= 0) {
        e->eos = mu->m->eos_token_id;
    }
    const bool drafter = mu->m->dflash != nullptr;
    const struct rf_muse_forward_options fo = {
        .max_context = e->o.context,
        .llama_rounding = e->o.llama_rounding,
        .drafter = drafter,
        .rewind = drafter || mu->lookup_only,
        .snapshot = true,
        .sequences = e->o.sequences,
    };
    if (!rf_muse_forward_create(mu->m, &fo, &mu->f)) {
        return rf_engine_fail(error, error_size, "cannot set up the forward pass");
    }
    e->drafter = drafter || mu->lookup_only;
    e->sample_rows = e->drafter ? RF_MUSE_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_muse_forward_sequences(mu->f);
    e->vision = mu->v != nullptr;
    e->vision_embd = mu->v != nullptr ? RF_MUSE_HIDDEN : 0;
    return true;
}

static void close_model(void *impl)
{
    struct muse *mu = impl;
    if (mu != nullptr) {
        rf_muse_vision_free(mu->v);
        rf_muse_forward_free(mu->f);
        rf_muse_free(mu->m);
        free(mu);
    }
}

static uint32_t position(const void *impl)
{
    return rf_muse_forward_position(of(impl)->f);
}

static bool reset(void *impl)
{
    return rf_muse_forward_reset(of(impl)->f);
}

static bool prefill(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax)
{
    return rf_muse_forward_prompt(of(impl)->f, tokens, n, logits, argmax);
}

static bool step(void *impl, int32_t token, float *logits, int32_t *argmax)
{
    return rf_muse_forward_token(of(impl)->f, token, logits, argmax);
}

static bool step_batch(void *impl, const struct rf_batch_slot *slots, uint32_t n_slots)
{
    if (n_slots == 0 || n_slots > RF_MUSE_BATCH_MAX) {
        return false;
    }
    struct rf_muse_batch_slot ms[RF_MUSE_BATCH_MAX];
    for (uint32_t i = 0; i < n_slots; i++) {
        ms[i] = (struct rf_muse_batch_slot){.seq = slots[i].seq,
                                            .tokens = slots[i].tokens,
                                            .n = slots[i].n,
                                            .logits = slots[i].logits,
                                            .argmax = slots[i].argmax};
    }
    return rf_muse_forward_step_batch(of(impl)->f, ms, n_slots);
}

static bool spec(void *impl, struct rf_spec_model *m)
{
    const struct muse *mu = of(impl);
    return mu->lookup_only ? rf_muse_lookup_spec_model(mu->f, m) : rf_muse_spec_model(mu->f, m);
}

static bool use(void *impl, uint32_t i)
{
    return rf_muse_forward_use(of(impl)->f, i);
}

static_assert((unsigned)RF_ENGINE_SNAPSHOTS <= (unsigned)RF_MUSE_SNAPSHOTS,
              "a Muse sequence keeps each snapshot kind");

static bool save(void *impl, enum rf_engine_snapshot which)
{
    return rf_muse_forward_save(of(impl)->f, (uint32_t)which);
}

static bool restore(void *impl, enum rf_engine_snapshot which)
{
    return rf_muse_forward_restore(of(impl)->f, (uint32_t)which);
}

static uint32_t saved(const void *impl, enum rf_engine_snapshot which)
{
    return rf_muse_forward_saved(of(impl)->f, (uint32_t)which);
}

static bool clone(void *impl, uint32_t from)
{
    return rf_muse_forward_clone(of(impl)->f, from);
}

static bool save_state(void *impl, struct rf_kvcache_io *io)
{
    return rf_muse_forward_save_state(of(impl)->f, io);
}

static bool load_state(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    return rf_muse_forward_load_state(of(impl)->f, io, pos_out);
}

static bool encode_image(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct muse *mu = of(impl);
    if (mu->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    if (!rf_muse_vision_encode(mu->v, img, progress, ctx, nullptr, nullptr, &out->embd,
                               &out->n_tokens, &did_cancel)) {
        return false;
    }
    return rf_engine_vision_done(out, RF_MUSE_HIDDEN, 0, 0, did_cancel, cancelled);
}

static bool encode_video_pair(void *impl, const struct rf_image_rgb *frame0,
                              const struct rf_image_rgb *frame1, rf_encode_progress_fn progress,
                              void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct muse *mu = of(impl);
    if (mu->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    if (!rf_muse_vision_encode_pair(mu->v, frame0, frame1, progress, ctx, nullptr, nullptr,
                                    &out->embd, &out->n_tokens, &did_cancel)) {
        return false;
    }
    return rf_engine_vision_done(out, RF_MUSE_HIDDEN, 0, 0, did_cancel, cancelled);
}

static bool prefill_embd(void *impl, const struct rf_prefill_chunk *chunk, float *logits,
                         int32_t *argmax)
{
    return rf_muse_forward_embd(of(impl)->f, chunk->embd, chunk->n, logits, argmax);
}

static_assert((uint32_t)RF_MUSE_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const muse_efforts[] = {"low", "medium", "high", "xhigh", nullptr};

const struct rf_engine_model rf_engine_muse = {
    .architecture = "muse-glimmer",
    .n_draft = RF_MUSE_SPEC_DFLASH_N_DRAFT,
    .p_min = (float)RF_MUSE_SPEC_DFLASH_P_MIN_PCT / 100.0f,
    .n_draft_max = RF_MUSE_DRAFT_MAX,
    .batch_max = RF_MUSE_BATCH_MAX,
    .cheap_verify = true,
    .prefill_step = RF_MUSE_PREFILL_MAX,
    .reasoning = {.supported_efforts = muse_efforts,
                  .default_effort = "xhigh",
                  .default_enabled = true,
                  .mandatory = true},
    .video_template = RF_VIDEO_MUSE_GLIMMER,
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
    .encode_video_pair = encode_video_pair,
    .prefill_embd = prefill_embd,
    .save_state = save_state,
    .load_state = load_state,
};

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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int32_t find(const struct rf_tokenizer *t, const char *text)
{
    return rf_tokenizer_find(t, text, strlen(text));
}

static bool specials(struct rf_engine *e)
{
    const struct rf_tokenizer *t = &e->tokenizer;
    struct rf_chat_specials *sp = &e->specials;
    const int32_t eos = find(t, "<|end_of_text|>");
    const int32_t eot = find(t, "<|eot|>");
    const int32_t eom = find(t, "<|eom|>");
    const int32_t start = find(t, "<|start|>");
    const int32_t message = find(t, "<|message|>");
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_MUSE,
        .start = start,
        .message = message,
        .eom = eom,
        .eot = eot,
        .turn_ends = {eot, eos, -1},
    };
    return eos >= 0 && eot >= 0 && eom >= 0 && start >= 0 && message >= 0;
}

static bool fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.tier_top != 0 || e->o.tier_tail) {
        return fail(error, error_size, "Muse Glimmer runs without tiers");
    }
    struct muse *mu = calloc(1, sizeof *mu);
    if (mu == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    e->impl = mu;
    if (!rf_muse_load(e->o.model, &mu->m, error, error_size)) {
        return false;
    }
    mu->lookup_only = e->o.draft != nullptr && strcmp(e->o.draft, "lookup") == 0;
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
    e->gguf = &mu->m->gguf;
    e->vocab = RF_MUSE_VOCAB;
    if (!rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size)) {
        return false;
    }
    if (!specials(e)) {
        return fail(error, error_size, "the model's chat tokens are missing");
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
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->eos = e->specials.eot;
    e->drafter = drafter || mu->lookup_only;
    e->sample_rows = e->drafter ? RF_MUSE_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_muse_forward_sequences(mu->f);
    e->vision = mu->v != nullptr;
    e->vision_embd = mu->v != nullptr ? RF_MUSE_HIDDEN : 0;
    e->reply_header = e->specials.start;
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
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = RF_MUSE_HIDDEN;
    out->n_pos = out->n_tokens;
    return true;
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
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = RF_MUSE_HIDDEN;
    out->n_pos = out->n_tokens;
    return true;
}

static bool prefill_chunks(void *impl, const struct rf_prefill_chunk *chunks, size_t n_chunks,
                           float *logits, int32_t *argmax)
{
    const struct muse *mu = of(impl);
    for (size_t i = 0; i < n_chunks; i++) {
        const bool last = i + 1 == n_chunks;
        float *lo = last ? logits : nullptr;
        int32_t *am = last ? argmax : nullptr;
        const bool ok = chunks[i].embd != nullptr
                            ? rf_muse_forward_embd(mu->f, chunks[i].embd, chunks[i].n, lo, am)
                            : rf_muse_forward_prompt(mu->f, chunks[i].tokens, chunks[i].n, lo, am);
        if (!ok) {
            return false;
        }
    }
    return true;
}

static_assert((uint32_t)RF_MUSE_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const muse_efforts[] = {"low", "medium", "high", "xhigh", nullptr};

const struct rf_engine_model rf_engine_muse = {
    .architecture = "muse-glimmer",
    .n_draft = RF_MUSE_SPEC_DFLASH_N_DRAFT,
    .p_min = (float)RF_MUSE_SPEC_DFLASH_P_MIN_PCT / 100.0f,
    .n_draft_max = RF_MUSE_DRAFT_MAX,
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
    .spec = spec,
    .use = use,
    .save = save,
    .restore = restore,
    .saved = saved,
    .clone = clone,
    .encode_image = encode_image,
    .encode_video_pair = encode_video_pair,
    .prefill_chunks = prefill_chunks,
    .save_state = save_state,
    .load_state = load_state,
};

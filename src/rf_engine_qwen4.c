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
#include "rf_image.h"
#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_spec.h"
#include "rf_qwen4_vision.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct qwen4 {
    struct rf_qwen4_model *m;
    struct rf_qwen4_forward *f;
    struct rf_qwen4_vision *v;
    bool lookup_only;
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
    q->lookup_only = e->o.draft != nullptr && strcmp(e->o.draft, "lookup") == 0;
    if (e->o.draft != nullptr && !q->lookup_only &&
        !rf_qwen4_load_drafter(q->m, e->o.draft, error, error_size)) {
        return false;
    }
    if (e->o.mmproj != nullptr &&
        !rf_qwen4_vision_load(e->o.mmproj, e->o.image_max_tokens, &q->v, error, error_size)) {
        return false;
    }
    if (q->m->dflash != nullptr || q->lookup_only) {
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
                                                .rewind = drafter || q->lookup_only,
                                                .snapshot = true,
                                                .sequences = e->o.sequences};
    if (!rf_qwen4_forward_create(q->m, &fo, &q->f)) {
        return fail(error, error_size, "cannot set up the forward pass");
    }
    e->eos = e->specials.turn_ends[0]; /* <|im_end|> */
    e->drafter = drafter || q->lookup_only;
    e->sample_rows = e->drafter ? RF_QWEN4_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_qwen4_forward_sequences(q->f);
    e->reply_header = e->specials.turn_ends[2]; /* <|im_start|> */
    e->vision = q->v != nullptr;
    e->vision_embd = q->v != nullptr ? RF_QWEN4_HIDDEN : 0;
    return true;
}

static void close_model(void *impl)
{
    struct qwen4 *q = impl;
    if (q != nullptr) {
        rf_qwen4_vision_free(q->v);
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

static bool spec(void *impl, struct rf_spec_model *m)
{
    const struct qwen4 *q = of(impl);
    return q->lookup_only ? rf_qwen4_lookup_spec_model(q->f, m) : rf_qwen4_spec_model(q->f, m);
}

static bool use(void *impl, uint32_t i)
{
    return rf_qwen4_forward_use(of(impl)->f, i);
}

static_assert((unsigned)RF_ENGINE_SNAPSHOTS <= (unsigned)RF_QWEN4_SNAPSHOTS,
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

static bool save_state(void *impl, struct rf_kvcache_io *io)
{
    return rf_qwen4_forward_save_state(of(impl)->f, io);
}

static bool load_state(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    return rf_qwen4_forward_load_state(of(impl)->f, io, pos_out);
}

static bool encode_image(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct qwen4 *q = of(impl);
    if (q->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    uint32_t gw = 0;
    uint32_t gh = 0;
    if (!rf_qwen4_vision_encode(q->v, img, progress, ctx, nullptr, nullptr, &out->embd,
                                &out->n_tokens, &gw, &gh, &did_cancel)) {
        return false;
    }
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = RF_QWEN4_HIDDEN;
    out->grid_w = gw;
    out->grid_h = gh;
    out->n_pos = gw > gh ? gw : gh;
    return true;
}

static bool encode_video_pair(void *impl, const struct rf_image_rgb *frame0,
                              const struct rf_image_rgb *frame1, rf_encode_progress_fn progress,
                              void *ctx, struct rf_vision_image *out, bool *cancelled)
{
    const struct qwen4 *q = of(impl);
    if (q->v == nullptr) {
        return false;
    }
    bool did_cancel = false;
    uint32_t gw = 0;
    uint32_t gh = 0;
    if (!rf_qwen4_vision_encode_pair(q->v, frame0, frame1, progress, ctx, nullptr, nullptr,
                                     &out->embd, &out->n_tokens, &gw, &gh, &did_cancel)) {
        return false;
    }
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = RF_QWEN4_HIDDEN;
    out->grid_w = gw;
    out->grid_h = gh;
    out->n_pos = gw > gh ? gw : gh;
    return true;
}

static bool prefill_chunks(void *impl, const struct rf_prefill_chunk *chunks, size_t n_chunks,
                           float *logits, int32_t *argmax)
{
    const struct qwen4 *q = of(impl);
    for (size_t i = 0; i < n_chunks; i++) {
        const bool last = i + 1 == n_chunks;
        float *lo = last ? logits : nullptr;
        int32_t *am = last ? argmax : nullptr;
        const bool ok = chunks[i].embd != nullptr
                            ? rf_qwen4_forward_embd(q->f, chunks[i].embd, chunks[i].grid_w,
                                                    chunks[i].grid_h, lo, am)
                            : rf_qwen4_forward_prompt(q->f, chunks[i].tokens, chunks[i].n, lo, am);
        if (!ok) {
            return false;
        }
    }
    return true;
}

/* the command line's limit (rf_engine.h) */
static_assert((uint32_t)RF_QWEN4_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const qwen4_efforts[] = {"off", "low", "high", "xhigh", nullptr};

const struct rf_engine_model rf_engine_qwen4 = {
    .architecture = "qwen4exp",
    .n_draft = RF_QWEN4_SPEC_N_DRAFT,
    .p_min = RF_QWEN4_SPEC_P_MIN,
    .n_draft_max = RF_QWEN4_DRAFT_MAX,
    .reasoning = {.supported_efforts = qwen4_efforts,
                  .default_effort = "high",
                  .default_enabled = true,
                  .mandatory = false},
    .video_template = RF_VIDEO_QWEN3VL,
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

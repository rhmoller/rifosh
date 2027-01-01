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
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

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

static bool open_model(struct rf_engine *e, char *error, size_t error_size)
{
    if (e->o.tier_top != 0 || e->o.tier_tail) {
        return rf_engine_fail(error, error_size, "Qwen4 runs without tiers");
    }
    struct qwen4 *q = calloc(1, sizeof *q);
    if (q == nullptr) {
        return rf_engine_fail(error, error_size, "out of memory");
    }
    e->impl = q;
    if (!rf_qwen4_load(e->o.model, &q->m, error, error_size)) {
        return false;
    }
    q->lookup_only = rf_engine_is_lookup(e->o.draft);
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
    e->gguf = q->m->is_exl3 ? nullptr : &q->m->gguf;
    e->vocab = RF_QWEN4_VOCAB;
    const bool tok_ok =
        q->m->is_exl3
            ? rf_tokenizer_load_hf(e->o.model, RF_PRE_QWEN35, &e->tokenizer, error, error_size)
            : rf_tokenizer_load(e->gguf, &e->tokenizer, error, error_size);
    if (!tok_ok) {
        return false;
    }
    if (!rf_chat_specials_load(RF_CHAT_QWEN4, &e->tokenizer, &e->specials, &e->eos,
                               &e->reply_header)) {
        return rf_engine_fail(error, error_size, "the model's chat tokens are missing");
    }
    const bool drafter = q->m->mtp != nullptr || q->m->dflash != nullptr;
    const struct rf_qwen4_forward_options fo = {.max_context = e->o.context,
                                                .llama_rounding = e->o.llama_rounding,
                                                .drafter = drafter,
                                                .rewind = drafter || q->lookup_only,
                                                .snapshot = true,
                                                .sequences = e->o.sequences};
    if (!rf_qwen4_forward_create(q->m, &fo, &q->f)) {
        return rf_engine_fail(error, error_size, "cannot set up the forward pass");
    }
    e->drafter = drafter || q->lookup_only;
    e->sample_rows = e->drafter ? RF_QWEN4_BATCH_MAX : 0;
    e->snapshots = true;
    e->sequences = rf_qwen4_forward_sequences(q->f);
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

static bool step_batch(void *impl, const struct rf_batch_slot *slots, uint32_t n_slots)
{
    if (n_slots == 0 || n_slots > RF_QWEN4_BATCH_MAX) {
        return false;
    }
    struct rf_qwen4_batch_slot qs[RF_QWEN4_BATCH_MAX];
    for (uint32_t i = 0; i < n_slots; i++) {
        qs[i] = (struct rf_qwen4_batch_slot){.seq = slots[i].seq,
                                             .tokens = slots[i].tokens,
                                             .n = slots[i].n,
                                             .logits = slots[i].logits,
                                             .argmax = slots[i].argmax};
    }
    return rf_qwen4_forward_step_batch(of(impl)->f, qs, n_slots);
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
    return rf_engine_vision_done(out, RF_QWEN4_HIDDEN, gw, gh, did_cancel, cancelled);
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
    return rf_engine_vision_done(out, RF_QWEN4_HIDDEN, gw, gh, did_cancel, cancelled);
}

static bool prefill_embd(void *impl, const struct rf_prefill_chunk *chunk, float *logits,
                         int32_t *argmax)
{
    return rf_qwen4_forward_embd(of(impl)->f, chunk->embd, chunk->grid_w, chunk->grid_h, logits,
                                 argmax);
}

static void set_screen_margin(void *impl, float margin)
{
    rf_qwen4_forward_set_screen_margin(of(impl)->f, margin);
}

static void set_sparse_logits(void *impl, struct rf_sparse_logits *out)
{
    rf_qwen4_forward_set_sparse_logits(of(impl)->f, out);
}

/* the command line's limit (rf_engine.h) */
static_assert((uint32_t)RF_QWEN4_DRAFT_MAX <= (uint32_t)RF_ENGINE_DRAFT_MAX);

static const char *const qwen4_efforts[] = {"off", "low", "high", "xhigh", nullptr};

const struct rf_engine_model rf_engine_qwen4 = {
    .architecture = "qwen4exp",
    .n_draft = RF_QWEN4_SPEC_N_DRAFT,
    .p_min = RF_QWEN4_SPEC_P_MIN,
    .n_draft_max = RF_QWEN4_DRAFT_MAX,
    .batch_max = RF_QWEN4_BATCH_MAX,
    .cheap_verify = false,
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
    .set_screen_margin = set_screen_margin,
    .set_sparse_logits = set_sparse_logits,
};

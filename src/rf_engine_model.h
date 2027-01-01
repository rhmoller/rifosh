#ifndef RF_ENGINE_MODEL_H
#define RF_ENGINE_MODEL_H

/*
 * A model family behind the engine (rf_engine.h): the general.architecture it runs, its
 * drafting defaults, and the functions the engine's calls go to. One file a family, with one
 * of these, and a header that declares it; adding a model is those two and a line in the list
 * of families (rf_families.c). Not part of the API: include rf_engine.h.
 */

#include "rf_engine.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Shared helpers for family adapters (rf_engine_<family>.c). */
static inline bool rf_engine_fail(char *error, size_t error_size, const char *message)
{
    (void)snprintf(error, error_size, "%s", message);
    return false;
}

static inline bool rf_engine_is_lookup(const char *draft)
{
    return draft != nullptr && strcmp(draft, "lookup") == 0;
}

/* Finishes a family's encode_image / encode_video_pair call: propagates cancellation or fills
 * out->{embd_dim, grid_w, grid_h, n_pos}. When grid_w == 0, n_pos = out->n_tokens (1D layout);
 * otherwise n_pos = max(grid_w, grid_h) (2D M-RoPE layout). */
static inline bool rf_engine_vision_done(struct rf_vision_image *out, uint32_t embd_dim,
                                         uint32_t grid_w, uint32_t grid_h, bool did_cancel,
                                         bool *cancelled)
{
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    out->embd_dim = embd_dim;
    out->grid_w = grid_w;
    out->grid_h = grid_h;
    const uint32_t grid_max = grid_w > grid_h ? grid_w : grid_h;
    out->n_pos = grid_w > 0 ? grid_max : out->n_tokens;
    return true;
}

struct rf_engine_model {
    const char *architecture; /* the file's general.architecture */
    /* The drafter's defaults (rf_engine_options): drafts a round and the least
     * probability for one, the best measured; and the most drafts a round, 0 for no limit but
     * the drafter's (rf_spec_model.n_draft_max). */
    uint32_t n_draft;
    float p_min;
    uint32_t n_draft_max;
    /* Recommended min_p when the GGUF omits general.sampling.min_p (0: none). */
    float default_min_p;
    /* Preferred tokens per server prefill step (0: use server default PREFILL_STEP). */
    uint32_t prefill_step;
    /* Max total tokens per step_batch call (0 if step_batch is null). */
    uint32_t batch_max;
    /* True for dense models whose batched verify costs ~1x single-token decode. */
    bool cheap_verify;
    /* OpenRouter-style reasoning metadata exposed in /v1/models. */
    struct rf_engine_reasoning reasoning;
    /* Video template supported by this family's vision encoder (RF_VIDEO_NONE if still-only). */
    enum rf_video_template video_template;

    /*
     * Loads e->o.model (and e->o.draft, if given) and its tokenizer, and sets up the forward
     * pass: sets e->impl, gguf, vocab, specials, eos (the fallback when the file names none),
     * drafter, snapshots, sequences and reply_header. False with a message; close(e->impl) then
     * frees whatever it took (impl may be null).
     */
    bool (*open)(struct rf_engine *e, char *error, size_t error_size);
    void (*close)(void *impl);

    /* The calls, on the family's state (e->impl). A drafter follows the model through each of
     * them: it is always at the model's position. */
    uint32_t (*position)(const void *impl);
    bool (*reset)(void *impl);
    bool (*prefill)(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax);
    bool (*step)(void *impl, int32_t token, float *logits, int32_t *argmax);
    /* The model and its drafter as rf_spec_run takes them (m->ctx and all), which the engine
     * runs: greedy, or with a sampler. False without a drafter. */
    bool (*spec)(void *impl, struct rf_spec_model *m);

    /* Optional, null when the family has no such thing. */
    bool (*use)(void *impl, uint32_t i);                     /* more than one sequence */
    bool (*save)(void *impl, enum rf_engine_snapshot which); /* and the three below */
    bool (*restore)(void *impl, enum rf_engine_snapshot which);
    uint32_t (*saved)(const void *impl, enum rf_engine_snapshot which);
    bool (*clone)(void *impl, uint32_t from);
    /* Vision: stepped image/video-pair encoding and multimodal prefill (null if unsupported).
     * Families with simple per-chunk embedding prefill implement prefill_embd; families needing
     * atomic multi-chunk validation implement prefill_chunks. */
    bool (*encode_image)(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled);
    bool (*encode_video_pair)(void *impl, const struct rf_image_rgb *frame0,
                              const struct rf_image_rgb *frame1, rf_encode_progress_fn progress,
                              void *ctx, struct rf_vision_image *out, bool *cancelled);
    bool (*prefill_embd)(void *impl, const struct rf_prefill_chunk *chunk, float *logits,
                         int32_t *argmax);
    bool (*prefill_chunks)(void *impl, const struct rf_prefill_chunk *chunks, size_t n_chunks,
                           float *logits, int32_t *argmax);
    /* NVMe / disk persistence of the current sequence's KV cache and recurrent state (null if
     * unsupported). */
    bool (*save_state)(void *impl, struct rf_kvcache_io *io);
    bool (*load_state)(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out);
    /* Optional LM-head logit screening margin (finite <= 0 for min-p-only sampling; NaN off). */
    void (*set_screen_margin)(void *impl, float margin);
    /* Optional sparse survivor output buffer [max(sample_rows, batch_max)] for screened passes. */
    void (*set_sparse_logits)(void *impl, struct rf_sparse_logits *out);
    /* Optional multi-sequence batched step (sum(slots[i].n) <= batch_max). */
    bool (*step_batch)(void *impl, const struct rf_batch_slot *slots, uint32_t n_slots);
};

#endif

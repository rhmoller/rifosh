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
    /* Vision: stepped image/video-pair encoding and multimodal chunked prefill (null if
     * unsupported). */
    bool (*encode_image)(void *impl, const struct rf_image_rgb *img, rf_encode_progress_fn progress,
                         void *ctx, struct rf_vision_image *out, bool *cancelled);
    bool (*encode_video_pair)(void *impl, const struct rf_image_rgb *frame0,
                              const struct rf_image_rgb *frame1, rf_encode_progress_fn progress,
                              void *ctx, struct rf_vision_image *out, bool *cancelled);
    bool (*prefill_chunks)(void *impl, const struct rf_prefill_chunk *chunks, size_t n_chunks,
                           float *logits, int32_t *argmax);
    /* NVMe / disk persistence of the current sequence's KV cache and recurrent state (null if
     * unsupported). */
    bool (*save_state)(void *impl, struct rf_kvcache_io *io);
    bool (*load_state)(void *impl, struct rf_kvcache_io *io, uint32_t *pos_out);
};

#endif

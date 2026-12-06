#ifndef RF_ENGINE_MODEL_H
#define RF_ENGINE_MODEL_H

/*
 * A model family behind the engine (rf_engine.h): the general.architecture it runs, its
 * drafting defaults, and the functions the engine's calls go to. One file each
 * (rf_engine_inkling.c, rf_engine_qwen4.c); adding a model is a new file with one of these and
 * a line in rf_engine.c's list. Not part of the API: include rf_engine.h.
 */

#include "rf_engine.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

struct rf_engine_model {
    const char *architecture; /* the file's general.architecture */
    /* The drafter's defaults (rf_engine_options): drafts a round and the least
     * probability for one, the best measured; and the most drafts a round, 0 for no limit. */
    uint32_t n_draft;
    float p_min;
    uint32_t n_draft_max;

    /*
     * Loads e->o.model (and e->o.draft, if given) and its tokenizer, and sets up the forward
     * pass: sets e->impl, gguf, vocab, specials, eos (the fallback when the file names none),
     * drafter, snapshots, sequences and reply_header. False with a message; close(e->impl) then
     * frees whatever it took (impl may be null).
     */
    bool (*open)(struct rf_engine *e, char *error, size_t error_size);
    void (*close)(void *impl);

    /* The calls, on the family's state (e->impl). */
    uint32_t (*position)(const void *impl);
    bool (*reset)(void *impl);
    bool (*prefill)(void *impl, const int32_t *tokens, uint32_t n, float *logits, int32_t *argmax);
    bool (*step)(void *impl, int32_t token, float *logits, int32_t *argmax);
    bool (*speculate)(void *impl, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                      uint32_t n_draft, float p_min, rf_emit_fn emit, void *ctx,
                      struct rf_spec_stats *stats);

    /* Optional, null when the family has no such thing. */
    bool (*speculate_sampled)(void *impl, const int32_t *prompt, size_t n_prompt, uint32_t steps,
                              uint32_t n_draft, float p_min, const struct rf_spec_sampler *sampler,
                              rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats);
    bool (*draft_in_step)(const void *impl);                 /* a drafter of its own position */
    bool (*use)(void *impl, uint32_t i);                     /* more than one sequence */
    bool (*save)(void *impl, enum rf_engine_snapshot which); /* and the three below */
    bool (*restore)(void *impl, enum rf_engine_snapshot which);
    uint32_t (*saved)(const void *impl, enum rf_engine_snapshot which);
    bool (*clone)(void *impl, uint32_t from);
};

extern const struct rf_engine_model rf_engine_inkling;
extern const struct rf_engine_model rf_engine_qwen4;

#endif

#ifndef RF_ENGINE_H
#define RF_ENGINE_H

/*
 * A model behind the server, of a family chosen by the file's general.architecture from the
 * families the caller names (rf_engine_model.h says what a family is; rf_families.h lists the
 * ones rifosh runs). The engine holds the model, its tokenizer, its chat format and its
 * sequences: tokens go in at the next positions, logits or the argmax come out. A sequence goes
 * back only to a snapshot (where the family keeps them) or to the start: a model's state
 * cannot simply be cut back where it has recurrent layers.
 *
 * Nothing here or in rf_engine.c is of one model or needs a GPU: a family brings both.
 */

#include "rf_chat.h"
#include "rf_gguf.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>

/* The most a command line may ask of any family. A family refuses a context past what it
 * holds, and n_draft is cut to its own most. */
enum {
    RF_ENGINE_CONTEXT_MAX = 1 << 20, /* tokens */
    RF_ENGINE_DRAFT_MAX = 7          /* drafts a round */
};

struct rf_engine_options {
    const char *model;
    const char *draft; /* or null: Inkling's DSpark drafter, Qwen4's MTP or DFlash2 drafter */
    uint32_t context;  /* tokens */
    /* drafts a round, at most, and the drafter's least probability for one: 0 and below 0
     * for the drafter's defaults, the best measured (Inkling's DSpark: 7 drafts, 0.8; Qwen4's
     * MTP: 3, 0.5, its head gets few right past 3; Qwen4's DFlash2: 7, 0.5); n_draft is cut to
     * the family's most (Qwen4's RF_QWEN4_DRAFT_MAX) */
    uint32_t n_draft;
    float p_min;
    /* sequences held at once (rf_engine_use), 0 meaning 1; Inkling holds one whatever */
    uint32_t sequences;
    /* For measuring (rifosh generate); a family without one refuses it. llama.cpp's rounding of
     * the products' inputs (both); two-tier attention, this many keys a query, and its tail
     * (Inkling's: rf_inkling_forward_options). */
    bool llama_rounding;
    uint32_t tier_top;
    bool tier_tail;
};

struct rf_engine_model;

struct rf_engine {
    /* read-only for the caller */
    uint32_t vocab; /* token ids are below it; logits hold this many */
    int32_t eos;    /* tokenizer.ggml.eos_token_id: the end of a completion */
    const struct rf_gguf *gguf;
    struct rf_tokenizer tokenizer;
    struct rf_chat_specials specials;
    bool drafter; /* greedy generation may go through rf_engine_speculate */
    /* Sampled generation may go through rf_engine_speculate_sampled, whose scratch is this
     * many rows of logits; 0 if it may not (no drafter). */
    uint32_t sample_rows;
    bool snapshots;       /* rf_engine_save keeps one (Qwen4) */
    uint32_t sequences;   /* held at once: rf_engine_use's choice */
    int32_t reply_header; /* the token that opens the model's turn in a chat prompt */
    /* private */
    struct rf_engine_options o;
    const struct rf_engine_model *model; /* the family */
    void *impl;                          /* and its own state */
};

/*
 * Loads the model (and the drafter) and sets up its forward pass, with the family among
 * `families` (a list that ends with a null) that runs the file's architecture. False with a
 * message, which names the families when none of them does.
 */
[[nodiscard]] bool rf_engine_open(const struct rf_engine_model *const *families,
                                  const struct rf_engine_options *o, struct rf_engine *e,
                                  char *error, size_t error_size);
void rf_engine_close(struct rf_engine *e);

/* The position the next token takes; with drafting, whether the drafter is there too. */
[[nodiscard]] uint32_t rf_engine_position(const struct rf_engine *e);
[[nodiscard]] bool rf_engine_draft_in_step(const struct rf_engine *e);

/*
 * Makes sequence i (below e->sequences) the current one: every call after is about it, and the
 * others stay as they are. False if there is no such sequence.
 */
[[nodiscard]] bool rf_engine_use(struct rf_engine *e, uint32_t i);

/* Back to position 0; the snapshot goes. */
[[nodiscard]] bool rf_engine_reset(struct rf_engine *e);

/* The snapshots a sequence keeps (e->snapshots), for the server's two kinds of place. */
enum rf_engine_snapshot {
    RF_SNAPSHOT_REPLY, /* where the model's reply starts */
    RF_SNAPSHOT_HEAD   /* where the prompt's first message (system prompt and tools) ends */
};

/*
 * A snapshot of the current sequence at its position (e->snapshots), replacing that kind's
 * before, and going back to it: rf_qwen4_forward_save's and _restore's terms. rf_engine_saved:
 * its position, or UINT32_MAX for none.
 */
[[nodiscard]] bool rf_engine_save(struct rf_engine *e, enum rf_engine_snapshot which);
[[nodiscard]] bool rf_engine_restore(struct rf_engine *e, enum rf_engine_snapshot which);
[[nodiscard]] uint32_t rf_engine_saved(const struct rf_engine *e, enum rf_engine_snapshot which);

/* Makes the current sequence a copy of sequence `from` (e->snapshots): rf_qwen4_forward_clone. */
[[nodiscard]] bool rf_engine_clone(struct rf_engine *e, uint32_t from);

/* n >= 1 tokens at the next positions, in as many passes as it takes; the last one's logits
 * (e->vocab floats) or argmax out, each if not null. */
[[nodiscard]] bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n,
                                     float *logits, int32_t *argmax);

/* One token: rf_engine_prefill of one, without the batching. */
[[nodiscard]] bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits,
                                  int32_t *argmax);

/* Greedy generation with the drafter (e->drafter): rf_spec_run's contract. */
[[nodiscard]] bool rf_engine_speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                                       uint32_t steps, rf_emit_fn emit, void *ctx,
                                       struct rf_spec_stats *stats);

/* Sampled generation with the drafter (e->sample_rows > 0): rf_spec_run's, with a sampler. */
[[nodiscard]] bool rf_engine_speculate_sampled(struct rf_engine *e, const int32_t *prompt,
                                               size_t n_prompt, uint32_t steps,
                                               const struct rf_spec_sampler *sampler,
                                               rf_emit_fn emit, void *ctx,
                                               struct rf_spec_stats *stats);

#endif

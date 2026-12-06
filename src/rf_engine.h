#ifndef RF_ENGINE_H
#define RF_ENGINE_H

/*
 * A model behind the server: Inkling-2 (rf_forward, with the DSpark drafter if one is given) or
 * Qwen4 (rf_qwen4_forward, with the MTP drafter if one is given), chosen by the file's
 * general.architecture. The engine holds the
 * model, its tokenizer, its chat format and one sequence: tokens go in at the next positions,
 * logits or the argmax come out. The sequence goes back only to a snapshot (Qwen4's) or to
 * the start: neither model's state can simply be cut back, for the recurrent layers.
 */

#include "rf_chat.h"
#include "rf_gguf.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>

struct rf_engine_options {
    const char *model;
    const char *draft; /* or null: Inkling's DSpark drafter or Qwen4's MTP drafter */
    uint32_t context;  /* tokens */
    /* drafts a round, at most, and the drafter's least probability for one: 0 and below 0
     * for the drafter's defaults (rf_engine_draft_settings) */
    uint32_t n_draft;
    float p_min;
};

struct rf_engine {
    /* read-only for the caller */
    uint32_t vocab; /* token ids are below it; logits hold this many */
    int32_t eos;    /* tokenizer.ggml.eos_token_id: the end of a completion */
    const struct rf_gguf *gguf;
    struct rf_tokenizer tokenizer;
    struct rf_chat_specials specials;
    bool drafter;         /* greedy generation may go through rf_engine_speculate */
    bool snapshots;       /* rf_engine_save keeps one (Qwen4) */
    int32_t reply_header; /* the token that opens the model's turn in a chat prompt */
    /* private */
    struct rf_engine_options o;
    struct rf_model *m;
    struct rf_forward *f;
    struct rf_draft_model *dm;
    struct rf_draft *d;
    struct rf_qwen4_model *q;
    struct rf_qwen4_forward *qf;
};

/*
 * The drafting settings for a model (qwen4, or Inkling): n_draft 0 and p_min below 0 become
 * the drafter's defaults, the best measured (Inkling's DSpark: 7 drafts, 0.8; Qwen4's MTP: 3,
 * 0.5); Qwen4 drafts at most RF_QWEN4_DRAFT_MAX, and its MTP head gets few right past 3.
 */
void rf_engine_draft_settings(bool qwen4, uint32_t *n_draft, float *p_min);

/* Loads the model (and the drafter) and sets up its forward pass. False with a message. */
[[nodiscard]] bool rf_engine_open(const struct rf_engine_options *o, struct rf_engine *e,
                                  char *error, size_t error_size);
void rf_engine_close(struct rf_engine *e);

/* The position the next token takes; with drafting, whether the drafter is there too. */
[[nodiscard]] uint32_t rf_engine_position(const struct rf_engine *e);
[[nodiscard]] bool rf_engine_draft_in_step(const struct rf_engine *e);

/* Back to position 0; the snapshot goes. */
[[nodiscard]] bool rf_engine_reset(struct rf_engine *e);

/*
 * A snapshot of the sequence at its position (e->snapshots), replacing any before, and going
 * back to it: rf_qwen4_forward_save's and _restore's terms. rf_engine_saved: its position, or
 * UINT32_MAX for none.
 */
[[nodiscard]] bool rf_engine_save(struct rf_engine *e);
[[nodiscard]] bool rf_engine_restore(struct rf_engine *e);
[[nodiscard]] uint32_t rf_engine_saved(const struct rf_engine *e);

/* n >= 1 tokens at the next positions, in as many passes as it takes; the last one's logits
 * (e->vocab floats) or argmax out, each if not null. */
[[nodiscard]] bool rf_engine_prefill(struct rf_engine *e, const int32_t *tokens, uint32_t n,
                                     float *logits, int32_t *argmax);

/* One token: rf_engine_prefill of one, without the batching. */
[[nodiscard]] bool rf_engine_step(struct rf_engine *e, int32_t token, float *logits,
                                  int32_t *argmax);

/* Greedy generation with the drafter (e->drafter): rf_spec_generate's contract (Qwen4:
 * rf_qwen4_spec_generate's, the same). */
[[nodiscard]] bool rf_engine_speculate(struct rf_engine *e, const int32_t *prompt, size_t n_prompt,
                                       uint32_t steps, rf_emit_fn emit, void *ctx,
                                       struct rf_spec_stats *stats);

#endif

#ifndef RF_NEMOCHONK_SPEC_H
#define RF_NEMOCHONK_SPEC_H

/*
 * Decoding NemoChonk with its MTP drafter, greedy or sampled, as rf_spec runs it: the drafter
 * proposes up to n_draft tokens after the last committed one (rf_nemochonk_forward_draft), the
 * model checks them all in one batch, the longest prefix that matches its own picks is kept
 * (the rest taken back: rf_nemochonk_forward_rewind) and its pick after it comes free. A batch
 * gives each token the bits it gets alone, and a rewind leaves the model as if the batch had
 * been of the kept tokens only, so the tokens are exactly those of plain decoding.
 */

#include "rf_nemochonk_forward.h"
#include "rf_spec.h"

/* The defaults (measured greedy in notes/2026-12-18-nemochonk-drafter.md and sampled on real
 * agent turns 2026-12-21, where 3/0.5 is 51.1 tok/s gmean vs 51.6 for 4/0.5 and 32.8 plain):
 * the head was trained for 3 steps; its picks come from the vocabulary's first 32768 tokens,
 * an eighth of the output's rows to read a step. */
enum {
    RF_NEMOCHONK_SPEC_N_DRAFT = 3,
    RF_NEMOCHONK_SPEC_VOCAB = 32768,
    RF_NEMOCHONK_SPEC_CONTEXT = 8192 /* and up to this many of the context's tokens past it */
};
#define RF_NEMOCHONK_SPEC_P_MIN 0.5f

/* rf_spec_model's calls on f (m->ctx is f), for rf_spec_run. False if f does not draft
 * (options.drafter). The model goes on from where it is, and after a run holds the prompt and
 * every emitted token but the last. */
[[nodiscard]] bool rf_nemochonk_spec_model(struct rf_nemochonk_forward *f, struct rf_spec_model *m);

/* Lookup-only rf_spec_model (m->draft == nullptr; requires options.rewind). */
[[nodiscard]] bool rf_nemochonk_lookup_spec_model(struct rf_nemochonk_forward *f,
                                                  struct rf_spec_model *m);

#endif

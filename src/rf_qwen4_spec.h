#ifndef RF_QWEN4_SPEC_H
#define RF_QWEN4_SPEC_H

/*
 * Decoding Qwen4 with its MTP drafter, greedy as rf_spec does Inkling's, or sampled: the drafter
 * proposes up to n_draft tokens after the last committed one (rf_qwen4_forward_draft), the
 * model checks them all in one batch, the longest prefix that matches its own greedy picks is
 * kept (the rest taken back: rf_qwen4_forward_rewind) and its pick after it comes free. A batch
 * gives each token the bits it gets alone, and a rewind leaves the model as if the batch had
 * been of the kept tokens only, so the tokens are exactly those of plain greedy decoding.
 */

#include "rf_qwen4_forward.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

/* The defaults, the fastest measured (notes/2026-12-05-qwen4.md): the MTP head gets few right
 * past 3, and cutting drafts under 0.5 saves more draft steps than it loses tokens. */
enum {
    RF_QWEN4_SPEC_N_DRAFT = 3
};
#define RF_QWEN4_SPEC_P_MIN 0.5f

/* The DFlash2 drafter's (notes/2026-12-10-dflash2.md): a block drafts all its positions at
 * the cost of one, so the cut alone decides how many are checked. */
enum {
    RF_QWEN4_SPEC_DFLASH_N_DRAFT = 7
};
#define RF_QWEN4_SPEC_DFLASH_P_MIN 0.5f

/* rf_spec_model's calls on f (m->ctx is f), for rf_spec_run. False if f does not draft: its
 * forward pass needs the drafter and rewinds on (rf_qwen4_forward_speculates). The model goes
 * on from where it is, and after a run holds the prompt and every emitted token but the last. */
[[nodiscard]] bool rf_qwen4_spec_model(struct rf_qwen4_forward *f, struct rf_spec_model *m);

/* Lookup-only rf_spec_model (m->draft == nullptr; requires options.rewind). */
[[nodiscard]] bool rf_qwen4_lookup_spec_model(struct rf_qwen4_forward *f, struct rf_spec_model *m);

#endif

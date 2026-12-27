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

/* The defaults (re-swept post-rejection-sampling on 2026-12-23 across greedy code and sampled
 * temp=1.0 min_p=0.005 thinking/code: 4 / 0.30 lifts mean decode 46.23 -> 50.66 tok/s (+9.6%,
 * +12.5% sampled) while keeping a full 5-token verify batch inside one MoE group of <= 6 tokens):
 * the drafter's picks come from the vocabulary's first 32768 tokens plus up to 8192 context rows.
 */
enum {
    RF_NEMOCHONK_SPEC_N_DRAFT = 4,
    /* Swept 2026-12-27 on Strix Halo (Q8_0 on-load DFlash2): 5 / 0.40 avoids NemoChonk's steep
     * T=7..8 512-expert MoE verify cliff (33.9 ms at T=5 vs 53.9 ms at T=8). */
    RF_NEMOCHONK_SPEC_DFLASH_N_DRAFT = 5,
    RF_NEMOCHONK_SPEC_VOCAB = 32768,
    RF_NEMOCHONK_SPEC_CONTEXT = 8192 /* and up to this many of the context's tokens past it */
};
#define RF_NEMOCHONK_SPEC_P_MIN 0.3f
#define RF_NEMOCHONK_SPEC_DFLASH_P_MIN 0.40f

/* rf_spec_model's calls on f (m->ctx is f), for rf_spec_run. False if f does not draft
 * (options.drafter). The model goes on from where it is, and after a run holds the prompt and
 * every emitted token but the last. */
[[nodiscard]] bool rf_nemochonk_spec_model(struct rf_nemochonk_forward *f, struct rf_spec_model *m);

/* Lookup-only rf_spec_model (m->draft == nullptr; requires options.rewind). */
[[nodiscard]] bool rf_nemochonk_lookup_spec_model(struct rf_nemochonk_forward *f,
                                                  struct rf_spec_model *m);

#endif

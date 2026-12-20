#ifndef RF_INKLING_SPEC_H
#define RF_INKLING_SPEC_H

/*
 * Inkling's decoding with DSpark drafts: rf_spec.h's loop over the target's forward pass
 * (rf_inkling_forward.h) and the drafter (rf_inkling_draft.h), which follows the target through its
 * features.
 */

#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

/* The defaults, the fastest measured. */
enum {
    RF_INKLING_SPEC_N_DRAFT = 7
};
#define RF_INKLING_SPEC_P_MIN 0.8f

/* The target and its drafter (null: none), for rf_spec_run. */
struct rf_inkling_spec {
    struct rf_inkling_forward *f;
    struct rf_inkling_draft *d;
};

/*
 * rf_spec_model's calls on k (m->ctx is k), for rf_spec_run. False if k cannot draft: no
 * drafter, or a target without features (they must be on, with feature_visits 5, 23, 41,
 * RF_INKLING_VISITS). The target and the drafter go on from where they are, at the same
 * position, and after a run both hold the prompt and every emitted token but the last.
 */
[[nodiscard]] bool rf_inkling_spec_model(struct rf_inkling_spec *k, struct rf_spec_model *m);

/* Lookup-only rf_spec_model (m->draft == nullptr, no neural drafter needed). */
[[nodiscard]] bool rf_inkling_lookup_spec_model(struct rf_inkling_spec *k, struct rf_spec_model *m);

/*
 * The prompt's n tokens through the target, a prefill pass of up to RF_INKLING_PREFILL_MAX at
 * a time, and each pass's features into the drafter (if there is one): the model's call
 * rf_spec_model.prompt. The last token's logits or argmax out, each if not null. At position 0
 * the drafter is reset; elsewhere it must be at the target's position.
 */
[[nodiscard]] bool rf_inkling_spec_prompt(struct rf_inkling_spec *k, const int32_t *tokens,
                                          size_t n, float *logits, int32_t *next);

/*
 * Like rf_inkling_spec_prompt for n precomputed embedding rows (each RF_INKLING_HIDDEN floats,
 * host memory), bypassing token_embd_norm and injecting each pass's target features into the
 * DSpark drafter when present.
 */
[[nodiscard]] bool rf_inkling_spec_embd(struct rf_inkling_spec *k, const float *embd, size_t n,
                                        float *logits, int32_t *next);

#endif

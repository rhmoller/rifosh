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

/*
 * rf_spec_run for the target, which must have been created with features on (feature_visits
 * 5, 23, 41, RF_INKLING_VISITS), and the drafter: up to `steps` greedy tokens through emit,
 * drafting up to n_draft (1 to RF_INKLING_DRAFT_BLOCK - 1) at a time.
 *
 * The target and the drafter must be at the same position: 0 (the drafter is reset), or where
 * an earlier call left them, to go on from there (the prompt then continues what they hold).
 * After the call both hold the prompt and every emitted token but the last.
 *
 * False on a bad argument, a HIP error or a full context; the tokens emitted until then stand.
 */
[[nodiscard]] bool rf_inkling_spec_generate(struct rf_inkling_forward *f,
                                            struct rf_inkling_draft *d, const int32_t *prompt,
                                            size_t n_prompt, uint32_t steps, uint32_t n_draft,
                                            float p_min, rf_emit_fn emit, void *ctx,
                                            struct rf_spec_stats *stats);

/* The same with a sampler (logits: RF_BATCH_MAX x RF_INKLING_VOCAB floats): the tokens of plain
 * decoding with it. */
[[nodiscard]] bool rf_inkling_spec_sample(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                                          const int32_t *prompt, size_t n_prompt, uint32_t steps,
                                          uint32_t n_draft, float p_min,
                                          const struct rf_spec_sampler *sampler, rf_emit_fn emit,
                                          void *ctx, struct rf_spec_stats *stats);

#endif

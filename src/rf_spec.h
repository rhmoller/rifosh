#ifndef RF_SPEC_H
#define RF_SPEC_H

/*
 * Greedy decoding with DSpark drafts: the drafter proposes up to n_draft tokens after the
 * last committed one, the target model checks them all in one batch (rf_forward_batch), the
 * longest prefix that matches the target's own greedy picks is kept, and the target's pick
 * after it comes free. Because a batch gives each token the same bits as one at a time, the
 * tokens are exactly those of plain greedy decoding; the drafter only changes how many come
 * out of each target pass.
 */

#include "rf_draft.h"
#include "rf_forward.h"

#include <stddef.h>
#include <stdint.h>

typedef void (*rf_emit_fn)(void *ctx, int32_t token);

enum {
    RF_SPEC_MAX_SKIP = 8 /* rounds without the drafter, at most, after it made nothing */
};

struct rf_spec_stats {
    uint32_t rounds;   /* target passes after the prompt */
    uint32_t skipped;  /* of them, without asking the drafter */
    uint32_t drafted;  /* tokens proposed (up to n_draft a round, fewer under p_min) */
    uint32_t accepted; /* of them, kept */
    double prompt_seconds;
};

/*
 * Feeds the prompt (at least one token) to the target, which must have been created with
 * features on (feature_visits 5, 23, 41, RF_VISITS) and be at position 0, and to the drafter,
 * then emits `steps` greedy tokens through emit, drafting up to n_draft (1 to
 * RF_DRAFT_BLOCK - 1) at a time and stopping a round's drafts at the first one the drafter
 * gives less than p_min (rf_draft_block). After a round in which the drafter made nothing,
 * the next rounds go without it (1, then doubling up to RF_SPEC_MAX_SKIP while it keeps
 * making nothing); their tokens still reach it. False on a HIP error or a full context; the tokens
 * emitted until then stand.
 */
[[nodiscard]] bool rf_spec_generate(struct rf_forward *f, struct rf_draft *d, const int32_t *prompt,
                                    size_t n_prompt, uint32_t steps, uint32_t n_draft, float p_min,
                                    rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats);

#endif

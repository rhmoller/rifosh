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

/* Takes the next token; false to stop generating after it. */
typedef bool (*rf_emit_fn)(void *ctx, int32_t token);

/* Chooses the token at a position from its logits (the vocabulary's, which it may change). */
typedef int32_t (*rf_pick_fn)(void *ctx, float *logits);

/*
 * A sampler in the greedy pick's place, for drafting while sampling: `pick` is called once for
 * each token emitted, in their order, as plain sampled decoding calls its sampler. logits is
 * scratch for a round's rows: as many times the vocabulary as a batch has tokens.
 */
struct rf_spec_sampler {
    rf_pick_fn pick;
    void *ctx;
    float *logits;
};

enum {
    RF_SPEC_MAX_SKIP = 8, /* rounds without the drafter, at most, after it made nothing */
    RF_SPEC_N_DRAFT = 7   /* drafts a round by default */
};

/* a draft's least probability by default */
#define RF_SPEC_P_MIN 0.8f

struct rf_spec_stats {
    uint32_t rounds;   /* target passes after the prompt */
    uint32_t skipped;  /* of them, without asking the drafter */
    uint32_t drafted;  /* tokens proposed (up to n_draft a round, fewer under p_min) */
    uint32_t accepted; /* of them, kept */
    double prompt_seconds;
};

/*
 * When to leave the drafter out. After a round whose drafter made nothing, the next rounds do
 * not ask it (on prose such rounds come in runs, and a drafter costs a few ms a round even
 * then): 1 miss skips nothing, 2 in a row skip 1 round, 3 skip 2, then 4, up to
 * RF_SPEC_MAX_SKIP.
 */
struct rf_spec_backoff {
    uint32_t misses;
    uint32_t skip;
};

/* Whether this round asks the drafter; a round that does not is counted as skipped. */
[[nodiscard]] bool rf_spec_backoff_ask(struct rf_spec_backoff *b, struct rf_spec_stats *stats);

/* What the drafter made when asked: how many drafts. */
void rf_spec_backoff_made(struct rf_spec_backoff *b, uint32_t made);

/*
 * Feeds the prompt (at least one token) to the target, which must have been created with
 * features on (feature_visits 5, 23, 41, RF_VISITS), and to the drafter, then emits up to
 * `steps` greedy tokens through emit, drafting up to n_draft (1 to RF_DRAFT_BLOCK - 1) at a
 * time and stopping a round's drafts at the first one the drafter gives less than p_min
 * (rf_draft_block). After a round in which the drafter made nothing, the next rounds go
 * without it (1, then doubling up to RF_SPEC_MAX_SKIP while it keeps making nothing); their
 * tokens still reach it.
 *
 * The target and the drafter must be at the same position: 0 (the drafter is reset), or where
 * an earlier call left them, to go on from there (the prompt then continues what they hold).
 * Generation ends after `steps` tokens or when emit returns false. Either way the target and the
 * drafter then hold the prompt and every emitted token but the last (a stop at a draft inside a
 * pass rewinds both to before it), so the next call goes on with that token as its prompt, or
 * with it and more.
 *
 * False on a HIP error or a full context; the tokens emitted until then stand.
 */
[[nodiscard]] bool rf_spec_generate(struct rf_forward *f, struct rf_draft *d, const int32_t *prompt,
                                    size_t n_prompt, uint32_t steps, uint32_t n_draft, float p_min,
                                    rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats);

#endif

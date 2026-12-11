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

/*
 * rf_spec_run for the model, whose forward pass must have the drafter and rewinds on (options
 * drafter and rewind): up to `steps` greedy tokens through emit, drafting up to n_draft (1 to
 * RF_QWEN4_DRAFT_MAX) at a time.
 *
 * The model goes on from where it is (position 0 or where an earlier call left it), and then
 * holds the prompt and every emitted token but the last.
 *
 * False on a bad argument, a HIP error or a full context; the tokens emitted until then stand.
 */
[[nodiscard]] bool rf_qwen4_spec_generate(struct rf_qwen4_forward *f, const int32_t *prompt,
                                          size_t n_prompt, uint32_t steps, uint32_t n_draft,
                                          float p_min, rf_emit_fn emit, void *ctx,
                                          struct rf_spec_stats *stats);

/*
 * The same with a sampler (logits: RF_QWEN4_BATCH_MAX x RF_QWEN4_VOCAB floats): the tokens of
 * plain decoding with it.
 */
[[nodiscard]] bool rf_qwen4_spec_sample(struct rf_qwen4_forward *f, const int32_t *prompt,
                                        size_t n_prompt, uint32_t steps, uint32_t n_draft,
                                        float p_min, const struct rf_spec_sampler *sampler,
                                        rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats);

#endif

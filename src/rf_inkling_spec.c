// cppcheck-suppress-file constParameterCallback
#include "rf_inkling_spec.h"

#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_ops.h"
#include "rf_sample.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

static_assert(RF_BATCH_MAX + 0 <= RF_SPEC_BATCH_MAX + 0 &&
                  RF_INKLING_DRAFT_BLOCK + 0 <= RF_BATCH_MAX + 0,
              "a round must fit in one batch");

static bool sync_drafter(struct rf_inkling_spec *k)
{
    if (k->d == nullptr) {
        return true;
    }
    if (rf_inkling_forward_position(k->f) == 0) {
        rf_inkling_draft_reset(k->d);
        return true;
    }
    return rf_inkling_draft_position(k->d) == rf_inkling_forward_position(k->f);
}

bool rf_inkling_spec_prompt(struct rf_inkling_spec *k, const int32_t *tokens, size_t n_tokens,
                            float *logits, int32_t *next)
{
    if (!sync_drafter(k) || n_tokens == 0) {
        return false;
    }
    for (size_t at = 0; at < n_tokens;) {
        const size_t left = n_tokens - at;
        const uint32_t n = left < RF_INKLING_PREFILL_MAX ? (uint32_t)left : RF_INKLING_PREFILL_MAX;
        const bool last = n == left;
        if (!rf_inkling_forward_prefill(k->f, tokens + at, n, last ? logits : nullptr,
                                        last ? next : nullptr)) {
            return false;
        }
        if (k->d != nullptr &&
            !rf_inkling_draft_inject(k->d, rf_inkling_forward_features(k->f), n)) {
            return false;
        }
        at += n;
    }
    return true;
}

bool rf_inkling_spec_embd(struct rf_inkling_spec *k, const float *embd, size_t n_rows,
                          float *logits, int32_t *next)
{
    if (!sync_drafter(k) || embd == nullptr || n_rows == 0) {
        return false;
    }
    for (size_t at = 0; at < n_rows;) {
        const size_t left = n_rows - at;
        const uint32_t n = left < RF_INKLING_PREFILL_MAX ? (uint32_t)left : RF_INKLING_PREFILL_MAX;
        const bool last = n == left;
        if (!rf_inkling_forward_embd(k->f, embd + at * RF_INKLING_HIDDEN, n,
                                     last ? logits : nullptr, last ? next : nullptr)) {
            return false;
        }
        if (k->d != nullptr &&
            !rf_inkling_draft_inject(k->d, rf_inkling_forward_features(k->f), n)) {
            return false;
        }
        at += n;
    }
    return true;
}

static bool draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                  uint32_t *made)
{
    const struct rf_inkling_spec *k = ctx;
    return rf_inkling_draft_block(k->d, next, most, p_min, drafts, made);
}

static bool draft_sample(void *ctx, int32_t next, uint32_t most, float p_min,
                         const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                         int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    const struct rf_inkling_spec *k = ctx;
    return rf_inkling_draft_block_sample(k->d, next, most, p_min, sp, uniform, rng_ctx, drafts,
                                         dists, made);
}

static bool batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    const struct rf_inkling_spec *k = ctx;
    return rf_inkling_forward_batch(k->f, tokens, n, logits, picks);
}

/* The target goes back to the tokens kept, and the drafter (if any) takes their features. */
static bool keep(void *ctx, uint32_t kept, uint32_t n)
{
    const struct rf_inkling_spec *k = ctx;
    return (kept == n || rf_inkling_forward_rewind(k->f, kept)) &&
           (k->d == nullptr ||
            rf_inkling_draft_inject(k->d, rf_inkling_forward_features(k->f), kept));
}

static bool feed(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    return rf_inkling_spec_prompt(ctx, tokens, n, logits, next);
}

bool rf_inkling_spec_model(struct rf_inkling_spec *k, struct rf_spec_model *m)
{
    *m = (struct rf_spec_model){.ctx = k,
                                .vocab = RF_INKLING_VOCAB,
                                .n_draft_max = RF_INKLING_DRAFT_BLOCK - 1,
                                .prompt = feed,
                                .draft = draft,
                                .draft_sample = draft_sample,
                                .batch = batch,
                                .keep = keep};
    return k->d != nullptr && rf_inkling_forward_features(k->f) != nullptr;
}

bool rf_inkling_lookup_spec_model(struct rf_inkling_spec *k, struct rf_spec_model *m)
{
    *m = (struct rf_spec_model){.ctx = k,
                                .vocab = RF_INKLING_VOCAB,
                                .n_draft_max = RF_BATCH_MAX - 1,
                                .prompt = feed,
                                .draft = nullptr,
                                .batch = batch,
                                .keep = keep};
    return k->f != nullptr;
}

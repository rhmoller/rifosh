#include "rf_nemochonk_spec.h"

#include "rf_nemochonk.h"
#include "rf_nemochonk_forward.h"
#include "rf_ops.h"
#include "rf_sample.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

static_assert(RF_NEMOCHONK_DRAFT_MAX + 1 <= RF_BATCH_MAX + 0 &&
              RF_BATCH_MAX + 0 <= RF_SPEC_BATCH_MAX + 0);

static bool feed(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    return rf_nemochonk_forward_prompt(ctx, tokens, n, logits, next);
}

static bool draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                  uint32_t *made)
{
    return rf_nemochonk_forward_draft(ctx, next, most, p_min, drafts, made);
}

static bool draft_sample(void *ctx, int32_t next, uint32_t most, float p_min,
                         const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                         int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    return rf_nemochonk_forward_draft_sample(ctx, next, most, p_min, sp, uniform, rng_ctx, drafts,
                                             dists, made);
}

static bool batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    return rf_nemochonk_forward_batch(ctx, tokens, n, logits, picks);
}

static bool keep(void *ctx, uint32_t kept, uint32_t n)
{
    return kept == n || rf_nemochonk_forward_rewind(ctx, kept);
}

bool rf_nemochonk_spec_model(struct rf_nemochonk_forward *f, struct rf_spec_model *m)
{
    *m = (struct rf_spec_model){.ctx = f,
                                .vocab = RF_NEMOCHONK_VOCAB,
                                .n_draft_max = RF_NEMOCHONK_DRAFT_MAX,
                                .prompt = feed,
                                .draft = draft,
                                .draft_sample = draft_sample,
                                .batch = batch,
                                .keep = keep};
    return rf_nemochonk_forward_drafts(f);
}

bool rf_nemochonk_lookup_spec_model(struct rf_nemochonk_forward *f, struct rf_spec_model *m)
{
    *m = (struct rf_spec_model){.ctx = f,
                                .vocab = RF_NEMOCHONK_VOCAB,
                                .n_draft_max = RF_BATCH_MAX - 1,
                                .prompt = feed,
                                .draft = nullptr,
                                .batch = batch,
                                .keep = keep};
    return f != nullptr;
}

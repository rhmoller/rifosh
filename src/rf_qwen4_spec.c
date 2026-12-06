#include "rf_qwen4_spec.h"

#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

static_assert(RF_QWEN4_BATCH_MAX + 0 == RF_SPEC_BATCH_MAX + 0);

static bool feed(void *ctx, const int32_t *tokens, size_t n, float *logits, int32_t *next)
{
    return rf_qwen4_forward_prompt(ctx, tokens, n, logits, next);
}

static bool draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                  uint32_t *made)
{
    return rf_qwen4_forward_draft(ctx, next, most, p_min, drafts, made);
}

static bool batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    return rf_qwen4_forward_batch(ctx, tokens, n, logits, picks);
}

static bool keep(void *ctx, uint32_t kept, uint32_t n)
{
    return kept == n || rf_qwen4_forward_rewind(ctx, kept);
}

static bool generate(struct rf_qwen4_forward *f, const int32_t *tokens, size_t n_tokens,
                     uint32_t steps, uint32_t n_draft, float p_min,
                     const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                     struct rf_spec_stats *stats)
{
    const struct rf_spec_model m = {.ctx = f,
                                    .vocab = RF_QWEN4_VOCAB,
                                    .n_draft_max = RF_QWEN4_DRAFT_MAX,
                                    .prompt = feed,
                                    .draft = draft,
                                    .batch = batch,
                                    .keep = keep};
    *stats = (struct rf_spec_stats){0};
    return rf_qwen4_forward_speculates(f) &&
           rf_spec_run(&m, tokens, n_tokens, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

bool rf_qwen4_spec_generate(struct rf_qwen4_forward *f, const int32_t *prompt, size_t n_prompt,
                            uint32_t steps, uint32_t n_draft, float p_min, rf_emit_fn emit,
                            void *ctx, struct rf_spec_stats *stats)
{
    return generate(f, prompt, n_prompt, steps, n_draft, p_min, nullptr, emit, ctx, stats);
}

bool rf_qwen4_spec_sample(struct rf_qwen4_forward *f, const int32_t *prompt, size_t n_prompt,
                          uint32_t steps, uint32_t n_draft, float p_min,
                          const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                          struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    return sampler != nullptr &&
           generate(f, prompt, n_prompt, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

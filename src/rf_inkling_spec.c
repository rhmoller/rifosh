// cppcheck-suppress-file constParameterCallback
#include "rf_inkling_spec.h"

#include "rf_inkling_draft.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_ops.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>

static_assert(RF_BATCH_MAX + 0 == RF_SPEC_BATCH_MAX + 0 &&
                  RF_INKLING_DRAFT_BLOCK + 0 <= RF_BATCH_MAX + 0,
              "a round must fit in one batch");

struct inkling {
    struct rf_inkling_forward *f;
    struct rf_inkling_draft *d;
};

/* The prompt through the target (rf_inkling_forward_prefill), each pass's features into the
 * drafter. */
static bool feed(void *ctx, const int32_t *tokens, size_t n_tokens, float *logits, int32_t *next)
{
    const struct inkling *k = ctx;
    if (rf_inkling_forward_position(k->f) == 0) {
        rf_inkling_draft_reset(k->d);
    } else if (rf_inkling_draft_position(k->d) != rf_inkling_forward_position(k->f)) {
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
        if (!rf_inkling_draft_inject(k->d, rf_inkling_forward_features(k->f), n)) {
            return false;
        }
        at += n;
    }
    return true;
}

static bool draft(void *ctx, int32_t next, uint32_t most, float p_min, int32_t *drafts,
                  uint32_t *made)
{
    const struct inkling *k = ctx;
    return rf_inkling_draft_block(k->d, next, most, p_min, drafts, made);
}

static bool batch(void *ctx, const int32_t *tokens, uint32_t n, float *logits, int32_t *picks)
{
    const struct inkling *k = ctx;
    return rf_inkling_forward_batch(k->f, tokens, n, logits, picks);
}

/* The target goes back to the tokens kept, and the drafter takes their features. */
static bool keep(void *ctx, uint32_t kept, uint32_t n)
{
    const struct inkling *k = ctx;
    return (kept == n || rf_inkling_forward_rewind(k->f, kept)) &&
           rf_inkling_draft_inject(k->d, rf_inkling_forward_features(k->f), kept);
}

static bool run(struct rf_inkling_forward *f, struct rf_inkling_draft *d, const int32_t *prompt,
                size_t n_prompt, uint32_t steps, uint32_t n_draft, float p_min,
                const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                struct rf_spec_stats *stats)
{
    struct inkling k = {.f = f, .d = d};
    const struct rf_spec_model m = {.ctx = &k,
                                    .vocab = RF_INKLING_VOCAB,
                                    .n_draft_max = RF_INKLING_DRAFT_BLOCK - 1,
                                    .prompt = feed,
                                    .draft = draft,
                                    .batch = batch,
                                    .keep = keep};
    *stats = (struct rf_spec_stats){0};
    return rf_inkling_forward_features(f) != nullptr &&
           rf_spec_run(&m, prompt, n_prompt, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

bool rf_inkling_spec_generate(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                              const int32_t *prompt, size_t n_prompt, uint32_t steps,
                              uint32_t n_draft, float p_min, rf_emit_fn emit, void *ctx,
                              struct rf_spec_stats *stats)
{
    return run(f, d, prompt, n_prompt, steps, n_draft, p_min, nullptr, emit, ctx, stats);
}

bool rf_inkling_spec_sample(struct rf_inkling_forward *f, struct rf_inkling_draft *d,
                            const int32_t *prompt, size_t n_prompt, uint32_t steps,
                            uint32_t n_draft, float p_min, const struct rf_spec_sampler *sampler,
                            rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    return sampler != nullptr &&
           run(f, d, prompt, n_prompt, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

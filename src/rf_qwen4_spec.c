#include "rf_qwen4_spec.h"

#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_spec.h"

#include <stddef.h>
#include <stdint.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A round's batch: next, then its drafts. */
struct spec_round {
    int32_t batch[RF_QWEN4_BATCH_MAX];
    uint32_t drafts;
    uint32_t accepted; /* drafts emitted */
    bool stop;
};

/* The model's token after the batch's first `row + 1`: its greedy pick, or the sampler's. */
static int32_t token_after(const struct rf_spec_sampler *sampler, const int32_t *ids, uint32_t row)
{
    return sampler == nullptr
               ? ids[row]
               : sampler->pick(sampler->ctx, sampler->logits + (size_t)row * RF_QWEN4_VOCAB);
}

/*
 * Runs the round's batch through the model and emits the drafts it agrees with, up to `left`.
 * Going on, it keeps them and next and sets next to the model's following token; at a stop
 * (emit said so, or `left` ran out on a draft) it keeps all but the last one emitted, as a stop
 * at next would, and picks no further token.
 */
static bool verify(struct rf_qwen4_forward *f, struct spec_round *r, uint32_t left,
                   const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx, int32_t *next)
{
    int32_t ids[RF_QWEN4_BATCH_MAX] = {0}; /* (not read when a sampler picks) */
    const uint32_t n = r->drafts + 1;
    if (!rf_qwen4_forward_batch(f, r->batch, n, sampler != nullptr ? sampler->logits : nullptr,
                                sampler != nullptr ? nullptr : ids)) {
        return false;
    }
    r->accepted = 0;
    r->stop = false;
    while (!r->stop) {
        const int32_t token = token_after(sampler, ids, r->accepted);
        if (r->accepted == r->drafts || token != r->batch[r->accepted + 1]) {
            *next = token;
            break;
        }
        r->stop = !emit(ctx, token);
        r->accepted++;
        r->stop = r->stop || r->accepted == left;
    }
    const uint32_t keep = r->stop ? r->accepted : r->accepted + 1;
    return keep == n || rf_qwen4_forward_rewind(f, keep);
}

static bool generate(struct rf_qwen4_forward *f, const int32_t *prompt, size_t n_prompt,
                     uint32_t steps, uint32_t n_draft, float p_min,
                     const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                     struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    if (!rf_qwen4_forward_speculates(f) || n_prompt == 0 || n_draft == 0 ||
        n_draft > RF_QWEN4_DRAFT_MAX || !(p_min >= 0.0f && p_min <= 1.0f)) {
        return false;
    }
    const double start = now();
    int32_t next = 0;
    if (!rf_qwen4_forward_prompt(f, prompt, n_prompt,
                                 sampler != nullptr ? sampler->logits : nullptr,
                                 sampler != nullptr ? nullptr : &next)) {
        return false;
    }
    if (sampler != nullptr && steps > 0) {
        next = sampler->pick(sampler->ctx, sampler->logits);
    }
    stats->prompt_seconds = now() - start;
    struct rf_spec_backoff b = {0};
    uint32_t emitted = 0;
    while (emitted < steps) {
        emitted++;
        if (!emit(ctx, next) || emitted == steps) {
            break;
        }
        /* no drafts past the last token wanted (each round adds at least one) */
        const uint32_t most = n_draft < steps - emitted ? n_draft : steps - emitted;
        struct spec_round r = {.batch = {next}};
        if (rf_spec_backoff_ask(&b, stats)) {
            if (!rf_qwen4_forward_draft(f, next, most, p_min, r.batch + 1, &r.drafts)) {
                return false;
            }
            rf_spec_backoff_made(&b, r.drafts);
        }
        if (!verify(f, &r, steps - emitted, sampler, emit, ctx, &next)) {
            return false;
        }
        emitted += r.accepted;
        stats->rounds++;
        stats->drafted += r.drafts;
        stats->accepted += r.accepted;
        if (r.stop) {
            break;
        }
    }
    return true;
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
    return sampler != nullptr && sampler->pick != nullptr && sampler->logits != nullptr &&
           generate(f, prompt, n_prompt, steps, n_draft, p_min, sampler, emit, ctx, stats);
}

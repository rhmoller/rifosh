#include "rf_qwen4_spec.h"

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

/* The prompt in prefill passes; next gets the model's pick after it. */
static bool prefill(struct rf_qwen4_forward *f, const int32_t *prompt, size_t n_prompt,
                    int32_t *next)
{
    for (size_t at = 0; at < n_prompt;) {
        const size_t left = n_prompt - at;
        const uint32_t n = left < RF_QWEN4_PREFILL_MAX ? (uint32_t)left : RF_QWEN4_PREFILL_MAX;
        if (!rf_qwen4_forward_prefill(f, prompt + at, n, nullptr, n == left ? next : nullptr)) {
            return false;
        }
        at += n;
    }
    return true;
}

/* A round's batch: next, then its drafts. */
struct spec_round {
    int32_t batch[RF_QWEN4_BATCH_MAX];
    uint32_t drafts;
    uint32_t accepted; /* drafts emitted */
    bool stop;
};

/*
 * Runs the round's batch through the model and emits the drafts it agrees with, up to `left`.
 * Going on, it keeps them and next and sets next to the model's following token; at a stop
 * (emit said so, or `left` ran out on a draft) it keeps all but the last one emitted, as a stop
 * at next would.
 */
static bool verify(struct rf_qwen4_forward *f, struct spec_round *r, uint32_t left, rf_emit_fn emit,
                   void *ctx, int32_t *next)
{
    int32_t ids[RF_QWEN4_BATCH_MAX];
    const uint32_t n = r->drafts + 1;
    if (!rf_qwen4_forward_batch(f, r->batch, n, nullptr, ids)) {
        return false;
    }
    r->accepted = 0;
    r->stop = false;
    while (r->accepted < r->drafts && r->batch[r->accepted + 1] == ids[r->accepted] && !r->stop) {
        r->stop = !emit(ctx, r->batch[r->accepted + 1]);
        r->accepted++;
        r->stop = r->stop || r->accepted == left;
    }
    const uint32_t keep = r->stop ? r->accepted : r->accepted + 1;
    if (keep < n && !rf_qwen4_forward_rewind(f, keep)) {
        return false;
    }
    *next = ids[r->accepted];
    return true;
}

bool rf_qwen4_spec_generate(struct rf_qwen4_forward *f, const int32_t *prompt, size_t n_prompt,
                            uint32_t steps, uint32_t n_draft, float p_min, rf_emit_fn emit,
                            void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    if (!rf_qwen4_forward_speculates(f) || n_prompt == 0 || n_draft == 0 ||
        n_draft > RF_QWEN4_DRAFT_MAX || !(p_min >= 0.0f && p_min <= 1.0f)) {
        return false;
    }
    const double start = now();
    int32_t next = 0;
    if (!prefill(f, prompt, n_prompt, &next)) {
        return false;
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
        if (!verify(f, &r, steps - emitted, emit, ctx, &next)) {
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

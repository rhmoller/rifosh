#include "rf_spec.h"

#include "rf_draft.h"
#include "rf_forward.h"
#include "rf_model.h"
#include "rf_ops.h"

#include <stddef.h>
#include <stdint.h>
#include <time.h>

/* a round's batch is the last token and its drafts */
static constexpr uint32_t round_most = RF_DRAFT_BLOCK;
static constexpr uint32_t batch_most = RF_BATCH_MAX;
static_assert(round_most <= batch_most, "a round must fit in one batch");

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* The prompt through the target (rf_forward_prefill), each batch's features into the drafter
 * RF_BATCH_MAX tokens at a time. */
static bool prefill(struct rf_forward *f, struct rf_draft *d, const int32_t *prompt,
                    size_t n_prompt, int32_t *next)
{
    for (size_t at = 0; at < n_prompt;) {
        const size_t left = n_prompt - at;
        const uint32_t n = left < RF_PREFILL_MAX ? (uint32_t)left : RF_PREFILL_MAX;
        if (!rf_forward_prefill(f, prompt + at, n, nullptr, n == left ? next : nullptr)) {
            return false;
        }
        for (uint32_t t0 = 0; t0 < n; t0 += RF_BATCH_MAX) {
            const uint32_t tn = n - t0 < RF_BATCH_MAX ? n - t0 : RF_BATCH_MAX;
            if (!rf_draft_inject(d, rf_forward_features(f) + (size_t)t0 * RF_FEATURES * RF_HIDDEN,
                                 tn)) {
                return false;
            }
        }
        at += n;
    }
    return true;
}

/*
 * When to leave the drafter out. After a round whose drafter made nothing, the next rounds do
 * not ask it (on prose such rounds come in runs, and the drafter costs ~4 ms a round even
 * then): 1 miss skips nothing, 2 in a row skip 1 round, 3 skip 2, then 4, up to
 * RF_SPEC_MAX_SKIP.
 */
struct backoff {
    uint32_t misses;
    uint32_t skip;
};

/* This round's drafts after `next` (none while backing off); false on an error. */
static bool draft(struct rf_draft *d, struct backoff *b, int32_t next, uint32_t most, float p_min,
                  int32_t *drafts, uint32_t *k, struct rf_spec_stats *stats)
{
    *k = 0;
    if (b->skip > 0) {
        b->skip--;
        stats->skipped++;
        return true;
    }
    if (!rf_draft_block(d, next, most, p_min, drafts, k)) {
        return false;
    }
    if (*k > 0) {
        b->misses = 0;
    } else if (b->misses < 8) {
        b->misses++;
    }
    const uint32_t skip = b->misses < 2 ? 0 : 1U << (b->misses - 2);
    b->skip = skip < RF_SPEC_MAX_SKIP ? skip : RF_SPEC_MAX_SKIP;
    return true;
}

/*
 * Runs batch = [next, k drafts] through the target and emits the drafts it agrees with, up to
 * `left`; *a is the number emitted. Going on, it keeps them (and next) in the target and the
 * drafter and sets next to the target's following token. At a stop (emit said so, or `left`
 * ran out on a draft: *stop) it keeps all but the last one emitted, as a stop at next would.
 */
static bool verify(struct rf_forward *f, struct rf_draft *d, const int32_t *batch, uint32_t k,
                   uint32_t left, rf_emit_fn emit, void *ctx, uint32_t *a, int32_t *next,
                   bool *stop)
{
    int32_t ids[RF_BATCH_MAX];
    if (!rf_forward_batch(f, batch, k + 1, nullptr, ids)) {
        return false;
    }
    *a = 0;
    *stop = false;
    while (*a < k && batch[*a + 1] == ids[*a] && !*stop) {
        *stop = !emit(ctx, batch[*a + 1]);
        (*a)++;
        *stop = *stop || *a == left;
    }
    const uint32_t keep = *stop ? *a : *a + 1;
    if ((keep < k + 1 && !rf_forward_rewind(f, keep)) ||
        !rf_draft_inject(d, rf_forward_features(f), keep)) {
        return false;
    }
    *next = ids[*a];
    return true;
}

bool rf_spec_generate(struct rf_forward *f, struct rf_draft *d, const int32_t *prompt,
                      size_t n_prompt, uint32_t steps, uint32_t n_draft, float p_min,
                      rf_emit_fn emit, void *ctx, struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    if (n_prompt == 0 || n_draft == 0 || n_draft >= RF_DRAFT_BLOCK ||
        rf_forward_features(f) == nullptr) {
        return false;
    }
    if (rf_forward_position(f) == 0) {
        rf_draft_reset(d);
    } else if (rf_draft_position(d) != rf_forward_position(f)) {
        return false;
    }
    const double start = now();
    int32_t next = 0;
    if (!prefill(f, d, prompt, n_prompt, &next)) {
        return false;
    }
    stats->prompt_seconds = now() - start;
    struct backoff b = {0};
    uint32_t emitted = 0;
    while (emitted < steps) {
        emitted++;
        if (!emit(ctx, next) || emitted == steps) {
            break;
        }
        /* no drafts past the last token wanted (each round adds at least one) */
        const uint32_t most = n_draft < steps - emitted ? n_draft : steps - emitted;
        int32_t batch[RF_BATCH_MAX];
        uint32_t k = 0;
        uint32_t a = 0;
        bool stop = false;
        batch[0] = next;
        if (!draft(d, &b, next, most, p_min, batch + 1, &k, stats) ||
            !verify(f, d, batch, k, steps - emitted, emit, ctx, &a, &next, &stop)) {
            return false;
        }
        emitted += a;
        stats->rounds++;
        stats->drafted += k;
        stats->accepted += a;
        if (stop) {
            break;
        }
    }
    return true;
}

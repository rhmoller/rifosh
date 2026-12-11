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

bool rf_spec_backoff_ask(struct rf_spec_backoff *b, struct rf_spec_stats *stats)
{
    if (b->skip > 0) {
        b->skip--;
        stats->skipped++;
        return false;
    }
    return true;
}

void rf_spec_backoff_made(struct rf_spec_backoff *b, uint32_t made)
{
    if (made > 0) {
        b->misses = 0;
    } else if (b->misses < 8) {
        b->misses++;
    }
    const uint32_t skip = b->misses < 2 ? 0 : 1U << (b->misses - 2);
    b->skip = skip < RF_SPEC_MAX_SKIP ? skip : RF_SPEC_MAX_SKIP;
}

/* A round's batch: next, then its drafts. */
struct spec_round {
    int32_t batch[RF_SPEC_BATCH_MAX];
    uint32_t drafts;
    uint32_t accepted; /* drafts emitted */
    bool stop;
};

/* What a run is given, for its rounds. */
struct spec_run {
    const struct rf_spec_model *m;
    const struct rf_spec_sampler *sampler; /* null: greedy */
    rf_emit_fn emit;
    void *ctx;
};

/* The model's token after the batch's first `row + 1`: its greedy pick, or the sampler's. */
static int32_t token_after(const struct spec_run *run, const int32_t *picks, uint32_t row)
{
    const struct rf_spec_sampler *s = run->sampler;
    return s == nullptr ? picks[row] : s->pick(s->ctx, s->logits + (size_t)row * run->m->vocab);
}

/*
 * Runs the round's batch through the model and emits the drafts it agrees with, up to `left`.
 * Going on, it keeps them and next and sets next to the model's following token; at a stop
 * (emit said so, or `left` ran out on a draft) it keeps all but the last one emitted, as a stop
 * at next would, and picks no further token.
 */
static bool verify(const struct spec_run *run, struct spec_round *r, uint32_t left, int32_t *next)
{
    const struct rf_spec_model *m = run->m;
    const bool sampled = run->sampler != nullptr;
    int32_t picks[RF_SPEC_BATCH_MAX] = {0}; /* (not read when a sampler picks) */
    const uint32_t n = r->drafts + 1;
    if (!m->batch(m->ctx, r->batch, n, sampled ? run->sampler->logits : nullptr,
                  sampled ? nullptr : picks)) {
        return false;
    }
    r->accepted = 0;
    r->stop = false;
    while (!r->stop) {
        const int32_t token = token_after(run, picks, r->accepted);
        if (r->accepted == r->drafts || token != r->batch[r->accepted + 1]) {
            *next = token;
            break;
        }
        r->stop = !run->emit(run->ctx, token);
        r->accepted++;
        r->stop = r->stop || r->accepted == left;
    }
    return m->keep(m->ctx, r->stop ? r->accepted : r->accepted + 1, n);
}

/* The prompt in, and the first token out of it. */
static bool first_token(const struct spec_run *run, const int32_t *prompt, size_t n_prompt,
                        uint32_t steps, int32_t *next)
{
    const struct rf_spec_model *m = run->m;
    if (run->sampler == nullptr) {
        return m->prompt(m->ctx, prompt, n_prompt, nullptr, next);
    }
    if (!m->prompt(m->ctx, prompt, n_prompt, run->sampler->logits, nullptr)) {
        return false;
    }
    if (steps > 0) { /* a pick is a token emitted: none for no steps */
        *next = run->sampler->pick(run->sampler->ctx, run->sampler->logits);
    }
    return true;
}

bool rf_spec_run(const struct rf_spec_model *m, const int32_t *prompt, size_t n_prompt,
                 uint32_t steps, uint32_t n_draft, float p_min,
                 const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                 struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    if (n_prompt == 0 || n_draft == 0 || n_draft > m->n_draft_max || n_draft >= RF_SPEC_BATCH_MAX ||
        !(p_min >= 0.0f && p_min <= 1.0f) ||
        (sampler != nullptr && (sampler->pick == nullptr || sampler->logits == nullptr))) {
        return false;
    }
    const struct spec_run run = {.m = m, .sampler = sampler, .emit = emit, .ctx = ctx};
    const double start = now();
    int32_t next = 0;
    if (!first_token(&run, prompt, n_prompt, steps, &next)) {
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
        /* No draft whose row would not be read: a round emits its kept drafts and the token
         * after them, so steps - emitted - 1 drafts reach the last token wanted. With one
         * token left the round is a plain pass, and the model holds no more than plain
         * decoding has it hold. */
        const uint32_t left = steps - emitted - 1;
        const uint32_t most = n_draft < left ? n_draft : left;
        struct spec_round r = {.batch = {next}};
        if (most == 0) {
            stats->skipped++; /* (a round without the drafter, as stats count them) */
        } else if (rf_spec_backoff_ask(&b, stats)) {
            if (!m->draft(m->ctx, next, most, p_min, r.batch + 1, &r.drafts) || r.drafts > most) {
                return false;
            }
            rf_spec_backoff_made(&b, r.drafts);
        }
        if (!verify(&run, &r, steps - emitted, &next)) {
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

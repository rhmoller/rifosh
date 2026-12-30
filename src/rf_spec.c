#include "rf_spec.h"

#include "rf_lookup.h"
#include "rf_sample.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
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

/*
 * Adaptive draft cap and zero-acceptance backoff for sampled decoding: under sampling a neural
 * drafter can stay confident (high p_min) while the sampler rejects every draft, wasting a
 * full verify batch and host logit copy. Shrinking the draft count to follow rolling acceptance
 * and skipping briefly during zero-acceptance runs avoids losing to plain decoding on high-
 * entropy turns while keeping full draft length on structured/code spans.
 */
struct sampled_policy {
    float ema;
    uint32_t zero_streak;
    uint32_t skip;
};

static uint32_t sampled_cap(const struct sampled_policy *p, uint32_t most)
{
    if (p->ema < 0.4f) {
        return 1;
    }
    const float up = ceilf(p->ema);
    const uint32_t want = (uint32_t)up + 1U;
    return want < most ? want : most;
}

static void sampled_observe(struct sampled_policy *p, uint32_t accepted)
{
    p->ema = 0.75f * p->ema + 0.25f * (float)accepted;
    if (accepted == 0) {
        if (p->zero_streak < 6) {
            p->zero_streak++;
        }
        if (p->zero_streak >= 3) {
            const uint32_t s = 1U << (p->zero_streak - 3U);
            p->skip = s < 4U ? s : 4U;
        }
    } else {
        p->zero_streak = 0;
    }
}

/* A round's batch: next, then its drafts. */
struct spec_round {
    int32_t batch[RF_SPEC_BATCH_MAX];
    int8_t parents[RF_SPEC_BATCH_MAX];
    struct rf_draft_dist dists[RF_SPEC_BATCH_MAX];
    uint32_t drafts;
    uint32_t accepted; /* drafts emitted */
    bool from_lookup;
    bool has_dists;
    bool is_tree;
    bool stop;
};

/* What a run is given, for its rounds. */
struct spec_run {
    const struct rf_spec_model *m;
    const struct rf_spec_sampler *sampler; /* null: greedy */
    rf_emit_fn emit;
    void *ctx;
    struct rf_lookup *lookup; /* null when lookup drafting is off */
};

/* The model's token after the batch's first `row + 1`: its greedy pick, or the sampler's. */
static int32_t token_after(const struct spec_run *run, const int32_t *picks, uint32_t row)
{
    const struct rf_spec_sampler *s = run->sampler;
    return s == nullptr ? picks[row] : s->pick(s->ctx, s->logits + (size_t)row * run->m->vocab);
}

static bool tree_has_branch(const int8_t *parents, uint32_t n)
{
    for (uint32_t i = 1; i < n; i++) {
        if (parents[i] != (int8_t)(i - 1)) {
            return true;
        }
    }
    return false;
}

static uint32_t tree_children(const struct spec_round *r, uint32_t cur, uint32_t n,
                              uint32_t *child_idx, int32_t *child_toks,
                              struct rf_draft_dist *child_dists)
{
    uint32_t nc = 0;
    for (uint32_t k = cur + 1; k < n; k++) {
        if (r->parents[k] == (int8_t)cur) {
            child_idx[nc] = k;
            child_toks[nc] = r->batch[k];
            if (r->has_dists) {
                child_dists[nc] = r->dists[k - 1];
            }
            nc++;
        }
    }
    return nc;
}

static bool verify_tree_step(const struct spec_run *run, const struct spec_round *r,
                             const int32_t *picks, uint32_t cur, uint32_t n, bool reject_sample,
                             int32_t *tok_out, uint32_t *next_node_out, bool *matched_out)
{
    uint32_t child_idx[RF_SPEC_BATCH_MAX];
    int32_t child_toks[RF_SPEC_BATCH_MAX];
    struct rf_draft_dist child_dists[RF_SPEC_BATCH_MAX];
    const uint32_t nc = tree_children(r, cur, n, child_idx, child_toks, child_dists);
    int32_t token = -1;
    int32_t match_j = -1;
    if (reject_sample && nc > 0) {
        float *row = run->sampler->logits + (size_t)cur * run->m->vocab;
        token = run->sampler->verify_tree(run->sampler->ctx, row, child_toks, child_dists, nc,
                                          &match_j);
    } else {
        token = token_after(run, picks, cur);
        for (uint32_t j = 0; j < nc; j++) {
            if (child_toks[j] == token) {
                match_j = (int32_t)j;
                break;
            }
        }
    }
    if (token < 0 || (size_t)token >= run->m->vocab) {
        return false;
    }
    *tok_out = token;
    *matched_out = match_j >= 0;
    if (match_j >= 0) {
        *next_node_out = child_idx[(uint32_t)match_j];
    }
    return true;
}

static bool verify_tree(const struct spec_run *run, struct spec_round *r, uint32_t left,
                        int32_t *next)
{
    const struct rf_spec_model *m = run->m;
    const bool sampled = run->sampler != nullptr;
    int32_t picks[RF_SPEC_BATCH_MAX] = {0};
    const uint32_t n = r->drafts + 1;
    if (!m->batch_tree(m->ctx, r->batch, r->parents, n, sampled ? run->sampler->logits : nullptr,
                       sampled ? nullptr : picks)) {
        return false;
    }
    r->accepted = 0;
    r->stop = false;
    const bool reject_sample = sampled && r->has_dists && run->sampler->verify_tree != nullptr;
    uint32_t path[RF_SPEC_BATCH_MAX] = {0};
    uint32_t cur = 0;
    while (!r->stop) {
        int32_t token = -1;
        uint32_t next_node = 0;
        bool matched = false;
        if (!verify_tree_step(run, r, picks, cur, n, reject_sample, &token, &next_node, &matched)) {
            return false;
        }
        if (!matched) {
            *next = token;
            break;
        }
        if (run->lookup != nullptr) {
            rf_lookup_push(run->lookup, token);
        }
        r->stop = !run->emit(run->ctx, token);
        r->accepted++;
        path[r->accepted] = next_node;
        cur = next_node;
        r->stop = r->stop || r->accepted == left;
    }
    return m->keep_tree(m->ctx, path, r->stop ? r->accepted : r->accepted + 1, n);
}

static bool verify_linear_outputs(const struct spec_run *run, struct spec_round *r, uint32_t left,
                                  float *logits, const int32_t *picks, int32_t *next)
{
    const struct rf_spec_model *m = run->m;
    const bool sampled = run->sampler != nullptr;
    r->accepted = 0;
    r->stop = false;
    const bool reject_sample = sampled && r->has_dists && run->sampler->verify != nullptr;
    while (!r->stop) {
        int32_t token = -1;
        bool accept = false;
        if (reject_sample && r->accepted < r->drafts) {
            float *row = logits + (size_t)r->accepted * m->vocab;
            token = run->sampler->verify(run->sampler->ctx, row, r->batch[r->accepted + 1],
                                         &r->dists[r->accepted], &accept);
        } else {
            token = sampled ? run->sampler->pick(run->sampler->ctx,
                                                 logits + (size_t)r->accepted * m->vocab)
                            : picks[r->accepted];
            accept = r->accepted < r->drafts && token == r->batch[r->accepted + 1];
        }
        if (token < 0 || (size_t)token >= m->vocab) {
            return false;
        }
        if (!accept) {
            *next = token;
            break;
        }
        if (run->lookup != nullptr) {
            rf_lookup_push(run->lookup, token);
        }
        r->stop = !run->emit(run->ctx, token);
        r->accepted++;
        r->stop = r->stop || r->accepted == left;
    }
    return true;
}

/*
 * Runs the round's batch through the model and emits the drafts it agrees with, up to `left`.
 * Going on, it keeps them and next and sets next to the model's following token; at a stop
 * (emit said so, or `left` ran out on a draft) it keeps all but the last one emitted, as a stop
 * at next would, and picks no further token.
 */
static bool verify(const struct spec_run *run, struct spec_round *r, uint32_t left, int32_t *next)
{
    if (r->is_tree) {
        return verify_tree(run, r, left, next);
    }
    const struct rf_spec_model *m = run->m;
    const bool sampled = run->sampler != nullptr;
    int32_t picks[RF_SPEC_BATCH_MAX] = {0}; /* (not read when a sampler picks) */
    const uint32_t n = r->drafts + 1;
    if (!m->batch(m->ctx, r->batch, n, sampled ? run->sampler->logits : nullptr,
                  sampled ? nullptr : picks)) {
        return false;
    }
    if (!verify_linear_outputs(run, r, left, sampled ? run->sampler->logits : nullptr, picks,
                               next)) {
        return false;
    }
    return m->keep(m->ctx, r->stop ? r->accepted : r->accepted + 1, n);
}

/* The prompt in, and the first token out of it. */
static bool first_token(const struct spec_run *run, const int32_t *prompt, size_t n_prompt,
                        uint32_t steps, int32_t *next)
{
    const struct rf_spec_model *m = run->m;
    if (run->sampler == nullptr) {
        if (!m->prompt(m->ctx, prompt, n_prompt, nullptr, next)) {
            return false;
        }
        return steps == 0 || (*next >= 0 && (size_t)*next < m->vocab);
    }
    if (!m->prompt(m->ctx, prompt, n_prompt, run->sampler->logits, nullptr)) {
        return false;
    }
    if (steps > 0) { /* a pick is a token emitted: none for no steps */
        *next = run->sampler->pick(run->sampler->ctx, run->sampler->logits);
        return *next >= 0 && (size_t)*next < m->vocab;
    }
    return true;
}

struct draft_state {
    struct rf_spec_backoff backoff;
    struct sampled_policy sampled;
    uint32_t lookup_misses;
    uint32_t lookup_skip;
};

static bool try_lookup_drafts(const struct spec_run *run, struct draft_state *ds, uint32_t most,
                              uint32_t lookup_most, bool has_neural, bool use_reject,
                              struct spec_round *r)
{
    if (run->lookup == nullptr) {
        return false;
    }
    if (ds->lookup_skip > 0) {
        ds->lookup_skip--;
        return false;
    }
    uint32_t min_match = 3U;
    uint32_t cap = most;
    uint32_t min_drafts = 1U;
    if (has_neural) {
        min_match = use_reject ? 6U : 5U;
        cap = lookup_most;
        /* Only preempt a neural drafter when lookup can supply a substantial continuation; on
         * dense cheap_verify models (e.g. Muse DFlash-2), short lookup hits waste a full-width
         * verify pass and bypass neural rejection sampling. */
        const uint32_t neural_min = run->m->cheap_verify ? 6U : 3U;
        min_drafts = cap < neural_min ? cap : neural_min;
    }
    uint32_t match_len = 0;
    const uint32_t got = rf_lookup_propose(run->lookup, cap, min_match, r->batch + 1, &match_len);
    if (got < min_drafts) {
        return false;
    }
    uint32_t use = got;
    if (!run->m->cheap_verify && has_neural) {
        /* Stay inside single-pass dense + single-group MoE (T <= 7, 4.95 ms/tok sweet spot):
         * incidental 5-6 token hits cap at 5 drafts (T=6); strong verbatim spans (>= 7 token
         * suffix) burst to 6 drafts (T=7) without crossing the T=9 double-dense-read cliff. */
        const uint32_t len_cap = match_len >= 7U ? 6U : 5U;
        if (use > len_cap) {
            use = len_cap;
        }
    }
    r->drafts = use;
    r->from_lookup = true;
    return true;
}

static bool call_neural_draft(const struct spec_run *run, uint32_t ask, float p_min, bool use_tree,
                              bool use_reject, struct spec_round *r)
{
    const struct rf_spec_sampler *sp = run->sampler;
    const float sample_p_min = run->m->cheap_verify ? 0.0f : p_min;
    if (use_tree) {
        r->parents[0] = -1;
        const bool ok = run->m->draft_tree(
            run->m->ctx, r->batch[0], ask, sp != nullptr ? sample_p_min : p_min,
            sp != nullptr ? &sp->p : nullptr, sp != nullptr ? sp->uniform : nullptr,
            sp != nullptr ? sp->ctx : nullptr, r->batch + 1, r->parents + 1,
            sp != nullptr ? r->dists : nullptr, &r->drafts);
        r->is_tree = ok && r->drafts > 0 && tree_has_branch(r->parents, r->drafts + 1);
        return ok;
    }
    if (use_reject) {
        return run->m->draft_sample(run->m->ctx, r->batch[0], ask, sample_p_min, &sp->p,
                                    sp->uniform, sp->ctx, r->batch + 1, r->dists, &r->drafts);
    }
    return run->m->draft(run->m->ctx, r->batch[0], ask, p_min, r->batch + 1, &r->drafts);
}

/* Proposes drafts for r->batch[0], preferring strong suffix-lookup matches when enabled, then
 * falling back to m->draft with backoff and (when sampled) adaptive draft length. */
static bool propose_drafts(const struct spec_run *run, struct draft_state *ds, uint32_t most,
                           uint32_t lookup_most, float p_min, bool allow_tree, struct spec_round *r,
                           struct rf_spec_stats *stats)
{
    if (most == 0) {
        stats->skipped++;
        return true;
    }
    const struct rf_spec_sampler *sp = run->sampler;
    const bool has_tree_ops = allow_tree && run->m->draft_tree != nullptr &&
                              run->m->batch_tree != nullptr && run->m->keep_tree != nullptr;
    const bool can_sample_tree =
        sp != nullptr && sp->verify_tree != nullptr && sp->uniform != nullptr;
    const bool use_tree = has_tree_ops && (sp == nullptr || can_sample_tree);
    const bool use_reject = sp != nullptr && sp->verify != nullptr && sp->uniform != nullptr &&
                            (run->m->draft_sample != nullptr || use_tree);
    const bool has_neural = use_tree || use_reject || run->m->draft != nullptr;
    if (try_lookup_drafts(run, ds, most, lookup_most, has_neural, use_reject, r)) {
        return true;
    }
    if (!has_neural) {
        stats->skipped++;
        return true;
    }
    const bool adapt_sampled = sp != nullptr && !run->m->cheap_verify;
    if (adapt_sampled && ds->sampled.skip > 0) {
        ds->sampled.skip--;
        stats->skipped++;
        return true;
    }
    if (!rf_spec_backoff_ask(&ds->backoff, stats)) {
        return true;
    }
    const uint32_t ask = adapt_sampled ? sampled_cap(&ds->sampled, most) : most;
    if (!call_neural_draft(run, ask, p_min, use_tree, use_reject, r) || r->drafts > ask) {
        return false;
    }
    r->has_dists = use_reject && r->drafts > 0;
    rf_spec_backoff_made(&ds->backoff, r->drafts);
    return true;
}

static void record_round(const struct spec_run *run, struct draft_state *ds,
                         const struct spec_round *r, struct rf_spec_stats *stats)
{
    stats->rounds++;
    stats->drafted += r->drafts;
    stats->accepted += r->accepted;
    if (r->from_lookup) {
        stats->lookup_drafted += r->drafts;
        stats->lookup_accepted += r->accepted;
        if (r->accepted > 0) {
            ds->lookup_misses = 0;
        } else if (run->m->draft != nullptr || run->m->draft_sample != nullptr) {
            if (ds->lookup_misses < 4U) {
                ds->lookup_misses++;
            }
            ds->lookup_skip = 1U << ds->lookup_misses;
        }
    } else if (run->sampler != nullptr && !run->m->cheap_verify && r->drafts > 0) {
        sampled_observe(&ds->sampled, r->accepted);
    }
}

static bool valid_spec_args(const struct rf_spec_model *m, size_t n_prompt, uint32_t n_draft,
                            float p_min, const struct rf_spec_sampler *sampler)
{
    if (n_prompt == 0 || n_draft == 0 || n_draft > m->n_draft_max || n_draft >= RF_SPEC_BATCH_MAX) {
        return false;
    }
    if (!(p_min >= 0.0f && p_min <= 1.0f)) {
        return false;
    }
    return sampler == nullptr || (sampler->pick != nullptr && sampler->logits != nullptr);
}

static bool spec_decode_loop(const struct spec_run *run, int32_t next, uint32_t steps,
                             uint32_t n_draft, float p_min, struct rf_spec_stats *stats)
{
    struct draft_state ds = {.sampled = {.ema = n_draft < 3U ? (float)n_draft : 3.0f}};
    uint32_t emitted = 0;
    while (emitted < steps) {
        rf_lookup_push(run->lookup, next);
        emitted++;
        if (!run->emit(run->ctx, next) || emitted == steps) {
            return true;
        }
        const uint32_t left = steps - emitted - 1;
        const uint32_t most = n_draft < left ? n_draft : left;
        /* Strong suffix-lookup hits (>= 5 matching tokens) skip the neural drafter entirely, so
         * let them burst up to n_draft_max (gated by suffix match_len in try_lookup_drafts on
         * MoE models, and unconditionally on dense cheap_verify models). */
        const uint32_t lookup_cap = run->m->n_draft_max;
        const uint32_t lookup_most = lookup_cap < left ? lookup_cap : left;
        struct spec_round r = {.batch = {next}};
        if (!propose_drafts(run, &ds, most, lookup_most, p_min, true, &r, stats) ||
            !verify(run, &r, steps - emitted, &next)) {
            return false;
        }
        emitted += r.accepted;
        record_round(run, &ds, &r, stats);
        if (r.stop) {
            return true;
        }
    }
    return true;
}

bool rf_spec_run(const struct rf_spec_model *m, const int32_t *prompt, size_t n_prompt,
                 uint32_t steps, uint32_t n_draft, float p_min,
                 const struct rf_spec_sampler *sampler, rf_emit_fn emit, void *ctx,
                 struct rf_spec_stats *stats)
{
    *stats = (struct rf_spec_stats){0};
    if (!valid_spec_args(m, n_prompt, n_draft, p_min, sampler)) {
        return false;
    }
    struct rf_lookup lookup = {0};
    const bool use_lookup =
        m->lookup_tokens != nullptr || (m->draft == nullptr && m->draft_sample == nullptr);
    if (use_lookup) {
        const int32_t *seed = m->lookup_tokens != nullptr ? m->lookup_tokens : prompt;
        const size_t n_seed = m->lookup_tokens != nullptr ? m->n_lookup_tokens : n_prompt;
        if (!rf_lookup_init(&lookup, seed, n_seed)) {
            return false;
        }
    }
    const struct spec_run run = {.m = m,
                                 .sampler = sampler,
                                 .emit = emit,
                                 .ctx = ctx,
                                 .lookup = use_lookup ? &lookup : nullptr};
    const double start = now();
    int32_t next = 0;
    if (!first_token(&run, prompt, n_prompt, steps, &next)) {
        rf_lookup_free(&lookup);
        return false;
    }
    stats->prompt_seconds = now() - start;
    const bool ok = spec_decode_loop(&run, next, steps, n_draft, p_min, stats);
    rf_lookup_free(&lookup);
    return ok;
}

/* ---------------------------------------------------------------- stateful stepper */

struct rf_spec_stepper {
    struct rf_spec_model m;
    struct rf_spec_sampler sampler;
    bool has_sampler;
    rf_emit_fn emit;
    void *ctx;
    struct rf_spec_stats *stats;
    struct rf_lookup lookup;
    bool use_lookup;
    struct draft_state ds;
    struct spec_round cur;
    uint32_t steps;
    uint32_t emitted;
    uint32_t n_draft;
    float p_min;
    int32_t next;
    bool done;
};

static struct spec_run stepper_run(struct rf_spec_stepper *st)
{
    return (struct spec_run){.m = &st->m,
                             .sampler = st->has_sampler ? &st->sampler : nullptr,
                             .emit = st->emit,
                             .ctx = st->ctx,
                             .lookup = st->use_lookup ? &st->lookup : nullptr};
}

bool rf_spec_stepper_create(const struct rf_spec_model *m, uint32_t steps, uint32_t n_draft,
                            float p_min, const struct rf_spec_sampler *sampler, rf_emit_fn emit,
                            void *ctx, struct rf_spec_stats *stats, int32_t first_tok,
                            struct rf_spec_stepper **out)
{
    *out = nullptr;
    if (m == nullptr || stats == nullptr || emit == nullptr || steps == 0 ||
        !valid_spec_args(m, 1, n_draft, p_min, sampler)) {
        return false;
    }
    struct rf_spec_stepper *st = calloc(1, sizeof *st);
    if (st == nullptr) {
        return false;
    }
    st->m = *m;
    if (sampler != nullptr) {
        st->sampler = *sampler;
        st->has_sampler = true;
    }
    st->emit = emit;
    st->ctx = ctx;
    st->stats = stats;
    st->steps = steps;
    st->emitted = 1; /* first_tok was already emitted by the caller */
    st->n_draft = n_draft;
    st->p_min = p_min;
    st->next = first_tok;
    st->done = st->emitted >= st->steps;
    st->ds.sampled.ema = n_draft < 3U ? (float)n_draft : 3.0f;
    st->use_lookup =
        m->lookup_tokens != nullptr || (m->draft == nullptr && m->draft_sample == nullptr);
    if (st->use_lookup) {
        const int32_t *seed = m->lookup_tokens != nullptr ? m->lookup_tokens : &first_tok;
        const size_t n_seed = m->lookup_tokens != nullptr ? m->n_lookup_tokens : 0;
        if (!rf_lookup_init(&st->lookup, seed, n_seed)) {
            free(st);
            return false;
        }
        rf_lookup_push(&st->lookup, first_tok);
    }
    *out = st;
    return true;
}

void rf_spec_stepper_free(struct rf_spec_stepper *st)
{
    if (st == nullptr) {
        return;
    }
    if (st->use_lookup) {
        rf_lookup_free(&st->lookup);
    }
    free(st);
}

static void stepper_emit_bonus(struct rf_spec_stepper *st)
{
    if (st->use_lookup) {
        rf_lookup_push(&st->lookup, st->next);
    }
    st->emitted++;
    if (!st->emit(st->ctx, st->next) || st->emitted >= st->steps) {
        st->done = true;
    }
}

bool rf_spec_stepper_round(struct rf_spec_stepper *st, bool *done_out)
{
    if (st->done) {
        *done_out = true;
        return true;
    }
    const struct spec_run run = stepper_run(st);
    const uint32_t left = st->steps - st->emitted - 1;
    const uint32_t most = st->n_draft < left ? st->n_draft : left;
    const uint32_t lookup_most = st->m.n_draft_max < left ? st->m.n_draft_max : left;
    struct spec_round r = {.batch = {st->next}};
    if (!propose_drafts(&run, &st->ds, most, lookup_most, st->p_min, true, &r, st->stats) ||
        !verify(&run, &r, st->steps - st->emitted, &st->next)) {
        return false;
    }
    st->emitted += r.accepted;
    record_round(&run, &st->ds, &r, st->stats);
    if (r.stop) {
        st->done = true;
    } else {
        stepper_emit_bonus(st);
    }
    *done_out = st->done;
    return true;
}

bool rf_spec_stepper_propose_linear(struct rf_spec_stepper *st, uint32_t max_drafts,
                                    int32_t *tokens_out, uint32_t *n_out)
{
    st->cur = (struct spec_round){.batch = {st->next}};
    if (!st->done && max_drafts > 0 && st->emitted < st->steps) {
        const struct spec_run run = stepper_run(st);
        const uint32_t left = st->steps - st->emitted - 1;
        uint32_t most = st->n_draft < left ? st->n_draft : left;
        if (most > max_drafts) {
            most = max_drafts;
        }
        uint32_t lookup_most = st->m.n_draft_max < left ? st->m.n_draft_max : left;
        if (lookup_most > max_drafts) {
            lookup_most = max_drafts;
        }
        if (!propose_drafts(&run, &st->ds, most, lookup_most, st->p_min, false, &st->cur,
                            st->stats)) {
            return false;
        }
    } else if (!st->done && max_drafts == 0) {
        st->stats->skipped++;
    }
    const uint32_t n = st->cur.drafts + 1;
    memcpy(tokens_out, st->cur.batch, (size_t)n * sizeof *tokens_out);
    *n_out = n;
    return true;
}

bool rf_spec_stepper_commit_linear(struct rf_spec_stepper *st, float *logits, const int32_t *picks,
                                   bool *done_out)
{
    if (st->done) {
        *done_out = true;
        return true;
    }
    const struct spec_run run = stepper_run(st);
    struct spec_round *r = &st->cur;
    const uint32_t n = r->drafts + 1;
    if (!verify_linear_outputs(&run, r, st->steps - st->emitted, logits, picks, &st->next)) {
        return false;
    }
    if (!st->m.keep(st->m.ctx, r->stop ? r->accepted : r->accepted + 1, n)) {
        return false;
    }
    st->emitted += r->accepted;
    record_round(&run, &st->ds, r, st->stats);
    if (r->stop) {
        st->done = true;
    } else {
        stepper_emit_bonus(st);
    }
    *done_out = st->done;
    return true;
}

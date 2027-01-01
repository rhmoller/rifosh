/*
 * Continuous-batching request scheduler (rf_server_internal.h).
 * Runs up to m->n_slots concurrent requests on the active model:
 * - Single active request: full speculative decoding (1 round per tick so new requests admit
 *   within one round with zero single-user regression).
 * - Multiple active requests: batches decoding slots into a single rf_engine_step_batch() pass
 *   (with concurrent linear speculative verification where budget allows) and interleaves
 *   chunked WMMA prefills with decode ticks so active streams never stall.
 */
#include "rf_server_internal.h"

#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_json.h"
#include "rf_sample.h"
#include "rf_spec.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool logits_finite(const float *logits, uint32_t vocab)
{
    if (logits == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < vocab; i++) {
        if (!isfinite(logits[i])) {
            return false;
        }
    }
    return true;
}

static bool req_is_greedy(const struct generation *g)
{
    return rf_sampler_greedy(&g->sampler) && g->constraint == nullptr;
}

/* Returns finite <= 0 LM-head screening margin for unconstrained min_p-only sampling, 0.0f for
 * greedy argmax, or NAN when full logits are needed. */
static float req_screen_margin(const struct generation *g)
{
    if (req_is_greedy(g)) {
        return 0.0f;
    }
    if (g->constraint != nullptr) {
        return NAN;
    }
    const struct rf_sample_params sp = g->sampler.p;
    if (sp.temperature > 0.0f && sp.min_p > 0.0f && sp.min_p <= 1.0f && sp.top_p >= 1.0f &&
        sp.top_k == 0 && sp.presence_penalty == 0.0f && sp.frequency_penalty == 0.0f) {
        return logf(sp.min_p) - 1e-2f;
    }
    return NAN;
}

static void sync_activity(struct server *s)
{
    if (s->n_active == 0) {
        s->act = (struct server_activity){.slot = -1};
        return;
    }
    const struct active_req *r = s->active[0];
    const struct generation *g = &r->g;
    enum server_state st = SRV_STATE_PREFILLING;
    if (r->phase == REQ_PHASE_ENCODE) {
        st = SRV_STATE_ENCODING;
    } else if (r->phase == REQ_PHASE_DECODE) {
        st = SRV_STATE_GENERATING;
    }
    s->act.state = st;
    s->act.slot = g->slot != UINT32_MAX ? (int32_t)g->slot : -1;
    s->act.prompt_tokens = g->n_prompt;
    s->act.cached_tokens = g->n_reused;
    s->act.prefill_done = r->phase == REQ_PHASE_DECODE ? g->n_prompt : r->prefill_pos;
    s->act.prefill_total = g->n_prompt;
    s->act.prefill_seconds = g->prompt_seconds;
    s->act.generated_tokens = g->n_generated;
    s->act.decode_started = r->decode_started;
    s->act.drafted = g->drafted;
    s->act.spec_rounds = g->spec_stats.rounds;
    s->act.spec_accepted = g->spec_stats.accepted;
    (void)snprintf(s->act.model, sizeof s->act.model, "%s", r->m->id);
    if (r->c != nullptr) {
        (void)snprintf(s->act.endpoint, sizeof s->act.endpoint, "%s", r->c->what);
    }
}

/* rf_emit_fn shared by plain decode, single-user speculate, and batched speculate. */
static bool rf_srv_sched_emit_token(void *ctx, int32_t token)
{
    struct active_req *r = ctx;
    struct generation *g = &r->g;
    g->seq[g->n_prompt + g->n_generated++] = token;
    if (g->n_generated == 1) {
        r->decode_started = rf_srv_now();
    }
    if (rf_srv_stopping() || (r->c != nullptr && r->c->gone)) {
        r->stopped = true;
        return false;
    }
    r->s->m = r->m;
    const bool more = g->on_token(g->ctx, token);
    if (more && g->n_generated == g->max_tokens) {
        g->length = true;
        return false;
    }
    return more;
}

static const struct rf_sparse_logits *sparse_for_row(const struct model *m, const float *logits)
{
    if (m == nullptr || m->sparse_logits == nullptr || m->logits == nullptr || logits == nullptr ||
        m->e.vocab == 0 || logits < m->logits) {
        return nullptr;
    }
    const size_t diff = (size_t)(logits - m->logits);
    if (diff % m->e.vocab != 0) {
        return nullptr;
    }
    const size_t row = diff / m->e.vocab;
    if (row >= m->logits_rows || m->sparse_logits[row].count == 0) {
        return nullptr;
    }
    return &m->sparse_logits[row];
}

static void clear_sparse_logits(struct model *m)
{
    if (m == nullptr || m->sparse_logits == nullptr) {
        return;
    }
    for (size_t i = 0; i < m->logits_rows; i++) {
        m->sparse_logits[i].count = 0;
    }
}

static int32_t pick_from_logits(void *ctx, float *logits)
{
    struct active_req *r = ctx;
    struct generation *g = &r->g;
    if (g->constraint == nullptr) {
        const struct rf_sparse_logits *sp = sparse_for_row(r->m, logits);
        if (sp != nullptr) {
            const int32_t token = rf_sample_sparse(&g->sampler, sp);
            if (token >= 0) {
                rf_sampler_accept(&g->sampler, token);
            }
            return token;
        }
    }
    if (!logits_finite(logits, r->m->e.vocab)) {
        return -1;
    }
    rf_constraint_mask(g->constraint, logits);
    const int32_t token = rf_sample(&g->sampler, logits);
    rf_sampler_accept(&g->sampler, token);
    rf_constraint_accept(g->constraint, token);
    return token;
}

static int32_t verify_draft(void *ctx, float *logits, int32_t draft, const struct rf_draft_dist *q,
                            bool *accepted)
{
    struct active_req *r = ctx;
    struct generation *g = &r->g;
    if (g->constraint == nullptr) {
        const struct rf_sparse_logits *sp = sparse_for_row(r->m, logits);
        if (sp != nullptr) {
            const int32_t token = rf_sample_verify_sparse(&g->sampler, sp, draft, q, accepted);
            if (token >= 0) {
                rf_sampler_accept(&g->sampler, token);
            }
            return token;
        }
    }
    if (!logits_finite(logits, r->m->e.vocab)) {
        return -1;
    }
    rf_constraint_mask(g->constraint, logits);
    const int32_t token = rf_sample_verify(&g->sampler, logits, draft, q, accepted);
    rf_sampler_accept(&g->sampler, token);
    rf_constraint_accept(g->constraint, token);
    return token;
}

static int32_t verify_draft_tree(void *ctx, float *logits, const int32_t *drafts,
                                 const struct rf_draft_dist *qs, uint32_t n_drafts,
                                 int32_t *accepted_index)
{
    struct active_req *r = ctx;
    struct generation *g = &r->g;
    if (g->constraint == nullptr) {
        const struct rf_sparse_logits *sp = sparse_for_row(r->m, logits);
        if (sp != nullptr) {
            const int32_t token =
                rf_sample_verify_tree_sparse(&g->sampler, sp, drafts, qs, n_drafts, accepted_index);
            if (token >= 0) {
                rf_sampler_accept(&g->sampler, token);
            }
            return token;
        }
    }
    if (!logits_finite(logits, r->m->e.vocab)) {
        return -1;
    }
    rf_constraint_mask(g->constraint, logits);
    const int32_t token =
        rf_sample_verify_tree(&g->sampler, logits, drafts, qs, n_drafts, accepted_index);
    rf_sampler_accept(&g->sampler, token);
    rf_constraint_accept(g->constraint, token);
    return token;
}

static double sampler_uniform(void *ctx)
{
    struct active_req *r = ctx;
    return rf_sampler_uniform(&r->g.sampler);
}

void rf_srv_sched_set_active_doc(struct active_req *req, struct rf_json_doc doc)
{
    req->doc = doc;
    req->has_doc = true;
}

static void free_active_req(struct active_req *r)
{
    if (r == nullptr) {
        return;
    }
    rf_spec_stepper_free(r->stepper);
    rf_sampler_free(&r->g.sampler);
    rf_constraint_free(r->g.constraint);
    free(r->g.seq);
    rf_srv_free_req_images(r->m, r->g.req_images, r->cap_req_images);
    if (r->has_doc) {
        rf_json_free(&r->doc);
    }
    free(r);
}

static void finish_req_at(struct server *s, uint32_t idx)
{
    struct active_req *r = s->active[idx];
    for (uint32_t j = idx + 1; j < s->n_active; j++) {
        s->active[j - 1] = s->active[j];
    }
    s->n_active--;
    s->active[s->n_active] = nullptr;

    struct conn *c = r->c;
    if (c != nullptr && c->active == r) {
        c->active = nullptr;
    }
    if (r->decode_started > 0.0) {
        r->g.generate_seconds = rf_srv_now() - r->decode_started;
    }
    s->prompt_tokens_total += r->g.n_prompt;
    s->cached_tokens_total += r->g.n_reused;
    s->generated_tokens_total += r->g.n_generated;
    const uint32_t slot = r->g.slot;
    struct model *m = r->m;
    const bool want_disk_save = rf_srv_cache_release(&r->g, r->ok, r->stopped);
    s->m = m;
    r->on_finish(r->ctx, &r->g, r->ok, r->keep_alive);
    if (c != nullptr) {
        rf_srv_conn_finish_active(c, r->keep_alive);
    }
    free_active_req(r);
    sync_activity(s);
    if (want_disk_save && slot != UINT32_MAX) {
        rf_srv_cache_save_slot_async(s, m, slot);
    }
}

static void compute_snap_targets(struct active_req *r)
{
    struct generation *g = &r->g;
    uint32_t head = g->head;
    uint32_t reply = g->reply >= r->prefill_pos && g->reply < g->n_prompt ? g->reply : g->n_prompt;
    if (!g->chat) {
        const int32_t header = r->m->e.reply_header;
        head = 1;
        while (head < g->n_prompt && g->seq[head] != header) {
            head++;
        }
        reply = g->n_prompt;
        for (uint32_t i = g->n_prompt; i-- > r->prefill_pos;) {
            if (g->seq[i] == header) {
                reply = i;
                break;
            }
        }
    }
    r->snap_head = head;
    r->snap_reply = reply;
    r->head_saved = !r->m->e.snapshots || head == 0 || head < r->prefill_pos ||
                    head >= g->n_prompt || rf_engine_saved(&r->m->e, RF_SNAPSHOT_HEAD) == head;
    r->reply_saved =
        !r->m->e.snapshots || reply == 0 || reply < r->prefill_pos || reply >= g->n_prompt;
}

static bool init_stepper(struct active_req *r, int32_t first_token)
{
    struct model *m = r->m;
    struct generation *g = &r->g;
    rf_engine_set_lookup_history(&m->e, g->seq, g->n_prompt);
    struct rf_spec_model sm;
    if (!rf_engine_spec_model(&m->e, &sm)) {
        return false;
    }
    const uint32_t n_draft = m->e.o.n_draft < sm.n_draft_max ? m->e.o.n_draft : sm.n_draft_max;
    const bool greedy = req_is_greedy(g);
    const bool reject = g->sampler.p.temperature > 0.0f;
    const struct rf_spec_sampler ss = {.pick = pick_from_logits,
                                       .verify = reject ? verify_draft : nullptr,
                                       .verify_tree = reject ? verify_draft_tree : nullptr,
                                       .uniform = reject ? sampler_uniform : nullptr,
                                       .p = g->sampler.p,
                                       .constrained = g->constraint != nullptr,
                                       .ctx = r,
                                       .logits = m->logits};
    return rf_spec_stepper_create(&sm, g->max_tokens, n_draft, m->e.o.p_min, greedy ? nullptr : &ss,
                                  rf_srv_sched_emit_token, r, &g->spec_stats, first_token,
                                  &r->stepper);
}

static void enter_decode_after_first(struct active_req *r, int32_t first_tok)
{
    struct generation *g = &r->g;
    if (first_tok < 0 || (uint32_t)first_tok >= r->m->e.vocab) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    if (!req_is_greedy(g)) {
        rf_sampler_accept(&g->sampler, first_tok);
        rf_constraint_accept(g->constraint, first_tok);
    }
    if (!rf_srv_sched_emit_token(r, first_tok)) {
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->next_tok = first_tok;
    if (g->drafted && !init_stepper(r, first_tok)) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->phase = REQ_PHASE_DECODE;
}

static void step_encode(struct active_req *r)
{
    struct generation *g = &r->g;
    bool stopped = false;
    if (!rf_srv_encode_deferred_images(g, g->n_reused, &stopped)) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    if (stopped) {
        r->stopped = true;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->phase = REQ_PHASE_PREFILL;
}

static bool save_pending_snaps_at_pos(struct active_req *r)
{
    struct model *m = r->m;
    const struct generation *g = &r->g;
    if (!r->head_saved && r->prefill_pos == r->snap_head) {
        if (!rf_engine_save(&m->e, RF_SNAPSHOT_HEAD)) {
            return false;
        }
        rf_srv_cache_pin_head(r->s, g, r->snap_head);
        rf_srv_cache_maybe_save_checkpoint(g, r->snap_head, false);
        r->head_saved = true;
    }
    if (!r->reply_saved && r->prefill_pos == r->snap_reply) {
        enum rf_engine_snapshot turn_slot = RF_SNAPSHOT_REPLY;
        if (rf_srv_cache_pick_turn_snap(&m->e, r->snap_reply, &turn_slot) &&
            !rf_engine_save(&m->e, turn_slot)) {
            return false;
        }
        r->reply_saved = true;
    }
    return true;
}

static uint32_t prefill_chunk_target(const struct active_req *r, bool *saving_cut)
{
    uint32_t target = r->g.n_prompt;
    *saving_cut = false;
    if (!r->head_saved && r->snap_head > r->prefill_pos && r->snap_head < target) {
        target = r->snap_head;
        *saving_cut = true;
    } else if (!r->reply_saved && r->snap_reply > r->prefill_pos && r->snap_reply < target) {
        target = r->snap_reply;
        *saving_cut = true;
    } else if (r->img_end > r->prefill_pos && r->img_end < target) {
        target = r->img_end;
    }
    return target;
}

static void finish_prefill_first(struct active_req *r, bool greedy, int32_t argmax, float *logits)
{
    int32_t first_tok = argmax;
    if (!greedy) {
        const struct rf_sparse_logits *sp =
            r->g.constraint == nullptr ? sparse_for_row(r->m, logits) : nullptr;
        if (sp != nullptr) {
            first_tok = rf_sample_sparse(&r->g.sampler, sp);
            if (first_tok < 0) {
                r->ok = false;
                r->phase = REQ_PHASE_DONE;
                return;
            }
        } else {
            if (!logits_finite(logits, r->m->e.vocab)) {
                r->ok = false;
                r->phase = REQ_PHASE_DONE;
                return;
            }
            rf_constraint_mask(r->g.constraint, logits);
            first_tok = rf_sample(&r->g.sampler, logits);
        }
    }
    enter_decode_after_first(r, first_tok);
}

static void step_prefill_chunk(struct active_req *r, uint32_t max_step)
{
    struct model *m = r->m;
    struct generation *g = &r->g;
    if (!rf_engine_use(&m->e, g->slot) || !save_pending_snaps_at_pos(r)) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    bool saving_cut = false;
    const uint32_t target = prefill_chunk_target(r, &saving_cut);
    const uint32_t end = rf_srv_cache_step_end(g, r->prefill_pos, target, max_step);
    const bool final_prompt = end == g->n_prompt && !saving_cut;
    const bool greedy = req_is_greedy(g);
    float *logits = final_prompt && !greedy ? m->logits : nullptr;
    int32_t argmax = 0;
    const float margin = final_prompt ? req_screen_margin(g) : NAN;
    const bool screen_sparse = final_prompt && !greedy && isfinite(margin);
    if (screen_sparse) {
        rf_engine_set_screen_margin(&m->e, margin);
        rf_engine_set_sparse_logits(&m->e, m->sparse_logits);
    }
    const double t0 = rf_srv_now();
    const bool ok = rf_srv_cache_prefill_range(g, r->prefill_pos, end, logits,
                                               final_prompt && greedy ? &argmax : nullptr);
    g->prompt_seconds += rf_srv_now() - t0;
    if (screen_sparse) {
        rf_engine_set_screen_margin(&m->e, NAN);
        rf_engine_set_sparse_logits(&m->e, nullptr);
    }
    if (!ok) {
        clear_sparse_logits(m);
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->prefill_pos = end;
    if (!save_pending_snaps_at_pos(r)) {
        clear_sparse_logits(m);
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    const uint32_t full_step = rf_srv_cache_prefill_step_of(m);
    if (g->stream && r->c != nullptr && g->n_prompt - g->n_reused > full_step &&
        r->prefill_pos < g->n_prompt) {
        rf_srv_stream_prefill(r->c, r->prefill_pos, g->n_prompt);
    }
    if (final_prompt) {
        finish_prefill_first(r, greedy, argmax, logits);
    }
    clear_sparse_logits(m);
}

static void step_decode_single(struct active_req *r)
{
    if (r->c != nullptr && rf_srv_conn_out_full(r->c)) {
        return;
    }
    struct model *m = r->m;
    const struct generation *g = &r->g;
    if (!rf_engine_use(&m->e, g->slot)) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    const bool greedy = req_is_greedy(g);
    const float margin = req_screen_margin(g);
    const bool screen_sparse = !greedy && isfinite(margin);
    if (screen_sparse) {
        rf_engine_set_screen_margin(&m->e, margin);
        rf_engine_set_sparse_logits(&m->e, m->sparse_logits);
    }
    if (r->stepper != nullptr) {
        bool done = false;
        const bool ok = rf_spec_stepper_round(r->stepper, &done);
        if (screen_sparse) {
            rf_engine_set_screen_margin(&m->e, NAN);
            rf_engine_set_sparse_logits(&m->e, nullptr);
            clear_sparse_logits(m);
        }
        if (!ok) {
            r->ok = false;
            r->phase = REQ_PHASE_DONE;
        } else if (done) {
            r->phase = REQ_PHASE_DONE;
        }
        return;
    }
    int32_t next = 0;
    float *logits = greedy ? nullptr : m->logits;
    const bool ok = rf_engine_step(&m->e, r->next_tok, logits, greedy ? &next : nullptr);
    if (screen_sparse) {
        rf_engine_set_screen_margin(&m->e, NAN);
        rf_engine_set_sparse_logits(&m->e, nullptr);
    }
    if (!ok) {
        clear_sparse_logits(m);
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    const int32_t tok = greedy ? next : pick_from_logits(r, logits);
    clear_sparse_logits(m);
    if (tok < 0 || (uint32_t)tok >= m->e.vocab) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->next_tok = tok;
    if (!rf_srv_sched_emit_token(r, tok)) {
        r->phase = REQ_PHASE_DONE;
    }
}

static uint32_t batch_draft_budget(const struct model *m, uint32_t n_ready)
{
    if (n_ready == 0 || m->e.batch_max <= n_ready) {
        return 0;
    }
    const uint32_t per_slot = (m->e.batch_max / n_ready) - 1u;
    if (m->e.cheap_verify) {
        return per_slot;
    }
    /* MoE models pay expert-union reads per extra draft token: keep small linear drafts at B=2
     * (total T <= 6) and switch to pure batched decode (n=1 per slot) at B >= 3. */
    if (n_ready == 2) {
        return per_slot < 2u ? per_slot : 2u;
    }
    return 0;
}

struct batch_screen {
    bool any_host_logits;
    bool screen_ok;
    float margin;
};

static bool prepare_batch_slot(struct model *m, struct active_req *r, uint32_t max_drafts,
                               uint32_t room, int32_t *tok_out, uint32_t *total_toks,
                               struct batch_screen *scr, struct rf_batch_slot *slot_out)
{
    uint32_t slot_n = 1;
    if (r->stepper != nullptr) {
        const uint32_t cap = max_drafts < room - 1u ? max_drafts : room - 1u;
        if (!rf_engine_use(&m->e, r->g.slot) ||
            !rf_spec_stepper_propose_linear(r->stepper, cap, tok_out, &slot_n)) {
            r->ok = false;
            r->phase = REQ_PHASE_DONE;
            return false;
        }
    } else {
        tok_out[0] = r->next_tok;
    }
    const bool greedy = req_is_greedy(&r->g);
    if (!greedy) {
        const float mg = req_screen_margin(&r->g);
        scr->any_host_logits = true;
        if (!isfinite(mg)) {
            scr->screen_ok = false;
        } else if (mg < scr->margin) {
            scr->margin = mg;
        }
    }
    *slot_out = (struct rf_batch_slot){
        .seq = r->g.slot,
        .tokens = tok_out,
        .n = slot_n,
        .last_only = false,
        .logits = greedy ? nullptr : m->logits + (size_t)*total_toks * m->e.vocab,
        .argmax = nullptr,
    };
    *total_toks += slot_n;
    return true;
}

static void commit_batch_slot(struct model *m, struct active_req *r,
                              const struct rf_batch_slot *slot)
{
    if (!rf_engine_use(&m->e, r->g.slot)) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    if (r->stepper != nullptr) {
        bool done = false;
        if (!rf_spec_stepper_commit_linear(r->stepper, slot->logits, slot->argmax, &done)) {
            r->ok = false;
            r->phase = REQ_PHASE_DONE;
        } else if (done) {
            r->phase = REQ_PHASE_DONE;
        }
        return;
    }
    const bool greedy = req_is_greedy(&r->g);
    const int32_t tok = greedy ? slot->argmax[0] : pick_from_logits(r, slot->logits);
    if (tok < 0 || (uint32_t)tok >= m->e.vocab) {
        r->ok = false;
        r->phase = REQ_PHASE_DONE;
        return;
    }
    r->next_tok = tok;
    if (!rf_srv_sched_emit_token(r, tok)) {
        r->phase = REQ_PHASE_DONE;
    }
}

static void step_decode_batch(struct server *s, struct active_req **ready, uint32_t n_ready)
{
    struct model *m = ready[0]->m;
    if (n_ready == 1 || m->e.batch_max < 2) {
        step_decode_single(ready[0]);
        return;
    }
    const uint32_t max_drafts = batch_draft_budget(m, n_ready);
    struct rf_batch_slot slots[MAX_ACTIVE_REQS] = {0};
    int32_t tok_buf[MAX_ACTIVE_REQS][RF_SPEC_BATCH_MAX] = {{0}};
    int32_t picks[RF_SPEC_BATCH_MAX] = {0};
    uint32_t count = 0;
    uint32_t total_toks = 0;
    struct batch_screen scr = {.screen_ok = true};

    for (uint32_t b = 0; b < n_ready && count < MAX_ACTIVE_REQS; b++) {
        const uint32_t room = m->e.batch_max - total_toks;
        if (room == 0) {
            break;
        }
        const uint32_t tok_off = total_toks;
        if (!prepare_batch_slot(m, ready[b], max_drafts, room, tok_buf[count], &total_toks, &scr,
                                &slots[count])) {
            return;
        }
        if (slots[count].logits == nullptr) {
            slots[count].argmax = picks + tok_off;
        }
        count++;
    }
    if (count == 0) {
        return;
    }
    if (scr.any_host_logits && scr.screen_ok) {
        rf_engine_set_screen_margin(&m->e, scr.margin);
        rf_engine_set_sparse_logits(&m->e, m->sparse_logits);
    }
    const bool ok = rf_engine_step_batch(&m->e, slots, count);
    if (scr.any_host_logits && scr.screen_ok) {
        rf_engine_set_screen_margin(&m->e, NAN);
        rf_engine_set_sparse_logits(&m->e, nullptr);
    }
    if (!ok) {
        clear_sparse_logits(m);
        for (uint32_t b = 0; b < count; b++) {
            ready[b]->ok = false;
            ready[b]->phase = REQ_PHASE_DONE;
        }
        return;
    }
    for (uint32_t b = 0; b < count; b++) {
        commit_batch_slot(m, ready[b], &slots[b]);
    }
    clear_sparse_logits(m);
    (void)s;
}

static void prune_done_and_gone(struct server *s)
{
    for (uint32_t i = s->n_active; i-- > 0;) {
        struct active_req *r = s->active[i];
        if (r->c != nullptr && !r->c->gone && rf_srv_conn_check_gone(r->c)) {
            r->c->gone = true;
        }
        if (rf_srv_stopping() || (r->c != nullptr && r->c->gone)) {
            r->stopped = true;
            r->phase = REQ_PHASE_DONE;
        }
        if (r->phase == REQ_PHASE_DONE) {
            finish_req_at(s, i);
        }
    }
}

void rf_srv_sched_submit(struct server *s, struct active_req *req)
{
    struct model *m = req->m;
    struct generation *g = &req->g;
    g->s = s;
    g->m = m;
    g->c = req->c;
    g->slot = UINT32_MAX;
    req->ok = true;

    /* Transfer staged multimodal spans onto this request so concurrent parsing stays isolated. */
    g->req_images = m->req_images;
    g->n_req_images = m->n_req_images;
    req->cap_req_images = m->cap_req_images;
    m->req_images = nullptr;
    m->n_req_images = 0;
    m->cap_req_images = 0;

    g->seq = malloc((size_t)m->o->context * sizeof *g->seq);
    uint32_t reused = UINT32_MAX;
    if (g->seq != nullptr) {
        memcpy(g->seq, m->seq, (size_t)g->n_prompt * sizeof *g->seq);
        reused = rf_srv_cache_acquire(s, g);
    }
    if (reused == UINT32_MAX) {
        req->ok = false;
        (void)rf_srv_cache_release(g, false, false);
        s->m = m;
        req->on_finish(req->ctx, g, false, req->keep_alive);
        if (req->c != nullptr) {
            rf_srv_conn_finish_active(req->c, req->keep_alive);
        }
        free_active_req(req);
        return;
    }
    g->n_reused = reused;
    req->prefill_pos = reused;
    if (g->max_tokens == 0 || g->max_tokens > m->o->context - g->n_prompt) {
        g->max_tokens = m->o->context - g->n_prompt;
    }
    const bool host_logits = !req_is_greedy(g);
    const bool drafting = m->e.drafter && (!host_logits || m->e.sample_rows > 0);
    req->img_end = rf_srv_cache_last_image_end(g, reused, g->n_prompt);
    g->drafted = drafting && !rf_srv_cache_has_image_after(g, req->img_end);
    compute_snap_targets(req);
    req->phase = g->n_req_images > 0 ? REQ_PHASE_ENCODE : REQ_PHASE_PREFILL;

    if (req->c != nullptr) {
        req->c->active = req;
    }
    s->active[s->n_active++] = req;
    if (s->n_active == 1) {
        s->act.started = rf_srv_now();
    }
    sync_activity(s);

    /* Single-connection mode (rf_serve_connection / fuzz_serve): run synchronously to completion.
     */
    if (s->conns == nullptr) {
        while (s->n_active > 0) {
            rf_srv_sched_step(s);
        }
    }
}

void rf_srv_sched_step(struct server *s)
{
    prune_done_and_gone(s);
    if (s->n_active == 0) {
        sync_activity(s);
        return;
    }
    /* Deferred image encoding runs first for any request in REQ_PHASE_ENCODE. */
    for (uint32_t i = 0; i < s->n_active; i++) {
        if (s->active[i]->phase == REQ_PHASE_ENCODE) {
            step_encode(s->active[i]);
            prune_done_and_gone(s);
            sync_activity(s);
            return;
        }
    }
    /* Collect decoding and prefilling requests. */
    struct active_req *dec[MAX_ACTIVE_REQS] = {0};
    uint32_t n_dec = 0;
    struct active_req *pf = nullptr;
    const uint32_t rr0 = s->prefill_rr;
    for (uint32_t k = 0; k < s->n_active; k++) {
        const uint32_t i = (rr0 + k) % s->n_active;
        struct active_req *r = s->active[i];
        if (r->phase == REQ_PHASE_PREFILL && pf == nullptr) {
            pf = r;
            s->prefill_rr = (i + 1u) % s->n_active;
        } else if (r->phase == REQ_PHASE_DECODE && n_dec < MAX_ACTIVE_REQS &&
                   (r->c == nullptr || !rf_srv_conn_out_full(r->c))) {
            dec[n_dec++] = r;
        }
    }

    if (pf != nullptr && n_dec > 0) {
        /* Interleave responsive WMMA prefill chunks with batched decode ticks. */
        s->prefer_prefill = !s->prefer_prefill;
        if (s->prefer_prefill) {
            const uint32_t full = rf_srv_cache_prefill_step_of(pf->m);
            const uint32_t step = full < INTERLEAVE_PREFILL_STEP ? full : INTERLEAVE_PREFILL_STEP;
            step_prefill_chunk(pf, step);
        } else {
            step_decode_batch(s, dec, n_dec);
        }
    } else if (pf != nullptr) {
        step_prefill_chunk(pf, rf_srv_cache_prefill_step_of(pf->m));
    } else if (n_dec > 0) {
        step_decode_batch(s, dec, n_dec);
    }
    prune_done_and_gone(s);
    sync_activity(s);
}

void rf_srv_sched_cancel_all(struct server *s)
{
    while (s->n_active > 0) {
        s->active[s->n_active - 1]->stopped = true;
        s->active[s->n_active - 1]->phase = REQ_PHASE_DONE;
        finish_req_at(s, s->n_active - 1);
    }
}

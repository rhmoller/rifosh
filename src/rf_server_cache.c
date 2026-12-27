/*
 * KV prefix caching, conversation slots, shared-prefix base pinning, snapshots, prefill,
 * and decode/speculate generation loop (rf_server_internal.h).
 */
#include "rf_server_internal.h"

#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_kvcache.h"
#include "rf_sample.h"
#include "rf_sha256.h"
#include "rf_spec.h"
#include "rf_vocab.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* rf_emit_fn: records the token, passes it on, and stops at the limits. */
static bool emit(void *ctx, int32_t token)
{
    struct generation *g = ctx;
    struct server *s = g->s;
    s->m->seq[g->n_prompt + g->n_generated++] = token;
    if (g->n_generated == 1) {
        s->act.state = SRV_STATE_GENERATING;
        s->act.prefill_done = g->n_prompt;
        s->act.decode_started = rf_srv_now();
    }
    s->act.generated_tokens = g->n_generated;
    if (g->drafted) {
        s->act.spec_rounds = g->spec_stats.rounds;
        s->act.spec_accepted = g->spec_stats.accepted;
    }
    if (rf_srv_stopping() || !rf_srv_between_tokens(s)) {
        return false;
    }
    const bool more = g->on_token(g->ctx, token);
    if (more &&
        g->n_generated == g->max_tokens) { /* (rf_srv_generate() has cut it to the context) */
        g->length = true;
        return false;
    }
    return more;
}

/* Finds the image span starting at `pos`, or null. */
const struct image_span *rf_srv_cache_image_at(const struct cache *c, uint32_t pos)
{
    for (size_t i = 0; i < c->n_images; i++) {
        if (c->images[i].start == pos) {
            return &c->images[i];
        }
    }
    return nullptr;
}

static const struct req_image *req_image_at(const struct model *m, uint32_t pos)
{
    for (size_t i = 0; i < m->n_req_images; i++) {
        if (m->req_images[i].span.start == pos) {
            return &m->req_images[i];
        }
    }
    return nullptr;
}

/* Length of the matching prefix of cache `c` and the current prompt in `m->seq`, comparing
 * image spans by SHA-256 and count so two different images of one size never match and a match
 * never splits an image. */
static uint32_t common_prefix(const struct cache *c, const struct model *m, uint32_t n_prompt)
{
    uint32_t same = 0;
    while (same < c->n && same < n_prompt) {
        const int32_t ct = c->tokens[same];
        const int32_t mt = m->seq[same];
        if (ct >= 0 && mt >= 0) {
            if (ct != mt) {
                break;
            }
            same++;
        } else if (ct < 0 && mt < 0) {
            const struct image_span *ci = rf_srv_cache_image_at(c, same);
            const struct req_image *ri = req_image_at(m, same);
            if (ci == nullptr || ri == nullptr || ci->count != ri->span.count ||
                same + ci->count > c->n || same + ri->span.count > n_prompt ||
                memcmp(ci->sha256, ri->span.sha256, RF_SHA256_BYTES) != 0) {
                break;
            }
            same += ci->count;
        } else {
            break;
        }
    }
    return same;
}

/* Drops cached image spans that extend past `n`. */
static void cache_truncate_images(struct cache *c, uint32_t n)
{
    size_t keep = 0;
    while (keep < c->n_images && c->images[keep].start + c->images[keep].count <= n) {
        keep++;
    }
    c->n_images = keep;
}

/* Copies image/video spans ending at or before `limit` from m into dst. */
static void cache_store_spans(struct cache *dst, const struct model *m, uint32_t limit)
{
    size_t count = 0;
    for (size_t i = 0; i < m->n_req_images; i++) {
        if (m->req_images[i].span.start + m->req_images[i].span.count <= limit) {
            count++;
        }
    }
    if (count > 0 && count > dst->cap_images) {
        struct image_span *grown = realloc(dst->images, count * sizeof *grown);
        if (grown == nullptr) {
            dst->n_images = 0;
            return;
        }
        dst->images = grown;
        dst->cap_images = count;
    }
    dst->n_images = 0;
    for (size_t i = 0; i < m->n_req_images && dst->n_images < dst->cap_images; i++) {
        if (m->req_images[i].span.start + m->req_images[i].span.count <= limit) {
            dst->images[dst->n_images++] = m->req_images[i].span;
        }
    }
}

/* Copies [0..n) tokens and image spans from current request m into cache dst. */
static void cache_store_prefix(struct cache *dst, const struct model *m, uint32_t n)
{
    memcpy(dst->tokens, m->seq, (size_t)n * sizeof *dst->tokens);
    dst->n = n;
    cache_store_spans(dst, m, n);
}

static bool engine_save_cb(void *ctx, struct rf_kvcache_io *io)
{
    return rf_engine_save_state(ctx, io);
}

static void save_slot_to_disk(const struct server *s, struct model *m, uint32_t slot)
{
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || m->caches == nullptr ||
        slot >= m->e.sequences) {
        return;
    }
    const struct cache *c = &m->caches[slot];
    if (c->n < s->kvcache_min_tokens || !rf_engine_use(&m->e, slot) ||
        rf_engine_position(&m->e) != c->n) {
        return;
    }
    struct rf_kvcache_span *spans = c->n_images > 0 ? malloc(c->n_images * sizeof *spans) : nullptr;
    if (c->n_images > 0 && spans == nullptr) {
        return;
    }
    for (size_t i = 0; i < c->n_images; i++) {
        spans[i].start = c->images[i].start;
        spans[i].count = c->images[i].count;
        memcpy(spans[i].sha256, c->images[i].sha256, RF_SHA256_BYTES);
    }
    const double t0 = rf_srv_now();
    uint64_t written = 0;
    const bool ok =
        rf_kvcache_save(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, c->tokens, c->n,
                        spans, c->n_images, engine_save_cb, &m->e, &written);
    free(spans);
    if (ok) {
        rf_srv_say(s, "cache %u: saved %u tokens to disk (%.1f MiB in %.2f s)", slot, c->n,
                   (double)written / (1024.0 * 1024.0), rf_srv_now() - t0);
    } else {
        rf_srv_say(s, "cache %u: failed to save %u tokens to %s", slot, c->n, s->o->cache_dir);
    }
}

static void save_prefix_to_disk(const struct server *s, struct model *m, uint32_t slot,
                                uint32_t pos)
{
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || pos < s->kvcache_min_tokens ||
        rf_engine_position(&m->e) != pos) {
        return;
    }
    size_t n_spans = 0;
    for (size_t i = 0; i < m->n_req_images; i++) {
        if (m->req_images[i].span.start + m->req_images[i].span.count <= pos) {
            n_spans++;
        }
    }
    struct rf_kvcache_span *spans = nullptr;
    size_t k = 0;
    if (n_spans > 0) {
        spans = malloc(n_spans * sizeof *spans);
        if (spans == nullptr) {
            return;
        }
        for (size_t i = 0; i < m->n_req_images && k < n_spans; i++) {
            if (m->req_images[i].span.start + m->req_images[i].span.count <= pos) {
                spans[k].start = m->req_images[i].span.start;
                spans[k].count = m->req_images[i].span.count;
                memcpy(spans[k].sha256, m->req_images[i].span.sha256, RF_SHA256_BYTES);
                k++;
            }
        }
    }
    const double t0 = rf_srv_now();
    uint64_t written = 0;
    const bool ok = rf_kvcache_save(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, m->seq,
                                    pos, spans, k, engine_save_cb, &m->e, &written);
    free(spans);
    if (ok) {
        rf_srv_say(s, "cache %u: saved checkpoint %u tokens to disk (%.1f MiB in %.2f s)", slot,
                   pos, (double)written / (1024.0 * 1024.0), rf_srv_now() - t0);
    } else {
        rf_srv_say(s, "cache %u: failed to save checkpoint %u tokens to %s", slot, pos,
                   s->o->cache_dir);
    }
}

void rf_srv_save_model_to_disk(const struct server *s, struct model *m)
{
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || m->caches == nullptr) {
        return;
    }
    for (uint32_t i = 0; i < m->n_slots; i++) {
        save_slot_to_disk(s, m, i);
    }
    if (m->base_slot != UINT32_MAX) {
        save_slot_to_disk(s, m, m->base_slot);
    }
}

struct disk_load_ctx {
    struct server *s;
    uint32_t slot;
};

// cppcheck-suppress constParameterCallback ; an rf_kvcache_load_fn
static bool disk_load_cb(void *ctx, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    const struct disk_load_ctx *lc = ctx;
    struct server *s = lc->s;
    save_slot_to_disk(s, s->m, lc->slot);
    if (!rf_engine_use(&s->m->e, lc->slot)) {
        return false;
    }
    return rf_engine_load_state(&s->m->e, io, pos_out);
}

/* Attempts to restore a longer prefix from NVMe cache into `target_slot`. Returns > 0 on hit,
 * 0 on miss, or UINT32_MAX if a corrupt candidate failed mid-load (leaving target_slot reset). */
static uint32_t try_restore_from_disk(struct server *s, uint32_t target_slot, uint32_t n_prompt,
                                      uint32_t min_tokens)
{
    struct model *m = s->m;
    if (s->o->cache_dir == nullptr || !m->e.state_io || n_prompt <= min_tokens + 1u) {
        return 0;
    }
    struct rf_kvcache_span *spans =
        m->n_req_images > 0 ? malloc(m->n_req_images * sizeof *spans) : nullptr;
    if (m->n_req_images > 0 && spans == nullptr) {
        return 0;
    }
    for (size_t i = 0; i < m->n_req_images; i++) {
        spans[i].start = m->req_images[i].span.start;
        spans[i].count = m->req_images[i].span.count;
        memcpy(spans[i].sha256, m->req_images[i].span.sha256, RF_SHA256_BYTES);
    }
    struct disk_load_ctx lc = {.s = s, .slot = target_slot};
    uint32_t restored = 0;
    const double t0 = rf_srv_now();
    const bool ok =
        rf_kvcache_restore_best(s->o->cache_dir, m->fingerprint, m->seq, n_prompt, spans,
                                m->n_req_images, min_tokens, disk_load_cb, &lc, &restored);
    free(spans);
    if (!ok) {
        m->caches[target_slot].n = 0;
        m->caches[target_slot].n_images = 0;
        if (rf_engine_use(&m->e, target_slot)) {
            (void)rf_engine_reset(&m->e);
        }
        rf_srv_say(s, "cache %u: disk restore failed (corrupted cache removed)", target_slot);
        return UINT32_MAX;
    }
    if (restored > 0) {
        s->cache = &m->caches[target_slot];
        s->cache->used = ++s->clock;
        cache_store_prefix(s->cache, m, restored);
        rf_srv_say(s, "cache %u: restored %u tokens from disk in %.2f s", target_slot, restored,
                   rf_srv_now() - t0);
    }
    return restored;
}

/* Turn-boundary snapshots (a 3-slot rolling ring alongside RF_SNAPSHOT_HEAD). */
static const enum rf_engine_snapshot turn_snaps[3] = {
    RF_SNAPSHOT_REPLY,
    RF_SNAPSHOT_TURN0,
    RF_SNAPSHOT_TURN1,
};

/* Deepest saved turn snapshot in the current engine sequence (0 if none). */
static uint32_t latest_turn_pos(const struct rf_engine *e)
{
    uint32_t latest = 0;
    for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
        const uint32_t p = rf_engine_saved(e, turn_snaps[k]);
        if (p != UINT32_MAX && p > latest) {
            latest = p;
        }
    }
    return latest;
}

/*
 * Where cache i lets the prompt go on from in-place (0: nowhere), its sequence made the engine's
 * current one: the end of the cache (live continuation, *snap_out = -1), or its deepest matching
 * turn snapshot (*snap_out >= 0). *older_turn is true when restoring an earlier turn snapshot
 * strictly before cache i's latest turn (which a caller with a free slot may fork instead).
 */
static uint32_t usable(struct server *s, uint32_t i, uint32_t n_prompt, int *snap_out,
                       bool *older_turn)
{
    const struct cache *c = &s->m->caches[i];
    *snap_out = -1;
    *older_turn = false;
    const uint32_t same = common_prefix(c, s->m, n_prompt);
    if (same == 0 || !rf_engine_use(&s->m->e, i)) {
        return 0;
    }
    if (same == c->n && same < n_prompt && rf_engine_position(&s->m->e) == same) {
        return same;
    }
    uint32_t best_pos = 0;
    int best_snap = -1;
    for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
        const uint32_t saved = rf_engine_saved(&s->m->e, turn_snaps[k]);
        if (saved != UINT32_MAX && saved > best_pos && saved <= same && saved < n_prompt) {
            best_pos = saved;
            best_snap = (int)turn_snaps[k];
        }
    }
    if (best_pos == 0) {
        return 0;
    }
    *snap_out = best_snap;
    *older_turn = best_pos < latest_turn_pos(&s->m->e);
    return best_pos;
}

enum {
    /* a prefix shorter than this is prefilled again rather than cloned from another slot */
    HEAD_MIN = 64
};

/* Deepest forkable prefix in sequence `i` (active slot or pinned base_slot) of at least HEAD_MIN
 * tokens that matches the prompt: checks HEAD, turn checkpoints, and (for active slots) the
 * live end. Returns 0 if none; *snap_out is the snapshot to restore (-1 for live end). */
static uint32_t fork_of(struct server *s, uint32_t i, uint32_t n_prompt, int *snap_out)
{
    const struct cache *c = &s->m->caches[i];
    *snap_out = -1;
    if (c->n < HEAD_MIN || !rf_engine_use(&s->m->e, i)) {
        return 0;
    }
    const uint32_t same = common_prefix(c, s->m, n_prompt);
    if (same < HEAD_MIN) {
        return 0;
    }
    uint32_t best = 0;
    int best_snap = -1;
    const bool is_base = i == s->m->base_slot;
    if (!is_base && same == c->n && same < n_prompt && rf_engine_position(&s->m->e) == same) {
        best = same;
        best_snap = -1;
    }
    const uint32_t head = rf_engine_saved(&s->m->e, RF_SNAPSHOT_HEAD);
    if (head != UINT32_MAX && head >= HEAD_MIN && head <= same && head < n_prompt && head > best) {
        best = head;
        best_snap = RF_SNAPSHOT_HEAD;
    }
    if (!is_base) {
        for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
            const uint32_t p = rf_engine_saved(&s->m->e, turn_snaps[k]);
            if (p != UINT32_MAX && p >= HEAD_MIN && p <= same && p < n_prompt && p > best) {
                best = p;
                best_snap = (int)turn_snaps[k];
            }
        }
    }
    *snap_out = best_snap;
    return best;
}

/*
 * A new conversation into the cache used longest ago, `oldest`: forked from `donor` (at
 * `donor_snap`, or live end when < 0) at `fork_pos`, or else from nothing. The position it goes
 * on from, or UINT32_MAX on an error.
 */
static uint32_t start_conversation(struct server *s, uint32_t oldest, uint32_t donor,
                                   int donor_snap, uint32_t fork_pos)
{
    s->cache = &s->m->caches[oldest];
    if (!rf_engine_use(&s->m->e, oldest)) {
        return UINT32_MAX;
    }
    if (s->cache->n > 0) {
        save_slot_to_disk(s, s->m, oldest);
        rf_srv_say(s, "cache %u: starts over (it held %u tokens)", oldest, s->cache->n);
    }
    s->cache->n = 0;
    s->cache->n_images = 0;
    if (fork_pos > 0) {
        const bool cloned = donor == oldest || rf_engine_clone(&s->m->e, donor);
        const bool restored =
            donor_snap < 0 || rf_engine_restore(&s->m->e, (enum rf_engine_snapshot)donor_snap);
        if (cloned && restored) {
            cache_store_prefix(s->cache, s->m, fork_pos);
            if (donor == s->m->base_slot) {
                rf_srv_say(s, "cache %u: from shared base's first message, %u tokens", oldest,
                           fork_pos);
            } else if (donor_snap == RF_SNAPSHOT_HEAD) {
                rf_srv_say(s, "cache %u: from cache %u's first message, %u tokens", oldest, donor,
                           fork_pos);
            } else {
                rf_srv_say(s, "cache %u: forked from cache %u at token %u", oldest, donor,
                           fork_pos);
            }
            return fork_pos;
        }
    }
    return rf_engine_reset(&s->m->e) ? 0 : UINT32_MAX;
}

/* Formats a short, log-safe snippet of token `tok` (id plus escaped printable bytes). */
static void format_token_brief(const struct rf_vocab *v, int32_t tok, char *out, size_t out_size)
{
    if (tok < 0) {
        (void)snprintf(out, out_size, "<image>");
        return;
    }
    char raw[32];
    const size_t n = rf_vocab_decode(v, tok, raw, sizeof raw);
    const size_t take = n < 16 ? n : 16;
    char esc[64];
    size_t j = 0;
    for (size_t i = 0; i < take && j + 4 < sizeof esc; i++) {
        const unsigned char ch = (unsigned char)raw[i];
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            esc[j++] = '\\';
            if (ch == '\n') {
                esc[j++] = 'n';
            } else if (ch == '\r') {
                esc[j++] = 'r';
            } else {
                esc[j++] = 't';
            }
        } else if (ch == '"' || ch == '\\') {
            esc[j++] = '\\';
            esc[j++] = (char)ch;
        } else if (ch >= 0x20U && ch < 0x7fU) {
            esc[j++] = (char)ch;
        } else {
            j += (size_t)snprintf(esc + j, sizeof esc - j, "\\x%02x", ch);
        }
    }
    esc[j] = '\0';
    (void)snprintf(out, out_size, "%d(\"%s%s\")", tok, esc, n > take ? "..." : "");
}

/* Logs why a prompt did not extend cache `slot` past its end (divergence offset and tokens). */
static void log_divergence(const struct server *s, uint32_t slot, uint32_t same, uint32_t n_prompt)
{
    const struct cache *c = &s->m->caches[slot];
    if (c->n == 0) {
        return;
    }
    if (same >= n_prompt) {
        rf_srv_say(s, "cache %u: prompt ended at cached token %u/%u", slot, same, c->n);
        return;
    }
    if (same >= c->n) {
        return;
    }
    const int32_t ct = c->tokens[same];
    const int32_t mt = s->m->seq[same];
    if (ct < 0 && mt < 0) {
        rf_srv_say(s, "cache %u: diverged at token %u/%u (different image span)", slot, same, c->n);
        return;
    }
    char ca[96];
    char pr[96];
    format_token_brief(&s->m->e.tokenizer.vocab, ct, ca, sizeof ca);
    format_token_brief(&s->m->e.tokenizer.vocab, mt, pr, sizeof pr);
    rf_srv_say(s, "cache %u: diverged at token %u/%u (cached %s, prompt %s)", slot, same, c->n, ca,
               pr);
}

struct slot_match {
    uint32_t best;
    uint32_t from;
    int best_snap;
    bool best_older;
    uint32_t oldest;
    uint32_t donor;
    int donor_snap;
    uint32_t fork_pos;
    uint32_t closest;
    uint32_t closest_same;
};

static struct slot_match scan_in_memory_slots(struct server *s, uint32_t n_prompt)
{
    struct slot_match m = {.best_snap = -1, .donor_snap = -1, .closest = UINT32_MAX};
    for (uint32_t i = 0; i < s->m->n_slots; i++) {
        const struct cache *c = &s->m->caches[i];
        const uint32_t same = common_prefix(c, s->m, n_prompt);
        if (c->n > 0 && (m.closest == UINT32_MAX || same > m.closest_same)) {
            m.closest = i;
            m.closest_same = same;
        }
        int snap = -1;
        bool older = false;
        const uint32_t here = usable(s, i, n_prompt, &snap, &older);
        if (here > m.from) {
            m.best = i;
            m.from = here;
            m.best_snap = snap;
            m.best_older = older;
        }
        int fsnap = -1;
        const uint32_t its_fork = fork_of(s, i, n_prompt, &fsnap);
        if (its_fork > m.fork_pos) {
            m.donor = i;
            m.donor_snap = fsnap;
            m.fork_pos = its_fork;
        }
        if (c->used < s->m->caches[m.oldest].used) {
            m.oldest = i;
        }
    }
    if (s->m->base_slot != UINT32_MAX) {
        int bsnap = -1;
        const uint32_t base_fork = fork_of(s, s->m->base_slot, n_prompt, &bsnap);
        if (base_fork > m.fork_pos) {
            m.donor = s->m->base_slot;
            m.donor_snap = bsnap;
            m.fork_pos = base_fork;
        }
    }
    return m;
}

/*
 * The cache the prompt goes on from furthest, or else the one used longest ago (an empty one
 * first), which starts over: s->cache, and its sequence the engine's current one. The position
 * the prompt goes on from, or UINT32_MAX on an error.
 */
static uint32_t reuse_or_reset(struct server *s, uint32_t n_prompt)
{
    struct slot_match m = scan_in_memory_slots(s, n_prompt);
    /* When matching an earlier turn snapshot (before slot `best`'s latest turn) and another slot
     * is available, fork into `oldest` so `best`'s longer conversation stays resident. */
    if (m.from > 0 && m.best_older && m.oldest != m.best && m.fork_pos >= m.from) {
        m.from = 0;
    }
    const uint32_t in_mem_best = m.from > m.fork_pos ? m.from : m.fork_pos;
    const uint32_t disk_pos = try_restore_from_disk(s, m.oldest, n_prompt, in_mem_best);
    if (disk_pos > 0 && disk_pos != UINT32_MAX) {
        return disk_pos;
    }
    if (disk_pos == UINT32_MAX) {
        if (m.oldest == m.best) {
            m.from = 0;
        }
        if (m.oldest == m.donor) {
            m.fork_pos = 0;
        }
    }
    s->m->caches[m.from > 0 ? m.best : m.oldest].used = ++s->clock;
    if (m.from == 0) {
        if (m.closest != UINT32_MAX) {
            log_divergence(s, m.closest, m.closest_same, n_prompt);
        }
        return start_conversation(s, m.oldest, m.donor, m.donor_snap, m.fork_pos);
    }
    s->cache = &s->m->caches[m.best];
    if (!rf_engine_use(&s->m->e, m.best)) {
        return UINT32_MAX;
    }
    if (m.best_snap < 0) {
        return m.from;
    }
    log_divergence(s, m.best, common_prefix(s->cache, s->m, n_prompt), n_prompt);
    rf_srv_say(s, "cache %u: back to its snapshot at token %u of %u", m.best, m.from, s->cache->n);
    if (rf_engine_restore(&s->m->e, (enum rf_engine_snapshot)m.best_snap)) {
        s->cache->n = m.from;
        cache_truncate_images(s->cache, m.from);
        return m.from;
    }
    s->cache->n = 0;
    s->cache->n_images = 0;
    return rf_engine_reset(&s->m->e) ? 0 : UINT32_MAX;
}

/* Prefills [from, to) of s->m->seq (which may contain image embedding spans) into the engine. */
static bool prefill_range(struct server *s, uint32_t from, uint32_t to, float *logits,
                          int32_t *argmax)
{
    struct model *m = s->m;
    if (m->n_req_images == 0) {
        return rf_engine_prefill(&m->e, m->seq + from, to - from, logits, argmax);
    }
    const size_t max_chunks = 2u * m->n_req_images + 1u;
    struct rf_prefill_chunk *chunks = malloc(max_chunks * sizeof *chunks);
    if (chunks == nullptr) {
        return false;
    }
    size_t n_chunks = 0;
    uint32_t pos = from;
    bool ok = true;
    while (pos < to) {
        if (m->seq[pos] < 0) {
            const struct req_image *ri = req_image_at(m, pos);
            if (ri == nullptr || ri->img == nullptr || pos + ri->span.count > to ||
                n_chunks == max_chunks) {
                ok = false;
                break;
            }
            chunks[n_chunks++] = (struct rf_prefill_chunk){.embd = ri->img->embd,
                                                           .n = ri->span.count,
                                                           .grid_w = ri->img->grid_w,
                                                           .grid_h = ri->img->grid_h,
                                                           .n_pos = ri->img->n_pos};
            pos += ri->span.count;
        } else {
            uint32_t end = pos;
            while (end < to && m->seq[end] >= 0) {
                end++;
            }
            if (n_chunks == max_chunks) {
                ok = false;
                break;
            }
            chunks[n_chunks++] = (struct rf_prefill_chunk){.tokens = m->seq + pos, .n = end - pos};
            pos = end;
        }
    }
    if (ok) {
        ok = rf_engine_prefill_chunks(&m->e, chunks, n_chunks, logits, argmax);
    }
    free(chunks);
    return ok;
}

static uint32_t prefill_step_of(const struct model *m)
{
    return m->e.prefill_step > 0 ? m->e.prefill_step : PREFILL_STEP;
}

/* Next prefill step boundary from `from` toward `to` without splitting an image span. */
static uint32_t prefill_step_end(const struct model *m, uint32_t from, uint32_t to)
{
    const uint32_t step = prefill_step_of(m);
    uint32_t end = to - from > step ? from + step : to;
    for (size_t i = 0; i < m->n_req_images; i++) {
        const struct image_span *sp = &m->req_images[i].span;
        if (sp->start < end && end < sp->start + sp->count) {
            end = sp->start > from ? sp->start : sp->start + sp->count;
            return end > to ? to : end;
        }
    }
    return end;
}

static bool client_stopped(struct server *s, const struct conn *c)
{
    return rf_srv_stopping() || !rf_srv_between_tokens(s) || (c != nullptr && c->gone);
}

/* The prompt from `from` to `to` into the sequence (to >= from), in steps of prefill_step_of(m)
 * so that other requests are answered, a client that left stops it, and a stream gets progress.
 * Never splits an image span across steps. False on an engine error; *stopped is true if the
 * client left or the server is stopping. */
static bool prefill_to(struct generation *g, uint32_t from, uint32_t to, bool *stopped)
{
    struct server *s = g->s;
    const uint32_t step = prefill_step_of(s->m);
    while (from < to) {
        if (client_stopped(s, g->c)) {
            *stopped = true;
            return true;
        }
        const uint32_t end = prefill_step_end(s->m, from, to);
        const double start = rf_srv_now();
        if (!prefill_range(s, from, end, nullptr, nullptr)) {
            return false;
        }
        g->prompt_seconds += rf_srv_now() - start;
        from = end;
        s->act.state = SRV_STATE_PREFILLING;
        s->act.prefill_done = from;
        s->act.prefill_seconds = g->prompt_seconds;
        if (g->stream && g->c != nullptr && g->n_prompt - g->n_reused > step &&
            from < g->n_prompt) {
            rf_srv_stream_prefill(g->c, from, g->n_prompt);
        }
        if (client_stopped(s, g->c)) {
            *stopped = true;
            return true;
        }
    }
    return true;
}

/* Prefills up to `target` and saves `which`; false on an engine error. */
static bool save_one(struct generation *g, uint32_t *from, uint32_t target,
                     enum rf_engine_snapshot which, bool *stopped)
{
    if (!prefill_to(g, *from, target, stopped)) {
        return false;
    }
    if (*stopped) {
        return true;
    }
    if (!rf_engine_save(&g->s->m->e, which)) {
        return false;
    }
    *from = target;
    return true;
}

/*
 * Snapshots for the next requests to go back to, the prompt prefilled up to each (from
 * `from`): where its first message ends (the system prompt and tools, which a new conversation
 * may share), unless kept already, and where the model's turn starts (the prompt's last reply
 * header), which a request sending this turn back otherwise than the model writes it, or the
 * same prompt again, shares. The position the rest goes on from, or UINT32_MAX on an error.
 */
/* Pins the current sequence's newly saved HEAD (at position `head`) into the dedicated
 * base_slot so it survives full eviction of active conversation slots. */
static void pin_shared_base(struct server *s, uint32_t head)
{
    struct model *m = s->m;
    if (m->base_slot == UINT32_MAX || head < HEAD_MIN) {
        return;
    }
    struct cache *base = &m->caches[m->base_slot];
    if (base->n == head && common_prefix(base, m, head) == head) {
        return;
    }
    const uint32_t cur = (uint32_t)(s->cache - m->caches);
    if (rf_engine_use(&m->e, m->base_slot) && rf_engine_clone(&m->e, cur) &&
        rf_engine_restore(&m->e, RF_SNAPSHOT_HEAD)) {
        cache_store_prefix(base, m, head);
    }
    (void)rf_engine_use(&m->e, cur);
}

/* Picks which turn snapshot slot to save `reply` into (returns false if already saved there). */
static bool pick_turn_snap(const struct rf_engine *e, uint32_t reply, enum rf_engine_snapshot *out)
{
    enum rf_engine_snapshot victim = RF_SNAPSHOT_REPLY;
    uint32_t oldest_pos = UINT32_MAX;
    for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
        const uint32_t p = rf_engine_saved(e, turn_snaps[k]);
        if (p == reply) {
            return false;
        }
        if (p == UINT32_MAX) {
            *out = turn_snaps[k];
            return true;
        }
        if (p < oldest_pos) {
            oldest_pos = p;
            victim = turn_snaps[k];
        }
    }
    *out = victim;
    return true;
}

static void maybe_save_checkpoint(const struct generation *g, uint32_t pos, bool stopped)
{
    const struct server *s = g->s;
    const uint32_t save_thresh = s->kvcache_min_tokens < 2048u ? s->kvcache_min_tokens : 2048u;
    if (!stopped && pos > g->n_reused && pos - g->n_reused >= save_thresh) {
        save_prefix_to_disk(s, s->m, (uint32_t)(s->cache - s->m->caches), pos);
    }
}

static uint32_t save_points(struct generation *g, uint32_t from, bool *stopped)
{
    struct server *s = g->s;
    uint32_t head = g->head;
    uint32_t reply = g->reply >= from && g->reply < g->n_prompt ? g->reply : g->n_prompt;
    if (!g->chat) { /* a raw prompt: the first header after the first token, and the last */
        const int32_t header = s->m->e.reply_header;
        head = 1;
        while (head < g->n_prompt && s->m->seq[head] != header) {
            head++;
        }
        reply = g->n_prompt;
        for (uint32_t i = g->n_prompt; i-- > from;) {
            if (s->m->seq[i] == header) {
                reply = i;
                break;
            }
        }
    }
    if (!s->m->e.snapshots) {
        return from;
    }
    if (head > 0 && head >= from && head < g->n_prompt &&
        rf_engine_saved(&s->m->e, RF_SNAPSHOT_HEAD) != head) {
        if (!save_one(g, &from, head, RF_SNAPSHOT_HEAD, stopped)) {
            return UINT32_MAX;
        }
        if (!*stopped) {
            pin_shared_base(s, head);
            maybe_save_checkpoint(g, head, *stopped);
        }
    }
    enum rf_engine_snapshot turn_slot = RF_SNAPSHOT_REPLY;
    if (!*stopped && reply < g->n_prompt && reply > 0 && reply >= from &&
        pick_turn_snap(&s->m->e, reply, &turn_slot) &&
        !save_one(g, &from, reply, turn_slot, stopped)) {
        return UINT32_MAX;
    }
    return from;
}

/* Whether every logit in the vocabulary is finite (catches NaN/Inf before sampling). */
static bool logits_finite(const float *logits, uint32_t vocab)
{
    for (uint32_t i = 0; i < vocab; i++) {
        if (!isfinite(logits[i])) {
            return false;
        }
    }
    return true;
}

/* Plain decoding: the argmax, or a sample from the host logits, one token a pass. */
static bool decode(struct generation *g, uint32_t from)
{
    struct server *s = g->s;
    const bool greedy = rf_sampler_greedy(&g->sampler) && g->constraint == nullptr;
    float *logits = greedy ? nullptr : s->m->logits;
    int32_t next = 0;
    const struct rf_sample_params sp = g->sampler.p;
    const bool screen_sampled = !greedy && g->constraint == nullptr && sp.temperature > 0.0f &&
                                sp.min_p > 0.0f && sp.min_p <= 1.0f && sp.top_p >= 1.0f &&
                                sp.top_k == 0 && sp.presence_penalty == 0.0f &&
                                sp.frequency_penalty == 0.0f;
    if (screen_sampled) {
        rf_engine_set_screen_margin(&s->m->e, logf(sp.min_p) - 1e-2f);
    }
    const double start = rf_srv_now();
    bool ok = prefill_range(s, from, g->n_prompt, logits, greedy ? &next : nullptr);
    const double prompt = rf_srv_now() - start;
    g->prompt_seconds += prompt;
    while (ok) {
        if (!greedy) {
            if (!logits_finite(logits, s->m->e.vocab)) {
                ok = false;
                break;
            }
            rf_constraint_mask(g->constraint, logits);
        }
        const int32_t token = greedy ? next : rf_sample(&g->sampler, logits);
        if (token < 0 || (uint32_t)token >= s->m->e.vocab) {
            ok = false;
            break;
        }
        rf_sampler_accept(&g->sampler, token);
        rf_constraint_accept(g->constraint, token);
        if (!emit(g, token)) {
            break;
        }
        if (!rf_engine_step(&s->m->e, token, logits, greedy ? &next : nullptr)) {
            ok = false;
            break;
        }
    }
    if (screen_sampled) {
        rf_engine_set_screen_margin(&s->m->e, NAN);
    }
    g->generate_seconds = rf_srv_now() - start - prompt;
    return ok;
}

/* The sampler's token from a row of logits, for a round of drafts: as decode() takes each. */
static int32_t pick(void *ctx, float *logits)
{
    struct generation *g = ctx;
    if (!logits_finite(logits, g->s->m->e.vocab)) {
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
    struct generation *g = ctx;
    if (!logits_finite(logits, g->s->m->e.vocab)) {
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
    struct generation *g = ctx;
    if (!logits_finite(logits, g->s->m->e.vocab)) {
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
    struct generation *g = ctx;
    return rf_sampler_uniform(&g->sampler);
}

/* With the drafter: the tokens decode() would give, several a pass where its drafts are right. */
static bool speculate(struct generation *g, uint32_t from)
{
    struct server *s = g->s;
    g->spec_stats = (struct rf_spec_stats){0};
    const uint32_t steps = g->max_tokens; /* (rf_srv_generate() has cut it to the context) */
    const bool reject = g->sampler.p.temperature > 0.0f;
    const struct rf_spec_sampler sampler = {.pick = pick,
                                            .verify = reject ? verify_draft : nullptr,
                                            .verify_tree = reject ? verify_draft_tree : nullptr,
                                            .uniform = reject ? sampler_uniform : nullptr,
                                            .p = g->sampler.p,
                                            .constrained = g->constraint != nullptr,
                                            .ctx = g,
                                            .logits = s->m->logits};
    const double start = rf_srv_now();
    const int32_t *prompt = s->m->seq + from;
    const size_t n_prompt = g->n_prompt - from;
    rf_engine_set_lookup_history(&s->m->e, s->m->seq, g->n_prompt);
    const bool greedy = rf_sampler_greedy(&g->sampler) && g->constraint == nullptr;
    const bool ok =
        greedy ? rf_engine_speculate(&s->m->e, prompt, n_prompt, steps, emit, g, &g->spec_stats)
               : rf_engine_speculate_sampled(&s->m->e, prompt, n_prompt, steps, &sampler, emit, g,
                                             &g->spec_stats);
    g->prompt_seconds += g->spec_stats.prompt_seconds;
    g->generate_seconds = rf_srv_now() - start - g->spec_stats.prompt_seconds;
    return ok; /* (emit() has said whether the limit ended it, as for decode()) */
}

/* End of the last image span strictly before n_prompt, or `from` if none lies past `from`. */
static uint32_t last_image_end(const struct model *m, uint32_t from, uint32_t n_prompt)
{
    uint32_t img_end = from;
    for (size_t i = 0; i < m->n_req_images; i++) {
        const uint32_t end = m->req_images[i].span.start + m->req_images[i].span.count;
        if (end > img_end && end < n_prompt) {
            img_end = end;
        }
    }
    return img_end;
}

static bool has_image_after(const struct model *m, uint32_t from)
{
    for (size_t i = 0; i < m->n_req_images; i++) {
        const struct image_span *sp = &m->req_images[i].span;
        if (sp->start + sp->count > from) {
            return true;
        }
    }
    return false;
}

static void cache_clear(struct cache *c)
{
    if (c != nullptr) {
        c->n = 0;
        c->n_images = 0;
    }
}

static void cache_save(struct cache *c, const struct model *m, uint32_t pos)
{
    memcpy(c->tokens, m->seq, pos * sizeof *c->tokens);
    c->n = pos;
    cache_store_spans(c, m, pos);
}

static void activity_begin(struct server *s, const struct generation *g, uint32_t reused)
{
    s->act = (struct server_activity){
        .state = SRV_STATE_PREFILLING,
        .slot = s->cache != nullptr ? (int32_t)(s->cache - s->m->caches) : -1,
        .started = rf_srv_now(),
        .prompt_tokens = g->n_prompt,
        .cached_tokens = reused,
        .prefill_done = reused,
        .prefill_total = g->n_prompt};
    (void)snprintf(s->act.model, sizeof s->act.model, "%s", s->m->id);
    if (g->c != nullptr) {
        (void)snprintf(s->act.endpoint, sizeof s->act.endpoint, "%s", g->c->what);
    }
}

/* Generates after the prompt in s->m->seq; afterwards s->cache holds what its sequence does. */
bool rf_srv_generate(struct generation *g)
{
    struct server *s = g->s;
    const bool host_logits = !rf_sampler_greedy(&g->sampler) || g->constraint != nullptr;
    const bool drafting = s->m->e.drafter && (!host_logits || s->m->e.sample_rows > 0);
    const uint32_t reused = reuse_or_reset(s, g->n_prompt);
    if (reused == UINT32_MAX) {
        cache_clear(s->cache);
        return false;
    }
    g->n_reused = reused;
    activity_begin(s, g, reused);
    bool stopped = false;
    if (!rf_srv_encode_deferred_images(g, reused, &stopped)) {
        s->act = (struct server_activity){.slot = -1};
        cache_clear(s->cache);
        return false;
    }
    s->act.state = SRV_STATE_PREFILLING;
    uint32_t from = stopped ? reused : save_points(g, reused, &stopped);
    if (from == UINT32_MAX) {
        s->act = (struct server_activity){.slot = -1};
        cache_clear(s->cache);
        return false;
    }
    const uint32_t img_end = last_image_end(s->m, from, g->n_prompt);
    if (!stopped && img_end > from) {
        if (!prefill_to(g, from, img_end, &stopped)) {
            s->act = (struct server_activity){.slot = -1};
            cache_clear(s->cache);
            return false;
        }
        from = img_end;
    }
    const uint32_t step = prefill_step_of(s->m);
    if (!stopped && g->n_prompt > from && g->n_prompt - from > step) {
        const uint32_t tail = (g->n_prompt - from - 1) % step + 1;
        const uint32_t to = g->n_prompt - tail;
        if (!prefill_to(g, from, to, &stopped)) {
            s->act = (struct server_activity){.slot = -1};
            cache_clear(s->cache);
            return false;
        }
        from = to;
    }
    if (g->max_tokens == 0 || g->max_tokens > s->m->o->context - g->n_prompt) {
        g->max_tokens = s->m->o->context - g->n_prompt;
    }
    g->drafted = drafting && !has_image_after(s->m, from);
    s->act.drafted = g->drafted;
    const bool ok = stopped || (g->drafted ? speculate(g, from) : decode(g, from));
    s->prompt_tokens_total += g->n_prompt;
    s->cached_tokens_total += g->n_reused;
    s->generated_tokens_total += g->n_generated;
    s->act = (struct server_activity){.slot = -1};
    const uint32_t pos = rf_engine_position(&s->m->e);
    if (!ok || pos > g->n_prompt + g->n_generated) {
        cache_clear(s->cache);
        return ok;
    }
    cache_save(s->cache, s->m, pos);
    const uint32_t save_thresh = s->kvcache_min_tokens < 2048u ? s->kvcache_min_tokens : 2048u;
    if (!stopped && g->n_prompt > g->n_reused && g->n_prompt - g->n_reused >= save_thresh) {
        save_slot_to_disk(s, s->m, (uint32_t)(s->cache - s->m->caches));
    }
    return true;
}

/* ---------------------------------------------------------------- shared response parts */

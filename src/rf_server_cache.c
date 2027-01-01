/*
 * KV prefix caching, conversation slots, shared-prefix base pinning, snapshots, and
 * chunked prefill helpers (rf_server_internal.h).
 * Scheduling and batched decode/speculation live in rf_server_sched.c.
 */
#include "rf_server_internal.h"

#include "rf_engine.h"
#include "rf_kvcache.h"
#include "rf_sha256.h"
#include "rf_vocab.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static const struct req_image *req_image_at(const struct generation *g, uint32_t pos)
{
    for (size_t i = 0; i < g->n_req_images; i++) {
        if (g->req_images[i].span.start == pos) {
            return &g->req_images[i];
        }
    }
    return nullptr;
}

/* Length of the matching prefix of cache `c` and the prompt in `g->seq`, comparing image spans
 * by SHA-256 and count so two different images of one size never match and a match never splits
 * an image. */
static uint32_t common_prefix(const struct cache *c, const struct generation *g, uint32_t n_prompt)
{
    uint32_t same = 0;
    while (same < c->n && same < n_prompt) {
        const int32_t ct = c->tokens[same];
        const int32_t mt = g->seq[same];
        if (ct >= 0 && mt >= 0) {
            if (ct != mt) {
                break;
            }
            same++;
        } else if (ct < 0 && mt < 0) {
            const struct image_span *ci = rf_srv_cache_image_at(c, same);
            const struct req_image *ri = req_image_at(g, same);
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

/* Copies image/video spans ending at or before `limit` from g into dst. */
static void cache_store_spans(struct cache *dst, const struct generation *g, uint32_t limit)
{
    size_t count = 0;
    for (size_t i = 0; i < g->n_req_images; i++) {
        if (g->req_images[i].span.start + g->req_images[i].span.count <= limit) {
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
    for (size_t i = 0; i < g->n_req_images && dst->n_images < dst->cap_images; i++) {
        if (g->req_images[i].span.start + g->req_images[i].span.count <= limit) {
            dst->images[dst->n_images++] = g->req_images[i].span;
        }
    }
}

/* Copies [0..n) tokens and image spans from g into cache dst. */
static void cache_store_prefix(struct cache *dst, const struct generation *g, uint32_t n)
{
    memcpy(dst->tokens, g->seq, (size_t)n * sizeof *dst->tokens);
    dst->n = n;
    cache_store_spans(dst, g, n);
}

enum {
    KVCACHE_PERIODIC_DELTA = 8192u /* tokens grown since last save before periodic checkpoint */
};

static bool engine_save_cb(void *ctx, struct rf_kvcache_io *io)
{
    return rf_engine_save_state(ctx, io);
}

static void *kvwrite_worker(void *arg)
{
    struct server *s = arg;
    struct server_kv_writer *w = &s->kv_writer;
    (void)pthread_mutex_lock(&w->mu);
    for (;;) {
        while (w->pending == nullptr && !w->stop) {
            (void)pthread_cond_wait(&w->cv, &w->mu);
        }
        if (w->pending == nullptr && w->stop) {
            break;
        }
        struct rf_kvcache_blob *blob = w->pending;
        const uint32_t slot = w->pending_slot;
        const uint32_t tokens = w->pending_tokens;
        const bool ckpt = w->pending_ckpt;
        memcpy(w->writing_fp, w->pending_fp, RF_SHA256_BYTES);
        w->writing_tokens = tokens;
        w->writing = true;
        w->pending = nullptr;
        w->pending_tokens = 0;
        (void)pthread_cond_broadcast(&w->cv);
        (void)pthread_mutex_unlock(&w->mu);

        const double t0 = rf_srv_now();
        uint64_t written = 0;
        const bool ok = rf_kvcache_flush_blob(blob, &written);
        if (ok) {
            rf_srv_say(s, "cache %u: saved %s%u tokens to disk (%.1f MiB in %.2f s)", slot,
                       ckpt ? "checkpoint " : "", tokens, (double)written / (1024.0 * 1024.0),
                       rf_srv_now() - t0);
        } else {
            rf_srv_say(s, "cache %u: failed to save %s%u tokens to %s", slot,
                       ckpt ? "checkpoint " : "", tokens, s->o->cache_dir);
        }

        (void)pthread_mutex_lock(&w->mu);
        w->writing = false;
        w->writing_tokens = 0;
        (void)pthread_cond_broadcast(&w->cv);
    }
    (void)pthread_mutex_unlock(&w->mu);
    return nullptr;
}

void rf_srv_kvwrite_start(struct server *s)
{
    if (s->o->cache_dir == nullptr || s->kv_writer.running) {
        return;
    }
    struct server_kv_writer *w = &s->kv_writer;
    if (pthread_mutex_init(&w->mu, nullptr) != 0) {
        return;
    }
    if (pthread_cond_init(&w->cv, nullptr) != 0) {
        (void)pthread_mutex_destroy(&w->mu);
        return;
    }
    w->stop = false;
    if (pthread_create(&w->thread, nullptr, kvwrite_worker, s) != 0) {
        (void)pthread_cond_destroy(&w->cv);
        (void)pthread_mutex_destroy(&w->mu);
        return;
    }
    w->running = true;
}

static void rf_srv_kvwrite_drain(struct server *s)
{
    struct server_kv_writer *w = &s->kv_writer;
    if (!w->running) {
        return;
    }
    (void)pthread_mutex_lock(&w->mu);
    while (w->pending != nullptr || w->writing) {
        (void)pthread_cond_wait(&w->cv, &w->mu);
    }
    (void)pthread_mutex_unlock(&w->mu);
}

/* Waits only if an in-flight or queued disk write for `model_fp` has more tokens than
 * `min_tokens`, so hot-RAM turns never stall on unrelated background writes. */
static void kvwrite_drain_longer(struct server *s, const uint8_t model_fp[RF_SHA256_BYTES],
                                 uint32_t min_tokens)
{
    struct server_kv_writer *w = &s->kv_writer;
    if (!w->running) {
        return;
    }
    (void)pthread_mutex_lock(&w->mu);
    while ((w->pending != nullptr && w->pending_tokens > min_tokens &&
            memcmp(w->pending_fp, model_fp, RF_SHA256_BYTES) == 0) ||
           (w->writing && w->writing_tokens > min_tokens &&
            memcmp(w->writing_fp, model_fp, RF_SHA256_BYTES) == 0)) {
        (void)pthread_cond_wait(&w->cv, &w->mu);
    }
    (void)pthread_mutex_unlock(&w->mu);
}

void rf_srv_kvwrite_stop(struct server *s)
{
    struct server_kv_writer *w = &s->kv_writer;
    if (!w->running) {
        return;
    }
    (void)pthread_mutex_lock(&w->mu);
    w->stop = true;
    (void)pthread_cond_broadcast(&w->cv);
    (void)pthread_mutex_unlock(&w->mu);
    (void)pthread_join(w->thread, nullptr);
    (void)pthread_cond_destroy(&w->cv);
    (void)pthread_mutex_destroy(&w->mu);
    w->running = false;
}

static void kvwrite_enqueue(struct server *s, struct rf_kvcache_blob *blob, uint32_t slot,
                            uint32_t tokens, bool ckpt, const uint8_t model_fp[RF_SHA256_BYTES])
{
    struct server_kv_writer *w = &s->kv_writer;
    (void)pthread_mutex_lock(&w->mu);
    while (w->pending != nullptr && !w->stop) {
        (void)pthread_cond_wait(&w->cv, &w->mu);
    }
    if (w->stop) {
        (void)pthread_mutex_unlock(&w->mu);
        rf_kvcache_blob_free(blob);
        return;
    }
    w->pending = blob;
    w->pending_slot = slot;
    w->pending_tokens = tokens;
    w->pending_ckpt = ckpt;
    memcpy(w->pending_fp, model_fp, RF_SHA256_BYTES);
    (void)pthread_cond_broadcast(&w->cv);
    (void)pthread_mutex_unlock(&w->mu);
}

static void save_slot_to_disk(struct server *s, struct model *m, uint32_t slot, bool async_ok)
{
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || m->caches == nullptr ||
        slot >= m->e.sequences) {
        return;
    }
    struct cache *c = &m->caches[slot];
    if (c->n < s->kvcache_min_tokens || c->n == c->disk_saved_n || !rf_engine_use(&m->e, slot) ||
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
    if (async_ok && s->kv_writer.running) {
        struct rf_kvcache_blob *blob =
            rf_kvcache_capture(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, c->tokens,
                               c->n, spans, c->n_images, engine_save_cb, &m->e);
        free(spans);
        if (blob != nullptr) {
            c->disk_saved_n = c->n;
            kvwrite_enqueue(s, blob, slot, c->n, false, m->fingerprint);
            return;
        }
        /* Capture OOM/failure: fall through to synchronous streaming save. */
        spans = c->n_images > 0 ? malloc(c->n_images * sizeof *spans) : nullptr;
        if (c->n_images > 0 && spans == nullptr) {
            return;
        }
        for (size_t i = 0; i < c->n_images; i++) {
            spans[i].start = c->images[i].start;
            spans[i].count = c->images[i].count;
            memcpy(spans[i].sha256, c->images[i].sha256, RF_SHA256_BYTES);
        }
    }
    rf_srv_kvwrite_drain(s);
    const double t0 = rf_srv_now();
    uint64_t written = 0;
    const bool ok =
        rf_kvcache_save(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, c->tokens, c->n,
                        spans, c->n_images, engine_save_cb, &m->e, &written);
    free(spans);
    if (ok) {
        c->disk_saved_n = c->n;
        rf_srv_say(s, "cache %u: saved %u tokens to disk (%.1f MiB in %.2f s)", slot, c->n,
                   (double)written / (1024.0 * 1024.0), rf_srv_now() - t0);
    } else {
        rf_srv_say(s, "cache %u: failed to save %u tokens to %s", slot, c->n, s->o->cache_dir);
    }
}

void rf_srv_cache_save_slot_async(struct server *s, struct model *m, uint32_t slot)
{
    save_slot_to_disk(s, m, slot, true);
}

static struct rf_kvcache_span *collect_prefix_spans(const struct generation *g, uint32_t pos,
                                                    size_t *count_out)
{
    size_t n_spans = 0;
    for (size_t i = 0; i < g->n_req_images; i++) {
        if (g->req_images[i].span.start + g->req_images[i].span.count <= pos) {
            n_spans++;
        }
    }
    *count_out = n_spans;
    if (n_spans == 0) {
        return nullptr;
    }
    struct rf_kvcache_span *spans = malloc(n_spans * sizeof *spans);
    if (spans == nullptr) {
        return nullptr;
    }
    size_t k = 0;
    for (size_t i = 0; i < g->n_req_images && k < n_spans; i++) {
        if (g->req_images[i].span.start + g->req_images[i].span.count <= pos) {
            spans[k].start = g->req_images[i].span.start;
            spans[k].count = g->req_images[i].span.count;
            memcpy(spans[k].sha256, g->req_images[i].span.sha256, RF_SHA256_BYTES);
            k++;
        }
    }
    return spans;
}

static void record_disk_saved_pos(const struct generation *g, uint32_t pos)
{
    if (g->slot < g->m->e.sequences && pos > g->m->caches[g->slot].disk_saved_n) {
        g->m->caches[g->slot].disk_saved_n = pos;
    }
}

static void save_prefix_to_disk(const struct generation *g, uint32_t pos)
{
    struct server *s = g->s;
    struct model *m = g->m;
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || pos < s->kvcache_min_tokens ||
        !rf_engine_use(&m->e, g->slot) || rf_engine_position(&m->e) != pos) {
        return;
    }
    size_t n_spans = 0;
    struct rf_kvcache_span *spans = collect_prefix_spans(g, pos, &n_spans);
    if (n_spans > 0 && spans == nullptr) {
        return;
    }
    if (s->kv_writer.running) {
        struct rf_kvcache_blob *blob =
            rf_kvcache_capture(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, g->seq, pos,
                               spans, n_spans, engine_save_cb, &m->e);
        if (blob != nullptr) {
            free(spans);
            record_disk_saved_pos(g, pos);
            kvwrite_enqueue(s, blob, g->slot, pos, true, m->fingerprint);
            return;
        }
    }
    rf_srv_kvwrite_drain(s);
    const double t0 = rf_srv_now();
    uint64_t written = 0;
    const bool ok = rf_kvcache_save(s->o->cache_dir, s->o->cache_max_bytes, m->fingerprint, g->seq,
                                    pos, spans, n_spans, engine_save_cb, &m->e, &written);
    free(spans);
    if (ok) {
        record_disk_saved_pos(g, pos);
        rf_srv_say(s, "cache %u: saved checkpoint %u tokens to disk (%.1f MiB in %.2f s)", g->slot,
                   pos, (double)written / (1024.0 * 1024.0), rf_srv_now() - t0);
    } else {
        rf_srv_say(s, "cache %u: failed to save checkpoint %u tokens to %s", g->slot, pos,
                   s->o->cache_dir);
    }
}

void rf_srv_save_model_to_disk(struct server *s, struct model *m)
{
    if (s->o->cache_dir == nullptr || !m->loaded || !m->e.state_io || m->caches == nullptr) {
        return;
    }
    rf_srv_kvwrite_drain(s);
    for (uint32_t i = 0; i < m->n_slots; i++) {
        save_slot_to_disk(s, m, i, false);
    }
    if (m->base_slot != UINT32_MAX) {
        save_slot_to_disk(s, m, m->base_slot, false);
    }
}

struct disk_load_ctx {
    struct server *s;
    struct model *m;
    uint32_t slot;
};

// cppcheck-suppress constParameterCallback ; an rf_kvcache_load_fn
static bool disk_load_cb(void *ctx, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    const struct disk_load_ctx *lc = ctx;
    save_slot_to_disk(lc->s, lc->m, lc->slot, true);
    if (!rf_engine_use(&lc->m->e, lc->slot)) {
        return false;
    }
    return rf_engine_load_state(&lc->m->e, io, pos_out);
}

/* Attempts to restore a longer prefix from NVMe cache into `target_slot`. Returns > 0 on hit,
 * 0 on miss, or UINT32_MAX if a corrupt candidate failed mid-load (leaving target_slot reset). */
static uint32_t try_restore_from_disk(struct server *s, struct generation *g, uint32_t target_slot,
                                      uint32_t min_tokens)
{
    struct model *m = g->m;
    if (s->o->cache_dir == nullptr || !m->e.state_io || g->n_prompt <= min_tokens + 1u) {
        return 0;
    }
    kvwrite_drain_longer(s, m->fingerprint, min_tokens);
    struct rf_kvcache_span *spans =
        g->n_req_images > 0 ? malloc(g->n_req_images * sizeof *spans) : nullptr;
    if (g->n_req_images > 0 && spans == nullptr) {
        return 0;
    }
    for (size_t i = 0; i < g->n_req_images; i++) {
        spans[i].start = g->req_images[i].span.start;
        spans[i].count = g->req_images[i].span.count;
        memcpy(spans[i].sha256, g->req_images[i].span.sha256, RF_SHA256_BYTES);
    }
    struct disk_load_ctx lc = {.s = s, .m = m, .slot = target_slot};
    uint32_t restored = 0;
    const double t0 = rf_srv_now();
    const bool ok =
        rf_kvcache_restore_best(s->o->cache_dir, m->fingerprint, g->seq, g->n_prompt, spans,
                                g->n_req_images, min_tokens, disk_load_cb, &lc, &restored);
    free(spans);
    if (!ok) {
        m->caches[target_slot].n = 0;
        m->caches[target_slot].disk_saved_n = 0;
        m->caches[target_slot].n_images = 0;
        if (rf_engine_use(&m->e, target_slot)) {
            (void)rf_engine_reset(&m->e);
        }
        rf_srv_say(s, "cache %u: disk restore failed (corrupted cache removed)", target_slot);
        return UINT32_MAX;
    }
    if (restored > 0) {
        g->slot = target_slot;
        m->caches[target_slot].used = ++s->clock;
        m->caches[target_slot].pinned = true;
        m->caches[target_slot].disk_saved_n = restored;
        cache_store_prefix(&m->caches[target_slot], g, restored);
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

static uint32_t usable(struct generation *g, uint32_t i, int *snap_out, bool *older_turn)
{
    struct model *m = g->m;
    const struct cache *c = &m->caches[i];
    *snap_out = -1;
    *older_turn = false;
    const uint32_t same = common_prefix(c, g, g->n_prompt);
    if (same == 0 || !rf_engine_use(&m->e, i)) {
        return 0;
    }
    if (same == c->n && same < g->n_prompt && rf_engine_position(&m->e) == same) {
        return same;
    }
    uint32_t best_pos = 0;
    int best_snap = -1;
    for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
        const uint32_t saved = rf_engine_saved(&m->e, turn_snaps[k]);
        if (saved != UINT32_MAX && saved > best_pos && saved <= same && saved < g->n_prompt) {
            best_pos = saved;
            best_snap = (int)turn_snaps[k];
        }
    }
    if (best_pos == 0) {
        return 0;
    }
    *snap_out = best_snap;
    *older_turn = best_pos < latest_turn_pos(&m->e);
    return best_pos;
}

enum {
    HEAD_MIN = 64
};

static uint32_t fork_of(struct generation *g, uint32_t i, int *snap_out)
{
    struct model *m = g->m;
    const struct cache *c = &m->caches[i];
    *snap_out = -1;
    if (c->n < HEAD_MIN || !rf_engine_use(&m->e, i)) {
        return 0;
    }
    const uint32_t same = common_prefix(c, g, g->n_prompt);
    if (same < HEAD_MIN) {
        return 0;
    }
    uint32_t best = 0;
    int best_snap = -1;
    const bool is_base = i == m->base_slot;
    if (!is_base && same == c->n && same < g->n_prompt && rf_engine_position(&m->e) == same) {
        best = same;
        best_snap = -1;
    }
    const uint32_t head = rf_engine_saved(&m->e, RF_SNAPSHOT_HEAD);
    if (head != UINT32_MAX && head >= HEAD_MIN && head <= same && head < g->n_prompt &&
        head > best) {
        best = head;
        best_snap = RF_SNAPSHOT_HEAD;
    }
    if (!is_base) {
        for (size_t k = 0; k < sizeof turn_snaps / sizeof turn_snaps[0]; k++) {
            const uint32_t p = rf_engine_saved(&m->e, turn_snaps[k]);
            if (p != UINT32_MAX && p >= HEAD_MIN && p <= same && p < g->n_prompt && p > best) {
                best = p;
                best_snap = (int)turn_snaps[k];
            }
        }
    }
    *snap_out = best_snap;
    return best;
}

static uint32_t start_conversation(struct server *s, struct generation *g, uint32_t oldest,
                                   uint32_t donor, int donor_snap, uint32_t fork_pos)
{
    struct model *m = g->m;
    struct cache *c = &m->caches[oldest];
    g->slot = oldest;
    c->pinned = true;
    if (!rf_engine_use(&m->e, oldest)) {
        return UINT32_MAX;
    }
    if (c->n > 0) {
        save_slot_to_disk(s, m, oldest, true);
        rf_srv_say(s, "cache %u: starts over (it held %u tokens)", oldest, c->n);
    }
    c->n = 0;
    c->disk_saved_n = 0;
    c->n_images = 0;
    if (fork_pos > 0) {
        const bool cloned = donor == oldest || rf_engine_clone(&m->e, donor);
        const bool restored =
            donor_snap < 0 || rf_engine_restore(&m->e, (enum rf_engine_snapshot)donor_snap);
        if (cloned && restored) {
            cache_store_prefix(c, g, fork_pos);
            if (donor == m->base_slot) {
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
    return rf_engine_reset(&m->e) ? 0 : UINT32_MAX;
}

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

static void log_divergence(const struct server *s, const struct generation *g, uint32_t slot,
                           uint32_t same)
{
    const struct model *m = g->m;
    const struct cache *c = &m->caches[slot];
    if (c->n == 0) {
        return;
    }
    if (same >= g->n_prompt) {
        rf_srv_say(s, "cache %u: prompt ended at cached token %u/%u", slot, same, c->n);
        return;
    }
    if (same >= c->n) {
        return;
    }
    const int32_t ct = c->tokens[same];
    const int32_t mt = g->seq[same];
    if (ct < 0 && mt < 0) {
        rf_srv_say(s, "cache %u: diverged at token %u/%u (different image span)", slot, same, c->n);
        return;
    }
    char ca[96];
    char pr[96];
    format_token_brief(&m->e.tokenizer.vocab, ct, ca, sizeof ca);
    format_token_brief(&m->e.tokenizer.vocab, mt, pr, sizeof pr);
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

static struct slot_match scan_in_memory_slots(struct generation *g)
{
    struct model *m = g->m;
    struct slot_match res = {
        .best_snap = -1, .donor_snap = -1, .oldest = UINT32_MAX, .closest = UINT32_MAX};
    for (uint32_t i = 0; i < m->n_slots; i++) {
        const struct cache *c = &m->caches[i];
        if (c->pinned) {
            continue;
        }
        const uint32_t same = common_prefix(c, g, g->n_prompt);
        if (c->n > 0 && (res.closest == UINT32_MAX || same > res.closest_same)) {
            res.closest = i;
            res.closest_same = same;
        }
        int snap = -1;
        bool older = false;
        const uint32_t here = usable(g, i, &snap, &older);
        if (here > res.from) {
            res.best = i;
            res.from = here;
            res.best_snap = snap;
            res.best_older = older;
        }
        int fsnap = -1;
        const uint32_t its_fork = fork_of(g, i, &fsnap);
        if (its_fork > res.fork_pos) {
            res.donor = i;
            res.donor_snap = fsnap;
            res.fork_pos = its_fork;
        }
        if (res.oldest == UINT32_MAX || c->used < m->caches[res.oldest].used) {
            res.oldest = i;
        }
    }
    if (m->base_slot != UINT32_MAX) {
        int bsnap = -1;
        const uint32_t base_fork = fork_of(g, m->base_slot, &bsnap);
        if (base_fork > res.fork_pos) {
            res.donor = m->base_slot;
            res.donor_snap = bsnap;
            res.fork_pos = base_fork;
        }
    }
    return res;
}

/* Acquires and pins an unpinned cache slot for `g` (reusing the longest match, restoring from
 * NVMe, forking from base_slot/donor, or resetting the LRU unpinned slot). Sets g->slot and
 * returns the position to continue from, or UINT32_MAX on error. */
uint32_t rf_srv_cache_acquire(struct server *s, struct generation *g)
{
    struct model *m = g->m;
    struct slot_match sm = scan_in_memory_slots(g);
    if (sm.oldest == UINT32_MAX) {
        return UINT32_MAX;
    }
    if (sm.from > 0 && sm.best_older && sm.oldest != sm.best && sm.fork_pos >= sm.from) {
        sm.from = 0;
    }
    const uint32_t in_mem_best = sm.from > sm.fork_pos ? sm.from : sm.fork_pos;
    const uint32_t disk_pos = try_restore_from_disk(s, g, sm.oldest, in_mem_best);
    if (disk_pos > 0 && disk_pos != UINT32_MAX) {
        return disk_pos;
    }
    if (disk_pos == UINT32_MAX) {
        if (sm.oldest == sm.best) {
            sm.from = 0;
        }
        if (sm.oldest == sm.donor) {
            sm.fork_pos = 0;
        }
    }
    const uint32_t chosen = sm.from > 0 ? sm.best : sm.oldest;
    m->caches[chosen].used = ++s->clock;
    if (sm.from == 0) {
        if (sm.closest != UINT32_MAX) {
            log_divergence(s, g, sm.closest, sm.closest_same);
        }
        return start_conversation(s, g, sm.oldest, sm.donor, sm.donor_snap, sm.fork_pos);
    }
    g->slot = sm.best;
    struct cache *c = &m->caches[sm.best];
    c->pinned = true;
    if (!rf_engine_use(&m->e, sm.best)) {
        return UINT32_MAX;
    }
    if (sm.best_snap < 0) {
        return sm.from;
    }
    log_divergence(s, g, sm.best, common_prefix(c, g, g->n_prompt));
    rf_srv_say(s, "cache %u: back to its snapshot at token %u of %u", sm.best, sm.from, c->n);
    if (rf_engine_restore(&m->e, (enum rf_engine_snapshot)sm.best_snap)) {
        c->n = sm.from;
        if (c->disk_saved_n > sm.from) {
            c->disk_saved_n = 0;
        }
        cache_truncate_images(c, sm.from);
        return sm.from;
    }
    c->n = 0;
    c->disk_saved_n = 0;
    c->n_images = 0;
    return rf_engine_reset(&m->e) ? 0 : UINT32_MAX;
}

/* Prefills [from, to) of g->seq (which may contain image embedding spans) into g->slot. */
bool rf_srv_cache_prefill_range(struct generation *g, uint32_t from, uint32_t to, float *logits,
                                int32_t *argmax)
{
    struct model *m = g->m;
    if (!rf_engine_use(&m->e, g->slot)) {
        return false;
    }
    if (g->n_req_images == 0) {
        return rf_engine_prefill(&m->e, g->seq + from, to - from, logits, argmax);
    }
    const size_t max_chunks = 2u * g->n_req_images + 1u;
    struct rf_prefill_chunk *chunks = malloc(max_chunks * sizeof *chunks);
    if (chunks == nullptr) {
        return false;
    }
    size_t n_chunks = 0;
    uint32_t pos = from;
    bool ok = true;
    while (pos < to) {
        if (g->seq[pos] < 0) {
            const struct req_image *ri = req_image_at(g, pos);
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
            while (end < to && g->seq[end] >= 0) {
                end++;
            }
            if (n_chunks == max_chunks) {
                ok = false;
                break;
            }
            chunks[n_chunks++] = (struct rf_prefill_chunk){.tokens = g->seq + pos, .n = end - pos};
            pos = end;
        }
    }
    if (ok) {
        ok = rf_engine_prefill_chunks(&m->e, chunks, n_chunks, logits, argmax);
    }
    free(chunks);
    return ok;
}

uint32_t rf_srv_cache_prefill_step_of(const struct model *m)
{
    return m->e.prefill_step > 0 ? m->e.prefill_step : PREFILL_STEP;
}

uint32_t rf_srv_cache_step_end(const struct generation *g, uint32_t from, uint32_t to,
                               uint32_t max_step)
{
    uint32_t end = to - from > max_step ? from + max_step : to;
    for (size_t i = 0; i < g->n_req_images; i++) {
        const struct image_span *sp = &g->req_images[i].span;
        if (sp->start < end && end < sp->start + sp->count) {
            end = sp->start > from ? sp->start : sp->start + sp->count;
            return end > to ? to : end;
        }
    }
    return end;
}

void rf_srv_cache_pin_head(struct server *s, const struct generation *g, uint32_t head)
{
    (void)s;
    struct model *m = g->m;
    if (m->base_slot == UINT32_MAX || head < HEAD_MIN) {
        return;
    }
    struct cache *base = &m->caches[m->base_slot];
    if (base->n == head && common_prefix(base, g, head) == head) {
        return;
    }
    if (rf_engine_use(&m->e, m->base_slot) && rf_engine_clone(&m->e, g->slot) &&
        rf_engine_restore(&m->e, RF_SNAPSHOT_HEAD)) {
        cache_store_prefix(base, g, head);
    }
    (void)rf_engine_use(&m->e, g->slot);
}

bool rf_srv_cache_pick_turn_snap(const struct rf_engine *e, uint32_t reply,
                                 enum rf_engine_snapshot *out)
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

void rf_srv_cache_maybe_save_checkpoint(const struct generation *g, uint32_t pos, bool stopped)
{
    const struct server *s = g->s;
    const uint32_t save_thresh = s->kvcache_min_tokens < 2048u ? s->kvcache_min_tokens : 2048u;
    if (!stopped && pos > g->n_reused && pos - g->n_reused >= save_thresh) {
        save_prefix_to_disk(g, pos);
    }
}

uint32_t rf_srv_cache_last_image_end(const struct generation *g, uint32_t from, uint32_t n_prompt)
{
    uint32_t img_end = from;
    for (size_t i = 0; i < g->n_req_images; i++) {
        const uint32_t end = g->req_images[i].span.start + g->req_images[i].span.count;
        if (end > img_end && end < n_prompt) {
            img_end = end;
        }
    }
    return img_end;
}

bool rf_srv_cache_has_image_after(const struct generation *g, uint32_t from)
{
    for (size_t i = 0; i < g->n_req_images; i++) {
        const struct image_span *sp = &g->req_images[i].span;
        if (sp->start + sp->count > from) {
            return true;
        }
    }
    return false;
}

/* Finalizes KV cache metadata for g->slot and unpins the slot (zero disk I/O). Returns true when
 * the slot has grown enough since its last disk checkpoint to warrant a post-response async save.
 */
bool rf_srv_cache_release(struct generation *g, bool ok, bool stopped)
{
    const struct server *s = g->s;
    struct model *m = g->m;
    if (g->slot == UINT32_MAX || m == nullptr || m->caches == nullptr) {
        return false;
    }
    struct cache *c = &m->caches[g->slot];
    c->pinned = false;
    if (!rf_engine_use(&m->e, g->slot)) {
        c->n = 0;
        c->disk_saved_n = 0;
        c->n_images = 0;
        return false;
    }
    const uint32_t pos = rf_engine_position(&m->e);
    if (!ok || pos > g->n_prompt + g->n_generated) {
        c->n = 0;
        c->disk_saved_n = 0;
        c->n_images = 0;
        return false;
    }
    cache_store_prefix(c, g, pos);
    if (stopped || s->o->cache_dir == nullptr || !m->e.state_io || c->n < s->kvcache_min_tokens) {
        return false;
    }
    const uint32_t periodic_delta = s->kvcache_min_tokens > KVCACHE_PERIODIC_DELTA
                                        ? s->kvcache_min_tokens
                                        : KVCACHE_PERIODIC_DELTA;
    return c->n >= c->disk_saved_n + periodic_delta;
}

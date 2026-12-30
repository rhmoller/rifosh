/*
 * Vision/video embedding & metadata caches, deferred decoding/encoding, BPE prefix adoption,
 * and multimodal chat prompt assembly (rf_server_internal.h).
 */
#include "rf_server_internal.h"

#include "rf_base64.h"
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_engine.h"
#include "rf_image.h"
#include "rf_sha256.h"
#include "rf_tokenizer.h"
#include "rf_video.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t tokenize_part(struct server *s, const char *text, size_t from, size_t to,
                            const struct rf_span *plain, size_t n_plain, struct rf_span *moved,
                            size_t at)
{
    size_t n = 0;
    for (size_t i = 0; i < n_plain; i++) {
        const size_t a = plain[i].start > from ? plain[i].start : from;
        const size_t end = plain[i].start + plain[i].size;
        const size_t b = end < to ? end : to;
        if (a < b) {
            moved[n++] = (struct rf_span){.start = a - from, .size = b - a};
        }
    }
    const size_t room = at < s->m->o->context ? s->m->o->context - at : 0;
    return rf_tokenize_marked(&s->m->e.tokenizer, text + from, to - from, moved, n,
                              room > 0 ? s->m->seq + at : nullptr, room);
}

static void update_marks(size_t pos_byte, size_t k, const size_t cuts[2], bool mark_set[2],
                         uint32_t *marks, bool force)
{
    const uint32_t tok = k < UINT32_MAX ? (uint32_t)k : UINT32_MAX;
    for (int m = 0; m < 2; m++) {
        if (!mark_set[m] && (force || pos_byte == cuts[m])) {
            marks[m] = tok;
            mark_set[m] = true;
        }
    }
}

/* Inputs for matching a cached sequence against a rendered chat prompt. */
struct prefix_prompt {
    const char *text;
    size_t text_len;
    const struct rf_span *plain;
    size_t n_plain;
    const struct rf_chat_image *images;
    const uint8_t (*hashes)[RF_SHA256_BYTES];
    size_t n_images;
    size_t cuts[2];
};

struct prefix_match {
    size_t byte_pos;
    size_t img_i;
    uint32_t marks[2];
    bool mark_set[2];
};

/* Advances *plain_i past empty spans and spans ending at or before byte_pos. */
static void skip_past_plain(const struct prefix_prompt *pp, size_t byte_pos, size_t *plain_i)
{
    while (*plain_i < pp->n_plain &&
           (pp->plain[*plain_i].size == 0 ||
            pp->plain[*plain_i].start + pp->plain[*plain_i].size <= byte_pos)) {
        (*plain_i)++;
    }
}

/* Verifies that a cached text token at byte_pos matches pp->text and obeys image, cut, and
 * plain-span control rules (plain spans suppress control-token splitting, not normal BPE merges
 * across their edges, matching rf_tokenize_marked). Returns decoded byte length, or 0 on mismatch.
 */
static size_t match_cached_token(const struct rf_tokenizer *t, int32_t tok,
                                 const struct prefix_prompt *pp, size_t byte_pos, size_t img_i,
                                 const bool mark_set[2], size_t *plain_i)
{
    if (img_i < pp->n_images && pp->images[img_i].offset == byte_pos) {
        return 0;
    }
    char piece[512];
    const size_t plen = rf_vocab_decode(&t->vocab, tok, piece, sizeof piece);
    if (plen == 0 || plen > sizeof piece || byte_pos + plen > pp->text_len ||
        memcmp(pp->text + byte_pos, piece, plen) != 0) {
        return 0;
    }
    if (img_i < pp->n_images && pp->images[img_i].offset < byte_pos + plen) {
        return 0;
    }
    for (int m = 0; m < 2; m++) {
        if (!mark_set[m] && pp->cuts[m] > byte_pos && pp->cuts[m] < byte_pos + plen) {
            return 0;
        }
    }
    skip_past_plain(pp, byte_pos, plain_i);
    if (*plain_i < pp->n_plain && pp->plain[*plain_i].start < byte_pos + plen &&
        rf_tokenizer_is_control(t, tok)) {
        return 0;
    }
    return plen;
}

/* Checks whether cache slot `c`'s entire token sequence decodes byte-for-byte to a clean prefix
 * of `pp->text` (strictly shorter than `pp->text_len` and not ending strictly inside a plain
 * span). Prevents non-canonical BPE splits sampled in a previous assistant reply from breaking
 * live KV-cache continuation when the reply comes back as text. */
static bool match_cached_slot(const struct model *m, const struct cache *c,
                              const struct prefix_prompt *pp, struct prefix_match *out)
{
    if (c->n == 0 || c->n >= m->o->context) {
        return false;
    }
    struct prefix_match res = {0};
    size_t plain_i = 0;
    uint32_t t = 0;
    while (t < c->n) {
        update_marks(res.byte_pos, t, pp->cuts, res.mark_set, res.marks, false);
        if (c->tokens[t] < 0) {
            if (res.img_i >= pp->n_images || pp->images[res.img_i].offset != res.byte_pos) {
                return false;
            }
            const struct image_span *ci = rf_srv_cache_image_at(c, t);
            if (ci == nullptr || t + ci->count > c->n ||
                ci->count != m->req_images[res.img_i].known_tokens ||
                memcmp(ci->sha256, pp->hashes[res.img_i], RF_SHA256_BYTES) != 0) {
                return false;
            }
            t += ci->count;
            res.img_i++;
        } else {
            const size_t plen = match_cached_token(&m->e.tokenizer, c->tokens[t], pp, res.byte_pos,
                                                   res.img_i, res.mark_set, &plain_i);
            if (plen == 0) {
                return false;
            }
            res.byte_pos += plen;
            t++;
        }
    }
    if (res.byte_pos >= pp->text_len) {
        return false;
    }
    skip_past_plain(pp, res.byte_pos, &plain_i);
    if (plain_i < pp->n_plain && res.byte_pos > pp->plain[plain_i].start &&
        res.byte_pos < pp->plain[plain_i].start + pp->plain[plain_i].size) {
        return false;
    }
    update_marks(res.byte_pos, c->n, pp->cuts, res.mark_set, res.marks, false);
    *out = res;
    return true;
}

static void consider_prefix_slot(const struct model *m, uint32_t slot,
                                 const struct prefix_prompt *pp, uint32_t *best,
                                 struct prefix_match *best_m)
{
    if (m->caches[slot].pinned) {
        return;
    }
    if (*best != UINT32_MAX && m->caches[slot].n <= m->caches[*best].n) {
        return;
    }
    struct prefix_match cur = {0};
    if (match_cached_slot(m, &m->caches[slot], pp, &cur)) {
        *best = slot;
        *best_m = cur;
    }
}

/* Copies the longest byte-matching active cache slot's tokens into s->m->seq (re-indexing any
 * image spans into s->m->req_images) and advances pos_byte/k/img_i past it. */
static bool adopt_cached_prefix(struct server *s, const struct prefix_prompt *pp, uint32_t *marks,
                                bool mark_set[2], size_t *pos_byte, size_t *k, size_t *img_i)
{
    struct model *m = s->m;
    uint32_t best = UINT32_MAX;
    struct prefix_match best_m = {0};
    for (uint32_t i = 0; i < m->n_slots; i++) {
        consider_prefix_slot(m, i, pp, &best, &best_m);
    }
    if (m->base_slot != UINT32_MAX) {
        consider_prefix_slot(m, m->base_slot, pp, &best, &best_m);
    }
    if (best == UINT32_MAX) {
        return false;
    }
    const struct cache *c = &m->caches[best];
    memcpy(m->seq, c->tokens, (size_t)c->n * sizeof *m->seq);
    size_t placed = 0;
    for (uint32_t t = 0; t < c->n;) {
        if (m->seq[t] < 0) {
            const struct image_span *ci = rf_srv_cache_image_at(c, t);
            if (ci == nullptr || placed >= m->cap_req_images) {
                return false;
            }
            const int32_t neg_id = -(int32_t)(placed + 1);
            for (uint32_t j = 0; j < ci->count; j++) {
                m->seq[t + j] = neg_id;
            }
            m->req_images[placed].span = *ci;
            t += ci->count;
            placed++;
        } else {
            t++;
        }
    }
    for (int j = 0; j < 2; j++) {
        if (best_m.mark_set[j]) {
            marks[j] = best_m.marks[j];
            mark_set[j] = true;
        }
    }
    *pos_byte = best_m.byte_pos;
    *k = c->n;
    *img_i = placed;
    return true;
}

/* The prompt's tokens, a stretch at a time between the cuts (tokenize_prompt); SIZE_MAX for
 * no memory. */
static size_t tokenize_cut(struct server *s, const char *text, size_t n,
                           const struct rf_span *plain, size_t n_plain, const size_t *cuts,
                           uint32_t *marks)
{
    const struct prefix_prompt pp = {
        .text = text,
        .text_len = n,
        .plain = plain,
        .n_plain = n_plain,
        .cuts = {cuts[0] < n ? cuts[0] : n, cuts[1] < n ? cuts[1] : n}};
    bool mark_set[2] = {false, false};
    size_t pos_byte = 0;
    size_t k = 0;
    size_t img_i = 0;
    (void)adopt_cached_prefix(s, &pp, marks, mark_set, &pos_byte, &k, &img_i);
    struct rf_span *moved = n_plain > 0 ? malloc(n_plain * sizeof *moved) : nullptr;
    if (n_plain > 0 && moved == nullptr) {
        return SIZE_MAX;
    }
    while (pos_byte < n && k != SIZE_MAX) {
        update_marks(pos_byte, k, pp.cuts, mark_set, marks, false);
        size_t stop = n;
        for (int m = 0; m < 2; m++) {
            if (!mark_set[m] && pp.cuts[m] > pos_byte && pp.cuts[m] < stop) {
                stop = pp.cuts[m];
            }
        }
        const size_t part = tokenize_part(s, text, pos_byte, stop, plain, n_plain, moved, k);
        k = part == SIZE_MAX || k + part < k ? SIZE_MAX : k + part;
        pos_byte = stop;
    }
    if (k != SIZE_MAX) {
        update_marks(pos_byte, k, pp.cuts, mark_set, marks, true);
    }
    free(moved);
    return k;
}

/*
 * The prompt's tokens into s->m->seq, a stretch at a time: [0, cuts[0]), [cuts[0], cuts[1]) and the
 * rest, so that marks[i] is the token cuts[i] begins. Each cut is before a control token, where
 * the whole would split too. Without cuts, the whole at once.
 */
bool rf_srv_tokenize_prompt(struct server *s, const char *text, size_t n,
                            const struct rf_span *plain, size_t n_plain, const size_t *cuts,
                            uint32_t *marks, uint32_t *count, char *error, size_t error_size,
                            int *status)
{
    /* refused by its bytes first, when no tokenizing could make it fit: a long word costs ~0.4
     * s a MiB to tokenize, and nothing else is served meanwhile */
    const size_t longest = s->m->e.tokenizer.longest > 0 ? s->m->e.tokenizer.longest : 1;
    const size_t least = n / longest + (n % longest != 0 ? 1 : 0);
    if (least >= s->m->o->context) {
        (void)snprintf(error, error_size, "the prompt is at least %zu tokens; the context holds %u",
                       least, s->m->o->context - 1);
        *status = 400;
        return false;
    }
    const size_t k = cuts == nullptr ? rf_tokenize_marked(&s->m->e.tokenizer, text, n, plain,
                                                          n_plain, s->m->seq, s->m->o->context)
                                     : tokenize_cut(s, text, n, plain, n_plain, cuts, marks);
    if (k == SIZE_MAX) {
        (void)snprintf(error, error_size, "out of memory");
        *status = 500;
        return false;
    }
    if (k == 0 || k >= s->m->o->context) {
        (void)snprintf(error, error_size, "the prompt is %zu tokens; the context holds %u", k,
                       s->m->o->context - 1);
        *status = 400;
        return false;
    }
    *count = (uint32_t)k;
    return true;
}

static void embd_cache_pin_ptr(struct model *m, const struct rf_vision_image *img)
{
    for (size_t i = 0; img != nullptr && i < EMBD_CACHE_SLOTS; i++) {
        if (&m->embd_cache[i].img == img) {
            m->embd_cache[i].pin_count++;
            return;
        }
    }
}

static void embd_cache_unpin_ptr(struct model *m, const struct rf_vision_image *img)
{
    for (size_t i = 0; img != nullptr && i < EMBD_CACHE_SLOTS; i++) {
        if (&m->embd_cache[i].img == img && m->embd_cache[i].pin_count > 0) {
            m->embd_cache[i].pin_count--;
            return;
        }
    }
}

/* Frees raw bytes retained for deferred image/video encoding. */
static void free_deferred_raw(struct model *m)
{
    for (size_t i = 0; i < m->cap_req_images; i++) {
        free(m->req_images[i].raw);
        m->req_images[i].raw = nullptr;
        m->req_images[i].raw_len = 0;
    }
}

/* Releases an array of per-request image/video references and decrements embd_cache pin counts. */
void rf_srv_free_req_images(struct model *m, struct req_image *imgs, size_t cap)
{
    if (imgs == nullptr) {
        return;
    }
    for (size_t i = 0; i < cap; i++) {
        embd_cache_unpin_ptr(m, imgs[i].img);
        rf_vision_image_free(&imgs[i].owned);
        free(imgs[i].raw);
    }
    free(imgs);
}

/* Releases the current request's staging image/video references and unpins their embd_cache slots.
 */
void rf_srv_clear_req_images(struct model *m)
{
    for (size_t i = 0; i < m->cap_req_images; i++) {
        embd_cache_unpin_ptr(m, m->req_images[i].img);
        rf_vision_image_free(&m->req_images[i].owned);
        free(m->req_images[i].raw);
        m->req_images[i] = (struct req_image){0};
    }
    m->n_req_images = 0;
}

static bool model_reserve_req_images(struct model *m, size_t need)
{
    if (need <= m->cap_req_images) {
        return true;
    }
    struct req_image *grown = realloc(m->req_images, need * sizeof *grown);
    if (grown == nullptr) {
        return false;
    }
    memset(grown + m->cap_req_images, 0, (need - m->cap_req_images) * sizeof *grown);
    m->req_images = grown;
    m->cap_req_images = need;
    return true;
}

static void video_pair_sha(const uint8_t vid_sha[RF_SHA256_BYTES], uint32_t pair_idx,
                           uint8_t out[RF_SHA256_BYTES])
{
    uint8_t buf[RF_SHA256_BYTES + 4];
    memcpy(buf, vid_sha, RF_SHA256_BYTES);
    buf[RF_SHA256_BYTES] = (uint8_t)(pair_idx & 0xFFu);
    buf[RF_SHA256_BYTES + 1] = (uint8_t)((pair_idx >> 8) & 0xFFu);
    buf[RF_SHA256_BYTES + 2] = (uint8_t)((pair_idx >> 16) & 0xFFu);
    buf[RF_SHA256_BYTES + 3] = (uint8_t)((pair_idx >> 24) & 0xFFu);
    rf_sha256(buf, sizeof buf, out);
}

static const struct video_entry *video_cache_get(struct model *m,
                                                 const uint8_t sha[RF_SHA256_BYTES])
{
    for (size_t i = 0; i < VIDEO_CACHE_SLOTS; i++) {
        struct video_entry *e = &m->video_cache[i];
        if (e->used && memcmp(e->sha256, sha, RF_SHA256_BYTES) == 0) {
            e->last_used = ++m->video_clock;
            return e;
        }
    }
    return nullptr;
}

static void video_cache_put(struct model *m, const uint8_t sha[RF_SHA256_BYTES], uint32_t n_pairs,
                            const double *timestamps)
{
    if (n_pairs == 0 || timestamps == nullptr) {
        return;
    }
    double *copy = malloc(n_pairs * sizeof *copy);
    if (copy == nullptr) {
        return;
    }
    memcpy(copy, timestamps, n_pairs * sizeof *copy);
    size_t victim = 0;
    for (size_t i = 0; i < VIDEO_CACHE_SLOTS; i++) {
        if (!m->video_cache[i].used ||
            memcmp(m->video_cache[i].sha256, sha, RF_SHA256_BYTES) == 0) {
            victim = i;
            break;
        }
        if (m->video_cache[i].last_used < m->video_cache[victim].last_used) {
            victim = i;
        }
    }
    struct video_entry *e = &m->video_cache[victim];
    free(e->pair_timestamps);
    e->used = true;
    memcpy(e->sha256, sha, RF_SHA256_BYTES);
    e->n_pairs = n_pairs;
    e->pair_timestamps = copy;
    e->last_used = ++m->video_clock;
}

/* Returns the token count of an image already present in any KV cache slot (by SHA-256), or 0. */
static uint32_t cached_image_tokens(const struct model *m, const uint8_t sha[RF_SHA256_BYTES])
{
    for (uint32_t s = 0; s < m->e.sequences; s++) {
        const struct cache *c = &m->caches[s];
        for (size_t j = 0; j < c->n_images; j++) {
            if (memcmp(c->images[j].sha256, sha, RF_SHA256_BYTES) == 0) {
                return c->images[j].count;
            }
        }
    }
    return 0;
}

/* Finds a cached vision embedding by SHA-256 and pins it for the current request, or null. */
static const struct rf_vision_image *embd_cache_get(struct model *m,
                                                    const uint8_t sha[RF_SHA256_BYTES])
{
    for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
        struct embd_entry *e = &m->embd_cache[i];
        if (e->used && memcmp(e->sha256, sha, RF_SHA256_BYTES) == 0) {
            e->last_used = ++m->embd_clock;
            e->pin_count++;
            return &e->img;
        }
    }
    return nullptr;
}

/* Inserts *img (taking ownership of its embd) into embd_cache and pins it; returns a pointer to
 * the cached entry, or null if all slots are pinned by active requests (caller keeps *img). */
static const struct rf_vision_image *
embd_cache_put(struct model *m, const uint8_t sha[RF_SHA256_BYTES], struct rf_vision_image *img)
{
    size_t victim = EMBD_CACHE_SLOTS;
    for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
        if (!m->embd_cache[i].used) {
            victim = i;
            break;
        }
        if (m->embd_cache[i].pin_count == 0 &&
            (victim == EMBD_CACHE_SLOTS ||
             m->embd_cache[i].last_used < m->embd_cache[victim].last_used)) {
            victim = i;
        }
    }
    if (victim == EMBD_CACHE_SLOTS) {
        return nullptr;
    }
    struct embd_entry *e = &m->embd_cache[victim];
    rf_vision_image_free(&e->img);
    e->used = true;
    e->pin_count = 1;
    memcpy(e->sha256, sha, RF_SHA256_BYTES);
    e->img = *img;
    *img = (struct rf_vision_image){0};
    e->last_used = ++m->embd_clock;
    return &e->img;
}

// cppcheck-suppress constParameterCallback ; an rf_encode_progress_fn
static bool on_encode_progress(void *ctx, uint32_t done, uint32_t total)
{
    const struct encode_ctx *ec = ctx;
    ec->s->act.state = SRV_STATE_ENCODING;
    ec->s->act.encode_done = done;
    ec->s->act.encode_total = total;
    if (ec->s->act.model[0] == '\0' && ec->s->m != nullptr) {
        ec->s->act.started = rf_srv_now();
        (void)snprintf(ec->s->act.model, sizeof ec->s->act.model, "%s", ec->s->m->id);
        if (ec->c != nullptr) {
            (void)snprintf(ec->s->act.endpoint, sizeof ec->s->act.endpoint, "%s", ec->c->what);
        }
    }
    if (rf_srv_stopping() || !rf_srv_between_tokens(ec->s) || (ec->c != nullptr && ec->c->gone)) {
        return false;
    }
    if (ec->stream && ec->c != nullptr) {
        rf_srv_stream_encode(ec->c, done, total);
    }
    return !rf_srv_stopping() && (ec->c == nullptr || !ec->c->gone) && rf_srv_between_tokens(ec->s);
}

/* Finds an already-encoded image in req_images[0..limit) matching sha (when embd_cache was full
 * of pinned entries), or null. */
static const struct rf_vision_image *find_req_encoded(struct model *m, size_t limit,
                                                      const uint8_t sha[RF_SHA256_BYTES])
{
    for (size_t j = 0; j < limit; j++) {
        if (m->req_images[j].img != nullptr &&
            memcmp(m->req_images[j].span.sha256, sha, RF_SHA256_BYTES) == 0) {
            embd_cache_pin_ptr(m, m->req_images[j].img);
            return m->req_images[j].img;
        }
    }
    return nullptr;
}

/* Finds retained raw bytes for a deferred image by SHA-256 across req_images. */
static const struct req_image *find_deferred_raw(const struct model *m,
                                                 const uint8_t sha[RF_SHA256_BYTES])
{
    for (size_t j = 0; j < m->n_req_images; j++) {
        if (m->req_images[j].raw != nullptr &&
            memcmp(m->req_images[j].span.sha256, sha, RF_SHA256_BYTES) == 0) {
            return &m->req_images[j];
        }
    }
    return nullptr;
}

/* Finds retained raw bytes for a deferred video by video SHA-256 across req_images. */
static const struct req_image *find_deferred_video_raw(const struct model *m,
                                                       const uint8_t vid_sha[RF_SHA256_BYTES])
{
    for (size_t j = 0; j < m->n_req_images; j++) {
        if (m->req_images[j].is_video && m->req_images[j].raw != nullptr &&
            memcmp(m->req_images[j].video_sha, vid_sha, RF_SHA256_BYTES) == 0) {
            return &m->req_images[j];
        }
    }
    return nullptr;
}

// cppcheck-suppress constParameterCallback ; an rf_video_cancel_fn
static bool on_video_cancel(void *ctx)
{
    const struct encode_ctx *ec = ctx;
    return rf_srv_stopping() || !rf_srv_between_tokens(ec->s) || (ec->c != nullptr && ec->c->gone);
}

static bool encode_one_deferred_pair(struct model *m, size_t j, const struct rf_video_frames *vf,
                                     struct encode_ctx *ec, bool *stopped)
{
    struct req_image *rj = &m->req_images[j];
    const struct rf_vision_image *hit = embd_cache_get(m, rj->span.sha256);
    if (hit == nullptr) {
        hit = find_req_encoded(m, j, rj->span.sha256);
    }
    if (hit != nullptr) {
        rj->img = hit;
        return true;
    }
    const uint32_t g = rj->pair_idx;
    if (g >= vf->n_pairs) {
        return false;
    }
    const uint32_t i0 = g * 2u;
    const uint32_t i1 = i0 + 1u < vf->n_frames ? i0 + 1u : vf->n_frames - 1u;
    struct rf_vision_image enc = {0};
    bool stop_now = false;
    if (!rf_engine_encode_video_pair(&m->e, &vf->frames[i0], &vf->frames[i1], on_encode_progress,
                                     ec, &enc, &stop_now)) {
        return false;
    }
    if (stop_now) {
        rf_vision_image_free(&enc);
        *stopped = true;
        return true;
    }
    if (enc.n_tokens != rj->span.count) {
        rf_vision_image_free(&enc);
        return false;
    }
    const struct rf_vision_image *cached = embd_cache_put(m, rj->span.sha256, &enc);
    if (cached != nullptr) {
        rj->img = cached;
    } else {
        rj->owned = enc;
        rj->img = &rj->owned;
    }
    return true;
}

static bool encode_deferred_video(struct model *m, size_t start_i, uint32_t reused,
                                  struct encode_ctx *ec, bool *stopped)
{
    const uint8_t *vid_sha = m->req_images[start_i].video_sha;
    const struct req_image *src = find_deferred_video_raw(m, vid_sha);
    if (src == nullptr) {
        return false;
    }
    struct rf_video_frames vf = {0};
    char err[128] = "";
    if (!rf_video_decode_memory(src->raw, src->raw_len, m->e.video_template, 0, on_video_cancel, ec,
                                &vf, err, sizeof err)) {
        if (on_video_cancel(ec)) {
            *stopped = true;
            return true;
        }
        return false;
    }
    bool ok = true;
    for (size_t j = start_i; j < m->n_req_images && ok && !*stopped; j++) {
        const struct req_image *rj = &m->req_images[j];
        if (!rj->is_video || rj->img != nullptr || rj->span.start + rj->span.count <= reused ||
            memcmp(rj->video_sha, vid_sha, RF_SHA256_BYTES) != 0) {
            continue;
        }
        ok = encode_one_deferred_pair(m, j, &vf, ec, stopped);
    }
    rf_video_frames_free(&vf);
    return ok;
}

static bool encode_one_deferred_still(struct model *m, struct req_image *ri, struct encode_ctx *ec,
                                      bool *stopped)
{
    const struct req_image *src = find_deferred_raw(m, ri->span.sha256);
    if (src == nullptr) {
        return false;
    }
    struct rf_image_rgb rgb = {0};
    char err[128] = "";
    if (!rf_image_decode(src->raw, src->raw_len, &rgb, err, sizeof err)) {
        return false;
    }
    struct rf_vision_image enc = {0};
    bool stop_now = false;
    const bool enc_ok =
        rf_engine_encode_image(&m->e, &rgb, on_encode_progress, ec, &enc, &stop_now);
    rf_image_rgb_free(&rgb);
    if (!enc_ok) {
        return false;
    }
    if (stop_now) {
        rf_vision_image_free(&enc);
        *stopped = true;
        return true;
    }
    if (enc.n_tokens != ri->span.count) {
        rf_vision_image_free(&enc);
        return false;
    }
    const struct rf_vision_image *cached = embd_cache_put(m, ri->span.sha256, &enc);
    if (cached != nullptr) {
        ri->img = cached;
    } else {
        ri->owned = enc;
        ri->img = &ri->owned;
    }
    return true;
}

/* Encodes any deferred images/videos (known from KV cache slots, skipped before reuse_or_reset)
 * that actually fall at or past `reused` and therefore must be prefilled. Spans covered by KV
 * reuse (start + count <= reused) are never decoded or encoded. */
bool rf_srv_encode_deferred_images(struct generation *g, uint32_t reused, bool *stopped)
{
    struct model *m = g->m != nullptr ? g->m : g->s->m;
    if (g->n_req_images == 0 || g->req_images == nullptr) {
        return true;
    }
    struct req_image *saved_imgs = m->req_images;
    const size_t saved_n = m->n_req_images;
    const size_t saved_cap = m->cap_req_images;
    m->req_images = g->req_images;
    m->n_req_images = g->n_req_images;
    m->cap_req_images = g->n_req_images;
    struct encode_ctx ec = {.s = g->s, .c = g->c, .stream = g->stream};
    bool ok = true;
    for (size_t i = 0; i < m->n_req_images && ok && !*stopped; i++) {
        struct req_image *ri = &m->req_images[i];
        if (ri->img != nullptr || ri->span.start + ri->span.count <= reused) {
            continue;
        }
        const struct rf_vision_image *hit = embd_cache_get(m, ri->span.sha256);
        if (hit == nullptr) {
            hit = find_req_encoded(m, i, ri->span.sha256);
        }
        if (hit != nullptr) {
            ri->img = hit;
            continue;
        }
        ok = ri->is_video ? encode_deferred_video(m, i, reused, &ec, stopped)
                          : encode_one_deferred_still(m, ri, &ec, stopped);
    }
    free_deferred_raw(m);
    m->req_images = saved_imgs;
    m->n_req_images = saved_n;
    m->cap_req_images = saved_cap;
    return ok;
}

/* One decoded media item before video expansion (either a still image or a decoded video). */
struct decoded_media_item {
    bool is_video;
    bool video_deferred; /* video_cache + cached_image_tokens hit: ffmpeg skipped */
    uint8_t sha[RF_SHA256_BYTES];
    struct rf_image_rgb rgb; /* still image (if decoded) */
    struct rf_video_frames vf;
    const double *cached_ts; /* points into video_cache while video_deferred */
    uint32_t n_pairs;
    uint8_t *raw; /* retained for deferred video */
    size_t raw_len;
};

struct expanded_span_meta {
    const struct rf_image_rgb *frame0;
    const struct rf_image_rgb *frame1; /* non-null iff video pair */
    bool need_encode;
};

/* Flat span list (still images + expanded video pairs) ready for encode and assembly. */
struct expanded_spans {
    struct rf_chat_image *items; /* offset in prompt text */
    uint8_t (*hashes)[RF_SHA256_BYTES];
    struct expanded_span_meta *meta;
    bool any_encode;
    size_t n;
};

static void expanded_spans_free(struct expanded_spans *es)
{
    free(es->items);
    free(es->hashes);
    free(es->meta);
    *es = (struct expanded_spans){0};
}

static bool span_hash_seen_before(const struct expanded_spans *es, size_t idx)
{
    for (size_t j = 0; j < idx; j++) {
        if (memcmp(es->hashes[j], es->hashes[idx], RF_SHA256_BYTES) == 0) {
            return true;
        }
    }
    return false;
}

/* Checks whether every pair of a cached video is already in embd_cache or a KV cache slot. */
static bool video_all_pairs_known(const struct model *m, const uint8_t vid_sha[RF_SHA256_BYTES],
                                  uint32_t n_pairs)
{
    for (uint32_t g = 0; g < n_pairs; g++) {
        uint8_t psha[RF_SHA256_BYTES];
        video_pair_sha(vid_sha, g, psha);
        bool known = false;
        for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
            if (m->embd_cache[i].used &&
                memcmp(m->embd_cache[i].sha256, psha, RF_SHA256_BYTES) == 0) {
                known = true;
                break;
            }
        }
        if (!known && cached_image_tokens(m, psha) == 0) {
            return false;
        }
    }
    return n_pairs > 0;
}

static bool media_sha_seen_before(const struct decoded_media_item *items, size_t idx, bool is_video)
{
    for (size_t j = 0; j < idx; j++) {
        if (items[j].is_video == is_video &&
            memcmp(items[j].sha, items[idx].sha, RF_SHA256_BYTES) == 0) {
            return true;
        }
    }
    return false;
}

/* Decodes or defers a single image item; always takes ownership of `raw`. */
static bool decode_one_image_item(struct server *s, struct decoded_media_item *items, size_t i,
                                  uint8_t *raw, size_t raw_len, char *message, size_t message_size,
                                  int *status)
{
    items[i].n_pairs = 1;
    const bool dup = media_sha_seen_before(items, i, false);
    const bool in_embd = embd_cache_get(s->m, items[i].sha) != nullptr;
    const uint32_t kt = cached_image_tokens(s->m, items[i].sha);
    if (!in_embd && kt > 0 && !dup) {
        items[i].raw = raw;
        items[i].raw_len = raw_len;
        return true;
    }
    if (!in_embd && kt == 0 && !dup &&
        !rf_image_decode(raw, raw_len, &items[i].rgb, message, message_size)) {
        free(raw);
        *status = 400;
        return false;
    }
    free(raw);
    return true;
}

/* Decodes or defers a single video item; always takes ownership of `raw`. */
static bool decode_one_video_item(struct server *s, struct conn *c,
                                  struct decoded_media_item *items, size_t i, uint8_t *raw,
                                  size_t raw_len, bool *cancelled, char *message,
                                  size_t message_size, int *status)
{
    const bool dup = media_sha_seen_before(items, i, true);
    const struct video_entry *ve = video_cache_get(s->m, items[i].sha);
    if (ve != nullptr && video_all_pairs_known(s->m, items[i].sha, ve->n_pairs)) {
        items[i].video_deferred = true;
        items[i].n_pairs = ve->n_pairs;
        items[i].cached_ts = ve->pair_timestamps;
        if (!dup) {
            items[i].raw = raw;
            items[i].raw_len = raw_len;
            return true;
        }
        free(raw);
        return true;
    }
    if (dup) {
        for (size_t j = 0; j < i; j++) {
            if (items[j].is_video && memcmp(items[j].sha, items[i].sha, RF_SHA256_BYTES) == 0) {
                items[i].n_pairs = items[j].n_pairs;
                items[i].cached_ts =
                    items[j].video_deferred ? items[j].cached_ts : items[j].vf.pair_timestamps;
                items[i].video_deferred = items[j].video_deferred;
                break;
            }
        }
        free(raw);
        return true;
    }
    struct encode_ctx ec = {.s = s, .c = c};
    const bool ok = rf_video_decode_memory(raw, raw_len, s->m->e.video_template, 0, on_video_cancel,
                                           &ec, &items[i].vf, message, message_size);
    free(raw);
    if (!ok) {
        if (on_video_cancel(&ec)) {
            *cancelled = true;
            return false;
        }
        *status = 400;
        return false;
    }
    video_cache_put(s->m, items[i].sha, items[i].vf.n_pairs, items[i].vf.pair_timestamps);
    items[i].n_pairs = items[i].vf.n_pairs;
    return true;
}

/* Phase 1: validate data URIs, base64-decode, hash, and decode cache-miss images and videos. */
static bool decode_chat_media(struct server *s, struct conn *c, const struct rf_chat_image *media,
                              size_t n_media, struct decoded_media_item *items, size_t *total_spans,
                              bool *has_vid, bool *cancelled, char *message, size_t message_size,
                              int *status)
{
    *total_spans = 0;
    *has_vid = false;
    for (size_t i = 0; i < n_media; i++) {
        items[i].is_video = media[i].is_video;
        const char *b64 = nullptr;
        size_t b64_len = 0;
        const bool uri_ok = media[i].is_video
                                ? rf_video_data_uri_parse(media[i].url, media[i].url_len, &b64,
                                                          &b64_len, message, message_size)
                                : rf_data_uri_parse(media[i].url, media[i].url_len, &b64, &b64_len,
                                                    message, message_size);
        if (!uri_ok) {
            *status = 400;
            return false;
        }
        uint8_t *raw = nullptr;
        size_t raw_len = 0;
        if (!rf_base64_decode(b64, b64_len, s->max_body, &raw, &raw_len) || raw_len == 0) {
            free(raw);
            (void)snprintf(message, message_size, "malformed base64 %s payload",
                           media[i].is_video ? "video" : "image");
            *status = 400;
            return false;
        }
        rf_sha256(raw, raw_len, items[i].sha);

        bool item_ok = false;
        if (!media[i].is_video) {
            item_ok =
                decode_one_image_item(s, items, i, raw, raw_len, message, message_size, status);
        } else {
            *has_vid = true;
            item_ok = decode_one_video_item(s, c, items, i, raw, raw_len, cancelled, message,
                                            message_size, status);
        }
        if (!item_ok) {
            return false;
        }
        *total_spans += items[i].n_pairs;
        if (*total_spans > MAX_VISION_SPANS) {
            (void)snprintf(message, message_size, "at most %d image/video spans per request",
                           MAX_VISION_SPANS);
            *status = 400;
            return false;
        }
    }
    return true;
}

struct prompt_cursor {
    const struct rf_chat_prompt *src;
    const char *src_text;
    const struct rf_span *src_plain;
    size_t n_plain;
    size_t plain_i;
    size_t src_pos;
    bool head_set;
    bool reply_set;
    struct rf_chat_prompt *dst;
};

static void prompt_cursor_advance(struct prompt_cursor *pc, size_t off)
{
    const size_t dst_start = pc->dst->text.length;
    if (off > pc->src_pos) {
        rf_buf_append(&pc->dst->text, pc->src_text + pc->src_pos, off - pc->src_pos);
    }
    const size_t delta = dst_start - pc->src_pos;
    while (pc->plain_i < pc->n_plain && pc->src_plain[pc->plain_i].start < off) {
        const struct rf_span sp = {pc->src_plain[pc->plain_i].start + delta,
                                   pc->src_plain[pc->plain_i].size};
        rf_buf_append(&pc->dst->plain, (const char *)&sp, sizeof sp);
        pc->plain_i++;
    }
    if (!pc->head_set && pc->src->head_end >= pc->src_pos && pc->src->head_end <= off) {
        pc->dst->head_end = pc->src->head_end + delta;
        pc->head_set = true;
    }
    if (!pc->reply_set && pc->src->reply_start >= pc->src_pos && pc->src->reply_start <= off) {
        pc->dst->reply_start = pc->src->reply_start + delta;
        pc->reply_set = true;
    }
    pc->src_pos = off;
}

static void prompt_cursor_finish(struct prompt_cursor *pc)
{
    const size_t src_len = pc->src->text.length;
    const size_t dst_start = pc->dst->text.length;
    if (pc->src_pos < src_len) {
        rf_buf_append(&pc->dst->text, pc->src_text + pc->src_pos, src_len - pc->src_pos);
    }
    const size_t delta = dst_start - pc->src_pos;
    while (pc->plain_i < pc->n_plain) {
        const struct rf_span sp = {pc->src_plain[pc->plain_i].start + delta,
                                   pc->src_plain[pc->plain_i].size};
        rf_buf_append(&pc->dst->plain, (const char *)&sp, sizeof sp);
        pc->plain_i++;
    }
    if (!pc->head_set) {
        pc->dst->head_end = pc->src->head_end + delta;
    }
    if (!pc->reply_set) {
        pc->dst->reply_start = pc->src->reply_start + delta;
    }
}

static bool expand_one_image_span(struct server *s, const struct rf_chat_image *m,
                                  struct decoded_media_item *it, bool has_vid,
                                  const struct rf_chat_prompt *exp_prompt,
                                  struct expanded_spans *es, size_t *span_i)
{
    if (*span_i >= es->n) {
        return false;
    }
    const size_t idx = (*span_i)++;
    es->items[idx] = *m;
    if (has_vid) {
        es->items[idx].offset = exp_prompt->text.length;
    }
    memcpy(es->hashes[idx], it->sha, RF_SHA256_BYTES);
    const struct rf_vision_image *cached = embd_cache_get(s->m, es->hashes[idx]);
    if (cached != nullptr) {
        s->m->req_images[idx].img = cached;
        s->m->req_images[idx].known_tokens = cached->n_tokens;
        return true;
    }
    const uint32_t kt = cached_image_tokens(s->m, es->hashes[idx]);
    if (kt > 0) {
        s->m->req_images[idx].known_tokens = kt;
        if (it->raw != nullptr) {
            s->m->req_images[idx].raw = it->raw;
            s->m->req_images[idx].raw_len = it->raw_len;
            it->raw = nullptr;
            it->raw_len = 0;
        }
    } else if (!span_hash_seen_before(es, idx)) {
        es->meta[idx].frame0 = &it->rgb;
        es->meta[idx].need_encode = true;
        es->any_encode = true;
    }
    return true;
}

static bool expand_one_video_pair(struct server *s, struct decoded_media_item *it, uint32_t g,
                                  double ts, struct rf_chat_prompt *exp_prompt,
                                  struct expanded_spans *es, size_t *span_i)
{
    if (*span_i >= es->n) {
        return false;
    }
    char pre[384] = "";
    if (s->m->e.video_template == RF_VIDEO_MUSE_GLIMMER) {
        (void)snprintf(pre, sizeof pre,
                       g == 0 ? "Time: %.1fs" : "<|vid_frame_separator|>Time: %.1fs", ts);
    } else {
        (void)snprintf(pre, sizeof pre, "<%.1f seconds><|vision_start|>", ts);
    }
    rf_buf_append_str(&exp_prompt->text, pre);

    const size_t idx = (*span_i)++;
    es->items[idx] = (struct rf_chat_image){.offset = exp_prompt->text.length, .is_video = true};
    video_pair_sha(it->sha, g, es->hashes[idx]);
    s->m->req_images[idx].is_video = true;
    s->m->req_images[idx].pair_idx = g;
    memcpy(s->m->req_images[idx].video_sha, it->sha, RF_SHA256_BYTES);

    const struct rf_vision_image *cached = embd_cache_get(s->m, es->hashes[idx]);
    if (cached != nullptr) {
        s->m->req_images[idx].img = cached;
        s->m->req_images[idx].known_tokens = cached->n_tokens;
    } else {
        const uint32_t kt = cached_image_tokens(s->m, es->hashes[idx]);
        if (kt > 0) {
            s->m->req_images[idx].known_tokens = kt;
            if (g == 0 && it->raw != nullptr) {
                s->m->req_images[idx].raw = it->raw;
                s->m->req_images[idx].raw_len = it->raw_len;
                it->raw = nullptr;
                it->raw_len = 0;
            }
        } else if (!span_hash_seen_before(es, idx)) {
            const uint32_t i0 = g * 2u;
            const uint32_t i1 = i0 + 1u < it->vf.n_frames ? i0 + 1u : it->vf.n_frames - 1u;
            es->meta[idx].frame0 = &it->vf.frames[i0];
            es->meta[idx].frame1 = &it->vf.frames[i1];
            es->meta[idx].need_encode = true;
            es->any_encode = true;
        }
    }
    if (s->m->e.video_template == RF_VIDEO_QWEN3VL) {
        rf_buf_append_str(&exp_prompt->text, "<|vision_end|>");
    }
    return true;
}

/* Expands video parts into model-specific timestamped pair markers and builds the flat span list
 * + req_images table. */
static bool expand_media_and_prompt(struct server *s, const struct rf_chat_prompt *src,
                                    const struct rf_chat_image *media, size_t n_media,
                                    struct decoded_media_item *items, size_t total_spans,
                                    bool has_vid, struct rf_chat_prompt *exp_prompt,
                                    struct expanded_spans *es, char *message, size_t message_size,
                                    int *status)
{
    if (!model_reserve_req_images(s->m, total_spans)) {
        (void)snprintf(message, message_size, "out of memory");
        *status = 500;
        return false;
    }
    es->items = calloc(total_spans, sizeof *es->items);
    es->hashes = calloc(total_spans, sizeof *es->hashes);
    es->meta = calloc(total_spans, sizeof *es->meta);
    if (es->items == nullptr || es->hashes == nullptr || es->meta == nullptr) {
        (void)snprintf(message, message_size, "out of memory");
        *status = 500;
        return false;
    }
    es->n = total_spans;

    size_t n_plain = 0;
    const struct rf_span *src_plain = rf_chat_prompt_plain(src, &n_plain);
    struct prompt_cursor pc = {
        .src = src,
        .src_text = rf_buf_str(&src->text),
        .src_plain = src_plain,
        .n_plain = n_plain,
        .dst = exp_prompt,
    };
    size_t span_i = 0;
    for (size_t i = 0; i < n_media; i++) {
        if (has_vid) {
            prompt_cursor_advance(&pc, media[i].offset);
        }
        if (!items[i].is_video) {
            if (!expand_one_image_span(s, &media[i], &items[i], has_vid, exp_prompt, es, &span_i)) {
                (void)snprintf(message, message_size, "internal span mismatch");
                *status = 500;
                return false;
            }
            continue;
        }
        const double *ts =
            items[i].video_deferred ? items[i].cached_ts : items[i].vf.pair_timestamps;
        for (uint32_t g = 0; g < items[i].n_pairs; g++) {
            if (!expand_one_video_pair(s, &items[i], g, ts[g], exp_prompt, es, &span_i)) {
                (void)snprintf(message, message_size, "internal span mismatch");
                *status = 500;
                return false;
            }
        }
    }
    if (has_vid) {
        prompt_cursor_finish(&pc);
        if (exp_prompt->text.failed || exp_prompt->plain.failed) {
            (void)snprintf(message, message_size, "out of memory");
            *status = 500;
            return false;
        }
    }
    return true;
}

/* Resolves duplicate spans within one request to their already-encoded embedding. */
static void link_duplicate_images(struct model *m, const struct expanded_spans *es)
{
    for (size_t i = 0; i < es->n; i++) {
        if (m->req_images[i].img != nullptr || m->req_images[i].known_tokens > 0) {
            continue;
        }
        for (size_t j = 0; j < i; j++) {
            if (memcmp(es->hashes[j], es->hashes[i], RF_SHA256_BYTES) == 0 &&
                m->req_images[j].img != nullptr) {
                m->req_images[i].img = m->req_images[j].img;
                embd_cache_pin_ptr(m, m->req_images[i].img);
                m->req_images[i].known_tokens = m->req_images[j].img->n_tokens;
                break;
            }
        }
    }
}

/* Phase 2: encode cache misses in steps, emitting ": encode i/n" when streaming. */
static bool encode_chat_images(struct server *s, struct conn *c, const struct params *p,
                               const struct expanded_spans *es, bool *stream_started,
                               bool *cancelled, char *message, size_t message_size, int *status)
{
    if (!es->any_encode) {
        link_duplicate_images(s->m, es);
        return true;
    }
    if (p->stream && !*stream_started) {
        rf_srv_stream_start(c);
        *stream_started = true;
    }
    struct encode_ctx ec = {.s = s, .c = c, .stream = p->stream};
    for (size_t i = 0; i < es->n; i++) {
        if (!es->meta[i].need_encode) {
            continue;
        }
        struct rf_vision_image enc = {0};
        bool stop_now = false;
        const bool is_vid = es->meta[i].frame1 != nullptr;
        const bool enc_ok =
            is_vid ? rf_engine_encode_video_pair(&s->m->e, es->meta[i].frame0, es->meta[i].frame1,
                                                 on_encode_progress, &ec, &enc, &stop_now)
                   : rf_engine_encode_image(&s->m->e, es->meta[i].frame0, on_encode_progress, &ec,
                                            &enc, &stop_now);
        if (!enc_ok) {
            (void)snprintf(message, message_size, "%s encoding failed", is_vid ? "video" : "image");
            *status = 500;
            return false;
        }
        if (stop_now) {
            rf_vision_image_free(&enc);
            *cancelled = true;
            return false;
        }
        const struct rf_vision_image *cached = embd_cache_put(s->m, es->hashes[i], &enc);
        if (cached != nullptr) {
            s->m->req_images[i].img = cached;
        } else {
            s->m->req_images[i].owned = enc;
            s->m->req_images[i].img = &s->m->req_images[i].owned;
        }
        s->m->req_images[i].known_tokens = s->m->req_images[i].img->n_tokens;
    }
    link_duplicate_images(s->m, es);
    return true;
}

/* Next byte boundary for multimodal tokenization (next image offset or cut). */
static size_t next_multimodal_stop(size_t pos_byte, size_t text_len,
                                   const struct rf_chat_image *images, size_t n_images,
                                   size_t img_i, const size_t cuts[2], const bool mark_set[2])
{
    size_t stop = text_len;
    if (img_i < n_images && images[img_i].offset < stop) {
        stop = images[img_i].offset;
    }
    for (int m = 0; m < 2; m++) {
        if (!mark_set[m] && cuts[m] > pos_byte && cuts[m] < stop) {
            stop = cuts[m];
        }
    }
    return stop;
}

/* Places one image span of negative ids into s->m->seq at token offset *k. */
static bool place_image_tokens(struct server *s, size_t img_i, const uint8_t sha[RF_SHA256_BYTES],
                               size_t *k, char *message, size_t message_size, int *status)
{
    const uint32_t nt = s->m->req_images[img_i].known_tokens;
    if (nt == 0 || *k + nt >= s->m->o->context) {
        (void)snprintf(message, message_size,
                       "the prompt is at least %zu tokens; the context holds %u", *k + nt,
                       s->m->o->context - 1);
        *status = 400;
        return false;
    }
    const int32_t neg_id = -(int32_t)(img_i + 1);
    for (uint32_t t = 0; t < nt; t++) {
        s->m->seq[*k + t] = neg_id;
    }
    s->m->req_images[img_i].span = (struct image_span){.start = (uint32_t)*k, .count = nt};
    memcpy(s->m->req_images[img_i].span.sha256, sha, RF_SHA256_BYTES);
    *k += nt;
    return true;
}

static bool tokenize_slice(struct server *s, const char *text, size_t from, size_t to,
                           const struct rf_span *plain, size_t n_plain, struct rf_span *moved,
                           size_t *k, char *message, size_t message_size, int *status)
{
    const size_t part = tokenize_part(s, text, from, to, plain, n_plain, moved, *k);
    if (part == SIZE_MAX || *k + part < *k) {
        (void)snprintf(message, message_size, "out of memory");
        *status = 500;
        return false;
    }
    if (*k + part >= s->m->o->context) {
        (void)snprintf(message, message_size, "the prompt is %zu tokens; the context holds %u",
                       *k + part, s->m->o->context - 1);
        *status = 400;
        return false;
    }
    *k += part;
    return true;
}

/* Phase 3: tokenize text slices between spans and place negative ids on image/video spans. */
static bool assemble_chat_multimodal(struct server *s, const struct rf_chat_prompt *prompt,
                                     const struct expanded_spans *es, uint32_t *marks,
                                     uint32_t *n_prompt, char *message, size_t message_size,
                                     int *status)
{
    const char *text = rf_buf_str(&prompt->text);
    const size_t text_len = prompt->text.length;
    size_t n_plain = 0;
    const struct rf_span *plain = rf_chat_prompt_plain(prompt, &n_plain);
    struct rf_span *moved = n_plain > 0 ? malloc(n_plain * sizeof *moved) : nullptr;
    if (n_plain > 0 && moved == nullptr) {
        (void)snprintf(message, message_size, "out of memory");
        *status = 500;
        return false;
    }
    const struct prefix_prompt pp = {
        .text = text,
        .text_len = text_len,
        .plain = plain,
        .n_plain = n_plain,
        .images = es->items,
        .hashes = es->hashes,
        .n_images = es->n,
        .cuts = {prompt->head_end < text_len ? prompt->head_end : text_len,
                 prompt->reply_start < text_len ? prompt->reply_start : text_len}};
    bool mark_set[2] = {false, false};
    size_t pos_byte = 0;
    size_t k = 0;
    size_t img_i = 0;
    (void)adopt_cached_prefix(s, &pp, marks, mark_set, &pos_byte, &k, &img_i);
    bool ok = true;
    while (ok && (pos_byte < text_len || img_i < es->n)) {
        update_marks(pos_byte, k, pp.cuts, mark_set, marks, false);
        if (img_i < es->n && es->items[img_i].offset == pos_byte) {
            ok = place_image_tokens(s, img_i, es->hashes[img_i], &k, message, message_size, status);
            img_i++;
            continue;
        }
        const size_t next_stop =
            next_multimodal_stop(pos_byte, text_len, es->items, es->n, img_i, pp.cuts, mark_set);
        ok = tokenize_slice(s, text, pos_byte, next_stop, plain, n_plain, moved, &k, message,
                            message_size, status);
        pos_byte = next_stop;
    }
    free(moved);
    if (!ok) {
        return false;
    }
    update_marks(pos_byte, k, pp.cuts, mark_set, marks, true);
    if (k == 0) {
        (void)snprintf(message, message_size, "the prompt is empty");
        *status = 400;
        return false;
    }
    s->m->n_req_images = es->n;
    *n_prompt = (uint32_t)k;
    return true;
}

/*
 * Decodes and encodes the chat prompt's images and videos, then builds s->m->seq (negative ids on
 * vision positions), s->m->req_images, and marks[0..1] (head_end, reply_start).
 * All validation and CPU decoding happens before stream_start so bad media gets a 400.
 */
bool rf_srv_prepare_chat_multimodal(struct server *s, struct conn *c, const struct params *p,
                                    const struct rf_chat_prompt *prompt, uint32_t *marks,
                                    uint32_t *n_prompt, bool *stream_started, bool *cancelled,
                                    char *message, size_t message_size, int *status)
{
    *cancelled = false;
    size_t n_media = 0;
    const struct rf_chat_image *media = rf_chat_prompt_images(prompt, &n_media);
    if (n_media > MAX_REQUEST_IMAGES) {
        (void)snprintf(message, message_size, "at most %d media items per request",
                       MAX_REQUEST_IMAGES);
        *status = 400;
        return false;
    }
    struct decoded_media_item *items = calloc(n_media, sizeof *items);
    if (items == nullptr) {
        (void)snprintf(message, message_size, "out of memory");
        *status = 500;
        return false;
    }
    size_t total_spans = 0;
    bool has_vid = false;
    struct rf_chat_prompt exp_prompt = {0};
    struct expanded_spans es = {0};

    bool ok = decode_chat_media(s, c, media, n_media, items, &total_spans, &has_vid, cancelled,
                                message, message_size, status);
    if (ok) {
        ok = expand_media_and_prompt(s, prompt, media, n_media, items, total_spans, has_vid,
                                     &exp_prompt, &es, message, message_size, status);
    }
    if (ok) {
        ok = encode_chat_images(s, c, p, &es, stream_started, cancelled, message, message_size,
                                status);
    }
    for (size_t i = 0; i < n_media; i++) {
        rf_image_rgb_free(&items[i].rgb);
        rf_video_frames_free(&items[i].vf);
        free(items[i].raw);
    }
    free(items);
    if (ok) {
        const struct rf_chat_prompt *use_prompt = has_vid ? &exp_prompt : prompt;
        ok = assemble_chat_multimodal(s, use_prompt, &es, marks, n_prompt, message, message_size,
                                      status);
    }
    expanded_spans_free(&es);
    rf_chat_prompt_free(&exp_prompt);
    if (!ok) {
        rf_srv_clear_req_images(s->m);
    }
    return ok;
}

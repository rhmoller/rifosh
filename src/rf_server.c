#include "rf_server.h"

#include "rf_base64.h"
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_gguf.h"
#include "rf_http.h"
#include "rf_image.h"
#include "rf_json.h"
#include "rf_sample.h"
#include "rf_sha256.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_video.h"
#include "rf_vocab.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

enum {
    MAX_BODY = 32 * 1024 * 1024,
    MAX_STOP = 16,
    MAX_CONNECTIONS = 64,
    MAX_REQUEST_IMAGES = 64,
    MAX_VISION_SPANS = 512,
    EMBD_CACHE_SLOTS = 16,
    VIDEO_CACHE_SLOTS = 8,
    KEPT_BYTES = 1024 * 1024, /* of a connection's read buffer, between requests */
    PREFILL_STEP = 2048,      /* prompt tokens a pass, so long prefills stay responsive */
    TIMEOUT_SECONDS = 120
};

static volatile sig_atomic_t g_stopping = 0;
static bool g_quiet = false;         /* rf_serve_options.quiet */
static const char *g_cors = nullptr; /* rf_serve_options.cors */

static void on_signal(int sig)
{
    (void)sig;
    g_stopping = 1;
}

static double now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A line on stderr, after the local time: "2026-12-05 14:03:22.123 ". */
[[gnu::format(printf, 1, 2)]] static void say(const char *format, ...)
{
    if (g_quiet) {
        return;
    }
    struct timespec t;
    struct tm local;
    char stamp[32] = "";
    (void)clock_gettime(CLOCK_REALTIME, &t); // NOLINT(misc-include-cleaner)
    if (localtime_r(&t.tv_sec, &local) != nullptr) {
        (void)strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &local);
    }
    (void)fprintf(stderr, "%s.%03ld ", stamp, t.tv_nsec / 1000000);
    va_list args;
    va_start(args, format);
    (void)vfprintf(stderr, format, args);
    va_end(args);
    (void)fputc('\n', stderr);
}

/* ---------------------------------------------------------------- the server's state */

/* One image placed inside a prompt or cache slot: its span and content hash. */
struct image_span {
    uint32_t start;
    uint32_t count;
    uint8_t sha256[RF_SHA256_BYTES];
};

/* Cached vision encoder output keyed by raw image file SHA-256. */
struct embd_entry {
    bool used;
    bool pinned; /* referenced by the current request: do not evict */
    uint8_t sha256[RF_SHA256_BYTES];
    struct rf_vision_image img;
    uint64_t last_used;
};

/* Cached video frame-pair metadata keyed by raw video file SHA-256. */
struct video_entry {
    bool used;
    uint8_t sha256[RF_SHA256_BYTES];
    uint32_t n_pairs;
    double *pair_timestamps;
    uint64_t last_used;
};

/* One image or video-frame-pair span in the current request: its token span, encoded embeddings
 * (null while deferred pending KV-prefix reuse), and raw media bytes kept until deferred
 * encoding runs. */
struct req_image {
    struct image_span span;
    const struct rf_vision_image *img; /* points into embd_cache or owned; null if deferred */
    struct rf_vision_image owned;      /* populated when embd_cache is full of pinned entries */
    uint8_t *raw;                      /* owned while img == nullptr (first occurrence) */
    size_t raw_len;
    uint32_t known_tokens; /* token count from img or a cached slot's image_span */
    bool is_video;
    uint32_t pair_idx;
    uint8_t video_sha[RF_SHA256_BYTES];
};

/* What an engine sequence holds: n tokens, its image/video spans, and when a request last used
 * it. */
struct cache {
    int32_t *tokens;
    uint32_t n;
    struct image_span *images;
    size_t n_images;
    size_t cap_images;
    uint64_t used; /* 0: never */
};

struct conn;

/* A model served, and while it is loaded its engine and what the server keeps for it. */
struct model {
    const struct rf_serve_model *o;
    struct rf_engine e;
    struct rf_vocab_index vocab_index;
    struct cache *caches;  /* active conversation slots [0..n_slots) + optional base_slot */
    uint32_t n_slots;      /* active conversation slots (user-facing --slots) */
    uint32_t base_slot;    /* pinned shared-prefix base sequence, or UINT32_MAX */
    int32_t *cache_tokens; /* theirs, context each, in one allocation */
    int32_t *seq;          /* a request's prompt, then what it generates */
    float *logits;
    struct embd_entry embd_cache[EMBD_CACHE_SLOTS];
    uint64_t embd_clock;
    struct video_entry video_cache[VIDEO_CACHE_SLOTS];
    uint64_t video_clock;
    struct req_image *req_images;
    size_t n_req_images;
    size_t cap_req_images;
    struct rf_sample_params defaults;
    struct rf_engine_caps caps; /* probed at startup or from e */
    uint64_t used;              /* the server's clock when a request last chose it */
    bool loaded;
    char id[128];
    char file_id[128]; /* the file's name without .gguf, which names it too */
};

struct server {
    const struct rf_serve_options *o;
    struct model *models; /* o->n_models */
    struct model *m;      /* the current request's */
    struct cache *cache;  /* the current request's: the engine's current sequence */
    size_t max_body;      /* max request body in bytes */
    uint64_t clock;       /* requests that chose a cache or a model */
    uint64_t requests;
    /* How long a connection may idle, and a client take nothing of a response:
     * TIMEOUT_SECONDS, or for the server's tests RIFOSH_IDLE_SECONDS. */
    double idle_seconds;
    /* rf_serve's connections (MAX_CONNECTIONS) and listening socket, for what is answered
     * between the tokens of a reply (between_tokens); null and -1 for rf_serve_connection's */
    struct conn *conns;
    int listener;
    struct conn *busy; /* the connection whose POST is being answered, or null */
    double checked;    /* when between_tokens last looked */
};

/* A connection, with what has been read from it but not yet handled. */
struct conn {
    double last; /* when it last sent something */
    /* seconds it may take nothing of a response before it is dropped; 0 while the server
     * answers it between the tokens of another's reply, which waits for no client */
    double patience;
    size_t failures; /* rf_buf_failures() when its request began: more now, and what was built
                      * for the answer is cut short somewhere */
    struct rf_buf in;
    int fd;    /* -1: a free slot */
    bool gone; /* a write failed, or between tokens its end read as closed: it left */
    /* a request is in `in` whole, read during another's reply, to answer after it: a POST, or
     * any request once the client has left no room for its answer */
    bool held;
    bool continued; /* the request in `in` asked for a 100 Continue (Expect), and has it */
    char what[96];  /* the request being answered, "POST /v1/completions", for the log */
};

/*
 * Sends all of it, waiting while the client's buffer is full. The client is gone (false) if a
 * write fails, if it takes nothing for c->patience seconds (with a patience of 0, at once), or
 * if the server is told to stop while it waits: a client that does not read holds up neither
 * the others for long nor the stop at all.
 */
static bool send_all(struct conn *c, const char *p, size_t n)
{
    double waiting_since = -1.0;
    while (n > 0 && !c->gone) {
        const ssize_t k = send(c->fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (k > 0) {
            p += k;
            n -= (size_t)k;
            waiting_since = -1.0;
        } else if (k < 0 && errno == EAGAIN) { /* (Linux: EWOULDBLOCK is the same number) */
            if (waiting_since < 0.0) {
                waiting_since = now();
            }
            if (g_stopping || c->patience <= 0.0 || now() - waiting_since > c->patience) {
                c->gone = true;
            } else {
                struct pollfd room = {.fd = c->fd, .events = POLLOUT};
                (void)poll(&room, 1, 100); /* or a signal: then g_stopping says so */
            }
        } else if (k >= 0 || errno != EINTR) {
            c->gone = true;
        }
    }
    return !c->gone;
}

static const char out_of_memory[] =
    "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\",\"code\":500}}";

/* Whether a buffer failed since c's request began; then the client is told so, in a response
 * of its own or as a stream's last event, from memory that is already there, and is gone. */
static bool cut_short(struct conn *c, bool streaming)
{
    if (rf_buf_failures() == c->failures) {
        return false;
    }
    if (c->gone) {
        return true;
    }
    say("error 500%s%s: out of memory", c->what[0] != '\0' ? " " : "", c->what);
    char head[160];
    const int n = streaming ? snprintf(head, sizeof head, "data: ")
                            : snprintf(head, sizeof head,
                                       "HTTP/1.1 500 Internal Server Error\r\n"
                                       "Content-Type: application/json\r\n"
                                       "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                                       sizeof out_of_memory - 1);
    if (n > 0 && send_all(c, head, (size_t)n) &&
        send_all(c, out_of_memory, sizeof out_of_memory - 1) && streaming) {
        (void)send_all(c, "\n\n", 2);
    }
    c->gone = true;
    return true;
}

static void send_response(struct conn *c, int status, const char *type, const struct rf_buf *body,
                          bool keep_alive)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, status, type, body != nullptr ? body->length : 0, keep_alive,
                          g_cors);
    if (!cut_short(c, false)) {
        (void)send_all(c, rf_buf_str(&head), head.length);
        if (body != nullptr) {
            (void)send_all(c, rf_buf_str(body), body->length);
        }
    }
    rf_buf_free(&head);
}

/* {"error":{"message":..,"type":..,"code":status}}, logged with the request. */
static void error_json(struct rf_buf *body, const struct conn *c, int status, const char *message)
{
    say("error %d%s%s: %s", status, c->what[0] != '\0' ? " " : "", c->what, message);
    rf_buf_append_str(body, "{\"error\":{\"message\":");
    rf_json_write_string(body, message, strlen(message));
    rf_buf_printf(body, ",\"type\":\"%s\",\"code\":%d}}",
                  status < 500 ? "invalid_request_error" : "server_error", status);
}

static void send_error(struct conn *c, int status, const char *message, bool keep_alive)
{
    struct rf_buf body = {0};
    error_json(&body, c, status, message);
    send_response(c, status, "application/json", &body, keep_alive);
    rf_buf_free(&body);
}

/* ---------------------------------------------------------------- request parameters */

struct params {
    struct rf_sample_params sample;
    uint64_t seed;
    uint32_t max_tokens; /* 0: up to the context */
    bool stream;
    bool usage_in_stream;
    const char *stop[MAX_STOP];
    size_t n_stop;
};

static bool number_in(const struct rf_json *v, double lo, double hi, double *out)
{
    if (v == nullptr || v->type == RF_JSON_NULL) {
        return true; /* absent: the default stays */
    }
    if (v->type != RF_JSON_NUMBER || !(v->number >= lo && v->number <= hi)) {
        return false;
    }
    *out = v->number;
    return true;
}

static bool float_param(const struct rf_json *req, const char *key, double lo, double hi,
                        float *out)
{
    double v = (double)*out;
    if (!number_in(rf_json_get(req, key), lo, hi, &v)) {
        return false;
    }
    *out = (float)v;
    return true;
}

static bool stop_param(const struct rf_json *req, struct params *p)
{
    const struct rf_json *stop = rf_json_get(req, "stop");
    if (stop == nullptr || stop->type == RF_JSON_NULL) {
        return true;
    }
    if (stop->type == RF_JSON_STRING) {
        p->stop[p->n_stop++] = stop->text;
        return true;
    }
    if (stop->type != RF_JSON_ARRAY || stop->count > MAX_STOP) {
        return false;
    }
    for (const struct rf_json *s = stop->first; s != nullptr; s = s->next) {
        if (s->type != RF_JSON_STRING) {
            return false;
        }
        p->stop[p->n_stop++] = s->text; /* (an empty one stops nothing: rf_stop_feed) */
    }
    return true;
}

/* The sampling and length parameters both endpoints take. False with a message. */
/* Whether v is absent, null or false: what a parameter the server does not do may be. */
static bool unasked(const struct rf_json *v)
{
    return v == nullptr || v->type == RF_JSON_NULL || v->type == RF_JSON_FALSE;
}

static bool read_params(const struct server *s, const struct rf_json *req, struct params *p,
                        const char **error)
{
    *p = (struct params){.sample = s->m->defaults, .seed = (uint64_t)time(nullptr) ^ s->requests};
    double max = 0.0;
    double k = (double)p->sample.top_k;
    double seed = 0.0;
    const struct rf_json *n = rf_json_get(req, "n");
    const struct rf_json *seed_v = rf_json_get(req, "seed");
    const struct rf_json *stream = rf_json_get(req, "stream");
    if (!number_in(rf_json_get(req, "max_tokens"), 1, 1e9, &max) ||
        !number_in(rf_json_get(req, "max_completion_tokens"), 1, 1e9, &max)) {
        *error = "max_tokens must be a positive integer";
    } else if (!float_param(req, "temperature", 0, 100, &p->sample.temperature) ||
               !float_param(req, "top_p", 0, 1, &p->sample.top_p) ||
               !float_param(req, "min_p", 0, 1, &p->sample.min_p) ||
               !float_param(req, "presence_penalty", -2, 2, &p->sample.presence_penalty) ||
               !float_param(req, "frequency_penalty", -2, 2, &p->sample.frequency_penalty) ||
               !number_in(rf_json_get(req, "top_k"), 0, 1e9, &k)) {
        *error = "a sampling parameter is out of range";
    } else if (n != nullptr && n->type != RF_JSON_NULL &&
               !(n->type == RF_JSON_NUMBER && n->number == 1)) {
        *error = "only n = 1 is supported";
    } else if (!unasked(rf_json_get(req, "logprobs")) ||
               !unasked(rf_json_get(req, "top_logprobs"))) {
        *error = "logprobs are not supported";
    } else if (!number_in(seed_v, -9.2e18, 9.2e18, &seed)) {
        *error = "seed must be an integer";
    } else if (!stop_param(req, p)) {
        *error = "stop must be a string or up to 16 strings";
    } else {
        p->max_tokens = (uint32_t)max;
        p->sample.top_k = (uint32_t)k;
        if (seed_v != nullptr && seed_v->type == RF_JSON_NUMBER) {
            p->seed = (uint64_t)(int64_t)seed;
        }
        p->stream = stream != nullptr && stream->type == RF_JSON_TRUE;
        p->usage_in_stream =
            rf_json_get(rf_json_get(req, "stream_options"), "include_usage") != nullptr &&
            rf_json_get(rf_json_get(req, "stream_options"), "include_usage")->type == RF_JSON_TRUE;
        return true;
    }
    return false;
}

/* ---------------------------------------------------------------- generation */

/* Called with each generated token; false to stop. */
typedef bool (*token_fn)(void *ctx, int32_t token);

struct generation {
    struct server *s;
    struct conn *c;    /* null when none */
    bool stream;       /* send SSE prefill progress comments between prefill chunks */
    bool chat;         /* chat completion: head/reply come from the template, not a raw scan */
    uint32_t n_prompt; /* s->m->seq holds the prompt */
    /* a chat prompt's: where its head ends and the reply's turn begins (rf_chat_prompt), as
     * tokens; unused on a raw prompt, where the family's reply header marks both */
    uint32_t head;
    uint32_t reply;
    uint32_t max_tokens;
    struct rf_sampler sampler;
    struct rf_constraint *constraint; /* null when unconstrained */
    token_fn on_token;
    void *ctx;
    /* out */
    uint32_t n_generated;
    uint32_t n_reused;
    bool length;  /* ended by max_tokens or the context */
    bool drafted; /* greedy with the drafter */
    double prompt_seconds;
    double generate_seconds;
};

static bool between_tokens(struct server *s);
static void stream_prefill(struct conn *c, uint32_t done, uint32_t total);
static void stream_encode(struct conn *c, uint32_t done, uint32_t total);

static const double between_seconds = 0.05; /* between_tokens looks this often, at most */

/* rf_emit_fn: records the token, passes it on, and stops at the limits. */
static bool emit(void *ctx, int32_t token)
{
    struct generation *g = ctx;
    struct server *s = g->s;
    s->m->seq[g->n_prompt + g->n_generated++] = token;
    if (g_stopping || !between_tokens(s)) {
        return false;
    }
    const bool more = g->on_token(g->ctx, token);
    if (more && g->n_generated == g->max_tokens) { /* (generate() has cut it to the context) */
        g->length = true;
        return false;
    }
    return more;
}

/* Finds the image span starting at `pos`, or null. */
static const struct image_span *cache_image_at(const struct cache *c, uint32_t pos)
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
            const struct image_span *ci = cache_image_at(c, same);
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
        say("cache %u: starts over (it held %u tokens)", oldest, s->cache->n);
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
                say("cache %u: from shared base's first message, %u tokens", oldest, fork_pos);
            } else if (donor_snap == RF_SNAPSHOT_HEAD) {
                say("cache %u: from cache %u's first message, %u tokens", oldest, donor, fork_pos);
            } else {
                say("cache %u: forked from cache %u at token %u", oldest, donor, fork_pos);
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
        say("cache %u: prompt ended at cached token %u/%u", slot, same, c->n);
        return;
    }
    if (same >= c->n) {
        return;
    }
    const int32_t ct = c->tokens[same];
    const int32_t mt = s->m->seq[same];
    if (ct < 0 && mt < 0) {
        say("cache %u: diverged at token %u/%u (different image span)", slot, same, c->n);
        return;
    }
    char ca[96];
    char pr[96];
    format_token_brief(&s->m->e.tokenizer.vocab, ct, ca, sizeof ca);
    format_token_brief(&s->m->e.tokenizer.vocab, mt, pr, sizeof pr);
    say("cache %u: diverged at token %u/%u (cached %s, prompt %s)", slot, same, c->n, ca, pr);
}

/*
 * The cache the prompt goes on from furthest, or else the one used longest ago (an empty one
 * first), which starts over: s->cache, and its sequence the engine's current one. The position
 * the prompt goes on from, or UINT32_MAX on an error.
 */
static uint32_t reuse_or_reset(struct server *s, uint32_t n_prompt)
{
    uint32_t best = 0;
    uint32_t from = 0;
    int best_snap = -1;
    bool best_older = false;
    uint32_t oldest = 0;
    uint32_t donor = 0;
    int donor_snap = -1;
    uint32_t fork_pos = 0;
    uint32_t closest = UINT32_MAX;
    uint32_t closest_same = 0;
    for (uint32_t i = 0; i < s->m->n_slots; i++) {
        const struct cache *c = &s->m->caches[i];
        const uint32_t same = common_prefix(c, s->m, n_prompt);
        if (c->n > 0 && (closest == UINT32_MAX || same > closest_same)) {
            closest = i;
            closest_same = same;
        }
        int snap = -1;
        bool older = false;
        const uint32_t here = usable(s, i, n_prompt, &snap, &older);
        if (here > from) {
            best = i;
            from = here;
            best_snap = snap;
            best_older = older;
        }
        int fsnap = -1;
        const uint32_t its_fork = fork_of(s, i, n_prompt, &fsnap);
        if (its_fork > fork_pos) {
            donor = i;
            donor_snap = fsnap;
            fork_pos = its_fork;
        }
        if (c->used < s->m->caches[oldest].used) {
            oldest = i;
        }
    }
    if (s->m->base_slot != UINT32_MAX) {
        int bsnap = -1;
        const uint32_t base_fork = fork_of(s, s->m->base_slot, n_prompt, &bsnap);
        if (base_fork > fork_pos) {
            donor = s->m->base_slot;
            donor_snap = bsnap;
            fork_pos = base_fork;
        }
    }
    /* When matching an earlier turn snapshot (before slot `best`'s latest turn) and another slot
     * is available, fork into `oldest` so `best`'s longer conversation stays resident. */
    if (from > 0 && best_older && oldest != best && fork_pos >= from) {
        from = 0;
    }
    s->m->caches[from > 0 ? best : oldest].used = ++s->clock;
    if (from == 0) {
        if (closest != UINT32_MAX) {
            log_divergence(s, closest, closest_same, n_prompt);
        }
        return start_conversation(s, oldest, donor, donor_snap, fork_pos);
    }
    s->cache = &s->m->caches[best];
    if (!rf_engine_use(&s->m->e, best)) {
        return UINT32_MAX;
    }
    if (best_snap < 0) {
        return from;
    }
    log_divergence(s, best, common_prefix(s->cache, s->m, n_prompt), n_prompt);
    say("cache %u: back to its snapshot at token %u of %u", best, from, s->cache->n);
    if (rf_engine_restore(&s->m->e, (enum rf_engine_snapshot)best_snap)) {
        s->cache->n = from;
        cache_truncate_images(s->cache, from);
        return from;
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

/* Next prefill step boundary from `from` toward `to` without splitting an image span. */
static uint32_t prefill_step_end(const struct model *m, uint32_t from, uint32_t to)
{
    uint32_t end = to - from > PREFILL_STEP ? from + PREFILL_STEP : to;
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
    return g_stopping || !between_tokens(s) || (c != nullptr && c->gone);
}

/* The prompt from `from` to `to` into the sequence (to >= from), in steps of PREFILL_STEP so
 * that other requests are answered, a client that left stops it, and a stream gets progress.
 * Never splits an image span across steps. False on an engine error; *stopped is true if the
 * client left or the server is stopping. */
static bool prefill_to(struct generation *g, uint32_t from, uint32_t to, bool *stopped)
{
    struct server *s = g->s;
    while (from < to) {
        if (client_stopped(s, g->c)) {
            *stopped = true;
            return true;
        }
        const uint32_t end = prefill_step_end(s->m, from, to);
        const double start = now();
        if (!prefill_range(s, from, end, nullptr, nullptr)) {
            return false;
        }
        g->prompt_seconds += now() - start;
        from = end;
        if (g->stream && g->c != nullptr && g->n_prompt - g->n_reused > PREFILL_STEP &&
            from < g->n_prompt) {
            stream_prefill(g->c, from, g->n_prompt);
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
    const double start = now();
    if (!prefill_range(s, from, g->n_prompt, logits, greedy ? &next : nullptr)) {
        return false;
    }
    const double prompt = now() - start;
    g->prompt_seconds += prompt;
    for (;;) {
        if (!greedy) {
            if (!logits_finite(logits, s->m->e.vocab)) {
                return false;
            }
            rf_constraint_mask(g->constraint, logits);
        }
        const int32_t token = greedy ? next : rf_sample(&g->sampler, logits);
        if (token < 0 || (uint32_t)token >= s->m->e.vocab) {
            return false;
        }
        rf_sampler_accept(&g->sampler, token);
        rf_constraint_accept(g->constraint, token);
        if (!emit(g, token)) {
            break;
        }
        if (!rf_engine_step(&s->m->e, token, logits, greedy ? &next : nullptr)) {
            return false;
        }
    }
    g->generate_seconds = now() - start - prompt;
    return true;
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

static double sampler_uniform(void *ctx)
{
    struct generation *g = ctx;
    return rf_sampler_uniform(&g->sampler);
}

/* With the drafter: the tokens decode() would give, several a pass where its drafts are right. */
static bool speculate(struct generation *g, uint32_t from)
{
    struct server *s = g->s;
    struct rf_spec_stats stats;
    const uint32_t steps = g->max_tokens; /* (generate() has cut it to the context) */
    const bool reject = g->sampler.p.temperature > 0.0f;
    const struct rf_spec_sampler sampler = {.pick = pick,
                                            .verify = reject ? verify_draft : nullptr,
                                            .uniform = reject ? sampler_uniform : nullptr,
                                            .p = g->sampler.p,
                                            .ctx = g,
                                            .logits = s->m->logits};
    const double start = now();
    const int32_t *prompt = s->m->seq + from;
    const size_t n_prompt = g->n_prompt - from;
    rf_engine_set_lookup_history(&s->m->e, s->m->seq, g->n_prompt);
    const bool greedy = rf_sampler_greedy(&g->sampler) && g->constraint == nullptr;
    const bool ok = greedy ? rf_engine_speculate(&s->m->e, prompt, n_prompt, steps, emit, g, &stats)
                           : rf_engine_speculate_sampled(&s->m->e, prompt, n_prompt, steps,
                                                         &sampler, emit, g, &stats);
    g->prompt_seconds += stats.prompt_seconds;
    g->generate_seconds = now() - start - stats.prompt_seconds;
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

static bool encode_deferred_images(struct generation *g, uint32_t reused, bool *stopped);

/* Generates after the prompt in s->m->seq; afterwards s->cache holds what its sequence does. */
static bool generate(struct generation *g)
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
    bool stopped = false;
    if (!encode_deferred_images(g, reused, &stopped)) {
        cache_clear(s->cache);
        return false;
    }
    uint32_t from = stopped ? reused : save_points(g, reused, &stopped);
    if (from == UINT32_MAX) {
        cache_clear(s->cache);
        return false;
    }
    const uint32_t img_end = last_image_end(s->m, from, g->n_prompt);
    if (!stopped && img_end > from) {
        if (!prefill_to(g, from, img_end, &stopped)) {
            cache_clear(s->cache);
            return false;
        }
        from = img_end;
    }
    if (!stopped && g->n_prompt > from && g->n_prompt - from > PREFILL_STEP) {
        const uint32_t tail = (g->n_prompt - from - 1) % PREFILL_STEP + 1;
        const uint32_t to = g->n_prompt - tail;
        if (!prefill_to(g, from, to, &stopped)) {
            cache_clear(s->cache);
            return false;
        }
        from = to;
    }
    if (g->max_tokens == 0 || g->max_tokens > s->m->o->context - g->n_prompt) {
        g->max_tokens = s->m->o->context - g->n_prompt;
    }
    g->drafted = drafting && !has_image_after(s->m, from);
    const bool ok = stopped || (g->drafted ? speculate(g, from) : decode(g, from));
    const uint32_t pos = rf_engine_position(&s->m->e);
    if (!ok || pos > g->n_prompt + g->n_generated) {
        cache_clear(s->cache);
        return ok;
    }
    cache_save(s->cache, s->m, pos);
    return true;
}

/* ---------------------------------------------------------------- shared response parts */

static double per_second(uint32_t n, double seconds)
{
    return seconds > 0 ? (double)n / seconds : 0.0;
}

/*
 * usage, and timings: llama.cpp's names, and hipfire's prefill_tok_s and decode_tok_s (which
 * botface reads). The prefill rate is over the tokens not taken from the cache, as llama.cpp's
 * is; cache_n is those taken.
 */
static void timings_json(struct rf_buf *b, const struct generation *g)
{
    const uint32_t fresh = g->n_prompt - g->n_reused;
    const double prefill = per_second(fresh, g->prompt_seconds);
    const double generating = per_second(g->n_generated, g->generate_seconds);
    rf_buf_printf(b,
                  "\"timings\":{\"cache_n\":%u,\"prompt_n\":%u,\"prompt_ms\":%.3f,"
                  "\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f,"
                  "\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f}",
                  g->n_reused, fresh, g->prompt_seconds * 1e3, prefill, g->n_generated,
                  g->generate_seconds * 1e3, generating, prefill, generating);
}

static void usage_json(struct rf_buf *b, const struct generation *g)
{
    rf_buf_printf(b,
                  "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                  "\"prompt_tokens_details\":{\"cached_tokens\":%u}},",
                  g->n_prompt, g->n_generated, g->n_prompt + g->n_generated, g->n_reused);
    timings_json(b, g);
}

/* "id":..,"object":..,"created":..,"model":.. */
static void envelope(struct rf_buf *b, const struct server *s, const char *id, const char *object)
{
    rf_buf_printf(b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":", id, object,
                  (long long)time(nullptr));
    rf_json_write_string(b, s->m->id, strlen(s->m->id));
}

static void stream_start(struct conn *c)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, 200, "text/event-stream", SIZE_MAX, false, g_cors);
    if (!cut_short(c, false)) {
        (void)send_all(c, rf_buf_str(&head), head.length);
    }
    rf_buf_free(&head);
}

static void stream_prefill(struct conn *c, uint32_t done, uint32_t total)
{
    char line[64];
    const int n = snprintf(line, sizeof line, ": prefill %u/%u\n\n", done, total);
    if (n > 0) {
        (void)send_all(c, line, (size_t)n);
    }
}

static void stream_encode(struct conn *c, uint32_t done, uint32_t total)
{
    char line[64];
    const int n = snprintf(line, sizeof line, ": encode %u/%u\n\n", done, total);
    if (n > 0) {
        (void)send_all(c, line, (size_t)n);
    }
}

static void stream_event(struct conn *c, const struct rf_buf *json)
{
    struct rf_buf e = {0};
    rf_http_sse_event(&e, rf_buf_str(json), json->length);
    if (!cut_short(c, true)) {
        (void)send_all(c, rf_buf_str(&e), e.length);
    }
    rf_buf_free(&e);
}

/*
 * The end of a stream that failed (message: why): the error as its last event, which OpenAI
 * clients raise, and neither a finish_reason nor [DONE] after it. The reply did not finish,
 * and its status line said 200 long ago.
 */
static void stream_failed(struct conn *c, const char *message)
{
    struct rf_buf b = {0};
    error_json(&b, c, 500, message);
    stream_event(c, &b);
    rf_buf_free(&b);
}

static const char *finish_reason(const struct generation *g, bool tool_calls)
{
    if (g->length) {
        return "length";
    }
    return tool_calls ? "tool_calls" : "stop";
}

/* The log line of a chat or completion: what it took and how it ended. */
static void log_generation(const char *kind, const struct generation *g, const char *finish,
                           bool ok, const struct conn *c)
{
    const char *end = finish;
    if (!ok) {
        end = "the forward pass failed";
    } else if (c->gone) {
        end = "the client left";
    }
    const long cache = g->s->cache != nullptr ? (long)(g->s->cache - g->s->m->caches) : -1;
    say("%s: cache %ld, %u prompt tokens (%u reused) in %.2f s, %u generated in %.2f s at %.1f "
        "tok/s%s, %s",
        kind, cache, g->n_prompt, g->n_reused, g->prompt_seconds, g->n_generated,
        g->generate_seconds,
        g->generate_seconds > 0 ? (double)g->n_generated / g->generate_seconds : 0.0,
        g->drafted ? " (drafted)" : "", end);
}

/*
 * Tokenizes text into s->m->seq, its control tokens as tokens but in the n_plain stretches
 * `plain` (rf_tokenize_marked); false with a message and the status to answer with if it does
 * not fit the context (the client's mistake) or the tokenizer had no memory for it (ours).
 */
/* rf_tokenize_marked of text[from, to) into s->m->seq + at (room permitting), the plain spans
 * that fall in it moved to it (in `moved`, room for all of them). */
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
 * plain-span boundaries. Returns the token's decoded byte length, or 0 on mismatch. */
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
    if (*plain_i < pp->n_plain && pp->plain[*plain_i].start < byte_pos + plen) {
        const struct rf_span sp = pp->plain[*plain_i];
        if (rf_tokenizer_is_control(t, tok) || byte_pos < sp.start ||
            byte_pos + plen > sp.start + sp.size) {
            return 0;
        }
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
            const struct image_span *ci = cache_image_at(c, t);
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

/* Copies the longest byte-matching active cache slot's tokens into s->m->seq (re-indexing any
 * image spans into s->m->req_images) and advances pos_byte/k/img_i past it. */
static bool adopt_cached_prefix(struct server *s, const struct prefix_prompt *pp, uint32_t *marks,
                                bool mark_set[2], size_t *pos_byte, size_t *k, size_t *img_i)
{
    struct model *m = s->m;
    uint32_t best = UINT32_MAX;
    struct prefix_match best_m = {0};
    for (uint32_t i = 0; i < m->n_slots; i++) {
        if (best != UINT32_MAX && m->caches[i].n <= m->caches[best].n) {
            continue;
        }
        struct prefix_match cur = {0};
        if (match_cached_slot(m, &m->caches[i], pp, &cur)) {
            best = i;
            best_m = cur;
        }
    }
    if (best == UINT32_MAX) {
        return false;
    }
    const struct cache *c = &m->caches[best];
    memcpy(m->seq, c->tokens, (size_t)c->n * sizeof *m->seq);
    size_t placed = 0;
    for (uint32_t t = 0; t < c->n;) {
        if (m->seq[t] < 0) {
            const struct image_span *ci = cache_image_at(c, t);
            if (ci == nullptr) {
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
static bool tokenize_prompt(struct server *s, const char *text, size_t n,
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

/* ---------------------------------------------------------------- /v1/chat/completions */

struct chat {
    struct server *s;
    struct conn *c;
    const struct params *p;
    char id[48];
    struct rf_chat_stream out;
    struct rf_stop stop;
    struct rf_buf content; /* all of it, for an answer not streamed */
    struct rf_buf reasoning;
    uint32_t calls_sent;
    uint32_t head; /* the prompt's marks (struct generation) */
    uint32_t reply;
    struct rf_constraint *constraint;
    bool stream_started; /* stream_start() already sent before image encoding */
};

/* One streamed chunk with a delta; field is "content" or "reasoning_content". */
static void chunk(struct chat *ch, const char *delta_json)
{
    struct rf_buf b = {0};
    envelope(&b, ch->s, ch->id, "chat.completion.chunk");
    rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":null}]}",
                  delta_json);
    stream_event(ch->c, &b);
    rf_buf_free(&b);
}

static void text_delta(struct chat *ch, const char *field, const struct rf_buf *text)
{
    if (text->length == 0) {
        return;
    }
    if (!ch->p->stream) {
        rf_buf_append(strcmp(field, "content") == 0 ? &ch->content : &ch->reasoning,
                      rf_buf_str(text), text->length);
        return;
    }
    struct rf_buf d = {0};
    rf_buf_printf(&d, "{\"%s\":", field);
    rf_json_write_string(&d, rf_buf_str(text), text->length);
    rf_buf_append_char(&d, '}');
    chunk(ch, rf_buf_str(&d));
    rf_buf_free(&d);
}

static void call_json(struct rf_buf *b, const struct chat *ch, uint32_t i, bool with_index)
{
    const struct rf_chat_tool_call *call = &ch->out.calls[i];
    rf_buf_append_char(b, '{');
    if (with_index) {
        rf_buf_printf(b, "\"index\":%u,", i);
    }
    rf_buf_printf(
        b, "\"id\":\"call_%s_%u\",\"type\":\"function\",\"function\":{\"name\":", ch->id + 9, i);
    rf_json_write_string(b, call->name, strlen(call->name));
    rf_buf_append_str(b, ",\"arguments\":");
    rf_json_write_string(b, call->arguments, strlen(call->arguments));
    rf_buf_append_str(b, "}}");
}

static void stream_call_delta(struct chat *ch)
{
    if (!ch->p->stream || (!ch->out.call_started && ch->out.call_args.length == 0)) {
        return;
    }
    struct rf_buf d = {0};
    rf_buf_printf(&d, "{\"tool_calls\":[{\"index\":%u", ch->out.call_index);
    if (ch->out.call_started) {
        rf_buf_printf(&d, ",\"id\":\"call_%s_%u\",\"type\":\"function\",\"function\":{\"name\":",
                      ch->id + 9, ch->out.call_index);
        rf_json_write_string(&d, rf_buf_str(&ch->out.call_name), ch->out.call_name.length);
        rf_buf_append_str(&d, ",\"arguments\":");
        ch->out.call_started = false;
    } else {
        rf_buf_append_str(&d, ",\"function\":{\"arguments\":");
    }
    rf_json_write_string(&d, rf_buf_str(&ch->out.call_args), ch->out.call_args.length);
    rf_buf_append_str(&d, "}}]}");
    rf_buf_truncate(&ch->out.call_args, 0);
    if (d.failed) {
        ch->out.failed = true;
    } else {
        chunk(ch, rf_buf_str(&d));
    }
    rf_buf_free(&d);
}

/* The new text and calls of the output stream, through the stop strings, to the client. */
static void flush_chat(struct chat *ch)
{
    struct rf_buf content = {0};
    rf_stop_feed(&ch->stop, rf_buf_str(&ch->out.content), ch->out.content.length, &content);
    rf_buf_truncate(&ch->out.content, 0);
    text_delta(ch, "reasoning_content", &ch->out.reasoning);
    rf_buf_truncate(&ch->out.reasoning, 0);
    text_delta(ch, "content", &content);
    rf_buf_free(&content);
    stream_call_delta(ch);
    for (; ch->p->stream && ch->calls_sent < ch->out.n_calls; ch->calls_sent++) {
        struct rf_buf d = {0};
        rf_buf_append_str(&d, "{\"tool_calls\":[");
        call_json(&d, ch, ch->calls_sent, true);
        rf_buf_append_str(&d, "]}");
        if (d.failed) {
            ch->out.failed = true;
        } else {
            chunk(ch, rf_buf_str(&d));
        }
        rf_buf_free(&d);
    }
}

static bool chat_token(void *ctx, int32_t token)
{
    struct chat *ch = ctx;
    char bytes[512];
    size_t n = rf_vocab_decode(&ch->s->m->e.tokenizer.vocab, token, bytes, sizeof bytes);
    n = n < sizeof bytes ? n : sizeof bytes;
    rf_chat_stream_token(&ch->out, token, bytes, n);
    flush_chat(ch);
    return !ch->out.done && !ch->stop.hit && !ch->c->gone;
}

static void chat_answer(struct chat *ch, const struct generation *g)
{
    const bool calls = ch->out.n_calls > 0;
    struct rf_buf b = {0};
    envelope(&b, ch->s, ch->id, "chat.completion");
    rf_buf_append_str(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                          "\"content\":");
    if (ch->content.length > 0 || !calls) {
        rf_json_write_string(&b, rf_buf_str(&ch->content), ch->content.length);
    } else {
        rf_buf_append_str(&b, "null");
    }
    if (ch->reasoning.length > 0) {
        rf_buf_append_str(&b, ",\"reasoning_content\":");
        rf_json_write_string(&b, rf_buf_str(&ch->reasoning), ch->reasoning.length);
    }
    if (calls) {
        rf_buf_append_str(&b, ",\"tool_calls\":[");
        for (uint32_t i = 0; i < ch->out.n_calls; i++) {
            if (i > 0) {
                rf_buf_append_char(&b, ',');
            }
            call_json(&b, ch, i, false);
        }
        rf_buf_append_char(&b, ']');
    }
    rf_buf_printf(&b, "},\"finish_reason\":\"%s\"}],", finish_reason(g, calls));
    usage_json(&b, g);
    rf_buf_append_char(&b, '}');
    send_response(ch->c, 200, "application/json", &b, true);
    rf_buf_free(&b);
}

static void chat_stream_end(struct chat *ch, const struct generation *g)
{
    const bool has_calls = ch->out.n_calls > 0 || ch->out.n_streamed > 0;
    struct rf_buf b = {0};
    envelope(&b, ch->s, ch->id, "chat.completion.chunk");
    rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],",
                  finish_reason(g, has_calls));
    timings_json(&b, g); /* on the last chunk always, as llama.cpp does */
    rf_buf_append_char(&b, '}');
    stream_event(ch->c, &b);
    if (ch->p->usage_in_stream) {
        rf_buf_truncate(&b, 0);
        envelope(&b, ch->s, ch->id, "chat.completion.chunk");
        rf_buf_append_str(&b, ",\"choices\":[],");
        usage_json(&b, g);
        rf_buf_append_char(&b, '}');
        stream_event(ch->c, &b);
    }
    (void)send_all(ch->c, "data: [DONE]\n\n", 14);
    rf_buf_free(&b);
}

/* What generation left held back (an open block, a possible stop string) out. */
static void chat_finish(struct chat *ch)
{
    rf_chat_stream_finish(&ch->out);
    flush_chat(ch);
    struct rf_buf rest = {0};
    rf_stop_flush(&ch->stop, &rest);
    text_delta(ch, "content", &rest);
    rf_buf_free(&rest);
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

/* Releases the current request's image/video references and unpins embd_cache entries. */
static void clear_req_images(struct model *m)
{
    for (size_t i = 0; i < m->cap_req_images; i++) {
        rf_vision_image_free(&m->req_images[i].owned);
        free(m->req_images[i].raw);
        m->req_images[i] = (struct req_image){0};
    }
    m->n_req_images = 0;
    for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
        m->embd_cache[i].pinned = false;
    }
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
            e->pinned = true;
            return &e->img;
        }
    }
    return nullptr;
}

/* Inserts *img (taking ownership of its embd) into embd_cache and pins it; returns a pointer to
 * the cached entry, or null if all slots are pinned by the current request (caller keeps *img). */
static const struct rf_vision_image *
embd_cache_put(struct model *m, const uint8_t sha[RF_SHA256_BYTES], struct rf_vision_image *img)
{
    size_t victim = EMBD_CACHE_SLOTS;
    for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
        if (!m->embd_cache[i].used) {
            victim = i;
            break;
        }
        if (!m->embd_cache[i].pinned &&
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
    e->pinned = true;
    memcpy(e->sha256, sha, RF_SHA256_BYTES);
    e->img = *img;
    *img = (struct rf_vision_image){0};
    e->last_used = ++m->embd_clock;
    return &e->img;
}

struct encode_ctx {
    struct server *s;
    struct conn *c;
    bool stream;
};

// cppcheck-suppress constParameterCallback ; an rf_encode_progress_fn
static bool on_encode_progress(void *ctx, uint32_t done, uint32_t total)
{
    const struct encode_ctx *ec = ctx;
    if (g_stopping || !between_tokens(ec->s) || (ec->c != nullptr && ec->c->gone)) {
        return false;
    }
    if (ec->stream && ec->c != nullptr) {
        stream_encode(ec->c, done, total);
    }
    return !g_stopping && (ec->c == nullptr || !ec->c->gone) && between_tokens(ec->s);
}

/* Finds an already-encoded image in req_images[0..limit) matching sha (when embd_cache was full
 * of pinned entries), or null. */
static const struct rf_vision_image *find_req_encoded(const struct model *m, size_t limit,
                                                      const uint8_t sha[RF_SHA256_BYTES])
{
    for (size_t j = 0; j < limit; j++) {
        if (m->req_images[j].img != nullptr &&
            memcmp(m->req_images[j].span.sha256, sha, RF_SHA256_BYTES) == 0) {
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
    if (!rf_video_decode_memory(src->raw, src->raw_len, m->e.video_template, 0, &vf, err,
                                sizeof err)) {
        return false;
    }
    bool ok = true;
    for (size_t j = start_i; j < m->n_req_images && ok && !*stopped; j++) {
        struct req_image *rj = &m->req_images[j];
        if (!rj->is_video || rj->img != nullptr || rj->span.start + rj->span.count <= reused ||
            memcmp(rj->video_sha, vid_sha, RF_SHA256_BYTES) != 0) {
            continue;
        }
        const struct rf_vision_image *hit = embd_cache_get(m, rj->span.sha256);
        if (hit == nullptr) {
            hit = find_req_encoded(m, j, rj->span.sha256);
        }
        if (hit != nullptr) {
            rj->img = hit;
            continue;
        }
        const uint32_t g = rj->pair_idx;
        if (g >= vf.n_pairs) {
            ok = false;
            break;
        }
        const uint32_t i0 = g * 2u;
        const uint32_t i1 = i0 + 1u < vf.n_frames ? i0 + 1u : vf.n_frames - 1u;
        struct rf_vision_image enc = {0};
        bool stop_now = false;
        const bool enc_ok = rf_engine_encode_video_pair(&m->e, &vf.frames[i0], &vf.frames[i1],
                                                        on_encode_progress, ec, &enc, &stop_now);
        if (!enc_ok) {
            ok = false;
            break;
        }
        if (stop_now) {
            rf_vision_image_free(&enc);
            *stopped = true;
            break;
        }
        if (enc.n_tokens != rj->span.count) {
            rf_vision_image_free(&enc);
            ok = false;
            break;
        }
        const struct rf_vision_image *cached = embd_cache_put(m, rj->span.sha256, &enc);
        if (cached != nullptr) {
            rj->img = cached;
        } else {
            rj->owned = enc;
            rj->img = &rj->owned;
        }
    }
    rf_video_frames_free(&vf);
    return ok;
}

/* Encodes any deferred images/videos (known from KV cache slots, skipped before reuse_or_reset)
 * that actually fall at or past `reused` and therefore must be prefilled. Spans covered by KV
 * reuse (start + count <= reused) are never decoded or encoded. */
static bool encode_deferred_images(struct generation *g, uint32_t reused, bool *stopped)
{
    struct model *m = g->s->m;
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
        if (ri->is_video) {
            ok = encode_deferred_video(m, i, reused, &ec, stopped);
            continue;
        }
        const struct req_image *src = find_deferred_raw(m, ri->span.sha256);
        if (src == nullptr) {
            ok = false;
            break;
        }
        struct rf_image_rgb rgb = {0};
        char err[128] = "";
        if (!rf_image_decode(src->raw, src->raw_len, &rgb, err, sizeof err)) {
            ok = false;
            break;
        }
        struct rf_vision_image enc = {0};
        bool stop_now = false;
        const bool enc_ok =
            rf_engine_encode_image(&m->e, &rgb, on_encode_progress, &ec, &enc, &stop_now);
        rf_image_rgb_free(&rgb);
        if (!enc_ok) {
            ok = false;
            break;
        }
        if (stop_now) {
            rf_vision_image_free(&enc);
            *stopped = true;
            break;
        }
        if (enc.n_tokens != ri->span.count) {
            rf_vision_image_free(&enc);
            ok = false;
            break;
        }
        const struct rf_vision_image *cached = embd_cache_put(m, ri->span.sha256, &enc);
        if (cached != nullptr) {
            ri->img = cached;
        } else {
            ri->owned = enc;
            ri->img = &ri->owned;
        }
    }
    free_deferred_raw(m);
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
static bool decode_one_video_item(struct server *s, struct decoded_media_item *items, size_t i,
                                  uint8_t *raw, size_t raw_len, char *message, size_t message_size,
                                  int *status)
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
    const bool ok = rf_video_decode_memory(raw, raw_len, s->m->e.video_template, 0, &items[i].vf,
                                           message, message_size);
    free(raw);
    if (!ok) {
        *status = 400;
        return false;
    }
    video_cache_put(s->m, items[i].sha, items[i].vf.n_pairs, items[i].vf.pair_timestamps);
    items[i].n_pairs = items[i].vf.n_pairs;
    return true;
}

/* Phase 1: validate data URIs, base64-decode, hash, and decode cache-miss images and videos. */
static bool decode_chat_media(struct server *s, const struct rf_chat_image *media, size_t n_media,
                              struct decoded_media_item *items, size_t *total_spans, bool *has_vid,
                              char *message, size_t message_size, int *status)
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
            item_ok =
                decode_one_video_item(s, items, i, raw, raw_len, message, message_size, status);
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
        stream_start(c);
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
static bool prepare_chat_multimodal(struct server *s, struct conn *c, const struct params *p,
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

    bool ok = decode_chat_media(s, media, n_media, items, &total_spans, &has_vid, message,
                                message_size, status);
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
        clear_req_images(s->m);
    }
    return ok;
}

/* Runs a chat request whose prompt is in s->m->seq, and answers it: the reply, or an error. */
static void chat_run(struct chat *ch, uint32_t n_prompt, bool *keep_alive)
{
    struct server *s = ch->s;
    struct generation g = {.s = s,
                           .c = ch->c,
                           .stream = ch->p->stream,
                           .chat = true,
                           .n_prompt = n_prompt,
                           .head = ch->head,
                           .reply = ch->reply,
                           .max_tokens = ch->p->max_tokens,
                           .constraint = ch->constraint,
                           .on_token = chat_token,
                           .ctx = ch};
    if (!rf_sampler_init(&g.sampler, s->m->e.vocab, ch->p->sample, ch->p->seed)) {
        if (ch->stream_started) {
            stream_failed(ch->c, "out of memory");
            *keep_alive = false;
        } else {
            send_error(ch->c, 500, "out of memory", *keep_alive);
        }
        return;
    }
    if (ch->p->stream) {
        ch->out.stream_calls = true;
        if (!ch->stream_started) {
            stream_start(ch->c);
        }
        chunk(ch, "{\"role\":\"assistant\",\"content\":\"\"}");
        *keep_alive = false;
    }
    const bool ok = generate(&g);
    rf_sampler_free(&g.sampler);
    chat_finish(ch);
    const char *failure = nullptr;
    if (!ok) {
        failure = "the forward pass failed";
    } else if (ch->out.failed) { /* without a tool call the model made, it is no reply */
        failure = "out of memory";
    }
    if (failure != nullptr && ch->p->stream) {
        stream_failed(ch->c, failure);
    } else if (failure != nullptr) {
        send_error(ch->c, 500, failure, *keep_alive);
    } else if (ch->p->stream) {
        chat_stream_end(ch, &g);
    } else {
        chat_answer(ch, &g);
    }
    log_generation("chat", &g, finish_reason(&g, ch->out.n_calls > 0 || ch->out.n_streamed > 0), ok,
                   ch->c);
}

static bool text_is(const struct rf_json *v, const char *text);

/* Builds a constraint for tool_choice ("required"/named) or response_format (json_object /
 * json_schema), if requested; leaves *out null when unconstrained. */
static bool build_chat_constraint(struct server *s, const struct rf_json *req,
                                  const struct rf_chat_prompt *prompt, struct rf_constraint **out,
                                  char *message, size_t message_size)
{
    *out = nullptr;
    const char *ptxt = rf_buf_str(&prompt->text);
    const size_t plen = prompt->text.length;
    const bool starts_in_think = s->m->e.specials.format == RF_CHAT_QWEN4 &&
                                 ((plen >= 7 && memcmp(ptxt + plen - 7, "<think>", 7) == 0) ||
                                  (plen >= 8 && memcmp(ptxt + plen - 8, "<think>\n", 8) == 0));
    const struct rf_json *choice = rf_json_get(req, "tool_choice");
    if (text_is(choice, "required")) {
        return rf_constraint_create_tool(&s->m->vocab_index, &s->m->e.specials, s->m->e.eos,
                                         starts_in_think, rf_json_get(req, "tools"), nullptr, 0,
                                         out, message, message_size);
    }
    if (choice != nullptr && choice->type == RF_JSON_OBJECT) {
        const struct rf_json *fn = rf_json_get(choice, "function");
        const struct rf_json *name = rf_json_get(fn, "name");
        return rf_constraint_create_tool(&s->m->vocab_index, &s->m->e.specials, s->m->e.eos,
                                         starts_in_think, rf_json_get(req, "tools"), name->text,
                                         name->length, out, message, message_size);
    }
    const struct rf_json *fmt = rf_json_get(req, "response_format");
    if (fmt == nullptr || fmt->type == RF_JSON_NULL) {
        return true;
    }
    const struct rf_json *ftype = rf_json_get(fmt, "type");
    if (text_is(ftype, "json_object")) {
        return rf_constraint_create_json(&s->m->vocab_index, &s->m->e.specials, s->m->e.eos,
                                         starts_in_think, nullptr, false, out, message,
                                         message_size);
    }
    if (text_is(ftype, "json_schema")) {
        const struct rf_json *js = rf_json_get(fmt, "json_schema");
        const struct rf_json *schema = rf_json_get(js, "schema");
        const struct rf_json *strict = rf_json_get(js, "strict");
        const bool strict_on = strict != nullptr && strict->type == RF_JSON_TRUE;
        return rf_constraint_create_json(&s->m->vocab_index, &s->m->e.specials, s->m->e.eos,
                                         starts_in_think, schema, strict_on, out, message,
                                         message_size);
    }
    return true;
}

static void handle_chat(struct server *s, struct conn *c, const struct rf_json *req,
                        bool *keep_alive)
{
    struct params p;
    const char *error = nullptr;
    char message[256] = "";
    struct rf_chat_prompt prompt = {.allow_images = s->m->e.vision, .allow_videos = s->m->e.video};
    struct rf_constraint *constraint = nullptr;
    uint32_t n_prompt = 0;
    uint32_t marks[2] = {0, 0};
    bool stream_started = false;
    bool cancelled = false;
    if (!read_params(s, req, &p, &error)) {
        send_error(c, 400, error, *keep_alive);
        return;
    }
    clear_req_images(s->m);
    int status = 400;
    /* the template's control tokens are tokens; one a client spelled in a message is text */
    bool ok = rf_chat_render(s->m->e.specials.format, req, &prompt, message, sizeof message);
    if (ok) {
        ok = build_chat_constraint(s, req, &prompt, &constraint, message, sizeof message);
    }
    if (ok) {
        size_t n_images = 0;
        (void)rf_chat_prompt_images(&prompt, &n_images);
        if (n_images > 0) {
            ok = prepare_chat_multimodal(s, c, &p, &prompt, marks, &n_prompt, &stream_started,
                                         &cancelled, message, sizeof message, &status);
        } else {
            size_t n_plain = 0;
            const struct rf_span *plain = rf_chat_prompt_plain(&prompt, &n_plain);
            const size_t cuts[2] = {prompt.head_end, prompt.reply_start};
            ok = tokenize_prompt(s, rf_buf_str(&prompt.text), prompt.text.length, plain, n_plain,
                                 cuts, marks, &n_prompt, message, sizeof message, &status);
        }
    }
    rf_chat_prompt_free(&prompt);
    if (!ok) {
        rf_constraint_free(constraint);
        clear_req_images(s->m);
        if (cancelled) {
            *keep_alive = false;
        } else if (stream_started) {
            stream_failed(c, message);
            *keep_alive = false;
        } else {
            send_error(c, status, message, *keep_alive);
        }
        return;
    }
    struct chat ch = {.s = s,
                      .c = c,
                      .p = &p,
                      .stop = {.words = p.stop, .n_words = p.n_stop},
                      .head = marks[0],
                      .reply = marks[1],
                      .constraint = constraint,
                      .stream_started = stream_started};
    (void)snprintf(ch.id, sizeof ch.id, "chatcmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    rf_chat_stream_init(&ch.out, &s->m->e.specials, req);
    chat_run(&ch, n_prompt, keep_alive);
    rf_constraint_free(constraint);
    clear_req_images(s->m);
    rf_chat_stream_free(&ch.out);
    rf_stop_free(&ch.stop);
    rf_buf_free(&ch.content);
    rf_buf_free(&ch.reasoning);
}

/* ---------------------------------------------------------------- /v1/completions */

struct completion {
    struct server *s;
    struct conn *c;
    const struct params *p;
    char id[48];
    struct rf_buf pending; /* UTF-8 not yet complete */
    struct rf_stop stop;
    struct rf_buf text; /* all of it, for an answer not streamed */
};

static void completion_text(struct completion *k, const struct rf_buf *text)
{
    if (text->length == 0) {
        return;
    }
    if (!k->p->stream) {
        rf_buf_append(&k->text, rf_buf_str(text), text->length);
        return;
    }
    struct rf_buf b = {0};
    envelope(&b, k->s, k->id, "text_completion");
    rf_buf_append_str(&b, ",\"choices\":[{\"index\":0,\"text\":");
    rf_json_write_string(&b, rf_buf_str(text), text->length);
    rf_buf_append_str(&b, ",\"finish_reason\":null}]}");
    stream_event(k->c, &b);
    rf_buf_free(&b);
}

static bool completion_token(void *ctx, int32_t token)
{
    struct completion *k = ctx;
    if (token == k->s->m->e.eos) {
        return false;
    }
    char bytes[512];
    size_t n = rf_vocab_decode(&k->s->m->e.tokenizer.vocab, token, bytes, sizeof bytes);
    rf_buf_append(&k->pending, bytes, n < sizeof bytes ? n : sizeof bytes);
    struct rf_buf utf8 = {0};
    struct rf_buf out = {0};
    rf_utf8_drain(&k->pending, &utf8, false);
    rf_stop_feed(&k->stop, rf_buf_str(&utf8), utf8.length, &out);
    completion_text(k, &out);
    rf_buf_free(&utf8);
    rf_buf_free(&out);
    return !k->stop.hit && !k->c->gone;
}

/* The text generation left held back (a possible stop string, bytes of a character) out. */
static void completion_flush(struct completion *k)
{
    struct rf_buf utf8 = {0};
    struct rf_buf out = {0};
    rf_utf8_drain(&k->pending, &utf8, true);
    rf_stop_feed(&k->stop, rf_buf_str(&utf8), utf8.length, &out);
    rf_stop_flush(&k->stop, &out);
    completion_text(k, &out);
    rf_buf_free(&utf8);
    rf_buf_free(&out);
}

static void completion_end(struct completion *k, const struct generation *g)
{
    struct rf_buf b = {0};
    envelope(&b, k->s, k->id, "text_completion");
    if (k->p->stream) {
        rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]",
                      finish_reason(g, false));
        rf_buf_append_char(&b, ',');
        if (k->p->usage_in_stream) {
            usage_json(&b, g);
        } else {
            timings_json(&b, g);
        }
        rf_buf_append_char(&b, '}');
        stream_event(k->c, &b);
        (void)send_all(k->c, "data: [DONE]\n\n", 14);
    } else {
        rf_buf_append_str(&b, ",\"choices\":[{\"index\":0,\"text\":");
        rf_json_write_string(&b, rf_buf_str(&k->text), k->text.length);
        rf_buf_printf(&b, ",\"logprobs\":null,\"finish_reason\":\"%s\"}],",
                      finish_reason(g, false));
        usage_json(&b, g);
        rf_buf_append_char(&b, '}');
        send_response(k->c, 200, "application/json", &b, true);
    }
    rf_buf_free(&b);
}

/* The prompt as token ids (an array) or text, into s->m->seq. */
static bool completion_prompt(struct server *s, const struct rf_json *prompt, uint32_t *n,
                              char *error, size_t error_size, int *status)
{
    *status = 400;
    if (prompt != nullptr && prompt->type == RF_JSON_STRING) {
        /* a raw prompt is the client's whole: its control tokens are tokens */
        return tokenize_prompt(s, prompt->text, prompt->length, nullptr, 0, nullptr, nullptr, n,
                               error, error_size, status);
    }
    if (prompt == nullptr || prompt->type != RF_JSON_ARRAY || prompt->count == 0 ||
        prompt->count >= s->m->o->context) {
        (void)snprintf(error, error_size, "prompt must be a string or 1 to %u token ids",
                       s->m->o->context - 1);
        return false;
    }
    uint32_t i = 0;
    for (const struct rf_json *t = prompt->first; t != nullptr; t = t->next) {
        if (t->type != RF_JSON_NUMBER || !t->integer || t->number < 0 ||
            t->number >= (double)s->m->e.vocab) {
            (void)snprintf(error, error_size, "token ids must be integers below %u", s->m->e.vocab);
            return false;
        }
        s->m->seq[i++] = (int32_t)t->number;
    }
    *n = i;
    return true;
}

static void handle_completion(struct server *s, struct conn *c, const struct rf_json *req,
                              bool *keep_alive)
{
    struct params p;
    const char *error = nullptr;
    char message[256] = "";
    uint32_t n_prompt = 0;
    if (!read_params(s, req, &p, &error)) {
        send_error(c, 400, error, *keep_alive);
        return;
    }
    int status = 400;
    if (!completion_prompt(s, rf_json_get(req, "prompt"), &n_prompt, message, sizeof message,
                           &status)) {
        send_error(c, status, message, *keep_alive);
        return;
    }
    struct completion k = {.s = s, .c = c, .p = &p, .stop = {.words = p.stop, .n_words = p.n_stop}};
    (void)snprintf(k.id, sizeof k.id, "cmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    struct generation g = {.s = s,
                           .c = c,
                           .stream = p.stream,
                           .n_prompt = n_prompt,
                           .max_tokens = p.max_tokens > 0 ? p.max_tokens : 16,
                           .on_token = completion_token,
                           .ctx = &k};
    if (!rf_sampler_init(&g.sampler, s->m->e.vocab, p.sample, p.seed)) {
        send_error(c, 500, "out of memory", *keep_alive);
        return;
    }
    if (p.stream) {
        stream_start(c);
        *keep_alive = false;
    }
    const bool ok = generate(&g);
    completion_flush(&k);
    if (!ok && p.stream) {
        stream_failed(c, "the forward pass failed");
    } else if (!ok) {
        send_error(c, 500, "the forward pass failed", *keep_alive);
    } else {
        completion_end(&k, &g);
    }
    log_generation("completion", &g, finish_reason(&g, false), ok, c);
    rf_sampler_free(&g.sampler);
    rf_buf_free(&k.pending);
    rf_buf_free(&k.text);
    rf_stop_free(&k.stop);
}

/* ---------------------------------------------------------------- routing */

/* Whether v is the string text. */
static bool text_is(const struct rf_json *v, const char *text)
{
    return v != nullptr && v->type == RF_JSON_STRING && v->length == strlen(text) &&
           memcmp(v->text, text, v->length) == 0;
}

/* Append a JSON array of null-terminated strings. */
static void append_string_array(struct rf_buf *b, const char *const *items)
{
    rf_buf_append_char(b, '[');
    for (size_t j = 0; items[j] != nullptr; j++) {
        if (j > 0) {
            rf_buf_append_char(b, ',');
        }
        rf_json_write_string(b, items[j], strlen(items[j]));
    }
    rf_buf_append_char(b, ']');
}

/* Append the optional architecture.reasoning_efforts array for /v1/models. */
static void append_efforts(struct rf_buf *b, const char *const *efforts)
{
    if (efforts == nullptr || efforts[0] == nullptr) {
        return;
    }
    rf_buf_append_str(b, ",\"reasoning_efforts\":");
    append_string_array(b, efforts);
}

/* Append the optional OpenRouter-style top-level reasoning object for /v1/models. */
static void append_reasoning(struct rf_buf *b, const struct rf_engine_reasoning *r)
{
    if (r->supported_efforts == nullptr || r->supported_efforts[0] == nullptr) {
        return;
    }
    rf_buf_append_str(b, ",\"reasoning\":{\"default_effort\":");
    if (r->default_effort != nullptr) {
        rf_json_write_string(b, r->default_effort, strlen(r->default_effort));
    } else {
        rf_buf_append_str(b, "null");
    }
    rf_buf_printf(b, ",\"default_enabled\":%s,\"mandatory\":%s,\"supported_efforts\":",
                  r->default_enabled ? "true" : "false", r->mandatory ? "true" : "false");
    append_string_array(b, r->supported_efforts);
    rf_buf_append_char(b, '}');
}

/* Every model served; whether it is loaded now, and with its drafter and vision (or will be). */
static void handle_models(const struct server *s, struct conn *c, bool keep_alive)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "{\"object\":\"list\",\"data\":[");
    for (size_t i = 0; i < s->o->n_models; i++) {
        const struct model *m = &s->models[i];
        rf_buf_append_str(&b, i > 0 ? ",{\"id\":" : "{\"id\":");
        rf_json_write_string(&b, m->id, strlen(m->id));
        const bool drafter = m->loaded ? m->e.drafter : m->o->draft != nullptr;
        const bool vision = m->loaded ? m->e.vision : m->o->mmproj != nullptr;
        const bool video =
            m->loaded ? m->e.video
                      : (m->o->mmproj != nullptr && m->caps.video_template != RF_VIDEO_NONE);
        const struct rf_engine_reasoning *r = m->loaded ? &m->e.reasoning : &m->caps.reasoning;
        const char *in_mod = "\"text\"";
        if (video) {
            in_mod = "\"text\",\"image\",\"video\"";
        } else if (vision) {
            in_mod = "\"text\",\"image\"";
        }
        rf_buf_printf(
            &b,
            ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rifosh\","
            "\"architecture\":{\"input_modalities\":[%s],\"output_modalities\":[\"text\"]",
            (long long)time(nullptr), in_mod);
        append_efforts(&b, r->supported_efforts);
        rf_buf_append_char(&b, '}');
        append_reasoning(&b, r);
        rf_buf_printf(&b,
                      ",\"meta\":{\"n_ctx\":%u,\"drafter\":%s,\"vision\":%s,\"video\":%s,"
                      "\"loaded\":%s}}",
                      m->o->context, drafter ? "true" : "false", vision ? "true" : "false",
                      video ? "true" : "false", m->loaded ? "true" : "false");
    }
    rf_buf_append_str(&b, "]}");
    send_response(c, 200, "application/json", &b, keep_alive);
    rf_buf_free(&b);
}

static bool load_model(struct server *s, struct model *m);

/* The model a request's "model" names (an id, or a file's name without .gguf; none, the
 * first), or null. */
static struct model *named_model(struct server *s, const struct rf_json *name)
{
    if (name == nullptr || name->type == RF_JSON_NULL) {
        return &s->models[0];
    }
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *m = &s->models[i];
        if (text_is(name, m->id) || text_is(name, m->file_id)) {
            return m;
        }
    }
    return nullptr;
}

/* The 404 for a model not served, which names those that are. */
static void not_served(const struct server *s, struct conn *c, const struct rf_json *name,
                       bool keep_alive)
{
    struct rf_buf message = {0};
    if (name != nullptr && name->type == RF_JSON_STRING) {
        rf_buf_printf(&message, "no model \"%.*s\" here; the models are",
                      (int)(name->length < 64 ? name->length : 64), name->text);
    } else {
        rf_buf_append_str(&message, "no model of that kind here; the models are");
    }
    for (size_t i = 0; i < s->o->n_models; i++) {
        rf_buf_printf(&message, "%s %s", i > 0 ? "," : "", s->models[i].id);
    }
    send_error(c, 404, message.failed ? "no such model" : rf_buf_str(&message), keep_alive);
    rf_buf_free(&message);
}

/*
 * The model a request names, loaded, as s->m. False, answered, for a model not served or one
 * that cannot be loaded.
 */
static bool choose_model(struct server *s, struct conn *c, const struct rf_json *req,
                         bool keep_alive)
{
    const struct rf_json *name = rf_json_get(req, "model");
    struct model *m = named_model(s, name);
    if (m == nullptr) {
        not_served(s, c, name, keep_alive);
        return false;
    }
    s->cache = nullptr; /* (it may be a model's that makes room) */
    if (!m->loaded && !load_model(s, m)) {
        char message[192];
        (void)snprintf(message, sizeof message, "the model %s could not be loaded", m->id);
        send_error(c, 503, message, keep_alive);
        return false;
    }
    m->used = ++s->clock;
    s->m = m;
    return true;
}

static bool valid_tool_choice_obj(const struct rf_json *choice)
{
    if (choice->type != RF_JSON_OBJECT || !text_is(rf_json_get(choice, "type"), "function")) {
        return false;
    }
    const struct rf_json *fn = rf_json_get(choice, "function");
    const struct rf_json *name = rf_json_get(fn, "name");
    return fn != nullptr && fn->type == RF_JSON_OBJECT && name != nullptr &&
           name->type == RF_JSON_STRING && name->length > 0;
}

static bool valid_response_format(const struct rf_json *format)
{
    if (format == nullptr || format->type == RF_JSON_NULL) {
        return true;
    }
    if (format->type != RF_JSON_OBJECT) {
        return false;
    }
    const struct rf_json *type = rf_json_get(format, "type");
    if (text_is(type, "text") || text_is(type, "json_object")) {
        return true;
    }
    if (text_is(type, "json_schema")) {
        const struct rf_json *js = rf_json_get(format, "json_schema");
        const struct rf_json *schema = rf_json_get(js, "schema");
        return js != nullptr && js->type == RF_JSON_OBJECT && schema != nullptr &&
               schema->type == RF_JSON_OBJECT;
    }
    return false;
}

/*
 * A chat's tool_choice and response_format: what is not done is refused (the error, or null),
 * not answered otherwise. tool_choice "none" offers no tools: they leave the request.
 */
static const char *chat_options(struct rf_json *req)
{
    const struct rf_json *choice = rf_json_get(req, "tool_choice");
    const struct rf_json *format = rf_json_get(req, "response_format");
    if (choice != nullptr && choice->type != RF_JSON_NULL && !text_is(choice, "auto") &&
        !text_is(choice, "none") && !text_is(choice, "required") &&
        !valid_tool_choice_obj(choice)) {
        return "tool_choice must be \"auto\", \"none\", \"required\", or a function object";
    }
    if (!valid_response_format(format)) {
        return "response_format must be text, json_object, or json_schema";
    }
    if (text_is(choice, "none")) { /* every "tools" key: the last is the one read */
        for (struct rf_json **at = &req->first; *at != nullptr;) {
            if ((*at)->key_length == 5 && memcmp((*at)->key, "tools", 5) == 0) {
                *at = (*at)->next;
                req->count--;
            } else {
                at = &(*at)->next;
            }
        }
    }
    return nullptr;
}

static void handle_post(struct server *s, struct conn *c, const struct rf_http_request *req,
                        const char *body, bool *keep_alive)
{
    const bool chat = rf_http_span_is(req->path, "/v1/chat/completions") ||
                      rf_http_span_is(req->path, "/chat/completions");
    const bool completion =
        rf_http_span_is(req->path, "/v1/completions") || rf_http_span_is(req->path, "/completions");
    if (!chat && !completion) {
        send_error(c, 404, "no such endpoint", *keep_alive);
        return;
    }
    struct rf_json_doc doc;
    char error[128] = "";
    if (!rf_json_parse(body, req->content_length, &doc, error, sizeof error)) {
        send_error(c, doc.out_of_memory ? 500 : 400, error, *keep_alive);
        return;
    }
    const char *refused = nullptr;
    if (doc.root->type != RF_JSON_OBJECT) {
        refused = "the body must be a JSON object";
    } else if (chat) {
        refused = chat_options(doc.root);
    }
    if (refused != nullptr) {
        send_error(c, 400, refused, *keep_alive);
    } else if (!choose_model(s, c, doc.root, *keep_alive)) {
        /* answered */
    } else if (chat) {
        handle_chat(s, c, doc.root, keep_alive);
    } else {
        handle_completion(s, c, doc.root, keep_alive);
    }
    rf_json_free(&doc);
}

/* Counts the request and names it for the log. */
static void name_request(struct server *s, struct conn *c, const struct rf_http_request *req)
{
    s->requests++;
    (void)snprintf(c->what, sizeof c->what, "%.*s %.*s",
                   (int)(req->method.n < 16 ? req->method.n : 16), req->method.p,
                   (int)(req->path.n < 64 ? req->path.n : 64), req->path.p);
}

/*
 * Whether a request is refused for coming from a web page, and answered so (403). A browser
 * names the page's origin in every request a script makes to another site (Origin); clients
 * that are not browsers name none. Without --cors no page may call: else any site the user
 * opens could run the models and read their answers, push the cached conversations out and
 * load or unload models. With it, the page of that origin may ("*": any page).
 */
static bool refused_origin(struct conn *c, const struct rf_http_request *req, bool keep_alive)
{
    const struct rf_http_span *origin = rf_http_header(req, "origin");
    if (origin == nullptr ||
        (g_cors != nullptr && (strcmp(g_cors, "*") == 0 || rf_http_span_is(*origin, g_cors)))) {
        return false;
    }
    send_error(c, 403,
               g_cors == nullptr
                   ? "a web page's request (it names an Origin) is refused: see serve --cors"
                   : "a request from another origin than --cors names is refused",
               keep_alive);
    return true;
}

/* What needs no model: everything but a POST, which may be answered during another's reply. */
static void route_light(struct server *s, struct conn *c, const struct rf_http_request *req,
                        bool keep_alive)
{
    name_request(s, c, req);
    if (refused_origin(c, req, keep_alive)) {
        /* answered */
    } else if (rf_http_span_is(req->method, "OPTIONS")) {
        send_response(c, 204, nullptr, nullptr, keep_alive);
    } else if (rf_http_span_is(req->method, "GET") && (rf_http_span_is(req->path, "/health") ||
                                                       rf_http_span_is(req->path, "/v1/health"))) {
        struct rf_buf b = {0};
        rf_buf_append_str(&b, "{\"status\":\"ok\"}");
        send_response(c, 200, "application/json", &b, keep_alive);
        rf_buf_free(&b);
    } else if (rf_http_span_is(req->method, "GET") && (rf_http_span_is(req->path, "/v1/models") ||
                                                       rf_http_span_is(req->path, "/models"))) {
        handle_models(s, c, keep_alive);
    } else {
        send_error(c, 404, "no such endpoint", keep_alive);
    }
}

static void route(struct server *s, struct conn *c, const struct rf_http_request *req,
                  const char *body, bool *keep_alive)
{
    if (!rf_http_span_is(req->method, "POST")) {
        route_light(s, c, req, *keep_alive);
        return;
    }
    name_request(s, c, req);
    if (refused_origin(c, req, *keep_alive)) {
        return;
    }
    s->busy = c;
    s->checked = now();
    handle_post(s, c, req, body, keep_alive);
    s->busy = nullptr;
}

static int status_of(enum rf_http_result r)
{
    switch (r) {
    case RF_HTTP_TOO_LARGE:
        return 431;
    case RF_HTTP_NO_LENGTH:
        return 411;
    case RF_HTTP_BAD_VERSION:
        return 505;
    default:
        return 400;
    }
}

/*
 * Connections. Clients keep connections open between requests (keep-alive) and open more for
 * requests in parallel, so the server watches all of them (poll) and answers whichever has a
 * whole request; one idle connection must not keep the others waiting. Requests still run one
 * at a time: while one generates, the others' bytes wait in the kernel.
 */

static void drop(struct conn *c)
{
    rf_buf_free(&c->in);
    (void)close(c->fd);
    *c = (struct conn){.fd = -1};
}

/* What the connection has for us (poll said it has something); false if it closed. */
static bool take_in(struct conn *c)
{
    char piece[65536];
    const ssize_t n = recv(c->fd, piece, sizeof piece, MSG_DONTWAIT);
    if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
        return true;
    }
    if (n <= 0) {
        return false;
    }
    rf_buf_append(&c->in, piece, (size_t)n);
    c->last = now();
    return !c->in.failed; /* no memory for the request: without its bytes it means nothing */
}

enum next {
    NEXT_WAIT,
    NEXT_CLOSE,
    NEXT_READY
};

/* The first request in c->in: whole (NEXT_READY), still coming, or refused and answered
 * (NEXT_CLOSE). */
static enum next next_request(const struct server *s, struct conn *c, struct rf_http_request *req)
{
    const enum rf_http_result r = rf_http_parse(rf_buf_str(&c->in), c->in.length, req);
    /* refused by the length it announces, before it comes */
    const bool too_large = r == RF_HTTP_OK && req->content_length > s->max_body;
    if (r == RF_HTTP_INCOMPLETE ||
        (r == RF_HTTP_OK && !too_large && c->in.length < req->head_length + req->content_length)) {
        /* a client that asked (curl does, past 1 MiB) waits for this before its body; without
         * it, until its own timeout (curl's: 1 s) */
        static const char go_on[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (r == RF_HTTP_OK && req->expect_continue && !c->continued) {
            c->continued = true;
            (void)send_all(c, go_on, sizeof go_on - 1);
        }
        return c->gone ? NEXT_CLOSE : NEXT_WAIT;
    }
    if (r == RF_HTTP_OK && !too_large) {
        c->failures = rf_buf_failures();
        return NEXT_READY;
    }
    c->what[0] = '\0';
    c->failures = rf_buf_failures();
    if (too_large) {
        static constexpr size_t mib = (size_t)1024 * 1024;
        char msg[96];
        if (s->max_body % mib == 0) {
            (void)snprintf(msg, sizeof msg, "the body is larger than %zu MiB", s->max_body / mib);
        } else {
            (void)snprintf(msg, sizeof msg, "the body is larger than %zu bytes", s->max_body);
        }
        send_error(c, 413, msg, false);
    } else {
        send_error(c, status_of(r), "malformed request", false);
    }
    return NEXT_CLOSE;
}

/* After an answer: the request leaves c->in. Whether the connection stays. */
static bool request_done(struct conn *c, const struct rf_http_request *req, bool keep_alive)
{
    const size_t used = req->head_length + req->content_length;
    if (c->in.data != nullptr && used < c->in.length) {
        memmove(c->in.data, c->in.data + used, c->in.length - used);
    }
    rf_buf_truncate(&c->in, c->in.length - used);
    c->continued = false;
    if (c->in.length == 0 && c->in.capacity > KEPT_BYTES) {
        rf_buf_free(&c->in); /* a large request's room is not kept while the client idles */
    }
    c->last = now();
    return keep_alive && !c->gone;
}

/* Answers the whole requests in c->in, in order. False when the connection is to close. */
static bool answer_buffered(struct server *s, struct conn *c)
{
    while (!g_stopping) {
        struct rf_http_request req;
        const enum next n = next_request(s, c, &req);
        if (n != NEXT_READY) {
            return n == NEXT_WAIT;
        }
        bool keep_alive = req.keep_alive;
        route(s, c, &req, rf_buf_str(&c->in) + req.head_length, &keep_alive);
        if (!request_done(c, &req, keep_alive)) {
            return false;
        }
    }
    return false;
}

/* Whether c's socket has room for more of what is sent to it. */
static bool writable(const struct conn *c)
{
    struct pollfd p = {.fd = c->fd, .events = POLLOUT};
    return poll(&p, 1, 0) == 1 && ((unsigned)p.revents & (unsigned)POLLOUT) != 0;
}

/* answer_buffered during another's reply: up to the first POST, or the first request whose
 * client has no room for its answer, which is held (c->held) for after it. (The reply waits
 * for no client: one that takes nothing would otherwise stop it for as long as its patience.) */
static bool answer_light(struct server *s, struct conn *c)
{
    while (!g_stopping) {
        struct rf_http_request req;
        const enum next n = next_request(s, c, &req);
        if (n != NEXT_READY) {
            return n == NEXT_WAIT;
        }
        if (rf_http_span_is(req.method, "POST") || !writable(c)) {
            c->held = true;
            return true;
        }
        route_light(s, c, &req, req.keep_alive);
        if (!request_done(c, &req, req.keep_alive)) {
            return false;
        }
    }
    return false;
}

/* ---------------------------------------------------------------- setup */

/* The model's recommended sampling (general.sampling.*), else the family's or OpenAI's defaults. */
static struct rf_sample_params sampling_defaults(const struct rf_engine *e)
{
    struct rf_sample_params p = rf_sample_defaults();
    if (e->default_min_p > 0.0f) {
        p.min_p = e->default_min_p;
    }
    double v = 0.0;
    uint64_t k = 0;
    if (rf_gguf_get_float(e->gguf, "general.sampling.temp", &v)) {
        p.temperature = (float)v;
    }
    if (rf_gguf_get_float(e->gguf, "general.sampling.top_p", &v)) {
        p.top_p = (float)v;
    }
    if (rf_gguf_get_float(e->gguf, "general.sampling.min_p", &v)) {
        p.min_p = (float)v;
    }
    if (rf_gguf_get_uint(e->gguf, "general.sampling.top_k", &k)) {
        p.top_k = (uint32_t)k;
    }
    return p;
}

/* A model's id (its alias, else its file's name without .gguf) and its file's id. */
static void model_ids(struct model *m)
{
    const char *slash = strrchr(m->o->model, '/');
    (void)snprintf(m->file_id, sizeof m->file_id, "%s", slash != nullptr ? slash + 1 : m->o->model);
    const size_t n = strlen(m->file_id);
    if (n > 5 && strcmp(m->file_id + n - 5, ".gguf") == 0) {
        m->file_id[n - 5] = '\0';
    }
    (void)snprintf(m->id, sizeof m->id, "%s", m->o->alias != nullptr ? m->o->alias : m->file_id);
}

/* What the server keeps for a loaded model, and its engine, let go. */
static void unload_model(struct model *m)
{
    clear_req_images(m);
    free(m->req_images);
    m->req_images = nullptr;
    m->cap_req_images = 0;
    for (size_t i = 0; i < EMBD_CACHE_SLOTS; i++) {
        rf_vision_image_free(&m->embd_cache[i].img);
        m->embd_cache[i].used = false;
    }
    for (size_t i = 0; i < VIDEO_CACHE_SLOTS; i++) {
        free(m->video_cache[i].pair_timestamps);
        m->video_cache[i] = (struct video_entry){0};
    }
    if (m->caches != nullptr) {
        for (uint32_t i = 0; i < m->e.sequences; i++) {
            free(m->caches[i].images);
        }
    }
    free(m->cache_tokens);
    free(m->caches);
    free(m->seq);
    free(m->logits);
    rf_vocab_index_free(&m->vocab_index);
    if (m->loaded || m->e.model != nullptr) {
        rf_engine_close(&m->e);
    }
    m->cache_tokens = nullptr;
    m->caches = nullptr;
    m->seq = nullptr;
    m->logits = nullptr;
    m->loaded = false;
}

/* The engine of m, opened. False with the reason in error. */
static bool open_engine(const struct server *s, struct model *m, char *error, size_t error_size)
{
    const struct rf_engine_options eo = {.model = m->o->model,
                                         .draft = m->o->draft,
                                         .mmproj = m->o->mmproj,
                                         .image_max_tokens = m->o->image_max_tokens,
                                         .context = m->o->context,
                                         .n_draft = m->o->n_draft,
                                         .p_min = m->o->p_min,
                                         .sequences = m->o->slots + 1};
    return rf_engine_open(s->o->families, &eo, &m->e, error, error_size);
}

/* The loaded model other than m used longest ago, or null. */
static struct model *longest_unused(struct server *s, const struct model *m)
{
    struct model *oldest = nullptr;
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *k = &s->models[i];
        if (k != m && k->loaded && (oldest == nullptr || k->used < oldest->used)) {
            oldest = k;
        }
    }
    return oldest;
}

/*
 * Loads m: its engine, unloading the others used longest ago one at a time while it cannot be
 * opened (memory, most likely), then the server's buffers for it. False, logged, if it cannot.
 */
static bool load_model(struct server *s, struct model *m)
{
    const double start = now();
    char error[256] = "";
    bool opened = open_engine(s, m, error, sizeof error);
    for (struct model *k = longest_unused(s, m); !opened && k != nullptr;
         k = longest_unused(s, m)) {
        say("rifosh: %s unloaded to make room for %s (%s)", k->id, m->id, error);
        unload_model(k);
        opened = open_engine(s, m, error, sizeof error);
    }
    if (!opened) {
        say("rifosh: %s: %s", m->o->model, error);
        return false;
    }
    const uint32_t context = m->o->context;
    m->caches = calloc(m->e.sequences, sizeof *m->caches);
    m->cache_tokens = malloc((size_t)m->e.sequences * context * sizeof *m->cache_tokens);
    m->seq = malloc((size_t)context * sizeof *m->seq);
    /* a token's, or a round of drafts' rows */
    const size_t rows = m->e.sample_rows > 0 ? m->e.sample_rows : 1;
    m->logits = malloc(rows * m->e.vocab * sizeof *m->logits);
    if (m->caches == nullptr || m->cache_tokens == nullptr || m->seq == nullptr ||
        m->logits == nullptr || !rf_vocab_index_init(&m->vocab_index, &m->e.tokenizer)) {
        say("rifosh: %s: out of memory", m->id);
        unload_model(m);
        return false;
    }
    for (uint32_t i = 0; i < m->e.sequences; i++) {
        m->caches[i] = (struct cache){.tokens = m->cache_tokens + (size_t)i * context};
    }
    m->n_slots = m->e.snapshots && m->e.sequences > m->o->slots ? m->o->slots : m->e.sequences;
    m->base_slot = m->e.snapshots && m->e.sequences > m->n_slots ? m->n_slots : UINT32_MAX;
    m->defaults = sampling_defaults(&m->e);
    m->caps = (struct rf_engine_caps){
        .reasoning = m->e.reasoning,
        .video_template = m->e.video ? m->e.video_template : RF_VIDEO_NONE,
    };
    m->loaded = true;
    const char *vision_tag = "";
    if (m->e.video) {
        vision_tag = ", vision+video on";
    } else if (m->e.vision) {
        vision_tag = ", vision on";
    }
    say("rifosh: %s loaded in %.1f s: %u cache slot%s of %u tokens%s%s", m->id, now() - start,
        m->n_slots, m->n_slots == 1 ? "" : "s", context, m->e.drafter ? ", drafter on" : "",
        vision_tag);
    return true;
}

/* Whether a file can be opened for reading. */
static bool can_read(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f != nullptr) {
        (void)fclose(f);
    }
    return f != nullptr;
}

/* First configured file for a model that cannot be opened for reading, or null. */
static const char *missing_model_file(const struct rf_serve_model *o)
{
    if (!can_read(o->model)) {
        return o->model;
    }
    if (o->draft != nullptr && strcmp(o->draft, "lookup") != 0 && !can_read(o->draft)) {
        return o->draft;
    }
    if (o->mmproj != nullptr && !can_read(o->mmproj)) {
        return o->mmproj;
    }
    return nullptr;
}

/*
 * The models, each with its id, the first loaded. False, logged, if two have one id, a file of
 * one that is not loaded yet cannot be read, or the first cannot be loaded.
 */
static bool start(struct server *s)
{
    g_quiet = s->o->quiet;
    g_cors = s->o->cors;
    s->max_body = s->o->max_body > 0 ? s->o->max_body : MAX_BODY;
    const char *idle = getenv("RIFOSH_IDLE_SECONDS");
    s->idle_seconds = TIMEOUT_SECONDS;
    if (idle != nullptr && strtod(idle, nullptr) > 0.0) {
        s->idle_seconds = strtod(idle, nullptr);
        say("RIFOSH_IDLE_SECONDS: a connection idles %.1f s at most", s->idle_seconds);
    }
    s->models = calloc(s->o->n_models > 0 ? s->o->n_models : 1, sizeof *s->models);
    if (s->models == nullptr || s->o->n_models == 0) {
        say("rifosh: %s", s->models == nullptr ? "out of memory" : "no model to serve");
        return false;
    }
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *m = &s->models[i];
        m->o = &s->o->models[i];
        model_ids(m);
        for (size_t j = 0; j < i; j++) {
            if (strcmp(s->models[j].id, m->id) == 0) {
                say("rifosh: two models are %s: give one an alias", m->id);
                return false;
            }
        }
        const char *missing = missing_model_file(m->o);
        if (i > 0 && missing != nullptr) {
            say("rifosh: %s: cannot read %s", m->id, missing);
            return false;
        }
        if (missing == nullptr) {
            m->caps = rf_engine_probe_caps(s->o->families, m->o->model);
        }
    }
    s->m = &s->models[0];
    s->m->used = ++s->clock;
    return load_model(s, s->m);
}

static void stop(struct server *s)
{
    for (size_t i = 0; s->models != nullptr && i < s->o->n_models; i++) {
        unload_model(&s->models[i]);
    }
    free(s->models);
    s->models = nullptr;
}

static int listen_on(const struct rf_serve_options *o)
{
    /* not blocking: a connection poll announced can be gone again by the time of accept */
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (fd < 0) {
        return -1;
    }
    const int yes = 1;
    struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons(o->port)};
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes) != 0 ||
        inet_pton(AF_INET, o->host, &addr.sin_addr) != 1 ||
        bind(fd, (const struct sockaddr *)(const void *)&addr, sizeof addr) != 0 ||
        listen(fd, 64) != 0) {
        (void)close(fd);
        return -1;
    }
    return fd;
}

static void on_signals(void)
{
    struct sigaction sa = {0};
    sa.sa_handler = on_signal; /* no SA_RESTART: accept and recv return EINTR */
    (void)sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGINT, &sa, nullptr);
    (void)sigaction(SIGTERM, &sa, nullptr);
}

/* A new connection into a free slot; with none free, the longest idle one makes room. */
static void admit(const struct server *s, struct conn *conns, int listener)
{
    const int fd = accept(listener, nullptr, nullptr);
    if (fd < 0) {
        return; /* a signal, or a connection that went away before it was taken */
    }
    /* a free slot, or the one idle longest; never the one whose reply is generating */
    size_t slot = &conns[0] == s->busy ? 1 : 0;
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (&conns[i] == s->busy) {
            continue;
        }
        if (conns[i].fd < 0) {
            slot = i;
            break;
        }
        if (conns[i].last < conns[slot].last) {
            slot = i;
        }
    }
    if (conns[slot].fd >= 0) {
        drop(&conns[slot]);
    }
    conns[slot] = (struct conn){.fd = fd, .last = now(), .patience = s->idle_seconds};
}

/*
 * A connection's turn after a poll at `polled`: what it sent is taken and answered. False when
 * it is to be dropped: it closed, a request ended it, or it has idled too long (or sent a
 * request that never finished arriving). Idle as of the poll, not of when its turn comes:
 * answering one before it can take minutes, and a request it sent meanwhile is in its socket,
 * unseen by that poll.
 */
static bool attend(struct server *s, struct conn *c, bool readable, double polled)
{
    if (readable || c->held) {
        c->held = false;
        return (!readable || take_in(c)) && answer_buffered(s, c);
    }
    return polled - c->last <= s->idle_seconds;
}

/*
 * Whether the client of the reply being generated has left: its end is closed (a read would
 * give nothing) or its socket failed. A reply not streamed writes nothing until its end, so
 * this is the only way to know before it. A client that closes only its own side after its
 * request looks the same; cpp-httplib, under llama.cpp's server, takes it so too.
 */
static bool client_left(const struct conn *c)
{
    struct pollfd p = {.fd = c->fd, .events = POLLIN};
    if (poll(&p, 1, 0) <= 0) {
        return false;
    }
    if (((unsigned)p.revents & (unsigned)(POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return true;
    }
    char byte = 0;
    const ssize_t n = recv(c->fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

/* During a reply: what the other connections sent, answered up to their first POST, and new
 * connections taken. Nothing waits. */
static void serve_others(struct server *s)
{
    if (s->conns == nullptr) {
        return;
    }
    struct pollfd fds[MAX_CONNECTIONS + 1];
    size_t index[MAX_CONNECTIONS + 1];
    nfds_t n = 0;
    fds[n++] = (struct pollfd){.fd = s->listener, .events = POLLIN};
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        const struct conn *c = &s->conns[i];
        if (c->fd >= 0 && c != s->busy && !c->held) {
            index[n] = i;
            fds[n++] = (struct pollfd){.fd = c->fd, .events = POLLIN};
        }
    }
    if (poll(fds, n, 0) <= 0) {
        return;
    }
    for (nfds_t k = 1; k < n; k++) {
        struct conn *c = &s->conns[index[k]];
        c->patience = 0.0; /* an answer that does not fit at once drops it (answer_light) */
        const bool keep = fds[k].revents == 0 || (take_in(c) && answer_light(s, c));
        c->patience = s->idle_seconds;
        if (!keep) {
            drop(c);
        }
    }
    if (fds[0].revents != 0) {
        admit(s, s->conns, s->listener);
    }
}

/* Between two tokens of a reply, every between_seconds at most: whether its client left, and the
 * others' requests that need no model. False when the client has left. */
static bool between_tokens(struct server *s)
{
    struct conn *c = s->busy;
    const double t = now();
    if (t - s->checked >= between_seconds) {
        s->checked = t;
        if (c != nullptr && !c->gone && client_left(c)) {
            c->gone = true;
        }
        serve_others(s);
    }
    return c == nullptr || !c->gone;
}

/* One round: waits up to a second for something to do (no wait if a request is held), then
 * does it. */
static void serve_round(struct server *s, struct conn *conns, int listener)
{
    struct pollfd fds[MAX_CONNECTIONS + 1];
    size_t index[MAX_CONNECTIONS + 1];
    nfds_t n = 0;
    bool held = false;
    fds[n++] = (struct pollfd){.fd = listener, .events = POLLIN};
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (conns[i].fd >= 0) {
            index[n] = i;
            fds[n++] = (struct pollfd){.fd = conns[i].fd, .events = POLLIN};
            held = held || conns[i].held;
        }
    }
    if (poll(fds, n, held ? 0 : 1000) < 0) {
        return; /* EINTR at a signal */
    }
    const double polled = now();
    for (nfds_t k = 1; k < n; k++) {
        struct conn *c = &conns[index[k]];
        if (!attend(s, c, fds[k].revents != 0, polled)) {
            drop(c);
        }
    }
    if (fds[0].revents != 0) {
        admit(s, conns, listener);
    }
}

int rf_serve(const struct rf_serve_options *o)
{
    struct server s = {.o = o, .listener = -1};
    const double began = now();
    if (!start(&s)) {
        stop(&s);
        return EXIT_FAILURE;
    }
    const int fd = listen_on(o);
    if (fd < 0) {
        say("rifosh: cannot listen on %s:%u: %s", o->host, o->port, strerror(errno));
        stop(&s);
        return EXIT_FAILURE;
    }
    on_signals();
    say("rifosh: ready in %.1f s on http://%s:%u", now() - began, o->host, o->port);
    for (size_t i = 1; i < o->n_models; i++) {
        say("rifosh: %s loads at its first request", s.models[i].id);
    }
    struct conn conns[MAX_CONNECTIONS];
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        conns[i] = (struct conn){.fd = -1};
    }
    s.conns = conns;
    s.listener = fd;
    while (!g_stopping) {
        serve_round(&s, conns, fd);
    }
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (conns[i].fd >= 0) {
            drop(&conns[i]);
        }
    }
    say("rifosh: stopping");
    (void)close(fd);
    stop(&s);
    return EXIT_SUCCESS;
}

bool rf_serve_connection(const struct rf_serve_options *o, int fd)
{
    struct server s = {.o = o, .listener = -1};
    const bool started = start(&s);
    struct conn c = {.fd = fd, .last = now(), .patience = s.idle_seconds};
    for (bool keep = started; keep && !g_stopping;) {
        struct pollfd in = {.fd = fd, .events = POLLIN};
        const bool polled = poll(&in, 1, 1000) >= 0; /* (not at a signal) */
        keep = !polled || attend(&s, &c, in.revents != 0, now());
    }
    drop(&c);
    stop(&s);
    return started;
}

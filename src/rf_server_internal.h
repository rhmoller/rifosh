#ifndef RF_SERVER_INTERNAL_H
#define RF_SERVER_INTERNAL_H

/*
 * Shared types and cross-TU helpers for the HTTP server (rf_server.c, rf_server_cache.c,
 * rf_server_media.c, rf_server_endpoints.c). Not part of the public API: include rf_server.h.
 */

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_http.h"
#include "rf_json.h"
#include "rf_sample.h"
#include "rf_server.h"
#include "rf_sha256.h"
#include "rf_spec.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

enum {
    MAX_BODY = 32 * 1024 * 1024,
    MAX_STOP = 16,
    MAX_CONNECTIONS = 64,
    MAX_ACTIVE_REQS = RF_SPEC_BATCH_MAX,
    MAX_REQUEST_IMAGES = 64,
    MAX_VISION_SPANS = 512,
    EMBD_CACHE_SLOTS = 16,
    VIDEO_CACHE_SLOTS = 8,
    KEPT_BYTES = 1024 * 1024, /* of a connection's read buffer, between requests */
    OUT_HIGH_WATER = 256 * 1024,
    PREFILL_STEP = 2048, /* prompt tokens a pass, so long prefills stay responsive */
    INTERLEAVE_PREFILL_STEP = 512,
    TIMEOUT_SECONDS = 120
};

/* One image placed inside a prompt or cache slot: its span and content hash. */
struct image_span {
    uint32_t start;
    uint32_t count;
    uint8_t sha256[RF_SHA256_BYTES];
};

/* Cached vision encoder output keyed by raw image file SHA-256. */
struct embd_entry {
    bool used;
    uint32_t pin_count; /* referenced by active requests: do not evict while > 0 */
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
    uint32_t disk_saved_n; /* token length already persisted/restored on disk */
    struct image_span *images;
    size_t n_images;
    size_t cap_images;
    uint64_t used; /* 0: never */
    bool pinned;   /* owned by an active concurrent request: do not reuse or evict */
};

struct conn;
struct active_req;

enum server_state {
    SRV_STATE_IDLE = 0,
    SRV_STATE_LOADING,
    SRV_STATE_ENCODING,
    SRV_STATE_PREFILLING,
    SRV_STATE_GENERATING,
};

/* Cached sysfs paths and CPU delta state for /v1/metrics (rf_server_metrics.c). */
struct server_hw_cache {
    bool probed;
    char gpu_card_dir[128];
    char gpu_hwmon_dir[160];
    char cpu_temp_path[160];
    char nvme_temp_path[160];
    bool has_cpu_prev;
    uint64_t prev_cpu_total;
    uint64_t prev_cpu_idle;
    double prev_cpu_time;
    double last_cpu_pct;
    bool has_cpu_pct;
    double cpu_freq_checked;
    double last_cpu_freq_mhz;
    bool has_cpu_freq;
    double nvme_checked;
    int64_t last_nvme_temp;
    bool has_nvme_temp;
    bool bg_running;
    bool bg_stop;
    pthread_t bg_thread;
    pthread_mutex_t bg_mu;
    pthread_cond_t bg_cv;
    double kv_checked;
    uint32_t kv_files;
    uint64_t kv_bytes;
};

/* Live state of the currently executing request or model load for /v1/metrics. */
struct server_activity {
    enum server_state state;
    char model[128];
    char endpoint[96];
    int32_t slot; /* -1 when none */
    double started;
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    uint32_t prefill_done;
    uint32_t prefill_total;
    double prefill_seconds;
    uint32_t encode_done;
    uint32_t encode_total;
    uint32_t generated_tokens;
    double decode_started;
    uint32_t spec_rounds;
    uint32_t spec_accepted;
    bool drafted;
};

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
    struct rf_sparse_logits *sparse_logits; /* parallel sparse survivor rows [logits_rows] */
    size_t logits_rows;
    struct embd_entry embd_cache[EMBD_CACHE_SLOTS];
    uint64_t embd_clock;
    struct video_entry video_cache[VIDEO_CACHE_SLOTS];
    uint64_t video_clock;
    struct req_image *req_images;
    size_t n_req_images;
    size_t cap_req_images;
    struct rf_sample_params defaults;
    struct rf_engine_caps caps;           /* probed at startup or from e */
    uint8_t fingerprint[RF_SHA256_BYTES]; /* NVMe KV cache identity for loaded model+draft */
    uint64_t used;                        /* the server's clock when a request last chose it */
    bool loaded;
    char id[128];
    char file_id[128]; /* the file's name without .gguf, which names it too */
};

struct rf_kvcache_blob;

/* Background NVMe KV writer thread state (rf_server_cache.c). */
struct server_kv_writer {
    bool running;
    bool stop;
    bool writing;
    uint32_t writing_tokens;
    uint8_t writing_fp[RF_SHA256_BYTES];
    struct rf_kvcache_blob *pending;
    uint32_t pending_slot;
    uint32_t pending_tokens;
    bool pending_ckpt;
    uint8_t pending_fp[RF_SHA256_BYTES];
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
};

struct server {
    const struct rf_serve_options *o;
    struct model *models;        /* o->n_models */
    struct model *m;             /* the current request's */
    struct cache *cache;         /* the current request's: the engine's current sequence */
    size_t max_body;             /* max request body in bytes */
    uint32_t kvcache_min_tokens; /* minimum sequence length eligible for disk KV save */
    uint64_t clock;              /* requests that chose a cache or a model */
    uint64_t requests;
    double started_at;
    uint64_t prompt_tokens_total;
    uint64_t cached_tokens_total;
    uint64_t generated_tokens_total;
    struct server_activity act;
    struct server_hw_cache hw;
    struct server_kv_writer kv_writer;
    /* How long a connection may idle, and a client take nothing of a response:
     * TIMEOUT_SECONDS, or for the server's tests RIFOSH_IDLE_SECONDS. */
    double idle_seconds;
    /* rf_serve's connections (MAX_CONNECTIONS) and listening socket, for what is answered
     * between the tokens of a reply (rf_srv_between_tokens); null and -1 for
     * rf_serve_connection's */
    struct conn *conns;
    int listener;
    struct conn *busy; /* the connection whose POST is being answered, or null */
    double checked;    /* when rf_srv_between_tokens last looked */
    struct active_req *active[MAX_ACTIVE_REQS];
    uint32_t n_active;
    uint32_t prefill_rr;
    bool prefer_prefill;
};

/* A connection, with what has been read from it but not yet handled. */
struct conn {
    struct server *s;
    double last; /* when it last sent something */
    /* seconds it may take nothing of a response before it is dropped; 0 while the server
     * answers it between the tokens of another's reply, which waits for no client */
    double patience;
    size_t failures; /* rf_buf_failures() baseline for c's request (excluding other conns' GETs) */
    struct rf_buf in;
    struct rf_buf out;         /* queued output bytes when non-blocking send hits EAGAIN */
    size_t out_sent;           /* bytes of out already written */
    double out_stalled;        /* when out first stalled on EAGAIN */
    bool close_after_out;      /* drop connection once out drains */
    struct active_req *active; /* active concurrent inference request on this conn, or null */
    int fd;                    /* -1: a free slot */
    bool gone; /* a write failed, or between tokens its end read as closed: it left */
    /* a request is in `in` whole, read during another's reply, to answer after it: a POST, or
     * any request once the client has left no room for its answer */
    bool held;
    bool continued;          /* the request in `in` asked for a 100 Continue (Expect), and has it */
    bool metrics_stream;     /* GET /v1/metrics/stream SSE subscriber */
    double metrics_interval; /* push interval in seconds (0.1 .. 10.0) */
    double metrics_next;     /* next push deadline (rf_srv_now()) */
    char what[96];           /* the request being answered, "POST /v1/completions", for the log */
};

struct params {
    struct rf_sample_params sample;
    uint64_t seed;
    uint32_t max_tokens; /* 0: up to the context */
    bool stream;
    bool usage_in_stream;
    const char *stop[MAX_STOP];
    size_t n_stop;
};

struct generation;

/* Called with each generated token; false to stop. */
typedef bool (*token_fn)(void *ctx, int32_t token);
/* Called when an active request finishes (or fails/cancels) to send final response and free ctx. */
typedef void (*finish_fn)(void *ctx, const struct generation *g, bool ok, bool keep_alive);

struct generation {
    struct server *s;
    struct model *m;
    struct conn *c; /* null when none */
    int32_t *seq;   /* prompt + generated tokens (owned by active_req or m->seq) */
    struct req_image *req_images;
    size_t n_req_images;
    uint32_t slot; /* KV cache slot index, UINT32_MAX when unassigned */
    bool stream;   /* send SSE prefill progress comments between prefill chunks */
    bool chat;     /* chat completion: head/reply come from the template, not a raw scan */
    uint32_t n_prompt;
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
    bool drafted; /* greedy or sampled with the drafter */
    struct rf_spec_stats spec_stats;
    double prompt_seconds;
    double generate_seconds;
};

enum req_phase {
    REQ_PHASE_ENCODE = 0,
    REQ_PHASE_PREFILL,
    REQ_PHASE_DECODE,
    REQ_PHASE_DONE,
};

struct active_req {
    struct server *s;
    struct model *m;
    struct conn *c;
    struct rf_json_doc doc; /* owned parsed JSON document (keeps tools / stop strings alive) */
    bool has_doc;
    bool keep_alive;
    size_t cap_req_images;
    struct generation g;
    struct rf_spec_stepper *stepper;
    int32_t next_tok;
    uint32_t prefill_pos;
    uint32_t snap_head;
    uint32_t snap_reply;
    uint32_t img_end;
    bool head_saved;
    bool reply_saved;
    bool ok;
    bool stopped;
    double decode_started;
    enum req_phase phase;
    finish_fn on_finish;
    void *ctx;
};

struct encode_ctx {
    struct server *s;
    struct conn *c;
    bool stream;
};

/* Core transport, formatting, and event-loop helpers (rf_server.c). */
bool rf_srv_stopping(void);
double rf_srv_now(void);
[[gnu::format(printf, 2, 3)]] void rf_srv_say(const struct server *s, const char *format, ...);
bool rf_srv_send_all(struct conn *c, const char *p, size_t n);
bool rf_srv_conn_out_full(const struct conn *c);
bool rf_srv_conn_check_gone(struct conn *c);
void rf_srv_conn_finish_active(struct conn *c, bool keep_alive);
void rf_srv_send_response(struct conn *c, int status, const char *type, const struct rf_buf *body,
                          bool keep_alive);
void rf_srv_send_error(struct conn *c, int status, const char *message, bool keep_alive);
bool rf_srv_read_params(const struct server *s, const struct rf_json *req, struct params *p,
                        const char **error);
bool rf_srv_text_is(const struct rf_json *v, const char *text);
bool rf_srv_between_tokens(struct server *s);
void rf_srv_timings_json(struct rf_buf *b, const struct generation *g);
void rf_srv_usage_json(struct rf_buf *b, const struct generation *g);
void rf_srv_envelope(struct rf_buf *b, const struct server *s, const char *id, const char *object);
void rf_srv_stream_start(struct conn *c);
void rf_srv_stream_prefill(struct conn *c, uint32_t done, uint32_t total);
void rf_srv_stream_encode(struct conn *c, uint32_t done, uint32_t total);
void rf_srv_stream_event(struct conn *c, const struct rf_buf *json);
void rf_srv_stream_failed(struct conn *c, const char *message);
const char *rf_srv_finish_reason(const struct generation *g, bool tool_calls);
void rf_srv_log_generation(const char *kind, const struct generation *g, const char *finish,
                           bool ok, const struct conn *c);

/* Prefix cache, slots, and prefill helpers (rf_server_cache.c). */
const struct image_span *rf_srv_cache_image_at(const struct cache *c, uint32_t pos);
void rf_srv_kvwrite_start(struct server *s);
void rf_srv_kvwrite_stop(struct server *s);
void rf_srv_save_model_to_disk(struct server *s, struct model *m);
void rf_srv_cache_save_slot_async(struct server *s, struct model *m, uint32_t slot);
uint32_t rf_srv_cache_acquire(struct server *s, struct generation *g);
bool rf_srv_cache_prefill_range(struct generation *g, uint32_t from, uint32_t to, float *logits,
                                int32_t *argmax);
uint32_t rf_srv_cache_prefill_step_of(const struct model *m);
uint32_t rf_srv_cache_step_end(const struct generation *g, uint32_t from, uint32_t to,
                               uint32_t max_step);
void rf_srv_cache_pin_head(struct server *s, const struct generation *g, uint32_t head);
bool rf_srv_cache_pick_turn_snap(const struct rf_engine *e, uint32_t reply,
                                 enum rf_engine_snapshot *out);
void rf_srv_cache_maybe_save_checkpoint(const struct generation *g, uint32_t pos, bool stopped);
uint32_t rf_srv_cache_last_image_end(const struct generation *g, uint32_t from, uint32_t n_prompt);
bool rf_srv_cache_has_image_after(const struct generation *g, uint32_t from);
bool rf_srv_cache_release(struct generation *g, bool ok, bool stopped);

/* Continuous-batching scheduler (rf_server_sched.c). */
void rf_srv_sched_submit(struct server *s, struct active_req *req);
void rf_srv_sched_step(struct server *s);
void rf_srv_sched_cancel_all(struct server *s);
void rf_srv_sched_set_active_doc(struct active_req *req, struct rf_json_doc doc);

/* Vision/video caches, deferred encoding, and prompt tokenization (rf_server_media.c). */
void rf_srv_clear_req_images(struct model *m);
void rf_srv_free_req_images(struct model *m, struct req_image *imgs, size_t cap);
bool rf_srv_encode_deferred_images(struct generation *g, uint32_t reused, bool *stopped);
bool rf_srv_tokenize_prompt(struct server *s, const char *text, size_t n,
                            const struct rf_span *plain, size_t n_plain, const size_t *cuts,
                            uint32_t *marks, uint32_t *count, char *error, size_t error_size,
                            int *status);
bool rf_srv_prepare_chat_multimodal(struct server *s, struct conn *c, const struct params *p,
                                    const struct rf_chat_prompt *prompt, uint32_t *marks,
                                    uint32_t *n_prompt, bool *stream_started, bool *cancelled,
                                    char *message, size_t message_size, int *status);

/* Metrics & hardware telemetry (rf_server_metrics.c). */
void rf_srv_metrics_start(struct server *s);
void rf_srv_metrics_stop(struct server *s);
void rf_srv_metrics_json(struct server *s, struct rf_buf *out);
double rf_srv_metrics_interval(struct rf_http_span query);

/* POST endpoints (rf_server_endpoints.c, rf_server_anthropic.c). Take ownership of *doc when
 * returning true (admitted asynchronously); caller frees *doc when returning false. */
bool rf_srv_build_chat_constraint(struct server *s, const struct rf_json *req,
                                  const struct rf_chat_prompt *prompt, struct rf_constraint **out,
                                  char *message, size_t message_size);
bool rf_srv_handle_chat(struct server *s, struct conn *c, struct rf_json_doc *doc,
                        bool *keep_alive);
bool rf_srv_handle_completion(struct server *s, struct conn *c, struct rf_json_doc *doc,
                              bool *keep_alive);
bool rf_srv_handle_messages(struct server *s, struct conn *c, struct rf_json_doc *doc,
                            bool *keep_alive);

#endif

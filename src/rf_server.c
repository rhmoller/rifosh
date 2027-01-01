/*
 * HTTP transport, routing, model lifecycle, and event loop (rf_server.h).
 * Prefix caching and generation live in rf_server_cache.c; vision/video caches and
 * multimodal prompt assembly in rf_server_media.c; POST endpoints in rf_server_endpoints.c.
 */
#include "rf_server.h"
#include "rf_server_internal.h"

#include "rf_buf.h"
#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_gguf.h"
#include "rf_http.h"
#include "rf_json.h"
#include "rf_kvcache.h"
#include "rf_sample.h"
#include "rf_video.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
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

static volatile sig_atomic_t g_stopping = 0;

static void on_signal(int sig)
{
    (void)sig;
    g_stopping = 1;
}

bool rf_srv_stopping(void)
{
    return g_stopping != 0;
}

double rf_srv_now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A single sanitized line on stderr, after the local time: "2026-12-05 14:03:22.123 ".
 * Control bytes (< 0x20 or 0x7F) are flattened to spaces so client strings cannot inject lines
 * or terminal escapes into the log. */
void rf_srv_say(const struct server *s, const char *format, ...)
{
    if (s != nullptr && s->o != nullptr && s->o->quiet) {
        return;
    }
    struct timespec t;
    struct tm local;
    char stamp[32] = "";
    (void)clock_gettime(CLOCK_REALTIME, &t); // NOLINT(misc-include-cleaner)
    if (localtime_r(&t.tv_sec, &local) != nullptr) {
        (void)strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &local);
    }
    char msg[1024];
    va_list args;
    va_start(args, format);
    const int n = vsnprintf(msg, sizeof msg, format, args);
    va_end(args);
    if (n < 0) {
        return;
    }
    const size_t len = (size_t)n < sizeof msg ? (size_t)n : sizeof msg - 1;
    for (size_t i = 0; i < len; i++) {
        const unsigned char ch = (unsigned char)msg[i];
        if (ch < 0x20u || ch == 0x7Fu) {
            msg[i] = ' ';
        }
    }
    (void)fprintf(stderr, "%s.%03ld %.*s\n", stamp, t.tv_nsec / 1000000, (int)len, msg);
}

static const char *cors_of(const struct conn *c)
{
    return c != nullptr && c->s != nullptr && c->s->o != nullptr ? c->s->o->cors : nullptr;
}

static const double between_seconds = 0.05; /* rf_srv_between_tokens looks this often, at most */

static void serve_others(struct server *s);

/* Non-reentrant socket writer (never calls serve_others): used by light responses and error
 * paths that may execute inside serve_others(). */
static bool send_bytes(struct conn *c, const char *p, size_t n)
{
    double waiting_since = -1.0;
    while (n > 0 && !c->gone) {
        const ssize_t k = send(c->fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (k > 0) {
            p += k;
            n -= (size_t)k;
            waiting_since = -1.0;
        } else if (k < 0 && errno == EAGAIN) {
            const double now = rf_srv_now();
            if (waiting_since < 0.0) {
                waiting_since = now;
            }
            if (g_stopping || c->patience <= 0.0 || now - waiting_since > c->patience) {
                c->gone = true;
            } else {
                struct pollfd room = {.fd = c->fd, .events = POLLOUT};
                (void)poll(&room, 1, 100);
            }
        } else if (k >= 0 || errno != EINTR) {
            c->gone = true;
        }
    }
    return !c->gone;
}

/*
 * Sends all of it. In multi-connection server mode (s->conns != null), writes non-blockingly
 * and queues any EAGAIN remainder into c->out to be drained by POLLOUT in the main event loop
 * so a slow client never stalls concurrent requests. In single-connection mode (fuzz_serve),
 * blocks with poll(POLLOUT) up to c->patience.
 */
bool rf_srv_send_all(struct conn *c, const char *p, size_t n)
{
    if (c->gone || n == 0) {
        return !c->gone;
    }
    if (c->s != nullptr && c->s->conns != nullptr) {
        if (c->out.length == c->out_sent) {
            while (n > 0) {
                const ssize_t k = send(c->fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
                if (k > 0) {
                    p += k;
                    n -= (size_t)k;
                    c->last = rf_srv_now();
                } else if (k < 0 && errno == EAGAIN) {
                    break;
                } else if (k >= 0 || errno != EINTR) {
                    c->gone = true;
                    return false;
                }
            }
        }
        if (n > 0) {
            rf_buf_append(&c->out, p, n);
            if (c->out.failed) {
                c->gone = true;
                return false;
            }
            if (c->out_stalled <= 0.0) {
                c->out_stalled = rf_srv_now();
            }
        }
        return true;
    }
    return send_bytes(c, p, n);
}

static bool rf_srv_conn_flush_out(struct conn *c)
{
    while (c->out_sent < c->out.length && !c->gone) {
        const ssize_t k = send(c->fd, rf_buf_str(&c->out) + c->out_sent,
                               c->out.length - c->out_sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (k > 0) {
            c->out_sent += (size_t)k;
            const double now = rf_srv_now();
            c->out_stalled = now;
            c->last = now;
        } else if (k < 0 && errno == EAGAIN) {
            const double now = rf_srv_now();
            if (c->out_stalled <= 0.0) {
                c->out_stalled = now;
            }
            if (g_stopping || c->patience <= 0.0 || now - c->out_stalled > c->patience) {
                c->gone = true;
            }
            break;
        } else if (k >= 0 || errno != EINTR) {
            c->gone = true;
            break;
        }
    }
    if (c->out_sent >= c->out.length) {
        rf_buf_truncate(&c->out, 0);
        c->out_sent = 0;
        c->out_stalled = 0.0;
        if (c->out.capacity > KEPT_BYTES) {
            rf_buf_free(&c->out);
        }
    }
    return !c->gone;
}

bool rf_srv_conn_out_full(const struct conn *c)
{
    return c->out.length > c->out_sent && (c->out.length - c->out_sent) >= OUT_HIGH_WATER;
}

static bool client_left(const struct conn *c);

bool rf_srv_conn_check_gone(struct conn *c)
{
    if (c->gone) {
        return true;
    }
    if (c->out.length > c->out_sent && !rf_srv_conn_flush_out(c)) {
        return true;
    }
    if (c->s == nullptr || c->s->conns == nullptr) {
        return false;
    }
    return client_left(c);
}

void rf_srv_conn_finish_active(struct conn *c, bool keep_alive)
{
    c->last = rf_srv_now();
    if (!keep_alive || c->gone) {
        c->close_after_out = true;
    } else if (c->in.length > 0) {
        c->held = true;
    }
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
    rf_srv_say(c->s, "error 500%s%s: out of memory", c->what[0] != '\0' ? " " : "", c->what);
    char head[160];
    const int n = streaming ? snprintf(head, sizeof head, "data: ")
                            : snprintf(head, sizeof head,
                                       "HTTP/1.1 500 Internal Server Error\r\n"
                                       "Content-Type: application/json\r\n"
                                       "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                                       sizeof out_of_memory - 1);
    if (n > 0 && send_bytes(c, head, (size_t)n) &&
        send_bytes(c, out_of_memory, sizeof out_of_memory - 1) && streaming) {
        (void)send_bytes(c, "\n\n", 2);
    }
    c->gone = true;
    return true;
}

static void send_response_plain(struct conn *c, int status, const char *type,
                                const struct rf_buf *body, bool keep_alive)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, status, type, body != nullptr ? body->length : 0, keep_alive,
                          cors_of(c));
    if (!cut_short(c, false)) {
        if (c->s != nullptr && c->s->conns != nullptr && c->patience > 0.0) {
            (void)rf_srv_send_all(c, rf_buf_str(&head), head.length);
            if (body != nullptr) {
                (void)rf_srv_send_all(c, rf_buf_str(body), body->length);
            }
        } else {
            (void)send_bytes(c, rf_buf_str(&head), head.length);
            if (body != nullptr) {
                (void)send_bytes(c, rf_buf_str(body), body->length);
            }
        }
    }
    rf_buf_free(&head);
}

void rf_srv_send_response(struct conn *c, int status, const char *type, const struct rf_buf *body,
                          bool keep_alive)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, status, type, body != nullptr ? body->length : 0, keep_alive,
                          cors_of(c));
    if (!cut_short(c, false)) {
        (void)rf_srv_send_all(c, rf_buf_str(&head), head.length);
        if (body != nullptr) {
            (void)rf_srv_send_all(c, rf_buf_str(body), body->length);
        }
    }
    rf_buf_free(&head);
}

/* {"error":{"message":..,"type":..,"code":status}}, logged with the request. */
static void error_json(struct rf_buf *body, const struct conn *c, int status, const char *message)
{
    rf_srv_say(c->s, "error %d%s%s: %s", status, c->what[0] != '\0' ? " " : "", c->what, message);
    rf_buf_append_str(body, "{\"error\":{\"message\":");
    rf_json_write_string(body, message, strlen(message));
    const char *type = "server_error";
    if (status == 401) {
        type = "authentication_error";
    } else if (status < 500) {
        type = "invalid_request_error";
    }
    rf_buf_printf(body, ",\"type\":\"%s\",\"code\":%d}}", type, status);
}

static void send_error_plain(struct conn *c, int status, const char *message, bool keep_alive)
{
    struct rf_buf body = {0};
    error_json(&body, c, status, message);
    send_response_plain(c, status, "application/json", &body, keep_alive);
    rf_buf_free(&body);
}

void rf_srv_send_error(struct conn *c, int status, const char *message, bool keep_alive)
{
    struct rf_buf body = {0};
    error_json(&body, c, status, message);
    rf_srv_send_response(c, status, "application/json", &body, keep_alive);
    rf_buf_free(&body);
}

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

bool rf_srv_read_params(const struct server *s, const struct rf_json *req, struct params *p,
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

static double per_second(uint32_t n, double seconds)
{
    return seconds > 0 ? (double)n / seconds : 0.0;
}

/*
 * usage, and timings: llama.cpp's names, and hipfire's prefill_tok_s and decode_tok_s (which
 * botface reads). The prefill rate is over the tokens not taken from the cache, as llama.cpp's
 * is; cache_n is those taken.
 */
void rf_srv_timings_json(struct rf_buf *b, const struct generation *g)
{
    const uint32_t fresh = g->n_prompt - g->n_reused;
    const double prefill = per_second(fresh, g->prompt_seconds);
    const double generating = per_second(g->n_generated, g->generate_seconds);
    rf_buf_printf(b,
                  "\"timings\":{\"cache_n\":%u,\"prompt_n\":%u,\"prompt_ms\":%.3f,"
                  "\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f,"
                  "\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f",
                  g->n_reused, fresh, g->prompt_seconds * 1e3, prefill, g->n_generated,
                  g->generate_seconds * 1e3, generating, prefill, generating);
    if (g->drafted && g->spec_stats.rounds > 0) {
        const double tpr =
            (double)(g->spec_stats.rounds + g->spec_stats.accepted) / (double)g->spec_stats.rounds;
        rf_buf_printf(b,
                      ",\"draft_rounds\":%u,\"draft_drafted\":%u,\"draft_accepted\":%u,"
                      "\"draft_skipped\":%u,\"tokens_per_round\":%.2f",
                      g->spec_stats.rounds, g->spec_stats.drafted, g->spec_stats.accepted,
                      g->spec_stats.skipped, tpr);
    }
    rf_buf_append_char(b, '}');
}

void rf_srv_usage_json(struct rf_buf *b, const struct generation *g)
{
    rf_buf_printf(b,
                  "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                  "\"prompt_tokens_details\":{\"cached_tokens\":%u}},",
                  g->n_prompt, g->n_generated, g->n_prompt + g->n_generated, g->n_reused);
    rf_srv_timings_json(b, g);
}

/* "id":..,"object":..,"created":..,"model":.. */
void rf_srv_envelope(struct rf_buf *b, const struct server *s, const char *id, const char *object)
{
    rf_buf_printf(b, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":", id, object,
                  (long long)time(nullptr));
    rf_json_write_string(b, s->m->id, strlen(s->m->id));
}

void rf_srv_stream_start(struct conn *c)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, 200, "text/event-stream", SIZE_MAX, false, cors_of(c));
    if (!cut_short(c, false)) {
        (void)rf_srv_send_all(c, rf_buf_str(&head), head.length);
    }
    rf_buf_free(&head);
}

void rf_srv_stream_prefill(struct conn *c, uint32_t done, uint32_t total)
{
    char line[64];
    const int n = snprintf(line, sizeof line, ": prefill %u/%u\n\n", done, total);
    if (n > 0) {
        (void)rf_srv_send_all(c, line, (size_t)n);
    }
}

void rf_srv_stream_encode(struct conn *c, uint32_t done, uint32_t total)
{
    char line[64];
    const int n = snprintf(line, sizeof line, ": encode %u/%u\n\n", done, total);
    if (n > 0) {
        (void)rf_srv_send_all(c, line, (size_t)n);
    }
}

void rf_srv_stream_event(struct conn *c, const struct rf_buf *json)
{
    struct rf_buf e = {0};
    rf_http_sse_event(&e, rf_buf_str(json), json->length);
    if (!cut_short(c, true)) {
        (void)rf_srv_send_all(c, rf_buf_str(&e), e.length);
    }
    rf_buf_free(&e);
}

/*
 * The end of a stream that failed (message: why): the error as its last event, which OpenAI
 * clients raise, and neither a finish_reason nor [DONE] after it. The reply did not finish,
 * and its status line said 200 long ago.
 */
void rf_srv_stream_failed(struct conn *c, const char *message)
{
    struct rf_buf b = {0};
    error_json(&b, c, 500, message);
    rf_srv_stream_event(c, &b);
    rf_buf_free(&b);
}

const char *rf_srv_finish_reason(const struct generation *g, bool tool_calls)
{
    if (g->length) {
        return "length";
    }
    return tool_calls ? "tool_calls" : "stop";
}

/* The log line of a chat or completion: what it took and how it ended. */
void rf_srv_log_generation(const char *kind, const struct generation *g, const char *finish,
                           bool ok, const struct conn *c)
{
    const char *end = finish;
    if (!ok) {
        end = "the forward pass failed";
    } else if (c->gone) {
        end = "the client left";
    }
    const long cache = g->slot != UINT32_MAX ? (long)g->slot : -1L;
    const double tok_s =
        g->generate_seconds > 0 ? (double)g->n_generated / g->generate_seconds : 0.0;
    if (g->drafted && g->spec_stats.rounds > 0) {
        const double tpr =
            (double)(g->spec_stats.rounds + g->spec_stats.accepted) / (double)g->spec_stats.rounds;
        rf_srv_say(
            g->s,
            "%s: cache %ld, %u prompt tokens (%u reused) in %.2f s, %u generated in %.2f s at %.1f "
            "tok/s (drafted, %.2f tok/rd), %s",
            kind, cache, g->n_prompt, g->n_reused, g->prompt_seconds, g->n_generated,
            g->generate_seconds, tok_s, tpr, end);
        return;
    }
    rf_srv_say(
        g->s,
        "%s: cache %ld, %u prompt tokens (%u reused) in %.2f s, %u generated in %.2f s at %.1f "
        "tok/s%s, %s",
        kind, cache, g->n_prompt, g->n_reused, g->prompt_seconds, g->n_generated,
        g->generate_seconds, tok_s, g->drafted ? " (drafted)" : "", end);
}

/* Whether v is the string text. */
bool rf_srv_text_is(const struct rf_json *v, const char *text)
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
    send_response_plain(c, 200, "application/json", &b, keep_alive);
    rf_buf_free(&b);
}

static bool load_model(struct server *s, struct model *m);
static void unload_model(struct server *s, struct model *m);

/* The model a request's "model" names (an id, or a file's name without .gguf; none, the
 * first), or null. */
static struct model *named_model(struct server *s, const struct rf_json *name)
{
    if (name == nullptr || name->type == RF_JSON_NULL) {
        return &s->models[0];
    }
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *m = &s->models[i];
        if (rf_srv_text_is(name, m->id) || rf_srv_text_is(name, m->file_id)) {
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
    rf_srv_send_error(c, 404, message.failed ? "no such model" : rf_buf_str(&message), keep_alive);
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
        rf_srv_send_error(c, 503, message, keep_alive);
        return false;
    }
    m->used = ++s->clock;
    s->m = m;
    return true;
}

static bool valid_tool_choice_obj(const struct rf_json *choice)
{
    if (choice->type != RF_JSON_OBJECT ||
        !rf_srv_text_is(rf_json_get(choice, "type"), "function")) {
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
    if (rf_srv_text_is(type, "text") || rf_srv_text_is(type, "json_object")) {
        return true;
    }
    if (rf_srv_text_is(type, "json_schema")) {
        const struct rf_json *js = rf_json_get(format, "json_schema");
        const struct rf_json *schema = rf_json_get(js, "schema");
        return js != nullptr && js->type == RF_JSON_OBJECT && schema != nullptr &&
               schema->type == RF_JSON_OBJECT;
    }
    return false;
}

static bool valid_reasoning_obj(const struct rf_json *r)
{
    if (r == nullptr || r->type == RF_JSON_NULL) {
        return true;
    }
    if (r->type != RF_JSON_OBJECT) {
        return false;
    }
    const struct rf_json *ex = rf_json_get(r, "exclude");
    const struct rf_json *en = rf_json_get(r, "enabled");
    const bool ex_ok = ex == nullptr || ex->type == RF_JSON_NULL || ex->type == RF_JSON_TRUE ||
                       ex->type == RF_JSON_FALSE;
    const bool en_ok = en == nullptr || en->type == RF_JSON_NULL || en->type == RF_JSON_TRUE ||
                       en->type == RF_JSON_FALSE;
    return ex_ok && en_ok;
}

/*
 * A chat's tool_choice, response_format, and OpenRouter reasoning object: what is not done is
 * refused (the error, or null), not answered otherwise. tool_choice "none" offers no tools:
 * they leave the request.
 */
static const char *chat_options(struct rf_json *req)
{
    const struct rf_json *choice = rf_json_get(req, "tool_choice");
    const struct rf_json *format = rf_json_get(req, "response_format");
    if (choice != nullptr && choice->type != RF_JSON_NULL && !rf_srv_text_is(choice, "auto") &&
        !rf_srv_text_is(choice, "none") && !rf_srv_text_is(choice, "required") &&
        !valid_tool_choice_obj(choice)) {
        return "tool_choice must be \"auto\", \"none\", \"required\", or a function object";
    }
    if (!valid_response_format(format)) {
        return "response_format must be text, json_object, or json_schema";
    }
    if (!valid_reasoning_obj(rf_json_get(req, "reasoning"))) {
        return "reasoning must be an object with optional effort, enabled, and exclude";
    }
    if (rf_srv_text_is(choice, "none")) { /* every "tools" key: the last is the one read */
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

static void send_model_state(struct conn *c, const char *id, bool loaded, bool keep_alive)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "{\"success\":true,\"model\":");
    rf_json_write_string(&b, id, strlen(id));
    rf_buf_printf(&b, ",\"loaded\":%s}", loaded ? "true" : "false");
    rf_srv_send_response(c, 200, "application/json", &b, keep_alive);
    rf_buf_free(&b);
}

static const struct rf_json *require_model_name(struct conn *c, const struct rf_json *req,
                                                bool keep_alive)
{
    const struct rf_json *name = rf_json_get(req, "model");
    if (name == nullptr || name->type != RF_JSON_STRING || name->length == 0) {
        rf_srv_send_error(c, 400, "model must be a non-empty string", keep_alive);
        return nullptr;
    }
    return name;
}

static void handle_model_load(struct server *s, struct conn *c, const struct rf_json *req,
                              bool keep_alive)
{
    const struct rf_json *name = require_model_name(c, req, keep_alive);
    if (name == nullptr) {
        return;
    }
    struct model *m = named_model(s, name);
    if (m == nullptr) {
        not_served(s, c, name, keep_alive);
        return;
    }
    s->cache = nullptr;
    if (!m->loaded && !load_model(s, m)) {
        char message[192];
        (void)snprintf(message, sizeof message, "the model %s could not be loaded", m->id);
        rf_srv_send_error(c, 503, message, keep_alive);
        return;
    }
    m->used = ++s->clock;
    send_model_state(c, m->id, true, keep_alive);
}

static void unload_all_models(struct server *s, struct conn *c, bool keep_alive)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "{\"success\":true,\"unloaded\":[");
    size_t count = 0;
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *m = &s->models[i];
        if (!m->loaded) {
            continue;
        }
        unload_model(s, m);
        rf_srv_say(s, "rifosh: %s unloaded", m->id);
        if (count++ > 0) {
            rf_buf_append_char(&b, ',');
        }
        rf_json_write_string(&b, m->id, strlen(m->id));
    }
    rf_buf_append_str(&b, "]}");
    rf_srv_send_response(c, 200, "application/json", &b, keep_alive);
    rf_buf_free(&b);
}

static void handle_model_unload(struct server *s, struct conn *c, const struct rf_json *req,
                                bool keep_alive)
{
    const struct rf_json *name = require_model_name(c, req, keep_alive);
    if (name == nullptr) {
        return;
    }
    struct model *m = named_model(s, name);
    if (m == nullptr) {
        if (rf_srv_text_is(name, "all") || rf_srv_text_is(name, "*")) {
            unload_all_models(s, c, keep_alive);
            return;
        }
        not_served(s, c, name, keep_alive);
        return;
    }
    if (m->loaded) {
        unload_model(s, m);
        rf_srv_say(s, "rifosh: %s unloaded", m->id);
    }
    send_model_state(c, m->id, false, keep_alive);
}

enum post_route {
    POST_NONE,
    POST_CHAT,
    POST_COMPLETION,
    POST_MESSAGES,
    POST_MODEL_LOAD,
    POST_MODEL_UNLOAD,
};

static enum post_route classify_post(struct rf_http_span path)
{
    if (rf_http_span_is(path, "/v1/chat/completions") ||
        rf_http_span_is(path, "/chat/completions")) {
        return POST_CHAT;
    }
    if (rf_http_span_is(path, "/v1/completions") || rf_http_span_is(path, "/completions")) {
        return POST_COMPLETION;
    }
    if (rf_http_span_is(path, "/v1/messages") || rf_http_span_is(path, "/messages")) {
        return POST_MESSAGES;
    }
    if (rf_http_span_is(path, "/v1/models/load") || rf_http_span_is(path, "/models/load")) {
        return POST_MODEL_LOAD;
    }
    if (rf_http_span_is(path, "/v1/models/unload") || rf_http_span_is(path, "/models/unload")) {
        return POST_MODEL_UNLOAD;
    }
    return POST_NONE;
}

/* Returns false if the POST cannot be admitted yet (model switch or slots full while another
 * request is active); in that case c->held is set and the request stays in c->in. Otherwise
 * handles or submits the POST and returns true. */
static bool handle_post(struct server *s, struct conn *c, const struct rf_http_request *req,
                        const char *body, bool *keep_alive)
{
    const enum post_route kind = classify_post(req->path);
    if (kind == POST_NONE) {
        rf_srv_send_error(c, 404, "no such endpoint", *keep_alive);
        return true;
    }
    if ((kind == POST_MODEL_LOAD || kind == POST_MODEL_UNLOAD) && s->n_active > 0) {
        c->held = true;
        return false;
    }
    struct rf_json_doc doc;
    char error[128] = "";
    if (!rf_json_parse(body, req->content_length, &doc, error, sizeof error)) {
        rf_srv_send_error(c, doc.out_of_memory ? 500 : 400, error, *keep_alive);
        return true;
    }
    const char *refused = nullptr;
    if (doc.root->type != RF_JSON_OBJECT) {
        refused = "the body must be a JSON object";
    } else if (kind == POST_CHAT) {
        refused = chat_options(doc.root);
    }
    if (refused != nullptr) {
        rf_srv_send_error(c, 400, refused, *keep_alive);
        rf_json_free(&doc);
        return true;
    }
    if (kind == POST_MODEL_LOAD) {
        handle_model_load(s, c, doc.root, *keep_alive);
        rf_json_free(&doc);
        return true;
    }
    if (kind == POST_MODEL_UNLOAD) {
        handle_model_unload(s, c, doc.root, *keep_alive);
        rf_json_free(&doc);
        return true;
    }
    if (s->n_active > 0) {
        const struct rf_json *name = rf_json_get(doc.root, "model");
        const struct model *want = named_model(s, name);
        if (want == nullptr) {
            not_served(s, c, name, *keep_alive);
            rf_json_free(&doc);
            return true;
        }
        const struct model *cur = s->active[0]->m;
        if (want != cur || s->n_active >= cur->n_slots || s->n_active >= MAX_ACTIVE_REQS) {
            rf_json_free(&doc);
            c->held = true;
            return false;
        }
    }
    if (!choose_model(s, c, doc.root, *keep_alive)) {
        rf_json_free(&doc);
        return true;
    }
    bool admitted = false;
    if (kind == POST_CHAT) {
        admitted = rf_srv_handle_chat(s, c, &doc, keep_alive);
    } else if (kind == POST_MESSAGES) {
        admitted = rf_srv_handle_messages(s, c, &doc, keep_alive);
    } else {
        admitted = rf_srv_handle_completion(s, c, &doc, keep_alive);
    }
    if (!admitted) {
        rf_json_free(&doc);
    }
    return true;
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
    if (origin == nullptr || (cors_of(c) != nullptr && (strcmp(cors_of(c), "*") == 0 ||
                                                        rf_http_span_is(*origin, cors_of(c))))) {
        return false;
    }
    send_error_plain(c, 403,
                     cors_of(c) == nullptr
                         ? "a web page's request (it names an Origin) is refused: see serve --cors"
                         : "a request from another origin than --cors names is refused",
                     keep_alive);
    return true;
}

/* Constant-time secret equality to prevent timing leaks on --api-key checks. */
static bool secret_matches(const char *a, size_t an, const char *b)
{
    const size_t bn = strlen(b);
    if (an != bn) {
        return false;
    }
    unsigned char diff = 0;
    for (size_t i = 0; i < bn; i++) {
        diff |= (unsigned char)((unsigned char)a[i] ^ (unsigned char)b[i]);
    }
    return diff == 0;
}

static bool has_valid_api_key(const struct server *s, const struct rf_http_request *req)
{
    const char *key = s->o != nullptr ? s->o->api_key : nullptr;
    if (key == nullptr || key[0] == '\0') {
        return true;
    }
    const struct rf_http_span *auth = rf_http_header(req, "authorization");
    if (auth != nullptr && auth->n > 7u &&
        (memcmp(auth->p, "Bearer ", 7u) == 0 || memcmp(auth->p, "bearer ", 7u) == 0) &&
        secret_matches(auth->p + 7u, auth->n - 7u, key)) {
        return true;
    }
    const struct rf_http_span *xkey = rf_http_header(req, "x-api-key");
    return xkey != nullptr && secret_matches(xkey->p, xkey->n, key);
}

static bool refused_auth(const struct server *s, struct conn *c, const struct rf_http_request *req,
                         bool keep_alive)
{
    if (has_valid_api_key(s, req)) {
        return false;
    }
    send_error_plain(c, 401, "invalid or missing API key", keep_alive);
    return true;
}

static bool build_metrics_sse(struct server *s, struct rf_buf *frame)
{
    rf_buf_append_str(frame, "event: metrics\ndata: ");
    rf_srv_metrics_json(s, frame);
    rf_buf_append_str(frame, "\n\n");
    return !frame->failed;
}

static void start_metrics_stream(struct server *s, struct conn *c,
                                 const struct rf_http_request *req, bool *keep_alive)
{
    struct rf_buf head = {0};
    struct rf_buf frame = {0};
    rf_http_response_head(&head, 200, "text/event-stream", SIZE_MAX, false, cors_of(c));
    const bool ok = build_metrics_sse(s, &frame) && !cut_short(c, false) &&
                    send_bytes(c, rf_buf_str(&head), head.length) &&
                    send_bytes(c, rf_buf_str(&frame), frame.length);
    rf_buf_free(&head);
    rf_buf_free(&frame);
    if (!ok || c->gone || s->conns == nullptr) {
        *keep_alive = false;
        return;
    }
    const double interval = rf_srv_metrics_interval(req->query);
    c->metrics_stream = true;
    c->metrics_interval = interval;
    c->metrics_next = rf_srv_now() + interval;
    *keep_alive = true;
}

/* What needs no model: everything but a POST, which may be answered during another's reply. */
static void route_light(struct server *s, struct conn *c, const struct rf_http_request *req,
                        bool *keep_alive)
{
    name_request(s, c, req);
    if (refused_origin(c, req, *keep_alive)) {
        return;
    }
    if (rf_http_span_is(req->method, "OPTIONS")) {
        send_response_plain(c, 204, nullptr, nullptr, *keep_alive);
        return;
    }
    if (rf_http_span_is(req->method, "GET") &&
        (rf_http_span_is(req->path, "/health") || rf_http_span_is(req->path, "/v1/health"))) {
        struct rf_buf b = {0};
        rf_buf_append_str(&b, "{\"status\":\"ok\"}");
        send_response_plain(c, 200, "application/json", &b, *keep_alive);
        rf_buf_free(&b);
        return;
    }
    if (rf_http_span_is(req->method, "GET") &&
        (rf_http_span_is(req->path, "/v1/metrics") || rf_http_span_is(req->path, "/metrics"))) {
        struct rf_buf b = {0};
        rf_srv_metrics_json(s, &b);
        send_response_plain(c, 200, "application/json", &b, *keep_alive);
        rf_buf_free(&b);
        return;
    }
    if (rf_http_span_is(req->method, "GET") && (rf_http_span_is(req->path, "/v1/metrics/stream") ||
                                                rf_http_span_is(req->path, "/metrics/stream"))) {
        start_metrics_stream(s, c, req, keep_alive);
        return;
    }
    if (refused_auth(s, c, req, *keep_alive)) {
        return;
    }
    if (rf_http_span_is(req->method, "GET") &&
        (rf_http_span_is(req->path, "/v1/models") || rf_http_span_is(req->path, "/models"))) {
        handle_models(s, c, *keep_alive);
    } else {
        send_error_plain(c, 404, "no such endpoint", *keep_alive);
    }
}

/* Returns true if the request was consumed (answered or admitted), false if held for later. */
static bool route(struct server *s, struct conn *c, const struct rf_http_request *req,
                  const char *body, bool *keep_alive)
{
    if (!rf_http_span_is(req->method, "POST")) {
        route_light(s, c, req, keep_alive);
        return true;
    }
    name_request(s, c, req);
    if (refused_origin(c, req, *keep_alive) || refused_auth(s, c, req, *keep_alive)) {
        return true;
    }
    s->busy = c;
    s->checked = rf_srv_now();
    const bool consumed = handle_post(s, c, req, body, keep_alive);
    if (!consumed) {
        s->requests--; /* held: will be counted again when admitted */
    }
    if (s->n_active == 0) {
        s->act = (struct server_activity){.slot = -1};
    }
    s->busy = nullptr;
    return consumed;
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
    rf_buf_free(&c->out);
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
    c->last = rf_srv_now();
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
            (void)send_bytes(c, go_on, sizeof go_on - 1);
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
        send_error_plain(c, 413, msg, false);
    } else {
        send_error_plain(c, status_of(r), "malformed request", false);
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
    c->last = rf_srv_now();
    return keep_alive && !c->gone;
}

/* Answers the whole requests in c->in, in order. False when the connection is to close. */
static bool answer_buffered(struct server *s, struct conn *c)
{
    while (!g_stopping && c->active == nullptr) {
        if (rf_srv_conn_out_full(c)) {
            c->held = true;
            return true;
        }
        struct rf_http_request req;
        const enum next n = next_request(s, c, &req);
        if (n != NEXT_READY) {
            return n == NEXT_WAIT;
        }
        bool keep_alive = req.keep_alive;
        if (!route(s, c, &req, rf_buf_str(&c->in) + req.head_length, &keep_alive)) {
            return true; /* held in c->in until a slot or model switch is free */
        }
        const bool stayed = request_done(c, &req, keep_alive || c->active != nullptr);
        if (c->active != nullptr) {
            return true; /* request now owned by scheduler */
        }
        if (!stayed) {
            if (c->out.length > c->out_sent && !c->gone) {
                c->close_after_out = true;
                return true;
            }
            return false;
        }
        if (c->metrics_stream) {
            rf_buf_truncate(&c->in, 0);
            return true;
        }
    }
    return !c->gone;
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
        bool keep_alive = req.keep_alive;
        route_light(s, c, &req, &keep_alive);
        if (!request_done(c, &req, keep_alive)) {
            return false;
        }
        if (c->metrics_stream) {
            rf_buf_truncate(&c->in, 0);
            return true;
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
    if (e->gguf != nullptr) {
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
static void unload_model(struct server *s, struct model *m)
{
    rf_srv_save_model_to_disk(s, m);
    rf_srv_clear_req_images(m);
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
    free(m->sparse_logits);
    rf_vocab_index_free(&m->vocab_index);
    if (m->loaded || m->e.model != nullptr) {
        rf_engine_close(&m->e);
    }
    m->cache_tokens = nullptr;
    m->caches = nullptr;
    m->seq = nullptr;
    m->logits = nullptr;
    m->sparse_logits = nullptr;
    m->logits_rows = 0;
    m->loaded = false;
    if (s->m == m) {
        s->m = nullptr;
        s->cache = nullptr;
    }
}

static bool serve_others_once(struct server *s, int wake_fd, int timeout_ms);

struct load_job {
    const struct rf_engine_model *const *families;
    struct rf_engine_options eo;
    struct rf_engine e;
    char error[256];
    int notify_fd;
    bool ok;
};

static void *load_worker(void *arg)
{
    struct load_job *job = arg;
    job->ok = rf_engine_open(job->families, &job->eo, &job->e, job->error, sizeof job->error);
    const char done = 'x';
    while (write(job->notify_fd, &done, 1) < 0 && errno == EINTR) {
        /* retry until wake byte is written */
    }
    return nullptr;
}

/* The engine of m, opened: synchronously at startup / single-connection mode, or on a worker
 * thread while serving so GET /health and /v1/models stay responsive during 2-15 s loads. */
static bool open_engine(struct server *s, struct model *m, char *error, size_t error_size)
{
    const struct rf_engine_options eo = {.model = m->o->model,
                                         .draft = m->o->draft,
                                         .mmproj = m->o->mmproj,
                                         .image_max_tokens = m->o->image_max_tokens,
                                         .context = m->o->context,
                                         .n_draft = m->o->n_draft,
                                         .p_min = m->o->p_min,
                                         .sequences = m->o->slots + 1};
    if (s->conns == nullptr) {
        return rf_engine_open(s->o->families, &eo, &m->e, error, error_size);
    }
    int notify[2] = {-1, -1};
    if (pipe(notify) != 0) {
        return rf_engine_open(s->o->families, &eo, &m->e, error, error_size);
    }
    struct load_job job = {.families = s->o->families, .eo = eo, .notify_fd = notify[1]};
    pthread_t th;
    if (pthread_create(&th, nullptr, load_worker, &job) != 0) {
        (void)close(notify[0]);
        (void)close(notify[1]);
        return rf_engine_open(s->o->families, &eo, &m->e, error, error_size);
    }
    while (!serve_others_once(s, notify[0], 100)) {
        /* keep answering GET /health and /v1/models until the worker finishes */
    }
    (void)pthread_join(th, nullptr);
    (void)close(notify[0]);
    (void)close(notify[1]);
    if (g_stopping) {
        if (job.ok) {
            rf_engine_close(&job.e);
        }
        (void)snprintf(error, error_size, "server is stopping");
        return false;
    }
    if (!job.ok) {
        (void)snprintf(error, error_size, "%s", job.error);
        return false;
    }
    m->e = job.e;
    return true;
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
    const double start = rf_srv_now();
    s->act = (struct server_activity){.state = SRV_STATE_LOADING, .slot = -1, .started = start};
    (void)snprintf(s->act.model, sizeof s->act.model, "%s", m->id);
    if (s->busy != nullptr) {
        (void)snprintf(s->act.endpoint, sizeof s->act.endpoint, "%s", s->busy->what);
    }
    char error[256] = "";
    bool opened = open_engine(s, m, error, sizeof error);
    for (struct model *k = longest_unused(s, m); !opened && k != nullptr;
         k = longest_unused(s, m)) {
        rf_srv_say(s, "rifosh: %s unloaded to make room for %s (%s)", k->id, m->id, error);
        unload_model(s, k);
        opened = open_engine(s, m, error, sizeof error);
    }
    s->act = (struct server_activity){.slot = -1};
    if (!opened) {
        rf_srv_say(s, "rifosh: %s: %s", m->o->model, error);
        return false;
    }
    const uint32_t context = m->o->context;
    m->caches = calloc(m->e.sequences, sizeof *m->caches);
    m->cache_tokens = malloc((size_t)m->e.sequences * context * sizeof *m->cache_tokens);
    m->seq = malloc((size_t)context * sizeof *m->seq);
    /* a token's, a round of drafts', or a continuous batch's rows */
    size_t rows = m->e.sample_rows > 0 ? m->e.sample_rows : 1;
    if (m->e.batch_max > rows) {
        rows = m->e.batch_max;
    }
    m->logits = malloc(rows * m->e.vocab * sizeof *m->logits);
    m->sparse_logits = calloc(rows, sizeof *m->sparse_logits);
    m->logits_rows = rows;
    if (m->caches == nullptr || m->cache_tokens == nullptr || m->seq == nullptr ||
        m->logits == nullptr || m->sparse_logits == nullptr ||
        !rf_vocab_index_init(&m->vocab_index, &m->e.tokenizer)) {
        rf_srv_say(s, "rifosh: %s: out of memory", m->id);
        unload_model(s, m);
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
    rf_kvcache_fingerprint(m->e.architecture, m->o->model, m->o->draft, m->e.o.llama_rounding,
                           m->e.o.tier_top, m->e.o.tier_tail, m->fingerprint);
    m->loaded = true;
    const char *vision_tag = "";
    if (m->e.video) {
        vision_tag = ", vision+video on";
    } else if (m->e.vision) {
        vision_tag = ", vision on";
    }
    rf_srv_say(s, "rifosh: %s loaded in %.1f s: %u cache slot%s of %u tokens%s%s", m->id,
               rf_srv_now() - start, m->n_slots, m->n_slots == 1 ? "" : "s", context,
               m->e.drafter ? ", drafter on" : "", vision_tag);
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
    s->started_at = rf_srv_now();
    s->act = (struct server_activity){.slot = -1};
    s->max_body = s->o->max_body > 0 ? s->o->max_body : MAX_BODY;
    s->kvcache_min_tokens = RF_KVCACHE_MIN_TOKENS_DEFAULT;
    const char *kv_min = getenv("RIFOSH_KVCACHE_MIN_TOKENS");
    if (kv_min != nullptr && strtoul(kv_min, nullptr, 10) > 0) {
        s->kvcache_min_tokens = (uint32_t)strtoul(kv_min, nullptr, 10);
    }
    if (s->o->cache_dir != nullptr) {
        const uint64_t budget =
            s->o->cache_max_bytes > 0 ? s->o->cache_max_bytes : RF_KVCACHE_DEFAULT_MAX_BYTES;
        rf_srv_say(s, "rifosh: disk KV cache at %s (budget %.1f GiB)", s->o->cache_dir,
                   (double)budget / (1024.0 * 1024.0 * 1024.0));
    }
    const char *idle = getenv("RIFOSH_IDLE_SECONDS");
    s->idle_seconds = TIMEOUT_SECONDS;
    if (idle != nullptr && strtod(idle, nullptr) > 0.0) {
        s->idle_seconds = strtod(idle, nullptr);
        rf_srv_say(s, "RIFOSH_IDLE_SECONDS: a connection idles %.1f s at most", s->idle_seconds);
    }
    s->models = calloc(s->o->n_models > 0 ? s->o->n_models : 1, sizeof *s->models);
    if (s->models == nullptr || s->o->n_models == 0) {
        rf_srv_say(s, "rifosh: %s", s->models == nullptr ? "out of memory" : "no model to serve");
        return false;
    }
    for (size_t i = 0; i < s->o->n_models; i++) {
        struct model *m = &s->models[i];
        m->o = &s->o->models[i];
        model_ids(m);
        for (size_t j = 0; j < i; j++) {
            if (strcmp(s->models[j].id, m->id) == 0) {
                rf_srv_say(s, "rifosh: two models are %s: give one an alias", m->id);
                return false;
            }
        }
        const char *missing = missing_model_file(m->o);
        if (i > 0 && missing != nullptr) {
            rf_srv_say(s, "rifosh: %s: cannot read %s", m->id, missing);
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
        unload_model(s, &s->models[i]);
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
static void admit(struct server *s, struct conn *conns, int listener)
{
    const int fd = accept(listener, nullptr, nullptr);
    if (fd < 0) {
        return; /* a signal, or a connection that went away before it was taken */
    }
    const int nodelay = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);
    /* a free slot, or the one idle longest; never one with an active reply or queued output */
    size_t slot = MAX_CONNECTIONS;
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (&conns[i] == s->busy || conns[i].active != nullptr ||
            conns[i].out.length > conns[i].out_sent) {
            continue;
        }
        if (conns[i].fd < 0) {
            slot = i;
            break;
        }
        if (slot == MAX_CONNECTIONS || conns[i].last < conns[slot].last) {
            slot = i;
        }
    }
    if (slot == MAX_CONNECTIONS) {
        (void)close(fd);
        return;
    }
    if (conns[slot].fd >= 0) {
        drop(&conns[slot]);
    }
    conns[slot] =
        (struct conn){.s = s, .fd = fd, .last = rf_srv_now(), .patience = s->idle_seconds};
}

/*
 * A connection's turn after a poll at `polled`: what it sent is taken and answered. False when
 * it is to be dropped: it closed, a request ended it, or it has idled too long (or sent a
 * request that never finished arriving). Idle as of the poll, not of when its turn comes:
 * answering one before it can take minutes, and a request it sent meanwhile is in its socket,
 * unseen by that poll.
 */
static bool attend_out(struct conn *c, bool can_write, double polled, bool *keep_out)
{
    if (c->out.length > c->out_sent) {
        if ((can_write || polled - c->out_stalled > c->patience) && !rf_srv_conn_flush_out(c)) {
            *keep_out = c->active != nullptr;
            return true;
        }
        if (c->close_after_out && c->out.length == c->out_sent && c->active == nullptr) {
            *keep_out = false;
            return true;
        }
        return false;
    }
    if (c->close_after_out && c->active == nullptr) {
        *keep_out = false;
        return true;
    }
    return false;
}

static bool attend(struct server *s, struct conn *c, bool readable, bool can_write, double polled)
{
    bool out_keep = true;
    if (attend_out(c, can_write, polled, &out_keep)) {
        return out_keep;
    }
    if (c->active != nullptr) {
        if (readable && client_left(c)) {
            c->gone = true;
        }
        return true; /* scheduler owns cleanup of active connections */
    }
    if (c->metrics_stream) {
        if (readable) {
            if (!take_in(c)) {
                return false;
            }
            rf_buf_truncate(&c->in, 0);
        }
        return !c->gone;
    }
    if (readable || c->held) {
        c->held = false;
        if (readable && !take_in(c)) {
            return false;
        }
        if (s->n_active > 0 && !writable(c)) {
            c->held = true;
            return polled - c->last <= s->idle_seconds;
        }
        return answer_buffered(s, c);
    }
    return polled - c->last <= s->idle_seconds;
}

/* Earliest poll timeout in ms needed to service active /v1/metrics/stream subscribers. */
static int next_metrics_timeout_ms(const struct server *s, int max_ms)
{
    if (s->conns == nullptr || max_ms <= 0) {
        return max_ms;
    }
    const double now = rf_srv_now();
    int best = max_ms;
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        const struct conn *c = &s->conns[i];
        if (c->fd < 0 || !c->metrics_stream) {
            continue;
        }
        const double rem = c->metrics_next - now;
        if (rem <= 0.001) {
            return 1;
        }
        const int ms = (int)(rem * 1000.0);
        if (ms < best) {
            best = ms < 1 ? 1 : ms;
        }
    }
    return best;
}

/* Pushes an SSE frame to every /v1/metrics/stream subscriber whose deadline has elapsed. */
static void push_metrics_streams(struct server *s)
{
    if (s->conns == nullptr || g_stopping) {
        return;
    }
    const double now = rf_srv_now();
    struct rf_buf frame = {0};
    bool built = false;
    const size_t before = rf_buf_failures();
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        struct conn *c = &s->conns[i];
        if (c->fd < 0 || !c->metrics_stream || now < c->metrics_next) {
            continue;
        }
        if (!built) {
            built = true;
            if (!build_metrics_sse(s, &frame)) {
                break;
            }
        }
        c->patience = (s->busy != nullptr || s->n_active > 0) ? 0.0 : 1.0;
        const bool ok = writable(c) && send_bytes(c, rf_buf_str(&frame), frame.length);
        c->patience = s->idle_seconds;
        if (!ok || c->gone) {
            drop(c);
        } else {
            c->metrics_next = now + c->metrics_interval;
            c->last = now;
        }
    }
    rf_buf_free(&frame);
    if (s->busy != nullptr) {
        s->busy->failures += rf_buf_failures() - before;
    }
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

static void service_other_conn(struct server *s, struct conn *c)
{
    if (c->metrics_stream) {
        if (!take_in(c)) {
            drop(c);
        } else {
            rf_buf_truncate(&c->in, 0);
        }
        return;
    }
    c->patience = 0.0; /* an answer that does not fit at once drops it (answer_light) */
    const bool keep = take_in(c) && answer_light(s, c);
    c->patience = s->idle_seconds;
    if (!keep) {
        drop(c);
    }
}

/* During a reply or background model load: what the other connections sent, answered up to
 * their first POST, and new connections taken. If wake_fd >= 0, also watches wake_fd with
 * timeout_ms and returns true once wake_fd is readable or hung up. */
static bool serve_others_once(struct server *s, int wake_fd, int timeout_ms)
{
    if (s->conns == nullptr) {
        return wake_fd >= 0;
    }
    struct pollfd fds[MAX_CONNECTIONS + 2];
    size_t index[MAX_CONNECTIONS + 2];
    nfds_t n = 0;
    if (wake_fd >= 0) {
        fds[n++] = (struct pollfd){.fd = wake_fd, .events = POLLIN};
    }
    const nfds_t listen_idx = n;
    fds[n++] = (struct pollfd){.fd = s->listener, .events = POLLIN};
    const nfds_t first_conn = n;
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        const struct conn *c = &s->conns[i];
        if (c->fd >= 0 && c != s->busy && c->active == nullptr && !c->held) {
            index[n] = i;
            fds[n++] = (struct pollfd){.fd = c->fd, .events = POLLIN};
        }
    }
    const int wait_ms = wake_fd >= 0 ? next_metrics_timeout_ms(s, timeout_ms) : 0;
    const int ready = poll(fds, n, wait_ms);
    if (ready > 0) {
        const size_t before = rf_buf_failures();
        for (nfds_t k = first_conn; k < n; k++) {
            if (fds[k].revents != 0) {
                service_other_conn(s, &s->conns[index[k]]);
            }
        }
        if (s->busy != nullptr) {
            s->busy->failures += rf_buf_failures() - before;
        }
        if (fds[listen_idx].revents != 0) {
            admit(s, s->conns, s->listener);
        }
    }
    push_metrics_streams(s);
    return ready > 0 && wake_fd >= 0 && fds[0].revents != 0;
}

static void serve_others(struct server *s)
{
    (void)serve_others_once(s, -1, 0);
}

/* Between two tokens of a reply, every between_seconds at most: whether its client left, and the
 * others' requests that need no model. False when the client has left. */
bool rf_srv_between_tokens(struct server *s)
{
    struct conn *c = s->busy;
    const double t = rf_srv_now();
    if (t - s->checked >= between_seconds) {
        s->checked = t;
        if (c != nullptr && !c->gone && client_left(c)) {
            c->gone = true;
        }
        serve_others(s);
    }
    return c == nullptr || !c->gone;
}

static bool has_runnable_active(const struct server *s)
{
    for (uint32_t i = 0; i < s->n_active; i++) {
        const struct active_req *r = s->active[i];
        if (r->phase != REQ_PHASE_DECODE || r->c == nullptr || !rf_srv_conn_out_full(r->c)) {
            return true;
        }
    }
    return false;
}

static short conn_poll_events(const struct conn *c, bool *any_out)
{
    unsigned ev = 0;
    if (c->out.length > c->out_sent) {
        ev |= (unsigned)POLLOUT;
        *any_out = true;
    }
    if (!c->close_after_out && !rf_srv_conn_out_full(c) && (!c->held || c->active != nullptr)) {
        ev |= (unsigned)POLLIN;
    }
    return (short)ev;
}

static void drop_finished_conns(struct conn *conns)
{
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        struct conn *c = &conns[i];
        if (c->fd >= 0 && c->active == nullptr &&
            (c->gone || (c->close_after_out && c->out.length == c->out_sent))) {
            drop(c);
        }
    }
}

/* One round: polls connections/listener (0 ms while GPU work is runnable), admits ready
 * requests up to m->n_slots, drains POLLOUT buffers, pushes metrics, and runs one GPU step. */
static void serve_round(struct server *s, struct conn *conns, int listener)
{
    struct pollfd fds[MAX_CONNECTIONS + 1];
    size_t index[MAX_CONNECTIONS + 1];
    nfds_t n = 0;
    bool held_runnable = false;
    bool any_out = false;
    fds[n++] = (struct pollfd){.fd = listener, .events = POLLIN};
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (conns[i].fd >= 0) {
            index[n] = i;
            fds[n++] =
                (struct pollfd){.fd = conns[i].fd, .events = conn_poll_events(&conns[i], &any_out)};
            if (conns[i].held && s->n_active == 0 && !rf_srv_conn_out_full(&conns[i])) {
                held_runnable = true;
            }
        }
    }
    int timeout_ms = next_metrics_timeout_ms(s, 1000);
    if (has_runnable_active(s) || held_runnable) {
        timeout_ms = 0;
    } else if (s->n_active > 0 || any_out) {
        timeout_ms = next_metrics_timeout_ms(s, 50);
    }
    if (poll(fds, n, timeout_ms) < 0) {
        return; /* EINTR at a signal */
    }
    const double polled = rf_srv_now();
    for (nfds_t k = 1; k < n; k++) {
        struct conn *c = &conns[index[k]];
        const bool readable =
            ((unsigned)fds[k].revents & (unsigned)(POLLIN | POLLHUP | POLLERR)) != 0;
        const bool can_write = ((unsigned)fds[k].revents & (unsigned)POLLOUT) != 0;
        if (!attend(s, c, readable, can_write, polled)) {
            drop(c);
        }
    }
    if (fds[0].revents != 0) {
        admit(s, conns, listener);
    }
    push_metrics_streams(s);
    if (s->n_active > 0) {
        rf_srv_sched_step(s);
    }
    drop_finished_conns(conns);
}

int rf_serve(const struct rf_serve_options *o)
{
    struct server s = {.o = o, .listener = -1};
    const double began = rf_srv_now();
    if (!start(&s)) {
        stop(&s);
        return EXIT_FAILURE;
    }
    const int fd = listen_on(o);
    if (fd < 0) {
        rf_srv_say(&s, "rifosh: cannot listen on %s:%u: %s", o->host, o->port, strerror(errno));
        stop(&s);
        return EXIT_FAILURE;
    }
    on_signals();
    rf_srv_say(&s, "rifosh: ready in %.1f s on http://%s:%u%s", rf_srv_now() - began, o->host,
               o->port, o->api_key != nullptr && o->api_key[0] != '\0' ? " (auth on)" : "");
    if (strcmp(o->host, "127.0.0.1") != 0 && (o->api_key == nullptr || o->api_key[0] == '\0')) {
        rf_srv_say(&s, "rifosh: warning: listening on %s without --api-key (unauthenticated)",
                   o->host);
    }
    for (size_t i = 1; i < o->n_models; i++) {
        rf_srv_say(&s, "rifosh: %s loads at its first request", s.models[i].id);
    }
    struct conn conns[MAX_CONNECTIONS];
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        conns[i] = (struct conn){.fd = -1};
    }
    s.conns = conns;
    s.listener = fd;
    rf_srv_metrics_start(&s);
    rf_srv_kvwrite_start(&s);
    while (!g_stopping) {
        serve_round(&s, conns, fd);
    }
    rf_srv_sched_cancel_all(&s);
    rf_srv_metrics_stop(&s);
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (conns[i].fd >= 0) {
            drop(&conns[i]);
        }
    }
    rf_srv_say(&s, "rifosh: stopping");
    (void)close(fd);
    stop(&s);
    rf_srv_kvwrite_stop(&s);
    return EXIT_SUCCESS;
}

bool rf_serve_connection(const struct rf_serve_options *o, int fd)
{
    struct server s = {.o = o, .listener = -1};
    const bool started = start(&s);
    struct conn c = {.s = &s, .fd = fd, .last = rf_srv_now(), .patience = s.idle_seconds};
    for (bool keep = started; keep && !g_stopping;) {
        struct pollfd in = {.fd = fd, .events = POLLIN};
        const bool polled = poll(&in, 1, 1000) >= 0; /* (not at a signal) */
        keep = !polled || attend(&s, &c, in.revents != 0, true, rf_srv_now());
    }
    rf_srv_sched_cancel_all(&s);
    drop(&c);
    stop(&s);
    return started;
}

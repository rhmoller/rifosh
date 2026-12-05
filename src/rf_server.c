#include "rf_server.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_draft.h"
#include "rf_forward.h"
#include "rf_gguf.h"
#include "rf_http.h"
#include "rf_json.h"
#include "rf_model.h"
#include "rf_sample.h"
#include "rf_spec.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <arpa/inet.h>
#include <errno.h>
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
#include <sys/time.h> // IWYU pragma: keep (struct timeval)
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

enum {
    MAX_BODY = 32 * 1024 * 1024,
    MAX_STOP = 16,
    MAX_CONNECTIONS = 64,
    TIMEOUT_SECONDS = 120
};

static volatile sig_atomic_t g_stopping = 0;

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

struct server {
    const struct rf_serve_options *o;
    struct rf_model *m;
    struct rf_tokenizer t;
    struct rf_chat_specials sp;
    int32_t eos;
    struct rf_forward *f;
    struct rf_draft_model *dm;
    struct rf_draft *d;
    int32_t *cached; /* the tokens the cache holds, n_cached of them */
    uint32_t n_cached;
    int32_t *seq; /* a request's prompt, then what it generates */
    float *logits;
    struct rf_sample_params defaults;
    char id[128];
    uint64_t requests;
};

/* A connection, with what has been read from it but not yet handled. */
struct conn {
    double last; /* when it last sent something */
    struct rf_buf in;
    char what[96]; /* the request being answered, "POST /v1/completions", for the log */
    int fd;        /* -1: a free slot */
    bool gone;     /* a write failed: the client left */
};

static bool send_all(struct conn *c, const char *p, size_t n)
{
    while (n > 0 && !c->gone) {
        const ssize_t k = send(c->fd, p, n, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            c->gone = true;
            break;
        }
        p += k;
        n -= (size_t)k;
    }
    return !c->gone;
}

static void send_response(struct conn *c, int status, const char *type, const struct rf_buf *body,
                          bool keep_alive)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, status, type, body != nullptr ? body->length : 0, keep_alive);
    (void)send_all(c, rf_buf_str(&head), head.length);
    if (body != nullptr) {
        (void)send_all(c, rf_buf_str(body), body->length);
    }
    rf_buf_free(&head);
}

/* {"error":{"message":..,"type":..,"code":status}} */
static void send_error(struct conn *c, int status, const char *message, bool keep_alive)
{
    say("error %d%s%s: %s", status, c->what[0] != '\0' ? " " : "", c->what, message);
    struct rf_buf body = {0};
    rf_buf_append_str(&body, "{\"error\":{\"message\":");
    rf_json_write_string(&body, message, strlen(message));
    rf_buf_printf(&body, ",\"type\":\"%s\",\"code\":%d}}",
                  status < 500 ? "invalid_request_error" : "server_error", status);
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
        if (s->length > 0) {
            p->stop[p->n_stop++] = s->text;
        }
    }
    return true;
}

/* The sampling and length parameters both endpoints take. False with a message. */
static bool read_params(const struct server *s, const struct rf_json *req, struct params *p,
                        const char **error)
{
    *p = (struct params){.sample = s->defaults, .seed = (uint64_t)time(nullptr) ^ s->requests};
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
    uint32_t n_prompt; /* s->seq holds the prompt */
    uint32_t max_tokens;
    struct rf_sampler sampler;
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

/* rf_emit_fn: records the token, passes it on, and stops at the limits. */
static bool emit(void *ctx, int32_t token)
{
    struct generation *g = ctx;
    struct server *s = g->s;
    s->seq[g->n_prompt + g->n_generated++] = token;
    if (g_stopping) {
        return false;
    }
    const bool more = g->on_token(g->ctx, token);
    if (more &&
        (g->n_generated == g->max_tokens || g->n_prompt + g->n_generated >= s->o->context)) {
        g->length = true;
        return false;
    }
    return more;
}

/* The cache holds a prefix of the prompt (shorter than it): keep it. Otherwise start over. */
static uint32_t reuse_or_reset(struct server *s, uint32_t n_prompt, bool drafting)
{
    uint32_t same = 0;
    while (same < s->n_cached && same < n_prompt && s->cached[same] == s->seq[same]) {
        same++;
    }
    const bool reuse = same == s->n_cached && same < n_prompt && same > 0 &&
                       rf_forward_position(s->f) == same &&
                       (!drafting || rf_draft_position(s->d) == same);
    if (reuse) {
        return same;
    }
    s->n_cached = 0;
    return rf_forward_reset(s->f) ? 0 : UINT32_MAX;
}

/* The prompt from `from` through the target; the last token's logits or argmax out. */
static bool feed_prompt(struct server *s, uint32_t from, uint32_t n_prompt, float *logits,
                        int32_t *argmax)
{
    for (uint32_t at = from; at < n_prompt;) {
        const uint32_t left = n_prompt - at;
        const uint32_t n = left < RF_PREFILL_MAX ? left : RF_PREFILL_MAX;
        const bool last = n == left;
        if (!rf_forward_prefill(s->f, s->seq + at, n, last ? logits : nullptr,
                                last ? argmax : nullptr)) {
            return false;
        }
        at += n;
    }
    return true;
}

/* Plain decoding: the argmax, or a sample from the host logits, one token a pass. */
static bool decode(struct generation *g, uint32_t from)
{
    struct server *s = g->s;
    const bool greedy = rf_sampler_greedy(&g->sampler);
    float *logits = greedy ? nullptr : s->logits;
    int32_t next = 0;
    const double start = now();
    if (!feed_prompt(s, from, g->n_prompt, logits, greedy ? &next : nullptr)) {
        return false;
    }
    g->prompt_seconds = now() - start;
    for (;;) {
        const int32_t token = greedy ? next : rf_sample(&g->sampler, logits);
        rf_sampler_accept(&g->sampler, token);
        if (!emit(g, token)) {
            break;
        }
        if (!rf_forward_batch(s->f, &token, 1, logits, greedy ? &next : nullptr)) {
            return false;
        }
    }
    g->generate_seconds = now() - start - g->prompt_seconds;
    return true;
}

static bool speculate(struct generation *g, uint32_t from)
{
    struct server *s = g->s;
    struct rf_spec_stats stats;
    const uint32_t room = s->o->context - g->n_prompt;
    const uint32_t steps = g->max_tokens < room ? g->max_tokens : room;
    const double start = now();
    const bool ok = rf_spec_generate(s->f, s->d, s->seq + from, g->n_prompt - from, steps,
                                     s->o->n_draft, s->o->p_min, emit, g, &stats);
    g->prompt_seconds = stats.prompt_seconds;
    g->generate_seconds = now() - start - stats.prompt_seconds;
    if (ok && g->n_generated == steps && !g->length) {
        g->length = true;
    }
    return ok;
}

/* Generates after the prompt in s->seq; afterwards s->cached is what the cache holds. */
static bool generate(struct generation *g)
{
    struct server *s = g->s;
    const bool drafting = s->d != nullptr && rf_sampler_greedy(&g->sampler);
    g->drafted = drafting;
    const uint32_t from = reuse_or_reset(s, g->n_prompt, drafting);
    if (from == UINT32_MAX) {
        return false;
    }
    g->n_reused = from;
    if (g->max_tokens == 0 || g->max_tokens > s->o->context - g->n_prompt) {
        g->max_tokens = s->o->context - g->n_prompt;
    }
    const bool ok = drafting ? speculate(g, from) : decode(g, from);
    const uint32_t pos = rf_forward_position(s->f);
    if (!ok || pos > g->n_prompt + g->n_generated) {
        s->n_cached = 0; /* unknown: start over next time */
        return ok;
    }
    memcpy(s->cached, s->seq, pos * sizeof *s->cached);
    s->n_cached = pos;
    return true;
}

/* ---------------------------------------------------------------- shared response parts */

static double per_second(uint32_t n, double seconds)
{
    return seconds > 0 ? (double)n / seconds : 0.0;
}

/*
 * usage, and timings: llama.cpp's names, and hipfire's prefill_tok_s and decode_tok_s (which
 * botface reads). The prefill rate is over the tokens not taken from the cache.
 */
static void timings_json(struct rf_buf *b, const struct generation *g)
{
    const uint32_t fresh = g->n_prompt - g->n_reused;
    const double prefill = per_second(fresh, g->prompt_seconds);
    const double generating = per_second(g->n_generated, g->generate_seconds);
    rf_buf_printf(b,
                  "\"timings\":{\"prompt_n\":%u,\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%u,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f,"
                  "\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f}",
                  fresh, g->prompt_seconds * 1e3, prefill, g->n_generated,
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
    rf_json_write_string(b, s->id, strlen(s->id));
}

static void stream_start(struct conn *c)
{
    struct rf_buf head = {0};
    rf_http_response_head(&head, 200, "text/event-stream", SIZE_MAX, false);
    (void)send_all(c, rf_buf_str(&head), head.length);
    rf_buf_free(&head);
}

static void stream_event(struct conn *c, const struct rf_buf *json)
{
    struct rf_buf e = {0};
    rf_http_sse_event(&e, rf_buf_str(json), json->length);
    (void)send_all(c, rf_buf_str(&e), e.length);
    rf_buf_free(&e);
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
    say("%s: %u prompt tokens (%u reused) in %.2f s, %u generated in %.2f s at %.1f tok/s%s, %s",
        kind, g->n_prompt, g->n_reused, g->prompt_seconds, g->n_generated, g->generate_seconds,
        g->generate_seconds > 0 ? (double)g->n_generated / g->generate_seconds : 0.0,
        g->drafted ? " (drafted)" : "", end);
}

/* Tokenizes text into s->seq; false with a message if it does not fit the context. */
static bool tokenize_prompt(struct server *s, const char *text, size_t n, uint32_t *count,
                            char *error, size_t error_size)
{
    const size_t k = rf_tokenize(&s->t, text, n, true, s->seq, s->o->context);
    if (k == 0 || k >= s->o->context) {
        (void)snprintf(error, error_size, "the prompt is %zu tokens; the context holds %u",
                       k == SIZE_MAX ? (size_t)0 : k, s->o->context - 1);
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
    for (; ch->p->stream && ch->calls_sent < ch->out.n_calls; ch->calls_sent++) {
        struct rf_buf d = {0};
        rf_buf_append_str(&d, "{\"tool_calls\":[");
        call_json(&d, ch, ch->calls_sent, true);
        rf_buf_append_str(&d, "]}");
        chunk(ch, rf_buf_str(&d));
        rf_buf_free(&d);
    }
}

static bool chat_token(void *ctx, int32_t token)
{
    struct chat *ch = ctx;
    char bytes[512];
    size_t n = rf_vocab_decode(&ch->s->t.vocab, token, bytes, sizeof bytes);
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
    struct rf_buf b = {0};
    envelope(&b, ch->s, ch->id, "chat.completion.chunk");
    rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],",
                  finish_reason(g, ch->out.n_calls > 0));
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

/* Runs a chat request whose prompt is in s->seq. False if the forward pass failed. */
static bool chat_run(struct chat *ch, uint32_t n_prompt, bool *keep_alive)
{
    struct server *s = ch->s;
    struct generation g = {.s = s,
                           .n_prompt = n_prompt,
                           .max_tokens = ch->p->max_tokens,
                           .on_token = chat_token,
                           .ctx = ch};
    if (!rf_sampler_init(&g.sampler, RF_VOCAB, ch->p->sample, ch->p->seed)) {
        return false;
    }
    if (ch->p->stream) {
        stream_start(ch->c);
        chunk(ch, "{\"role\":\"assistant\",\"content\":\"\"}");
        *keep_alive = false;
    }
    const bool ok = generate(&g);
    rf_sampler_free(&g.sampler);
    chat_finish(ch);
    if (ch->p->stream) {
        chat_stream_end(ch, &g);
    } else if (ok) {
        chat_answer(ch, &g);
    }
    log_generation("chat", &g, finish_reason(&g, ch->out.n_calls > 0), ok, ch->c);
    return ok;
}

static void handle_chat(struct server *s, struct conn *c, const struct rf_json *req,
                        bool *keep_alive)
{
    struct params p;
    const char *error = nullptr;
    char message[256] = "";
    struct rf_buf prompt = {0};
    uint32_t n_prompt = 0;
    if (!read_params(s, req, &p, &error)) {
        send_error(c, 400, error, *keep_alive);
        return;
    }
    if (!rf_chat_render_inkling(req, &prompt, message, sizeof message) ||
        !tokenize_prompt(s, rf_buf_str(&prompt), prompt.length, &n_prompt, message,
                         sizeof message)) {
        send_error(c, 400, message, *keep_alive);
        rf_buf_free(&prompt);
        return;
    }
    rf_buf_free(&prompt);
    struct chat ch = {.s = s, .c = c, .p = &p, .stop = {.words = p.stop, .n_words = p.n_stop}};
    (void)snprintf(ch.id, sizeof ch.id, "chatcmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    rf_chat_stream_init(&ch.out, &s->sp);
    if (!chat_run(&ch, n_prompt, keep_alive) && !p.stream) {
        send_error(c, 500, "the forward pass failed", *keep_alive);
    }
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
    if (token == k->s->eos) {
        return false;
    }
    char bytes[512];
    size_t n = rf_vocab_decode(&k->s->t.vocab, token, bytes, sizeof bytes);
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

static void completion_end(struct completion *k, const struct generation *g)
{
    struct rf_buf utf8 = {0};
    struct rf_buf out = {0};
    rf_utf8_drain(&k->pending, &utf8, true);
    rf_stop_feed(&k->stop, rf_buf_str(&utf8), utf8.length, &out);
    rf_stop_flush(&k->stop, &out);
    completion_text(k, &out);
    rf_buf_free(&utf8);
    rf_buf_free(&out);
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

/* The prompt as token ids (an array) or text, into s->seq. */
static bool completion_prompt(struct server *s, const struct rf_json *prompt, uint32_t *n,
                              char *error, size_t error_size)
{
    if (prompt != nullptr && prompt->type == RF_JSON_STRING) {
        return tokenize_prompt(s, prompt->text, prompt->length, n, error, error_size);
    }
    if (prompt == nullptr || prompt->type != RF_JSON_ARRAY || prompt->count == 0 ||
        prompt->count >= s->o->context) {
        (void)snprintf(error, error_size, "prompt must be a string or 1 to %u token ids",
                       s->o->context - 1);
        return false;
    }
    uint32_t i = 0;
    for (const struct rf_json *t = prompt->first; t != nullptr; t = t->next) {
        if (t->type != RF_JSON_NUMBER || !t->integer || t->number < 0 ||
            t->number >= (double)RF_VOCAB) {
            (void)snprintf(error, error_size, "token ids must be integers below %d", RF_VOCAB);
            return false;
        }
        s->seq[i++] = (int32_t)t->number;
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
    if (!completion_prompt(s, rf_json_get(req, "prompt"), &n_prompt, message, sizeof message)) {
        send_error(c, 400, message, *keep_alive);
        return;
    }
    struct completion k = {.s = s, .c = c, .p = &p, .stop = {.words = p.stop, .n_words = p.n_stop}};
    (void)snprintf(k.id, sizeof k.id, "cmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    struct generation g = {.s = s,
                           .n_prompt = n_prompt,
                           .max_tokens = p.max_tokens > 0 ? p.max_tokens : 16,
                           .on_token = completion_token,
                           .ctx = &k};
    if (!rf_sampler_init(&g.sampler, RF_VOCAB, p.sample, p.seed)) {
        send_error(c, 500, "out of memory", *keep_alive);
        return;
    }
    if (p.stream) {
        stream_start(c);
        *keep_alive = false;
    }
    const bool ok = generate(&g);
    if (ok || p.stream) {
        completion_end(&k, &g);
    } else {
        send_error(c, 500, "the forward pass failed", *keep_alive);
    }
    log_generation("completion", &g, finish_reason(&g, false), ok, c);
    rf_sampler_free(&g.sampler);
    rf_buf_free(&k.pending);
    rf_buf_free(&k.text);
    rf_stop_free(&k.stop);
}

/* ---------------------------------------------------------------- routing */

static void handle_models(const struct server *s, struct conn *c, bool keep_alive)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    rf_json_write_string(&b, s->id, strlen(s->id));
    rf_buf_printf(&b,
                  ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"rifosh\","
                  "\"meta\":{\"n_ctx\":%u,\"drafter\":%s}}]}",
                  (long long)time(nullptr), s->o->context, s->d != nullptr ? "true" : "false");
    send_response(c, 200, "application/json", &b, keep_alive);
    rf_buf_free(&b);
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
        send_error(c, 400, error, *keep_alive);
        return;
    }
    if (doc.root->type != RF_JSON_OBJECT) {
        send_error(c, 400, "the body must be a JSON object", *keep_alive);
    } else if (chat) {
        handle_chat(s, c, doc.root, keep_alive);
    } else {
        handle_completion(s, c, doc.root, keep_alive);
    }
    rf_json_free(&doc);
}

static void route(struct server *s, struct conn *c, const struct rf_http_request *req,
                  const char *body, bool *keep_alive)
{
    s->requests++;
    (void)snprintf(c->what, sizeof c->what, "%.*s %.*s",
                   (int)(req->method.n < 16 ? req->method.n : 16), req->method.p,
                   (int)(req->path.n < 64 ? req->path.n : 64), req->path.p);
    if (rf_http_span_is(req->method, "OPTIONS")) {
        send_response(c, 204, nullptr, nullptr, *keep_alive);
    } else if (rf_http_span_is(req->method, "GET") && (rf_http_span_is(req->path, "/health") ||
                                                       rf_http_span_is(req->path, "/v1/health"))) {
        struct rf_buf b = {0};
        rf_buf_append_str(&b, "{\"status\":\"ok\"}");
        send_response(c, 200, "application/json", &b, *keep_alive);
        rf_buf_free(&b);
    } else if (rf_http_span_is(req->method, "GET") && (rf_http_span_is(req->path, "/v1/models") ||
                                                       rf_http_span_is(req->path, "/models"))) {
        handle_models(s, c, *keep_alive);
    } else if (rf_http_span_is(req->method, "POST")) {
        handle_post(s, c, req, body, keep_alive);
    } else {
        send_error(c, 404, "no such endpoint", *keep_alive);
    }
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
    return true;
}

/* Answers the whole requests in c->in, in order. False when the connection is to close. */
static bool answer_buffered(struct server *s, struct conn *c)
{
    while (!g_stopping) {
        struct rf_http_request req;
        enum rf_http_result r = rf_http_parse(rf_buf_str(&c->in), c->in.length, &req);
        if (r == RF_HTTP_OK && req.content_length > MAX_BODY) {
            r = RF_HTTP_TOO_LARGE;
        }
        if (r == RF_HTTP_INCOMPLETE ||
            (r == RF_HTTP_OK && c->in.length < req.head_length + req.content_length)) {
            return true; /* the rest is still coming */
        }
        if (r != RF_HTTP_OK) {
            c->what[0] = '\0';
            send_error(c, status_of(r), "malformed request", false);
            return false;
        }
        bool keep_alive = req.keep_alive;
        route(s, c, &req, rf_buf_str(&c->in) + req.head_length, &keep_alive);
        const size_t used = req.head_length + req.content_length;
        if (c->in.data != nullptr && used < c->in.length) {
            memmove(c->in.data, c->in.data + used, c->in.length - used);
        }
        rf_buf_truncate(&c->in, c->in.length - used);
        c->last = now();
        if (!keep_alive || c->gone) {
            return false;
        }
    }
    return false;
}

/* ---------------------------------------------------------------- setup */

static int find_special(const struct rf_tokenizer *t, const char *text)
{
    return rf_tokenizer_find(t, text, strlen(text));
}

static bool load_specials(struct server *s)
{
    s->sp = (struct rf_chat_specials){.header = find_special(&s->t, "<|message_model|>"),
                                      .thinking = find_special(&s->t, "<|content_thinking|>"),
                                      .text = find_special(&s->t, "<|content_text|>"),
                                      .tool = find_special(&s->t, "<|content_invoke_tool_json|>"),
                                      .end = find_special(&s->t, "<|end_message|>"),
                                      .eos = find_special(&s->t, "<|content_model_end_sampling|>"),
                                      .others = {find_special(&s->t, "<|message_user|>"),
                                                 find_special(&s->t, "<|message_system|>"),
                                                 find_special(&s->t, "<|message_tool|>")}};
    uint64_t eos = 0;
    s->eos = rf_gguf_get_uint(&s->m->gguf, "tokenizer.ggml.eos_token_id", &eos) ? (int32_t)eos
                                                                                : s->sp.eos;
    return s->sp.header >= 0 && s->sp.thinking >= 0 && s->sp.text >= 0 && s->sp.tool >= 0 &&
           s->sp.end >= 0 && s->sp.eos >= 0;
}

/* The model's recommended sampling (general.sampling.*), else OpenAI's defaults. */
static struct rf_sample_params sampling_defaults(const struct rf_gguf *gguf)
{
    struct rf_sample_params p = rf_sample_defaults();
    double v = 0.0;
    uint64_t k = 0;
    if (rf_gguf_get_float(gguf, "general.sampling.temp", &v)) {
        p.temperature = (float)v;
    }
    if (rf_gguf_get_float(gguf, "general.sampling.top_p", &v)) {
        p.top_p = (float)v;
    }
    if (rf_gguf_get_uint(gguf, "general.sampling.top_k", &k)) {
        p.top_k = (uint32_t)k;
    }
    return p;
}

static void model_id(struct server *s)
{
    const char *path = s->o->alias != nullptr ? s->o->alias : s->o->model;
    const char *slash = strrchr(path, '/');
    const char *name = s->o->alias != nullptr || slash == nullptr ? path : slash + 1;
    (void)snprintf(s->id, sizeof s->id, "%s", name);
    const size_t n = strlen(s->id);
    if (s->o->alias == nullptr && n > 5 && strcmp(s->id + n - 5, ".gguf") == 0) {
        s->id[n - 5] = '\0';
    }
}

static bool start_engine(struct server *s)
{
    char error[256] = "";
    if (!rf_model_load(s->o->model, &s->m, error, sizeof error) ||
        !rf_tokenizer_load(&s->m->gguf, &s->t, error, sizeof error)) {
        say("rifosh: %s: %s", s->o->model, error);
        return false;
    }
    if (!load_specials(s)) {
        say("rifosh: the model's chat tokens are missing");
        return false;
    }
    if (s->o->draft != nullptr && !rf_draft_model_load(s->o->draft, &s->dm, error, sizeof error)) {
        say("rifosh: %s: %s", s->o->draft, error);
        return false;
    }
    const struct rf_forward_options fo = {.max_context = s->o->context,
                                          .features = s->dm != nullptr,
                                          .feature_visits = {5, 23, 41, RF_VISITS}};
    s->cached = malloc((size_t)s->o->context * sizeof *s->cached);
    s->seq = malloc((size_t)s->o->context * sizeof *s->seq);
    s->logits = malloc((size_t)RF_VOCAB * sizeof *s->logits);
    if (s->cached == nullptr || s->seq == nullptr || s->logits == nullptr ||
        !rf_forward_create(s->m, &fo, &s->f) ||
        (s->dm != nullptr && !rf_draft_create(s->dm, s->m, s->o->context, &s->d))) {
        say("rifosh: cannot set up the forward pass");
        return false;
    }
    s->defaults = sampling_defaults(&s->m->gguf);
    model_id(s);
    return true;
}

static void stop_engine(struct server *s)
{
    rf_draft_free(s->d);
    rf_forward_free(s->f);
    rf_draft_model_free(s->dm);
    rf_tokenizer_free(&s->t);
    rf_model_free(s->m);
    free(s->cached);
    free(s->seq);
    free(s->logits);
}

static int listen_on(const struct rf_serve_options *o)
{
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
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

/* A client that stops reading a response is dropped after TIMEOUT_SECONDS. */
static void set_send_timeout(int fd)
{
    const struct timeval t = {.tv_sec = TIMEOUT_SECONDS};
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
}

/* A new connection into a free slot; with none free, the longest idle one makes room. */
static void admit(struct conn *conns, int listener)
{
    const int fd = accept(listener, nullptr, nullptr);
    if (fd < 0) {
        return; /* EINTR at a signal, or a connection that went away */
    }
    size_t slot = 0;
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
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
    set_send_timeout(fd);
    conns[slot] = (struct conn){.fd = fd, .last = now()};
}

/* One round: waits up to a second for something to do, then does it. */
static void serve_round(struct server *s, struct conn *conns, int listener)
{
    struct pollfd fds[MAX_CONNECTIONS + 1];
    size_t index[MAX_CONNECTIONS + 1];
    nfds_t n = 0;
    fds[n++] = (struct pollfd){.fd = listener, .events = POLLIN};
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        if (conns[i].fd >= 0) {
            index[n] = i;
            fds[n++] = (struct pollfd){.fd = conns[i].fd, .events = POLLIN};
        }
    }
    if (poll(fds, n, 1000) < 0) {
        return; /* EINTR at a signal */
    }
    for (nfds_t k = 1; k < n; k++) {
        struct conn *c = &conns[index[k]];
        /* idle too long, or a request that never finished arriving */
        bool keep = now() - c->last <= (double)TIMEOUT_SECONDS;
        if (fds[k].revents != 0) {
            keep = take_in(c) && answer_buffered(s, c);
        }
        if (!keep) {
            drop(c);
        }
    }
    if (fds[0].revents != 0) {
        admit(conns, listener);
    }
}

int rf_serve(const struct rf_serve_options *o)
{
    struct server s = {.o = o};
    const double start = now();
    if (!start_engine(&s)) {
        stop_engine(&s);
        return EXIT_FAILURE;
    }
    const int fd = listen_on(o);
    if (fd < 0) {
        say("rifosh: cannot listen on %s:%u: %s", o->host, o->port, strerror(errno));
        stop_engine(&s);
        return EXIT_FAILURE;
    }
    on_signals();
    say("rifosh: %s ready in %.1f s on http://%s:%u (context %u%s)", s.id, now() - start, o->host,
        o->port, o->context, s.d != nullptr ? ", drafter on" : "");
    struct conn conns[MAX_CONNECTIONS];
    for (size_t i = 0; i < MAX_CONNECTIONS; i++) {
        conns[i] = (struct conn){.fd = -1};
    }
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
    stop_engine(&s);
    return EXIT_SUCCESS;
}

/*
 * OpenAI-compatible POST endpoints: /v1/chat/completions and /v1/completions
 * (rf_server_internal.h).
 */
#include "rf_server_internal.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_json.h"
#include "rf_sample.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct chat {
    struct server *s;
    struct conn *c;
    struct params p;
    char id[48];
    struct rf_chat_stream out;
    struct rf_stop stop;
    struct rf_buf content; /* all of it, for an answer not streamed */
    struct rf_buf reasoning;
    uint32_t calls_sent;
    uint32_t head; /* the prompt's marks (struct generation) */
    uint32_t reply;
    bool stream_started;    /* rf_srv_stream_start() already sent before image encoding */
    bool exclude_reasoning; /* reasoning: {exclude: true} omits reasoning_content */
};

/* One streamed chunk with a delta; field is "content" or "reasoning_content". */
static void chunk(struct chat *ch, const char *delta_json)
{
    struct rf_buf b = {0};
    rf_srv_envelope(&b, ch->s, ch->id, "chat.completion.chunk");
    rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":null}]}",
                  delta_json);
    rf_srv_stream_event(ch->c, &b);
    rf_buf_free(&b);
}

static void text_delta(struct chat *ch, const char *field, const struct rf_buf *text)
{
    if (text->length == 0 || (ch->exclude_reasoning && strcmp(field, "reasoning_content") == 0)) {
        return;
    }
    if (!ch->p.stream) {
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
    if (!ch->p.stream || (!ch->out.call_started && ch->out.call_args.length == 0)) {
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
    for (; ch->p.stream && ch->calls_sent < ch->out.n_calls; ch->calls_sent++) {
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
    rf_srv_envelope(&b, ch->s, ch->id, "chat.completion");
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
    rf_buf_printf(&b, "},\"finish_reason\":\"%s\"}],", rf_srv_finish_reason(g, calls));
    rf_srv_usage_json(&b, g);
    rf_buf_append_char(&b, '}');
    rf_srv_send_response(ch->c, 200, "application/json", &b, true);
    rf_buf_free(&b);
}

static void chat_stream_end(struct chat *ch, const struct generation *g)
{
    const bool has_calls = ch->out.n_calls > 0 || ch->out.n_streamed > 0;
    struct rf_buf b = {0};
    rf_srv_envelope(&b, ch->s, ch->id, "chat.completion.chunk");
    rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],",
                  rf_srv_finish_reason(g, has_calls));
    rf_srv_timings_json(&b, g); /* on the last chunk always, as llama.cpp does */
    rf_buf_append_char(&b, '}');
    rf_srv_stream_event(ch->c, &b);
    if (ch->p.usage_in_stream) {
        rf_buf_truncate(&b, 0);
        rf_srv_envelope(&b, ch->s, ch->id, "chat.completion.chunk");
        rf_buf_append_str(&b, ",\"choices\":[],");
        rf_srv_usage_json(&b, g);
        rf_buf_append_char(&b, '}');
        rf_srv_stream_event(ch->c, &b);
    }
    (void)rf_srv_send_all(ch->c, "data: [DONE]\n\n", 14);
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

static void chat_finish_cb(void *ctx, const struct generation *g, bool ok, bool keep_alive)
{
    struct chat *ch = ctx;
    chat_finish(ch);
    const char *failure = nullptr;
    if (!ok) {
        failure = "the forward pass failed";
    } else if (ch->out.failed) { /* without a tool call the model made, it is no reply */
        failure = "out of memory";
    }
    if (failure != nullptr && ch->p.stream) {
        rf_srv_stream_failed(ch->c, failure);
    } else if (failure != nullptr) {
        rf_srv_send_error(ch->c, 500, failure, keep_alive);
    } else if (ch->p.stream) {
        chat_stream_end(ch, g);
    } else {
        chat_answer(ch, g);
    }
    rf_srv_log_generation("chat", g,
                          rf_srv_finish_reason(g, ch->out.n_calls > 0 || ch->out.n_streamed > 0),
                          ok, ch->c);
    rf_chat_stream_free(&ch->out);
    rf_stop_free(&ch->stop);
    rf_buf_free(&ch->content);
    rf_buf_free(&ch->reasoning);
    free(ch);
}

/* Builds a constraint for tool_choice ("required"/named) or response_format (json_object /
 * json_schema), if requested; leaves *out null when unconstrained. */
bool rf_srv_build_chat_constraint(struct server *s, const struct rf_json *req,
                                  const struct rf_chat_prompt *prompt, struct rf_constraint **out,
                                  char *message, size_t message_size)
{
    *out = nullptr;
    const bool starts_in_think = rf_chat_starts_in_think(s->m->e.specials.format, prompt);
    const struct rf_json *choice = rf_json_get(req, "tool_choice");
    if (rf_srv_text_is(choice, "required")) {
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
    if (rf_srv_text_is(ftype, "json_object")) {
        return rf_constraint_create_json(&s->m->vocab_index, &s->m->e.specials, s->m->e.eos,
                                         starts_in_think, nullptr, false, out, message,
                                         message_size);
    }
    if (rf_srv_text_is(ftype, "json_schema")) {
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

bool rf_srv_handle_chat(struct server *s, struct conn *c, struct rf_json_doc *doc, bool *keep_alive)
{
    const struct rf_json *req = doc->root;
    struct params p;
    const char *error = nullptr;
    char message[256] = "";
    struct rf_chat_prompt prompt = {.allow_images = s->m->e.vision, .allow_videos = s->m->e.video};
    struct rf_constraint *constraint = nullptr;
    uint32_t n_prompt = 0;
    uint32_t marks[2] = {0, 0};
    bool stream_started = false;
    bool cancelled = false;
    if (!rf_srv_read_params(s, req, &p, &error)) {
        rf_srv_send_error(c, 400, error, *keep_alive);
        return false;
    }
    rf_srv_clear_req_images(s->m);
    int status = 400;
    /* the template's control tokens are tokens; one a client spelled in a message is text */
    bool ok = rf_chat_render(s->m->e.specials.format, req, &prompt, message, sizeof message);
    if (ok) {
        ok = rf_srv_build_chat_constraint(s, req, &prompt, &constraint, message, sizeof message);
    }
    if (ok) {
        size_t n_images = 0;
        (void)rf_chat_prompt_images(&prompt, &n_images);
        if (n_images > 0) {
            ok =
                rf_srv_prepare_chat_multimodal(s, c, &p, &prompt, marks, &n_prompt, &stream_started,
                                               &cancelled, message, sizeof message, &status);
        } else {
            size_t n_plain = 0;
            const struct rf_span *plain = rf_chat_prompt_plain(&prompt, &n_plain);
            const size_t cuts[2] = {prompt.head_end, prompt.reply_start};
            ok = rf_srv_tokenize_prompt(s, rf_buf_str(&prompt.text), prompt.text.length, plain,
                                        n_plain, cuts, marks, &n_prompt, message, sizeof message,
                                        &status);
        }
    }
    rf_chat_prompt_free(&prompt);
    if (!ok) {
        rf_constraint_free(constraint);
        rf_srv_clear_req_images(s->m);
        if (cancelled) {
            *keep_alive = false;
        } else if (stream_started) {
            rf_srv_stream_failed(c, message);
            *keep_alive = false;
        } else {
            rf_srv_send_error(c, status, message, *keep_alive);
        }
        return false;
    }
    struct chat *ch = calloc(1, sizeof *ch);
    struct active_req *ar = calloc(1, sizeof *ar);
    if (ch == nullptr || ar == nullptr ||
        !rf_sampler_init(&ar->g.sampler, s->m->e.vocab, p.sample, p.seed)) {
        free(ch);
        free(ar);
        rf_constraint_free(constraint);
        rf_srv_clear_req_images(s->m);
        if (stream_started) {
            rf_srv_stream_failed(c, "out of memory");
            *keep_alive = false;
        } else {
            rf_srv_send_error(c, 500, "out of memory", *keep_alive);
        }
        return false;
    }
    *ch = (struct chat){.s = s,
                        .c = c,
                        .p = p,
                        .head = marks[0],
                        .reply = marks[1],
                        .stream_started = stream_started,
                        .exclude_reasoning = rf_chat_reasoning_excluded(req)};
    ch->stop = (struct rf_stop){.words = ch->p.stop, .n_words = ch->p.n_stop};
    (void)snprintf(ch->id, sizeof ch->id, "chatcmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    rf_chat_stream_init(&ch->out, &s->m->e.specials, req);
    if (ch->p.stream) {
        ch->out.stream_calls = true;
        if (!ch->stream_started) {
            rf_srv_stream_start(ch->c);
        }
        chunk(ch, "{\"role\":\"assistant\",\"content\":\"\"}");
        *keep_alive = false;
    }
    ar->s = s;
    ar->m = s->m;
    ar->c = c;
    ar->keep_alive = *keep_alive;
    ar->on_finish = chat_finish_cb;
    ar->ctx = ch;
    ar->g.stream = ch->p.stream;
    ar->g.chat = true;
    ar->g.n_prompt = n_prompt;
    ar->g.head = ch->head;
    ar->g.reply = ch->reply;
    ar->g.max_tokens = ch->p.max_tokens;
    ar->g.constraint = constraint;
    ar->g.on_token = chat_token;
    ar->g.ctx = ch;
    rf_srv_sched_set_active_doc(ar, *doc);
    *doc = (struct rf_json_doc){0};
    rf_srv_sched_submit(s, ar);
    return true;
}

/* ---------------------------------------------------------------- /v1/completions */

struct completion {
    struct server *s;
    struct conn *c;
    struct params p;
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
    if (!k->p.stream) {
        rf_buf_append(&k->text, rf_buf_str(text), text->length);
        return;
    }
    struct rf_buf b = {0};
    rf_srv_envelope(&b, k->s, k->id, "text_completion");
    rf_buf_append_str(&b, ",\"choices\":[{\"index\":0,\"text\":");
    rf_json_write_string(&b, rf_buf_str(text), text->length);
    rf_buf_append_str(&b, ",\"finish_reason\":null}]}");
    rf_srv_stream_event(k->c, &b);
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
    rf_srv_envelope(&b, k->s, k->id, "text_completion");
    if (k->p.stream) {
        rf_buf_printf(&b, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]",
                      rf_srv_finish_reason(g, false));
        rf_buf_append_char(&b, ',');
        if (k->p.usage_in_stream) {
            rf_srv_usage_json(&b, g);
        } else {
            rf_srv_timings_json(&b, g);
        }
        rf_buf_append_char(&b, '}');
        rf_srv_stream_event(k->c, &b);
        (void)rf_srv_send_all(k->c, "data: [DONE]\n\n", 14);
    } else {
        rf_buf_append_str(&b, ",\"choices\":[{\"index\":0,\"text\":");
        rf_json_write_string(&b, rf_buf_str(&k->text), k->text.length);
        rf_buf_printf(&b, ",\"logprobs\":null,\"finish_reason\":\"%s\"}],",
                      rf_srv_finish_reason(g, false));
        rf_srv_usage_json(&b, g);
        rf_buf_append_char(&b, '}');
        rf_srv_send_response(k->c, 200, "application/json", &b, true);
    }
    rf_buf_free(&b);
}

static void completion_finish_cb(void *ctx, const struct generation *g, bool ok, bool keep_alive)
{
    struct completion *k = ctx;
    completion_flush(k);
    if (!ok && k->p.stream) {
        rf_srv_stream_failed(k->c, "the forward pass failed");
    } else if (!ok) {
        rf_srv_send_error(k->c, 500, "the forward pass failed", keep_alive);
    } else {
        completion_end(k, g);
    }
    rf_srv_log_generation("completion", g, rf_srv_finish_reason(g, false), ok, k->c);
    rf_buf_free(&k->pending);
    rf_buf_free(&k->text);
    rf_stop_free(&k->stop);
    free(k);
}

/* The prompt as token ids (an array) or text, into s->m->seq. */
static bool completion_prompt(struct server *s, const struct rf_json *prompt, uint32_t *n,
                              char *error, size_t error_size, int *status)
{
    *status = 400;
    if (prompt != nullptr && prompt->type == RF_JSON_STRING) {
        /* a raw prompt is the client's whole: its control tokens are tokens */
        return rf_srv_tokenize_prompt(s, prompt->text, prompt->length, nullptr, 0, nullptr, nullptr,
                                      n, error, error_size, status);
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

bool rf_srv_handle_completion(struct server *s, struct conn *c, struct rf_json_doc *doc,
                              bool *keep_alive)
{
    const struct rf_json *req = doc->root;
    struct params p;
    const char *error = nullptr;
    char message[256] = "";
    uint32_t n_prompt = 0;
    if (!rf_srv_read_params(s, req, &p, &error)) {
        rf_srv_send_error(c, 400, error, *keep_alive);
        return false;
    }
    int status = 400;
    if (!completion_prompt(s, rf_json_get(req, "prompt"), &n_prompt, message, sizeof message,
                           &status)) {
        rf_srv_send_error(c, status, message, *keep_alive);
        return false;
    }
    struct completion *k = calloc(1, sizeof *k);
    struct active_req *ar = calloc(1, sizeof *ar);
    if (k == nullptr || ar == nullptr ||
        !rf_sampler_init(&ar->g.sampler, s->m->e.vocab, p.sample, p.seed)) {
        free(k);
        free(ar);
        rf_srv_send_error(c, 500, "out of memory", *keep_alive);
        return false;
    }
    *k = (struct completion){.s = s, .c = c, .p = p};
    k->stop = (struct rf_stop){.words = k->p.stop, .n_words = k->p.n_stop};
    (void)snprintf(k->id, sizeof k->id, "cmpl-%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    if (k->p.stream) {
        rf_srv_stream_start(c);
        *keep_alive = false;
    }
    ar->s = s;
    ar->m = s->m;
    ar->c = c;
    ar->keep_alive = *keep_alive;
    ar->on_finish = completion_finish_cb;
    ar->ctx = k;
    ar->g.stream = k->p.stream;
    ar->g.n_prompt = n_prompt;
    ar->g.max_tokens = k->p.max_tokens > 0 ? k->p.max_tokens : 16;
    ar->g.on_token = completion_token;
    ar->g.ctx = k;
    rf_srv_sched_set_active_doc(ar, *doc);
    *doc = (struct rf_json_doc){0};
    rf_srv_sched_submit(s, ar);
    return true;
}

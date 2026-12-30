/*
 * Anthropic Messages API endpoint (`POST /v1/messages`, rf_server_internal.h).
 * Translates Anthropic requests into the engine's OpenAI-shaped chat representation so all
 * model chat templates, vision/video caches, KV prefix reuse, constraints, and speculative
 * decoding are shared without duplication, then formats responses in Anthropic JSON / SSE.
 */
#include "rf_server_internal.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_engine.h"
#include "rf_json.h"
#include "rf_sample.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void send_anthropic_error(struct conn *c, int status, const char *err_type,
                                 const char *message, bool keep_alive)
{
    struct rf_buf b = {0};
    rf_buf_printf(&b, "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":", err_type);
    rf_json_write_string(&b, message, strlen(message));
    rf_buf_append_str(&b, "}}");
    rf_srv_send_response(c, status, "application/json", &b, keep_alive);
    rf_buf_free(&b);
}

static void sse_named_event(struct conn *c, const char *event, const struct rf_buf *json)
{
    struct rf_buf out = {0};
    rf_buf_printf(&out, "event: %s\ndata: ", event);
    rf_buf_append(&out, rf_buf_str(json), json->length);
    rf_buf_append_str(&out, "\n\n");
    if (!out.failed) {
        (void)rf_srv_send_all(c, rf_buf_str(&out), out.length);
    }
    rf_buf_free(&out);
}

static void stream_anthropic_error(struct conn *c, const char *message)
{
    struct rf_buf b = {0};
    rf_buf_append_str(&b, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":");
    rf_json_write_string(&b, message, strlen(message));
    rf_buf_append_str(&b, "}}");
    sse_named_event(c, "error", &b);
    rf_buf_free(&b);
}

/* ---------------------------------------------------------------- request translation */

static bool is_str(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_STRING;
}

static void append_json_val(struct rf_buf *b, const struct rf_json *v)
{
    rf_json_write(b, v, (struct rf_json_style){0});
}

/* Appends text from an Anthropic string or array of {type:"text", text:...} blocks. */
static bool flatten_text_blocks(const struct rf_json *v, struct rf_buf *out)
{
    if (is_str(v)) {
        rf_buf_append(out, v->text, v->length);
        return true;
    }
    if (v == nullptr || v->type != RF_JSON_ARRAY) {
        return false;
    }
    bool any = false;
    for (const struct rf_json *it = v->first; it != nullptr; it = it->next) {
        if (it->type == RF_JSON_OBJECT && rf_srv_text_is(rf_json_get(it, "type"), "text")) {
            const struct rf_json *t = rf_json_get(it, "text");
            if (is_str(t)) {
                if (any) {
                    rf_buf_append_char(out, '\n');
                }
                rf_buf_append(out, t->text, t->length);
                any = true;
            }
        }
    }
    return true;
}

static bool write_user_tool_results(const struct rf_json *content, struct rf_buf *out,
                                    bool *emitted, char *err, size_t err_size)
{
    for (const struct rf_json *blk = content->first; blk != nullptr; blk = blk->next) {
        if (blk->type != RF_JSON_OBJECT ||
            !rf_srv_text_is(rf_json_get(blk, "type"), "tool_result")) {
            continue;
        }
        const struct rf_json *id = rf_json_get(blk, "tool_use_id");
        if (!is_str(id)) {
            (void)snprintf(err, err_size, "tool_result requires string tool_use_id");
            return false;
        }
        struct rf_buf txt = {0};
        const struct rf_json *tc = rf_json_get(blk, "content");
        if (tc != nullptr && tc->type != RF_JSON_NULL) {
            (void)flatten_text_blocks(tc, &txt);
        }
        if (*emitted) {
            rf_buf_append_char(out, ',');
        }
        rf_buf_append_str(out, "{\"role\":\"tool\",\"tool_call_id\":");
        rf_json_write_string(out, id->text, id->length);
        rf_buf_append_str(out, ",\"content\":");
        rf_json_write_string(out, rf_buf_str(&txt), txt.length);
        rf_buf_append_char(out, '}');
        rf_buf_free(&txt);
        *emitted = true;
    }
    return true;
}

static bool append_user_image_part(const struct rf_json *blk, struct rf_buf *parts, bool *any_part,
                                   char *err, size_t err_size)
{
    const struct rf_json *src = rf_json_get(blk, "source");
    const struct rf_json *mt = rf_json_get(src, "media_type");
    const struct rf_json *dat = rf_json_get(src, "data");
    if (src == nullptr || src->type != RF_JSON_OBJECT ||
        !rf_srv_text_is(rf_json_get(src, "type"), "base64") || !is_str(mt) || !is_str(dat)) {
        (void)snprintf(err, err_size,
                       "image block requires base64 source with media_type and data");
        return false;
    }
    struct rf_buf uri = {0};
    rf_buf_append_str(&uri, "data:");
    rf_buf_append(&uri, mt->text, mt->length);
    rf_buf_append_str(&uri, ";base64,");
    rf_buf_append(&uri, dat->text, dat->length);
    if (*any_part) {
        rf_buf_append_char(parts, ',');
    }
    rf_buf_append_str(parts, "{\"type\":\"image_url\",\"image_url\":{\"url\":");
    rf_json_write_string(parts, rf_buf_str(&uri), uri.length);
    rf_buf_append_str(parts, "}}");
    rf_buf_free(&uri);
    *any_part = true;
    return true;
}

static bool write_user_blocks(const struct rf_json *content, struct rf_buf *out, bool *emitted,
                              char *err, size_t err_size)
{
    if (!write_user_tool_results(content, out, emitted, err, err_size)) {
        return false;
    }
    struct rf_buf parts = {0};
    bool any_part = false;
    bool ok = true;
    for (const struct rf_json *blk = content->first; blk != nullptr && ok; blk = blk->next) {
        if (blk->type != RF_JSON_OBJECT) {
            continue;
        }
        const struct rf_json *tp = rf_json_get(blk, "type");
        if (rf_srv_text_is(tp, "text")) {
            const struct rf_json *t = rf_json_get(blk, "text");
            if (!is_str(t)) {
                (void)snprintf(err, err_size, "text block requires string text");
                ok = false;
                break;
            }
            if (any_part) {
                rf_buf_append_char(&parts, ',');
            }
            rf_buf_append_str(&parts, "{\"type\":\"text\",\"text\":");
            rf_json_write_string(&parts, t->text, t->length);
            rf_buf_append_char(&parts, '}');
            any_part = true;
        } else if (rf_srv_text_is(tp, "image")) {
            ok = append_user_image_part(blk, &parts, &any_part, err, err_size);
        }
    }
    if (ok && any_part) {
        if (*emitted) {
            rf_buf_append_char(out, ',');
        }
        rf_buf_append_str(out, "{\"role\":\"user\",\"content\":[");
        rf_buf_append(out, rf_buf_str(&parts), parts.length);
        rf_buf_append_str(out, "]}");
        *emitted = true;
    }
    rf_buf_free(&parts);
    return ok;
}

static bool append_assistant_tool_use(const struct rf_json *blk, struct rf_buf *calls,
                                      bool *any_call, char *err, size_t err_size)
{
    const struct rf_json *id = rf_json_get(blk, "id");
    const struct rf_json *name = rf_json_get(blk, "name");
    const struct rf_json *input = rf_json_get(blk, "input");
    if (!is_str(id) || !is_str(name)) {
        (void)snprintf(err, err_size, "tool_use block requires string id and name");
        return false;
    }
    struct rf_buf args = {0};
    if (input != nullptr) {
        append_json_val(&args, input);
    } else {
        rf_buf_append_str(&args, "{}");
    }
    if (*any_call) {
        rf_buf_append_char(calls, ',');
    }
    rf_buf_append_str(calls, "{\"id\":");
    rf_json_write_string(calls, id->text, id->length);
    rf_buf_append_str(calls, ",\"type\":\"function\",\"function\":{\"name\":");
    rf_json_write_string(calls, name->text, name->length);
    rf_buf_append_str(calls, ",\"arguments\":");
    rf_json_write_string(calls, rf_buf_str(&args), args.length);
    rf_buf_append_str(calls, "}}");
    rf_buf_free(&args);
    *any_call = true;
    return true;
}

static bool write_assistant_blocks(const struct rf_json *content, struct rf_buf *out, bool *emitted,
                                   char *err, size_t err_size)
{
    struct rf_buf text = {0};
    struct rf_buf thinking = {0};
    struct rf_buf calls = {0};
    bool any_call = false;
    bool ok = true;
    for (const struct rf_json *blk = content->first; blk != nullptr && ok; blk = blk->next) {
        if (blk->type != RF_JSON_OBJECT) {
            continue;
        }
        const struct rf_json *tp = rf_json_get(blk, "type");
        if (rf_srv_text_is(tp, "text")) {
            const struct rf_json *t = rf_json_get(blk, "text");
            if (is_str(t)) {
                rf_buf_append(&text, t->text, t->length);
            }
        } else if (rf_srv_text_is(tp, "thinking")) {
            const struct rf_json *t = rf_json_get(blk, "thinking");
            if (is_str(t)) {
                rf_buf_append(&thinking, t->text, t->length);
            }
        } else if (rf_srv_text_is(tp, "tool_use")) {
            ok = append_assistant_tool_use(blk, &calls, &any_call, err, err_size);
        }
    }
    if (ok) {
        if (*emitted) {
            rf_buf_append_char(out, ',');
        }
        rf_buf_append_str(out, "{\"role\":\"assistant\",\"content\":");
        if (text.length > 0 || !any_call) {
            rf_json_write_string(out, rf_buf_str(&text), text.length);
        } else {
            rf_buf_append_str(out, "null");
        }
        if (thinking.length > 0) {
            rf_buf_append_str(out, ",\"reasoning_content\":");
            rf_json_write_string(out, rf_buf_str(&thinking), thinking.length);
        }
        if (any_call) {
            rf_buf_append_str(out, ",\"tool_calls\":[");
            rf_buf_append(out, rf_buf_str(&calls), calls.length);
            rf_buf_append_char(out, ']');
        }
        rf_buf_append_char(out, '}');
        *emitted = true;
    }
    rf_buf_free(&text);
    rf_buf_free(&thinking);
    rf_buf_free(&calls);
    return ok;
}

static bool write_translated_messages(const struct rf_json *req, struct rf_buf *out, char *err,
                                      size_t err_size)
{
    const struct rf_json *msgs = rf_json_get(req, "messages");
    if (msgs == nullptr || msgs->type != RF_JSON_ARRAY || msgs->count == 0) {
        (void)snprintf(err, err_size, "messages must be a non-empty array");
        return false;
    }
    rf_buf_append_str(out, "\"messages\":[");
    bool emitted = false;
    const struct rf_json *sys = rf_json_get(req, "system");
    if (sys != nullptr && sys->type != RF_JSON_NULL) {
        struct rf_buf stxt = {0};
        if (!flatten_text_blocks(sys, &stxt)) {
            rf_buf_free(&stxt);
            (void)snprintf(err, err_size, "system must be a string or array of text blocks");
            return false;
        }
        rf_buf_append_str(out, "{\"role\":\"system\",\"content\":");
        rf_json_write_string(out, rf_buf_str(&stxt), stxt.length);
        rf_buf_append_char(out, '}');
        rf_buf_free(&stxt);
        emitted = true;
    }
    for (const struct rf_json *m = msgs->first; m != nullptr; m = m->next) {
        const struct rf_json *role = rf_json_get(m, "role");
        const struct rf_json *content = rf_json_get(m, "content");
        if (m->type != RF_JSON_OBJECT || !is_str(role) || content == nullptr) {
            (void)snprintf(err, err_size, "each message must have role and content");
            return false;
        }
        if (is_str(content)) {
            if (emitted) {
                rf_buf_append_char(out, ',');
            }
            rf_buf_append_str(out, "{\"role\":");
            rf_json_write_string(out, role->text, role->length);
            rf_buf_append_str(out, ",\"content\":");
            rf_json_write_string(out, content->text, content->length);
            rf_buf_append_char(out, '}');
            emitted = true;
        } else if (content->type == RF_JSON_ARRAY) {
            const bool ok = rf_srv_text_is(role, "assistant")
                                ? write_assistant_blocks(content, out, &emitted, err, err_size)
                                : write_user_blocks(content, out, &emitted, err, err_size);
            if (!ok) {
                return false;
            }
        } else {
            (void)snprintf(err, err_size, "message content must be a string or array");
            return false;
        }
    }
    rf_buf_append_char(out, ']');
    return true;
}

static bool write_translated_tool_choice(const struct rf_json *tc, struct rf_buf *out,
                                         bool *drop_tools, char *err, size_t err_size)
{
    if (tc == nullptr || tc->type == RF_JSON_NULL) {
        return true;
    }
    if (tc->type != RF_JSON_OBJECT) {
        (void)snprintf(err, err_size, "tool_choice must be an object");
        return false;
    }
    const struct rf_json *tp = rf_json_get(tc, "type");
    if (rf_srv_text_is(tp, "auto")) {
        rf_buf_append_str(out, ",\"tool_choice\":\"auto\"");
    } else if (rf_srv_text_is(tp, "any")) {
        rf_buf_append_str(out, ",\"tool_choice\":\"required\"");
    } else if (rf_srv_text_is(tp, "none")) {
        *drop_tools = true;
        rf_buf_append_str(out, ",\"tool_choice\":\"none\"");
    } else if (rf_srv_text_is(tp, "tool")) {
        const struct rf_json *nm = rf_json_get(tc, "name");
        if (!is_str(nm) || nm->length == 0) {
            (void)snprintf(err, err_size, "tool_choice of type tool requires name");
            return false;
        }
        rf_buf_append_str(out, ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":");
        rf_json_write_string(out, nm->text, nm->length);
        rf_buf_append_str(out, "}}");
    } else {
        (void)snprintf(err, err_size, "tool_choice.type must be auto, any, none, or tool");
        return false;
    }
    return true;
}

static bool write_translated_tools(const struct rf_json *req, struct rf_buf *out, char *err,
                                   size_t err_size)
{
    const struct rf_json *tools = rf_json_get(req, "tools");
    bool drop_tools = false;
    if (!write_translated_tool_choice(rf_json_get(req, "tool_choice"), out, &drop_tools, err,
                                      err_size)) {
        return false;
    }
    if (tools == nullptr || tools->type == RF_JSON_NULL || drop_tools) {
        return true;
    }
    if (tools->type != RF_JSON_ARRAY) {
        (void)snprintf(err, err_size, "tools must be an array");
        return false;
    }
    rf_buf_append_str(out, ",\"tools\":[");
    bool first = true;
    for (const struct rf_json *t = tools->first; t != nullptr; t = t->next) {
        const struct rf_json *nm = rf_json_get(t, "name");
        if (t->type != RF_JSON_OBJECT || !is_str(nm) || nm->length == 0) {
            (void)snprintf(err, err_size, "each tool must be an object with name");
            return false;
        }
        if (!first) {
            rf_buf_append_char(out, ',');
        }
        first = false;
        rf_buf_append_str(out, "{\"type\":\"function\",\"function\":{\"name\":");
        rf_json_write_string(out, nm->text, nm->length);
        const struct rf_json *desc = rf_json_get(t, "description");
        if (is_str(desc)) {
            rf_buf_append_str(out, ",\"description\":");
            rf_json_write_string(out, desc->text, desc->length);
        }
        const struct rf_json *schema = rf_json_get(t, "input_schema");
        if (schema != nullptr && schema->type == RF_JSON_OBJECT) {
            rf_buf_append_str(out, ",\"parameters\":");
            append_json_val(out, schema);
        }
        rf_buf_append_str(out, "}}");
    }
    rf_buf_append_char(out, ']');
    return true;
}

static bool write_translated_thinking(const struct rf_json *req, struct rf_buf *out, char *err,
                                      size_t err_size)
{
    const struct rf_json *th = rf_json_get(req, "thinking");
    if (th == nullptr || th->type == RF_JSON_NULL) {
        return true;
    }
    if (th->type != RF_JSON_OBJECT) {
        (void)snprintf(err, err_size, "thinking must be an object");
        return false;
    }
    const struct rf_json *tp = rf_json_get(th, "type");
    if (rf_srv_text_is(tp, "disabled")) {
        rf_buf_append_str(out, ",\"reasoning\":{\"enabled\":false}");
        return true;
    }
    if (rf_srv_text_is(tp, "enabled")) {
        const struct rf_json *budget = rf_json_get(th, "budget_tokens");
        const char *effort = "high";
        if (budget != nullptr && budget->type == RF_JSON_NUMBER) {
            if (budget->number <= 2048.0) {
                effort = "low";
            } else if (budget->number > 16384.0) {
                effort = "max";
            }
        }
        rf_buf_printf(out, ",\"reasoning\":{\"effort\":\"%s\"}", effort);
        return true;
    }
    (void)snprintf(err, err_size, "thinking.type must be enabled or disabled");
    return false;
}

static bool translate_anthropic_request(const struct rf_json *req, struct rf_buf *out, char *err,
                                        size_t err_size)
{
    const struct rf_json *max_tok = rf_json_get(req, "max_tokens");
    if (max_tok == nullptr || max_tok->type != RF_JSON_NUMBER || max_tok->number < 1.0) {
        (void)snprintf(err, err_size, "max_tokens is required and must be a positive integer");
        return false;
    }
    rf_buf_append_char(out, '{');
    if (!write_translated_messages(req, out, err, err_size) ||
        !write_translated_tools(req, out, err, err_size) ||
        !write_translated_thinking(req, out, err, err_size)) {
        return false;
    }
    static const char *const passthrough[] = {"model", "max_tokens", "temperature", "top_p",
                                              "top_k", "stream",     "seed"};
    for (size_t i = 0; i < sizeof passthrough / sizeof passthrough[0]; i++) {
        const struct rf_json *v = rf_json_get(req, passthrough[i]);
        if (v != nullptr && v->type != RF_JSON_NULL) {
            rf_buf_printf(out, ",\"%s\":", passthrough[i]);
            append_json_val(out, v);
        }
    }
    const struct rf_json *stops = rf_json_get(req, "stop_sequences");
    if (stops != nullptr && stops->type != RF_JSON_NULL) {
        rf_buf_append_str(out, ",\"stop\":");
        append_json_val(out, stops);
    }
    rf_buf_append_char(out, '}');
    return !out->failed;
}

/* ---------------------------------------------------------------- response streaming & JSON */

enum msg_block_kind {
    BLK_NONE,
    BLK_THINKING,
    BLK_TEXT,
    BLK_TOOL
};

struct anthropic_msg {
    struct server *s;
    struct conn *c;
    struct params p;
    char id[48];
    struct rf_chat_stream out;
    struct rf_stop stop;
    struct rf_buf content;
    struct rf_buf reasoning;
    uint32_t head;
    uint32_t reply;
    uint32_t calls_sent;
    uint32_t block_index;
    enum msg_block_kind active_block;
    bool stream_started;
};

static const char *anthropic_stop_reason(const struct generation *g, bool tool_calls, bool stop_hit)
{
    if (g->length) {
        return "max_tokens";
    }
    if (tool_calls) {
        return "tool_use";
    }
    return stop_hit ? "stop_sequence" : "end_turn";
}

static void close_active_block(struct anthropic_msg *am)
{
    if (am->active_block == BLK_NONE) {
        return;
    }
    struct rf_buf b = {0};
    rf_buf_printf(&b, "{\"type\":\"content_block_stop\",\"index\":%u}", am->block_index);
    sse_named_event(am->c, "content_block_stop", &b);
    rf_buf_free(&b);
    am->block_index++;
    am->active_block = BLK_NONE;
}

static void open_text_or_think_block(struct anthropic_msg *am, enum msg_block_kind kind)
{
    if (am->active_block == kind) {
        return;
    }
    close_active_block(am);
    struct rf_buf b = {0};
    if (kind == BLK_THINKING) {
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_start\",\"index\":%u,"
                      "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}",
                      am->block_index);
    } else {
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_start\",\"index\":%u,"
                      "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
                      am->block_index);
    }
    sse_named_event(am->c, "content_block_start", &b);
    rf_buf_free(&b);
    am->active_block = kind;
}

static void emit_text_delta(struct anthropic_msg *am, enum msg_block_kind kind,
                            const struct rf_buf *text)
{
    if (text->length == 0) {
        return;
    }
    if (!am->p.stream) {
        rf_buf_append(kind == BLK_THINKING ? &am->reasoning : &am->content, rf_buf_str(text),
                      text->length);
        return;
    }
    open_text_or_think_block(am, kind);
    struct rf_buf b = {0};
    rf_buf_printf(&b,
                  "{\"type\":\"content_block_delta\",\"index\":%u,\"delta\":{\"type\":\"%s\","
                  "\"%s\":",
                  am->block_index, kind == BLK_THINKING ? "thinking_delta" : "text_delta",
                  kind == BLK_THINKING ? "thinking" : "text");
    rf_json_write_string(&b, rf_buf_str(text), text->length);
    rf_buf_append_str(&b, "}}");
    sse_named_event(am->c, "content_block_delta", &b);
    rf_buf_free(&b);
}

static void emit_tool_deltas(struct anthropic_msg *am)
{
    if (!am->p.stream) {
        return;
    }
    if (am->out.call_started) {
        close_active_block(am);
        struct rf_buf b = {0};
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_start\",\"index\":%u,"
                      "\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_%s_%u\",\"name\":",
                      am->block_index, am->id + 4, am->out.call_index);
        rf_json_write_string(&b, rf_buf_str(&am->out.call_name), am->out.call_name.length);
        rf_buf_append_str(&b, ",\"input\":{}}}");
        sse_named_event(am->c, "content_block_start", &b);
        rf_buf_free(&b);
        am->active_block = BLK_TOOL;
        am->out.call_started = false;
    }
    if (am->out.call_args.length > 0) {
        struct rf_buf b = {0};
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_delta\",\"index\":%u,"
                      "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                      am->block_index);
        rf_json_write_string(&b, rf_buf_str(&am->out.call_args), am->out.call_args.length);
        rf_buf_append_str(&b, "}}");
        sse_named_event(am->c, "content_block_delta", &b);
        rf_buf_free(&b);
        rf_buf_truncate(&am->out.call_args, 0);
    }
    for (; am->calls_sent < am->out.n_calls; am->calls_sent++) {
        const struct rf_chat_tool_call *call = &am->out.calls[am->calls_sent];
        close_active_block(am);
        struct rf_buf b = {0};
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_start\",\"index\":%u,"
                      "\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_%s_%u\",\"name\":",
                      am->block_index, am->id + 4, am->calls_sent);
        rf_json_write_string(&b, call->name, strlen(call->name));
        rf_buf_append_str(&b, ",\"input\":{}}}");
        sse_named_event(am->c, "content_block_start", &b);
        rf_buf_truncate(&b, 0);
        rf_buf_printf(&b,
                      "{\"type\":\"content_block_delta\",\"index\":%u,"
                      "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                      am->block_index);
        rf_json_write_string(&b, call->arguments, strlen(call->arguments));
        rf_buf_append_str(&b, "}}");
        sse_named_event(am->c, "content_block_delta", &b);
        rf_buf_free(&b);
        am->active_block = BLK_TOOL;
        close_active_block(am);
    }
}

static void flush_anthropic(struct anthropic_msg *am)
{
    struct rf_buf content = {0};
    rf_stop_feed(&am->stop, rf_buf_str(&am->out.content), am->out.content.length, &content);
    rf_buf_truncate(&am->out.content, 0);
    emit_text_delta(am, BLK_THINKING, &am->out.reasoning);
    rf_buf_truncate(&am->out.reasoning, 0);
    emit_text_delta(am, BLK_TEXT, &content);
    rf_buf_free(&content);
    emit_tool_deltas(am);
}

static bool msg_token(void *ctx, int32_t token)
{
    struct anthropic_msg *am = ctx;
    char bytes[512];
    size_t n = rf_vocab_decode(&am->s->m->e.tokenizer.vocab, token, bytes, sizeof bytes);
    n = n < sizeof bytes ? n : sizeof bytes;
    rf_chat_stream_token(&am->out, token, bytes, n);
    flush_anthropic(am);
    return !am->out.done && !am->stop.hit && !am->c->gone;
}

static void send_anthropic_json(struct anthropic_msg *am, const struct generation *g)
{
    const bool calls = am->out.n_calls > 0;
    struct rf_buf b = {0};
    rf_buf_printf(&b,
                  "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", am->id);
    rf_json_write_string(&b, am->s->m->id, strlen(am->s->m->id));
    rf_buf_append_str(&b, ",\"content\":[");
    bool any = false;
    if (am->reasoning.length > 0) {
        rf_buf_append_str(&b, "{\"type\":\"thinking\",\"thinking\":");
        rf_json_write_string(&b, rf_buf_str(&am->reasoning), am->reasoning.length);
        rf_buf_append_char(&b, '}');
        any = true;
    }
    if (am->content.length > 0 || (!any && !calls)) {
        if (any) {
            rf_buf_append_char(&b, ',');
        }
        rf_buf_append_str(&b, "{\"type\":\"text\",\"text\":");
        rf_json_write_string(&b, rf_buf_str(&am->content), am->content.length);
        rf_buf_append_char(&b, '}');
        any = true;
    }
    for (uint32_t i = 0; i < am->out.n_calls; i++) {
        if (any) {
            rf_buf_append_char(&b, ',');
        }
        any = true;
        const struct rf_chat_tool_call *call = &am->out.calls[i];
        rf_buf_printf(&b, "{\"type\":\"tool_use\",\"id\":\"toolu_%s_%u\",\"name\":", am->id + 4, i);
        rf_json_write_string(&b, call->name, strlen(call->name));
        rf_buf_append_str(&b, ",\"input\":");
        /* arguments is compact valid JSON object text; fall back to {} if malformed */
        struct rf_json_doc adoc;
        if (rf_json_parse(call->arguments, strlen(call->arguments), &adoc, nullptr, 0)) {
            rf_buf_append_str(&b, call->arguments);
            rf_json_free(&adoc);
        } else {
            rf_buf_append_str(&b, "{}");
        }
        rf_buf_append_char(&b, '}');
    }
    const char *reason = anthropic_stop_reason(g, calls, am->stop.hit);
    rf_buf_printf(&b,
                  "],\"stop_reason\":\"%s\",\"stop_sequence\":null,"
                  "\"usage\":{\"input_tokens\":%u,\"cache_read_input_tokens\":%u,"
                  "\"output_tokens\":%u}}",
                  reason, g->n_prompt - g->n_reused, g->n_reused, g->n_generated);
    rf_srv_send_response(am->c, 200, "application/json", &b, true);
    rf_buf_free(&b);
}

static void send_message_start(struct anthropic_msg *am, uint32_t n_prompt)
{
    struct rf_buf b = {0};
    rf_buf_printf(&b,
                  "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\",\"type\":\"message\","
                  "\"role\":\"assistant\",\"content\":[],\"model\":",
                  am->id);
    rf_json_write_string(&b, am->s->m->id, strlen(am->s->m->id));
    rf_buf_printf(&b,
                  ",\"stop_reason\":null,\"stop_sequence\":null,"
                  "\"usage\":{\"input_tokens\":%u,\"output_tokens\":0}}}",
                  n_prompt);
    sse_named_event(am->c, "message_start", &b);
    rf_buf_free(&b);
}

static void send_message_stop(struct anthropic_msg *am, const struct generation *g)
{
    close_active_block(am);
    const bool has_calls = am->out.n_calls > 0 || am->out.n_streamed > 0;
    const char *reason = anthropic_stop_reason(g, has_calls, am->stop.hit);
    struct rf_buf b = {0};
    rf_buf_printf(&b,
                  "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\","
                  "\"stop_sequence\":null},\"usage\":{\"input_tokens\":%u,"
                  "\"cache_read_input_tokens\":%u,\"output_tokens\":%u}}",
                  reason, g->n_prompt - g->n_reused, g->n_reused, g->n_generated);
    sse_named_event(am->c, "message_delta", &b);
    rf_buf_truncate(&b, 0);
    rf_buf_append_str(&b, "{\"type\":\"message_stop\"}");
    sse_named_event(am->c, "message_stop", &b);
    rf_buf_free(&b);
}

static void anthropic_finish_cb(void *ctx, const struct generation *g, bool ok, bool keep_alive)
{
    struct anthropic_msg *am = ctx;
    rf_chat_stream_finish(&am->out);
    flush_anthropic(am);
    struct rf_buf rest = {0};
    rf_stop_flush(&am->stop, &rest);
    emit_text_delta(am, BLK_TEXT, &rest);
    rf_buf_free(&rest);

    const char *failure = nullptr;
    if (!ok) {
        failure = "the forward pass failed";
    } else if (am->out.failed) {
        failure = "out of memory";
    }
    if (failure != nullptr && am->p.stream) {
        stream_anthropic_error(am->c, failure);
    } else if (failure != nullptr) {
        send_anthropic_error(am->c, 500, "api_error", failure, keep_alive);
    } else if (am->p.stream) {
        send_message_stop(am, g);
    } else {
        send_anthropic_json(am, g);
    }
    rf_srv_log_generation(
        "messages", g,
        anthropic_stop_reason(g, am->out.n_calls > 0 || am->out.n_streamed > 0, am->stop.hit), ok,
        am->c);
    rf_chat_stream_free(&am->out);
    rf_stop_free(&am->stop);
    rf_buf_free(&am->content);
    rf_buf_free(&am->reasoning);
    free(am);
}

static bool render_anthropic_prompt(struct server *s, struct conn *c, const struct rf_json *root,
                                    const struct params *p, struct rf_constraint **constraint,
                                    uint32_t marks[2], uint32_t *n_prompt, bool *stream_started,
                                    bool *cancelled, char *message, size_t message_size,
                                    int *status)
{
    struct rf_chat_prompt prompt = {.allow_images = s->m->e.vision, .allow_videos = s->m->e.video};
    bool ok = rf_chat_render(s->m->e.specials.format, root, &prompt, message, message_size);
    if (ok) {
        ok = rf_srv_build_chat_constraint(s, root, &prompt, constraint, message, message_size);
    }
    if (ok) {
        size_t n_images = 0;
        (void)rf_chat_prompt_images(&prompt, &n_images);
        if (n_images > 0) {
            ok = rf_srv_prepare_chat_multimodal(s, c, p, &prompt, marks, n_prompt, stream_started,
                                                cancelled, message, message_size, status);
        } else {
            size_t n_plain = 0;
            const struct rf_span *plain = rf_chat_prompt_plain(&prompt, &n_plain);
            const size_t cuts[2] = {prompt.head_end, prompt.reply_start};
            ok = rf_srv_tokenize_prompt(s, rf_buf_str(&prompt.text), prompt.text.length, plain,
                                        n_plain, cuts, marks, n_prompt, message, message_size,
                                        status);
        }
    }
    rf_chat_prompt_free(&prompt);
    return ok;
}

bool rf_srv_handle_messages(struct server *s, struct conn *c, struct rf_json_doc *in_doc,
                            bool *keep_alive)
{
    const struct rf_json *req = in_doc->root;
    struct rf_buf translated = {0};
    char message[256] = "";
    if (!translate_anthropic_request(req, &translated, message, sizeof message)) {
        rf_buf_free(&translated);
        send_anthropic_error(c, 400, "invalid_request_error",
                             message[0] != '\0' ? message : "invalid messages request",
                             *keep_alive);
        return false;
    }
    struct rf_json_doc doc;
    if (!rf_json_parse(rf_buf_str(&translated), translated.length, &doc, message, sizeof message)) {
        rf_buf_free(&translated);
        send_anthropic_error(c, 500, "api_error", message[0] != '\0' ? message : "out of memory",
                             *keep_alive);
        return false;
    }
    rf_buf_free(&translated);

    struct params p;
    const char *error = nullptr;
    if (!rf_srv_read_params(s, doc.root, &p, &error)) {
        rf_json_free(&doc);
        send_anthropic_error(c, 400, "invalid_request_error", error, *keep_alive);
        return false;
    }

    struct rf_constraint *constraint = nullptr;
    uint32_t n_prompt = 0;
    uint32_t marks[2] = {0, 0};
    bool stream_started = false;
    bool cancelled = false;
    int status = 400;
    rf_srv_clear_req_images(s->m);

    if (!render_anthropic_prompt(s, c, doc.root, &p, &constraint, marks, &n_prompt, &stream_started,
                                 &cancelled, message, sizeof message, &status)) {
        rf_constraint_free(constraint);
        rf_srv_clear_req_images(s->m);
        rf_json_free(&doc);
        if (cancelled) {
            *keep_alive = false;
        } else if (stream_started) {
            stream_anthropic_error(c, message);
            *keep_alive = false;
        } else {
            send_anthropic_error(c, status, status < 500 ? "invalid_request_error" : "api_error",
                                 message, *keep_alive);
        }
        return false;
    }

    struct anthropic_msg *am = calloc(1, sizeof *am);
    struct active_req *ar = calloc(1, sizeof *ar);
    if (am == nullptr || ar == nullptr ||
        !rf_sampler_init(&ar->g.sampler, s->m->e.vocab, p.sample, p.seed)) {
        free(am);
        free(ar);
        rf_constraint_free(constraint);
        rf_srv_clear_req_images(s->m);
        rf_json_free(&doc);
        if (stream_started) {
            stream_anthropic_error(c, "out of memory");
            *keep_alive = false;
        } else {
            send_anthropic_error(c, 500, "api_error", "out of memory", *keep_alive);
        }
        return false;
    }
    *am = (struct anthropic_msg){.s = s,
                                 .c = c,
                                 .p = p,
                                 .head = marks[0],
                                 .reply = marks[1],
                                 .stream_started = stream_started};
    am->stop = (struct rf_stop){.words = am->p.stop, .n_words = am->p.n_stop};
    (void)snprintf(am->id, sizeof am->id, "msg_%llx%llx", (unsigned long long)time(nullptr),
                   (unsigned long long)s->requests);
    rf_chat_stream_init(&am->out, &s->m->e.specials, doc.root);
    if (am->p.stream) {
        am->out.stream_calls = true;
        if (!am->stream_started) {
            rf_srv_stream_start(am->c);
        }
        send_message_start(am, n_prompt);
        *keep_alive = false;
    }
    ar->s = s;
    ar->m = s->m;
    ar->c = c;
    ar->keep_alive = *keep_alive;
    ar->on_finish = anthropic_finish_cb;
    ar->ctx = am;
    ar->g.stream = am->p.stream;
    ar->g.chat = true;
    ar->g.n_prompt = n_prompt;
    ar->g.head = am->head;
    ar->g.reply = am->reply;
    ar->g.max_tokens = am->p.max_tokens;
    ar->g.constraint = constraint;
    ar->g.on_token = msg_token;
    ar->g.ctx = am;
    /* Translated doc owns strings referenced by am->p.stop and am->out.tools; in_doc can be freed.
     */
    rf_srv_sched_set_active_doc(ar, doc);
    rf_json_free(in_doc);
    *in_doc = (struct rf_json_doc){0};
    rf_srv_sched_submit(s, ar);
    return true;
}

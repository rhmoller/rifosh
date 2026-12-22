/*
 * NemoChonk's chat format (rf_chat.h): llama.cpp's mistralai-NemoChonk.jinja written out by
 * hand, and the parser of the model's answers. The template's Jinja is quoted where a step
 * follows it closely.
 */
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_internal.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers */

/* {{ v | tojson }}: json.dumps(v, ensure_ascii=False). */
static void tojson(struct rf_buf *out, const struct rf_json *v)
{
    rf_json_write(out, v, (struct rf_json_style){0});
}

/* The text of string s, the request's own, into the prompt. */
static void append_plain(struct rf_chat_prompt *p, const struct rf_json *s)
{
    const size_t from = plain_begin(p);
    rf_buf_append(&p->text, s->text, s->length);
    rf_chat_plain_end(p, from);
}

/* Python's `a == b` for the scalars a client sends as ids. */
static bool same_value(const struct rf_json *a, const struct rf_json *b)
{
    if (a == nullptr || b == nullptr || a->type != b->type) {
        return false;
    }
    if (a->type == RF_JSON_STRING) {
        return a->length == b->length && memcmp(a->text, b->text, a->length) == 0;
    }
    return a->type == RF_JSON_NUMBER && a->number == b->number;
}

static bool same_role(const struct rf_json *a, const struct rf_json *b)
{
    return a != nullptr && b != nullptr && is_string(rf_json_get(a, "role")) &&
           same_value(rf_json_get(a, "role"), rf_json_get(b, "role"));
}

/* The message after m if it has m's role: the next of a run of messages of one role. */
static const struct rf_json *next_of_run(const struct rf_json *m)
{
    return same_role(m, m->next) ? m->next : nullptr;
}

/* The tool calls of the assistant run that starts at a message (the template's ns.calls), one
 * after another: next_call gives each, then null. */
struct calls {
    const struct rf_json *message; /* the next message to take calls from */
    const struct rf_json *call;
};

static const struct rf_json *next_call(struct calls *c)
{
    if (c->call != nullptr) {
        c->call = c->call->next;
    }
    while (c->call == nullptr && c->message != nullptr) {
        const struct rf_json *list = rf_json_get(c->message, "tool_calls");
        c->call = truthy(list) && list->type == RF_JSON_ARRAY ? list->first : nullptr;
        c->message = next_of_run(c->message);
    }
    return c->call;
}

/* A template variable: top level, or in chat_template_kwargs as llama.cpp's server takes it. */
static const struct rf_json *setting(const struct rf_json *request, const char *key)
{
    const struct rf_json *v = rf_json_get(request, key);
    return v != nullptr ? v : rf_json_get(rf_json_get(request, "chat_template_kwargs"), key);
}

/* ---------------------------------------------------------------- content */

/* The template's state across messages: namespace(first_user, calls, results, text). */
struct state {
    bool first_user;
    bool text; /* the run of messages of one role has had text: the next is set off */
    const struct rf_json *calls_from;   /* the last assistant run, whose calls are ns.calls */
    const struct rf_json *results_from; /* this run of tool results */
    size_t head_end;
    struct rf_span closer; /* the last [/INST] or [/TOOL_RESULTS] written */
};

/* A message's closing tag, which the prompt may end with. */
static void close_with(struct rf_chat_prompt *p, struct state *st, const char *tag)
{
    st->closer.start = p->text.length;
    rf_buf_append_str(&p->text, tag);
    st->closer.size = p->text.length - st->closer.start;
}

/* A part of a list content: text (after sep, the first), or an assistant's thinking. */
static bool content_part(struct rf_chat_prompt *p, const struct rf_json *part, bool assistant,
                         bool can_image, const char **sep, bool *text, char *error,
                         size_t error_size)
{
    const struct rf_json *type = rf_json_get(part, "type");
    if (string_is(type, "text")) {
        const struct rf_json *t = rf_json_get(part, "text");
        if (!truthy(t)) {
            return true;
        }
        if (!is_string(t)) {
            return fail(error, error_size, "a text part's text must be a string");
        }
        rf_buf_append_str(&p->text, *sep);
        append_plain(p, t);
        *sep = "";
        *text = true;
        return true;
    }
    if (string_is(type, "image_url")) {
        if (!can_image) {
            return fail(error, error_size, "images are only supported in user and tool messages");
        }
        if (!rf_chat_image_url(p, part, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "[IMG_END]");
        *sep = "";
        *text = false;
        return true;
    }
    if (string_is(type, "image")) {
        return fail(error, error_size, "images must use image_url with a base64 data: URI");
    }
    if (!string_is(type, "thinking") || !assistant) {
        return fail(error, error_size, "Unsupported content part");
    }
    const struct rf_json *thinking = rf_json_get(part, "thinking");
    const struct rf_json *closed = rf_json_get(part, "closed");
    if (!is_string(thinking)) {
        return fail(error, error_size, "a thinking part's thinking must be a string");
    }
    rf_buf_append_str(&p->text, "[THINK]");
    append_plain(p, thinking);
    *sep = "";
    *text = false;
    if (closed == nullptr || truthy(closed)) { /* part.closed is not defined or part.closed */
        rf_buf_append_str(&p->text, "[/THINK]");
    }
    return true;
}

/* The content macro: the message's content, a string or a list of parts, after "\n\n" if the
 * run had text before. User and tool messages may carry image_url parts (followed by [IMG_END]). */
static bool content(struct rf_chat_prompt *p, const struct rf_json *m, bool *text, char *error,
                    size_t error_size)
{
    const struct rf_json *c = rf_json_get(m, "content");
    const struct rf_json *role = rf_json_get(m, "role");
    const bool assistant = string_is(role, "assistant");
    const bool can_image = string_is(role, "user") || string_is(role, "tool");
    const char *sep = *text ? "\n\n" : "";
    if (is_string(c) && c->length > 0) {
        rf_buf_append_str(&p->text, sep);
        append_plain(p, c);
        *text = true;
        return true;
    }
    if (!truthy(c) || is_string(c)) {
        return true;
    }
    if (c->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "message content must be a string or a list of parts");
    }
    for (const struct rf_json *part = c->first; part != nullptr; part = part->next) {
        if (!content_part(p, part, assistant, can_image, &sep, text, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* ---------------------------------------------------------------- the first user message */

/* [AVAILABLE_TOOLS][{"type": "function", "function": {"name": ..., "description": ...,
 * "parameters": ...}}, ...][/AVAILABLE_TOOLS], the tools' own JSON marked plain. */
static bool render_tools(const struct rf_json *tools, struct rf_chat_prompt *p, char *error,
                         size_t error_size)
{
    struct rf_buf *out = &p->text;
    if (tools->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tools must be an array");
    }
    rf_buf_append_str(out, "[AVAILABLE_TOOLS][");
    const size_t from = plain_begin(p);
    for (const struct rf_json *tool = tools->first; tool != nullptr; tool = tool->next) {
        const struct rf_json *fn = rf_json_get(tool, "function");
        const struct rf_json *name = rf_json_get(fn, "name");
        const struct rf_json *description = rf_json_get(fn, "description");
        const struct rf_json *parameters = rf_json_get(fn, "parameters");
        if (name == nullptr) {
            return fail(error, error_size, "a tool has no function name");
        }
        if (tool != tools->first) {
            rf_buf_append_str(out, ", ");
        }
        rf_buf_append_str(out, "{\"type\": \"function\", \"function\": {\"name\": ");
        tojson(out, name);
        rf_buf_append_str(out, ", \"description\": ");
        if (truthy(description)) {
            tojson(out, description);
        } else {
            rf_buf_append_str(out, "\"\"");
        }
        rf_buf_append_str(out, ", \"parameters\": ");
        if (truthy(parameters)) {
            tojson(out, parameters);
        } else {
            rf_buf_append_str(out, "{}");
        }
        rf_buf_append_str(out, "}}");
    }
    rf_chat_plain_end(p, from);
    rf_buf_append_str(out, "][/AVAILABLE_TOOLS]");
    return true;
}

/* `reasoning_effort | default('high', true)`, which must be low, high or max; OpenAI's other
 * names are taken as their nearest (none and minimal as low, medium as high, xhigh as max). */
static const char *effort_name(const struct rf_json *v)
{
    static const char *const names[][2] = {{"low", "low"},  {"high", "high"},   {"max", "max"},
                                           {"none", "low"}, {"minimal", "low"}, {"medium", "high"},
                                           {"xhigh", "max"}};
    if (!truthy(v)) {
        return "high";
    }
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (string_is(v, names[i][0])) {
            return names[i][1];
        }
    }
    return nullptr;
}

/* What the first user message writes before itself: the tools and the model's settings. */
static bool first_user(const struct rf_json *request, struct rf_chat_prompt *p, char *error,
                       size_t error_size)
{
    const struct rf_json *tools = rf_json_get(request, "tools");
    if (truthy(tools) && !render_tools(tools, p, error, error_size)) {
        return false;
    }
    const char *effort = effort_name(rf_chat_reasoning_effort(request));
    if (effort == nullptr) {
        return fail(error, error_size, "reasoning_effort must be low, high or max");
    }
    rf_buf_append_str(&p->text, "[MODEL_SETTINGS]{\"reasoning_effort\": \"");
    rf_buf_append_str(&p->text, effort);
    rf_buf_append_str(&p->text, "\"}[/MODEL_SETTINGS]");
    return true;
}

/* ---------------------------------------------------------------- tool calls and results */

/* [TOOL_CALLS]NAME[ARGS]ARGUMENTS: `call.function.arguments or {}`, a string as it is, else
 * tojson. A string the client sends is JSON text, parsed first as llama.cpp's server does. */
static bool render_call(const struct rf_json *call, struct rf_chat_prompt *p, char *error,
                        size_t error_size)
{
    const struct rf_json *fn = rf_json_get(call, "function");
    const struct rf_json *name = rf_json_get(fn, "name");
    const struct rf_json *args = rf_json_get(fn, "arguments");
    if (fn == nullptr || !is_string(name)) {
        return fail(error, error_size, "a tool call's function name must be a string");
    }
    struct rf_json_doc parsed = {0};
    if (is_string(args) && args->length > 0) {
        if (!rf_json_parse(args->text, args->length, &parsed, nullptr, 0)) {
            return fail(error, error_size, "tool call arguments are not valid JSON");
        }
        args = parsed.root;
    }
    rf_buf_append_str(&p->text, "[TOOL_CALLS]");
    append_plain(p, name);
    rf_buf_append_str(&p->text, "[ARGS]");
    const size_t from = plain_begin(p);
    if (!truthy(args)) {
        rf_buf_append_str(&p->text, "{}");
    } else if (is_string(args)) {
        rf_buf_append(&p->text, args->text, args->length);
    } else {
        tojson(&p->text, args);
    }
    rf_chat_plain_end(p, from);
    rf_json_free(&parsed);
    return true;
}

/* [TOOL_RESULTS]CONTENT[/TOOL_RESULTS], the content on its own (a fresh namespace). */
static bool render_result(const struct rf_json *result, struct state *st, struct rf_chat_prompt *p,
                          char *error, size_t error_size)
{
    bool text = false;
    rf_buf_append_str(&p->text, "[TOOL_RESULTS]");
    if (!content(p, result, &text, error, error_size)) {
        return false;
    }
    close_with(p, st, "[/TOOL_RESULTS]");
    return true;
}

/* Whether a tool result's id is that of one of the calls. */
static bool answers_a_call(const struct state *st, const struct rf_json *rid)
{
    struct calls c = {.message = st->calls_from};
    for (const struct rf_json *call = next_call(&c); call != nullptr; call = next_call(&c)) {
        if (same_value(rf_json_get(call, "id"), rid)) {
            return true;
        }
    }
    return false;
}

/* The run of tool results, by the order of the calls' ids, then those that answer none. */
static bool render_results(struct state *st, struct rf_chat_prompt *p, char *error,
                           size_t error_size)
{
    struct calls c = {.message = st->calls_from};
    for (const struct rf_json *call = next_call(&c); call != nullptr; call = next_call(&c)) {
        const struct rf_json *id = rf_json_get(call, "id"); /* {% for id in ids if id %} */
        for (const struct rf_json *r = truthy(id) ? st->results_from : nullptr; r != nullptr;
             r = next_of_run(r)) {
            if (same_value(rf_json_get(r, "tool_call_id"), id) &&
                !render_result(r, st, p, error, error_size)) {
                return false;
            }
        }
    }
    for (const struct rf_json *r = st->results_from; r != nullptr; r = next_of_run(r)) {
        const struct rf_json *rid = rf_json_get(r, "tool_call_id");
        if (!(truthy(rid) && answers_a_call(st, rid)) &&
            !render_result(r, st, p, error, error_size)) {
            return false;
        }
    }
    st->calls_from = nullptr;
    return true;
}

/* ---------------------------------------------------------------- messages */

static bool render_assistant(const struct rf_json *m, bool first, bool last, struct state *st,
                             struct rf_chat_prompt *p, char *error, size_t error_size)
{
    const struct rf_json *reasoning = rf_json_get(m, "reasoning_content");
    if (truthy(reasoning)) {
        if (!is_string(reasoning)) {
            return fail(error, error_size, "reasoning_content must be a string");
        }
        rf_buf_append_str(&p->text, "[THINK]");
        append_plain(p, reasoning);
        rf_buf_append_str(&p->text, "[/THINK]");
        st->text = false;
    }
    if (!content(p, m, &st->text, error, error_size)) {
        return false;
    }
    if (first) {
        st->calls_from = m;
    }
    const struct rf_json *calls = rf_json_get(m, "tool_calls");
    if (truthy(calls) && calls->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tool_calls must be an array");
    }
    if (!last) {
        return true;
    }
    struct calls c = {.message = st->calls_from};
    for (const struct rf_json *call = next_call(&c); call != nullptr; call = next_call(&c)) {
        if (!render_call(call, p, error, error_size)) {
            return false;
        }
    }
    if (!truthy(rf_json_get(m, "prefix"))) {
        rf_buf_append_str(&p->text, "</s>");
    }
    return true;
}

static bool render_message(const struct rf_json *request, const struct rf_json *m, bool first,
                           bool last, struct state *st, struct rf_chat_prompt *p, char *error,
                           size_t error_size)
{
    const struct rf_json *role = rf_json_get(m, "role");
    if (first || string_is(role, "system")) {
        st->text = false;
    }
    if (string_is(role, "system")) {
        rf_buf_append_str(&p->text, "[SYSTEM_PROMPT]");
        if (!content(p, m, &st->text, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "[/SYSTEM_PROMPT]");
        return true;
    }
    if (string_is(role, "user")) {
        if (st->first_user) {
            st->first_user = false;
            if (!first_user(request, p, error, error_size)) {
                return false;
            }
        }
        if (first) {
            if (st->head_end == SIZE_MAX) {
                st->head_end = p->text.length;
            }
            rf_buf_append_str(&p->text, "[INST]");
        }
        if (!content(p, m, &st->text, error, error_size)) {
            return false;
        }
        if (last) {
            close_with(p, st, "[/INST]");
        }
        return true;
    }
    if (string_is(role, "assistant")) {
        return render_assistant(m, first, last, st, p, error, error_size);
    }
    if (string_is(role, "tool")) {
        if (first) {
            st->results_from = m;
        }
        return !last || render_results(st, p, error, error_size);
    }
    return fail(error, error_size, "Unsupported role");
}

static bool nemochonk_render(const struct rf_json *request, struct rf_chat_prompt *p, char *error,
                             size_t error_size)
{
    const struct rf_json *messages = rf_json_get(request, "messages");
    if (messages == nullptr || messages->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "messages must be an array");
    }
    const struct rf_json *schema = setting(request, "json_schema");
    if (schema != nullptr && schema->type != RF_JSON_NULL) {
        return fail(error, error_size, "json_schema is not supported");
    }
    struct state st = {.first_user = true, .head_end = SIZE_MAX};
    rf_buf_append_str(&p->text, "<s>");
    bool ok = true;
    const struct rf_json *prev = nullptr;
    for (const struct rf_json *m = messages->first; m != nullptr && ok; prev = m, m = m->next) {
        const bool first = !same_role(prev, m);
        const bool last = !same_role(m->next, m);
        ok = render_message(request, m, first, last, &st, p, error, error_size);
    }
    /* a new conversation with the same system prompt and tools shares what comes before the
     * first [INST]. The model opens its turn with no header of its own: the reply starts
     * before the tag that closes the prompt, so that the same prompt again has a token to
     * run from there. */
    p->head_end = st.head_end != SIZE_MAX ? st.head_end : p->text.length;
    const bool closed = st.closer.size > 0 && st.closer.start + st.closer.size == p->text.length;
    p->reply_start = closed ? st.closer.start : p->text.length;
    const bool failed = p->text.failed || p->plain.failed;
    if (ok && failed) {
        return fail(error, error_size, "out of memory");
    }
    return ok;
}

/* ---------------------------------------------------------------- the output stream */

enum {
    TEXT,  /* content */
    THINK, /* reasoning, after [THINK] */
    NAME,  /* a tool's name, after [TOOL_CALLS] */
    ARGS,  /* its arguments' JSON, after [ARGS] */
};

/* The call read so far: its arguments a JSON object, a call; anything else is shown as content,
 * as it came. Without the memory to read it, the stream fails. */
static void end_call(struct rf_chat_stream *s)
{
    if (s->call_open) {
        rf_utf8_drain(&s->pending, &s->call_args, true);
        if (s->pending.failed || s->call_args.failed) {
            s->failed = true;
        }
        s->call_open = false;
        s->call_sub = 0;
        rf_buf_truncate(&s->name, 0);
        rf_buf_truncate(&s->json, 0);
        rf_buf_truncate(&s->pending, 0);
        return;
    }
    struct rf_buf text = {0};
    rf_utf8_drain(&s->json, &text, true);
    struct rf_json_doc doc;
    const bool parsed =
        s->state == ARGS && rf_json_parse(rf_buf_str(&text), text.length, &doc, nullptr, 0);
    if (s->state == ARGS && !parsed && doc.out_of_memory) {
        s->failed = true;
    }
    if (parsed && doc.root->type == RF_JSON_OBJECT && s->n_calls < RF_CHAT_MAX_TOOL_CALLS) {
        struct rf_buf args = {0};
        rf_json_write(&args, doc.root, (struct rf_json_style){.compact = true});
        rf_chat_stream_call(s, rf_buf_str(&s->name), s->name.length, &args);
        rf_buf_free(&args);
    } else {
        rf_buf_append_str(&s->content, "[TOOL_CALLS]");
        rf_utf8_drain(&s->name, &s->content, true);
        if (s->state == ARGS) {
            rf_buf_append_str(&s->content, "[ARGS]");
            rf_buf_append(&s->content, rf_buf_str(&text), text.length);
        }
    }
    if (parsed) {
        rf_json_free(&doc);
    }
    rf_buf_free(&text);
    rf_buf_truncate(&s->name, 0);
    rf_buf_truncate(&s->json, 0);
}

/* The current block out, all of it. */
static void flush_block(struct rf_chat_stream *s)
{
    if (s->state == THINK) {
        rf_utf8_drain(&s->pending, &s->reasoning, true);
    } else if (s->state == TEXT) {
        rf_utf8_drain(&s->pending, &s->content, true);
    } else {
        end_call(s);
    }
    rf_buf_truncate(&s->pending, 0);
}

static bool turn_end(const struct rf_chat_stream *s, int32_t id)
{
    for (size_t i = 0; i < sizeof s->sp.nemochonk.turn_ends / sizeof s->sp.nemochonk.turn_ends[0];
         i++) {
        if (s->sp.nemochonk.turn_ends[i] == id) {
            return true;
        }
    }
    return false;
}

/* A control token's effect; false if id is none of them. */
static bool special(struct rf_chat_stream *s, int32_t id)
{
    if (turn_end(s, id)) {
        flush_block(s);
        s->state = TEXT;
        s->done = true;
    } else if (id == s->sp.nemochonk.think || id == s->sp.nemochonk.think_end ||
               id == s->sp.nemochonk.call) {
        flush_block(s);
        s->state = TEXT;
        if (id == s->sp.nemochonk.think) {
            s->state = THINK;
        } else if (id == s->sp.nemochonk.call) {
            s->state = NAME;
        }
    } else if (id == s->sp.nemochonk.args && s->state == NAME) {
        s->state = ARGS;
        s->call_sub = 0;
    } else {
        return false;
    }
    return true;
}

static bool is_space(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/* Streams NemoChonk ARGS tokens once the first non-space byte proves it is a JSON object. */
static void stream_args(struct rf_chat_stream *s, const char *bytes, size_t n)
{
    if (s->call_open) {
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->call_args, false);
        if (s->pending.failed || s->call_args.failed) {
            s->failed = true;
        }
        return;
    }
    rf_buf_append(&s->json, bytes, n);
    if (s->call_sub != 0) {
        return;
    }
    const char *p = rf_buf_str(&s->json);
    size_t i = 0;
    while (i < s->json.length && is_space(p[i])) {
        i++;
    }
    if (i == s->json.length) {
        return;
    }
    if (p[i] == '{' && rf_chat_stream_open_call(s, rf_buf_str(&s->name), s->name.length)) {
        rf_buf_append(&s->pending, p + i, s->json.length - i);
        rf_utf8_drain(&s->pending, &s->call_args, false);
        if (s->pending.failed || s->call_args.failed) {
            s->failed = true;
        }
        rf_buf_truncate(&s->json, 0);
    } else {
        s->call_sub = 1; /* not a JSON object (or past the cap): fall back on end_call */
    }
}

static void nemochonk_begin(struct rf_chat_stream *s, const struct rf_json *request)
{
    (void)request;
    s->state = TEXT;
}

static void nemochonk_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n)
{
    if (s->done || special(s, id)) {
        return;
    }
    switch (s->state) {
    case NAME:
        rf_buf_append(&s->name, bytes, n);
        break;
    case ARGS:
        if (s->stream_calls) {
            stream_args(s, bytes, n);
        } else {
            rf_buf_append(&s->json, bytes, n);
        }
        break;
    case THINK:
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->reasoning, false);
        break;
    default:
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->content, false);
        break;
    }
}

static void nemochonk_finish(struct rf_chat_stream *s)
{
    flush_block(s); /* a call cut short is content, unless its arguments are whole */
    s->state = TEXT;
}

static bool nemochonk_load_specials(const struct rf_tokenizer *t, struct rf_chat_specials *sp,
                                    int32_t *eos, int32_t *reply_header)
{
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_NEMOCHONK,
        .nemochonk = {.think = find_token(t, "[THINK]"),
                      .think_end = find_token(t, "[/THINK]"),
                      .call = find_token(t, "[TOOL_CALLS]"),
                      .args = find_token(t, "[ARGS]"),
                      .turn_ends = {find_token(t, "</s>"), find_token(t, "[INST]"),
                                    find_token(t, "[TOOL_RESULTS]")}}};
    *eos = sp->nemochonk.turn_ends[0];
    *reply_header = find_token(t, "[/INST]");
    return sp->nemochonk.think >= 0 && sp->nemochonk.think_end >= 0 && sp->nemochonk.call >= 0 &&
           sp->nemochonk.args >= 0 && sp->nemochonk.turn_ends[0] >= 0 &&
           sp->nemochonk.turn_ends[1] >= 0 && sp->nemochonk.turn_ends[2] >= 0 && *reply_header >= 0;
}

const struct rf_chat_ops rf_chat_nemochonk_ops = {
    .load_specials = nemochonk_load_specials,
    .render = nemochonk_render,
    .begin = nemochonk_begin,
    .token = nemochonk_token,
    .finish = nemochonk_finish,
};

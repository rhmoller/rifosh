#include "rf_chat.h"

#include "rf_buf.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- template helpers */

static bool fail(char *error, size_t error_size, const char *message)
{
    if (error != nullptr && error_size > 0) {
        const size_t n = strlen(message) < error_size - 1 ? strlen(message) : error_size - 1;
        memcpy(error, message, n);
        error[n] = '\0';
    }
    return false;
}

/* Python's truth of a JSON value; a missing one (null pointer) is false too. */
static bool truthy(const struct rf_json *v)
{
    if (v == nullptr) {
        return false;
    }
    switch (v->type) {
    case RF_JSON_NULL:
    case RF_JSON_FALSE:
        return false;
    case RF_JSON_TRUE:
        return true;
    case RF_JSON_NUMBER:
        return v->number != 0.0;
    case RF_JSON_STRING:
        return v->length > 0;
    default:
        return v->count > 0;
    }
}

static bool is_string(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_STRING;
}

static bool string_is(const struct rf_json *v, const char *text)
{
    return is_string(v) && v->length == strlen(text) && memcmp(v->text, text, v->length) == 0;
}

static void append(struct rf_buf *b, const struct rf_json *s)
{
    rf_buf_append(b, s->text, s->length);
}

/* `a == b` for the scalars a client sends as ids. */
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

static const char *role_token(const struct rf_json *role)
{
    static const char *const roles[][2] = {{"user", "<|message_user|>"},
                                           {"assistant", "<|message_model|>"},
                                           {"system", "<|message_system|>"},
                                           {"tool", "<|message_tool|>"}};
    for (size_t i = 0; i < sizeof roles / sizeof roles[0]; i++) {
        if (string_is(role, roles[i][0])) {
            return roles[i][1];
        }
    }
    return nullptr;
}

static const char end_message[] = "<|end_message|>";

/* ---------------------------------------------------------------- reasoning effort */

static bool is_python_space(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* emit_thinking_effort: the level as `{{ num }}` prints it, from reasoning_effort (0.9 if absent
 * or null; a named level; a number; anything else is `| float`'s 0.0). */
static bool effort_message(const struct rf_json *eff, struct rf_buf *out, char *error,
                           size_t error_size)
{
    static const struct {
        const char *name;
        double value;
    } levels[] = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
                  {"high", 0.9}, {"xhigh", 0.99},  {"max", 0.99}};
    double num = 0.9;
    if (is_string(eff)) {
        size_t start = 0;
        size_t end = eff->length;
        while (start < end && is_python_space(eff->text[start])) {
            start++;
        }
        while (end > start && is_python_space(eff->text[end - 1])) {
            end--;
        }
        size_t i = 0;
        while (i < sizeof levels / sizeof levels[0] &&
               !(strlen(levels[i].name) == end - start &&
                 memcmp(levels[i].name, eff->text + start, end - start) == 0)) {
            i++;
        }
        if (i == sizeof levels / sizeof levels[0]) {
            return fail(error, error_size, "Unknown reasoning_effort");
        }
        num = levels[i].value;
    } else if (eff != nullptr && eff->type == RF_JSON_NUMBER) {
        num = eff->number;
    } else if (eff != nullptr && eff->type == RF_JSON_TRUE) {
        num = 1.0;
    } else if (eff != nullptr && eff->type != RF_JSON_NULL) {
        num = 0.0;
    }
    if (num < 0.0 || num > 0.99) {
        return fail(error, error_size, "reasoning_effort must be in [0.0, 0.99]");
    }
    rf_buf_append_str(out, "<|message_system|><|content_text|>Thinking effort level: ");
    if (num == 0.0) {
        rf_buf_append_char(out, '0');
    } else {
        rf_json_write_double(out, num);
    }
    rf_buf_append_str(out, end_message);
    return true;
}

/* ---------------------------------------------------------------- tools */

/* {{ tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) }} */
static bool tool_declarations(const struct rf_json *tools, struct rf_buf *out, char *error,
                              size_t error_size)
{
    const struct rf_json_style style = {.sort_keys = true, .compact = true};
    rf_buf_append_str(out, "<|message_system|>tool_declare<|content_xml|>[");
    if (tools->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tools must be an array");
    }
    for (const struct rf_json *tool = tools->first; tool != nullptr; tool = tool->next) {
        const struct rf_json *fn = rf_json_get(tool, "function");
        fn = fn != nullptr ? fn : tool;
        const struct rf_json *description = rf_json_get(fn, "description");
        const struct rf_json *name = rf_json_get(fn, "name");
        const struct rf_json *parameters = rf_json_get(fn, "parameters");
        const struct rf_json *type = rf_json_get(tool, "type");
        if (name == nullptr) {
            return fail(error, error_size, "a tool has no name");
        }
        rf_buf_append_str(out, tool == tools->first ? "{\"description\":" : ",{\"description\":");
        if (truthy(description)) {
            rf_json_write(out, description, style);
        } else {
            rf_buf_append_str(out, "\"\"");
        }
        rf_buf_append_str(out, ",\"name\":");
        rf_json_write(out, name, style);
        rf_buf_append_str(out, ",\"parameters\":");
        if (truthy(parameters)) {
            rf_json_write(out, parameters, style);
        } else {
            rf_buf_append_str(out, "{}");
        }
        rf_buf_append_str(out, ",\"type\":");
        if (truthy(type)) {
            rf_json_write(out, type, style);
        } else {
            rf_buf_append_str(out, "\"function\"");
        }
        rf_buf_append_char(out, '}');
    }
    rf_buf_append_str(out, "]");
    rf_buf_append_str(out, end_message);
    return true;
}

static int key_order(const void *pa, const void *pb)
{
    const struct rf_json *a = *(const struct rf_json *const *)pa;
    const struct rf_json *b = *(const struct rf_json *const *)pb;
    const size_t n = a->key_length < b->key_length ? a->key_length : b->key_length;
    const int c = memcmp(a->key, b->key, n);
    if (c != 0) {
        return c;
    }
    return (a->key_length > b->key_length) - (a->key_length < b->key_length);
}

/* {% for key, value in args | dictsort(case_sensitive=true) %} key:value joined by ",": one per
 * key (the last value given), sorted by key; values compact, their own keys unsorted. */
static bool sorted_args(const struct rf_json *args, struct rf_buf *out)
{
    const struct rf_json **m =
        (const struct rf_json **)malloc((args->count > 0 ? args->count : 1) * sizeof *m);
    if (m == nullptr) {
        return false;
    }
    size_t n = 0;
    for (const struct rf_json *c = args->first; c != nullptr && n < args->count; c = c->next) {
        size_t k = 0;
        while (k < n && key_order((const void *)&m[k], (const void *)&c) != 0) {
            k++;
        }
        m[k] = c;
        n += k == n;
    }
    qsort((void *)m, n, sizeof *m, key_order);
    for (size_t i = 0; i < n; i++) {
        if (i > 0) {
            rf_buf_append_char(out, ',');
        }
        rf_json_write_string(out, m[i]->key, m[i]->key_length);
        rf_buf_append_char(out, ':');
        rf_json_write(out, m[i], (struct rf_json_style){.compact = true});
    }
    free((void *)m);
    return true;
}

/* One assistant tool call: <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":..}
 */
static bool tool_call(const struct rf_json *message, const struct rf_json *tc, struct rf_buf *out,
                      char *error, size_t error_size)
{
    const struct rf_json *fn = rf_json_get(tc, "function");
    const struct rf_json *name = rf_json_get(fn, "name");
    if (!is_string(name)) {
        return fail(error, error_size, "tool call function name must be a string");
    }
    const struct rf_json *as = rf_json_get(message, "name");
    if (truthy(as) && !same_value(as, name)) {
        return fail(error, error_size, "assistant name does not match its tool call");
    }
    const struct rf_json *args = rf_json_get(fn, "arguments");
    struct rf_json_doc parsed = {0};
    if (is_string(args) && args->length > 0) {
        if (!rf_json_parse(args->text, args->length, &parsed, nullptr, 0)) {
            return fail(error, error_size, "tool call arguments are not valid JSON");
        }
        args = parsed.root;
    }
    if (truthy(args) && args->type != RF_JSON_OBJECT) {
        rf_json_free(&parsed);
        return fail(error, error_size, "tool call arguments must be an object");
    }
    rf_buf_append_str(out, "<|message_model|>");
    append(out, name);
    rf_buf_append_str(out, "<|content_invoke_tool_json|>{\"name\":");
    rf_json_write_string(out, name->text, name->length);
    rf_buf_append_str(out, ",\"args\":{");
    const bool ok = !truthy(args) || sorted_args(args, out);
    rf_buf_append_str(out, "}}");
    rf_buf_append_str(out, end_message);
    rf_json_free(&parsed);
    if (!ok) {
        return fail(error, error_size, "out of memory");
    }
    return true;
}

/* ---------------------------------------------------------------- messages */

/* The header: the role token, a tool's name (given, or of the call it answers: every call with
 * that id, as the template appends them) or an assistant's name. */
static bool header(const struct rf_json *messages, const struct rf_json *message,
                   struct rf_buf *out, char *error, size_t error_size)
{
    const struct rf_json *role = rf_json_get(message, "role");
    const char *token = role_token(role);
    if (token == nullptr) {
        return fail(error, error_size, "Unknown message role");
    }
    rf_buf_append_str(out, token);
    const struct rf_json *name = rf_json_get(message, "name");
    const struct rf_json *id = rf_json_get(message, "tool_call_id");
    if ((string_is(role, "tool") || string_is(role, "assistant")) && truthy(name)) {
        if (!is_string(name)) {
            return fail(error, error_size, "a message name must be a string");
        }
        append(out, name);
        return true;
    }
    if (!string_is(role, "tool") || !truthy(id)) {
        return true;
    }
    for (const struct rf_json *prev = messages->first; prev != nullptr; prev = prev->next) {
        const struct rf_json *calls = rf_json_get(prev, "tool_calls");
        if (!string_is(rf_json_get(prev, "role"), "assistant") || !truthy(calls) ||
            calls->type != RF_JSON_ARRAY) {
            continue;
        }
        for (const struct rf_json *tc = calls->first; tc != nullptr; tc = tc->next) {
            const struct rf_json *fn_name = rf_json_get(rf_json_get(tc, "function"), "name");
            if (same_value(rf_json_get(tc, "id"), id) && is_string(fn_name)) {
                append(out, fn_name);
            }
        }
    }
    return true;
}

/* One content part as a block of its own (header: the message's header). */
static bool content_part(const struct rf_json *part, const char *head, size_t head_length,
                         struct rf_buf *out, char *error, size_t error_size)
{
    const struct rf_json *type = rf_json_get(part, "type");
    if (is_string(part) || type == nullptr || string_is(type, "text") ||
        string_is(type, "input_text")) {
        const struct rf_json *text = is_string(part) ? part : rf_json_get(part, "text");
        rf_buf_append(out, head, head_length);
        rf_buf_append_str(out, "<|content_text|>");
        if (is_string(text)) {
            append(out, text);
        }
        rf_buf_append_str(out, end_message);
        return true;
    }
    if (string_is(type, "image") || string_is(type, "input_image") ||
        string_is(type, "image_url")) {
        return fail(error, error_size, "images are not supported");
    }
    if (string_is(type, "audio") || string_is(type, "input_audio") ||
        string_is(type, "audio_url")) {
        return fail(error, error_size, "Inkling 2 does not accept audio input");
    }
    return fail(error, error_size, "Unsupported content part type");
}

/* The content: a text block (empty too when text_anyway), or a block per part. */
static bool message_content(const struct rf_json *content, bool text_anyway, const char *head,
                            size_t head_length, struct rf_buf *out, char *error, size_t error_size)
{
    if (is_string(content) && (content->length > 0 || text_anyway)) {
        rf_buf_append(out, head, head_length);
        rf_buf_append_str(out, "<|content_text|>");
        append(out, content);
        rf_buf_append_str(out, end_message);
        return true;
    }
    if (!truthy(content) || is_string(content)) {
        return true;
    }
    if (content->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "message content must be a string or a list of parts");
    }
    for (const struct rf_json *part = content->first; part != nullptr; part = part->next) {
        if (!content_part(part, head, head_length, out, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* The message's thinking, text blocks and tool calls. */
static bool message_body(const struct rf_json *message, const char *head, size_t head_length,
                         struct rf_buf *out, char *error, size_t error_size)
{
    const bool assistant = string_is(rf_json_get(message, "role"), "assistant");
    const struct rf_json *reasoning = rf_json_get(message, "reasoning_content");
    const struct rf_json *content = rf_json_get(message, "content");
    const struct rf_json *calls = rf_json_get(message, "tool_calls");
    if (assistant && truthy(reasoning)) {
        if (!is_string(reasoning)) {
            return fail(error, error_size, "reasoning_content must be a string");
        }
        rf_buf_append(out, head, head_length);
        rf_buf_append_str(out, "<|content_thinking|>");
        append(out, reasoning);
        rf_buf_append_str(out, end_message);
    }
    const bool text_anyway = !(assistant && (truthy(calls) || truthy(reasoning)));
    if (!message_content(content, text_anyway, head, head_length, out, error, error_size)) {
        return false;
    }
    if (assistant && truthy(calls)) {
        if (calls->type != RF_JSON_ARRAY) {
            return fail(error, error_size, "tool_calls must be an array");
        }
        for (const struct rf_json *tc = calls->first; tc != nullptr; tc = tc->next) {
            if (!tool_call(message, tc, out, error, error_size)) {
                return false;
            }
        }
    }
    if (assistant) {
        rf_buf_append_str(out, "<|content_model_end_sampling|>");
    }
    return true;
}

/* The reasoning_effort a request gives: top level, or in chat_template_kwargs as llama.cpp's
 * server takes it. */
static const struct rf_json *effort_of(const struct rf_json *request)
{
    const struct rf_json *eff = rf_json_get(request, "reasoning_effort");
    if (eff == nullptr) {
        eff = rf_json_get(rf_json_get(request, "chat_template_kwargs"), "reasoning_effort");
    }
    return eff;
}

bool rf_chat_render_inkling(const struct rf_json *request, struct rf_buf *out, char *error,
                            size_t error_size)
{
    const struct rf_json *messages = rf_json_get(request, "messages");
    if (messages == nullptr || messages->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "messages must be an array");
    }
    const struct rf_json *tools = rf_json_get(request, "tools");
    if (truthy(tools) && !tool_declarations(tools, out, error, error_size)) {
        return false;
    }
    const struct rf_json *eff = effort_of(request);
    bool effort_emitted = false;
    struct rf_buf head = {0};
    bool ok = true;
    for (const struct rf_json *m = messages->first; m != nullptr && ok; m = m->next) {
        if (role_token(rf_json_get(m, "role")) == nullptr) {
            ok = fail(error, error_size, "Unknown message role");
            break;
        }
        if (!effort_emitted && !string_is(rf_json_get(m, "role"), "system")) {
            ok = effort_message(eff, out, error, error_size);
            effort_emitted = true;
        }
        rf_buf_truncate(&head, 0);
        ok = ok && header(messages, m, &head, error, error_size) &&
             message_body(m, rf_buf_str(&head), head.length, out, error, error_size);
    }
    if (ok && !effort_emitted) {
        ok = effort_message(eff, out, error, error_size);
    }
    const bool failed = head.failed || out->failed;
    rf_buf_free(&head);
    if (ok && failed) {
        return fail(error, error_size, "out of memory");
    }
    return ok;
}

/* ---------------------------------------------------------------- UTF-8 */

/* The length of the complete, valid sequence at s (n bytes there), 0 if it is invalid, or
 * SIZE_MAX if it is a valid start cut short. */
static size_t sequence(const unsigned char *s, size_t n)
{
    const unsigned c = s[0];
    if (c < 0x80) {
        return 1;
    }
    size_t len = 0;
    uint32_t cp = 0;
    uint32_t min = 0;
    if ((c & 0xE0) == 0xC0) {
        len = 2;
        cp = c & 0x1Fu;
        min = 0x80;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        cp = c & 0x0Fu;
        min = 0x800;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        cp = c & 0x07u;
        min = 0x10000;
    } else {
        return 0;
    }
    for (size_t k = 1; k < len; k++) {
        if (k >= n) {
            return SIZE_MAX;
        }
        if ((s[k] & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (s[k] & 0x3Fu);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return len;
}

void rf_utf8_drain(struct rf_buf *pending, struct rf_buf *out, bool final)
{
    const unsigned char *s = (const unsigned char *)rf_buf_str(pending);
    const size_t n = pending->length;
    size_t i = 0;
    while (i < n) {
        const size_t k = sequence(s + i, n - i);
        if (k == SIZE_MAX && !final) {
            break; /* wait for the rest */
        }
        if (k == 0 || k == SIZE_MAX) {
            rf_buf_append_str(out, "\xEF\xBF\xBD");
            i++;
            continue;
        }
        rf_buf_append(out, (const char *)s + i, k);
        i += k;
    }
    if (pending->data != nullptr) {
        memmove(pending->data, s + i, n - i);
        rf_buf_truncate(pending, n - i);
    }
}

/* ---------------------------------------------------------------- the output stream */

enum {
    OUTSIDE,  /* between blocks */
    HEADER,   /* after <|message_model|>: a name, then the content type */
    THINKING, /* in a reasoning block */
    TEXT,     /* in a text block */
    TOOL,     /* in a tool call's JSON */
};

void rf_chat_stream_init(struct rf_chat_stream *s, const struct rf_chat_specials *sp,
                         const struct rf_json *request)
{
    *s = (struct rf_chat_stream){.sp = *sp, .state = OUTSIDE};
    if (sp->format == RF_CHAT_QWEN4) {
        rf_chat_qwen4_begin(s, request);
    }
}

bool rf_chat_render(enum rf_chat_format format, const struct rf_json *request, struct rf_buf *out,
                    char *error, size_t error_size)
{
    if (format == RF_CHAT_QWEN4) {
        return rf_chat_render_qwen4(request, out, error, error_size);
    }
    return rf_chat_render_inkling(request, out, error, error_size);
}

void rf_chat_stream_free(struct rf_chat_stream *s)
{
    rf_buf_free(&s->space);
    rf_buf_free(&s->name);
    rf_buf_free(&s->json);
    rf_buf_free(&s->pending);
    rf_buf_free(&s->reasoning);
    rf_buf_free(&s->content);
    for (uint32_t i = 0; i < s->n_calls; i++) {
        free(s->calls[i].name);
        free(s->calls[i].arguments);
    }
    *s = (struct rf_chat_stream){0};
}

static char *copy(const char *p, size_t n)
{
    char *c = malloc(n + 1);
    if (c != nullptr) {
        memcpy(c, p, n);
        c[n] = '\0';
    }
    return c;
}

void rf_chat_stream_call(struct rf_chat_stream *s, const char *name, size_t name_length,
                         const struct rf_buf *arguments)
{
    char *its_name = arguments->failed ? nullptr : copy(name, name_length);
    char *its_arguments =
        its_name != nullptr ? copy(rf_buf_str(arguments), arguments->length) : nullptr;
    if (its_arguments == nullptr) {
        free(its_name);
        s->failed = true;
        return;
    }
    s->calls[s->n_calls++] =
        (struct rf_chat_tool_call){.name = its_name, .arguments = its_arguments};
}

/* A finished tool call's JSON: {"name": NAME, "args": {...}} to a call; anything else is shown
 * as content, as it came. Without the memory to read it, the stream fails. */
static void end_tool(struct rf_chat_stream *s)
{
    struct rf_buf text = {0};
    rf_utf8_drain(&s->json, &text, true);
    struct rf_json_doc doc;
    const struct rf_json *name = nullptr;
    const struct rf_json *args = nullptr;
    const bool parsed = rf_json_parse(rf_buf_str(&text), text.length, &doc, nullptr, 0);
    if (parsed) {
        name = rf_json_get(doc.root, "name");
        args = rf_json_get(doc.root, "args");
    } else if (doc.out_of_memory) {
        s->failed = true;
    }
    if (is_string(name) && args != nullptr && args->type == RF_JSON_OBJECT &&
        s->n_calls < RF_CHAT_MAX_TOOL_CALLS) {
        struct rf_buf a = {0};
        rf_json_write(&a, args, (struct rf_json_style){.compact = true});
        rf_chat_stream_call(s, name->text, name->length, &a);
        rf_buf_free(&a);
    } else {
        rf_buf_append(&s->content, rf_buf_str(&text), text.length);
    }
    if (parsed) {
        rf_json_free(&doc);
    }
    rf_buf_free(&text);
    rf_buf_truncate(&s->json, 0);
}

/* The current block's text out, all of it. */
static void flush_block(struct rf_chat_stream *s)
{
    if (s->state == THINKING) {
        rf_utf8_drain(&s->pending, &s->reasoning, true);
    } else if (s->state == TEXT || s->state == OUTSIDE) {
        rf_utf8_drain(&s->pending, &s->content, true);
    } else if (s->state == TOOL) {
        end_tool(s);
    }
    rf_buf_truncate(&s->pending, 0);
}

static bool is_other_role(const struct rf_chat_stream *s, int32_t id)
{
    for (size_t i = 0; i < sizeof s->sp.others / sizeof s->sp.others[0]; i++) {
        if (s->sp.others[i] == id) {
            return true;
        }
    }
    return false;
}

/* A special token's effect; false if id is none of them. */
static bool special(struct rf_chat_stream *s, int32_t id)
{
    if (id == s->sp.eos || is_other_role(s, id)) {
        flush_block(s);
        s->state = OUTSIDE;
        s->done = true;
    } else if (id == s->sp.header || id == s->sp.end) {
        flush_block(s);
        s->state = id == s->sp.header ? HEADER : OUTSIDE;
        rf_buf_truncate(&s->name, 0);
    } else if (id == s->sp.thinking || id == s->sp.text || id == s->sp.tool) {
        flush_block(s);
        if (id == s->sp.thinking) {
            s->state = THINKING;
        } else if (id == s->sp.text) {
            s->state = TEXT;
        } else {
            s->state = TOOL;
        }
    } else {
        return false;
    }
    return true;
}

void rf_chat_stream_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n)
{
    if (s->sp.format == RF_CHAT_QWEN4) {
        rf_chat_qwen4_token(s, id, bytes, n);
        return;
    }
    if (s->done || special(s, id)) {
        return;
    }
    switch (s->state) {
    case HEADER:
        rf_buf_append(&s->name, bytes, n); /* a tool's name; the JSON names it again */
        break;
    case TOOL:
        rf_buf_append(&s->json, bytes, n);
        break;
    case THINKING:
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->reasoning, false);
        break;
    default: /* a text block, or text outside any block */
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->content, false);
        break;
    }
}

void rf_chat_stream_finish(struct rf_chat_stream *s)
{
    if (s->sp.format == RF_CHAT_QWEN4) {
        rf_chat_qwen4_finish(s);
        return;
    }
    if (s->state == TOOL) {
        /* cut short: what there is, as content */
        rf_utf8_drain(&s->json, &s->content, true);
        rf_buf_truncate(&s->json, 0);
    } else {
        flush_block(s);
    }
    s->state = OUTSIDE;
}

/* ---------------------------------------------------------------- stop strings */

/* The length of the longest suffix of s that is a proper prefix of a stop word. */
static size_t partial_suffix(const struct rf_stop *st, const char *s, size_t n)
{
    size_t best = 0;
    for (size_t w = 0; w < st->n_words; w++) {
        const size_t len = strlen(st->words[w]);
        for (size_t k = len > 0 ? len - 1 : 0; k > best; k--) {
            if (k <= n && memcmp(s + n - k, st->words[w], k) == 0) {
                best = k;
                break;
            }
        }
    }
    return best;
}

void rf_stop_feed(struct rf_stop *st, const char *text, size_t n, struct rf_buf *out)
{
    if (st->hit) {
        return;
    }
    rf_buf_append(&st->held, text, n);
    const char *s = rf_buf_str(&st->held);
    size_t first = SIZE_MAX;
    for (size_t w = 0; w < st->n_words; w++) {
        const size_t len = strlen(st->words[w]);
        for (size_t i = 0; len > 0 && i + len <= st->held.length && i < first; i++) {
            if (memcmp(s + i, st->words[w], len) == 0) {
                first = i;
                break;
            }
        }
    }
    if (first != SIZE_MAX) {
        rf_buf_append(out, s, first);
        rf_buf_truncate(&st->held, 0);
        st->hit = true;
        return;
    }
    const size_t keep = partial_suffix(st, s, st->held.length);
    rf_buf_append(out, s, st->held.length - keep);
    if (st->held.data != nullptr) {
        memmove(st->held.data, s + st->held.length - keep, keep);
        rf_buf_truncate(&st->held, keep);
    }
}

void rf_stop_flush(struct rf_stop *st, struct rf_buf *out)
{
    if (!st->hit) {
        rf_buf_append(out, rf_buf_str(&st->held), st->held.length);
    }
    rf_buf_truncate(&st->held, 0);
}

void rf_stop_free(struct rf_stop *st)
{
    rf_buf_free(&st->held);
}

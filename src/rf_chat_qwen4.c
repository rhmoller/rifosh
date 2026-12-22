/*
 * Qwen4's chat format (rf_chat.h): its template written out by hand, and the parser of its
 * answers. The template's Jinja is quoted where a step follows it closely.
 */
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_internal.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers */

static bool is_object(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_OBJECT;
}

/* Absent, or JSON null: Jinja's none. */
static bool is_none(const struct rf_json *v)
{
    return v == nullptr || v->type == RF_JSON_NULL;
}

static bool starts(const char *p, const char *end, const char *prefix)
{
    const size_t n = strlen(prefix);
    return (size_t)(end - p) >= n && memcmp(p, prefix, n) == 0;
}

/* {{ v | tojson }}: json.dumps(v, ensure_ascii=False). */
static void tojson(struct rf_buf *out, const struct rf_json *v)
{
    rf_json_write(out, v, (struct rf_json_style){0});
}

/* The code point at s (n > 0 bytes there, valid UTF-8 assumed) and its length. */
static uint32_t code_point(const unsigned char *s, size_t n, size_t *len)
{
    const unsigned c = s[0];
    size_t k = 1;
    uint32_t cp = c;
    if (c >= 0xF0) {
        k = 4;
        cp = c & 0x07U;
    } else if (c >= 0xE0) {
        k = 3;
        cp = c & 0x0FU;
    } else if (c >= 0xC0) {
        k = 2;
        cp = c & 0x1FU;
    }
    if (k > n) {
        *len = 1;
        return c;
    }
    for (size_t i = 1; i < k; i++) {
        cp = (cp << 6U) | (s[i] & 0x3FU);
    }
    *len = k;
    return cp;
}

/* Python's str.isspace, of one code point. */
static bool python_space(uint32_t cp)
{
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

/* The bytes of s (n of them) left after leading whitespace: how many to skip. */
static size_t space_before(const char *s, size_t n)
{
    size_t i = 0;
    while (i < n) {
        size_t len = 0;
        if (!python_space(code_point((const unsigned char *)s + i, n - i, &len))) {
            break;
        }
        i += len;
    }
    return i;
}

/* Where trailing whitespace starts in s (n bytes): n if there is none. */
static size_t space_after(const char *s, size_t n)
{
    size_t end = n;
    size_t i = 0;
    while (i < n) {
        size_t len = 0;
        const bool space = python_space(code_point((const unsigned char *)s + i, n - i, &len));
        if (!space) {
            end = n;
        } else if (end == n) {
            end = i;
        }
        i += len;
    }
    return end;
}

/* `| trim` of what out holds from `from` on. */
static void trim_from(struct rf_buf *out, size_t from)
{
    char *s = out->data != nullptr ? out->data + from : nullptr;
    const size_t n = out->length - from;
    if (s == nullptr || n == 0) {
        return;
    }
    const size_t lead = space_before(s, n);
    const size_t end = lead + space_after(s + lead, n - lead);
    memmove(s, s + lead, end - lead);
    rf_buf_truncate(out, from + end - lead);
}

/* ---------------------------------------------------------------- settings */

/* A template variable: top level, or in chat_template_kwargs as llama.cpp's server takes it. */
static const struct rf_json *setting(const struct rf_json *request, const char *key)
{
    const struct rf_json *v = rf_json_get(request, key);
    return v != nullptr ? v : rf_json_get(rf_json_get(request, "chat_template_kwargs"), key);
}

/* The template's own effort names, then OpenAI's others taken as their nearest. */
static const char *effort_name(const struct rf_json *v)
{
    static const char *const names[][2] = {{"xhigh", "xhigh"}, {"high", "high"}, {"low", "low"},
                                           {"off", "off"},     {"none", "off"},  {"minimal", "low"},
                                           {"medium", "high"}, {"max", "xhigh"}};
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++) {
        if (string_is(v, names[i][0])) {
            return names[i][1];
        }
    }
    return nullptr;
}

struct settings {
    const char *effort; /* xhigh, high, low or off */
    bool preserve_thinking;
};

static bool read_settings(const struct rf_json *request, struct settings *out, char *error,
                          size_t error_size)
{
    const struct rf_json *enable = rf_chat_enable_thinking(request);
    const struct rf_json *eff = rf_chat_reasoning_effort(request);
    const struct rf_json *preserve = setting(request, "preserve_thinking");
    const char *named = is_none(eff) ? nullptr : effort_name(eff);
    if (!is_none(enable) && enable->type != RF_JSON_TRUE && enable->type != RF_JSON_FALSE) {
        return fail(error, error_size, "Unexpected enable_thinking. Expected true, false or none.");
    }
    if (!is_none(eff) && named == nullptr) {
        return fail(error, error_size,
                    "Unexpected reasoning effort. Supported efforts are xhigh, high, low and off.");
    }
    if (!is_none(preserve) && preserve->type != RF_JSON_TRUE && preserve->type != RF_JSON_FALSE) {
        return fail(error, error_size,
                    "Unexpected preserve_thinking. Expected true, false or none.");
    }
    const bool off = named != nullptr && strcmp(named, "off") == 0;
    if (!is_none(enable) && enable->type == RF_JSON_TRUE && off) {
        return fail(
            error, error_size,
            "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
    }
    if (!is_none(enable) && enable->type == RF_JSON_FALSE && named != nullptr && !off) {
        return fail(
            error, error_size,
            "Conflicting thinking settings: enable_thinking=false with a reasoning_effort.");
    }
    if (!is_none(enable) && enable->type == RF_JSON_FALSE) {
        named = "off";
    }
    out->effort = named != nullptr ? named : "high";
    out->preserve_thinking = is_none(preserve) || preserve->type == RF_JSON_TRUE;
    return true;
}

/* ---------------------------------------------------------------- content */

/* A text part's text: `item.get('text', '') | default('', true)`, a string here. */
static bool part_text(const struct rf_json *item, struct rf_buf *out, char *error,
                      size_t error_size)
{
    const struct rf_json *text = rf_json_get(item, "text");
    if (is_string(text)) {
        rf_buf_append(out, text->text, text->length);
        return true;
    }
    if (!truthy(text)) {
        return true;
    }
    return fail(error, error_size, "a text part's text must be a string");
}

static bool render_content_item(const struct rf_json *item, struct rf_chat_prompt *p,
                                struct rf_buf *out, size_t *plain_from, char *error,
                                size_t error_size)
{
    if (is_string(item)) {
        rf_buf_append(out, item->text, item->length);
        return true;
    }
    if (!is_object(item)) {
        return fail(error, error_size, "a content part must be a string or an object");
    }
    const struct rf_json *type = rf_json_get(item, "type");
    if (string_is(type, "text")) {
        return part_text(item, out, error, error_size);
    }
    if (string_is(type, "image_url")) {
        rf_chat_plain_end(p, *plain_from);
        rf_buf_append_str(out, "<|vision_start|>");
        if (!rf_chat_image_url(p, item, error, error_size)) {
            return false;
        }
        rf_buf_append_str(out, "<|vision_end|>");
        *plain_from = plain_begin(p);
        return true;
    }
    if (string_is(type, "image")) {
        return fail(error, error_size, "images must use image_url with a base64 data: URI");
    }
    if (string_is(type, "video_url") || string_is(type, "input_video")) {
        rf_chat_plain_end(p, *plain_from);
        if (!rf_chat_video_url(p, item, error, error_size)) {
            return false;
        }
        *plain_from = plain_begin(p);
        return true;
    }
    if (string_is(type, "video")) {
        return fail(error, error_size, "videos must use video_url with a base64 data: URI");
    }
    if (string_is(type, "audio") || string_is(type, "audio_url")) {
        return fail(error, error_size, "video and audio are not supported");
    }
    return fail(error, error_size,
                "Unexpected content part type. Supported types are text, image, image_url, "
                "video, video_url, audio and audio_url.");
}

/* render_content(content) */
static bool render_content(const struct rf_json *content, struct rf_chat_prompt *p,
                           size_t *plain_from, char *error, size_t error_size)
{
    struct rf_buf *out = &p->text;
    if (is_none(content)) {
        return true;
    }
    if (is_string(content)) {
        rf_buf_append(out, content->text, content->length);
        return true;
    }
    if (content->type != RF_JSON_ARRAY) {
        tojson(out, content); /* a mapping, number or boolean */
        return true;
    }
    for (const struct rf_json *item = content->first; item != nullptr; item = item->next) {
        if (!render_content_item(item, p, out, plain_from, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* render_reasoning(reasoning) */
static bool render_reasoning(const struct rf_json *reasoning, struct rf_buf *out, char *error,
                             size_t error_size)
{
    if (is_none(reasoning)) {
        return true;
    }
    if (is_string(reasoning)) {
        rf_buf_append(out, reasoning->text, reasoning->length);
        return true;
    }
    if (reasoning->type != RF_JSON_ARRAY) {
        tojson(out, reasoning);
        return true;
    }
    for (const struct rf_json *item = reasoning->first; item != nullptr; item = item->next) {
        const struct rf_json *type = rf_json_get(item, "type");
        if (is_string(item)) {
            rf_buf_append(out, item->text, item->length);
        } else if (!is_object(item)) {
            return fail(error, error_size, "a reasoning part must be a string or an object");
        } else if (is_none(type) || string_is(type, "text")) {
            if (!part_text(item, out, error, error_size)) {
                return false;
            }
        } else {
            tojson(out, item);
        }
    }
    return true;
}

/* ---------------------------------------------------------------- tools */

static const char tools_intro[] =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char tools_outro[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>";

/* render_tools(tools) */
static bool render_tools(const struct rf_json *tools, struct rf_chat_prompt *p, char *error,
                         size_t error_size)
{
    struct rf_buf *out = &p->text;
    if (tools->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tools must be an array");
    }
    rf_buf_append_str(out, tools_intro);
    for (const struct rf_json *tool = tools->first; tool != nullptr; tool = tool->next) {
        if (!is_object(tool)) {
            return fail(error, error_size,
                        "Unexpected tool spec. Expected a function schema dict.");
        }
        const struct rf_json *fn = rf_json_get(tool, "function");
        const size_t from = plain_begin(p); /* the tool's own JSON */
        if (string_is(rf_json_get(tool, "type"), "function") && fn != nullptr) {
            tojson(out, tool);
        } else {
            rf_buf_append_str(out, "{\"type\": \"function\", \"function\": ");
            tojson(out, fn != nullptr ? fn : tool);
            rf_buf_append_char(out, '}');
        }
        rf_chat_plain_end(p, from);
        rf_buf_append_char(out, '\n');
    }
    rf_buf_append_str(out, tools_outro);
    return true;
}

/* One argument: <parameter=KEY>\nVALUE\n</parameter>\n, a string as is, else as JSON. */
static void render_argument(const struct rf_json *key, const struct rf_json *value,
                            struct rf_chat_prompt *p)
{
    struct rf_buf *out = &p->text;
    rf_buf_append_str(out, "<parameter=");
    size_t from = plain_begin(p);
    rf_buf_append(out, key->key, key->key_length);
    rf_chat_plain_end(p, from);
    rf_buf_append_str(out, ">\n");
    from = plain_begin(p);
    if (is_string(value)) {
        rf_buf_append(out, value->text, value->length);
    } else {
        tojson(out, value);
    }
    rf_chat_plain_end(p, from);
    rf_buf_append_str(out, "\n</parameter>\n");
}

static bool same_key(const struct rf_json *a, const struct rf_json *b)
{
    return a->key_length == b->key_length && memcmp(a->key, b->key, a->key_length) == 0;
}

/* `arguments | items`: each key once, where it first came, with its last value. */
static void render_arguments(const struct rf_json *args, struct rf_chat_prompt *p)
{
    for (const struct rf_json *a = args->first; a != nullptr; a = a->next) {
        bool earlier = false;
        for (const struct rf_json *b = args->first; b != a && !earlier; b = b->next) {
            earlier = same_key(a, b);
        }
        if (earlier) {
            continue;
        }
        const struct rf_json *last = a;
        for (const struct rf_json *b = a->next; b != nullptr; b = b->next) {
            last = same_key(a, b) ? b : last;
        }
        render_argument(a, last, p);
    }
}

/* One call's arguments: an object, or a JSON string of one (parsed, as llama.cpp's server
 * does; the template takes only objects), or nothing. */
static bool call_arguments(const struct rf_json *args, struct rf_chat_prompt *p, char *error,
                           size_t error_size)
{
    if (is_none(args)) {
        return true;
    }
    if (is_object(args)) {
        render_arguments(args, p);
        return true;
    }
    if (!is_string(args)) {
        return fail(error, error_size, "Unexpected argument types. Expected dict.");
    }
    if (space_before(args->text, args->length) == args->length) {
        return true;
    }
    struct rf_json_doc doc;
    if (!rf_json_parse(args->text, args->length, &doc, nullptr, 0)) {
        return fail(error, error_size, "tool call arguments are not valid JSON");
    }
    const bool object = is_object(doc.root);
    if (object) {
        render_arguments(doc.root, p);
    }
    rf_json_free(&doc);
    if (!object) {
        return fail(error, error_size, "Unexpected argument types. Expected dict.");
    }
    return true;
}

/* render_tool_calls(tool_calls) */
static bool render_tool_calls(const struct rf_json *calls, struct rf_chat_prompt *p, char *error,
                              size_t error_size)
{
    struct rf_buf *out = &p->text;
    if (calls->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tool_calls must be an array");
    }
    for (const struct rf_json *tc = calls->first; tc != nullptr; tc = tc->next) {
        if (!is_object(tc)) {
            return fail(error, error_size, "a tool call must be an object");
        }
        const struct rf_json *fn = rf_json_get(tc, "function");
        const struct rf_json *holder = is_object(fn) ? fn : tc;
        const struct rf_json *name = rf_json_get(holder, "name");
        rf_buf_append_str(out, "<tool_call>\n<function=");
        if (is_string(name)) {
            const size_t from = plain_begin(p);
            rf_buf_append(out, name->text, name->length);
            rf_chat_plain_end(p, from);
        } else if (name != nullptr && name->type == RF_JSON_NULL) {
            rf_buf_append_str(out, "None");
        } else if (name != nullptr) {
            return fail(error, error_size, "a tool call's name must be a string");
        }
        rf_buf_append_str(out, ">\n");
        if (!call_arguments(rf_json_get(holder, "arguments"), p, error, error_size)) {
            return false;
        }
        rf_buf_append_str(out, "</function>\n</tool_call>");
    }
    return true;
}

/* ---------------------------------------------------------------- message order */

/* `x | string` for an id: a string's text, an integer's digits; other ids match nothing. */
static bool id_text(const struct rf_json *v, const char **text, size_t *length)
{
    if (is_string(v) || (v != nullptr && v->type == RF_JSON_NUMBER && v->integer)) {
        *text = v->text;
        *length = v->length;
        return true;
    }
    return false;
}

/* The index of the first call in the assistant's tool_calls whose id is cid, or -1. Calls
 * that are not objects, or have no id, do not count. */
static long call_position(const struct rf_json *assistant, const struct rf_json *cid)
{
    const struct rf_json *calls = rf_json_get(assistant, "tool_calls");
    const char *want = nullptr;
    size_t want_length = 0;
    if (calls == nullptr || calls->type != RF_JSON_ARRAY || !id_text(cid, &want, &want_length)) {
        return -1;
    }
    long position = 0;
    for (const struct rf_json *call = calls->first; call != nullptr; call = call->next) {
        const struct rf_json *id = rf_json_get(call, "id");
        if (!is_object(call) || is_none(id)) {
            continue;
        }
        const char *text = nullptr;
        size_t length = 0;
        if (id_text(id, &text, &length) && length == want_length &&
            memcmp(text, want, length) == 0) {
            return position;
        }
        position++;
    }
    return -1;
}

/* Whether a tool result's content keeps its place: anything but text. */
static bool media_result(const struct rf_json *content)
{
    if (is_none(content) || is_string(content)) {
        return false;
    }
    if (content->type != RF_JSON_ARRAY) {
        return true;
    }
    for (const struct rf_json *part = content->first; part != nullptr; part = part->next) {
        if (!is_string(part) &&
            !(is_object(part) && string_is(rf_json_get(part, "type"), "text"))) {
            return true;
        }
    }
    return false;
}

struct pending {
    long position;
    const struct rf_json *message;
};

/* A stable insertion sort of a run of tool results by the position of the call they answer. */
static void sort_run(struct pending *run, size_t n)
{
    for (size_t i = 1; i < n; i++) {
        const struct pending p = run[i];
        size_t j = i;
        for (; j > 0 && run[j - 1].position > p.position; j--) {
            run[j] = run[j - 1];
        }
        run[j] = p;
    }
}

/*
 * The template's order: a run of tool results goes in the order of the calls they answer
 * (by tool_call_id, in the latest assistant message's tool_calls), when each answers one and
 * all are text; otherwise as given. Up to `room` messages to order (run has room too); returns
 * how many.
 */
static size_t order_messages(const struct rf_json *messages, const struct rf_json **order,
                             struct pending *run, size_t room)
{
    size_t n = 0;
    size_t n_run = 0;
    bool unresolved = false;
    const struct rf_json *assistant = nullptr;
    for (const struct rf_json *m = messages->first;; m = m->next) {
        if (m != nullptr && n + n_run == room) {
            break; /* not reached: room is messages->count */
        }
        if (m != nullptr && string_is(rf_json_get(m, "role"), "tool")) {
            const long position = call_position(assistant, rf_json_get(m, "tool_call_id"));
            unresolved = unresolved || position < 0 || media_result(rf_json_get(m, "content"));
            run[n_run++] = (struct pending){.position = position, .message = m};
            continue;
        }
        if (!unresolved) {
            sort_run(run, n_run);
        }
        for (size_t i = 0; i < n_run; i++) {
            order[n++] = run[i].message;
        }
        n_run = 0;
        unresolved = false;
        if (m == nullptr) {
            break;
        }
        if (string_is(rf_json_get(m, "role"), "assistant")) {
            assistant = m;
        }
        order[n++] = m;
    }
    return n;
}

/* ---------------------------------------------------------------- messages */

static bool render_assistant(const struct rf_json *m, bool keep_reasoning, struct rf_chat_prompt *p,
                             char *error, size_t error_size)
{
    struct rf_buf *out = &p->text;
    rf_buf_append_str(out, "<|im_start|>assistant\n<think>");
    const size_t reasoning_at = plain_begin(p);
    const struct rf_json *reasoning = rf_json_get(m, "reasoning_content");
    if (reasoning == nullptr) {
        reasoning = rf_json_get(m, "reasoning");
    }
    if (keep_reasoning && reasoning != nullptr &&
        !render_reasoning(reasoning, out, error, error_size)) {
        return false;
    }
    trim_from(out, reasoning_at);
    rf_chat_plain_end(p, reasoning_at); /* (after the trim: of what stays) */
    /* with effort off and no reasoning the template closes the block outside its generation
     * mask, otherwise inside: the same text either way */
    rf_buf_append_str(out, "</think>");
    size_t content_at = plain_begin(p);
    if (!render_content(rf_json_get(m, "content"), p, &content_at, error, error_size)) {
        return false;
    }
    trim_from(out, content_at);
    rf_chat_plain_end(p, content_at);
    const struct rf_json *calls = rf_json_get(m, "tool_calls");
    if (truthy(calls) && !render_tool_calls(calls, p, error, error_size)) {
        return false;
    }
    rf_buf_append_str(out, "<|im_end|>\n");
    return true;
}

/* The message's content, the request's own text, into the prompt. */
static bool render_plain_content(const struct rf_json *content, struct rf_chat_prompt *p,
                                 char *error, size_t error_size)
{
    size_t from = plain_begin(p);
    const bool ok = render_content(content, p, &from, error, error_size);
    rf_chat_plain_end(p, from);
    return ok;
}

static bool render_message(const struct rf_json *m, bool keep_reasoning, struct rf_chat_prompt *p,
                           char *error, size_t error_size)
{
    struct rf_buf *out = &p->text;
    if (!is_object(m)) {
        return fail(error, error_size, "a message must be an object");
    }
    const struct rf_json *role = rf_json_get(m, "role");
    const struct rf_json *content = rf_json_get(m, "content");
    const char *as = nullptr;
    if (string_is(role, "system") || string_is(role, "developer")) {
        as = "system";
    } else if (string_is(role, "user")) {
        as = "user";
    }
    if (as != nullptr) {
        rf_buf_append_str(out, "<|im_start|>");
        rf_buf_append_str(out, as);
        rf_buf_append_char(out, '\n');
        const bool ok = render_plain_content(content, p, error, error_size);
        rf_buf_append_str(out, "<|im_end|>\n");
        return ok;
    }
    if (string_is(role, "assistant")) {
        return render_assistant(m, keep_reasoning, p, error, error_size);
    }
    if (string_is(role, "tool")) {
        rf_buf_append_str(out, "<|im_start|>tool\n");
        const bool ok = render_plain_content(content, p, error, error_size);
        rf_buf_append_str(out, "\n<|im_end|>\n");
        return ok;
    }
    return fail(error, error_size,
                "Unexpected message role. Supported roles are system, developer, user, assistant "
                "and tool.");
}

/* The messages in the template's order; with preserve_thinking false, the reasoning of turns
 * before the last user message left out. */
static bool render_messages(const struct rf_json *messages, bool preserve_thinking,
                            struct rf_chat_prompt *p, char *error, size_t error_size)
{
    const size_t count = messages->count > 0 ? messages->count : 1;
    const struct rf_json **order = (const struct rf_json **)malloc(count * sizeof *order);
    struct pending *run = malloc(count * sizeof *run);
    bool ok = order != nullptr && run != nullptr;
    if (!ok) {
        (void)fail(error, error_size, "out of memory");
    } else {
        const size_t n = order_messages(messages, order, run, messages->count);
        size_t last_user = 0;
        bool any_user = false;
        for (size_t i = 0; i < n && !preserve_thinking; i++) {
            if (string_is(rf_json_get(order[i], "role"), "user")) {
                last_user = i;
                any_user = true;
            }
        }
        bool leading_system = true;
        for (size_t i = 0; i < n && ok; i++) {
            const bool keep = preserve_thinking || !any_user || i >= last_user;
            ok = render_message(order[i], keep, p, error, error_size);
            if (ok && leading_system) {
                const struct rf_json *role = rf_json_get(order[i], "role");
                if (string_is(role, "system") || string_is(role, "developer")) {
                    p->head_end = p->text.length;
                } else {
                    leading_system = false;
                }
            }
        }
    }
    free((void *)order);
    free(run);
    return ok;
}

static bool qwen4_render(const struct rf_json *request, struct rf_chat_prompt *p, char *error,
                         size_t error_size)
{
    struct rf_buf *out = &p->text;
    const struct rf_json *messages = rf_json_get(request, "messages");
    const struct rf_json *tools = rf_json_get(request, "tools");
    struct settings st;
    if (messages == nullptr || messages->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "messages must be an array");
    }
    if (!read_settings(request, &st, error, error_size)) {
        return false;
    }
    for (const struct rf_json *m = messages->first; m != nullptr; m = m->next) {
        if (!is_object(m)) {
            return fail(error, error_size, "a message must be an object");
        }
    }
    rf_buf_append_str(out, "<|im_start|>system\nReasoning effort is set to ");
    rf_buf_append_str(out, st.effort);
    rf_buf_append_char(out, '.');
    if (truthy(tools)) {
        rf_buf_append_str(out, "\n\n");
        if (!render_tools(tools, p, error, error_size)) {
            return false;
        }
    }
    rf_buf_append_str(out, "<|im_end|>\n");
    p->head_end = out->length;
    bool ok = render_messages(messages, st.preserve_thinking, p, error, error_size);
    if (ok) {
        p->reply_start = out->length;
        rf_buf_append_str(out, "<|im_start|>assistant\n<think>");
        if (strcmp(st.effort, "off") == 0) {
            rf_buf_append_str(out, "</think>");
        }
    }
    if (ok && (out->failed || p->plain.failed)) {
        return fail(error, error_size, "out of memory");
    }
    return ok;
}

/* ---------------------------------------------------------------- the output stream */

enum {
    THINK = 100, /* in the reasoning */
    TEXT,        /* in the content */
    CALL,        /* in a <tool_call> */
};

static void qwen4_begin(struct rf_chat_stream *s, const struct rf_json *request)
{
    struct settings st = {.effort = "high"};
    (void)read_settings(request, &st, nullptr, 0); /* qwen4_render took it */
    s->state = strcmp(st.effort, "off") == 0 ? TEXT : THINK;
    s->tools = rf_json_get(request, "tools");
}

/* Complete UTF-8 text of the current block to out, less leading whitespace (before anything
 * else came) and trailing whitespace (held back in s->space until more text comes). */
static void block_text(struct rf_chat_stream *s, struct rf_buf *out, const char *t, size_t n)
{
    size_t i = 0;
    if (!s->started) {
        i = space_before(t, n);
        if (i == n) {
            return;
        }
        s->started = true;
    }
    const size_t end = i + space_after(t + i, n - i);
    if (end > i) {
        rf_buf_append(out, rf_buf_str(&s->space), s->space.length);
        rf_buf_truncate(&s->space, 0);
        rf_buf_append(out, t + i, end - i);
    }
    rf_buf_append(&s->space, t + end, n - end);
}

static void feed_text(struct rf_chat_stream *s, const char *bytes, size_t n, bool final)
{
    struct rf_buf *out = s->state == THINK ? &s->reasoning : &s->content;
    struct rf_buf utf8 = {0};
    rf_buf_append(&s->pending, bytes, n);
    rf_utf8_drain(&s->pending, &utf8, final);
    block_text(s, out, rf_buf_str(&utf8), utf8.length);
    rf_buf_free(&utf8);
}

/* Whether a schema's "type" is "string", or a list holding it. */
static bool string_type(const struct rf_json *type)
{
    if (string_is(type, "string")) {
        return true;
    }
    if (type == nullptr || type->type != RF_JSON_ARRAY) {
        return false;
    }
    for (const struct rf_json *t = type->first; t != nullptr; t = t->next) {
        if (string_is(t, "string")) {
            return true;
        }
    }
    return false;
}

/* The tool named `name` (a function's schema), or null. */
static const struct rf_json *find_tool(const struct rf_json *tools, const char *name, size_t length)
{
    if (tools == nullptr || tools->type != RF_JSON_ARRAY) {
        return nullptr;
    }
    for (const struct rf_json *tool = tools->first; tool != nullptr; tool = tool->next) {
        const struct rf_json *fn = rf_json_get(tool, "function");
        fn = is_object(fn) ? fn : tool;
        const struct rf_json *n = rf_json_get(fn, "name");
        if (is_string(n) && n->length == length && memcmp(n->text, name, length) == 0) {
            return fn;
        }
    }
    return nullptr;
}

/* Whether the schema of tool `name` types parameter `param` as a string. */
static bool string_parameter(const struct rf_json *tools, const char *name, size_t name_length,
                             const char *param, size_t param_length)
{
    const struct rf_json *fn = find_tool(tools, name, name_length);
    const struct rf_json *props = rf_json_get(rf_json_get(fn, "parameters"), "properties");
    for (const struct rf_json *p = is_object(props) ? props->first : nullptr; p != nullptr;
         p = p->next) {
        if (p->key_length == param_length && memcmp(p->key, param, param_length) == 0) {
            return string_type(rf_json_get(p, "type"));
        }
    }
    return false;
}

/* An argument's value as JSON: a string if the schema says so or it is not JSON. Without the
 * memory to tell, out fails: a number must not turn into a string. */
static void argument_json(struct rf_buf *out, const char *v, size_t n, bool string)
{
    struct rf_json_doc doc = {0};
    if (!string && rf_json_parse(v, n, &doc, nullptr, 0)) {
        rf_json_write(out, doc.root, (struct rf_json_style){.compact = true});
        rf_json_free(&doc);
        return;
    }
    if (doc.out_of_memory) {
        rf_buf_fail(out);
    }
    rf_json_write_string(out, v, n);
}

/* The span up to `close` from *p (text ends at end), *p moved past it; false if none. */
static bool until(const char **p, const char *end, const char *close, const char **span,
                  size_t *length)
{
    const size_t k = strlen(close);
    for (const char *q = *p; (size_t)(end - q) >= k; q++) {
        if (memcmp(q, close, k) == 0) {
            *span = *p;
            *length = (size_t)(q - *p);
            *p = q + k;
            return true;
        }
    }
    return false;
}

static const char *skip_space(const char *p, const char *end)
{
    return p + space_before(p, (size_t)(end - p));
}

/* A call's XML (t, n bytes): \n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...
 * </function>\n. Its name and arguments (compact JSON) to s->calls; false if malformed. */
static bool parse_call(struct rf_chat_stream *s, const char *t, size_t n)
{
    const char *end = t + n;
    const char *p = skip_space(t, end);
    const char *name = nullptr;
    size_t name_length = 0;
    if (!starts(p, end, "<function=")) {
        return false;
    }
    p += strlen("<function=");
    if (!until(&p, end, ">", &name, &name_length) || s->n_calls == RF_CHAT_MAX_TOOL_CALLS) {
        return false;
    }
    struct rf_buf args = {0};
    rf_buf_append_char(&args, '{');
    bool ok = false;
    for (;;) {
        p = skip_space(p, end);
        if (starts(p, end, "</function>")) {
            ok = skip_space(p + strlen("</function>"), end) == end;
            break;
        }
        const char *param = nullptr;
        const char *value = nullptr;
        size_t param_length = 0;
        size_t value_length = 0;
        if (!starts(p, end, "<parameter=")) {
            break;
        }
        p += strlen("<parameter=");
        if (!until(&p, end, ">", &param, &param_length)) {
            break;
        }
        p += p < end && *p == '\n';
        if (!until(&p, end, "</parameter>", &value, &value_length)) {
            break;
        }
        value_length -= value_length > 0 && value[value_length - 1] == '\n';
        if (args.length > 1) {
            rf_buf_append_char(&args, ',');
        }
        rf_json_write_string(&args, param, param_length);
        rf_buf_append_char(&args, ':');
        argument_json(&args, value, value_length,
                      string_parameter(s->tools, name, name_length, param, param_length));
    }
    rf_buf_append_char(&args, '}');
    if (ok) {
        rf_chat_stream_call(s, name, name_length, &args);
    }
    rf_buf_free(&args);
    return ok;
}

enum {
    Q_HEAD = 0,     /* waiting for <function=NAME> */
    Q_NEXT = 1,     /* waiting for <parameter=P> or </function> */
    Q_STR_VAL = 2,  /* streaming a string parameter's value until </parameter> */
    Q_RAW_VAL = 3,  /* buffering a non-string parameter's value until </parameter> */
    Q_DONE = 4,     /* saw </function>, waiting for </tool_call> */
    Q_FALLBACK = 5, /* malformed before <function=...>, fall back to content */
};

static void consume_buf(struct rf_buf *b, size_t k)
{
    if (k == 0 || b->data == nullptr) {
        return;
    }
    const size_t rest = k < b->length ? b->length - k : 0;
    if (rest > 0) {
        memmove(b->data, b->data + k, rest);
    }
    rf_buf_truncate(b, rest);
}

static size_t find_tag(const char *p, size_t n, const char *tag)
{
    const size_t k = strlen(tag);
    for (size_t i = 0; i + k <= n; i++) {
        if (memcmp(p + i, tag, k) == 0) {
            return i;
        }
    }
    return SIZE_MAX;
}

static bool q_step_head(struct rf_chat_stream *s)
{
    const char *p = rf_buf_str(&s->json);
    const size_t ws = space_before(p, s->json.length);
    const size_t rem = s->json.length - ws;
    static const char open[] = "<function=";
    const size_t open_len = sizeof open - 1;
    if (rem == 0) {
        return false;
    }
    if (rem < open_len) {
        if (memcmp(p + ws, open, rem) != 0) {
            s->call_sub = Q_FALLBACK;
        }
        return false;
    }
    if (memcmp(p + ws, open, open_len) != 0) {
        s->call_sub = Q_FALLBACK;
        return false;
    }
    const size_t gt = find_tag(p + ws + open_len, rem - open_len, ">");
    if (gt == SIZE_MAX) {
        return false;
    }
    if (!rf_chat_stream_open_call(s, p + ws + open_len, gt)) {
        s->call_sub = Q_FALLBACK;
        return false;
    }
    rf_buf_append_char(&s->call_args, '{');
    consume_buf(&s->json, ws + open_len + gt + 1);
    s->call_sub = Q_NEXT;
    return true;
}

static bool q_step_next(struct rf_chat_stream *s)
{
    const char *p = rf_buf_str(&s->json);
    consume_buf(&s->json, space_before(p, s->json.length));
    p = rf_buf_str(&s->json);
    const size_t n = s->json.length;
    if (n == 0) {
        return false;
    }
    static const char end_fn[] = "</function>";
    if (n >= sizeof end_fn - 1 && memcmp(p, end_fn, sizeof end_fn - 1) == 0) {
        rf_buf_append_char(&s->call_args, '}');
        consume_buf(&s->json, sizeof end_fn - 1);
        s->call_sub = Q_DONE;
        return false;
    }
    static const char open_p[] = "<parameter=";
    const size_t open_len = sizeof open_p - 1;
    if (n < open_len || memcmp(p, open_p, open_len) != 0) {
        return false;
    }
    const size_t gt = find_tag(p + open_len, n - open_len, ">");
    if (gt == SIZE_MAX || open_len + gt + 1 == n) {
        return false; /* wait for the byte after '>' to drop an optional '\n' */
    }
    const char *param = p + open_len;
    const bool is_str =
        string_parameter(s->tools, rf_buf_str(&s->call_name), s->call_name.length, param, gt);
    if (s->call_params++ > 0) {
        rf_buf_append_char(&s->call_args, ',');
    }
    rf_json_write_string(&s->call_args, param, gt);
    rf_buf_append_char(&s->call_args, ':');
    const size_t after = open_len + gt + 1;
    consume_buf(&s->json, after + (p[after] == '\n' ? 1 : 0));
    if (is_str) {
        rf_buf_append_char(&s->call_args, '"');
        s->call_sub = Q_STR_VAL;
    } else {
        s->call_sub = Q_RAW_VAL;
    }
    return true;
}

static bool q_step_val(struct rf_chat_stream *s, bool as_string)
{
    static const char close_p[] = "</parameter>";
    const size_t close_len = sizeof close_p - 1;
    const char *p = rf_buf_str(&s->json);
    const size_t n = s->json.length;
    const size_t pos = find_tag(p, n, close_p);
    if (pos != SIZE_MAX) {
        const size_t val_len = pos > 0 && p[pos - 1] == '\n' ? pos - 1 : pos;
        if (as_string) {
            rf_chat_append_escaped(&s->call_args, p, val_len);
            rf_buf_append_char(&s->call_args, '"');
        } else {
            argument_json(&s->call_args, p, val_len, false);
        }
        consume_buf(&s->json, pos + close_len);
        s->call_sub = Q_NEXT;
        return true;
    }
    const size_t keep = close_len + 1; /* hold back "\n</parameter>" */
    if (as_string && n > keep) {
        size_t flush = n - keep;
        while (flush > 0 && (((unsigned char)p[flush]) & 0xC0u) == 0x80u) {
            flush--;
        }
        rf_chat_append_escaped(&s->call_args, p, flush);
        consume_buf(&s->json, flush);
    }
    return false;
}

static void q_stream_advance(struct rf_chat_stream *s)
{
    bool again = true;
    while (again) {
        if (s->call_sub == Q_HEAD) {
            again = q_step_head(s);
        } else if (s->call_sub == Q_NEXT) {
            again = q_step_next(s);
        } else if (s->call_sub == Q_STR_VAL || s->call_sub == Q_RAW_VAL) {
            again = q_step_val(s, s->call_sub == Q_STR_VAL);
        } else {
            again = false;
        }
    }
    if (s->json.failed || s->pending.failed || s->call_args.failed) {
        s->failed = true;
    }
}

/* A <tool_call> ended (by </tool_call>, or cut short): a call, or its text as content. */
static void end_call(struct rf_chat_stream *s, bool closed)
{
    if (s->stream_calls) {
        rf_utf8_drain(&s->pending, &s->json, true);
        if (s->call_open) {
            if (closed) {
                q_stream_advance(s);
            }
            if (s->json.failed || s->pending.failed || s->call_args.failed) {
                s->failed = true;
            }
            s->call_open = false;
            s->call_sub = Q_HEAD;
            rf_buf_truncate(&s->json, 0);
            rf_buf_truncate(&s->pending, 0);
            return;
        }
        s->call_sub = Q_HEAD;
    }
    struct rf_buf text = {0};
    rf_utf8_drain(&s->json, &text, true);
    if (!closed || !parse_call(s, rf_buf_str(&text), text.length)) {
        rf_buf_append_str(&s->content, "<tool_call>");
        rf_buf_append(&s->content, rf_buf_str(&text), text.length);
        if (closed) {
            rf_buf_append_str(&s->content, "</tool_call>");
        }
    }
    rf_buf_free(&text);
    rf_buf_truncate(&s->json, 0);
}

/* The current block's text out, its trailing whitespace dropped. */
static void end_block(struct rf_chat_stream *s, bool closed)
{
    if (s->state == CALL) {
        end_call(s, closed);
    } else {
        feed_text(s, "", 0, true);
    }
    rf_buf_truncate(&s->pending, 0);
    rf_buf_truncate(&s->space, 0);
    s->started = false;
}

static bool turn_end(const struct rf_chat_stream *s, int32_t id)
{
    for (size_t i = 0; i < sizeof s->sp.qwen4.turn_ends / sizeof s->sp.qwen4.turn_ends[0]; i++) {
        if (s->sp.qwen4.turn_ends[i] == id) {
            return true;
        }
    }
    return false;
}

static void qwen4_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n)
{
    if (s->done) {
        return;
    }
    if (turn_end(s, id)) {
        end_block(s, false);
        s->done = true;
    } else if (id == s->sp.qwen4.think || id == s->sp.qwen4.think_end || id == s->sp.qwen4.call) {
        end_block(s, false);
        if (id == s->sp.qwen4.think) {
            s->state = THINK;
        } else if (id == s->sp.qwen4.think_end) {
            s->state = TEXT;
        } else {
            s->state = CALL;
            s->call_sub = Q_HEAD;
        }
    } else if (id == s->sp.qwen4.call_end) {
        if (s->state == CALL) {
            end_block(s, true);
            s->state = TEXT;
        }
    } else if (s->state == CALL) {
        if (s->stream_calls) {
            rf_buf_append(&s->pending, bytes, n);
            rf_utf8_drain(&s->pending, &s->json, false);
            q_stream_advance(s);
        } else {
            rf_buf_append(&s->json, bytes, n);
        }
    } else {
        feed_text(s, bytes, n, false);
    }
}

static void qwen4_finish(struct rf_chat_stream *s)
{
    end_block(s, false);
    s->state = TEXT;
}

static bool qwen4_load_specials(const struct rf_tokenizer *t, struct rf_chat_specials *sp,
                                int32_t *eos, int32_t *reply_header)
{
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_QWEN4,
        .qwen4 = {.think = find_token(t, "<think>"),
                  .think_end = find_token(t, "</think>"),
                  .call = find_token(t, "<tool_call>"),
                  .call_end = find_token(t, "</tool_call>"),
                  .turn_ends = {find_token(t, "<|im_end|>"), find_token(t, "<|endoftext|>"),
                                find_token(t, "<|im_start|>")}}};
    *eos = sp->qwen4.turn_ends[0];
    *reply_header = sp->qwen4.turn_ends[2];
    return sp->qwen4.think >= 0 && sp->qwen4.think_end >= 0 && sp->qwen4.call >= 0 &&
           sp->qwen4.call_end >= 0 && sp->qwen4.turn_ends[0] >= 0 && sp->qwen4.turn_ends[1] >= 0 &&
           sp->qwen4.turn_ends[2] >= 0;
}

static bool qwen4_starts_in_think(const struct rf_chat_prompt *prompt)
{
    const char *ptxt = rf_buf_str(&prompt->text);
    const size_t plen = prompt->text.length;
    return (plen >= 7 && memcmp(ptxt + plen - 7, "<think>", 7) == 0) ||
           (plen >= 8 && memcmp(ptxt + plen - 8, "<think>\n", 8) == 0);
}

const struct rf_chat_ops rf_chat_qwen4_ops = {
    .load_specials = qwen4_load_specials,
    .starts_in_think = qwen4_starts_in_think,
    .render = qwen4_render,
    .begin = qwen4_begin,
    .token = qwen4_token,
    .finish = qwen4_finish,
};

/*
 * Muse Glimmer 1.5 / Muse Spark ATEM chat format (rf_chat.h):
 * Hand-written implementation of tokenizer.chat_template from Muse-Glimmer-1.5-30B-NVFP4.gguf
 * plus streaming & non-streaming output parser for:
 *   <|start|>assistant to=self<|message|>REASONING<|eom|>
 *   <|start|>assistant to=commentary<|message|>CONTENT<|eom|>
 *   <|start|>assistant
 * to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eom|>/<|eot|>
 *   <|start|>assistant to=user<|message|>CONTENT<|eot|>
 */
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_internal.h"
#include "rf_json.h"

#include <ctype.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers */

static bool is_object(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_OBJECT;
}

static bool is_none(const struct rf_json *v)
{
    return v == nullptr || v->type == RF_JSON_NULL;
}

static const struct rf_json *setting(const struct rf_json *request, const char *key)
{
    const struct rf_json *v = rf_json_get(request, key);
    return v != nullptr ? v : rf_json_get(rf_json_get(request, "chat_template_kwargs"), key);
}

static void append_attr_char(struct rf_buf *out, char ch)
{
    switch (ch) {
    case '&':
        rf_buf_append_str(out, "&amp;");
        break;
    case '"':
        rf_buf_append_str(out, "&quot;");
        break;
    case '\'':
        rf_buf_append_str(out, "&#39;");
        break;
    case '<':
        rf_buf_append_str(out, "&lt;");
        break;
    case '>':
        rf_buf_append_str(out, "&gt;");
        break;
    default:
        rf_buf_append_char(out, ch);
        break;
    }
}

static size_t append_esc_special(struct rf_buf *out, const char *s, size_t rem, bool attr)
{
    if (rem >= 2 && s[0] == '<' && s[1] == '|') {
        rf_buf_append_str(out, attr ? "&lt; |" : "< |");
        return 2;
    }
    if (rem >= 7 && memcmp(s, "<image>", 7) == 0) {
        rf_buf_append_str(out, attr ? "&lt; image&gt;" : "< image>");
        return 7;
    }
    if (rem >= 7 && memcmp(s, "<video>", 7) == 0) {
        rf_buf_append_str(out, attr ? "&lt; video&gt;" : "< video>");
        return 7;
    }
    return 0;
}

/* Neutralise control sequences as the Jinja esc() macro does:
 * "<|" -> "< |", "<image>" -> "< image>", "<video>" -> "< video>". */
static void append_esc(struct rf_buf *out, const char *s, size_t n, bool header, bool attr)
{
    size_t i = 0;
    while (i < n) {
        const size_t skip = append_esc_special(out, s + i, n - i, attr);
        if (skip > 0) {
            i += skip;
            continue;
        }
        char ch = s[i++];
        if (header && (ch == '\r' || ch == '\n')) {
            ch = ' ';
        }
        if (attr) {
            append_attr_char(out, ch);
        } else {
            rf_buf_append_char(out, ch);
        }
    }
}

static void append_esc_plain(struct rf_chat_prompt *p, const char *s, size_t n, bool header,
                             bool attr)
{
    const size_t from = plain_begin(p);
    append_esc(&p->text, s, n, header, attr);
    rf_chat_plain_end(p, from);
}

/* {{ v | tojson }}: Python json.dumps style (": ", ", ") matching Jinja2's tojson filter. */
static void tojson(struct rf_buf *out, const struct rf_json *v)
{
    rf_json_write(out, v, (struct rf_json_style){0});
}

static void tojson_esc(struct rf_buf *out, const struct rf_json *v)
{
    struct rf_buf tmp = {0};
    tojson(&tmp, v);
    if (tmp.failed) {
        rf_buf_fail(out);
    } else {
        append_esc(out, rf_buf_str(&tmp), tmp.length, false, false);
    }
    rf_buf_free(&tmp);
}

/* Case-sensitive substring replace for the system instructions reasoning-effort wording. */
static void replace_all(struct rf_buf *buf, const char *from, const char *to)
{
    const size_t flen = strlen(from);
    const size_t tlen = strlen(to);
    const char *s = rf_buf_str(buf);
    const size_t n = buf->length;
    if (n < flen) {
        return;
    }
    struct rf_buf out = {0};
    size_t i = 0;
    while (i < n) {
        if (i + flen <= n && memcmp(s + i, from, flen) == 0) {
            rf_buf_append(&out, to, tlen);
            i += flen;
        } else {
            rf_buf_append_char(&out, s[i++]);
        }
    }
    rf_buf_free(buf);
    *buf = out;
}

static bool contains_ci(const char *s, size_t n, const char *needle)
{
    const size_t m = strlen(needle);
    if (m == 0 || n < m) {
        return false;
    }
    for (size_t i = 0; i + m <= n; i++) {
        bool ok = true;
        for (size_t j = 0; j < m && ok; j++) {
            ok = tolower((unsigned char)s[i + j]) == tolower((unsigned char)needle[j]);
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

/* ---------------------------------------------------------------- content rendering */

static void append_text_target(struct rf_chat_prompt *p, struct rf_buf *dst, const char *text,
                               size_t len)
{
    if (dst == &p->text) {
        append_esc_plain(p, text, len, false, false);
    } else {
        append_esc(dst, text, len, false, false);
    }
}

static bool render_content_part(const struct rf_json *part, struct rf_chat_prompt *p,
                                struct rf_buf *dst, bool can_image, char *error, size_t error_size)
{
    if (!is_object(part)) {
        return fail(error, error_size, "a content part must be an object");
    }
    const struct rf_json *type = rf_json_get(part, "type");
    if (string_is(type, "text") || string_is(type, "input_text") ||
        string_is(type, "output_text")) {
        const struct rf_json *t = rf_json_get(part, "text");
        if (is_none(t)) {
            return true;
        }
        if (!is_string(t)) {
            return fail(error, error_size, "a text part's text must be a string");
        }
        append_text_target(p, dst, t->text, t->length);
        return true;
    }
    if (string_is(type, "image_url") || string_is(type, "input_image") ||
        string_is(type, "image")) {
        if (!can_image || dst != &p->text) {
            return fail(error, error_size, "images are only supported in user/tool messages");
        }
        rf_buf_append_str(&p->text, "<|image_start|>");
        if (!rf_chat_image_url(p, part, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "<|image_end|>");
        return true;
    }
    if (string_is(type, "video_url") || string_is(type, "input_video")) {
        if (!can_image || dst != &p->text) {
            return fail(error, error_size, "videos are only supported in user/tool messages");
        }
        rf_buf_append_str(&p->text, "<|vid_start|>");
        if (!rf_chat_video_url(p, part, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "<|vid_end|>");
        return true;
    }
    if (string_is(type, "video")) {
        return fail(error, error_size, "videos must use video_url with a base64 data: URI");
    }
    return true;
}

static bool render_content_to(const struct rf_json *content, struct rf_chat_prompt *p,
                              struct rf_buf *dst, bool can_image, char *error, size_t error_size)
{
    if (is_none(content)) {
        return true;
    }
    if (is_string(content)) {
        append_text_target(p, dst, content->text, content->length);
        return true;
    }
    if (content->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "message content must be a string or a list of parts");
    }
    for (const struct rf_json *part = content->first; part != nullptr; part = part->next) {
        if (!render_content_part(part, p, dst, can_image, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* ---------------------------------------------------------------- tool definitions */

static void render_fn_line(struct rf_buf *out, const char *name, size_t name_len,
                           const struct rf_json *fn, bool deferred)
{
    const struct rf_json *desc = rf_json_get(fn, "description");
    const char *dtext = is_string(desc) ? desc->text : "";
    const size_t dlen = is_string(desc) ? desc->length : 0;

    rf_buf_append_str(out, "\n{\"name\": ");
    struct rf_buf qn = {0};
    rf_json_write_string(&qn, name, name_len);
    append_esc(out, rf_buf_str(&qn), qn.length, false, false);
    rf_buf_free(&qn);

    if (deferred) {
        struct rf_buf db = {0};
        rf_buf_append(&db, dtext, dlen);
        rf_buf_append_str(&db, " [deferred: use tool_search to load full schema]");
        struct rf_buf qd = {0};
        rf_json_write_string(&qd, rf_buf_str(&db), db.length);
        rf_buf_append_str(out, ", \"description\": ");
        append_esc(out, rf_buf_str(&qd), qd.length, false, false);
        rf_buf_append_str(out, ", \"defer_loading\": true}");
        rf_buf_free(&qd);
        rf_buf_free(&db);
        return;
    }

    rf_buf_append_str(out, ", \"description\": ");
    struct rf_buf qd = {0};
    rf_json_write_string(&qd, dtext, dlen);
    append_esc(out, rf_buf_str(&qd), qd.length, false, false);
    rf_buf_free(&qd);

    rf_buf_append_str(out, ", \"parameters\": ");
    const struct rf_json *params = rf_json_get(fn, "parameters");
    if (!is_object(params) || params->count == 0) {
        rf_buf_append_str(
            out, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (rf_json_get(params, "additionalProperties") == nullptr) {
        struct rf_buf pj = {0};
        tojson(&pj, params);
        if (pj.length > 0 && rf_buf_str(&pj)[pj.length - 1] == '}') {
            rf_buf_truncate(&pj, pj.length - 1);
            rf_buf_append_str(&pj, ", \"additionalProperties\": false}");
        }
        append_esc(out, rf_buf_str(&pj), pj.length, false, false);
        rf_buf_free(&pj);
    } else {
        tojson_esc(out, params);
    }
    rf_buf_append_char(out, '}');
}

static bool render_tool_defs(struct rf_buf *out, const struct rf_json *tools, char *error,
                             size_t error_size)
{
    if (tools->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tools must be an array");
    }
    rf_buf_append_str(
        out,
        "In this environment you have access to a set of tools you can use to answer the user's "
        "question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the "
        "following:\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should "
        "use JSON format. Note that spaces for string values are not stripped. The output is not "
        "expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n");

    struct rf_buf meta = {0};
    struct rf_buf fns = {0};
    bool loose = false;

    for (const struct rf_json *t = tools->first; t != nullptr; t = t->next) {
        if (!is_object(t)) {
            rf_buf_free(&meta);
            rf_buf_free(&fns);
            return fail(error, error_size, "a tool must be an object");
        }
        const struct rf_json *fn = rf_json_get(t, "function");
        const struct rf_json *holder = is_object(fn) ? fn : t;
        const struct rf_json *name = rf_json_get(holder, "name");
        if (!is_string(name) || name->length == 0) {
            rf_buf_free(&meta);
            rf_buf_free(&fns);
            return fail(error, error_size, "a tool must have a string name");
        }
        if (!loose) {
            rf_buf_append_str(&meta, "\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
        }
        const bool def = truthy(rf_json_get(holder, "defer_loading"));
        render_fn_line(&fns, name->text, name->length, holder, def);
    }

    rf_buf_append_str(out, "// Tool metadata");
    rf_buf_append(out, rf_buf_str(&meta), meta.length);
    rf_buf_append_str(out, "\n// Function schemas");
    rf_buf_append(out, rf_buf_str(&fns), fns.length);
    rf_buf_free(&meta);
    rf_buf_free(&fns);

    rf_buf_append_str(
        out,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool "
        "calls, emit each call as its own message (one tool call per message) in consecutive "
        "messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as "
        "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n"
        "\"multiple\" lines\n"
        "</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in "
        "parallel, emit them across separate messages in the same assistant turn, one per "
        "message.");
    return true;
}

static void render_valid_recipients(struct rf_buf *out, const struct rf_json *tools)
{
    rf_buf_append_str(
        out,
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue "
        "working, including messages sent to the user before or between tool calls.\n");

    const char *first_tool = nullptr;
    size_t first_len = 0;
    if (truthy(tools) && tools->type == RF_JSON_ARRAY) {
        for (const struct rf_json *t = tools->first; t != nullptr; t = t->next) {
            const struct rf_json *fn = rf_json_get(t, "function");
            const struct rf_json *holder = is_object(fn) ? fn : t;
            const struct rf_json *name = rf_json_get(holder, "name");
            if (is_string(name) && name->length > 0) {
                first_tool = name->text;
                first_len = name->length;
                break;
            }
        }
        rf_buf_append_str(out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }

    rf_buf_append_str(
        out,
        "- \"user\": messages that end the assistant turn, such as a completed response or "
        "clarification question that waits for the user's reply; do not use for pre-tool updates "
        "or partial responses.\n\n# Valid recipients: \"self\", \"commentary\"");
    if (first_tool != nullptr) {
        rf_buf_append_str(out, ", \"[func_name] (e.g., ");
        append_esc(out, first_tool, first_len, true, false);
        rf_buf_append_str(out, ")\"");
    }
    rf_buf_append_str(out, ", \"user\".");
}

/* ---------------------------------------------------------------- ATEM call rendering */

static void render_atem_value(struct rf_chat_prompt *p, const struct rf_json *v)
{
    if (v->type == RF_JSON_TRUE) {
        rf_buf_append_str(&p->text, "true");
    } else if (v->type == RF_JSON_FALSE) {
        rf_buf_append_str(&p->text, "false");
    } else if (v->type == RF_JSON_NULL) {
        rf_buf_append_str(&p->text, "null");
    } else if (v->type == RF_JSON_OBJECT || v->type == RF_JSON_ARRAY) {
        const size_t from = plain_begin(p);
        tojson_esc(&p->text, v);
        rf_chat_plain_end(p, from);
    } else if (v->type == RF_JSON_STRING) {
        append_esc_plain(p, v->text, v->length, false, false);
    } else {
        /* Number */
        const size_t from = plain_begin(p);
        rf_buf_append(&p->text, v->text, v->length);
        rf_chat_plain_end(p, from);
    }
}

static bool render_atem_args(const struct rf_json *args, struct rf_chat_prompt *p, char *error,
                             size_t error_size)
{
    if (is_none(args)) {
        return true;
    }
    struct rf_json_doc parsed = {0};
    const struct rf_json *obj = args;
    if (is_string(args)) {
        size_t ws = 0;
        while (ws < args->length && isspace((unsigned char)args->text[ws])) {
            ws++;
        }
        if (ws == args->length) {
            return true;
        }
        if (!rf_json_parse(args->text, args->length, &parsed, nullptr, 0)) {
            return fail(error, error_size, "tool call arguments are not valid JSON");
        }
        obj = parsed.root;
    }
    if (!is_object(obj)) {
        rf_json_free(&parsed);
        return fail(error, error_size, "tool_call.function.arguments must be a JSON object");
    }
    for (const struct rf_json *kv = obj->first; kv != nullptr; kv = kv->next) {
        rf_buf_append_str(&p->text, "<atem:parameter name=\"");
        append_esc_plain(p, kv->key, kv->key_length, true, true);
        rf_buf_append_str(&p->text, "\">");
        render_atem_value(p, kv);
        rf_buf_append_str(&p->text, "</atem:parameter>\n");
    }
    rf_json_free(&parsed);
    return true;
}

static bool render_atem_call(const struct rf_json *tc, struct rf_chat_prompt *p, char *error,
                             size_t error_size)
{
    if (!is_object(tc)) {
        return fail(error, error_size, "a tool call must be an object");
    }
    const struct rf_json *fn = rf_json_get(tc, "function");
    const struct rf_json *holder = is_object(fn) ? fn : tc;
    const struct rf_json *name = rf_json_get(holder, "name");
    if (!is_string(name) || name->length == 0) {
        return fail(error, error_size, "a tool call must have a string name");
    }
    rf_buf_append_str(&p->text, "<atem:function_calls>\n<atem:invoke name=\"");
    append_esc_plain(p, name->text, name->length, true, true);
    rf_buf_append_str(&p->text, "\">\n");
    if (!render_atem_args(rf_json_get(holder, "arguments"), p, error, error_size)) {
        return false;
    }
    rf_buf_append_str(&p->text, "</atem:invoke>\n</atem:function_calls>");
    return true;
}

/* ---------------------------------------------------------------- full render */

static bool effort_strength(const struct rf_json *request, int *strength, char *error,
                            size_t error_size)
{
    const struct rf_json *v = rf_chat_reasoning_effort(request);
    if (is_none(v) || (is_string(v) && v->length == 0)) {
        *strength = 512; /* default: xhigh */
        return true;
    }
    if (!is_string(v)) {
        return fail(error, error_size,
                    "Unsupported reasoning_effort. Expected one of: low, medium, high, xhigh.");
    }
    if (string_is(v, "low") || string_is(v, "none") || string_is(v, "minimal")) {
        *strength = 8;
        return true;
    }
    if (string_is(v, "medium")) {
        *strength = 32;
        return true;
    }
    if (string_is(v, "high")) {
        *strength = 256;
        return true;
    }
    if (string_is(v, "xhigh") || string_is(v, "max")) {
        *strength = 512;
        return true;
    }
    return fail(error, error_size,
                "Unsupported reasoning_effort. Expected one of: low, medium, high, xhigh.");
}

static const struct rf_json *lookup_tool_name(const struct rf_json *messages,
                                              const struct rf_json *tcid)
{
    if (!is_string(tcid)) {
        return nullptr;
    }
    const struct rf_json *found = nullptr;
    for (const struct rf_json *m = messages->first; m != nullptr; m = m->next) {
        const struct rf_json *calls = rf_json_get(m, "tool_calls");
        if (calls == nullptr || calls->type != RF_JSON_ARRAY) {
            continue;
        }
        for (const struct rf_json *tc = calls->first; tc != nullptr; tc = tc->next) {
            const struct rf_json *id = rf_json_get(tc, "id");
            if (is_string(id) && id->length == tcid->length &&
                memcmp(id->text, tcid->text, id->length) == 0) {
                const struct rf_json *fn = rf_json_get(tc, "function");
                const struct rf_json *nm = rf_json_get(is_object(fn) ? fn : tc, "name");
                if (is_string(nm)) {
                    found = nm;
                }
            }
        }
    }
    return found;
}

static bool render_system_turn(const struct rf_json *request, const struct rf_buf *instr,
                               int strength, struct rf_chat_prompt *p, char *error,
                               size_t error_size)
{
    const struct rf_json *tools = rf_json_get(request, "tools");
    const struct rf_json *rf = rf_json_get(request, "response_format");
    const struct rf_json *cur_date = setting(request, "current_date");
    const struct rf_json *cutoff = setting(request, "cutoff_date");

    rf_buf_append_str(&p->text, "<|begin_of_text|><|start|>system<|message|>");
    const size_t sys_from = plain_begin(p);

    rf_buf_append_str(
        &p->text,
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: ");
    if (is_string(cutoff) && cutoff->length > 0) {
        append_esc(&p->text, cutoff->text, cutoff->length, true, false);
    } else {
        rf_buf_append_str(&p->text, "2026-02-28");
    }
    rf_buf_append_char(&p->text, '.');

    if (is_string(cur_date) && cur_date->length > 0) {
        rf_buf_append_str(&p->text, "\n\nCurrent date: ");
        append_esc(&p->text, cur_date->text, cur_date->length, true, false);
        rf_buf_append_char(&p->text, '.');
    }
    if (instr->length > 0) {
        rf_buf_append_str(&p->text, "\n\n");
        rf_buf_append(&p->text, rf_buf_str(instr), instr->length);
    }
    if (truthy(tools)) {
        rf_buf_append_str(&p->text, "\n\n");
        if (!render_tool_defs(&p->text, tools, error, error_size)) {
            return false;
        }
    }
    if (is_object(rf) && string_is(rf_json_get(rf, "type"), "json_schema")) {
        const struct rf_json *js = rf_json_get(rf, "json_schema");
        const struct rf_json *sc = is_object(js) ? rf_json_get(js, "schema") : nullptr;
        if (is_object(sc)) {
            rf_buf_append_str(&p->text,
                              "\n\nIn your final response to the user's latest message the output "
                              "must adhere to the following json schema: ");
            tojson_esc(&p->text, sc);
        }
    }
    if (!contains_ci(rf_buf_str(instr), instr->length, "reasoning strength:")) {
        char line[64];
        const int n = snprintf(line, sizeof line, "\n\nReasoning strength: %d.", strength);
        if (n > 0) {
            rf_buf_append(&p->text, line, (size_t)n);
        }
    }
    rf_buf_append_str(&p->text, "\n\n");
    render_valid_recipients(&p->text, tools);
    rf_chat_plain_end(p, sys_from);
    rf_buf_append_str(&p->text, "<|eot|>");
    p->head_end = p->text.length;
    return true;
}

static bool render_tool_turn(const struct rf_json *messages, const struct rf_json *m,
                             struct rf_chat_prompt *p, char *error, size_t error_size)
{
    const struct rf_json *tname = rf_json_get(m, "name");
    if (!is_string(tname) || tname->length == 0) {
        tname = lookup_tool_name(messages, rf_json_get(m, "tool_call_id"));
        if (tname == nullptr) {
            tname = rf_json_get(m, "tool_call_id");
        }
    }
    if (!is_string(tname) || tname->length == 0) {
        return fail(error, error_size, "tool message has no name and no matching tool_call_id");
    }
    rf_buf_append_str(&p->text, "<|start|>tool ");
    append_esc_plain(p, tname->text, tname->length, true, false);
    rf_buf_append_str(&p->text, "<|message|><tool_output name=\"");
    append_esc_plain(p, tname->text, tname->length, true, true);
    rf_buf_append_str(&p->text, "\">\n");
    if (!render_content_to(rf_json_get(m, "content"), p, &p->text, true, error, error_size)) {
        return false;
    }
    rf_buf_append_str(&p->text, "\n</tool_output><|eot|>");
    return true;
}

static bool render_assistant_calls(const struct rf_json *calls, const struct rf_buf *body,
                                   const char *end_tok, struct rf_chat_prompt *p, char *error,
                                   size_t error_size)
{
    if (calls->type != RF_JSON_ARRAY) {
        return fail(error, error_size, "tool_calls must be an array");
    }
    if (body->length > 0) {
        rf_buf_append_str(&p->text, "<|start|>assistant to=commentary<|message|>");
        const size_t bf = plain_begin(p);
        rf_buf_append(&p->text, rf_buf_str(body), body->length);
        rf_chat_plain_end(p, bf);
        rf_buf_append_str(&p->text, "<|eom|>");
    }
    for (const struct rf_json *tc = calls->first; tc != nullptr; tc = tc->next) {
        const struct rf_json *fn = rf_json_get(tc, "function");
        const struct rf_json *holder = is_object(fn) ? fn : tc;
        const struct rf_json *nm = rf_json_get(holder, "name");
        if (!is_string(nm) || nm->length == 0) {
            return fail(error, error_size, "a tool call must have a string name");
        }
        rf_buf_append_str(&p->text, "<|start|>assistant to=");
        append_esc_plain(p, nm->text, nm->length, true, false);
        rf_buf_append_str(&p->text, "<|message|>");
        if (!render_atem_call(tc, p, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, tc->next == nullptr ? end_tok : "<|eom|>");
    }
    return true;
}

static bool render_assistant_turn(const struct rf_json *m, const char *end_tok,
                                  struct rf_chat_prompt *p, char *error, size_t error_size)
{
    const struct rf_json *reasoning = rf_json_get(m, "reasoning_content");
    if (!truthy(reasoning)) {
        reasoning = rf_json_get(m, "reasoning");
    }
    if (is_string(reasoning) && reasoning->length > 0) {
        rf_buf_append_str(&p->text, "<|start|>assistant to=self<|message|>");
        append_esc_plain(p, reasoning->text, reasoning->length, false, false);
        rf_buf_append_str(&p->text, "<|eom|>");
    }

    const struct rf_json *calls = rf_json_get(m, "tool_calls");
    struct rf_buf body = {0};
    if (!render_content_to(rf_json_get(m, "content"), p, &body, false, error, error_size)) {
        rf_buf_free(&body);
        return false;
    }

    bool ok = true;
    if (truthy(calls)) {
        ok = render_assistant_calls(calls, &body, end_tok, p, error, error_size);
    } else if (body.length > 0 || !truthy(reasoning)) {
        const struct rf_json *recip = rf_json_get(m, "recipient");
        const bool has_recip = is_string(recip) && recip->length > 0;
        const char *rtext = has_recip ? recip->text : "user";
        const size_t rlen = has_recip ? recip->length : 4;
        bool end_turn = truthy(rf_json_get(m, "end_turn"));
        if (rlen == 4 && memcmp(rtext, "user", 4) == 0) {
            end_turn = true;
        } else if ((rlen == 4 && memcmp(rtext, "self", 4) == 0) ||
                   (rlen == 10 && memcmp(rtext, "commentary", 10) == 0)) {
            end_turn = false;
        }
        rf_buf_append_str(&p->text, "<|start|>assistant to=");
        append_esc_plain(p, rtext, rlen, true, false);
        rf_buf_append_str(&p->text, "<|message|>");
        if (body.length > 0) {
            const size_t bf = plain_begin(p);
            rf_buf_append(&p->text, rf_buf_str(&body), body.length);
            rf_chat_plain_end(p, bf);
        }
        rf_buf_append_str(&p->text, end_turn ? "<|eot|>" : "<|eom|>");
    }
    rf_buf_free(&body);
    return ok;
}

static bool render_message_turn(const struct rf_json *messages, const struct rf_json *m,
                                struct rf_chat_prompt *p, char *error, size_t error_size)
{
    if (!is_object(m)) {
        return fail(error, error_size, "a message must be an object");
    }
    const struct rf_json *role = rf_json_get(m, "role");
    if (!is_string(role)) {
        return fail(error, error_size, "every message must have a string role");
    }
    const struct rf_json *next_role = is_object(m->next) ? rf_json_get(m->next, "role") : nullptr;
    const bool same_next = is_string(next_role) && next_role->length == role->length &&
                           memcmp(next_role->text, role->text, role->length) == 0;
    const char *end_tok = same_next ? "<|eom|>" : "<|eot|>";

    if (string_is(role, "system") || string_is(role, "developer")) {
        rf_buf_append_str(&p->text, "<|start|>");
        rf_buf_append(&p->text, role->text, role->length);
        rf_buf_append_str(&p->text, "<|message|>");
        if (!render_content_to(rf_json_get(m, "content"), p, &p->text, false, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "<|eot|>");
        return true;
    }
    if (string_is(role, "user")) {
        rf_buf_append_str(&p->text, "<|start|>user<|message|>");
        if (!render_content_to(rf_json_get(m, "content"), p, &p->text, true, error, error_size)) {
            return false;
        }
        rf_buf_append_str(&p->text, "<|eot|>");
        return true;
    }
    if (string_is(role, "tool")) {
        return render_tool_turn(messages, m, p, error, error_size);
    }
    if (string_is(role, "assistant")) {
        return render_assistant_turn(m, end_tok, p, error, error_size);
    }
    return fail(error, error_size, "unknown message role");
}

static bool muse_render(const struct rf_json *request, struct rf_chat_prompt *p, char *error,
                        size_t error_size)
{
    const struct rf_json *messages = rf_json_get(request, "messages");
    if (messages == nullptr || messages->type != RF_JSON_ARRAY || messages->count == 0) {
        return fail(error, error_size, "messages must be a non-empty array");
    }
    int strength = 512;
    if (!effort_strength(request, &strength, error, error_size)) {
        return false;
    }

    const struct rf_json *first = messages->first;
    const struct rf_json *rest = first;
    struct rf_buf instr = {0};
    if (is_object(first) && (string_is(rf_json_get(first, "role"), "system") ||
                             string_is(rf_json_get(first, "role"), "developer"))) {
        if (!render_content_to(rf_json_get(first, "content"), p, &instr, false, error,
                               error_size)) {
            rf_buf_free(&instr);
            return false;
        }
        replace_all(&instr, "Reasoning effort", "Reasoning strength");
        replace_all(&instr, "Reasoning Effort", "Reasoning Strength");
        replace_all(&instr, "reasoning effort", "reasoning strength");
        replace_all(&instr, "REASONING EFFORT", "REASONING STRENGTH");
        rest = first->next;
    }

    const bool sys_ok = render_system_turn(request, &instr, strength, p, error, error_size);
    rf_buf_free(&instr);
    if (!sys_ok) {
        return false;
    }

    for (const struct rf_json *m = rest; m != nullptr; m = m->next) {
        if (!render_message_turn(messages, m, p, error, error_size)) {
            return false;
        }
    }

    p->reply_start = p->text.length;
    rf_buf_append_str(&p->text, "<|start|>assistant");
    return !p->text.failed && !p->plain.failed && !p->images.failed;
}

/* ---------------------------------------------------------------- output stream parser */

enum {
    M_HEADER = 0, /* reading header up to <|message|> (e.g. " to=self", "assistant to=user") */
    M_WAIT = 1,   /* after <|eom|>, waiting for <|start|> of next block */
    M_THINK = 2,  /* body of to=self -> reasoning */
    M_TEXT = 3,   /* body of to=user / to=commentary -> content */
    M_CALL = 4,   /* body of to=<tool> -> ATEM XML */
};

enum {
    A_HEAD = 0,     /* waiting for <atem:invoke name="..."> */
    A_NEXT = 1,     /* waiting for <atem:parameter name="..."> or </atem:invoke> */
    A_STR_VAL = 2,  /* streaming string param value until </atem:parameter> */
    A_RAW_VAL = 3,  /* buffering non-string param value until </atem:parameter> */
    A_DONE = 4,     /* saw </atem:invoke> */
    A_FALLBACK = 5, /* malformed ATEM */
};

static size_t skip_ws(const char *p, size_t n)
{
    size_t i = 0;
    while (i < n && isspace((unsigned char)p[i])) {
        i++;
    }
    return i;
}

static size_t find_str(const char *p, size_t n, const char *needle)
{
    const size_t k = strlen(needle);
    for (size_t i = 0; i + k <= n; i++) {
        if (memcmp(p + i, needle, k) == 0) {
            return i;
        }
    }
    return SIZE_MAX;
}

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

static void unescape_attr(const char *s, size_t n, struct rf_buf *out)
{
    size_t i = 0;
    while (i < n) {
        if (i + 5 <= n && memcmp(s + i, "&amp;", 5) == 0) {
            rf_buf_append_char(out, '&');
            i += 5;
        } else if (i + 6 <= n && memcmp(s + i, "&quot;", 6) == 0) {
            rf_buf_append_char(out, '"');
            i += 6;
        } else if (i + 5 <= n && memcmp(s + i, "&#39;", 5) == 0) {
            rf_buf_append_char(out, '\'');
            i += 5;
        } else if (i + 4 <= n && memcmp(s + i, "&lt;", 4) == 0) {
            rf_buf_append_char(out, '<');
            i += 4;
        } else if (i + 4 <= n && memcmp(s + i, "&gt;", 4) == 0) {
            rf_buf_append_char(out, '>');
            i += 4;
        } else {
            rf_buf_append_char(out, s[i++]);
        }
    }
}

/* True if the tool's JSON schema types `param` as "string". */
static bool string_parameter(const struct rf_json *tools, const char *fn_name, size_t fn_len,
                             const char *param, size_t param_len)
{
    if (tools == nullptr || tools->type != RF_JSON_ARRAY) {
        return false;
    }
    for (const struct rf_json *t = tools->first; t != nullptr; t = t->next) {
        const struct rf_json *fn = rf_json_get(t, "function");
        const struct rf_json *holder = is_object(fn) ? fn : t;
        const struct rf_json *nm = rf_json_get(holder, "name");
        if (!is_string(nm) || nm->length != fn_len || memcmp(nm->text, fn_name, fn_len) != 0) {
            continue;
        }
        const struct rf_json *params = rf_json_get(holder, "parameters");
        const struct rf_json *props =
            is_object(params) ? rf_json_get(params, "properties") : nullptr;
        if (props == nullptr || props->type != RF_JSON_OBJECT) {
            return false;
        }
        for (const struct rf_json *pr = props->first; pr != nullptr; pr = pr->next) {
            if (pr->key_length == param_len && memcmp(pr->key, param, param_len) == 0) {
                const struct rf_json *ty = rf_json_get(pr, "type");
                return string_is(ty, "string");
            }
        }
        return false;
    }
    return false;
}

static void write_param_json(struct rf_buf *out, const char *val, size_t len, bool is_str)
{
    if (!is_str) {
        struct rf_json_doc doc = {0};
        if (rf_json_parse(val, len, &doc, nullptr, 0)) {
            rf_json_write(out, doc.root, (struct rf_json_style){.compact = true});
            rf_json_free(&doc);
            return;
        }
    }
    rf_json_write_string(out, val, len);
}

/* Non-streaming ATEM block parser. Returns true if a tool call was parsed and appended. */
static bool parse_atem_call(struct rf_chat_stream *s, const char *text, size_t n)
{
    if (s->n_calls >= RF_CHAT_MAX_TOOL_CALLS) {
        return false;
    }
    const size_t inv = find_str(text, n, "<atem:invoke name=\"");
    if (inv == SIZE_MAX) {
        return false;
    }
    size_t pos = inv + strlen("<atem:invoke name=\"");
    const size_t qend = find_str(text + pos, n - pos, "\">");
    if (qend == SIZE_MAX) {
        return false;
    }
    struct rf_buf fname = {0};
    unescape_attr(text + pos, qend, &fname);
    pos += qend + 2;

    struct rf_buf args = {0};
    rf_buf_append_char(&args, '{');
    bool first = true;
    bool closed = false;

    while (pos < n) {
        pos += skip_ws(text + pos, n - pos);
        if (pos + strlen("</atem:invoke>") <= n &&
            memcmp(text + pos, "</atem:invoke>", strlen("</atem:invoke>")) == 0) {
            closed = true;
            break;
        }
        static const char popen[] = "<atem:parameter name=\"";
        if (pos + sizeof popen - 1 > n || memcmp(text + pos, popen, sizeof popen - 1) != 0) {
            break;
        }
        pos += sizeof popen - 1;
        const size_t pq = find_str(text + pos, n - pos, "\">");
        if (pq == SIZE_MAX) {
            break;
        }
        struct rf_buf pname = {0};
        unescape_attr(text + pos, pq, &pname);
        pos += pq + 2;

        static const char pclose[] = "</atem:parameter>";
        const size_t pend = find_str(text + pos, n - pos, pclose);
        if (pend == SIZE_MAX) {
            rf_buf_free(&pname);
            break;
        }
        if (!first) {
            rf_buf_append_char(&args, ',');
        }
        first = false;
        rf_json_write_string(&args, rf_buf_str(&pname), pname.length);
        rf_buf_append_char(&args, ':');
        const bool is_str = string_parameter(s->tools, rf_buf_str(&fname), fname.length,
                                             rf_buf_str(&pname), pname.length);
        write_param_json(&args, text + pos, pend, is_str);
        rf_buf_free(&pname);
        pos += pend + sizeof pclose - 1;
    }

    rf_buf_append_char(&args, '}');
    if (closed && !fname.failed && !args.failed) {
        rf_chat_stream_call(s, rf_buf_str(&fname), fname.length, &args);
    } else {
        closed = false;
    }
    rf_buf_free(&fname);
    rf_buf_free(&args);
    return closed;
}

/* Incremental streaming ATEM parser (mirrors Qwen4's q_stream_advance). */
static bool a_step_head(struct rf_chat_stream *s)
{
    const char *p = rf_buf_str(&s->json);
    const size_t n = s->json.length;
    static const char inv[] = "<atem:invoke name=\"";
    const size_t pos = find_str(p, n, inv);
    if (pos == SIZE_MAX) {
        return false;
    }
    const size_t nstart = pos + sizeof inv - 1;
    const size_t qend = find_str(p + nstart, n - nstart, "\">");
    if (qend == SIZE_MAX) {
        return false;
    }
    struct rf_buf fname = {0};
    unescape_attr(p + nstart, qend, &fname);
    if (fname.failed || !rf_chat_stream_open_call(s, rf_buf_str(&fname), fname.length)) {
        rf_buf_free(&fname);
        s->call_sub = A_FALLBACK;
        return false;
    }
    rf_buf_free(&fname);
    rf_buf_append_char(&s->call_args, '{');
    consume_buf(&s->json, nstart + qend + 2);
    s->call_sub = A_NEXT;
    return true;
}

static bool a_step_next(struct rf_chat_stream *s)
{
    const char *p = rf_buf_str(&s->json);
    consume_buf(&s->json, skip_ws(p, s->json.length));
    p = rf_buf_str(&s->json);
    const size_t n = s->json.length;
    if (n == 0) {
        return false;
    }
    static const char close_inv[] = "</atem:invoke>";
    if (n >= sizeof close_inv - 1 && memcmp(p, close_inv, sizeof close_inv - 1) == 0) {
        rf_buf_append_char(&s->call_args, '}');
        consume_buf(&s->json, sizeof close_inv - 1);
        s->call_sub = A_DONE;
        return false;
    }
    static const char popen[] = "<atem:parameter name=\"";
    const size_t plen = sizeof popen - 1;
    if (n < plen || memcmp(p, popen, plen) != 0) {
        return false;
    }
    const size_t qend = find_str(p + plen, n - plen, "\">");
    if (qend == SIZE_MAX) {
        return false;
    }
    struct rf_buf pname = {0};
    unescape_attr(p + plen, qend, &pname);
    const bool is_str = string_parameter(s->tools, rf_buf_str(&s->call_name), s->call_name.length,
                                         rf_buf_str(&pname), pname.length);
    if (s->call_params++ > 0) {
        rf_buf_append_char(&s->call_args, ',');
    }
    rf_json_write_string(&s->call_args, rf_buf_str(&pname), pname.length);
    rf_buf_append_char(&s->call_args, ':');
    rf_buf_free(&pname);
    consume_buf(&s->json, plen + qend + 2);
    if (is_str) {
        rf_buf_append_char(&s->call_args, '"');
        s->call_sub = A_STR_VAL;
    } else {
        s->call_sub = A_RAW_VAL;
    }
    return true;
}

static bool a_step_val(struct rf_chat_stream *s, bool as_string)
{
    static const char pclose[] = "</atem:parameter>";
    const size_t clen = sizeof pclose - 1;
    const char *p = rf_buf_str(&s->json);
    const size_t n = s->json.length;
    const size_t pos = find_str(p, n, pclose);
    if (pos != SIZE_MAX) {
        if (as_string) {
            rf_chat_append_escaped(&s->call_args, p, pos);
            rf_buf_append_char(&s->call_args, '"');
        } else {
            write_param_json(&s->call_args, p, pos, false);
        }
        consume_buf(&s->json, pos + clen);
        s->call_sub = A_NEXT;
        return true;
    }
    if (as_string && n > clen) {
        size_t flush = n - clen;
        while (flush > 0 && (((unsigned char)p[flush]) & 0xC0u) == 0x80u) {
            flush--;
        }
        rf_chat_append_escaped(&s->call_args, p, flush);
        consume_buf(&s->json, flush);
    }
    return false;
}

static void a_stream_advance(struct rf_chat_stream *s)
{
    bool again = true;
    while (again) {
        if (s->call_sub == A_HEAD) {
            again = a_step_head(s);
        } else if (s->call_sub == A_NEXT) {
            again = a_step_next(s);
        } else if (s->call_sub == A_STR_VAL || s->call_sub == A_RAW_VAL) {
            again = a_step_val(s, s->call_sub == A_STR_VAL);
        } else {
            again = false;
        }
    }
    if (s->json.failed || s->pending.failed || s->call_args.failed) {
        s->failed = true;
    }
}

static void muse_end_block(struct rf_chat_stream *s, bool closed)
{
    if (s->state == M_THINK) {
        rf_utf8_drain(&s->pending, &s->reasoning, true);
    } else if (s->state == M_TEXT) {
        rf_utf8_drain(&s->pending, &s->content, true);
    } else if (s->state == M_CALL) {
        if (s->stream_calls) {
            rf_utf8_drain(&s->pending, &s->json, true);
            if (s->call_open) {
                if (closed) {
                    a_stream_advance(s);
                }
                if (s->json.failed || s->pending.failed || s->call_args.failed) {
                    s->failed = true;
                }
                s->call_open = false;
                s->call_sub = A_HEAD;
                rf_buf_truncate(&s->json, 0);
                rf_buf_truncate(&s->pending, 0);
                return;
            }
            s->call_sub = A_HEAD;
        }
        struct rf_buf text = {0};
        rf_utf8_drain(&s->json, &text, true);
        if (!closed || !parse_atem_call(s, rf_buf_str(&text), text.length)) {
            rf_buf_append(&s->content, rf_buf_str(&text), text.length);
        }
        rf_buf_free(&text);
        rf_buf_truncate(&s->json, 0);
    }
    rf_buf_truncate(&s->pending, 0);
}

static void muse_begin(struct rf_chat_stream *s, const struct rf_json *request)
{
    s->state = M_HEADER;
    s->tools = request != nullptr ? rf_json_get(request, "tools") : nullptr;
}

static void muse_open_recipient(struct rf_chat_stream *s)
{
    const char *hdr = rf_buf_str(&s->name);
    const size_t hlen = s->name.length;
    /* Header is either " to=RECIP" (first block after prompt's <|start|>assistant) or
     * "assistant to=RECIP" (subsequent blocks after <|start|>). */
    const size_t eq = find_str(hdr, hlen, "to=");
    const char *recip = eq != SIZE_MAX ? hdr + eq + 3 : "";
    size_t rlen = eq != SIZE_MAX ? hlen - (eq + 3) : 0;
    while (rlen > 0 && isspace((unsigned char)recip[rlen - 1])) {
        rlen--;
    }
    if (rlen == 4 && memcmp(recip, "self", 4) == 0) {
        s->state = M_THINK;
    } else if (rlen == 0 || (rlen == 4 && memcmp(recip, "user", 4) == 0) ||
               (rlen == 10 && memcmp(recip, "commentary", 10) == 0)) {
        s->state = M_TEXT;
    } else {
        s->state = M_CALL;
        s->call_sub = A_HEAD;
        rf_buf_truncate(&s->json, 0);
    }
    rf_buf_truncate(&s->name, 0);
}

static bool is_muse_turn_end(const struct rf_chat_stream *s, int32_t id)
{
    if (id == s->sp.muse.eot) {
        return true;
    }
    for (size_t i = 0; i < sizeof s->sp.muse.turn_ends / sizeof s->sp.muse.turn_ends[0]; i++) {
        if (s->sp.muse.turn_ends[i] >= 0 && s->sp.muse.turn_ends[i] == id) {
            return true;
        }
    }
    return false;
}

static void muse_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n)
{
    if (s->done) {
        return;
    }
    if (is_muse_turn_end(s, id)) {
        muse_end_block(s, true);
        s->done = true;
        return;
    }
    if (id == s->sp.muse.eom) {
        muse_end_block(s, true);
        s->state = M_WAIT;
        rf_buf_truncate(&s->name, 0);
        return;
    }
    if (id == s->sp.muse.start) {
        muse_end_block(s, false);
        s->state = M_HEADER;
        rf_buf_truncate(&s->name, 0);
        return;
    }
    if (id == s->sp.muse.message) {
        if (s->state == M_HEADER) {
            muse_open_recipient(s);
        }
        return;
    }
    switch (s->state) {
    case M_HEADER:
        rf_buf_append(&s->name, bytes, n);
        break;
    case M_WAIT:
        /* Ignore stray whitespace between <|eom|> and <|start|>. */
        break;
    case M_THINK:
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->reasoning, false);
        break;
    case M_TEXT:
        rf_buf_append(&s->pending, bytes, n);
        rf_utf8_drain(&s->pending, &s->content, false);
        break;
    case M_CALL:
        if (s->stream_calls) {
            rf_buf_append(&s->pending, bytes, n);
            rf_utf8_drain(&s->pending, &s->json, false);
            a_stream_advance(s);
        } else {
            rf_buf_append(&s->json, bytes, n);
        }
        break;
    default:
        break;
    }
}

static void muse_finish(struct rf_chat_stream *s)
{
    muse_end_block(s, false);
    s->state = M_WAIT;
}

static bool muse_load_specials(const struct rf_tokenizer *t, struct rf_chat_specials *sp,
                               int32_t *eos, int32_t *reply_header)
{
    const int32_t end_of_text = find_token(t, "<|end_of_text|>");
    const int32_t eot = find_token(t, "<|eot|>");
    const int32_t eom = find_token(t, "<|eom|>");
    const int32_t start = find_token(t, "<|start|>");
    const int32_t message = find_token(t, "<|message|>");
    *sp = (struct rf_chat_specials){
        .format = RF_CHAT_MUSE,
        .muse = {.start = start,
                 .message = message,
                 .eom = eom,
                 .eot = eot,
                 .turn_ends = {eot, end_of_text, -1}},
    };
    *eos = eot;
    *reply_header = start;
    return end_of_text >= 0 && eot >= 0 && eom >= 0 && start >= 0 && message >= 0;
}

const struct rf_chat_ops rf_chat_muse_ops = {
    .load_specials = muse_load_specials,
    .render = muse_render,
    .begin = muse_begin,
    .token = muse_token,
    .finish = muse_finish,
};

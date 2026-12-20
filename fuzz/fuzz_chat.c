/*
 * rf_chat on arbitrary bytes, in every format (Inkling's, Qwen4's, NemoChonk's). As a request:
 * rendering never fails unsafely, and a prompt it makes comes with no error. As a token stream
 * (each byte a token: 0-7 the special tokens, others a byte of text): reasoning, content and the
 * calls' arguments are always valid UTF-8 (checked by parsing them as JSON strings), and every
 * call's arguments are a JSON object.
 */

#include "fuzz_target.h"
#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

/* Whether b's bytes from `from` on are valid UTF-8 (those before were checked already). */
static bool valid_utf8(const struct rf_buf *b, size_t from)
{
    struct rf_buf quoted = {0};
    rf_json_write_string(&quoted, rf_buf_str(b) + from, b->length - from);
    struct rf_json_doc doc;
    const bool ok = rf_json_parse(rf_buf_str(&quoted), quoted.length, &doc, nullptr, 0);
    if (ok) {
        rf_json_free(&doc);
    }
    rf_buf_free(&quoted);
    return ok;
}

static void render(const uint8_t *data, size_t size)
{
    struct rf_json_doc doc;
    if (!rf_json_parse((const char *)data, size, &doc, nullptr, 0)) {
        return;
    }
    const enum rf_chat_format formats[] = {RF_CHAT_INKLING, RF_CHAT_QWEN4, RF_CHAT_NEMOCHONK};
    for (size_t f = 0; f < sizeof formats / sizeof formats[0]; f++) {
        struct rf_chat_prompt out = {0};
        char error[128] = "";
        if (rf_chat_render(formats[f], doc.root, &out, error, sizeof error)) {
            FUZZ_ASSERT(error[0] == '\0' && !out.text.failed && !out.plain.failed);
            /* the plain stretches: not empty, in the text, in order */
            size_t n = 0;
            const struct rf_span *plain = rf_chat_prompt_plain(&out, &n);
            size_t end = 0;
            for (size_t i = 0; i < n; i++) {
                FUZZ_ASSERT(plain[i].size > 0 && plain[i].start >= end);
                end = plain[i].start + plain[i].size;
                FUZZ_ASSERT(end <= out.text.length);
            }
        }
        rf_chat_prompt_free(&out);
    }
    rf_json_free(&doc);
}

static void stream(const uint8_t *data, size_t size, const struct rf_chat_specials *sp,
                   const struct rf_json *request)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, sp, request);
    size_t reasoning = 0;
    size_t content = 0;
    for (size_t i = 0; i < size; i++) {
        const char byte = (char)data[i];
        rf_chat_stream_token(&s, data[i] < 8 ? (int32_t)data[i] : 1000, &byte, data[i] < 8 ? 0 : 1);
        FUZZ_ASSERT(valid_utf8(&s.reasoning, reasoning) && valid_utf8(&s.content, content));
        reasoning = s.reasoning.length;
        content = s.content.length;
    }
    rf_chat_stream_finish(&s);
    FUZZ_ASSERT(valid_utf8(&s.reasoning, reasoning) && valid_utf8(&s.content, content));
    for (uint32_t i = 0; i < s.n_calls; i++) {
        struct rf_json_doc doc;
        const char *a = s.calls[i].arguments;
        FUZZ_ASSERT(a != nullptr && rf_json_parse(a, strlen(a), &doc, nullptr, 0));
        FUZZ_ASSERT(doc.root->type == RF_JSON_OBJECT);
        rf_json_free(&doc);
    }
    rf_chat_stream_free(&s);
}

static void stream_live(const uint8_t *data, size_t size, const struct rf_chat_specials *sp,
                        const struct rf_json *request)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, sp, request);
    s.stream_calls = true;
    size_t reasoning = 0;
    size_t content = 0;
    for (size_t i = 0; i < size; i++) {
        const char byte = (char)data[i];
        rf_chat_stream_token(&s, data[i] < 8 ? (int32_t)data[i] : 1000, &byte, data[i] < 8 ? 0 : 1);
        FUZZ_ASSERT(valid_utf8(&s.reasoning, reasoning) && valid_utf8(&s.content, content));
        FUZZ_ASSERT(valid_utf8(&s.call_name, 0) && valid_utf8(&s.call_args, 0));
        FUZZ_ASSERT(s.n_streamed <= RF_CHAT_MAX_TOOL_CALLS);
        reasoning = s.reasoning.length;
        content = s.content.length;
        s.call_started = false;
        rf_buf_truncate(&s.call_args, 0);
    }
    rf_chat_stream_finish(&s);
    FUZZ_ASSERT(valid_utf8(&s.reasoning, reasoning) && valid_utf8(&s.content, content));
    FUZZ_ASSERT(valid_utf8(&s.call_name, 0) && valid_utf8(&s.call_args, 0));
    FUZZ_ASSERT(s.n_streamed <= RF_CHAT_MAX_TOOL_CALLS);
    rf_chat_stream_free(&s);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static const struct rf_chat_specials inkling = {
        .header = 0, .thinking = 1, .text = 2, .tool = 3, .end = 4, .eos = 5, .others = {6, 7, -1}};
    static const struct rf_chat_specials qwen4 = {.format = RF_CHAT_QWEN4,
                                                  .think = 0,
                                                  .think_end = 1,
                                                  .call = 2,
                                                  .call_end = 3,
                                                  .turn_ends = {4, 5, 6}};
    static const struct rf_chat_specials nemochonk = {.format = RF_CHAT_NEMOCHONK,
                                                      .think = 0,
                                                      .think_end = 1,
                                                      .call = 2,
                                                      .call_end = -1,
                                                      .args = 3,
                                                      .turn_ends = {4, 5, 6}};
    /* Qwen4's parser reads the tools' schemas */
    static const char request[] =
        "{\"tools\":[{\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":"
        "{\"s\":{\"type\":\"string\"},\"n\":{\"type\":[\"string\",1]}}}}}]}";
    struct rf_json_doc doc;
    render(data, size);
    stream(data, size, &inkling, nullptr);
    stream(data, size, &nemochonk, nullptr);
    stream_live(data, size, &inkling, nullptr);
    stream_live(data, size, &nemochonk, nullptr);
    if (rf_json_parse(request, sizeof request - 1, &doc, nullptr, 0)) {
        stream(data, size, &qwen4, doc.root);
        stream_live(data, size, &qwen4, doc.root);
        rf_json_free(&doc);
    }
    return 0;
}

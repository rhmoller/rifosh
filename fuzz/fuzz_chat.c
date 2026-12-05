/*
 * rf_chat on arbitrary bytes. As a request: rendering never fails unsafely, and a prompt it makes
 * comes with no error. As a token stream (each byte a token: 0-7 the special tokens, others a byte
 * of text): reasoning, content and the calls' arguments are always valid UTF-8 (checked by
 * parsing them as JSON strings), and every call's arguments are a JSON object.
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
    struct rf_buf out = {0};
    char error[128] = "";
    if (rf_chat_render_inkling(doc.root, &out, error, sizeof error)) {
        FUZZ_ASSERT(error[0] == '\0' && !out.failed);
    }
    rf_buf_free(&out);
    rf_json_free(&doc);
}

static void stream(const uint8_t *data, size_t size)
{
    const struct rf_chat_specials sp = {
        .header = 0, .thinking = 1, .text = 2, .tool = 3, .end = 4, .eos = 5, .others = {6, 7, -1}};
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &sp);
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

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    render(data, size);
    stream(data, size);
    return 0;
}

#ifndef RF_CHAT_INTERNAL_H
#define RF_CHAT_INTERNAL_H

/*
 * What the chat templates share (rf_chat.c, rf_chat_qwen4.c): a Jinja template's view of the
 * request's JSON.
 */

#include "rf_buf.h"
#include "rf_json.h"

#include <stddef.h>
#include <string.h>

/* Leaves the message in error and returns false, for `return fail(...)`. */
static inline bool fail(char *error, size_t error_size, const char *message)
{
    if (error != nullptr && error_size > 0) {
        const size_t n = strlen(message) < error_size - 1 ? strlen(message) : error_size - 1;
        memcpy(error, message, n);
        error[n] = '\0';
    }
    return false;
}

/* Python's truth of a JSON value; a missing one (null pointer) is false too. */
static inline bool truthy(const struct rf_json *v)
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

static inline bool is_string(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_STRING;
}

static inline bool string_is(const struct rf_json *v, const char *text)
{
    return is_string(v) && v->length == strlen(text) && memcmp(v->text, text, v->length) == 0;
}

/* Qwen4's template (rf_chat_qwen4.c), which rf_chat_render calls for RF_CHAT_QWEN4. */
[[nodiscard]] bool rf_chat_render_qwen4(const struct rf_json *request, struct rf_buf *out,
                                        char *error, size_t error_size);

#endif

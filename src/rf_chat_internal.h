#ifndef RF_CHAT_INTERNAL_H
#define RF_CHAT_INTERNAL_H

/*
 * What the chat formats share (rf_chat.c and a file a format): a Jinja template's
 * view of the request's JSON.
 */

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_json.h"
#include "rf_tokenizer.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline int32_t find_token(const struct rf_tokenizer *t, const char *text)
{
    return rf_tokenizer_find(t, text, strlen(text));
}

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

/*
 * The request's own text in a prompt (rf_chat_prompt): what a template writes to p->text
 * between plain_begin and rf_chat_plain_end(p, what plain_begin gave) is marked plain. Not
 * nested. Text may be changed or cut in between, but not before it.
 */
static inline size_t plain_begin(const struct rf_chat_prompt *p)
{
    return p->text.length;
}

void rf_chat_plain_end(struct rf_chat_prompt *p, size_t from);
/* Records an image_url part at p->text.length. Refuses when !p->allow_images or url is invalid. */
bool rf_chat_image_url(struct rf_chat_prompt *p, const struct rf_json *part, char *error,
                       size_t error_size);
/* Records a video_url or input_video part at p->text.length. Refuses when !p->allow_videos. */
bool rf_chat_video_url(struct rf_chat_prompt *p, const struct rf_json *part, char *error,
                       size_t error_size);

/* Resolves reasoning_effort from top-level, chat_template_kwargs, or nested reasoning.effort. */
const struct rf_json *rf_chat_reasoning_effort(const struct rf_json *request);
/* Resolves enable_thinking from top-level, chat_template_kwargs, or nested reasoning.enabled. */
const struct rf_json *rf_chat_enable_thinking(const struct rf_json *request);

/* Opens a streamed tool call with `name` (raw bytes drained to UTF-8); false past the cap. */
bool rf_chat_stream_open_call(struct rf_chat_stream *s, const char *name, size_t n);
/* Appends text[0..n) escaped as JSON string content (without surrounding quotes) to out. */
void rf_chat_append_escaped(struct rf_buf *out, const char *text, size_t n);

/*
 * A chat format: its template (rf_chat_render) and its part of the output stream
 * (rf_chat_stream_init, _token and _finish). A format is a file of its own, which defines
 * one of these; rf_chat.c holds them by enum rf_chat_format.
 */
struct rf_chat_ops {
    bool (*load_specials)(const struct rf_tokenizer *t, struct rf_chat_specials *sp, int32_t *eos,
                          int32_t *reply_header);
    bool (*starts_in_think)(const struct rf_chat_prompt *prompt);
    bool (*render)(const struct rf_json *request, struct rf_chat_prompt *p, char *error,
                   size_t error_size);
    void (*begin)(struct rf_chat_stream *s, const struct rf_json *request);
    void (*token)(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n);
    void (*finish)(struct rf_chat_stream *s);
};

extern const struct rf_chat_ops rf_chat_inkling_ops;   /* rf_chat_inkling.c */
extern const struct rf_chat_ops rf_chat_qwen4_ops;     /* rf_chat_qwen4.c */
extern const struct rf_chat_ops rf_chat_nemochonk_ops; /* rf_chat_nemochonk.c */
extern const struct rf_chat_ops rf_chat_muse_ops;      /* rf_chat_muse.c */

#endif

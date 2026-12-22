#include "rf_chat.h"

#include "rf_buf.h"
#include "rf_chat_internal.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- the request's own text */

const struct rf_span *rf_chat_prompt_plain(const struct rf_chat_prompt *p, size_t *count)
{
    *count = p->plain.length / sizeof(struct rf_span);
    return (const struct rf_span *)(const void *)p->plain.data; /* (from malloc: aligned) */
}

const struct rf_chat_image *rf_chat_prompt_images(const struct rf_chat_prompt *p, size_t *count)
{
    *count = p->images.length / sizeof(struct rf_chat_image);
    return (const struct rf_chat_image *)(const void *)p->images.data; /* (from malloc: aligned) */
}

void rf_chat_prompt_free(struct rf_chat_prompt *p)
{
    rf_buf_free(&p->text);
    rf_buf_free(&p->plain);
    rf_buf_free(&p->images);
}

void rf_chat_plain_end(struct rf_chat_prompt *p, size_t from)
{
    if (p->text.length > from) {
        const struct rf_span span = {from, p->text.length - from};
        rf_buf_append(&p->plain, (const char *)&span, sizeof span);
    }
}

static bool json_non_null(const struct rf_json *v)
{
    return v != nullptr && v->type != RF_JSON_NULL;
}

const struct rf_json *rf_chat_reasoning_effort(const struct rf_json *request)
{
    const struct rf_json *v = rf_json_get(request, "reasoning_effort");
    if (json_non_null(v)) {
        return v;
    }
    v = rf_json_get(rf_json_get(request, "chat_template_kwargs"), "reasoning_effort");
    if (json_non_null(v)) {
        return v;
    }
    const struct rf_json *r = rf_json_get(request, "reasoning");
    if (r != nullptr && r->type == RF_JSON_OBJECT) {
        v = rf_json_get(r, "effort");
        if (json_non_null(v)) {
            return v;
        }
    }
    return nullptr;
}

const struct rf_json *rf_chat_enable_thinking(const struct rf_json *request)
{
    const struct rf_json *v = rf_json_get(request, "enable_thinking");
    if (json_non_null(v)) {
        return v;
    }
    v = rf_json_get(rf_json_get(request, "chat_template_kwargs"), "enable_thinking");
    if (json_non_null(v)) {
        return v;
    }
    const struct rf_json *r = rf_json_get(request, "reasoning");
    if (r != nullptr && r->type == RF_JSON_OBJECT) {
        v = rf_json_get(r, "enabled");
        if (json_non_null(v)) {
            return v;
        }
    }
    return nullptr;
}

bool rf_chat_reasoning_excluded(const struct rf_json *request)
{
    const struct rf_json *r = rf_json_get(request, "reasoning");
    if (r == nullptr || r->type != RF_JSON_OBJECT) {
        return false;
    }
    const struct rf_json *ex = rf_json_get(r, "exclude");
    return ex != nullptr && ex->type == RF_JSON_TRUE;
}

bool rf_chat_image_url(struct rf_chat_prompt *p, const struct rf_json *part, char *error,
                       size_t error_size)
{
    if (!p->allow_images) {
        return fail(error, error_size, "images are not supported (no vision projector loaded)");
    }
    const struct rf_json *iu = rf_json_get(part, "image_url");
    const struct rf_json *url = nullptr;
    if (iu != nullptr && iu->type == RF_JSON_OBJECT) {
        url = rf_json_get(iu, "url");
    } else if (is_string(iu)) {
        url = iu;
    }
    if (!is_string(url) || url->length == 0) {
        return fail(error, error_size, "image_url must contain a non-empty url string");
    }
    const struct rf_chat_image img = {
        .offset = p->text.length, .url = url->text, .url_len = url->length};
    rf_buf_append(&p->images, (const char *)&img, sizeof img);
    return !p->images.failed;
}

bool rf_chat_video_url(struct rf_chat_prompt *p, const struct rf_json *part, char *error,
                       size_t error_size)
{
    if (!p->allow_videos) {
        return fail(error, error_size,
                    "video is not supported (no video-capable vision projector)");
    }
    const struct rf_json *vu = rf_json_get(part, "video_url");
    if (vu == nullptr) {
        vu = rf_json_get(part, "input_video");
    }
    const struct rf_json *url = nullptr;
    if (vu != nullptr && vu->type == RF_JSON_OBJECT) {
        url = rf_json_get(vu, "url");
        if (url == nullptr) {
            url = rf_json_get(vu, "data");
        }
    } else if (is_string(vu)) {
        url = vu;
    }
    if (!is_string(url) || url->length == 0) {
        return fail(error, error_size, "video_url must contain a non-empty url string");
    }
    const struct rf_chat_image vid = {
        .offset = p->text.length, .url = url->text, .url_len = url->length, .is_video = true};
    rf_buf_append(&p->images, (const char *)&vid, sizeof vid);
    return !p->images.failed;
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

/* The formats, by enum rf_chat_format. */
static const struct rf_chat_ops *const formats[] = {
    [RF_CHAT_INKLING] = &rf_chat_inkling_ops,
    [RF_CHAT_QWEN4] = &rf_chat_qwen4_ops,
    [RF_CHAT_NEMOCHONK] = &rf_chat_nemochonk_ops,
    [RF_CHAT_MUSE] = &rf_chat_muse_ops,
};

bool rf_chat_specials_load(enum rf_chat_format format, const struct rf_tokenizer *t,
                           struct rf_chat_specials *sp, int32_t *eos, int32_t *reply_header)
{
    int32_t local_eos = -1;
    int32_t local_hdr = -1;
    if (!formats[format]->load_specials(t, sp, &local_eos, &local_hdr)) {
        return false;
    }
    if (eos != nullptr) {
        *eos = local_eos;
    }
    if (reply_header != nullptr) {
        *reply_header = local_hdr;
    }
    return true;
}

bool rf_chat_starts_in_think(enum rf_chat_format format, const struct rf_chat_prompt *prompt)
{
    return formats[format]->starts_in_think != nullptr && formats[format]->starts_in_think(prompt);
}

void rf_chat_stream_init(struct rf_chat_stream *s, const struct rf_chat_specials *sp,
                         const struct rf_json *request)
{
    *s = (struct rf_chat_stream){.sp = *sp};
    formats[sp->format]->begin(s, request);
}

bool rf_chat_render(enum rf_chat_format format, const struct rf_json *request,
                    struct rf_chat_prompt *out, char *error, size_t error_size)
{
    return formats[format]->render(request, out, error, error_size);
}

void rf_chat_stream_free(struct rf_chat_stream *s)
{
    rf_buf_free(&s->space);
    rf_buf_free(&s->name);
    rf_buf_free(&s->json);
    rf_buf_free(&s->pending);
    rf_buf_free(&s->reasoning);
    rf_buf_free(&s->content);
    rf_buf_free(&s->call_name);
    rf_buf_free(&s->call_args);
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

bool rf_chat_stream_open_call(struct rf_chat_stream *s, const char *name, size_t n)
{
    if (s->n_calls + s->n_streamed >= RF_CHAT_MAX_TOOL_CALLS) {
        return false;
    }
    rf_buf_truncate(&s->call_name, 0);
    struct rf_buf tmp = {0};
    rf_buf_append(&tmp, name, n);
    rf_utf8_drain(&tmp, &s->call_name, true);
    if (tmp.failed || s->call_name.failed) {
        s->failed = true;
    }
    rf_buf_free(&tmp);
    s->call_open = true;
    s->call_started = true;
    s->call_index = s->n_streamed++;
    s->call_params = 0;
    s->call_in_str = false;
    s->call_escape = false;
    return true;
}

void rf_chat_append_escaped(struct rf_buf *out, const char *text, size_t n)
{
    if (n == 0) {
        return;
    }
    struct rf_buf quoted = {0};
    rf_json_write_string(&quoted, text, n);
    if (quoted.failed) {
        rf_buf_fail(out);
    } else if (quoted.length >= 2) {
        rf_buf_append(out, rf_buf_str(&quoted) + 1, quoted.length - 2);
    }
    rf_buf_free(&quoted);
}

void rf_chat_stream_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n)
{
    formats[s->sp.format]->token(s, id, bytes, n);
}

void rf_chat_stream_finish(struct rf_chat_stream *s)
{
    formats[s->sp.format]->finish(s);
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

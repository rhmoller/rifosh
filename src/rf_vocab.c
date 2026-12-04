#include "rf_vocab.h"

#include "rf_gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

bool rf_vocab_load(const struct rf_gguf *gguf, struct rf_vocab *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(gguf, "tokenizer.ggml.tokens");
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.type != RF_GGUF_STRING ||
        kv->value.array.count == 0 || kv->value.array.count > INT32_MAX) {
        return false;
    }
    const struct rf_gguf_array *a = &kv->value.array;
    struct rf_gguf_string *tokens = calloc((size_t)a->count, sizeof *tokens);
    if (tokens == nullptr) {
        return false;
    }
    /* The reader has checked that the length-prefixed strings fill the array exactly. */
    size_t at = 0;
    for (size_t i = 0; i < a->count; i++) {
        uint64_t length = 0;
        if (a->size - at < sizeof length) {
            free(tokens);
            return false;
        }
        memcpy(&length, a->data + at, sizeof length);
        at += sizeof length;
        if (length > a->size - at) {
            free(tokens);
            return false;
        }
        tokens[i] = (struct rf_gguf_string){(const char *)a->data + at, (size_t)length};
        at += (size_t)length;
    }
    *out = (struct rf_vocab){(size_t)a->count, tokens};
    return true;
}

void rf_vocab_free(struct rf_vocab *vocab)
{
    free(vocab->tokens);
    *vocab = (struct rf_vocab){0};
}

/* The bytes bytes_to_unicode maps to themselves. */
static bool printable(uint32_t c)
{
    return (c >= 0x21 && c <= 0x7E) || (c >= 0xA1 && c <= 0xAC) || (c >= 0xAE && c <= 0xFF);
}

/* The byte GPT-2's bytes_to_unicode maps to code point cp, or -1. */
static int byte_of(uint32_t cp)
{
    if (printable(cp)) {
        return (int)cp;
    }
    if (cp < 0x100 || cp >= 0x100 + 68) {
        return -1;
    }
    /* The n-th byte that is not printable, counting from 0x00. */
    uint32_t n = cp - 0x100;
    for (uint32_t b = 0; b < 0x100; b++) {
        if (!printable(b) && n-- == 0) {
            return (int)b;
        }
    }
    return -1;
}

/* Decodes one UTF-8 sequence at s (length n > 0); returns its length, 1 for a bad one. */
static size_t utf8_next(const unsigned char *s, size_t n, uint32_t *cp)
{
    const unsigned c = s[0];
    size_t len = 1;
    uint32_t value = c;
    if (c >= 0xC0 && c < 0xE0) {
        len = 2;
        value = c & 0x1FU;
    } else if (c >= 0xE0 && c < 0xF0) {
        len = 3;
        value = c & 0x0FU;
    } else if (c >= 0xF0 && c < 0xF8) {
        len = 4;
        value = c & 0x07U;
    }
    if (len > n) {
        *cp = UINT32_MAX;
        return 1;
    }
    for (size_t i = 1; i < len; i++) {
        if ((s[i] & 0xC0U) != 0x80U) {
            *cp = UINT32_MAX;
            return 1;
        }
        value = value << 6 | (s[i] & 0x3FU);
    }
    *cp = len == 1 && c >= 0x80 ? UINT32_MAX : value;
    return len;
}

size_t rf_byte_level_decode(const char *text, size_t length, char *out, size_t size)
{
    const unsigned char *s = (const unsigned char *)text;
    size_t written = 0;
    size_t i = 0;
    while (i < length) {
        uint32_t cp = 0;
        const size_t len = utf8_next(s + i, length - i, &cp);
        const int byte = cp == UINT32_MAX ? -1 : byte_of(cp);
        if (byte >= 0) {
            if (written < size) {
                out[written] = (char)byte;
            }
            written++;
        } else {
            for (size_t j = 0; j < len; j++) {
                if (written < size) {
                    out[written] = (char)s[i + j];
                }
                written++;
            }
        }
        i += len;
    }
    return written;
}

size_t rf_vocab_decode(const struct rf_vocab *vocab, int32_t id, char *out, size_t size)
{
    if (id < 0 || (size_t)id >= vocab->count) {
        return 0;
    }
    const struct rf_gguf_string t = vocab->tokens[id];
    return rf_byte_level_decode(t.data, t.size, out, size);
}

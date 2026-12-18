#ifndef TOY_TOKENIZER_H
#define TOY_TOKENIZER_H

/*
 * A small byte-level BPE tokenizer in an in-memory GGUF image, for tests/test_tokenizer.c
 * and fuzz/fuzz_tokenize.c. Tokens 0-255 are the 256 bytes, spelled through GPT-2's
 * bytes_to_unicode, so that any text can be tokenized and decoded back; then the tokens of
 * toy_words, merged by toy_merges (rank = index), and toy_special (control, but the last,
 * user-defined).
 *
 * With toy_options.architecture it is a whole model file for the toy family
 * (tests/toy/toy_family.h): that general.architecture, ChatML's control tokens after the
 * others (toy_chat), and the end of a turn as tokenizer.ggml.eos_token_id.
 */

#include "rf_gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    TOY_HE = 256,
    TOY_LL,
    TOY_HELL,
    TOY_HELLO,
    TOY_SPACE_W, /* "Ġw" */
    TOY_EL,
    TOY_WOW,            /* a token no merge makes: only the whole-word lookup finds it */
    TOY_987,            /* digits: which three of a number make a word is the regex's */
    TOY_SPECIAL_A,      /* "<|a|>" */
    TOY_SPECIAL_A_BANG, /* "<|a|>!", which holds the shorter one */
    TOY_USER,           /* "<|user|>", user-defined: split out even without parse_special */
    TOY_COUNT,
};

/* a model file's, after them (toy_chat) */
enum {
    TOY_IM_START = TOY_COUNT,
    TOY_IM_END,
    TOY_ENDOFTEXT,
    TOY_THINK,
    TOY_THINK_END,
    TOY_CALL,
    TOY_CALL_END,
    TOY_MODEL_COUNT,
};

static const char *const toy_words[] = {"he",        "ll", "hell", "hello",
                                        "\xC4\xA0w", "el", "wow",  "987"};
static const char *const toy_special[] = {"<|a|>", "<|a|>!", "<|user|>"};
static const char *const toy_merges[] = {"h e", "l l", "he ll", "hell o", "\xC4\xA0 w", "e l"};
static const char *const toy_chat[] = {"<|im_start|>", "<|im_end|>",  "<|endoftext|>", "<think>",
                                       "</think>",     "<tool_call>", "</tool_call>"};

struct toy_image {
    uint8_t *bytes;
    size_t size;
    size_t capacity;
};

static void toy_put(struct toy_image *m, const void *p, size_t n)
{
    if (m->size + n > m->capacity) {
        m->capacity = 2 * (m->size + n) + 256;
        uint8_t *bytes = realloc(m->bytes, m->capacity);
        if (bytes == nullptr) {
            abort();
        }
        m->bytes = bytes;
    }
    memcpy(m->bytes + m->size, p, n);
    m->size += n;
}

static void toy_u32(struct toy_image *m, uint32_t v)
{
    const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    toy_put(m, b, 4);
}

static void toy_u64(struct toy_image *m, uint64_t v)
{
    toy_u32(m, (uint32_t)v);
    toy_u32(m, (uint32_t)(v >> 32));
}

static void toy_bytes(struct toy_image *m, const char *s, size_t n)
{
    toy_u64(m, n);
    toy_put(m, s, n);
}

static void toy_str(struct toy_image *m, const char *s)
{
    toy_bytes(m, s, strlen(s));
}

static void toy_key_string(struct toy_image *m, const char *key, const char *value)
{
    toy_str(m, key);
    toy_u32(m, RF_GGUF_STRING);
    toy_str(m, value);
}

/* GPT-2's spelling of byte b, as UTF-8. */
static size_t toy_byte_spelling(unsigned b, char *out)
{
    unsigned cp = b;
    if (b <= 0x20) {
        cp = 0x100 + b;
    } else if (b >= 0x7F && b <= 0xA0) {
        cp = 0x100 + 33 + (b - 0x7F);
    } else if (b == 0xAD) {
        cp = 0x100 + 67;
    }
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    out[0] = (char)(0xC0 | cp >> 6);
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

/* What to leave out or change, to test the loader's checks. */
struct toy_options {
    const char *model; /* tokenizer.ggml.model; null: "gpt2" */
    const char *pre;   /* tokenizer.ggml.pre; null: "inkling2" */
    bool no_merges;
    bool short_types; /* one type fewer than tokens */
    /* general.architecture, for a model file: ChatML's tokens too, and the eos id; null: a
     * tokenizer only */
    const char *architecture;
};

/* The image; free its bytes. */
static struct toy_image toy_build(struct toy_options o)
{
    struct toy_image m = {0};
    toy_put(&m, "GGUF", 4);
    toy_u32(&m, 3);
    const bool model = o.architecture != nullptr;
    const uint32_t count = model ? TOY_MODEL_COUNT : TOY_COUNT;
    toy_u64(&m, 0);                                           /* tensors */
    toy_u64(&m, (o.no_merges ? 4u : 5u) + (model ? 2u : 0u)); /* keys */
    if (model) {
        toy_key_string(&m, "general.architecture", o.architecture);
        toy_str(&m, "tokenizer.ggml.eos_token_id");
        toy_u32(&m, RF_GGUF_U32);
        toy_u32(&m, TOY_IM_END);
    }
    toy_key_string(&m, "tokenizer.ggml.model", o.model != nullptr ? o.model : "gpt2");
    toy_key_string(&m, "tokenizer.ggml.pre", o.pre != nullptr ? o.pre : "inkling2");

    toy_str(&m, "tokenizer.ggml.tokens");
    toy_u32(&m, RF_GGUF_ARRAY);
    toy_u32(&m, RF_GGUF_STRING);
    toy_u64(&m, count);
    for (unsigned b = 0; b < 256; b++) {
        char s[2] = {0};
        const size_t n = toy_byte_spelling(b, s);
        toy_bytes(&m, s, n);
    }
    for (size_t i = 0; i < sizeof toy_words / sizeof *toy_words; i++) {
        toy_str(&m, toy_words[i]);
    }
    for (size_t i = 0; i < sizeof toy_special / sizeof *toy_special; i++) {
        toy_str(&m, toy_special[i]);
    }
    for (size_t i = 0; model && i < sizeof toy_chat / sizeof *toy_chat; i++) {
        toy_str(&m, toy_chat[i]);
    }

    toy_str(&m, "tokenizer.ggml.token_type");
    toy_u32(&m, RF_GGUF_ARRAY);
    toy_u32(&m, RF_GGUF_I32);
    const uint32_t types = o.short_types ? count - 1 : count;
    toy_u64(&m, types);
    for (uint32_t id = 0; id < types; id++) {
        uint32_t type = id >= TOY_SPECIAL_A ? 3 : 1; /* control, normal */
        if (id == TOY_USER) {
            type = 4; /* user-defined */
        }
        toy_u32(&m, type);
    }

    if (!o.no_merges) {
        toy_str(&m, "tokenizer.ggml.merges");
        toy_u32(&m, RF_GGUF_ARRAY);
        toy_u32(&m, RF_GGUF_STRING);
        toy_u64(&m, sizeof toy_merges / sizeof *toy_merges);
        for (size_t i = 0; i < sizeof toy_merges / sizeof *toy_merges; i++) {
            toy_str(&m, toy_merges[i]);
        }
    }
    while (m.size % 32 != 0) {
        toy_put(&m, "", 1);
    }
    return m;
}

#endif

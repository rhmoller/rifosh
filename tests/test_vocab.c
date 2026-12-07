/*
 * Byte-level BPE decoding: GPT-2's bytes_to_unicode table, read backwards.
 */

#include "rf_gguf.h"
#include "rf_test.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static void check_decode(const char *token, const char *want, size_t want_size)
{
    char out[64];
    const size_t n = rf_byte_level_decode(token, strlen(token), out, sizeof out);
    if (RF_CHECK_UINT_EQ(n, want_size)) {
        RF_CHECK_MEM_EQ(out, want, want_size);
    }
}

RF_TEST(printable_ascii_is_itself)
{
    check_decode("Paris", "Paris", 5);
    check_decode("!~", "!~", 2);
}

RF_TEST(space_and_newline_come_from_the_shifted_range)
{
    /* GPT-2 spells ' ' as U+0120 'Ġ' and '\n' as U+010A 'Ċ': bytes 0x20 and 0x0A are the 33rd
     * and 11th non-printable bytes. */
    check_decode("\xC4\xA0"
                 "capital",
                 " capital", 8);
    check_decode("\xC4\x8A\xC4\x8A", "\n\n", 2);
    check_decode("\xC4\x80", "\x00", 1); /* U+0100: byte 0x00 */
    check_decode("\xC5\x83", "\xAD", 1); /* U+0143, the last: soft hyphen 0xAD */
    check_decode("\xC4\xA1", "\x7F", 1); /* U+0121: DEL, right after the space */
}

RF_TEST(latin1_bytes_rebuild_utf8)
{
    /* "é" is the bytes C3 A9, which byte-level BPE spells as U+00C3 U+00A9. */
    check_decode("\xC3\x83\xC2\xA9", "\xC3\xA9", 2);
}

RF_TEST(code_points_outside_the_table_are_copied)
{
    check_decode("<|im_end|>", "<|im_end|>", 10);
    check_decode("\xE2\x82\xAC", "\xE2\x82\xAC", 3); /* U+20AC */
    check_decode("\xC5\x84", "\xC5\x84", 2);         /* U+0144, one past the table */
    check_decode("\xFF"
                 "a",
                 "\xFF"
                 "a",
                 2);                 /* invalid UTF-8, byte by byte */
    check_decode("\xC4", "\xC4", 1); /* truncated sequence */
}

RF_TEST(output_is_truncated_like_snprintf)
{
    char out[3] = {'x', 'x', 'x'};
    RF_CHECK_UINT_EQ(rf_byte_level_decode("\xC4\xA0"
                                          "abc",
                                          5, out, 2),
                     4);
    RF_CHECK_MEM_EQ(out, " ax", 3);
    RF_CHECK_UINT_EQ(rf_byte_level_decode("abc", 3, nullptr, 0), 3);
}

/* --- loading: a GGUF file with one key, built in memory --- */

struct image {
    uint8_t bytes[512];
    size_t size;
};

static void put(struct image *m, const void *p, size_t n)
{
    memcpy(m->bytes + m->size, p, n); /* the tests below stay far under 512 bytes */
    m->size += n;
}

static void put_u32(struct image *m, uint32_t v)
{
    const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    put(m, b, 4);
}

static void put_u64(struct image *m, uint64_t v)
{
    put_u32(m, (uint32_t)v);
    put_u32(m, (uint32_t)(v >> 32));
}

static void put_str(struct image *m, const char *s)
{
    put_u64(m, strlen(s));
    put(m, s, strlen(s));
}

/* A file whose one key is `key`, an array of `count` elements of `type`: strings from
 * `tokens`, or 4-byte zeros. */
static void one_array(struct image *m, const char *key, uint32_t type, const char *const *tokens,
                      uint64_t count)
{
    *m = (struct image){0};
    put(m, "GGUF", 4);
    put_u32(m, 3);
    put_u64(m, 0); /* tensors */
    put_u64(m, 1); /* keys */
    put_str(m, key);
    put_u32(m, RF_GGUF_ARRAY);
    put_u32(m, type);
    put_u64(m, count);
    for (uint64_t i = 0; i < count; i++) {
        if (type == RF_GGUF_STRING) {
            put_str(m, tokens[i]);
        } else {
            put_u32(m, 0);
        }
    }
    while (m->size % 32 != 0) {
        put(m, "", 1);
    }
}

static bool load(const struct image *m, struct rf_vocab *vocab)
{
    struct rf_gguf gguf;
    char error[128];
    if (!RF_CHECK(rf_gguf_parse(m->bytes, m->size, &gguf, error, sizeof error))) {
        return false;
    }
    const bool ok = rf_vocab_load(&gguf, vocab);
    rf_gguf_free(&gguf);
    return ok;
}

RF_TEST(vocabulary_loads_and_decodes_by_id)
{
    static const char *const tokens[] = {"<|endoftext|>", "\xC4\xA0Paris", "", "."};
    struct image m;
    one_array(&m, "tokenizer.ggml.tokens", RF_GGUF_STRING, tokens, 4);
    struct rf_vocab vocab = {0};
    RF_REQUIRE(load(&m, &vocab));
    RF_CHECK_UINT_EQ(vocab.count, 4);
    char out[32];
    RF_CHECK_UINT_EQ(rf_vocab_decode(&vocab, 1, out, sizeof out), 6);
    RF_CHECK_MEM_EQ(out, " Paris", 6);
    RF_CHECK_UINT_EQ(rf_vocab_decode(&vocab, 0, out, sizeof out), 13);
    RF_CHECK_UINT_EQ(rf_vocab_decode(&vocab, 2, out, sizeof out), 0);
    RF_CHECK_UINT_EQ(rf_vocab_decode(&vocab, 4, out, sizeof out), 0);  /* past the end */
    RF_CHECK_UINT_EQ(rf_vocab_decode(&vocab, -1, out, sizeof out), 0); /* negative */
    rf_vocab_free(&vocab);
    RF_CHECK(vocab.tokens == nullptr && vocab.count == 0);
}

RF_TEST(vocabulary_needs_a_nonempty_string_array)
{
    struct rf_vocab vocab = {0};
    struct image m;
    static const char *const tokens[] = {"a"};
    one_array(&m, "tokenizer.ggml.merges", RF_GGUF_STRING, tokens, 1); /* another key */
    RF_CHECK(!load(&m, &vocab));
    one_array(&m, "tokenizer.ggml.tokens", RF_GGUF_U32, nullptr, 3); /* not strings */
    RF_CHECK(!load(&m, &vocab));
    one_array(&m, "tokenizer.ggml.tokens", RF_GGUF_STRING, nullptr, 0); /* empty */
    RF_CHECK(!load(&m, &vocab));
    RF_CHECK(vocab.tokens == nullptr);
}

/* GPT-2's bytes_to_unicode: the code point that spells byte b in a byte-level vocabulary.
 * The printable bytes are themselves; the other 68, in order, are U+0100 onwards. */
static uint32_t byte_level_code_point(uint8_t b)
{
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    if (printable) {
        return b;
    }
    uint32_t n = 0;
    for (unsigned c = 0; c < b; c++) {
        n += !((c >= '!' && c <= '~') || (c >= 0xA1 && c <= 0xAC) || c >= 0xAE);
    }
    return 0x100 + n;
}

/* Any bytes, spelled as a byte-level vocabulary spells them, decode back to those bytes. */
RF_PROPERTY(byte_level_text_decodes_to_its_bytes, 400)
{
    uint8_t bytes[32];
    const size_t n = rf_gen_length(gen, sizeof bytes);
    rf_gen_bytes(gen, bytes, n);
    char text[sizeof bytes * 2] = "";
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        const uint32_t cp = byte_level_code_point(bytes[i]);
        if (cp < 0x80) {
            text[m++] = (char)cp;
        } else {
            text[m++] = (char)(0xC0 | cp >> 6);
            text[m++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    char out[sizeof bytes];
    RF_REQUIRE(rf_byte_level_decode(text, m, out, sizeof out) == n);
    RF_CHECK_MEM_EQ(out, bytes, n);
}

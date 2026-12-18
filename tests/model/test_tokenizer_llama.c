/*
 * Model tier: rf_tokenize on the real vocabulary against llama.cpp's llama-tokenize, over the
 * 120 texts of tests/data/tokenizer_llama.bin (tools/tokenizer_fixture.py writes it): the
 * pre-tokenizer's corners, scripts, invalid UTF-8, special tokens with and without
 * parsing, random mixes and bytes, and real prose and code. Every id must be the same.
 *
 * Needs RIFOSH_MODEL; without it the tests are skipped. Label: model.
 *
 * Built a second time as test_tokenizer_qwen4, with FIXTURE, MODEL_VARIABLE and CASES set
 * for Qwen4 (tests/data/tokenizer_qwen4.bin, RIFOSH_QWEN4, 125 cases), and a third as
 * test_tokenizer_nemochonk (tests/data/tokenizer_nemochonk.bin, RIFOSH_NEMOCHONK, 131 cases).
 */

#include "golden.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_test.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef FIXTURE
#define FIXTURE "tokenizer_llama.bin"
#define MODEL_VARIABLE "RIFOSH_MODEL"
#define MODEL_WHAT "the stock Inkling-2-Mini-Q4_K_M.gguf"
#define CASES 120
#endif

struct fixture_case {
    bool special;
    const char *text;
    size_t size;
    const uint8_t *ids; /* int32 each, unaligned */
    size_t count;
};

struct reader {
    const uint8_t *data;
    size_t size;
    size_t at;
};

static bool read_u32(struct reader *r, uint32_t *v)
{
    if (r->size - r->at < 4) {
        return false;
    }
    memcpy(v, r->data + r->at, 4);
    r->at += 4;
    return true;
}

static bool next_case(struct reader *r, struct fixture_case *c)
{
    uint32_t flags = 0;
    uint32_t size = 0;
    uint32_t count = 0;
    if (!read_u32(r, &flags) || !read_u32(r, &size) || r->size - r->at < size) {
        return false;
    }
    c->special = (flags & 1U) != 0;
    c->text = (const char *)r->data + r->at;
    c->size = size;
    r->at += size;
    if (!read_u32(r, &count) || (r->size - r->at) / 4 < count) {
        return false;
    }
    c->ids = r->data + r->at;
    c->count = count;
    r->at += (size_t)count * 4;
    return true;
}

static int32_t id_at(const struct fixture_case *c, size_t i)
{
    int32_t id = 0;
    memcpy(&id, c->ids + i * 4, 4);
    return id;
}

/* Prints the first difference of one case. */
static void report(size_t index, const struct fixture_case *c, const int32_t *ids, size_t n)
{
    size_t i = 0;
    while (i < n && i < c->count && ids[i] == id_at(c, i)) {
        i++;
    }
    rf_test_fail(__FILE__, __LINE__,
                 "case %zu (%zu bytes, special %d): %zu ids, llama.cpp %zu; first difference at "
                 "%zu: %d, llama.cpp %d",
                 index, c->size, c->special, n, c->count, i, i < n ? ids[i] : -1,
                 i < c->count ? id_at(c, i) : -1);
}

static bool load(struct rf_tokenizer *t, uint8_t **data, size_t *size)
{
    const struct rf_gguf *m = require_model_from(MODEL_VARIABLE, MODEL_WHAT);
    char error[256];
    if (m == nullptr || !rf_tokenizer_load(m, t, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "no tokenizer: %s", m != nullptr ? error : "no model");
        return false;
    }
    if (!rf_read_file(RIFOSH_TEST_DATA_DIR "/" FIXTURE, data, size) || *size < 8 ||
        memcmp(*data, "RFTK", 4) != 0) {
        rf_test_fail(__FILE__, __LINE__, "cannot read " FIXTURE);
        rf_tokenizer_free(t);
        return false;
    }
    return true;
}

RF_TEST(every_text_gives_llama_cpp_ids)
{
    struct rf_tokenizer t;
    uint8_t *data = nullptr;
    size_t size = 0;
    RF_REQUIRE(load(&t, &data, &size));
    if (data == nullptr) {
        return; /* (load failed the test already; said for gcc's analyzer) */
    }
    struct reader r = {data, size, 8};
    uint32_t count = 0;
    memcpy(&count, data + 4, 4);
    size_t checked = 0;
    struct fixture_case c;
    while (checked < count && next_case(&r, &c)) {
        const size_t n = rf_tokenize(&t, c.text, c.size, c.special, nullptr, 0);
        int32_t *ids = malloc((n + 1) * sizeof *ids);
        RF_REQUIRE(ids != nullptr && rf_tokenize(&t, c.text, c.size, c.special, ids, n) == n);
        bool same = n == c.count;
        for (size_t i = 0; same && i < n; i++) {
            same = ids[i] == id_at(&c, i);
        }
        if (!same) {
            report(checked, &c, ids, n);
        }
        free(ids);
        checked++;
    }
    RF_CHECK_UINT_EQ(checked, count);
    RF_CHECK_UINT_EQ(count, CASES);
    free(data);
    rf_tokenizer_free(&t);
}

/* Whether text is UTF-8 as llama.cpp reads it (which takes surrogates). */
static bool valid_utf8(const unsigned char *s, size_t n)
{
    for (size_t i = 0; i < n;) {
        const unsigned c = s[i];
        size_t len = 1;
        uint32_t min = 0;
        if (c >= 0xF0 && c < 0xF8) {
            len = 4;
            min = 0x10000;
        } else if (c >= 0xE0 && c < 0xF0) {
            len = 3;
            min = 0x800;
        } else if (c >= 0xC0 && c < 0xE0) {
            len = 2;
            min = 0x80;
        } else if (c >= 0x80) {
            return false;
        }
        if (len > n - i) {
            return false;
        }
        uint32_t v = len == 1 ? c : c & (0xFFU >> (len + 1));
        for (size_t k = 1; k < len; k++) {
            if ((s[i + k] & 0xC0U) != 0x80U) {
                return false;
            }
            v = v << 6 | (s[i + k] & 0x3FU);
        }
        if (v < min || v > 0x10FFFF) {
            return false;
        }
        i += len;
    }
    return true;
}

RF_TEST(decoding_the_ids_gives_back_the_text)
{
    struct rf_tokenizer t;
    uint8_t *data = nullptr;
    size_t size = 0;
    RF_REQUIRE(load(&t, &data, &size));
    if (data == nullptr) {
        return; /* as above */
    }
    struct reader r = {data, size, 8};
    struct fixture_case c;
    size_t round_trips = 0;
    static char text[1 << 20];
    while (next_case(&r, &c)) {
        if (!valid_utf8((const unsigned char *)c.text, c.size)) {
            continue;
        }
        size_t at = 0;
        for (size_t i = 0; i < c.count && at < (1 << 20); i++) {
            at += rf_vocab_decode(&t.vocab, id_at(&c, i), text + at, (1 << 20) - at);
        }
        if (RF_CHECK_UINT_EQ(at, c.size)) {
            RF_CHECK_MEM_EQ(text, c.text, c.size);
        }
        round_trips++;
    }
    RF_CHECK(round_trips > 100);
    free(data);
    rf_tokenizer_free(&t);
}

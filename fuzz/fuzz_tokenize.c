/*
 * Tokenizes arbitrary bytes with the toy vocabulary (tests/toy_tokenizer.h), with special
 * tokens parsed and not. AddressSanitizer catches reads or writes outside the buffers (the
 * BPE scratch is sized from the word); the checks hold rf_tokenize to its contract:
 * the count does not depend on the capacity, every id is in the vocabulary, and decoding the
 * ids gives back the input, each invalid UTF-8 byte as U+FFFD (the toy vocabulary has a
 * token for every byte, so nothing is dropped).
 */

#include "fuzz_target.h"
#include "rf_gguf.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"
#include "toy_tokenizer.h"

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

/* The input as llama.cpp reads it: each invalid sequence's first byte becomes U+FFFD and
 * reading goes on at the next byte. Written apart from rf_tokenizer.c's reader. */
static size_t expected_text(const uint8_t *s, size_t n, uint8_t *out)
{
    size_t w = 0;
    for (size_t i = 0; i < n;) {
        const unsigned c = s[i];
        size_t len = 0;
        uint32_t min = 0;
        if (c < 0x80) {
            len = 1;
        } else if (c >= 0xC0 && c < 0xE0) {
            len = 2;
            min = 0x80;
        } else if (c >= 0xE0 && c < 0xF0) {
            len = 3;
            min = 0x800;
        } else if (c >= 0xF0 && c < 0xF8) {
            len = 4;
            min = 0x10000;
        }
        bool ok = len > 0 && len <= n - i;
        uint32_t v = len <= 1 ? c : c & (0x7FU >> len);
        for (size_t k = 1; ok && k < len; k++) {
            ok = (s[i + k] & 0xC0U) == 0x80U;
            v = v << 6 | (s[i + k] & 0x3FU);
        }
        if (!ok || v < min || v > 0x10FFFF) {
            out[w++] = 0xEF; /* U+FFFD */
            out[w++] = 0xBF;
            out[w++] = 0xBD;
            i++;
            continue;
        }
        memcpy(out + w, s + i, len);
        w += len;
        i += len;
    }
    return w;
}

static const struct rf_tokenizer *toy(void)
{
    static struct rf_tokenizer t;
    static bool ready = false;
    if (!ready) {
        static struct toy_image image; /* the tokenizer points into both */
        static struct rf_gguf gguf;
        char error[128];
        image = toy_build((struct toy_options){0});
        FUZZ_ASSERT(rf_gguf_parse(image.bytes, image.size, &gguf, error, sizeof error));
        FUZZ_ASSERT(rf_tokenizer_load(&gguf, &t, error, sizeof error));
        ready = true; /* kept for the process's life, as libFuzzer runs many inputs */
    }
    return &t;
}

static void check(const struct rf_tokenizer *t, const uint8_t *data, size_t size, bool special)
{
    const size_t n = rf_tokenize(t, (const char *)data, size, special, nullptr, 0);
    FUZZ_ASSERT(n != SIZE_MAX && n <= 3 * size);
    int32_t *ids = malloc((n + 1) * sizeof *ids);
    FUZZ_ASSERT(ids != nullptr);
    FUZZ_ASSERT(rf_tokenize(t, (const char *)data, size, special, ids, n) == n);
    uint8_t *want = malloc(3 * size + 1);
    uint8_t *got = malloc(3 * size + 1);
    FUZZ_ASSERT(want != nullptr && got != nullptr);
    const size_t want_size = expected_text(data, size, want);
    size_t got_size = 0;
    for (size_t i = 0; i < n; i++) {
        FUZZ_ASSERT(ids[i] >= 0 && ids[i] < TOY_COUNT);
        const size_t m =
            rf_vocab_decode(&t->vocab, ids[i], (char *)got + got_size, 3 * size + 1 - got_size);
        FUZZ_ASSERT(m <= 3 * size + 1 - got_size);
        got_size += m;
    }
    FUZZ_ASSERT(got_size == want_size && memcmp(got, want, want_size) == 0);
    free(ids);
    free(want);
    free(got);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const struct rf_tokenizer *t = toy();
    check(t, data, size, true);
    check(t, data, size, false);
    return 0;
}

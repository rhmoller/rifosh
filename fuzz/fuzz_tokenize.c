/*
 * Tokenizes arbitrary bytes with the toy vocabulary (tests/toy_tokenizer.h), with special
 * tokens parsed and not, through both pre-tokenizers (GPT-4o's regex and Qwen3.5's).
 * AddressSanitizer catches reads or writes outside the buffers (the BPE scratch is sized from the
 * word); the checks hold rf_tokenize to its contract: the count does not depend on the capacity,
 * every id is in the vocabulary, and decoding the ids gives back the input, each invalid UTF-8 byte
 * as U+FFFD (the toy vocabulary has a token for every byte, so nothing is dropped).
 */

#include "fuzz_target.h"
#include "rf_buf.h"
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

/* The toy tokenizer with pre-tokenizer `which`: 0 GPT-4o ("inkling2"), 1 Qwen3.5 ("qwen4"). */
static const struct rf_tokenizer *toy(size_t which)
{
    static struct rf_tokenizer t[2];
    static bool ready[2] = {false, false};
    if (!ready[which]) {
        static struct toy_image image[2]; /* the tokenizer points into both */
        static struct rf_gguf gguf[2];
        char error[128];
        image[which] = toy_build((struct toy_options){.pre = which == 0 ? nullptr : "qwen4"});
        FUZZ_ASSERT(rf_gguf_parse(image[which].bytes, image[which].size, &gguf[which], error,
                                  sizeof error));
        FUZZ_ASSERT(rf_tokenizer_load(&gguf[which], &t[which], error, sizeof error));
        ready[which] = true; /* kept for the process's life, as libFuzzer runs many inputs */
    }
    return &t[which];
}

/* The ids decode back to the text, whichever of its control tokens are tokens: with `plain`
 * (n_plain stretches) those outside the stretches, else all (special) or none. */
static void check(const struct rf_tokenizer *t, const uint8_t *data, size_t size, bool special,
                  const struct rf_span *plain, size_t n_plain)
{
    const char *text = (const char *)data;
    const size_t n = plain != nullptr
                         ? rf_tokenize_marked(t, text, size, plain, n_plain, nullptr, 0)
                         : rf_tokenize(t, text, size, special, nullptr, 0);
    FUZZ_ASSERT(n != SIZE_MAX && n <= 3 * size);
    int32_t *ids = malloc((n + 1) * sizeof *ids);
    FUZZ_ASSERT(ids != nullptr);
    FUZZ_ASSERT((plain != nullptr ? rf_tokenize_marked(t, text, size, plain, n_plain, ids, n)
                                  : rf_tokenize(t, text, size, special, ids, n)) == n);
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
    for (size_t which = 0; which < 2; which++) {
        const struct rf_tokenizer *t = toy(which);
        check(t, data, size, true, nullptr, 0);
        check(t, data, size, false, nullptr, 0);
        /* three stretches placed by the input's first bytes: the second touches the first or
         * is empty, the last may run past the end */
        const size_t a = size > 0 ? data[0] % (size + 1) : 0;
        const size_t b = size > 1 ? data[1] % 7U : 0;
        const size_t c = size > 2 ? data[2] % 5U : 0;
        const struct rf_span plain[3] = {{a, b}, {a + b, c}, {a + b + c + 3, size}};
        check(t, data, size, true, plain, 3);
    }
    return 0;
}

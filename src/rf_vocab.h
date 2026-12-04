#ifndef RF_VOCAB_H
#define RF_VOCAB_H

/*
 * The model's vocabulary, for turning token ids back into text. Inkling 2's tokenizer is
 * GPT-2-style byte-level BPE (tokenizer.ggml.model "gpt2"): each token string spells bytes
 * through GPT-2's bytes_to_unicode table, which maps the 188 printable bytes ('!'..'~',
 * 0xA1..0xAC, 0xAE..0xFF) to themselves and the other 68, in order, to U+0100..U+0143.
 *
 * Encoding text into tokens (the pre-tokenizer and the merges) is not here yet.
 */

#include "rf_gguf.h"

#include <stddef.h>
#include <stdint.h>

struct rf_vocab {
    size_t count;
    struct rf_gguf_string *tokens; /* point into the GGUF file image */
};

/* Reads tokenizer.ggml.tokens. False if it is missing or not an array of strings. */
[[nodiscard]] bool rf_vocab_load(const struct rf_gguf *gguf, struct rf_vocab *out);

void rf_vocab_free(struct rf_vocab *vocab);

/*
 * Decodes a byte-level BPE string into the bytes it spells. Code points outside the table
 * (special tokens such as "<|im_end|>" are written in plain ASCII and decode to themselves;
 * anything else) are copied as UTF-8 unchanged. Writes at most size bytes and returns the
 * number of bytes the whole decoding takes, like snprintf without the terminator.
 */
size_t rf_byte_level_decode(const char *text, size_t length, char *out, size_t size);

/* rf_byte_level_decode of token id; 0 for an id outside the vocabulary. */
size_t rf_vocab_decode(const struct rf_vocab *vocab, int32_t id, char *out, size_t size);

#endif

#ifndef RF_TOKENIZER_H
#define RF_TOKENIZER_H

/*
 * Text to token ids, as llama.cpp's llama_tokenize gives them for byte-level BPE with the
 * pre-tokenizers below (tokenizer.ggml.pre "inkling2", "qwen4" or "tekken-num3"; no BOS or EOS
 * added). Step by step as llama.cpp (src/llama-vocab.cpp, src/unicode.cpp):
 *
 * 1. Special tokens (control, and user-defined or unknown ones if there are any) are found
 *    in the raw text, longest first, and split it into pieces of plain text.
 * 2. Each piece is split into words by the GPT-4o regex, as llama.cpp runs it: every code
 *    point from 0x80 up collapsed to its class (rf_unicode_classes.h, from llama.cpp's
 *    tables), then std::regex's ECMAScript matching, alternatives in order with
 *    backtracking. Here the regex is matched by hand. Invalid UTF-8 bytes become U+FFFD,
 *    one each. Qwen4 ("qwen4") uses Qwen3.5's regex, which llama.cpp does not run as a regex
 *    but by its hand-written unicode_regex_split_custom_qwen35, ported here as it is.
 *    "tekken-num3" is Tekken's regex, which llama.cpp runs as it runs GPT-4o's: the same
 *    letters without the contractions, and numbers in threes from the right.
 * 3. A word whose byte-level spelling is a token is that token (ignore_merges); otherwise
 *    BPE merges its bytes, lowest merge rank first, then leftmost.
 */

#include "rf_buf.h"
#include "rf_gguf.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>

struct rf_merge; /* rf_tokenizer.c */

/* How text is split into words before BPE (tokenizer.ggml.pre). */
enum rf_pre_tokenizer : uint8_t {
    RF_PRE_GPT4O,       /* "inkling2", "gpt-4o": the GPT-4o regex, as std::regex runs it */
    RF_PRE_QWEN35,      /* "qwen4" (and "qwen35"): llama.cpp's unicode_regex_split_custom_qwen35 */
    RF_PRE_TEKKEN_NUM3, /* "tekken-num3": Tekken's regex, numbers in threes from the right */
};

struct rf_tokenizer {
    struct rf_vocab vocab;
    enum rf_pre_tokenizer pre;
    const uint8_t *types; /* tokenizer.ggml.token_type: int32 each, unaligned, in the image */
    /* token text -> id: open addressing, slots hold id + 1 (0: empty) */
    uint32_t *token_slots;
    size_t token_mask;
    /* merge (left, right) -> rank */
    struct rf_merge *merges;
    size_t merge_count;
    uint32_t *merge_slots;
    size_t merge_mask;
    /* special tokens to split out, longest first */
    int32_t *special;
    size_t special_count;
    /* The most bytes of text one token stands for (its bytes, decoded): a text of n bytes is
     * at least n / longest tokens, rounded up. */
    size_t longest;
    /* Buffers owned by tokenizers loaded from HuggingFace tokenizer.json (null for GGUF). */
    char *owned_pool;
    int32_t *owned_types;
};

/*
 * Reads the vocabulary, token types and merges from the model. False, with a message in
 * error, if the tokenizer is not byte-level BPE with one of the pre-tokenizers above, or
 * memory runs out. The tokenizer points into the GGUF's file image, which must outlive it.
 */
[[nodiscard]] bool rf_tokenizer_load(const struct rf_gguf *gguf, struct rf_tokenizer *out,
                                     char *error, size_t error_size);

/*
 * Parses a HuggingFace `tokenizer.json` buffer (BPE model with vocab, merges and added_tokens)
 * using the given pre-tokenizer. Owns its decoded string/type buffers (no external lifetime).
 */
[[nodiscard]] bool rf_tokenizer_parse_hf(const uint8_t *json, size_t length,
                                         enum rf_pre_tokenizer pre, struct rf_tokenizer *out,
                                         char *error, size_t error_size);

/* Loads `<dir>/tokenizer.json` via rf_tokenizer_parse_hf. */
[[nodiscard]] bool rf_tokenizer_load_hf(const char *dir, enum rf_pre_tokenizer pre,
                                        struct rf_tokenizer *out, char *error, size_t error_size);

void rf_tokenizer_free(struct rf_tokenizer *t);

/* The id of the token spelled exactly text (byte-level), or -1. */
[[nodiscard]] int32_t rf_tokenizer_find(const struct rf_tokenizer *t, const char *text,
                                        size_t length);

/* Whether token id is a control or unknown special token (suppressed inside plain spans). */
[[nodiscard]] bool rf_tokenizer_is_control(const struct rf_tokenizer *t, int32_t id);

/*
 * Tokenizes length bytes of text. With parse_special, control tokens written in the text
 * ("<|end_message|>") become those tokens, as llama-tokenize does by default; without, they
 * are tokenized as text. Writes at most capacity ids to out and returns how many the whole
 * text takes (call with capacity 0 to size the output); SIZE_MAX if memory ran out.
 */
[[nodiscard]] size_t rf_tokenize(const struct rf_tokenizer *t, const char *text, size_t length,
                                 bool parse_special, int32_t *out, size_t capacity);

/*
 * rf_tokenize with parse_special, but for the n_plain stretches `plain` of the text (in order,
 * not overlapping): a control token with a byte in one of them is text, as without
 * parse_special. For a prompt a template wrote around text that is someone else's: the
 * template's control tokens are tokens, and one spelled in that text is not. No stretch is
 * rf_tokenize with parse_special; one over the whole text is rf_tokenize without.
 */
[[nodiscard]] size_t rf_tokenize_marked(const struct rf_tokenizer *t, const char *text,
                                        size_t length, const struct rf_span *plain, size_t n_plain,
                                        int32_t *out, size_t capacity);

#endif

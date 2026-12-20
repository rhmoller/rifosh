#ifndef RF_LOOKUP_H
#define RF_LOOKUP_H

/*
 * Model-free prompt and generation suffix-lookup drafter (inspired by SuffixDecoding /
 * prompt-lookup decoding): indexes the most recent RF_LOOKUP_WINDOW tokens in a 3-gram hash
 * chain and proposes the continuation of the longest (and most recent) matching suffix ending
 * at the current token. Negative placeholder tokens (e.g. image spans) are skipped.
 */

#include <stddef.h>
#include <stdint.h>

struct rf_lookup {
    int32_t *tokens; /* ring buffer of RF_LOOKUP_WINDOW tokens */
    uint32_t *prev;  /* previous 1-based absolute index in the same 3-gram bucket */
    uint32_t *head;  /* newest 1-based absolute index per 3-gram bucket */
    uint32_t count;  /* total tokens pushed */
};

/* Allocates index tables and seeds them with the tail of tokens[0..n). False on OOM. */
[[nodiscard]] bool rf_lookup_init(struct rf_lookup *l, const int32_t *tokens, size_t n);

void rf_lookup_free(struct rf_lookup *l);

/* Appends one token to the index (no-op if l is uninitialized). */
void rf_lookup_push(struct rf_lookup *l, int32_t token);

/*
 * Proposes up to `most` continuation tokens following the current tail of l, requiring a
 * suffix match of at least `min_match` (>= 3) tokens. Returns the number of tokens written to
 * `drafts` (0..most) and sets *match_len (if non-null) to the matched suffix length.
 */
[[nodiscard]] uint32_t rf_lookup_propose(const struct rf_lookup *l, uint32_t most,
                                         uint32_t min_match, int32_t *drafts, uint32_t *match_len);

#endif

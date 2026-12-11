#ifndef RF_QWEN4_DFLASH_WALK_H
#define RF_QWEN4_DFLASH_WALK_H

/*
 * The DFlash2 drafter's selector (rf_qwen4_dflash.h): its greedy walk over the candidates of
 * a block's positions. Host code, with nothing of the device in it.
 */

#include "rf_quant.h"

#include <stdint.h>

enum {
    RF_QWEN4_DFLASH_RANK = 256, /* the selector's rank */
    RF_QWEN4_DFLASH_TOP_K = 16  /* candidates a position */
};

/* The selector's tables, for rf_qwen4_dflash_walk: rows of `rank` values a token, of a type
 * rf_dequantize reads. */
struct rf_qwen4_dflash_tables {
    const uint8_t *prev, *next;
    enum rf_qtype type;
    uint32_t rank;  /* up to RF_QWEN4_DFLASH_RANK */
    uint32_t top_k; /* up to RF_QWEN4_DFLASH_TOP_K */
    uint32_t vocab;
};

/*
 * The selector's greedy walk over `rows` positions after `anchor` (llama.cpp's draft-dflash2).
 * Position i has top_k candidates, ids + i * top_k, with their logits (unary), and a gate of
 * rank values. A candidate's score is its logit plus what the token before it says of it:
 *   score[c] = sum_r next[ids[c]][r] * (prev[before][r] * gate[r]) + unary[c]
 * The pick is the best score (the first of equals), its probability the softmax over the
 * position's candidates; the token before position 0 is the anchor, then each pick. Stops
 * before a pick whose probability is under p_min, or whose candidate is no token. Returns how
 * many picks were written to drafts (and their probabilities to p, if not null).
 */
[[nodiscard]] uint32_t rf_qwen4_dflash_walk(const struct rf_qwen4_dflash_tables *t, int32_t anchor,
                                            const int32_t *ids, const float *unary,
                                            const float *gate, uint32_t rows, float p_min,
                                            int32_t *drafts, float *p);

#endif

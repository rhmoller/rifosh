#ifndef RF_DFLASH_WALK_H
#define RF_DFLASH_WALK_H

/*
 * DFlash2 candidate selector greedy walk (llama.cpp's draft-dflash2): shared across model
 * families (Qwen4, Muse Glimmer, etc.). Host code, with nothing of the device in it.
 */

#include "rf_quant.h"

#include <stdint.h>

enum {
    RF_DFLASH_RANK_MAX = 256, /* max selector rank */
    RF_DFLASH_TOP_K_MAX = 16  /* max candidates per position */
};

/* The selector's tables, for rf_dflash_walk: rows of `rank` values a token, of a type
 * rf_dequantize reads. Optional `softcap > 0` applies cap * tanh(score / cap) after the
 * transition correction (llama.cpp's dflash.selector_softcap_after_correction). */
struct rf_dflash_tables {
    const uint8_t *prev, *next;
    enum rf_qtype type;
    uint32_t rank;  /* up to RF_DFLASH_RANK_MAX */
    uint32_t top_k; /* up to RF_DFLASH_TOP_K_MAX */
    uint32_t vocab;
    float softcap; /* <= 0: none */
};

/*
 * The selector's greedy walk over `rows` positions after `anchor` (llama.cpp's draft-dflash2).
 * Position i has top_k candidates, ids + i * top_k, with their logits (unary), and a gate of
 * rank values. A candidate's score is its logit plus what the token before it says of it:
 *   score[c] = sum_r next[ids[c]][r] * (prev[before][r] * gate[r]) + unary[c]
 * followed by tanh softcap when t->softcap > 0. The pick is the best score (the first of
 * equals), its probability the softmax over the position's candidates; the token before
 * position 0 is the anchor, then each pick. Stops before a pick whose probability is under
 * p_min, or whose candidate is no token. Returns how many picks were written to drafts (and
 * their probabilities to p, if not null).
 */
[[nodiscard]] uint32_t rf_dflash_walk(const struct rf_dflash_tables *t, int32_t anchor,
                                      const int32_t *ids, const float *unary, const float *gate,
                                      uint32_t rows, float p_min, int32_t *drafts, float *p);

#endif

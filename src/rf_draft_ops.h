#ifndef RF_DRAFT_OPS_H
#define RF_DRAFT_OPS_H

/*
 * The GPU kernels of the DSpark drafter (rf_draft.h) that the target model has no use for:
 * dense Q8_0 and BF16 matvecs, per-head RMS norm with NeoX RoPE, a non-causal attention over
 * a key range, and the Markov head's recurrent step. Like rf_ops.h, every function only
 * enqueues work on `stream` and checks its arguments first (hipErrorInvalidValue, nothing
 * launched). Pointers are device pointers unless noted. Batches are token-major, with a
 * stride in floats between one token's row and the next.
 *
 * The drafter only has to be close to llama.cpp's, not bit-exact: the target model checks
 * every drafted token, so a difference costs acceptance, never output.
 */

#include "rf_ops.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_DRAFT_HEAD = 128, /* head size, and the rotated dimensions */
    RF_DRAFT_RANK = 256, /* the Markov head's rank */
    RF_DRAFT_MAX_KEYS = 1 << 20,
    RF_DRAFT_SPLIT = 256,     /* rf_draft_attention splits the keys past this many */
    RF_DRAFT_MAX_QUERIES = 24 /* query heads per KV head times tokens, for rf_draft_attention */
};

/*
 * y[t * y_stride + r] = row r of the Q8_0 matrix (rows x k, k a multiple of 32) dot token t's
 * x, for tokens 1 to RF_BATCH_MAX. x and x_stride must keep each row 16-byte aligned.
 */
[[nodiscard]] hipError_t rf_matvec_q8_0_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                               const float *x, size_t x_stride, float *y,
                                               size_t y_stride, uint32_t tokens,
                                               hipStream_t stream);

/*
 * Per-head RMS norm (if weight is set: x / sqrt(mean(x^2) + eps) * weight) and then NeoX
 * RoPE (if rope_base > 0) at position pos0 + t, of `heads` heads of RF_DRAFT_HEAD floats per
 * token. Writes the result as f32 to out (may be x) and/or as f16 to cache row
 * cache_pos0 + t (heads * RF_DRAFT_HEAD values a row); either may be null.
 */
struct rf_draft_heads_args {
    const float *x;
    size_t x_stride;
    uint32_t heads;
    uint32_t tokens;
    const float *weight; /* RF_DRAFT_HEAD, or null: no norm */
    float eps;
    float rope_base; /* 0: no rotation */
    uint32_t pos0;
    float *out;
    size_t out_stride;
    uint16_t *cache;
    uint32_t cache_pos0;
};

[[nodiscard]] hipError_t rf_draft_heads(const struct rf_draft_heads_args *args, hipStream_t stream);

/*
 * Attention of every query over the same keys key_lo .. key_hi - 1 of an f16 cache (rows of
 * heads_kv * RF_DRAFT_HEAD), with no causal mask: query head h reads kv head
 * h / (heads / heads_kv). out has heads * RF_DRAFT_HEAD floats per token. A KV head's queries
 * (heads / heads_kv times tokens, at most RF_DRAFT_MAX_QUERIES) read each key together, once.
 * Past RF_DRAFT_SPLIT keys, workgroups take a slice of the keys each and leave partial sums in
 * `partials` (rf_draft_attention_partials floats), which a second kernel adds up.
 */
struct rf_draft_attention_args {
    const float *q;
    size_t q_stride;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint32_t key_lo;
    uint32_t key_hi;
    uint32_t heads;
    uint32_t heads_kv;
    float scale;
    float *out;
    size_t out_stride;
    uint32_t tokens;
    float *partials; /* may be null when key_hi - key_lo <= RF_DRAFT_SPLIT */
    size_t partial_floats;
};

/* Floats of partials for rf_draft_attention over up to `keys` keys. */
size_t rf_draft_attention_partials(uint32_t heads, uint32_t tokens, uint32_t keys);

[[nodiscard]] hipError_t rf_draft_attention(const struct rf_draft_attention_args *args,
                                            hipStream_t stream);

/* out = silu(gate) * up, n floats (several tokens' rows end to end). */
[[nodiscard]] hipError_t rf_silu_mul(const float *gate, const float *up, uint32_t n, float *out,
                                     hipStream_t stream);

/*
 * out[t * n + e] = sum over i < count of mix[i] * x[(t * count + i) * n + e]: one weighted sum
 * of each token's `count` feature rows (count at most 8; mix on the host).
 */
[[nodiscard]] hipError_t rf_feature_mix(const float *x, uint32_t count, const float *mix,
                                        uint32_t n, uint32_t tokens, float *out,
                                        hipStream_t stream);

/*
 * One step of the Markov head's recurrent state (llama.cpp build_dspark_markov_head):
 *   j = joint_proj . [state_in, w1[*prev], hidden, f_rnn] + joint_bias    (3 x RF_DRAFT_RANK)
 *   state_out = cand + sigmoid(j0) * (state_in - cand), cand = tanh(j1);  markov = tanh(j2)
 * w1 and joint_proj are BF16; hidden and f_rnn have n floats; *prev is read on the device
 * (clamped to the vocabulary). state_out must not be state_in.
 */
struct rf_markov_step_args {
    const uint16_t *w1; /* vocab x RF_DRAFT_RANK */
    uint32_t vocab;
    const int32_t *prev;
    const float *state_in;
    const float *hidden;
    const float *f_rnn;
    uint32_t n;
    const uint16_t *joint;   /* 3 * RF_DRAFT_RANK rows of 2 * RF_DRAFT_RANK + 2 * n */
    const float *joint_bias; /* 3 * RF_DRAFT_RANK */
    float *state_out;
    float *markov;
    const int32_t *stop; /* or null: when *stop is nonzero, the step does nothing */
};

[[nodiscard]] hipError_t rf_markov_step(const struct rf_markov_step_args *args, hipStream_t stream);

/*
 * One greedy draft of the Markov head. Over r < rows the logit is
 *   l_r = (w2 row r . markov + bias[r]) + base[r],  then  softcap * tanh(l_r / softcap)
 * (no soft-cap when softcap <= 0); w2 is BF16, rows of RF_DRAFT_RANK. Writes the argmax (the
 * lowest r on ties) to *pick and its softmax probability to *p, without writing the logits.
 * With stop: does nothing when *stop is nonzero on entry, and sets *stop = step when
 * *p < p_min. partials is device scratch of rf_markov_pick_partials(rows) floats.
 */
struct rf_markov_pick_args {
    /* BF16, rows x RF_DRAFT_RANK (llama.cpp's picks); or null, and the Q8_0 of it from
     * rf_markov_w2_quantize in w2_q (16-byte aligned) and w2_d */
    const uint16_t *w2;
    const int8_t *w2_q;
    const uint16_t *w2_d;
    const float *bias;
    const float *markov;
    const float *base;
    uint32_t rows;
    float softcap;
    float *partials;
    int32_t *pick;
    float *p;
    int32_t *stop;
    int32_t step;
    float p_min;
};

size_t rf_markov_pick_partials(uint32_t rows);

/*
 * The Markov head's w2 (BF16, rows x RF_DRAFT_RANK) as Q8_0 is quantized (ggml's
 * quantize_row_q8_0: per 32 values d = max |x| / 127, q = round(x / d), d stored as F16),
 * repacked for rf_markov_pick: q (rows x RF_DRAFT_RANK int8, row-major) and d (rows x
 * RF_DRAFT_RANK / 32 F16 bits). 272 bytes a row instead of 512.
 */
[[nodiscard]] hipError_t rf_markov_w2_quantize(const uint16_t *w2, uint32_t rows, int8_t *q,
                                               uint16_t *d, hipStream_t stream);

[[nodiscard]] hipError_t rf_markov_pick(const struct rf_markov_pick_args *args, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

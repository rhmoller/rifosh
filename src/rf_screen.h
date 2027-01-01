#ifndef RF_SCREEN_H
#define RF_SCREEN_H

/*
 * Model-agnostic RaBitQ 1+2-bit Walsh-Hadamard rotated LM-head screen (k = 2048 or k = 2304;
 * Q6_K, Q4_K, or Q8_0 weights). Precomputes rotated 1-bit + 2-bit codes once on model load, then
 * screens 1..RF_BATCH_MAX tokens and evaluates bit-identical exact logits (optionally softcapped)
 * for every row within `margin` (<= 0, or 0 for exact argmax) of each token's maximum.
 */

#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct rf_lm_screen {
    const uint32_t *first;
    const uint32_t *second;
    const float *scales;
    float slack[4];
    uint32_t rows;
    uint32_t k;
};

static inline size_t rf_lm_screen_bytes(uint32_t rows, uint32_t k)
{
    const size_t n = rows;
    const size_t padded = ((n + 255u) / 256u) * 256u;
    const size_t words = k / 32u;
    /* first (padded * words u32) + second (n * words u32) + scales (n * 2 f32). */
    return (padded + n) * words * sizeof(uint32_t) + n * 2u * sizeof(float);
}

static inline size_t rf_lm_screen_scratch_bytes(uint32_t rows)
{
    const size_t n = rows;
    const size_t blocks = (n + 255u) / 256u;
    const size_t header = 32768u;
    const size_t lists = n * 2u * sizeof(uint32_t);
    const size_t best = blocks * RF_BATCH_MAX * 2u * sizeof(int32_t);
    const size_t max_sparse = RF_SPARSE_LOGITS_MAX;
    const size_t exact_vals = max_sparse * RF_BATCH_MAX * sizeof(float);
    return header + lists + best + exact_vals;
}

[[nodiscard]] hipError_t rf_lm_screen_build(enum rf_qtype type, const uint8_t *weights,
                                            uint32_t rows, uint32_t k, void *storage,
                                            struct rf_lm_screen *out, hipStream_t stream);

struct rf_lm_screen_args {
    enum rf_qtype type;
    const uint8_t *weights;
    const struct rf_lm_screen *screen;
    const float *x;
    uint32_t tokens;
    float margin;         /* finite <= 0.0f; 0.0f for exact argmax */
    float softcap;        /* 0.0f for none; > 0.0f applies tanhf(v / cap) * cap to survivors */
    size_t logits_stride; /* 0 means screen->rows */
    void *scratch;
    float *logits;
};

[[nodiscard]] hipError_t rf_lm_screen_head(const struct rf_lm_screen_args *args,
                                           hipStream_t stream);

/*
 * Reads the exact surviving (id, logit) pairs produced by the preceding rf_lm_screen_head call
 * directly from the compact scratch buffer (avoiding a full-vocab D2H copy). Synchronizes `stream`
 * and populates `out[0..tokens)`. Sets `*fell_back = true` (leaving `out[t].count = 0`) when the
 * survivor count exceeds RF_SPARSE_LOGITS_MAX or is empty, signaling the caller to fall back to a
 * dense D2H copy.
 */
[[nodiscard]] hipError_t rf_lm_screen_read_sparse(const void *scratch, uint32_t rows,
                                                  uint32_t tokens, struct rf_sparse_logits *out,
                                                  bool *fell_back, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

#ifndef RF_TIER_H
#define RF_TIER_H

/*
 * A second, small copy of the keys and values of global attention, for approximate attention
 * over long contexts (JetBrains' K2V1, Junie Local, 2026-12-03). Each key and value is
 * rotated by a fixed orthonormal transform (random signs, then a Walsh-Hadamard transform)
 * that spreads outlying dimensions over all of them; the key is then kept as 2-bit codes of
 * the Lloyd-Max quantizer for a normal distribution (levels +-0.4528 and +-1.5104) with one
 * scale, the value as signs with one scale. 56 bytes per key and head, against 512 in f16.
 *
 * A decode step scans the codes for an approximate logit of every key (rf_tier_scan), finds
 * the score of each query's top-k keys (rf_tier_select), and rf_attention then reads exactly
 * those keys and the newest `recent` ones from the f16 caches and leaves the rest out.
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_TIER_DIM = 128
};

struct rf_tier_row {
    uint32_t k[RF_TIER_DIM / 16]; /* 2-bit codes, dimension d in bits 2 (d % 16) of word d / 16 */
    float k_scale;
    uint32_t v[RF_TIER_DIM / 32]; /* signs (1: negative), dimension d in bit d % 32 */
    float v_scale;
};

/* The rotation, in place on the host (for tests): x = H (s * x) / sqrt(128). */
void rf_tier_rotate(float *x);

/*
 * Tier rows for `tokens` f16 cache rows from first_row on (n_head_kv x 128 halves each). The
 * tier holds `rows` rows per KV head, head by head: row r of head g at tier[g * rows + r].
 */
[[nodiscard]] hipError_t rf_tier_store(const uint16_t *k_cache, const uint16_t *v_cache,
                                       uint32_t n_head_kv, uint32_t rows, uint32_t first_row,
                                       uint32_t tokens, struct rf_tier_row *tier,
                                       hipStream_t stream);

/*
 * scores[(t * n_head + h) * stride + j] = the approximate logit (rotated q . decoded key,
 * times scale) of key j for query head h of token t, for j below n_keys + t, and -inf for j
 * from there to n_keys + n_queries - 2. q as for rf_attention (n_queries x n_head x 128).
 */
struct rf_tier_scan_args {
    const float *q;
    const struct rf_tier_row *tier;
    uint32_t rows; /* per KV head, as rf_tier_store */
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_queries;
    float scale;
    float *scores;
    size_t stride;
};

[[nodiscard]] hipError_t rf_tier_scan(const struct rf_tier_scan_args *args, hipStream_t stream);

/*
 * threshold[t * n_head + h]: an order key (rf_tier_order) such that the keys older than the
 * newest `recent` of that query whose order key is at least the threshold are its top `top`,
 * give or take keys whose order keys agree from the highest bit in which the query's
 * candidates differ down 22 bits. 0 (every key) when it has no more than `top` of them.
 */
struct rf_tier_select_args {
    const float *scores;
    size_t stride;
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_queries;
    uint32_t recent;
    uint32_t top;
    uint32_t *threshold;
};

[[nodiscard]] hipError_t rf_tier_select(const struct rf_tier_select_args *args, hipStream_t stream);

/* The order key of a score: larger floats give larger keys. */
static inline uint32_t rf_tier_order(float score)
{
    uint32_t u = 0;
    memcpy(&u, &score, sizeof u);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
}

#ifdef __cplusplus
}
#endif

#endif

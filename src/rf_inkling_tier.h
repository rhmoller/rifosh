#ifndef RF_INKLING_TIER_H
#define RF_INKLING_TIER_H

/*
 * A second, small copy of the keys and values of global attention, for approximate attention
 * over long contexts (JetBrains' K2V1, Junie Local, 2026-12-03). Each key and value is
 * rotated by a fixed orthonormal transform (random signs, then a Walsh-Hadamard transform)
 * that spreads outlying dimensions over all of them; the key is then kept as 2-bit codes of
 * the Lloyd-Max quantizer for a normal distribution (levels +-0.4528 and +-1.5104) with one
 * scale, the value as signs with one scale. 56 bytes per key and head, against 512 in f16.
 *
 * A decode step scans the codes for an approximate logit of every key (rf_inkling_tier_scan), finds
 * the score of each query's top-k keys (rf_inkling_tier_select), and rf_inkling_attention then
 * reads exactly those keys and the newest `recent` ones from the f16 caches and leaves the rest
 * out.
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_INKLING_TIER_DIM = 128,
    RF_INKLING_TIER_KEY_WORDS = RF_INKLING_TIER_DIM / 16 + 1, /* codes, then the scale */
    RF_INKLING_TIER_SIGN_KEYS = 32                            /* keys a sign word */
};

/*
 * A tier of `count` rows (n_head_kv x rows, rf_inkling_tier_store; row r of KV head g is row
 * i = g * rows + r). Keys as word planes, so that a wave reading a word of consecutive rows
 * reads consecutive words: word w of row i at keys[w * count + i] (RF_INKLING_TIER_KEY_WORDS words
 * a row). Values: the scales, values[i]; then the signs transposed, so that the tail reads a
 * dimension's signs of 16 keys as one word: for each head g and block b of 32 rows
 * (rows rounded up to 32), 128 words, dimension d's at
 *   values[count + (g * ceil(rows / 32) + b) * 128 + d]
 * with row 32 b + k's sign (1: negative) in bit rf_inkling_tier_sign_bit(k): keys 0-15 in the low
 * byte of each half-word, 16-31 in the high, even keys in the low half-word.
 */
struct rf_inkling_tier {
    uint32_t *keys;
    uint32_t *values;
};

/* A row put together (for tests). */
struct rf_inkling_tier_key {
    uint32_t k[RF_INKLING_TIER_DIM /
               16]; /* 2-bit codes, dimension d in bits 2 (d % 16) of word d / 16 */
    float k_scale;
};

struct rf_inkling_tier_value {
    uint32_t v[RF_INKLING_TIER_DIM / 32]; /* signs (1: negative), dimension d in bit d % 32 */
    float v_scale;
};

static inline struct rf_inkling_tier_key rf_inkling_tier_key_at(const uint32_t *keys, size_t count,
                                                                size_t i)
{
    struct rf_inkling_tier_key row;
    for (size_t w = 0; w < RF_INKLING_TIER_DIM / 16; w++) {
        row.k[w] = keys[w * count + i];
    }
    memcpy(&row.k_scale, &keys[(RF_INKLING_TIER_KEY_WORDS - 1) * count + i], sizeof row.k_scale);
    return row;
}

/* Words of a tier's values. */
static inline size_t rf_inkling_tier_value_words(uint32_t n_head_kv, uint32_t rows)
{
    const size_t heads = n_head_kv;
    const size_t blocks = (rows + RF_INKLING_TIER_SIGN_KEYS - 1) / RF_INKLING_TIER_SIGN_KEYS;
    return heads * rows + heads * blocks * RF_INKLING_TIER_DIM;
}

/* The bit of key k (0-31) of a block in its sign words. */
static inline uint32_t rf_inkling_tier_sign_bit(uint32_t k)
{
    return 8 * (k / 16) + 16 * (k % 2) + (k % 16) / 2;
}

/* Row r of head g of a tier's values (n_head_kv x rows), put together (for tests). */
static inline struct rf_inkling_tier_value rf_inkling_tier_value_at(const uint32_t *values,
                                                                    uint32_t n_head_kv,
                                                                    uint32_t rows, uint32_t g,
                                                                    uint32_t r)
{
    const size_t head = g;
    const size_t heads = n_head_kv;
    const size_t count = heads * rows;
    const size_t blocks = (rows + RF_INKLING_TIER_SIGN_KEYS - 1) / RF_INKLING_TIER_SIGN_KEYS;
    const uint32_t *signs =
        values + count + (head * blocks + r / RF_INKLING_TIER_SIGN_KEYS) * RF_INKLING_TIER_DIM;
    const uint32_t bit = rf_inkling_tier_sign_bit(r % RF_INKLING_TIER_SIGN_KEYS);
    struct rf_inkling_tier_value row;
    memset(&row, 0, sizeof row);
    for (size_t d = 0; d < RF_INKLING_TIER_DIM; d++) {
        row.v[d / 32] |= ((signs[d] >> bit) & 1U) << (d % 32);
    }
    memcpy(&row.v_scale, &values[head * rows + r], sizeof row.v_scale);
    return row;
}

/* The rotation, in place on the host (for tests): x = H (s * x) / sqrt(128). */
void rf_inkling_tier_rotate(float *x);

/*
 * Tier rows for `tokens` f16 cache rows from first_row on (n_head_kv x 128 halves each). The
 * tier holds `rows` rows per KV head, head by head.
 */
[[nodiscard]] hipError_t rf_inkling_tier_store(const uint16_t *k_cache, const uint16_t *v_cache,
                                               uint32_t n_head_kv, uint32_t rows,
                                               uint32_t first_row, uint32_t tokens,
                                               struct rf_inkling_tier tier, hipStream_t stream);

/*
 * scores[(t * n_head + h) * stride + j] = the approximate logit (rotated q . decoded key,
 * times scale) of key j for query head h of token t, for j below n_keys + t, and -inf for j
 * from there to n_keys + n_queries - 2. q as for rf_inkling_attention (n_queries x n_head x 128).
 */
struct rf_inkling_tier_scan_args {
    const float *q;
    struct rf_inkling_tier tier;
    uint32_t rows; /* per KV head, as rf_inkling_tier_store */
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_queries;
    float scale;
    float *scores;
    size_t stride;
};

[[nodiscard]] hipError_t rf_inkling_tier_scan(const struct rf_inkling_tier_scan_args *args,
                                              hipStream_t stream);

/*
 * threshold[t * n_head + h]: an order key (rf_inkling_tier_order) such that the keys older than the
 * newest `recent` of that query whose order key is at least the threshold are its top `top`,
 * give or take keys whose order keys agree from the highest bit in which the query's
 * candidates differ down 22 bits. 0 (every key) when it has no more than `top` of them.
 */
struct rf_inkling_tier_select_args {
    const float *scores;
    size_t stride;
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_queries;
    uint32_t recent;
    uint32_t top;
    uint32_t *threshold;
};

[[nodiscard]] hipError_t rf_inkling_tier_select(const struct rf_inkling_tier_select_args *args,
                                                hipStream_t stream);

/*
 * The tail: what the keys a query leaves out (rf_inkling_tier_select: older than its newest
 * `recent`, order key below its threshold) would add to its attention, from the tier alone, but for
 * keys whose score is more than RF_INKLING_TIER_TAIL_CUTOFF below the threshold's (each weighs less
 * than e^-16 of any key taken, so all of them less than (keys / top) e^-16 of those). Logit
 * score - sink[h] (the scan's score; no relative bias reaches past `recent`), value the
 * tier's v_scale * signs, rotated back. For each query head (t * n_head + h) the result goes
 * to tail + (t * n_head + h) * RF_INKLING_TIER_TAIL as rf_inkling_attention's chunk partials are
 * laid out: [0, 128)  sum_j exp(l_j - m) v_j     [128] m = max_j l_j (-inf: no tail) [129] sum_j
 * exp(l_j - m) rf_inkling_attention adds it to the exact keys (rf_inkling_attention_args.tail).
 * partials is scratch of rf_inkling_tier_tail_partials floats. Two launches.
 */
enum {
    RF_INKLING_TIER_TAIL = RF_INKLING_TIER_DIM + 4,
    RF_INKLING_TIER_TAIL_CUTOFF = 16
};

struct rf_inkling_tier_tail_args {
    const float *scores; /* rf_inkling_tier_scan's */
    size_t stride;
    const uint32_t *threshold; /* rf_inkling_tier_select's */
    struct rf_inkling_tier tier;
    uint32_t rows;
    const float *sink; /* n_queries x n_head */
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_queries;
    uint32_t recent;
    float *partials;
    float *tail;
};

size_t rf_inkling_tier_tail_partials(uint32_t n_head, uint32_t max_keys, uint32_t queries);

[[nodiscard]] hipError_t rf_inkling_tier_tail(const struct rf_inkling_tier_tail_args *args,
                                              hipStream_t stream);

/* The order key of a score: larger floats give larger keys. */
static inline uint32_t rf_inkling_tier_order(float score)
{
    uint32_t u = 0;
    memcpy(&u, &score, sizeof u);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
}

#ifdef __cplusplus
}
#endif

#endif

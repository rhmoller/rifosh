#ifndef RF_OPS_H
#define RF_OPS_H

/*
 * Launchers for the GPU kernels of one Inkling 2 layer visit outside the expert matmuls
 * (rf_kernels.h). Every pointer is a device pointer; every function only enqueues work on
 * `stream` and returns the launch's error.
 *
 * Batches: where a launcher takes a token count (up to RF_BATCH_MAX; 0 means 1), each token
 * gets exactly the arithmetic it would get alone, so a batch gives the same bits as its tokens
 * one at a time. Token t's values follow token t - 1's, unless a stride says otherwise.
 *
 * Where llama.cpp's CPU backend rounds in a particular order, these kernels round in the same
 * order (named in each comment), so that the golden dump can be matched closely. Sums may be
 * added in another order.
 */

#include "rf_kernels.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_NORM_MAX_N = 3072,
    RF_BATCH_MAX = 8,                 /* tokens per batched launch */
    RF_TOKENS_MAX = 1 << 15,          /* tokens of the launchers that take more (say so) */
    RF_CONV_BACKUP = 3 + RF_BATCH_MAX /* floats per channel of a convolution backup */
};

/*
 * RMS norm of `rows` rows of n floats (ggml_rms_norm, then ggml_mul by weight):
 *   y = (x * (1 / sqrt(mean(x^2) + eps))) * weight
 * The squares are summed as exactly as ggml's double sum (the mean rounds to the same float).
 * weight may be null (no multiply). y may be x. Invalid value for n over RF_NORM_MAX_N.
 */
[[nodiscard]] hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                     float eps, float *y, hipStream_t stream);

/* Dense y = W x for an F32 W of `rows` rows of k (k a multiple of 4, W and x 16-byte aligned). */
[[nodiscard]] hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k,
                                       const float *x, float *y, hipStream_t stream);

/* Dense y = W x for a Q6_K W (rf_quant.h) of `rows` rows of k (k a multiple of 256). */
[[nodiscard]] hipError_t rf_matvec_q6_k(const uint8_t *weights, uint32_t rows, uint32_t k,
                                        const float *x, float *y, hipStream_t stream);

/*
 * The input as llama.cpp's CPU backend rounds it for weights of `weight_type`
 * (rf_ggml_round_input, rf_quant.h): Q8_K per 256 for Q4_K and Q6_K, Q8_0 per 32 for Q8_0
 * and Q5_0. k a multiple of the block. hipErrorInvalidValue for other types.
 */
[[nodiscard]] hipError_t rf_round_input(enum rf_qtype weight_type, const float *x, uint32_t k,
                                        float *out, hipStream_t stream);

/* The states of a depth mix: up to RF_MIX_MAX_STATES vectors of at most RF_MIX_MAX_N floats. */
enum {
    RF_MIX_MAX_STATES = 8,
    RF_MIX_MAX_N = 3072
};

struct rf_conv_args {
    const float *x;
    const float *weight;
    const float *taps;
    size_t taps_stride;
    uint32_t heads;
    float *history;
    float *backup;
    uint32_t channels;
    float inv_scale;
    float *y;
    const float *base;
    float *sum;
    uint32_t tokens;
    const float *picked;
    const float *expert_weights;
    uint32_t n_used;
    uint32_t per_head; /* set by the launcher */
};

struct rf_mix_states {
    const float *state[RF_MIX_MAX_STATES];
    uint32_t count;
    uint32_t tokens; /* 0 or 1: one token; more: token t's states at state[i] + t * stride */
    size_t stride;   /* at least n */
    /* Optional (weight non-null), for one token and one query: the last state is the output
     * of this rf_short_conv (sum, or y without one), which the mix computes as it loads it,
     * writing y, sum and the history as rf_short_conv would, with the same bits. channels n;
     * no taps, backup or picked. One launch where there were two. */
    struct rf_conv_args conv;
};

/*
 * Depth mix (llama.cpp's inkling2 graph::mix) of the states, in the order given (llama.cpp's
 * is the earlier blocks last first, then the current stream). For each of n_queries query
 * columns q (query + j * n):
 *   s_i   = rms_norm(state_i)             (eps, no weight)
 *   p     = softmax_i(scale * (s_i . q))  (ggml_soft_max_ext)
 *   out_j = sum_i p_i s_i                 n floats, at out + j * n
 */
/* Invalid value for no states, more than RF_MIX_MAX_STATES, or n over RF_MIX_MAX_N. Up to
 * RF_TOKENS_MAX tokens. */
[[nodiscard]] hipError_t rf_mix(struct rf_mix_states states, const float *query, uint32_t n_queries,
                                uint32_t n, float eps, float scale, float *out, hipStream_t stream);

/*
 * rf_mix, then each output column through rms_norm (rf_rms_norm's arithmetic, so the same
 * bits): column j by norm->weight[j] (null: no weight) with norm->eps. At most
 * RF_MIX_MAX_COLUMNS columns.
 */
enum {
    RF_MIX_MAX_COLUMNS = 4
};

struct rf_norm_after {
    const float *weight[RF_MIX_MAX_COLUMNS];
    float eps;
    /* null, or also each output as f16 (the f32 value rounded): column j of token t at
     * out16 + (j * tokens + t) * n, each column's tokens n apart */
    uint16_t *out16;
};

[[nodiscard]] hipError_t rf_mix_norm(struct rf_mix_states states, const float *query,
                                     uint32_t n_queries, uint32_t n, float eps, float scale,
                                     const struct rf_norm_after *norm, float *out,
                                     hipStream_t stream);

/*
 * Loop controller c of a core layer (llama.cpp's graph::control), whole:
 *   low    = down [rms_norm(cur); rms_norm(message)]       (rank values; eps, no weight)
 *   out    = (cur - tanh(forget low) * cur) + tanh(gain low) * message
 * down is rank x 2n, gain and forget n x rank, all F32. rank must be 64; n at most
 * RF_NORM_MAX_N. low
 * (rank floats a token) is scratch. low, gain and forget must be 16-byte aligned. Up to
 * RF_TOKENS_MAX tokens, each with the bits it gets alone (unless tiled). Two launches, or one with
 * counters (below).
 */
struct rf_loop_controller_args {
    const float *cur;
    const float *message;
    const void *down; /* these three: float; uint16_t with bf16 (rf_loop_controllers) */
    const void *gain;
    const void *forget;
    float *low;            /* tokens x rank */
    float *out;            /* tokens x n */
    size_t cur_stride;     /* floats from one token's cur to the next; 0: n */
    size_t message_stride; /* the same for message */
    /* Optional, for up to RF_BATCH_MAX tokens: RF_CONTROL_COUNTERS device words, all 0 at
     * first and left 0, which make it one launch (one launch at a time per counters). */
    uint32_t *counters;
    /* Optional: also normed = rf_rms_norm(out, norm_weight, norm_eps), tokens x n (not out);
     * in the same launch with counters. */
    const float *norm_weight;
    float *normed;
    uint16_t *normed16; /* with norm_weight: null, or normed also as f16 (its values rounded) */
    uint32_t n;
    uint32_t rank;
    float eps;
    uint32_t tokens;
    float norm_eps; /* with norm_weight */
    /* Optional, for more than RF_BATCH_MAX tokens (prefill): tiled matrix products, each
     * token's out within ~3e-6 (|cur| + |message|) of its bits alone rather than those bits.
     * Used when n is a multiple of 32. */
    bool tiled;
    bool bf16;
};

enum {
    RF_CONTROL_COUNTERS = 96, /* three 128-byte lines */
    RF_CONTROLLERS_MAX = 3
};

[[nodiscard]] hipError_t rf_loop_controller(const struct rf_loop_controller_args *args,
                                            hipStream_t stream);

/*
 * Up to RF_CONTROLLERS_MAX independent controllers, each as rf_loop_controller runs it (the
 * same bits). With counters (each its own) and the same n, tokens (at most RF_BATCH_MAX) and
 * norm or not, they share one launch; otherwise they run one after another.
 *
 * Those that share a launch may all have their weights as BF16 (bf16): for the same values the
 * same bits, from half the bytes, and three in a launch wait for memory. One alone would be
 * slower for it and is refused, as rf_loop_controller refuses it.
 */
[[nodiscard]] hipError_t rf_loop_controllers(const struct rf_loop_controller_args *args,
                                             uint32_t count, hipStream_t stream);

/*
 * In place, for each of `heads` rows of dim floats (llama.cpp's graph::clip, then the global
 * layers' tau):
 *   x = x * scale                          if scale is not null (heads * dim floats)
 *   x = (x * (1 / max(|x|, threshold))) * threshold
 *   x = x * tau                            if tau != 1
 */
[[nodiscard]] hipError_t rf_clip(float *x, const float *scale, uint32_t heads, uint32_t dim,
                                 float threshold, float tau, hipStream_t stream);

/*
 * Causal short convolution (llama.cpp's graph::convolve) over `channels` channels, with 3
 * values of history per channel (history + c * 3, oldest first). For each token in order:
 *   w = [h0, h1, h2, x]
 *   s = sum_j w_j * weight[c * 4 + j]
 *   s = s + w[3 - lag] * taps[head * 4 + lag], lag = 0..3   if taps is not null, head =
 *       c / (channels / heads)
 *   y = (x + s) * inv_scale
 *   sum = base + y                                         if sum is not null (no taps then)
 * and the history becomes [h1, h2, x]. Token t's x, y, base and sum start at t * channels;
 * its taps at taps + t * taps_stride (0: heads * 4). y may be x.
 * With backup (channels * RF_CONV_BACKUP floats), the old history and the inputs are kept
 * there, so that rf_conv_rollback can undo tokens of the batch; then at most RF_BATCH_MAX
 * tokens. Without, up to RF_TOKENS_MAX; more than RF_BATCH_MAX need y apart from x (then the
 * tokens go in parallel: each output reads only inputs). Every token gets the bits it gets
 * alone.
 * With picked (and sum; at most RF_BATCH_MAX tokens), x is not read: token t's input is
 * rf_moe_weighted_sum of n_used rows of picked (token t's from picked + t * n_used *
 * channels) by expert_weights + t * n_used, with its bits. It is left in y before the
 * convolution overwrites it there, so y must not alias picked.
 */

[[nodiscard]] hipError_t rf_short_conv(const struct rf_conv_args *args, hipStream_t stream);

/*
 * Sets each of `channels` histories to what it was after the first `accepted` tokens of the
 * batch that filled backup (accepted at most RF_BATCH_MAX; 0 restores the old history).
 * history and backup are laid out as rf_short_conv's, over all the channels at once.
 */
[[nodiscard]] hipError_t rf_conv_rollback(float *history, const float *backup, size_t channels,
                                          uint32_t accepted, hipStream_t stream);

/* Stores one token's key and value, rounded to f16, at row `pos` of the caches. */
[[nodiscard]] hipError_t rf_store_kv(const float *k, const float *v, uint32_t width,
                                     uint16_t *k_cache, uint16_t *v_cache, uint32_t pos,
                                     hipStream_t stream);

/*
 * Attention of one query token at position n_keys - 1 over the cached keys 0 .. n_keys - 1
 * (llama.cpp's flash attention with an indexed bias and a zero sink):
 *
 *   d      = n_keys - 1 - j; key j is skipped if window > 0 and d >= window
 *   bias   = (d < extent ? sum_r rel_bias[d * n_rel + r] * rel[h * n_rel + r] : 0) - sink[h]
 *   l_j    = (q_h . k_j) * scale + bias
 *   out_h  = sum_j exp(l_j - m) v_j / (sum_j exp(l_j - m) + exp(-m)),  m = max(0, max_j l_j)
 *
 * q: n_head x 128, f32; caches: rows of n_head_kv x 128 f16, key j in row j, or in row
 * j % ring when ring > 0 (a sliding window's ring: ring >= window + queries - 1). Head h reads
 * kv head h / 3: n_head must be 3 n_head_kv. n_keys at most RF_ATTENTION_MAX_KEYS. (llama.cpp's
 * CPU flash attention matches with q in f32, not rounded to f16: checked against the golden
 * dump.)
 *
 * The keys go in chunks of RF_ATTENTION_CHUNK at fixed positions, each read once for all the
 * queries of the batch (or, with few chunks, once for each token); scratch holds each chunk's
 * partial result and counters (zero before the first launch, zero again after each) find the
 * last chunk to finish, which adds them up. A query's result does not depend on the batch
 * around it.
 *
 * Up to RF_BATCH_MAX queries take RF_BATCH_MAX x n_head_kv counters. More (up to
 * RF_TOKENS_MAX, not two-tier) go as groups of RF_BATCH_MAX side by side, each as a batch of
 * its own, as many to a launch as fit in the scratch: RF_ATTENTION_GROUPS x n_head_kv counters,
 * and at least rf_attention_scratch(n_head, keys, RF_BATCH_MAX) floats.
 */
enum {
    RF_ATTENTION_MAX_KEYS = 1 << 20,
    RF_ATTENTION_CHUNK = 256,
    RF_ATTENTION_GROUPS = 64,
    RF_HEAD_DIM = 128
};

/* Floats of scratch for rf_attention with up to max_keys + queries - 1 keys. */
size_t rf_attention_scratch(uint32_t n_head, uint32_t max_keys, uint32_t queries);

struct rf_attention_args {
    const float *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint32_t n_keys;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t window;
    const float *rel_bias; /* extent x n_rel */
    const float *rel;      /* n_head x n_rel */
    uint32_t n_rel;
    uint32_t extent;
    const float *sink; /* n_head */
    float scale;
    float *out;        /* n_head x 128; rf_attention_prefill: null allowed, given gate */
    const float *gate; /* null, or n_head x 128: then also gated = out * sigmoid(gate) */
    float *gated;
    uint16_t *gated16;  /* rf_attention_prefill: null, or gated as f16 here in place of gated */
    uint32_t n_queries; /* 0 or 1, or a batch: query t sees n_keys + t keys */
    uint32_t ring;      /* 0, or the rows of a ring cache */
    float *scratch;     /* rf_attention_scratch floats */
    size_t scratch_floats;
    uint32_t *counters; /* RF_BATCH_MAX or RF_ATTENTION_GROUPS x n_head_kv (above) */
    /*
     * Two-tier (rf_tier.h): null, or query i = t * n_head + h reads key j only if j is among
     * its newest `recent` keys or rf_tier_order(scores[i * scores_stride + j]) is at least
     * threshold[i]; it leaves the other keys out.
     */
    const float *scores;
    size_t scores_stride;
    const uint32_t *threshold;
    uint32_t recent;
    /*
     * With scores: null, or what the left-out keys would add, from the tier (rf_tier_tail,
     * RF_TIER_TAIL floats a query i, the layout of a chunk's partial): added in after the
     * keys read exactly.
     */
    const float *tail;
};

[[nodiscard]] hipError_t rf_attention(const struct rf_attention_args *args, hipStream_t stream);

/*
 * rf_attention for a prefill batch, on the f16 matrix instructions (kernels/flash.hip): q and
 * the softmax weights are rounded to f16 on the way into the products (f32 sums), so results
 * differ from rf_attention's by ~1e-3 and depend on the batch. Each key is read once per 32
 * queries. Up to RF_TOKENS_MAX queries; n_rel at most 16; not two-tier (scores null);
 * scratch and counters unused.
 */
[[nodiscard]] hipError_t rf_attention_prefill(const struct rf_attention_args *args,
                                              hipStream_t stream);

/*
 * A visit's attention inputs after their projections, in place, in one launch: the same
 * results as
 *   rf_clip(q, q_scale, heads, 128, qk_threshold, tau)
 *   rf_short_conv(k, k_conv, k_taps, heads_kv, k_history, heads_kv * 128, conv_scale, k)
 *   rf_clip(k, nullptr, heads_kv, 128, qk_threshold, 1)
 *   rf_short_conv(v, v_conv, v_taps, heads_kv, v_history, heads_kv * 128, conv_scale, v)
 *   rf_rms_norm(v, nullptr, heads_kv, 128, v_eps, v)
 *   rf_clip(rel, rel_scale, heads, n_rel, rel_threshold, tau)
 *   rf_store_kv(k, v, heads_kv * 128, k_cache, v_cache, 0)    unless k_cache is null
 * Token t's K and V go to row cache_pos + t of k_cache and v_cache, or (cache_pos + t) % ring
 * when ring > 0. Taps may be null. n_rel at most 128.
 */
struct rf_attention_prep_args {
    float *q;
    const float *q_scale;
    float *k;
    const float *k_conv;
    const float *k_taps;
    float *k_history;
    float *v;
    const float *v_conv;
    const float *v_taps;
    float *v_history;
    float *rel;
    const float *rel_scale;
    uint16_t *k_cache;
    uint16_t *v_cache;
    uint32_t cache_pos;
    uint32_t ring;
    uint32_t heads;
    uint32_t heads_kv;
    uint32_t n_rel;
    float qk_threshold;
    float rel_threshold;
    float tau[RF_BATCH_MAX]; /* per token, unless tau_tokens */
    float conv_scale;
    float v_eps;
    uint32_t tokens;
    float *k_backup; /* null, or rf_short_conv's backup for the K and V channels */
    float *v_backup;
    /*
     * Out of place (both or neither): K and V are read from k_in and v_in and the results
     * written to k and v, so the convolution's tokens go in parallel. Then up to
     * RF_TOKENS_MAX tokens, with tau_tokens (device, a float per token) and no backups;
     * each token gets the bits it gets alone.
     */
    const float *k_in;
    const float *v_in;
    const float *tau_tokens;
};

[[nodiscard]] hipError_t rf_attention_prep(const struct rf_attention_prep_args *args,
                                           hipStream_t stream);

/* out = a * sigmoid(gate), sigmoid(g) = 1 / (1 + exp(-g)). out may be a. */
[[nodiscard]] hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                        hipStream_t stream);

/* out = a + b. out may be a or b. */
[[nodiscard]] hipError_t rf_add(const float *a, const float *b, uint32_t n, float *out,
                                hipStream_t stream);

/*
 * Router (llama.cpp's build_moe_ffn, sigmoid gating with a selection bias, normalized):
 *   probs = sigmoid(logits)                         n_expert
 *   ids   = the n_used largest probs + bias, largest first (ties to the lower index)
 *   norm  = probs[ids] / max(sum probs[ids], 6.103515625e-5)
 * The sum is taken in double, as ggml_sum_rows does. probs may be null. n_expert at most
 * 256, n_used at most 32. For `tokens` tokens (1 to RF_BATCH_MAX), each with its own logits,
 * probs, ids and norm.
 */
[[nodiscard]] hipError_t rf_router(const float *logits, const float *bias, uint32_t n_expert,
                                   uint32_t n_used, uint32_t tokens, float *probs, int32_t *ids,
                                   float *norm, hipStream_t stream);

/*
 * The router's logits = weights x (rf_matvec_f32: F32 weights, n_expert x k), then rf_router,
 * then scaled = norm * scale (rf_scale), in one launch: the same bits as the three calls.
 * Up to RF_TOKENS_MAX tokens (RF_BATCH_MAX with groups). counter points at one device uint32
 * per RF_BATCH_MAX tokens, all 0; the kernel leaves them 0. One launch at a time per
 * counter.
 */
struct rf_router_f32_args {
    const float *weights;
    const float *x;
    uint32_t k;
    const float *bias;
    uint32_t n_expert;
    uint32_t n_used;
    float scale;
    float *logits;
    float *probs; /* may be null */
    int32_t *ids;
    float *norm;
    float *scaled;
    uint32_t *counter;
    uint32_t tokens;
    size_t x_stride;              /* 0: k */
    struct rf_moe_groups *groups; /* null, or also rf_moe_group of the ids (rf_kernels.h) */
};

[[nodiscard]] hipError_t rf_router_f32(const struct rf_router_f32_args *args, hipStream_t stream);

/*
 * One token's experts in one launch, with the bits of the separate calls:
 *   rf_router_f32 (`router`: one token, no groups; logits are scratch),
 *   s = SITU(gate, up) as rf_moe_matvec_situ_q4_k (the input router.x; gate_up Q4_K, 2 ff
 *       rows of router.k a expert),
 *   out = down with the router-weighted sum as rf_moe_matvec_sum_* (down Q8_0 or Q5_0,
 *       router.k rows of ff).
 * Its phases wait for each other through `counters`, RF_MOE_DECODE_COUNTERS device words, all
 * 0 at first and left as the kernel needs them; `launch` must not be 0 and must differ from
 * the previous launch's on the same counters (a launch count). One launch at a time per
 * buffer. That relies on the GPU starting a kernel's workgroups in order of their index, as
 * AMD GPUs do.
 */
enum {
    RF_MOE_DECODE_COUNTERS = 2048
};

struct rf_moe_decode_args {
    struct rf_router_f32_args router;
    const uint8_t *gate_up;
    size_t gate_up_stride;
    float situ_beta;
    float situ_linear_beta;
    const uint8_t *down;
    size_t down_stride;
    enum rf_qtype down_type;
    uint32_t ff;
    float *s;   /* n_used x ff */
    float *out; /* router.k */
    uint32_t *counters;
    uint32_t launch;
};

[[nodiscard]] hipError_t rf_moe_decode(const struct rf_moe_decode_args *args, hipStream_t stream);

/* Q6_K matvec for `tokens` inputs (token t's x at x + t * x_stride, y at y + t * y_stride). */
[[nodiscard]] hipError_t rf_matvec_q6_k_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                               const float *x, size_t x_stride, float *y,
                                               size_t y_stride, uint32_t tokens,
                                               hipStream_t stream);

/*
 * out[r] = the index of the largest of row r's n values (rows `stride` apart), the first of
 * equals; NaNs are passed over. At most 64 rows. Uses a buffer of the library's: one call at a
 * time per process (calls on one stream are fine).
 */
[[nodiscard]] hipError_t rf_argmax_rows(const float *x, uint32_t rows, uint32_t n, size_t stride,
                                        int32_t *out, hipStream_t stream);

/* out = x * s (ggml_scale). out may be x. */
[[nodiscard]] hipError_t rf_scale(const float *x, uint32_t n, float s, float *out,
                                  hipStream_t stream);

/* y = tanh(x * (1 / cap)) * cap, in place. */
[[nodiscard]] hipError_t rf_softcap(float *x, uint32_t n, float cap, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

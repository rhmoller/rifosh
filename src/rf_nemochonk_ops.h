#ifndef RF_NEMOCHONK_OPS_H
#define RF_NEMOCHONK_OPS_H

/*
 * Launchers for the GPU kernels of the NemoChonk forward pass (rf_nemochonk_forward.c) that the
 * shared ones (rf_ops.h, rf_kernels.h) do not cover. Every pointer is a device pointer; every
 * function only enqueues work on `stream` and returns the launch's error (hipErrorInvalidValue,
 * launching nothing, for arguments outside the limits given).
 *
 * Those that take `tokens` run a pass of consecutive tokens, each token's values after the
 * last's, and give each token the bits it gets in a pass of its own. The others work on
 * values a token's are side by side with (n of them, for all the pass's tokens).
 *
 * Where llama.cpp's CPU backend rounds in a particular order, these round in the same order,
 * so that its golden dumps can be matched closely; sums may be added in another order. Names
 * in quotes are the llama.cpp graph's (src/models/nemochonk.cpp).
 */

#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_sample.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_NEMOCHONK_DELTA_DIM = 128,  /* a GDP head's q and k */
    RF_NEMOCHONK_DELTA_VALUE = 64, /* its values */
    RF_NEMOCHONK_DELTA_STEPS = 3,  /* delta updates a token */
    RF_NEMOCHONK_GATE_DIM_MAX = 256,
    RF_NEMOCHONK_ATTENTION_DIM_MAX = 256,
    RF_NEMOCHONK_ATTENTION_HEADS_MAX = 16,
    RF_NEMOCHONK_ATTENTION_TILE = 64,    /* positions */
    RF_NEMOCHONK_ATTENTION_SPLITS = 128, /* the most runs of tiles a token's are split into */
    RF_NEMOCHONK_ATTENTION_PREFILL_DIM = 256,
    RF_NEMOCHONK_KV_Q4_ROW_BYTES = 144, /* 8 groups x (16 B nibbles + 2 B fp16 scale) for dim=256 */
    RF_NEMOCHONK_ROUTE_EXPERTS_MAX = 1024,
    RF_NEMOCHONK_ROUTE_USED_MAX = 16,
};

/* A read of the wide residual's streams (rf_nemochonk_hc_read_norm): its weights (one a
 * stream), the norm's weights, and where it goes. */
struct rf_nemochonk_read {
    const float *weights;
    const float *norm;
    float *y;
};

enum {
    RF_NEMOCHONK_READS_MAX = 2
};

/*
 * Reads of the wide residual, each RMS-normed: for each of the tokens' n values,
 *   sum_i = sum_s weights[s] * streams[3 i + s],
 * the 3 streams of value i side by side (llama.cpp's layout), then y = rms_norm(sum) * norm,
 * as rf_rms_norm computes it (n at most RF_NORM_MAX_N). The sum in float, the second and third
 * products fused into it (fmaf), as ggml_vec_dot_f32's x86 build adds a row shorter than its
 * vectors: so it matched llama.cpp's "attn_norm" bit for bit, where a double sum of the
 * rounded products left 1-ulp differences that its Q8_0 inputs turned into 6e-4 by the
 * block's end. 1 to RF_NEMOCHONK_READS_MAX reads of the same streams, in one launch.
 */
[[nodiscard]] hipError_t rf_nemochonk_hc_read_norm(const float *streams, uint32_t n,
                                                   uint32_t tokens, float eps,
                                                   const struct rf_nemochonk_read *reads,
                                                   uint32_t count, hipStream_t stream);

/*
 * The wide residual's write, in place on the streams, io:
 *   io[3 i + r] = sum_c mix[3 r + c] * io[3 i + c] + write[r] * update[i]
 * mix is F16. The mix's three products are added in double, and its sum and the update's
 * product rounded to float before they are added. The streams go in as f32: llama.cpp's CPU
 * backend does not round them to f16 for this product (rounding them moved "l_out" by 2e-4
 * from its dump).
 */
[[nodiscard]] hipError_t rf_nemochonk_hc_write(float *io, const uint16_t *mix, const float *write,
                                               const float *update, uint32_t n, hipStream_t stream);

/*
 * Fused wide-residual read + RMS-norm + Q3_A input preparation: identical to
 * rf_nemochonk_hc_read_norm, and also populates Q3_A half2 x and per-32-element float sums into
 * q3a_scratch from reads[0] (for n a multiple of 256, tokens <= RF_NEMOCHONK_BATCH_MAX).
 */
[[nodiscard]] hipError_t rf_nemochonk_hc_read_norm_q3a(const float *streams, uint32_t n,
                                                       uint32_t tokens, float eps,
                                                       const struct rf_nemochonk_read *reads,
                                                       uint32_t count, void *q3a_scratch,
                                                       hipStream_t stream);

/*
 * GDP's short convolution ("SSM_CONV", then "SILU"): per channel c of each token,
 *   out[c] = silu(sum_j weight[4 c + j] * w_j),  w = (history[3 c .. 3 c + 2], x[c])
 * the taps added in order. Then history[3 c ..] = w_1 .. w_3, for the next token. x and out
 * hold `channels` values a token. The history (3 channels floats) is a ring's (rf_ops.h).
 */
[[nodiscard]] hipError_t rf_nemochonk_conv(const float *x, const float *weight,
                                           struct rf_ring history, uint32_t channels,
                                           uint32_t tokens, float *out, hipStream_t stream);

/*
 * GDP's delta rule, `heads` heads. mixed is the convolution's output, laid out as llama.cpp
 * views it (D = RF_NEMOCHONK_DELTA_DIM, V = RF_NEMOCHONK_DELTA_VALUE, H = heads):
 *   q of head h     mixed[h D ..]
 *   k of step s     mixed[H D + s H D + h D ..]
 *   v of step s     mixed[4 H D + s H V + h V ..]
 * alpha (H) and beta (3 H, step s's at s H + h) are the raw projections. q and the k are each
 * L2-normalized (ggml_rms_norm with eps 1e-6 / D, times 1 / sqrt(D)); beta = sigmoid(beta);
 * the decay g = softplus(alpha + dt_bias) * a. Three updates of the state S (D rows by V
 * columns, row-major, a head after another), the decay on the first only:
 *   S *= exp(g) (step 0);  d_j = (v_j - sum_i S_ij k_i) beta;  S_ij += k_i d_j
 * Then out[h V + j] = sum_i S_ij q_i / sqrt(D). A token's mixed is 4 H D + 3 H V floats on
 * from the last's, its alpha and beta gate_token floats, its out H V. The state (H D V floats)
 * is a ring's (rf_ops.h).
 */
[[nodiscard]] hipError_t rf_nemochonk_delta(const float *mixed, const float *alpha,
                                            const float *beta, size_t gate_token,
                                            const float *dt_bias, const float *a, uint32_t heads,
                                            uint32_t tokens, struct rf_ring state, float *out,
                                            hipStream_t stream);

/*
 * Prefill variant of rf_nemochonk_delta using chunkwise parallel WY decomposition (CT = 16
 * tokens, M = 48 micro-steps) on F16 WMMA instructions (~5e-4 relative vs exact f32 recurrence,
 * not batch invariant). mixed and scratch must be 16-byte aligned; scratch holds at least
 * rf_nemochonk_delta_wy_scratch_bytes(heads) bytes. Reads the initial state from state.from and
 * writes only the final state to state.from + tokens (intended for non-rewindable prefill passes).
 */
size_t rf_nemochonk_delta_wy_scratch_bytes(uint32_t heads);
[[nodiscard]] hipError_t rf_nemochonk_delta_prefill_wy(const float *mixed, const float *alpha,
                                                       const float *beta, size_t gate_token,
                                                       const float *dt_bias, const float *a,
                                                       uint32_t heads, uint32_t tokens,
                                                       struct rf_ring state, void *scratch,
                                                       float *out, hipStream_t stream);

/*
 * GDP's gated norm, in place: per head h of dim values (dim at most 256) of each token,
 *   y = x * silu(gate);  x = rms_norm(y, eps) * weight      (weight: heads x dim)
 * x and gate hold heads x dim values a token.
 */
[[nodiscard]] hipError_t rf_nemochonk_gate_norm(float *x, const float *gate, const float *weight,
                                                uint32_t heads, uint32_t dim, uint32_t tokens,
                                                float eps, hipStream_t stream);

/*
 * Attention with one KV head, each query head its own softmax: token t of the pass sees the
 * first positions + t cached positions (positions 1 or more),
 *   out[h dim + d] = sum_p softmax_p(scale q_h . k_p) v_p[d], in f32.
 * k and v hold dim f16 values a position, as llama.cpp's cache keeps them; q stays f32, as in
 * its CPU flash attention (rounding it to f16 put kqv_out 1.6e-4 off its dump, where f32 is
 * 2.7e-5). q and out hold heads x dim values a token; heads at most 16, dim a multiple of 8 up
 * to 256; q, k and v 16-byte aligned. A token's positions are split into runs, by its count of
 * them alone, and summed in two launches; scratch holds rf_nemochonk_attention_scratch(heads,
 * dim, tokens) floats.
 */
[[nodiscard]] hipError_t rf_nemochonk_attention(const float *q, const uint16_t *k,
                                                const uint16_t *v, uint32_t positions,
                                                uint32_t heads, uint32_t dim, uint32_t tokens,
                                                float scale, float *scratch, float *out,
                                                hipStream_t stream);

/*
 * Fused MQA KV cache store + DSA indexer key LayerNorm: converts k and v (strided by 2 * dim)
 * to f16 in k_dst / v_dst and applies LayerNorm(idx_k, idx_norm, idx_bias, norm_eps) -> f16
 * idx_dst and/or per-row symmetric int8 (idx_i8_dst + idx_scale_dst) in a single launch.
 * F16 output is bit-identical to separate rf_to_f16 x 2 + rf_layer_norm.
 */
struct rf_nemochonk_kv_store_args {
    const float *k;
    const float *v;
    const float *idx_k;
    const float *idx_norm;
    const float *idx_bias;
    uint16_t *k_dst;   /* optional f16 K [tokens, dim] */
    uint16_t *v_dst;   /* optional f16 V [tokens, dim] */
    uint8_t *k_q4_dst; /* optional packed Q4 K [tokens, 144] (dim == 256) */
    uint8_t *v_q4_dst; /* optional packed Q4 V [tokens, 144] (dim == 256) */
    uint16_t *idx_dst;
    int8_t *idx_i8_dst;
    float *idx_scale_dst;
    uint32_t dim;
    uint32_t idx_dim;
    uint32_t tokens;
    float norm_eps;
};

[[nodiscard]] hipError_t rf_nemochonk_kv_store(const struct rf_nemochonk_kv_store_args *args,
                                               hipStream_t stream);

static inline size_t rf_nemochonk_attention_scratch(uint32_t heads, uint32_t dim, uint32_t tokens)
{
    size_t floats = tokens; /* no cast: C++ includes this too */
    floats *= RF_NEMOCHONK_ATTENTION_SPLITS;
    floats *= heads;
    return floats * (dim + 2U);
}

/*
 * rf_nemochonk_attention for a prefill pass, on the f16 matrix instructions: q and the softmax
 * weights rounded to f16 on the way into the products, sums in f32 (~1e-3 relative). Not
 * batch invariant. dim RF_NEMOCHONK_ATTENTION_PREFILL_DIM, heads a multiple of 4; q, k and v
 * 16-byte aligned. No scratch.
 */
[[nodiscard]] hipError_t rf_nemochonk_attention_prefill(const float *q, const uint16_t *k,
                                                        const uint16_t *v, uint32_t positions,
                                                        uint32_t heads, uint32_t dim,
                                                        uint32_t tokens, float scale, float *out,
                                                        hipStream_t stream);

enum {
    RF_NEMOCHONK_INDEXER_HEADS_MAX = 8,
    RF_NEMOCHONK_INDEXER_DIM_MAX = 128,
};

/*
 * DSA lightning indexer scores ("indexer_score"): token t sees positions + t keys (0 ..
 * positions + t - 1); for each key p < positions + t,
 *   scores[t * score_stride + p] = sum_{h < heads} max(0, q[t, h] . keys[p]) * weights[t, h] *
 * scale,
 * and -INFINITY for positions + t <= p < score_stride. When key_scales == nullptr, keys holds
 * dim f16 values (uint16_t) per position; when key_scales != nullptr, keys holds dim symmetric
 * int8_t values per position scaled by key_scales[p] >= 0. keys must be 16-byte aligned; dim a
 * multiple of 8 up to RF_NEMOCHONK_INDEXER_DIM_MAX; heads 1 to RF_NEMOCHONK_INDEXER_HEADS_MAX.
 */
[[nodiscard]] hipError_t rf_nemochonk_indexer_score(const float *q, const void *keys,
                                                    const float *key_scales, const float *weights,
                                                    uint32_t positions, uint32_t heads,
                                                    uint32_t dim, uint32_t tokens, float scale,
                                                    size_t score_stride, float *scores,
                                                    hipStream_t stream);

/*
 * Prefill variant of rf_nemochonk_indexer_score using F16 WMMA (32 tokens x 32 keys per iter):
 * rounds q to f16 on the way into the products, accumulates in f32. Supports f16 keys
 * (key_scales == nullptr) or per-row int8 keys (key_scales != nullptr). Requires dim ==
 * RF_NEMOCHONK_INDEXER_DIM_MAX (128), heads 1..RF_NEMOCHONK_INDEXER_HEADS_MAX, keys 16-byte
 * aligned. Not batch invariant: for prefill only.
 */
[[nodiscard]] hipError_t
rf_nemochonk_indexer_score_prefill(const float *q, const void *keys, const float *key_scales,
                                   const float *weights, uint32_t positions, uint32_t heads,
                                   uint32_t dim, uint32_t tokens, float scale, size_t score_stride,
                                   float *scores, hipStream_t stream);

/*
 * DSA top-k selection ("indexer_top_k"): for each token t (seeing n_kv = positions + t keys),
 * selects the top_k largest scores (signed IEEE-754 order, ties broken by lower index) and
 * writes their indices in ascending position order into visible[t * top_k ..] (when n_kv <=
 * top_k, writes 0 .. n_kv - 1).
 */
[[nodiscard]] hipError_t rf_nemochonk_indexer_select(const float *scores, uint32_t positions,
                                                     uint32_t top_k, uint32_t tokens,
                                                     size_t score_stride, uint32_t *visible,
                                                     hipStream_t stream);

/*
 * Multi-workgroup parallel variant of rf_nemochonk_indexer_select for small token counts at long
 * context (bit-identical output and tie-breaking to rf_nemochonk_indexer_select). scratch holds
 * at least rf_nemochonk_indexer_select_scratch_bytes(max_tokens) bytes (or null to fall back to
 * single-workgroup selection).
 */
size_t rf_nemochonk_indexer_select_scratch_bytes(uint32_t max_tokens);
[[nodiscard]] hipError_t rf_nemochonk_indexer_select_fast(const float *scores, uint32_t positions,
                                                          uint32_t top_k, uint32_t tokens,
                                                          size_t score_stride, void *scratch,
                                                          uint32_t *visible, hipStream_t stream);

static inline uint32_t rf_nemochonk_attention_sparse_runs(uint32_t top_k)
{
    const uint32_t tiles = (top_k + RF_NEMOCHONK_ATTENTION_TILE - 1U) / RF_NEMOCHONK_ATTENTION_TILE;
    const uint32_t limit = RF_NEMOCHONK_ATTENTION_SPLITS;
    const uint32_t per = (tiles + limit - 1U) / limit;
    return per == 0U ? 0U : (tiles + per - 1U) / per;
}

static inline size_t rf_nemochonk_attention_sparse_scratch(uint32_t heads, uint32_t dim,
                                                           uint32_t tokens, uint32_t top_k)
{
    size_t floats = tokens;
    floats *= rf_nemochonk_attention_sparse_runs(top_k);
    floats *= heads;
    return floats * (dim + 2U);
}

/*
 * Sparse MQA attention (DSA): token t attends to min(positions + t, top_k) positions listed in
 * visible[t * top_k ..], in f32 (batch-invariant). scratch holds
 * rf_nemochonk_attention_sparse_scratch(heads, dim, tokens, top_k) floats.
 */
[[nodiscard]] hipError_t rf_nemochonk_attention_sparse(const float *q, const uint16_t *k,
                                                       const uint16_t *v, const uint32_t *visible,
                                                       uint32_t positions, uint32_t top_k,
                                                       uint32_t heads, uint32_t dim,
                                                       uint32_t tokens, float scale, float *scratch,
                                                       float *out, hipStream_t stream);

/*
 * Prefill variant of rf_nemochonk_attention_sparse using F16 WMMA (all 16 query heads x 16
 * selected keys per tile, 4 waves per token, no scratch). Requires heads == 16, dim ==
 * RF_NEMOCHONK_ATTENTION_PREFILL_DIM (256), q/k/v 16-byte aligned. Not batch invariant.
 */
[[nodiscard]] hipError_t
rf_nemochonk_attention_sparse_prefill(const float *q, const uint16_t *k, const uint16_t *v,
                                      const uint32_t *visible, uint32_t positions, uint32_t top_k,
                                      uint32_t heads, uint32_t dim, uint32_t tokens, float scale,
                                      float *out, hipStream_t stream);

/*
 * KV view for NemoChonk MQA attention: F16 (256 halves/row) or packed per-32 symmetric INT4
 * (RF_NEMOCHONK_KV_Q4_ROW_BYTES = 144 B/row), optionally split across an immutable shared prefix
 * slab [0 .. prefix_len) (prefix_len a multiple of RF_NEMOCHONK_ATTENTION_TILE) and a private
 * tail slab [prefix_len ..).
 */
struct rf_nemochonk_kv_view {
    const void *k;
    const void *v;
    const void *prefix_k;
    const void *prefix_v;
    uint32_t prefix_len;
    bool q4;
};

struct rf_nemochonk_tree;

/*
 * Batch-invariant 4-wave/WG D-split WMMA Split-K LDS-Q decode/batch MQA attention (heads == 16,
 * dim == 256, tokens 1..RF_BATCH_MAX) over F16 or packed Q4 KV, flat or split prefix+tail:
 * - visible != nullptr: sparse DSA attention over min(positions + t, top_k) indices in visible
 * - visible == nullptr && tree != nullptr: dense tree attention (positions = tree_base + 1)
 * - visible == nullptr && tree == nullptr: dense causal attention over positions + t keys
 * scratch holds rf_nemochonk_attention_scratch(16, 256, tokens) floats.
 */
struct rf_nemochonk_attention_wmma_args {
    const float *q;
    struct rf_nemochonk_kv_view kv;
    const uint32_t *visible;
    const struct rf_nemochonk_tree *tree;
    uint32_t positions;
    uint32_t top_k;
    uint32_t tokens;
    float scale;
    float *scratch;
    float *out;
};

[[nodiscard]] hipError_t
rf_nemochonk_attention_wmma(const struct rf_nemochonk_attention_wmma_args *args,
                            hipStream_t stream);

/*
 * Prefill WMMA MQA attention (heads == 16, dim == 256, no scratch) over F16 or packed Q4 KV,
 * flat or split prefix+tail. Dense causal when visible == nullptr; sparse DSA when visible !=
 * nullptr. Not batch invariant: for prefill only.
 */
[[nodiscard]] hipError_t
rf_nemochonk_attention_prefill_kv(const float *q, const struct rf_nemochonk_kv_view *kv,
                                  const uint32_t *visible, uint32_t positions, uint32_t top_k,
                                  uint32_t tokens, float scale, float *out, hipStream_t stream);

/*
 * Indexer key view supporting optional zero-copy shared prefix [0 .. prefix_len) (prefix_len a
 * multiple of RF_NEMOCHONK_ATTENTION_TILE = 64) + private tail [prefix_len ..).
 */
struct rf_nemochonk_idx_view {
    const void *keys;
    const float *scales;
    const void *prefix_keys;
    const float *prefix_scales;
    uint32_t prefix_len;
};

struct rf_nemochonk_indexer_score_args {
    const float *q;
    struct rf_nemochonk_idx_view keys;
    const float *weights;
    const struct rf_nemochonk_tree *tree; /* non-null for tree mode (prefill must be false) */
    uint32_t positions;
    uint32_t heads;
    uint32_t dim;
    uint32_t tokens;
    float scale;
    size_t score_stride;
    float *scores;
    bool prefill;
};

[[nodiscard]] hipError_t
rf_nemochonk_indexer_score_view(const struct rf_nemochonk_indexer_score_args *args,
                                hipStream_t stream);

/*
 * The router's choice ("ffn_moe_probs", "ffn_moe_topk", "ffn_moe_weights_scaled"):
 * probs = sigmoid(logits); the `used` largest of probs + bias (or of logits + bias,
 * bias_on_logits) into ids, largest first, the lower index first among equals. When weights is
 * not null, also computes w_i = probs[ids[i]] / max(sum, 2^-14) * scale (sum in double) in the
 * same launch. experts at most 1024, used at most 16.
 */
[[nodiscard]] hipError_t rf_nemochonk_route(const float *logits, const float *bias,
                                            uint32_t experts, uint32_t used, bool bias_on_logits,
                                            uint32_t tokens, float scale, float *probs,
                                            int32_t *ids, float *weights, hipStream_t stream);

/* The FFNs' activation, in place: x = relu(limit * tanh(x * (1 / limit)))^2. */
[[nodiscard]] hipError_t rf_nemochonk_relu2(float *x, uint32_t n, float limit, hipStream_t stream);

/*
 * Fused Q8_0 matvec + clamped ReLU^2 epilogue for 1 to RF_BATCH_MAX tokens (shared expert up
 * and dense FFN up): y = relu(limit * tanh((W x) / limit))^2, bit-identical to
 * rf_matvec_q8_0_tokens followed by rf_nemochonk_relu2. k a multiple of 32; x 16-byte aligned.
 */
[[nodiscard]] hipError_t rf_nemochonk_q8_0_relu2(const uint8_t *weights, uint32_t rows, uint32_t k,
                                                 const float *x, size_t x_stride, float limit,
                                                 float *y, size_t y_stride, uint32_t tokens,
                                                 hipStream_t stream);

/*
 * Fused Q4_K matvec + clamped ReLU^2 epilogue for 1 to RF_BATCH_MAX tokens (hybrid-requant
 * shared expert up and dense FFN up): bit-identical to rf_matvec_q4_k_segments_tokens followed
 * by rf_nemochonk_relu2. k a multiple of 256; x 16-byte aligned.
 */
[[nodiscard]] hipError_t rf_nemochonk_q4_k_relu2(const uint8_t *weights, uint32_t rows, uint32_t k,
                                                 const float *x, size_t x_stride, float limit,
                                                 float *y, size_t y_stride, uint32_t tokens,
                                                 hipStream_t stream);

/*
 * Fused MoE tail for 1 to RF_BATCH_MAX tokens:
 *   update = down_w * shared_x + latent_w * routed_x
 * (both Q8_0, down_k and latent_k multiples of 32, inputs 16-byte aligned). When streams is not
 * null, applies the wide-residual write (hc_mix, hc_write) directly into streams in place;
 * otherwise writes update to out (for MTP). Bit-identical to separate Q8_0 products, rf_add, and
 * rf_nemochonk_hc_write.
 */
struct rf_nemochonk_moe_tail_args {
    const uint8_t *down_w;
    const float *shared_x;
    uint32_t down_k;
    const uint8_t *latent_w;
    const float *routed_x;
    uint32_t latent_k;
    uint32_t rows;
    uint32_t tokens;
    float *streams;
    const uint16_t *hc_mix;
    const float *hc_write;
    float *out;
};

[[nodiscard]] hipError_t rf_nemochonk_moe_tail(const struct rf_nemochonk_moe_tail_args *a,
                                               hipStream_t stream);

/*
 * Hybrid-requant fused MoE tail for 1 to RF_BATCH_MAX tokens: down_w is Q4_K (down_k a multiple
 * of 256) and latent_w is Q8_0 (latent_k a multiple of 32). Applies hc_write directly into
 * streams when streams != nullptr, otherwise writes update to out.
 */
[[nodiscard]] hipError_t rf_nemochonk_moe_tail_q4_k(const struct rf_nemochonk_moe_tail_args *a,
                                                    hipStream_t stream);

enum {
    RF_NEMOCHONK_DF_HEADS = 24,
    RF_NEMOCHONK_DF_KV_HEADS = 8,
    RF_NEMOCHONK_DF_HEAD_DIM = 128,
    RF_NEMOCHONK_DF_SPLIT_MAX = 32
};

/*
 * DFlash2 QK-norm + NeoX split-half RoPE (skipped when rope_theta <= 0, for NoPE layer 4) +
 * optional SWA ring KV write (24Q / 8KV, head_dim = 128).
 * - Inject mode (q == nullptr): processes K (8 KV heads) and writes K/V to f16 ring slots
 *   (pos0 + tok) % ring_cap; also writes normalized/rotated K to k_out if non-null.
 * - Block mode (q != nullptr): processes 24 Q heads -> q_out and 8 K heads -> k_out (f32).
 */
struct rf_nemochonk_dflash_rope_args {
    const float *q;      /* [tokens, 24, 128] f32, or nullptr in inject mode */
    const float *k;      /* [tokens, 8, 128] f32 */
    const float *v;      /* [tokens, 8, 128] f32, required when k_cache/v_cache != nullptr */
    const float *q_norm; /* [128] f32, nullable */
    const float *k_norm; /* [128] f32, nullable */
    float *q_out;        /* [tokens, 24, 128] f32, required when q != nullptr */
    float *k_out;        /* [tokens, 8, 128] f32, nullable */
    uint16_t *k_cache;   /* [ring_cap, 8, 128] f16, nullable */
    uint16_t *v_cache;   /* [ring_cap, 8, 128] f16, nullable */
    uint32_t tokens;
    uint32_t pos0;
    uint32_t ring_cap;
    float eps;
    float rope_theta; /* <= 0.0f: NoPE */
};

[[nodiscard]] hipError_t
rf_nemochonk_dflash_qk_rope_kv(const struct rf_nemochonk_dflash_rope_args *args,
                               hipStream_t stream);

/*
 * DFlash2 non-causal block-diffusion 3:1 GQA attention (24Q / 8KV, head_dim = 128, block <= 16)
 * over f16 context SWA ring [max(0, ctx_len + tok + 1 - window), ctx_len) + f32 draft block
 * [0, block). When part_o/part_m/part_l are non-null and max_splits > 0, runs WMMA Split-K
 * (4 waves/WG sharing KV loads into LDS); otherwise runs exact scalar f32 fallback.
 */
struct rf_nemochonk_dflash_attn_args {
    const float *q;        /* [block, 24, 128] f32 */
    const uint16_t *k_ctx; /* [ring_cap, 8, 128] f16 */
    const uint16_t *v_ctx; /* [ring_cap, 8, 128] f16 */
    const float *k_blk;    /* [block, 8, 128] f32 */
    const float *v_blk;    /* [block, 8, 128] f32 */
    float *part_o;         /* [block, 24, max_splits, 128] f32, or nullptr for f32 fallback */
    float *part_m;         /* [block, 24, max_splits] f32 */
    float *part_l;         /* [block, 24, max_splits] f32 */
    float *out;            /* [block, 24, 128] f32 */
    uint32_t block;
    uint32_t ctx_len;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t max_splits;
    float scale;
};

[[nodiscard]] hipError_t
rf_nemochonk_dflash_attention(const struct rf_nemochonk_dflash_attn_args *args, hipStream_t stream);

/*
 * Speculative verification tree of up to RF_BATCH_MAX nodes in topological order:
 * node 0 is the committed anchor (parent[0] == -1), and each draft node t > 0 has
 * 0 <= parent[t] < t. Each root-to-leaf path matches running those tokens one at a time bit for
 * bit across GDP (conv + delta), dense MQA, and DSA sparse attention.
 */
struct rf_nemochonk_tree {
    int8_t parent[RF_BATCH_MAX];
    uint8_t first; /* first node in this launch (0 for full tree; >0 for MTP level batches) */
};

[[nodiscard]] hipError_t rf_nemochonk_conv_tree(const float *x, const float *weight,
                                                struct rf_ring history, uint32_t channels,
                                                uint32_t tokens,
                                                const struct rf_nemochonk_tree *tree, float *out,
                                                hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_attention_tree(const float *q, const uint16_t *k,
                                                     const uint16_t *v, uint32_t positions,
                                                     uint32_t heads, uint32_t dim, uint32_t tokens,
                                                     const struct rf_nemochonk_tree *tree,
                                                     float scale, float *scratch, float *out,
                                                     hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_indexer_score_tree(const float *q, const void *keys, const float *key_scales,
                                const float *weights, uint32_t positions, uint32_t heads,
                                uint32_t dim, uint32_t tokens, const struct rf_nemochonk_tree *tree,
                                float scale, size_t score_stride, float *scores,
                                hipStream_t stream);

/*
 * RaBitQ 1+2-bit Walsh-Hadamard rotated LM-head screen (k == 3072, Q6_K or Q8_0 weights).
 * Built once on model load into a single device buffer of rf_nemochonk_screen_bytes(rows), then
 * screens 1..RF_BATCH_MAX tokens and evaluates bit-identical exact logits for every row within
 * `margin` (<= 0, or 0 for exact argmax) of each token's maximum.
 */
struct rf_nemochonk_screen {
    const uint32_t *first;
    const uint32_t *second;
    const float *scales;
    float slack[4];
    uint32_t rows;
    uint32_t k;
};

static inline size_t rf_nemochonk_screen_bytes(uint32_t rows)
{
    /* first (96 u32/row) + second (96 u32/row) + scales (2 f32/row). */
    const size_t n = rows;
    return n * (96u * 4u * 2u + 8u);
}

static inline size_t rf_nemochonk_screen_scratch_bytes(uint32_t rows)
{
    const size_t n = rows;
    const size_t blocks = rows / 256u;
    const size_t header = 32768u;
    const size_t list = n * RF_BATCH_MAX * sizeof(int32_t);
    const size_t best = blocks * RF_BATCH_MAX * 2u * sizeof(int32_t);
    const size_t sparse_max = RF_SPARSE_LOGITS_MAX;
    const size_t sparse_vals = sparse_max * RF_BATCH_MAX * sizeof(float);
    return header + list + best + sparse_vals;
}

[[nodiscard]] hipError_t rf_nemochonk_screen_build(enum rf_qtype type, const uint8_t *weights,
                                                   uint32_t rows, uint32_t k, void *storage,
                                                   struct rf_nemochonk_screen *out,
                                                   hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_screen_head(enum rf_qtype type, const uint8_t *weights,
                                                  const struct rf_nemochonk_screen *screen,
                                                  const float *x, uint32_t tokens, float margin,
                                                  void *scratch, float *logits, hipStream_t stream);

/*
 * Reads the exact surviving (id, logit) pairs produced by the preceding rf_nemochonk_screen_head
 * call directly into host out[0..tokens) (transferring ~9 KiB instead of tokens * rows floats).
 * Sets *fell_back = true (and zeroes out[0..tokens).count) if exact survivors exceeded
 * RF_SPARSE_LOGITS_MAX or any token produced zero survivors, signaling the caller to copy the
 * dense logits buffer instead.
 */
[[nodiscard]] hipError_t rf_nemochonk_screen_read_sparse(const void *scratch, uint32_t rows,
                                                         uint32_t tokens,
                                                         struct rf_sparse_logits *out,
                                                         bool *fell_back, hipStream_t stream);

/*
 * Column-major Q8_0 activation-sparse GEMV for ReLU^2 FFN down projections (dense_down and
 * down_shexp). Skips exact-zero input columns across all tokens in the batch (1..RF_BATCH_MAX),
 * with bit-identical outputs across T = 1..RF_BATCH_MAX.
 */
struct rf_nemochonk_col_q8 {
    const int8_t *qs;  /* k x rows (row fastest) */
    const uint16_t *d; /* (k / 32) x rows (row fastest, f16) */
    uint32_t rows;
    uint32_t k;
};

static inline size_t rf_nemochonk_col_q8_bytes(uint32_t rows, uint32_t k)
{
    const size_t n = rows;
    const size_t ks = k;
    const size_t align_mask = 15u;
    const size_t qs_bytes = (n * ks + align_mask) & ~align_mask;
    const size_t d_bytes = n * (ks / 32u) * sizeof(uint16_t);
    return qs_bytes + d_bytes;
}

static inline size_t rf_nemochonk_col_q8_scratch_bytes(uint32_t rows)
{
    const size_t batch = RF_BATCH_MAX;
    const size_t n = rows;
    return batch * 32u * n * sizeof(float);
}

struct rf_nemochonk_col_moe_tail_args {
    const struct rf_nemochonk_col_q8 *down;
    const float *shared_x;
    const uint8_t *latent_w; /* Q8_0, rows x latent_k */
    const float *routed_x;
    uint32_t latent_k;
    uint32_t tokens;
    float *scratch; /* rf_nemochonk_col_q8_scratch_bytes(rows) */
    /* If streams != null, fuses hc_write directly into streams; otherwise writes out. */
    float *streams;
    const uint16_t *hc_mix;
    const float *hc_write;
    float *out;
};

[[nodiscard]] hipError_t rf_nemochonk_col_q8_build(enum rf_qtype type, const uint8_t *weights,
                                                   uint32_t rows, uint32_t k, void *storage,
                                                   struct rf_nemochonk_col_q8 *out,
                                                   hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_col_gemv_q8(const struct rf_nemochonk_col_q8 *w,
                                                  const float *x, uint32_t tokens, float *scratch,
                                                  float *streams, const uint16_t *hc_mix,
                                                  const float *hc_write, float *out,
                                                  hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_col_gemv_moe_tail(const struct rf_nemochonk_col_moe_tail_args *args,
                               hipStream_t stream);

/*
 * Lossless column-major Q4_K activation-sparse GEMV for NemoChonk's Q4_K dense_down (4 layers)
 * and down_shexp (28 MoE layers + MTP): exact 4.5 bpw storage with 2 adjacent rows packed per
 * byte (qs[col][rows/2]) and SoA super-block headers (hdr[sb][4][rows]). Skips every exact-zero
 * ReLU^2 input column across T = 1..4 (tiling T = 5..8 for 0-ULP batch invariance) and shares
 * rf_nemochonk_col_q8_scratch_bytes(rows) for 16-slot partial sums.
 */
struct rf_nemochonk_col_q4k {
    const uint8_t *qs;   /* [k][rows / 2] 4-bit unsigned nibbles, 2 rows per byte */
    const uint32_t *hdr; /* [k / 256][4][rows] SoA Q4_K headers (d|dmin, sc0, sc1, sc2) */
    uint32_t rows;
    uint32_t k;
};

static inline size_t rf_nemochonk_col_q4k_bytes(uint32_t rows, uint32_t k)
{
    const size_t n = rows;
    const size_t ks = k;
    const size_t align_mask = 255u;
    const size_t qs_bytes = (ks * (n / 2u) + align_mask) & ~align_mask;
    const size_t hdr_bytes = (ks / 256u) * 4u * n * sizeof(uint32_t);
    return qs_bytes + hdr_bytes;
}

struct rf_nemochonk_col_q4k_moe_tail_args {
    const struct rf_nemochonk_col_q4k *down;
    const float *shared_x;
    const uint8_t *latent_w; /* Q8_0, rows x latent_k */
    const float *routed_x;
    uint32_t latent_k;
    uint32_t tokens;
    float *scratch; /* rf_nemochonk_col_q8_scratch_bytes(rows) */
    /* If streams != null, fuses hc_write directly into streams; otherwise writes out. */
    float *streams;
    const uint16_t *hc_mix;
    const float *hc_write;
    float *out;
};

[[nodiscard]] hipError_t rf_nemochonk_col_q4k_build(const uint8_t *weights, uint32_t rows,
                                                    uint32_t k, void *storage,
                                                    struct rf_nemochonk_col_q4k *out,
                                                    hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_col_gemv_q4k(const struct rf_nemochonk_col_q4k *w,
                                                   const float *x, uint32_t tokens, float *scratch,
                                                   float *streams, const uint16_t *hc_mix,
                                                   const float *hc_write, float *out,
                                                   hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_col_gemv_q4k_moe_tail(const struct rf_nemochonk_col_q4k_moe_tail_args *args,
                                   hipStream_t stream);

/*
 * Pair-plane repacked activation-sparse MXFP4 routed down experts: exact same byte count as raw
 * GGUF MXFP4 (qs[kb][16][rows] then ex[kb/4][rows][4] per expert). Decode and batched verify
 * skip every 32-element block and pair-plane whose ReLU^2 inputs are zero (~75% skipped at T=1)
 * with bit-identical results across T = 1..RF_BATCH_MAX.
 */
[[nodiscard]] hipError_t rf_nemochonk_mxfp4_pair_repack(const uint8_t *src, uint8_t *dst,
                                                        uint32_t experts, uint32_t rows, uint32_t k,
                                                        hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_moe_down_paired(const uint8_t *weights, size_t expert_stride,
                                                      uint32_t rows, uint32_t k, const int32_t *ids,
                                                      uint32_t n_ids, const float *x, float *y,
                                                      hipStream_t stream);

enum {
    RF_NEMOCHONK_BATCH_MAX = 16,     /* max tokens per 0-ULP exact verify batch */
    RF_NEMOCHONK_MOE_MAX_PICKS = 160 /* 16 tokens * 10 experts in one single MoE group */
};

/* Wide MoE expert grouping for up to RF_NEMOCHONK_MOE_MAX_PICKS (160) picks in one launch. */
struct rf_nemochonk_moe_groups {
    uint32_t count;
    int32_t expert[RF_NEMOCHONK_MOE_MAX_PICKS];
    uint64_t members[RF_NEMOCHONK_MOE_MAX_PICKS][3];
};

[[nodiscard]] hipError_t rf_nemochonk_moe_group(const int32_t *ids, uint32_t n_picks,
                                                struct rf_nemochonk_moe_groups *groups,
                                                hipStream_t stream);

/*
 * Fused router top-k selection + wide MoE pick grouping for T = 1..RF_NEMOCHONK_BATCH_MAX
 * (tokens * used <= RF_NEMOCHONK_MOE_MAX_PICKS): bit-identical to rf_nemochonk_route followed
 * by rf_nemochonk_moe_group. When groups is null, behaves identically to rf_nemochonk_route.
 */
[[nodiscard]] hipError_t rf_nemochonk_route_group(const float *logits, const float *bias,
                                                  uint32_t experts, uint32_t used,
                                                  bool bias_on_logits, uint32_t tokens, float scale,
                                                  float *probs, int32_t *ids, float *weights,
                                                  struct rf_nemochonk_moe_groups *groups,
                                                  hipStream_t stream);

/*
 * Fused MoE weighted sum + RMSNorm: bit-identical to rf_moe_weighted_sum followed by
 * rf_rms_norm (rows <= RF_NORM_MAX_N).
 */
[[nodiscard]] hipError_t
rf_nemochonk_moe_weighted_sum_norm(const float *picked, const float *expert_weights,
                                   const float *norm_weight, uint32_t n_used, uint32_t rows,
                                   uint32_t tokens, float eps, float *out, hipStream_t stream);

[[nodiscard]] hipError_t rf_nemochonk_moe_down_paired_grouped(const uint8_t *weights,
                                                              size_t expert_stride, uint32_t rows,
                                                              uint32_t k,
                                                              const struct rf_moe_groups *groups,
                                                              uint32_t n_picks, const float *x,
                                                              float *y, hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_moe_down_paired_wide(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                  uint32_t k, const struct rf_nemochonk_moe_groups *groups,
                                  uint32_t n_picks, const float *x, float *y, hipStream_t stream);

/*
 * Full-vocabulary 1,536-column 1-bit sign shortlist + exact GatherGemv for NemoChonk's MTP
 * draft head (Q6_K or Q8_0 output weights). Evaluates 1 or 2 frontier rows in one pass over
 * the 50 MiB sign table, gathers exact logits for up to 2,048 candidates, and writes either
 * top-1 (token id + softmax prob, when top_k == 1) or top-k (vocab ids + exact logits).
 */
enum {
    RF_NEMOCHONK_SIGN_DIMS = 1536,
    RF_NEMOCHONK_SIGN_SHORTLIST_MAX = 2048
};

struct rf_nemochonk_sign_head {
    const int32_t *dims;
    const uint32_t *bits;
    const float *scale;
    uint32_t rows;
    uint32_t k;
};

static inline size_t rf_nemochonk_sign_head_bytes(uint32_t rows)
{
    const size_t n = rows;
    const size_t align_mask = 255u;
    const size_t dims_bytes = (RF_NEMOCHONK_SIGN_DIMS * sizeof(int32_t) + align_mask) & ~align_mask;
    const size_t bits_bytes =
        ((RF_NEMOCHONK_SIGN_DIMS / 32u) * n * sizeof(uint32_t) + align_mask) & ~align_mask;
    const size_t scale_bytes = n * sizeof(float);
    return dims_bytes + bits_bytes + scale_bytes;
}

static inline size_t rf_nemochonk_sign_shortlist_scratch_bytes(void)
{
    const size_t shortlist = RF_NEMOCHONK_SIGN_SHORTLIST_MAX;
    return shortlist * 2u * (sizeof(int32_t) + sizeof(float));
}

[[nodiscard]] hipError_t rf_nemochonk_sign_head_build(enum rf_qtype type, const uint8_t *weights,
                                                      uint32_t rows, uint32_t k, void *storage,
                                                      struct rf_nemochonk_sign_head *out,
                                                      hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_sign_shortlist_head(enum rf_qtype type, const uint8_t *weights,
                                 const struct rf_nemochonk_sign_head *head, const float *x,
                                 uint32_t out_rows, uint32_t top_k, void *scratch, int32_t *out_ids,
                                 float *out_vals, hipStream_t stream);

/*
 * RaBitQ 1+2-bit Walsh-Hadamard pre-ReLU^2 screen for NemoChonk's MXFP4 routed up_exps
 * (k == 768, rows a multiple of 256). Pass 1 evaluates a 1-bit rotated sketch over all rows,
 * Pass 2 refines surviving rows with a 2-bit code and evaluates exact MXFP4 + clamped ReLU^2
 * only on rows whose upper bound exceeds `tau`. Bit-identical across T = 1..RF_BATCH_MAX.
 */
struct rf_nemochonk_up_screen {
    const uint32_t *first;  /* [experts][rows/256][6][256][4] 1-bit WHT codes */
    const uint32_t *second; /* [experts][rows][24] 2-bit WHT refinement codes */
    const uint16_t *scales; /* [experts][rows][4] f16 (f1, f2, e1, e2) */
    uint32_t experts;
    uint32_t rows;
    uint32_t k;
};

struct rf_nemochonk_up_screen_args {
    const uint8_t *raw;
    size_t expert_stride;
    const struct rf_nemochonk_up_screen *screen;
    const float *x; /* [tokens][768] */
    uint32_t tokens;
    uint32_t n_used;
    float z1;
    float z2;
    float tau;
    float relu_limit;
    void *scratch;
    float *y; /* [tokens * n_used][rows] */
};

static inline size_t rf_nemochonk_up_screen_bytes(uint32_t experts, uint32_t rows)
{
    const size_t n = experts;
    const size_t r = rows;
    const size_t align_mask = 255u;
    const size_t plane_bytes = (n * r * 24u * sizeof(uint32_t) + align_mask) & ~align_mask;
    const size_t scale_bytes = (n * r * 4u * sizeof(uint16_t) + align_mask) & ~align_mask;
    return 2u * plane_bytes + scale_bytes;
}

static inline size_t rf_nemochonk_up_screen_scratch_bytes(uint32_t max_picks, uint32_t rows)
{
    const size_t picks = max_picks;
    const size_t r = rows;
    const size_t header = 8192u;
    return header + picks * r * 16u;
}

[[nodiscard]] hipError_t rf_nemochonk_up_screen_build(const uint8_t *raw, size_t expert_stride,
                                                      uint32_t experts, uint32_t rows, uint32_t k,
                                                      void *storage,
                                                      struct rf_nemochonk_up_screen *out,
                                                      hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_moe_up_screened(const struct rf_nemochonk_up_screen_args *args, const int32_t *ids,
                             hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_moe_up_screened_grouped(const struct rf_nemochonk_up_screen_args *args,
                                     const struct rf_moe_groups *groups, hipStream_t stream);

[[nodiscard]] hipError_t
rf_nemochonk_moe_up_screened_wide(const struct rf_nemochonk_up_screen_args *args,
                                  const struct rf_nemochonk_moe_groups *groups, hipStream_t stream);

/*
 * Role-aware 3.50-bpw asymmetric Q3_A quantization for GDP input projections (q, k, v, gate).
 * 112 bytes per 256-weight super-block (same 16-byte 6-bit scale+min header as Q4_K + 8 x 12 B
 * packed 3-bit weights). Matvec converts x once per launch to half2 + per-sub-block sums and
 * runs identical v_dot2_f32_f16 + fmaf ops per token (0-ULP bit-invariant across T = 1..16).
 */
enum {
    RF_NEMOCHONK_Q3A_SEGMENTS_MAX = 4,
    RF_NEMOCHONK_Q3A_CHUNK_MAX = 8,
    RF_NEMOCHONK_Q3A_BLOCK_WEIGHTS = 256,
    RF_NEMOCHONK_Q3A_BLOCK_BYTES = 112,
};

struct rf_nemochonk_q3a_segment {
    const uint8_t *weights;
    float *y;
    size_t y_stride;
    uint32_t rows;
};

static inline size_t rf_nemochonk_q3a_bytes(uint32_t rows, uint32_t k)
{
    const size_t r = rows;
    const size_t blocks = k / RF_NEMOCHONK_Q3A_BLOCK_WEIGHTS;
    return r * blocks * RF_NEMOCHONK_Q3A_BLOCK_BYTES;
}

static inline size_t rf_nemochonk_q3a_scratch_bytes(uint32_t max_tokens, uint32_t k)
{
    const size_t m = max_tokens;
    const size_t align_mask = 255u;
    const size_t xh_bytes = (m * (k / 2u) * 4u + align_mask) & ~align_mask;
    const size_t xsum_bytes = (m * (k / 32u) * sizeof(float) + align_mask) & ~align_mask;
    return xh_bytes + xsum_bytes;
}

[[nodiscard]] hipError_t rf_nemochonk_q3a_build(enum rf_qtype src_type, const uint8_t *src,
                                                uint32_t rows, uint32_t k, uint8_t *dst,
                                                hipStream_t stream);

/*
 * Fused GDP input projection: runs up to RF_NEMOCHONK_Q3A_SEGMENTS_MAX Q3_A segments (q, k, v,
 * gate) and up to RF_NEMOCHONK_Q3A_Q8_TAIL_MAX Q8_0 segments (alpha, beta) in a single launch.
 * When x_prepped is true, skips q3a_prep_x_kernel and reads the pre-converted half2 x + xsum from
 * scratch (populated by rf_nemochonk_hc_read_norm_q3a). Bit-identical to separate Q3_A + Q8_0.
 */
enum {
    RF_NEMOCHONK_Q3A_Q8_TAIL_MAX = 2
};

[[nodiscard]] hipError_t
rf_nemochonk_q3a_gdp_tokens(const struct rf_nemochonk_q3a_segment *q3_segs, uint32_t n_q3,
                            const struct rf_matvec_segment *q8_segs, uint32_t n_q8, uint32_t k,
                            const float *x, size_t x_stride, uint32_t n_tokens, void *scratch,
                            bool x_prepped, hipStream_t stream);

/*
 * Fused MoE BF16 router matvec + Q8_0 latent_down matvec on shared input `x` for
 * 1..RF_NEMOCHONK_BATCH_MAX tokens (k a multiple of 32, x 16-byte aligned, router_bf16 8-byte
 * aligned). Bit-identical (0 ULP) to separate rf_matvec_bf16_tokens and rf_matvec_q8_0_tokens.
 */
struct rf_nemochonk_router_latent_q8_args {
    const uint16_t *router_bf16;
    float *router_y;
    size_t router_y_stride;
    uint32_t router_rows;
    const uint8_t *latent_q8_0;
    float *latent_y;
    size_t latent_y_stride;
    uint32_t latent_rows;
    const float *x;
    size_t x_stride;
    uint32_t k;
    uint32_t tokens;
};

[[nodiscard]] hipError_t
rf_nemochonk_router_latent_q8_0(const struct rf_nemochonk_router_latent_q8_args *args,
                                hipStream_t stream);

/*
 * Fused dual RMSNorm for MTP input preparation and pre-MoE dual norm:
 *   y0[t * s0 + 0 .. n - 1] = rms_norm(x0 + t * n, eps) * w0
 *   y1[t * s1 + 0 .. n - 1] = rms_norm(x1 + idx1(t) * n, eps) * w1
 * where s0 = (y0_stride == 0 ? n : y0_stride), s1 = (y1_stride == 0 ? n : y1_stride), and
 * idx1(t) is t when tree1 == nullptr or (uint32_t)tree1->parent[tree1->first + t] when tree1 !=
 * nullptr (requiring tree1->first > 0 and valid parent indices). Bit-identical to separate
 * parent gather, rf_rms_norm x 2, and 2D interleave copies.
 */
struct rf_nemochonk_dual_norm_args {
    const float *x0;
    const float *w0;
    float *y0;
    const float *x1;
    const float *w1;
    float *y1;
    const struct rf_nemochonk_tree *tree1;
    size_t y0_stride;
    size_t y1_stride;
    uint32_t rows;
    uint32_t n;
    float eps;
};

[[nodiscard]] hipError_t rf_nemochonk_dual_rms_norm(const struct rf_nemochonk_dual_norm_args *args,
                                                    hipStream_t stream);

enum {
    RF_NEMOCHONK_DELTA_LOG_STRIDE = 580, /* 4 (decay + pad) + 3*128 (k) + 3*64 (d) floats */
    RF_NEMOCHONK_DELTA_REPLAY_LAYERS_MAX = 40,
    RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX = 16,
};

static inline uint8_t rf_nemochonk_parent_u8(int8_t p)
{
#ifdef __cplusplus
    return static_cast<uint8_t>(p);
#else
    return (uint8_t)p;
#endif
}

/*
 * Computes a DFS traversal order[0..tokens) of `tree` (valid root-0 topological tree, tokens
 * 1..RF_BATCH_MAX) so linear chains stay in registers across consecutive steps, and sets
 * *write_mask_out to the bitmask of nodes (always including root 0) whose state is revisited by a
 * later branch.
 */
static inline void rf_nemochonk_tree_dfs_plan(const struct rf_nemochonk_tree *tree, uint32_t tokens,
                                              uint8_t order_out[RF_BATCH_MAX],
                                              uint32_t *write_mask_out)
{
    uint8_t top = 0;
    while (top + 1U < tokens && top + 1U < RF_BATCH_MAX) {
        top++;
    }
    uint8_t stack[RF_BATCH_MAX];
    uint32_t sp = 0;
    uint32_t n_out = 0;
    stack[sp++] = 0;
    while (sp > 0 && n_out < tokens) {
        const uint8_t u = stack[--sp];
        order_out[n_out++] = u;
        for (uint8_t c = top; c > u; c--) {
            const int8_t pc = tree->parent[c];
            if (pc >= 0 && rf_nemochonk_parent_u8(pc) == u) {
                stack[sp++] = c;
            }
        }
    }
    uint32_t mask = 1U;
    for (uint32_t s = 1; s < n_out; s++) {
        const int8_t par = tree->parent[order_out[s]];
        if (par >= 0) {
            const uint8_t pu = rf_nemochonk_parent_u8(par);
            if (pu != order_out[s - 1U]) {
                mask |= 1U << pu;
            }
        }
    }
    *write_mask_out = mask;
}

/*
 * Fused single-WG-per-head GDP delta rule + gated RMSNorm (V = 64, D = 128, 3 steps, tokens
 * 1..RF_NEMOCHONK_BATCH_MAX linear or 1..RF_BATCH_MAX tree in DFS order) with sparse state ring
 * commits (`write_state_mask`) and compact rank-1 update logging (`log_mask` -> `log_dst`) for
 * deferred rewind/keep_tree materialization. Bit-identical (0 ULP) to rf_nemochonk_delta /
 * rf_nemochonk_delta_tree followed by rf_nemochonk_gate_norm.
 */
struct rf_nemochonk_delta_gated_args {
    const float *mixed;
    const float *alpha;
    const float *beta;
    size_t gate_token;
    const float *dt_bias;
    const float *a;
    const float *gate;
    const float *norm_weight;
    const struct rf_nemochonk_tree *tree;
    struct rf_ring state;
    float *log_dst;
    float *out;
    uint32_t heads;
    uint32_t tokens;
    uint32_t write_state_mask;
    uint32_t log_mask;
    float norm_eps;
};

[[nodiscard]] hipError_t rf_nemochonk_delta_gated(const struct rf_nemochonk_delta_gated_args *args,
                                                  hipStream_t stream);

/*
 * Replays `n_steps` logged rank-1 GDP updates (`step_tokens[0..n_steps)`) from `from_slot` into
 * `to_slot` across all `n_layers` GDP blocks in a single kernel launch. Bit-identical (0 ULP) to
 * per-token state writes in rf_nemochonk_delta / rf_nemochonk_delta_tree.
 */
struct rf_nemochonk_delta_replay_args {
    float *state_base;
    const float *log_base;
    size_t slot_stride;
    size_t layer_log_stride;
    uint32_t layer_delta_offs[RF_NEMOCHONK_DELTA_REPLAY_LAYERS_MAX];
    uint8_t step_tokens[RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX];
    uint32_t n_layers;
    uint32_t n_steps;
    uint32_t heads;
    uint32_t from_slot;
    uint32_t to_slot;
};

[[nodiscard]] hipError_t
rf_nemochonk_delta_replay(const struct rf_nemochonk_delta_replay_args *args, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

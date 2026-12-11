#ifndef RF_QWEN4_OPS_H
#define RF_QWEN4_OPS_H

/*
 * Launchers for the GPU kernels of the Qwen4 forward pass (rf_qwen4_forward.c) that Inkling's
 * do not cover. Every pointer is a device pointer; every function only enqueues work on
 * `stream` and returns the launch's error (hipErrorInvalidValue, launching nothing, for
 * arguments outside the limits given).
 *
 * Where llama.cpp's CPU backend rounds in a particular order, these round in the same order,
 * so that its golden dumps can be matched closely; sums may be added in another order. Names
 * in quotes are the llama.cpp graph's (src/models/qwen4exp.cpp).
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_QWEN4_NORM_MAX_N = 8192, /* rf_qwen4_norm's n (the mixers' rows: 3072) */
    RF_QWEN4_HC_RANK_MAX = 256,
    RF_QWEN4_ROUTE_MAX_USED = 16, /* experts a token, at most */
    RF_QWEN4_PLE_TAPS = 4,        /* the PLE convolution's taps, */
    RF_QWEN4_PLE_HIST = 9,        /* and the inputs it keeps (taps - 1, 3 apart) */
    RF_QWEN4_TOKENS_MAX = 8,      /* tokens of the launchers that say "up to" */
    RF_QWEN4_KPOOL = 4,
    RF_QWEN4_SPLIT_ROWS = 1024 /* cells a QSA block pools */
};

/*
 * Batches: where a launcher takes `tokens`, it does each token's arithmetic exactly as it
 * would for that token alone, so a batch gives every token the bits of one-token calls. Token
 * t's data is one token's size further on unless a stride says otherwise. Recurrent state
 * (histories, the delta rule's) goes through the tokens in order.
 */

/*
 * RMS norm of `rows` rows of n floats a token (ggml_rms_norm, then ggml_mul by the weight,
 * then ggml_scale by post if it is not 1): row i of token t is x + t * x_token + i * x_stride,
 * its weight weight + i * w_stride (w_stride 0: one weight for all rows; weight null: none),
 * its output y + t * y_token + i * y_stride.
 *   y = ((x * (1 / sqrt(mean(x^2) + eps))) * weight) * post
 * The squares are summed as exactly as ggml's double sum. n up to RF_QWEN4_NORM_MAX_N. y may
 * be x. Many rows of up to 256 values take a wave each rather than a workgroup, with the same
 * bits.
 */
struct rf_qwen4_norm_args {
    const float *x;
    size_t x_stride;
    size_t x_token;
    const float *weight;
    size_t w_stride;
    float *y;
    size_t y_stride;
    size_t y_token;
    uint32_t rows;
    uint32_t tokens;
    uint32_t n;
    float eps;
    float post;
    /* null, or each value is then multiplied by its gate's sigmoid, as rf_qwen4_mul_sigmoid
     * multiplies the norm: row r of token t reads gate + t * gate_token + r * gate_stride */
    const float *gate;
    size_t gate_stride;
    size_t gate_token;
};

[[nodiscard]] hipError_t rf_qwen4_norm(const struct rf_qwen4_norm_args *args, hipStream_t stream);

/*
 * y = W x for a BF16 W of `rows` rows of k (k a multiple of 8, W 16-byte aligned), for up to
 * RF_QWEN4_TOKENS_MAX tokens (x k floats a token, y rows), reading W once. Below
 * RF_QWEN4_SPLIT_ROWS rows a workgroup shares each row (a wave a row leaves CUs idle); the
 * choice is by shape only, so a batch gives each token the bits it gets alone.
 */
[[nodiscard]] hipError_t rf_qwen4_matvec_bf16(const uint16_t *weights, uint32_t rows, uint32_t k,
                                              const float *x, float *y, uint32_t tokens,
                                              hipStream_t stream);

/* The same for an F32 W (16-byte aligned), always a workgroup a row: Qwen4's F32 products are
 * the router's 256 rows and the shared expert's gate, 1 row. */
[[nodiscard]] hipError_t rf_qwen4_matvec_f32(const float *weights, uint32_t rows, uint32_t k,
                                             const float *x, float *y, uint32_t tokens,
                                             hipStream_t stream);

/*
 * Expert products for Q6_K weights, as rf_moe_matvec_q4_k (rf_kernels.h): expert ids[s]'s
 * rows of k (a multiple of 256) times x + (s / ids_per_x) * x_stride, into y + s * rows.
 */
[[nodiscard]] hipError_t rf_qwen4_moe_matvec_q6_k(const uint8_t *weights, size_t expert_stride,
                                                  uint32_t rows, uint32_t k, const int32_t *ids,
                                                  uint32_t n_ids, uint32_t ids_per_x,
                                                  const float *x, size_t x_stride, float *y,
                                                  hipStream_t stream);

/* out = x rounded to bf16, as llama.cpp rounds the input of a BF16 product. */
[[nodiscard]] hipError_t rf_qwen4_round_bf16(const float *x, uint32_t n, float *out,
                                             hipStream_t stream);

/*
 * The hyper-connection mixer's low rank: from the down product's rank + n_inject values,
 *   lo[i]     = silu(down[i] * 1/hc)           i < rank  ("hc_gate"'s input)
 *   inject[s] = down[rank + s] * 1/hc          s < n_inject ("hc_inject"; may be 0)
 */
[[nodiscard]] hipError_t rf_qwen4_hc_low(const float *down, uint32_t rank, uint32_t n_inject,
                                         uint32_t hc, uint32_t tokens, float *lo, float *inject,
                                         hipStream_t stream);

/* "hc_mixed": out[i] = (1/hc) * sum over s < hc of xn[s * n + i] * sigmoid(gate[s * n + i]). */
[[nodiscard]] hipError_t rf_qwen4_hc_pre(const float *xn, const float *gate, uint32_t n,
                                         uint32_t hc, uint32_t tokens, float *out,
                                         hipStream_t stream);

/* "hc_combine": res[s * n + i] = block[i] * (2 * sigmoid(inject[s])) + res[s * n + i]. */
[[nodiscard]] hipError_t rf_qwen4_hc_post(const float *block, const float *inject, uint32_t n,
                                          uint32_t hc, uint32_t tokens, float *res,
                                          hipStream_t stream);

/*
 * Q4_K gate and up products of the picked experts and the shared expert, with silu(gate) * up
 * (rf_qwen4_swiglu) on them, in one launch: for each of the n_ids picks i (token i / ids_per_x)
 *   e_act[i * ff + j] = silu(gate[ids[i]] row j . x) * (up[ids[i]] row j . x)
 * and, if shared_gate is not null, for each of the tokens t the same of the shared expert into
 * s_act[t * ff + j]. Each product as rf_moe_matvec_q4_k_tokens computes it (the shared expert's
 * as an expert of stride 0). k a multiple of 256; weights, strides and x 16-byte aligned.
 */
struct rf_qwen4_gate_up_args {
    const uint8_t *gate, *up; /* experts, expert_stride apart */
    size_t expert_stride;
    const int32_t *ids;
    uint32_t n_ids, ids_per_x;
    const uint8_t *shared_gate, *shared_up; /* or null */
    uint32_t tokens;
    const float *x; /* x_stride apart, token by token */
    size_t x_stride;
    uint32_t ff, k;
    float *e_act, *s_act;
};

[[nodiscard]] hipError_t rf_qwen4_gate_up_q4_k(const struct rf_qwen4_gate_up_args *args,
                                               hipStream_t stream);

/*
 * Fused for decode, with the bits of the separate kernels: rf_qwen4_hc_post on res (if block
 * is not null), then the grouped RMS norm of each of the hc streams of res (n each, by its
 * part of weight) into xn: "hc_combine" then "hc_norm". n up to 3072.
 *
 * For a prefill, xn16 and scales in place of xn: the norm as f16 (as rf_to_f16 rounds xn),
 * the GEMMs' input, and each stream's 1 / sqrt(mean(x^2) + eps), from which
 * rf_qwen4_hc_up_gemm has xn again as (res * scale) * weight.
 */
struct rf_qwen4_hc_post_norm_args {
    const float *block;  /* n a token, or null: only the norm */
    const float *inject; /* hc a token */
    float *res;          /* hc x n a token */
    const float *weight; /* hc x n */
    float *xn;           /* hc x n a token, or null with xn16 and scales */
    uint16_t *xn16;      /* hc x n a token */
    float *scales;       /* hc a token */
    uint32_t n, hc, tokens;
    float eps;
};

[[nodiscard]] hipError_t rf_qwen4_hc_post_norm(const struct rf_qwen4_hc_post_norm_args *args,
                                               hipStream_t stream);

/*
 * For a prefill, on the matrix instructions: the mixer's up product (BF16, 4 x n rows of
 * 256, of lo as f16, each sum as rf_gemm_bf16 computes it) and rf_qwen4_hc_pre of it and the
 * normed streams, in one launch with their bits. The gates are not stored, and the normed
 * streams are computed again from res, scales and the norm's weight (rf_qwen4_hc_post_norm
 * with xn16). 4 streams, rank 256.
 */
struct rf_qwen4_hc_up_gemm_args {
    const uint16_t *weights; /* 4 x n rows of 256, 16-byte aligned */
    const uint16_t *lo16;    /* 256 a token, 8-byte aligned */
    const float *res;        /* 4 x n a token */
    const float *scales;     /* 4 a token */
    const float *norm;       /* 4 x n */
    float *mixed;            /* n a token */
    uint32_t n, tokens;
};

[[nodiscard]] hipError_t rf_qwen4_hc_up_gemm(const struct rf_qwen4_hc_up_gemm_args *args,
                                             hipStream_t stream);

/*
 * Fused for decode, with the bits of the separate kernels: rf_qwen4_hc_low of down, the
 * mixer's up product (BF16, hc x n rows of rank, as rf_qwen4_matvec_bf16 computes it) into gate,
 * and rf_qwen4_hc_pre of xn and gate into mixed. hc = 4, n even, rank a multiple of 8 up to
 * RF_QWEN4_HC_RANK_MAX, up to RF_QWEN4_TOKENS_MAX tokens. lo is not written.
 */
struct rf_qwen4_hc_up_args {
    const uint16_t *weights; /* hc x n rows of rank */
    const float *down;       /* rank + n_inject a token */
    const float *xn;         /* hc x n a token */
    float *inject;           /* n_inject a token (if n_inject > 0) */
    float *gate;             /* hc x n a token */
    float *mixed;            /* n a token */
    uint32_t n, hc, rank, n_inject, tokens;
};

[[nodiscard]] hipError_t rf_qwen4_hc_up(const struct rf_qwen4_hc_up_args *args, hipStream_t stream);

/*
 * A recurrent state (a convolution's history, the delta rule's state) kept as a ring of `slots`
 * copies, `stride` floats apart from base, so that a pass can be taken back: the pass starts
 * from slot `from`; the state after its last token goes to slot (from + tokens) % slots and,
 * when tokens < slots, the state after each token t to slot (from + 1 + t) % slots. With one
 * slot (or 0) the state is updated in place.
 */
struct rf_qwen4_ring {
    float *base;
    size_t stride;
    uint32_t slots;
    uint32_t from;
};

/*
 * The DeltaNet's causal convolution of 4 taps and silu ("conv_output_silu"):
 *   out[c] = silu(h[c][0] w[c][0] + h[c][1] w[c][1] + h[c][2] w[c][2] + x[c] w[c][3])
 * (summed in that order); then the history h[c] (3 floats a channel, in the ring) moves on by
 * x[c]. Token t's x is x_token floats on.
 */
[[nodiscard]] hipError_t rf_qwen4_ssm_conv(const float *x, size_t x_token, const float *weight,
                                           struct rf_qwen4_ring history, uint32_t channels,
                                           uint32_t tokens, float *out, hipStream_t stream);

/*
 * The DeltaNet's per-head gates from "beta_alpha" (heads beta values, then heads alpha):
 *   beta[h] = sigmoid(ba[h])                              ("beta_sigmoid")
 *   g[h]    = softplus(ba[heads + h] + dt[h]) * a[h]      ("gate")
 */
[[nodiscard]] hipError_t rf_qwen4_ssm_gates(const float *ba, const float *dt, const float *a,
                                            uint32_t heads, uint32_t tokens, float *beta, float *g,
                                            hipStream_t stream);

/*
 * The gated delta rule (ggml_gated_delta_net), v_heads heads of 128: head h reads q and k
 * head h % k_heads (q, k: k_heads x 128; v: v_heads x 128) and its 128 x 128 state S[i][j]
 * (i over k, j over v; head h's h * 128 * 128 floats into a slot of the ring):
 *   S *= exp(g[h]);  d[j] = (v[j] - sum_i S[i][j] k[i]) * beta[h];  S[i][j] += k[i] d[j];
 *   out[j] = (sum_i S[i][j] q[i]) / sqrt(128)
 * Token t's q and k are qk_token floats on, its v v_token; g and beta v_heads, out v_heads x
 * 128.
 *
 * With ba (a token's 2 x v_heads, as rf_qwen4_ssm_gates takes them, with its dt and a) g and
 * beta are not read: the kernel computes that function's of ba, the same bits.
 */
struct rf_qwen4_delta_args {
    const float *q;
    const float *k;
    size_t qk_token;
    const float *v;
    size_t v_token;
    const float *g;
    const float *beta;
    const float *ba; /* null: g and beta are given */
    const float *dt;
    const float *a;
    uint32_t k_heads;
    uint32_t v_heads;
    uint32_t tokens;
    struct rf_qwen4_ring state;
    float *out;
};

[[nodiscard]] hipError_t rf_qwen4_delta(const struct rf_qwen4_delta_args *args, hipStream_t stream);

/*
 * out[r * n + i] = a[r * n + i] * sigmoid(gate[r * gate_stride + i]), r < rows; token t's a
 * and out rows x n on, its gate gate_token.
 */
[[nodiscard]] hipError_t rf_qwen4_mul_sigmoid(const float *a, const float *gate, size_t gate_stride,
                                              size_t gate_token, uint32_t rows, uint32_t n,
                                              uint32_t tokens, float *out, hipStream_t stream);

/*
 * NEOX rope, in place, on the first dims (even, up to 256) of `heads` heads of head_dim, token
 * t at position pos + t * pos_step: pair i < dims / 2 is (x[i], x[i + dims / 2]), turned by
 * pos * theta_i with theta_i = base^(-2 / dims) multiplied i times (as ggml builds its cache).
 */
[[nodiscard]] hipError_t rf_qwen4_rope(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                                       uint32_t pos, uint32_t pos_step, uint32_t tokens, float base,
                                       hipStream_t stream);

/*
 * What a pass's attention needs of its projections, in one launch, with the bits of the calls
 * it stands for. For token t, at position pos + t:
 *   q = rope(norm(q_full's heads, q_norm))     rf_qwen4_norm, rf_qwen4_rope
 *   k = rope(norm(k, k_norm)), in place        the same
 *   k_cache, v_cache = k, v as f16             rf_qwen4_to_f16
 * q_full: heads rows of dim, q_stride apart, a token's q_token on; q: heads x dim a token; k
 * and v: kv_heads x dim a token, as a cache's row. The norms have one weight (dim) for every
 * head and no post factor. dim at most 256.
 */
struct rf_qwen4_attention_prep_args {
    const float *q_full;
    size_t q_stride;
    size_t q_token;
    const float *q_norm;
    float *q;
    float *k;
    const float *k_norm;
    const float *v;
    uint16_t *k_cache; /* the row of the first token */
    uint16_t *v_cache;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t dim;
    uint32_t rope_dims;
    uint32_t pos;
    uint32_t tokens;
    float eps;
    float rope_base;
};

[[nodiscard]] hipError_t rf_qwen4_attention_prep(const struct rf_qwen4_attention_prep_args *args,
                                                 hipStream_t stream);

/*
 * Attention of queries (heads x head_dim a token) over cached positions: token t sees the
 * first n_kv + t (row p of the caches holds kv_heads x head_dim keys / values, f16 as
 * llama.cpp's cache keeps them; query head h reads kv head h / (heads / kv_heads)):
 *   out = softmax(scale * q . k) v, in f32.
 * With visible (QSA: from rf_qwen4_index_select), token t sees only the positions listed at
 * visible + t * visible_stride: their count, then the positions, ascending. Without, the first
 * n_kv + t.
 *
 * In chunks of RF_QWEN4_ATTENTION_CHUNK of the positions a token sees (a workgroup a chunk and
 * kv head, its softmax kept as it goes), merged in order: as many workgroups for 2048 recent
 * positions as for 2048 spread over 64K (spans of the positions themselves left most
 * workgroups idle and a few with all of QSA's recent picks: 120-185 us a call for 4 MB). A
 * token's chunks depend on its own positions only, so a batch gives each token the bits it
 * gets alone. partial: scratch of rf_qwen4_attention_partial_floats floats. head_dim even, up
 * to 256; heads / kv_heads up to 8.
 *
 * With gate, out is then multiplied by the gates' sigmoid as rf_qwen4_mul_sigmoid multiplies
 * it: head h of token t by gate + t * gate_token + h * gate_stride.
 */
enum {
    RF_QWEN4_ATTENTION_CHUNK = 64 /* positions a workgroup */
};

struct rf_qwen4_attention_args {
    const float *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t n_kv;
    uint32_t tokens;
    float scale;
    const uint32_t *visible; /* may be null */
    size_t visible_stride;
    float *partial;
    float *out;
    const float *gate; /* may be null */
    size_t gate_stride;
    size_t gate_token;
};

/* The most positions a call's token sees: visible_stride - 1 with visible, n_kv + tokens - 1
 * without. */
static inline size_t rf_qwen4_attention_keys(const struct rf_qwen4_attention_args *a)
{
    const size_t seen = a->n_kv + a->tokens - 1U;
    return a->visible != nullptr ? a->visible_stride - 1U : seen;
}

/* The scratch rf_qwen4_attention needs for a call whose tokens see up to `keys` positions
 * (rf_qwen4_attention_keys): a chunk's output and its softmax's max and sum, for each token,
 * head and chunk. */
static inline size_t rf_qwen4_attention_partial_floats(uint32_t heads, uint32_t head_dim,
                                                       uint32_t tokens, size_t keys)
{
    const size_t chunks = (keys + RF_QWEN4_ATTENTION_CHUNK - 1U) / RF_QWEN4_ATTENTION_CHUNK;
    const size_t rows = tokens;
    return rows * heads * chunks * (head_dim + 2U);
}

[[nodiscard]] hipError_t rf_qwen4_attention(const struct rf_qwen4_attention_args *args,
                                            hipStream_t stream);

/*
 * The same for a prefill pass, on the matrix instructions: q and the softmax weights rounded to
 * f16 into the products, the sums f32 (not the bits of rf_qwen4_attention). Token t of the
 * pass is at position pos + t and sees the cached positions up to it (the pass's keys and
 * values already in the caches). With pick, token t >= pick_from sees of the complete blocks
 * only those with pick[t * pick_stride + b] set (rows of the tokens before pick_from unread);
 * the others see every position. head_dim RF_QWEN4_PREFILL_HEAD_DIM, heads
 * RF_QWEN4_PREFILL_GROUP x kv_heads. out: tokens x heads x head_dim.
 */
enum {
    RF_QWEN4_PREFILL_HEAD_DIM = 256,
    RF_QWEN4_PREFILL_GROUP = 8
};

struct rf_qwen4_prefill_attention_args {
    const float *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t pos;
    uint32_t tokens;
    float scale;
    const uint8_t *pick; /* may be null */
    size_t pick_stride;
    uint32_t pick_from;
    float *out;
};

[[nodiscard]] hipError_t
rf_qwen4_attention_prefill(const struct rf_qwen4_prefill_attention_args *args, hipStream_t stream);

/* out[i] = x[i] as f16 bits (round to nearest even), n values. */
[[nodiscard]] hipError_t rf_qwen4_to_f16(const float *x, uint32_t n, uint16_t *out,
                                         hipStream_t stream);

/*
 * QSA's pooled keys before their norm and rope ("indexer_pool_k_new"'s input): for blocks
 * first .. first + n_blocks - 1, the mean of the block's RF_QWEN4_KPOOL raw keys (f16 rows of
 * dim in raw, block b's at rows RF_QWEN4_KPOOL b ..), added in order, times 1 / RF_QWEN4_KPOOL:
 *   out[i * dim + d] = (((r0 + r1) + r2) + r3) * 0.25
 */
[[nodiscard]] hipError_t rf_qwen4_pool_mean(const uint16_t *raw, uint32_t dim, uint32_t first,
                                            uint32_t n_blocks, float *out, hipStream_t stream);

/*
 * QSA's lightning indexer ("indexer_score"): token t (at position pos + t) sees the blocks
 * complete by then, n_vis = (pos + t + 1) / RF_QWEN4_KPOOL, and scores each b < n_vis as
 *   sum over heads h of max(q[t][h] . key[b], 0) * weight
 * q: tokens x heads x dim; keys: f16 rows of dim, 16-byte aligned. Into score[t *
 * score_stride + b]. dim a multiple of 8 up to 128, heads x dim up to 1024.
 */
struct rf_qwen4_index_args {
    const float *q;
    const uint16_t *keys;
    uint32_t heads;
    uint32_t dim;
    uint32_t pos;
    uint32_t tokens;
    float weight;
    float *score;
    size_t score_stride;
};

[[nodiscard]] hipError_t rf_qwen4_index_score(const struct rf_qwen4_index_args *args,
                                              hipStream_t stream);

/*
 * The same for a prefill pass, on the matrix instructions: q rounded to f16 into the products,
 * the dots f32, the heads summed in another order (not rf_qwen4_index_score's bits). heads
 * RF_QWEN4_INDEXER_HEADS, dim RF_QWEN4_PREFILL_INDEX_DIM.
 */
enum {
    RF_QWEN4_PREFILL_INDEX_DIM = 128
};

[[nodiscard]] hipError_t rf_qwen4_index_score_prefill(const struct rf_qwen4_index_args *args,
                                                      hipStream_t stream);

/*
 * QSA's selection ("indexer_top_k"): for token t, of its n_vis = (pos + t + 1) /
 * RF_QWEN4_KPOOL scores (score + t * stride, each finite and not negative), pick[t * stride +
 * b] = 1 for the `top` largest, 0 for the rest. Equal scores at the cut go to the lower b
 * (llama.cpp's CPU top_k leaves the choice to std::partial_sort). All n_vis if n_vis <= top.
 * With visible (may be null), also the positions token t sees, for rf_qwen4_attention: at
 * visible + t * visible_stride their count, then those of the picked blocks and of the
 * incomplete block after them (pos + t is the token's own), ascending. visible_stride at least
 * rf_qwen4_index_visible_stride(top).
 */
[[nodiscard]] hipError_t rf_qwen4_index_select(const float *score, uint32_t pos, uint32_t tokens,
                                               uint32_t top, size_t stride, uint8_t *pick,
                                               uint32_t *visible, size_t visible_stride,
                                               hipStream_t stream);

/* The room a token's list of visible positions takes: its count, top blocks' positions and an
 * incomplete block's. */
static inline size_t rf_qwen4_index_visible_stride(uint32_t top)
{
    const size_t pool = RF_QWEN4_KPOOL;
    return 1U + pool * top + pool - 1U;
}

/*
 * The router: softmax of the n_expert logits ("ffn_moe_probs"), the n_used largest
 * ("ffn_moe_topk", the first of equals first), their probabilities over their sum
 * ("ffn_moe_weights_norm", the sum clamped to at least 2^-14). n_expert up to 256.
 */
[[nodiscard]] hipError_t rf_qwen4_route(const float *logits, uint32_t n_expert, uint32_t n_used,
                                        uint32_t tokens, float *probs, int32_t *ids, float *weights,
                                        hipStream_t stream);

/* out[i] = silu(gate[i]) * up[i] ("ffn_moe_swiglu"), n values. */
[[nodiscard]] hipError_t rf_qwen4_swiglu(const float *gate, const float *up, uint32_t n, float *out,
                                         hipStream_t stream);

/*
 * Fused for decode, with the bits of the separate kernels: the router's logits (rows of k,
 * F32) and the shared expert's gate logit (one row of k) as rf_qwen4_matvec_f32 computes each.
 */
[[nodiscard]] hipError_t rf_qwen4_router(const float *router, uint32_t rows,
                                         const float *shared_router, uint32_t k, const float *x,
                                         uint32_t tokens, float *logits, float *shared_logit,
                                         hipStream_t stream);

/* The same with both as BF16: for the same values, rf_qwen4_router's bits from half the bytes. */
[[nodiscard]] hipError_t rf_qwen4_router_bf16(const uint16_t *router, uint32_t rows,
                                              const uint16_t *shared_router, uint32_t k,
                                              const float *x, uint32_t tokens, float *logits,
                                              float *shared_logit, hipStream_t stream);

/*
 * The same for a prefill pass: a tiled F32 product (the sums in another order: not
 * rf_qwen4_router's bits), any number of tokens. k a multiple of 16; router, shared_router
 * and x 16-byte aligned.
 */
[[nodiscard]] hipError_t rf_qwen4_router_prefill(const float *router, uint32_t rows,
                                                 const float *shared_router, uint32_t k,
                                                 const float *x, uint32_t tokens, float *logits,
                                                 float *shared_logit, hipStream_t stream);

/*
 * The experts' down products and the shared expert's, in one launch: pick i (of n_ids) is
 * expert ids[i]'s rows of k times x + i * k, into y + i * rows; token t (of tokens), shared's
 * rows times shared_x + t * k, into shared_y + t * rows. Each as rf_moe_matvec_q4_k or
 * rf_qwen4_moe_matvec_q6_k computes it (the shared expert as an expert of stride 0).
 */
struct rf_qwen4_down_args {
    const uint8_t *weights;
    size_t expert_stride;
    const int32_t *ids;
    uint32_t n_ids;
    const float *x;
    const uint8_t *shared;
    const float *shared_x;
    uint32_t tokens, rows, k;
    float *y, *shared_y;
};

[[nodiscard]] hipError_t rf_qwen4_down_q4_k(const struct rf_qwen4_down_args *args,
                                            hipStream_t stream);
[[nodiscard]] hipError_t rf_qwen4_down_q6_k(const struct rf_qwen4_down_args *args,
                                            hipStream_t stream);

/*
 * Fused, with the bits of the separate kernels: rf_moe_weighted_sum of the n_used picks
 * (n values each) by their weights, then rf_qwen4_ffn_out with shared and shared_gate.
 */
[[nodiscard]] hipError_t rf_qwen4_moe_out(const float *picks, const float *weights, uint32_t n_used,
                                          const float *shared, const float *shared_gate, uint32_t n,
                                          uint32_t tokens, float *out, hipStream_t stream);

/* "ffn_out": out[i] = moe[i] + shared[i] * sigmoid(*shared_gate), n values a token. */
[[nodiscard]] hipError_t rf_qwen4_ffn_out(const float *moe, const float *shared,
                                          const float *shared_gate, uint32_t n, uint32_t tokens,
                                          float *out, hipStream_t stream);

/*
 * The PLE gate and gated value for each of hc streams of n: with key and query normed per
 * stream (hc x n each),
 *   s     = (sum_i key[s][i] * query[s][i]) / sqrt(n)
 *   gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))            ("ple_gate")
 *   gated[s * n + i] = value[i] * gate                         ("ple_gated_value")
 */
[[nodiscard]] hipError_t rf_qwen4_ple_gate(const float *key, const float *query, const float *value,
                                           uint32_t n, uint32_t hc, uint32_t tokens, float *gate,
                                           float *gated, hipStream_t stream);

/*
 * The PLE convolution and the residual update: per channel c (of `channels`), with the
 * history h[c] of RF_QWEN4_PLE_HIST earlier inputs (oldest first) and x[c] after them, the
 * taps 3 apart:
 *   conv  = silu(sum_k w[c][k] * window[3 k])     window = (h[c][0..8], x[c])  ("ple_conv_out")
 *   res[c] += gated[c] + conv
 * w is BF16 (4 a channel); with round_inputs the window is rounded to bf16 first (llama.cpp
 * multiplies it by the BF16 weights). Then the history (in the ring) moves on by x[c].
 */
struct rf_qwen4_ple_conv_args {
    const float *x;
    const uint16_t *weight;
    struct rf_qwen4_ring history;
    const float *gated;
    uint32_t channels;
    uint32_t tokens;
    bool round_inputs;
    float *conv;
    float *res;
};

[[nodiscard]] hipError_t rf_qwen4_ple_conv(const struct rf_qwen4_ple_conv_args *args,
                                           hipStream_t stream);

/*
 * The drafter's pick: the largest of n logits (the first of equals; NaNs passed over) into
 * *pick and its softmax probability, 1 / sum_i exp(l_i - l_max), into *p (-1 and 0 when every
 * logit is NaN or n is 0). Two launches: workgroups that each take a stretch of the logits
 * and leave their part in scratch (RF_QWEN4_TOP_PROB_SCRATCH floats), and one that merges them.
 */
enum {
    RF_QWEN4_TOP_PROB_SCRATCH = 3 * 64
};

[[nodiscard]] hipError_t rf_qwen4_top_prob(const float *logits, uint32_t n, float *scratch,
                                           int32_t *pick, float *p, hipStream_t stream);

/*
 * The k largest of each row's n logits, the largest first (of equals the lower index first;
 * NaNs passed over): row r's indices into ids + r * k and the logits themselves into
 * values + r * k, -1 and -inf where the row has fewer than k numbers. Rows are row_stride
 * apart. k up to RF_QWEN4_TOP_K_MAX, n up to RF_QWEN4_TOP_K_MAX_N. Two launches: workgroups that
 * each take a stretch of a row and leave its k largest in scratch (RF_QWEN4_TOP_K_SCRATCH
 * floats a row), and one a row that merges them.
 */
enum {
    RF_QWEN4_TOP_K_MAX = 16,
    RF_QWEN4_TOP_K_STRETCH = 4096,
    RF_QWEN4_TOP_K_PARTS = 64,
    RF_QWEN4_TOP_K_MAX_N = RF_QWEN4_TOP_K_PARTS * RF_QWEN4_TOP_K_STRETCH,
    RF_QWEN4_TOP_K_SCRATCH = 2 * RF_QWEN4_TOP_K_PARTS * RF_QWEN4_TOP_K_MAX
};

[[nodiscard]] hipError_t rf_qwen4_top_k(const float *logits, uint32_t n, uint32_t rows,
                                        size_t row_stride, uint32_t k, float *scratch, int32_t *ids,
                                        float *values, hipStream_t stream);

/*
 * The DFlash2 drafter's convolution over a block's positions (llama.cpp's build_dflash2_conv),
 * of 2 taps: for position t of the block and channel c, of group g = c / group,
 *   out[t][c] = (coef[t][side][0][g] + base[side][0][c]) * x[t][c]
 *             + (coef[t][side][1][g] + base[side][1][c]) * x[t - 1][c]      (the last for t > 0)
 * x and out: channels a position. coef: 2 sides x 2 taps x (channels / group) a position. base:
 * 2 sides x 2 taps x channels. out must not be x.
 */
struct rf_qwen4_dflash_conv_args {
    const float *x;
    const float *coef;
    const float *base;
    float *out;
    uint32_t channels;
    uint32_t group; /* channels a group: divides channels */
    uint32_t tokens;
    uint32_t side; /* 0 or 1 */
};

[[nodiscard]] hipError_t rf_qwen4_dflash_conv(const struct rf_qwen4_dflash_conv_args *args,
                                              hipStream_t stream);

/*
 * What the queries of a causal attention with a window see, as rf_qwen4_attention's visible:
 * query t, at position pos + t, sees the positions up to its own, the last `window` of them.
 * At visible + t * stride: their count, then the positions, ascending. stride > window > 0.
 */
[[nodiscard]] hipError_t rf_qwen4_window_visible(uint32_t pos, uint32_t window, uint32_t tokens,
                                                 uint32_t *visible, size_t stride,
                                                 hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

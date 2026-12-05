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
    RF_QWEN4_NORM_MAX_N = 3072,
    RF_QWEN4_ROUTE_MAX_USED = 16, /* experts a token, at most */
    RF_QWEN4_PLE_TAPS = 4,        /* the PLE convolution's taps, */
    RF_QWEN4_PLE_HIST = 9         /* and the inputs it keeps (taps - 1, 3 apart) */
};

/*
 * RMS norm of `rows` rows of n floats (ggml_rms_norm, then ggml_mul by the weight, then
 * ggml_scale by post if it is not 1): row r is x + r * x_stride, its weight weight + r *
 * w_stride (w_stride 0: one weight for all rows; weight null: none), its output y + r *
 * y_stride.
 *   y = ((x * (1 / sqrt(mean(x^2) + eps))) * weight) * post
 * The squares are summed as exactly as ggml's double sum. n up to RF_QWEN4_NORM_MAX_N.
 */
[[nodiscard]] hipError_t rf_qwen4_norm(const float *x, size_t x_stride, const float *weight,
                                       size_t w_stride, uint32_t rows, uint32_t n, float eps,
                                       float post, float *y, size_t y_stride, hipStream_t stream);

/* y = W x for a BF16 W of `rows` rows of k (k a multiple of 8, W 16-byte aligned). */
[[nodiscard]] hipError_t rf_qwen4_matvec_bf16(const uint16_t *weights, uint32_t rows, uint32_t k,
                                              const float *x, float *y, hipStream_t stream);

/*
 * Expert products for Q6_K weights, as rf_moe_matvec_q4_k (rf_kernels.h): expert ids[s]'s
 * rows of k (a multiple of 256) times x + s * x_stride, into y + s * rows.
 */
[[nodiscard]] hipError_t rf_qwen4_moe_matvec_q6_k(const uint8_t *weights, size_t expert_stride,
                                                  uint32_t rows, uint32_t k, const int32_t *ids,
                                                  uint32_t n_ids, const float *x, size_t x_stride,
                                                  float *y, hipStream_t stream);

/* out = x rounded to bf16, as llama.cpp rounds the input of a BF16 product. */
[[nodiscard]] hipError_t rf_qwen4_round_bf16(const float *x, uint32_t n, float *out,
                                             hipStream_t stream);

/*
 * The hyper-connection mixer's low rank: from the down product's rank + n_inject values,
 *   lo[i]     = silu(down[i] * 1/hc)           i < rank  ("hc_gate"'s input)
 *   inject[s] = down[rank + s] * 1/hc          s < n_inject ("hc_inject"; may be 0)
 */
[[nodiscard]] hipError_t rf_qwen4_hc_low(const float *down, uint32_t rank, uint32_t n_inject,
                                         uint32_t hc, float *lo, float *inject, hipStream_t stream);

/* "hc_mixed": out[i] = (1/hc) * sum over s < hc of xn[s * n + i] * sigmoid(gate[s * n + i]). */
[[nodiscard]] hipError_t rf_qwen4_hc_pre(const float *xn, const float *gate, uint32_t n,
                                         uint32_t hc, float *out, hipStream_t stream);

/* "hc_combine": res[s * n + i] = block[i] * (2 * sigmoid(inject[s])) + res[s * n + i]. */
[[nodiscard]] hipError_t rf_qwen4_hc_post(const float *block, const float *inject, uint32_t n,
                                          uint32_t hc, float *res, hipStream_t stream);

/*
 * The DeltaNet's causal convolution of 4 taps and silu ("conv_output_silu"), for one token:
 *   out[c] = silu(h[c][0] w[c][0] + h[c][1] w[c][1] + h[c][2] w[c][2] + x[c] w[c][3])
 * (summed in that order); then the history h[c] (3 floats a channel) moves on by x[c].
 */
[[nodiscard]] hipError_t rf_qwen4_ssm_conv(const float *x, const float *weight, float *history,
                                           uint32_t channels, float *out, hipStream_t stream);

/*
 * The DeltaNet's per-head gates from "beta_alpha" (heads beta values, then heads alpha):
 *   beta[h] = sigmoid(ba[h])                              ("beta_sigmoid")
 *   g[h]    = softplus(ba[heads + h] + dt[h]) * a[h]      ("gate")
 */
[[nodiscard]] hipError_t rf_qwen4_ssm_gates(const float *ba, const float *dt, const float *a,
                                            uint32_t heads, float *beta, float *g,
                                            hipStream_t stream);

/*
 * The gated delta rule for one token (ggml_gated_delta_net), v_heads heads of 128: head h
 * reads q and k head h % k_heads (q, k: k_heads x 128; v: v_heads x 128) and its 128 x 128
 * state S[i][j] (i over k, j over v; head h's at state + h * 128 * 128):
 *   S *= exp(g[h]);  d[j] = (v[j] - sum_i S[i][j] k[i]) * beta[h];  S[i][j] += k[i] d[j];
 *   out[j] = (sum_i S[i][j] q[i]) / sqrt(128)
 */
[[nodiscard]] hipError_t rf_qwen4_delta(const float *q, const float *k, const float *v,
                                        const float *g, const float *beta, uint32_t k_heads,
                                        uint32_t v_heads, float *state, float *out,
                                        hipStream_t stream);

/* out[r * n + i] = a[r * n + i] * sigmoid(gate[r * gate_stride + i]), r < rows. */
[[nodiscard]] hipError_t rf_qwen4_mul_sigmoid(const float *a, const float *gate, size_t gate_stride,
                                              uint32_t rows, uint32_t n, float *out,
                                              hipStream_t stream);

/*
 * NEOX rope, in place, on the first dims (even, up to 256) of `heads` heads of head_dim at
 * position pos: pair i < dims / 2 is (x[i], x[i + dims / 2]), turned by pos * theta_i with
 * theta_i = base^(-2 / dims) multiplied i times (as ggml builds its cache).
 */
[[nodiscard]] hipError_t rf_qwen4_rope(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                                       uint32_t pos, float base, hipStream_t stream);

/*
 * Dense attention of one query (heads x head_dim) over n_kv cached positions (row p of the
 * caches holds kv_heads x head_dim keys / values, f16 as llama.cpp's cache keeps them; query
 * head h reads kv head h / (heads / kv_heads)): out = softmax(scale * q . k) v, in f32. scores:
 * heads x n_kv floats of scratch. head_dim up to 256.
 */
[[nodiscard]] hipError_t rf_qwen4_attention(const float *q, const uint16_t *k_cache,
                                            const uint16_t *v_cache, uint32_t heads,
                                            uint32_t kv_heads, uint32_t head_dim, uint32_t n_kv,
                                            float scale, float *scores, float *out,
                                            hipStream_t stream);

/*
 * The router: softmax of the n_expert logits ("ffn_moe_probs"), the n_used largest
 * ("ffn_moe_topk", the first of equals first), their probabilities over their sum
 * ("ffn_moe_weights_norm", the sum clamped to at least 2^-14). n_expert up to 256.
 */
[[nodiscard]] hipError_t rf_qwen4_route(const float *logits, uint32_t n_expert, uint32_t n_used,
                                        float *probs, int32_t *ids, float *weights,
                                        hipStream_t stream);

/* out[i] = silu(gate[i]) * up[i] ("ffn_moe_swiglu"), n values. */
[[nodiscard]] hipError_t rf_qwen4_swiglu(const float *gate, const float *up, uint32_t n, float *out,
                                         hipStream_t stream);

/* "ffn_out": out[i] = moe[i] + shared[i] * sigmoid(*shared_gate). */
[[nodiscard]] hipError_t rf_qwen4_ffn_out(const float *moe, const float *shared,
                                          const float *shared_gate, uint32_t n, float *out,
                                          hipStream_t stream);

/*
 * The PLE gate and gated value for each of hc streams of n: with key and query normed per
 * stream (hc x n each),
 *   s     = (sum_i key[s][i] * query[s][i]) / sqrt(n)
 *   gate  = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))            ("ple_gate")
 *   gated[s * n + i] = value[i] * gate                         ("ple_gated_value")
 */
[[nodiscard]] hipError_t rf_qwen4_ple_gate(const float *key, const float *query, const float *value,
                                           uint32_t n, uint32_t hc, float *gate, float *gated,
                                           hipStream_t stream);

/*
 * The PLE convolution and the residual update, for one token: per channel c (of `channels`),
 * with the history h[c] of RF_QWEN4_PLE_HIST earlier inputs (oldest first) and x[c] after
 * them, the taps 3 apart:
 *   conv  = silu(sum_k w[c][k] * window[3 k])     window = (h[c][0..8], x[c])  ("ple_conv_out")
 *   res[c] += gated[c] + conv
 * w is BF16 (4 a channel); with round_inputs the window is rounded to bf16 first (llama.cpp
 * multiplies it by the BF16 weights). Then the history moves on by x[c].
 */
[[nodiscard]] hipError_t rf_qwen4_ple_conv(const float *x, const uint16_t *weight, float *history,
                                           const float *gated, uint32_t channels, bool round_inputs,
                                           float *conv, float *res, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

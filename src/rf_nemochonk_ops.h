#ifndef RF_NEMOCHONK_OPS_H
#define RF_NEMOCHONK_OPS_H

/*
 * Launchers for the GPU kernels of the NemoChonk forward pass (rf_nemochonk_forward.c) that the
 * shared ones (rf_ops.h, rf_kernels.h) do not cover, for one token. Every pointer is a device
 * pointer; every function only enqueues work on `stream` and returns the launch's error
 * (hipErrorInvalidValue, launching nothing, for arguments outside the limits given).
 *
 * Where llama.cpp's CPU backend rounds in a particular order, these round in the same order,
 * so that its golden dumps can be matched closely; sums may be added in another order. Names
 * in quotes are the llama.cpp graph's (src/models/nemochonk.cpp).
 */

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
    RF_NEMOCHONK_ROUTE_EXPERTS_MAX = 1024,
    RF_NEMOCHONK_ROUTE_USED_MAX = 16,
};

/*
 * The wide residual's read: out[i] = sum_s weights[s] * streams[3 i + s], the 3 streams of
 * value i side by side (llama.cpp's layout). In float, the second and third products fused
 * into the sum (fmaf), as ggml_vec_dot_f32's x86 build adds a row shorter than its vectors:
 * so it matched llama.cpp's "attn_norm" bit for bit, where a double sum of the rounded
 * products left 1-ulp differences that its Q8_0 inputs turned into 6e-4 by the block's end.
 */
[[nodiscard]] hipError_t rf_nemochonk_hc_read(const float *streams, const float *weights,
                                              uint32_t n, float *out, hipStream_t stream);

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
 * GDP's short convolution of one token ("SSM_CONV", then "SILU"): per channel c,
 *   out[c] = silu(sum_j weight[4 c + j] * w_j),  w = (history[3 c .. 3 c + 2], x[c])
 * the taps added in order. Then history[3 c ..] = w_1 .. w_3.
 */
[[nodiscard]] hipError_t rf_nemochonk_conv(const float *x, const float *weight, float *history,
                                           uint32_t channels, float *out, hipStream_t stream);

/*
 * GDP's delta rule for one token, `heads` heads. mixed is the convolution's output, laid out
 * as llama.cpp views it (D = RF_NEMOCHONK_DELTA_DIM, V = RF_NEMOCHONK_DELTA_VALUE, H = heads):
 *   q of head h     mixed[h D ..]
 *   k of step s     mixed[H D + s H D + h D ..]
 *   v of step s     mixed[4 H D + s H V + h V ..]
 * alpha (H) and beta (3 H, step s's at s H + h) are the raw projections. q and the k are each
 * L2-normalized (ggml_rms_norm with eps 1e-6 / D, times 1 / sqrt(D)); beta = sigmoid(beta);
 * the decay g = softplus(alpha + dt_bias) * a. Three updates of the state S (D rows by V
 * columns, row-major, a head after another), the decay on the first only:
 *   S *= exp(g) (step 0);  d_j = (v_j - sum_i S_ij k_i) beta;  S_ij += k_i d_j
 * Then out[h V + j] = sum_i S_ij q_i / sqrt(D).
 */
[[nodiscard]] hipError_t rf_nemochonk_delta(const float *mixed, const float *alpha,
                                            const float *beta, const float *dt_bias, const float *a,
                                            uint32_t heads, float *state, float *out,
                                            hipStream_t stream);

/*
 * GDP's gated norm, in place: per head h of dim values (dim at most 256),
 *   y = x * silu(gate);  x = rms_norm(y, eps) * weight      (weight: heads x dim)
 */
[[nodiscard]] hipError_t rf_nemochonk_gate_norm(float *x, const float *gate, const float *weight,
                                                uint32_t heads, uint32_t dim, float eps,
                                                hipStream_t stream);

/*
 * Attention with one KV head over `positions` cached positions (1 or more), each query head
 * its own softmax: out[h dim + d] = sum_p softmax_p(scale q_h . k_p) v_p[d], in f32. k and v
 * hold dim f16 values a position, as llama.cpp's cache keeps them; q stays f32, as in its
 * CPU flash attention (rounding it to f16 put kqv_out 1.6e-4 off its dump, where f32 is
 * 2.7e-5). dim at most 256. scores is scratch of heads x positions floats.
 */
[[nodiscard]] hipError_t rf_nemochonk_attention(const float *q, const uint16_t *k,
                                                const uint16_t *v, uint32_t positions,
                                                uint32_t heads, uint32_t dim, float scale,
                                                float *scores, float *out, hipStream_t stream);

/*
 * The router's choice ("ffn_moe_probs", "ffn_moe_topk"): probs = sigmoid(logits); the `used`
 * largest of probs + bias (or of logits + bias, bias_on_logits) into ids, largest first, the
 * lower index first among equals. experts at most 1024, used at most 16.
 */
[[nodiscard]] hipError_t rf_nemochonk_route(const float *logits, const float *bias,
                                            uint32_t experts, uint32_t used, bool bias_on_logits,
                                            float *probs, int32_t *ids, hipStream_t stream);

/*
 * The chosen experts' weights ("ffn_moe_weights_scaled"): w_i = probs[ids[i]] / max(sum,
 * 2^-14) * scale, the sum of the used weights added in double. used at most 16.
 */
[[nodiscard]] hipError_t rf_nemochonk_route_weights(const float *probs, const int32_t *ids,
                                                    uint32_t used, float scale, float *weights,
                                                    hipStream_t stream);

/* The FFNs' activation, in place: x = relu(limit * tanh(x * (1 / limit)))^2. */
[[nodiscard]] hipError_t rf_nemochonk_relu2(float *x, uint32_t n, float limit, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

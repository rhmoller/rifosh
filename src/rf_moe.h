#ifndef RF_MOE_H
#define RF_MOE_H

/*
 * CPU references for the mixture-of-experts block around the expert matmuls, as llama.cpp
 * builds it for Inkling 2 (build_moe_ffn in src/llama-graph.cpp, LLM_FFN_SITU), checked
 * against a golden dump by tests/model/test_golden_moe.c.
 *
 * For one token with n selected experts e_0 .. e_{n-1} and router weights w_i (already scaled
 * by expert_weights_scale):
 *
 *   gate_up_i = W_gate_up[e_i] x               2k values: gate is the first k, up the next k
 *   s_i       = situ(gate_i, up_i)             k values
 *   d_i       = W_down[e_i] s_i                rows values
 *   out       = d_0 w_0 + d_1 w_1 + ... + d_{n-1} w_{n-1}, summed left to right
 *
 * llama.cpp rounds each d_i w_i to float and adds the products in order; rifosh's GPU kernels
 * do the same (rf_kernels.h). The two kernels are gate_up + SITU and down + weighted sum.
 */

#include "rf_quant.h"

#include <stddef.h>
#include <stdint.h>

/*
 * SITU, in llama.cpp's float operations and order:
 *   act = tanh(gate * (1/beta)) * beta * sigmoid(gate)
 *   up' = tanh(up * (1/linear_beta)) * linear_beta, or up itself if linear_beta <= 0
 *   situ = act * up'
 * where 1/beta is rounded to float first and sigmoid(g) = 1 / (1 + exp(-g)).
 */
[[nodiscard]] float rf_situ(float gate, float up, float beta, float linear_beta);

/*
 * Reference down projection with the router-weighted sum, the CPU twin of
 * rf_moe_matvec_sum_* (rf_kernels.h):
 *
 *   out[r] = sum_i expert_weights[i] * sum_c W[ids[i]][r][c] * x[i * k + c]
 *
 * W of `type`, expert e at weights + e * expert_stride bytes, `rows` rows of k. Products and
 * the weighted sum accumulate in double.
 *
 * If magnitude is not null, magnitude[r] receives sum_i |w_i| sum_c |W_i[r][c] x_i[c]|, the
 * scale against which a float implementation's rounding error should be judged.
 *
 * Returns false, writing nothing, for a type rf_matvec_ref refuses, a k that is not whole
 * blocks, or an allocation failure.
 */
[[nodiscard]] bool rf_moe_matvec_sum_ref(enum rf_qtype type, const uint8_t *weights,
                                         size_t expert_stride, size_t rows, size_t k,
                                         const int32_t *ids, const float *expert_weights,
                                         size_t n_ids, const float *x, float *out,
                                         double *magnitude);

#endif

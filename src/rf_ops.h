#ifndef RF_OPS_H
#define RF_OPS_H

/*
 * Launchers for the GPU kernels that are no one model's: norms, dense products, sums and the
 * argmax, which Inkling's and Qwen4's forward passes and the drafter all launch. A model's
 * own are in rf_inkling_ops.h, rf_qwen4_ops.h and rf_inkling_draft_ops.h; the products over
 * quantized expert weights in rf_kernels.h. Every pointer is a device pointer; every function
 * only enqueues work on `stream` and returns the launch's error.
 *
 * Batches: where a launcher takes a token count (up to RF_BATCH_MAX; 0 means 1), each token
 * gets exactly the arithmetic it would get alone, so a batch gives the same bits as its tokens
 * one at a time. Token t's values follow token t - 1's, unless a stride says otherwise.
 *
 * Where llama.cpp's CPU backend rounds in a particular order, these kernels round in the same
 * order (named in each comment), so that the golden dump can be matched closely. Sums may be
 * added in another order.
 */

#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_NORM_MAX_N = 3072,
    RF_BATCH_MAX = 8,       /* tokens per batched launch */
    RF_TOKENS_MAX = 1 << 15 /* tokens of the launchers that take more (say so) */
};

/*
 * RMS norm of `rows` rows of n floats (ggml_rms_norm, then ggml_mul by weight):
 *   y = (x * (1 / sqrt(mean(x^2) + eps))) * weight
 * The squares are summed as exactly as ggml's double sum (the mean rounds to the same float).
 * weight may be null (no multiply). y may be x. Up to RF_NORM_MAX_N keeps a row in registers;
 * wider rows (e.g. hidden 6656) run a streaming two-pass kernel with the same precision.
 */
[[nodiscard]] hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                     float eps, float *y, hipStream_t stream);

/* Dense y = W x for an F32 W of `rows` rows of k (k a multiple of 4, W and x 16-byte aligned). */
[[nodiscard]] hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k,
                                       const float *x, float *y, hipStream_t stream);

/*
 * Multi-token F32 matvec: y[t * y_stride + r] = row r of F32 W (rows x k) dot token t's x,
 * for tokens 1 to RF_BATCH_MAX. k a multiple of 4; W and each x row 16-byte aligned. Reads W
 * once across all tokens in the batch and gives each token the exact bits of rf_matvec_f32.
 */
[[nodiscard]] hipError_t rf_matvec_f32_tokens(const float *weights, uint32_t rows, uint32_t k,
                                              const float *x, size_t x_stride, float *y,
                                              size_t y_stride, uint32_t tokens, hipStream_t stream);

/*
 * Multi-token BF16 matvec: same layout and accumulation order as rf_matvec_f32_tokens, reading
 * BF16 weights (8-byte aligned, k a multiple of 4) at half the bandwidth. For F32 tensors whose
 * values are exact BF16, produces bit-identical output to rf_matvec_f32_tokens.
 */
[[nodiscard]] hipError_t rf_matvec_bf16_tokens(const uint16_t *weights, uint32_t rows, uint32_t k,
                                               const float *x, size_t x_stride, float *y,
                                               size_t y_stride, uint32_t tokens,
                                               hipStream_t stream);

/*
 * The input as llama.cpp's CPU backend rounds it for weights of `weight_type`
 * (rf_ggml_round_input, rf_quant.h): Q8_K per 256 for Q4_K and Q6_K, Q8_0 per 32 for Q8_0
 * and Q5_0, each value to bf16 for BF16. k a multiple of the block (BF16: any).
 * hipErrorInvalidValue for other types.
 */
[[nodiscard]] hipError_t rf_round_input(enum rf_qtype weight_type, const float *x, uint32_t k,
                                        float *out, hipStream_t stream);

/* out[i] = silu(gate[i]) * up[i], silu(g) = g / (1 + exp(-g)): n floats (several tokens' rows
 * end to end). out may be gate. */
[[nodiscard]] hipError_t rf_silu_mul(const float *gate, const float *up, uint32_t n, float *out,
                                     hipStream_t stream);

/* out = a * sigmoid(gate), sigmoid(g) = 1 / (1 + exp(-g)). out may be a. */
[[nodiscard]] hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                        hipStream_t stream);

/* out = a + b. out may be a or b. */
[[nodiscard]] hipError_t rf_add(const float *a, const float *b, uint32_t n, float *out,
                                hipStream_t stream);

/* Q6_K matvec for `tokens` inputs (token t's x at x + t * x_stride, y at y + t * y_stride). */
[[nodiscard]] hipError_t rf_matvec_q6_k_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                               const float *x, size_t x_stride, float *y,
                                               size_t y_stride, uint32_t tokens,
                                               hipStream_t stream);

/*
 * y[t * y_stride + r] = row r of the Q8_0 matrix (rows x k, k a multiple of 32) dot token t's
 * x, for tokens 1 to RF_BATCH_MAX. x and x_stride must keep each row 16-byte aligned.
 */
[[nodiscard]] hipError_t rf_matvec_q8_0_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                               const float *x, size_t x_stride, float *y,
                                               size_t y_stride, uint32_t tokens,
                                               hipStream_t stream);

enum {
    RF_MATVEC_SEGMENTS_MAX = 8
};

/*
 * A drafter's pick: the largest of n logits (the first of equals; NaNs passed over) into
 * *pick and its softmax probability, 1 / sum_i exp(l_i - l_max), into *p (-1 and 0 when every
 * logit is NaN or n is 0). Two launches: workgroups that each take a stretch of the logits
 * and leave their part in scratch (RF_TOP_PROB_SCRATCH floats), and one that merges them.
 */
enum {
    RF_TOP_PROB_SCRATCH = 3 * 64
};

[[nodiscard]] hipError_t rf_top_prob(const float *logits, uint32_t n, float *scratch, int32_t *pick,
                                     float *p, hipStream_t stream);

/*
 * A recurrent state (a convolution's history, the delta rule's state) kept as a ring of `slots`
 * copies, `stride` floats apart from base, so that a pass can be taken back: the pass starts
 * from slot `from`; the state after its last token goes to slot (from + tokens) % slots and,
 * when tokens < slots, the state after each token t to slot (from + 1 + t) % slots. With one
 * slot (or 0) the state is updated in place.
 */
struct rf_ring {
    float *base;
    size_t stride;
    uint32_t slots;
    uint32_t from;
};

/* A matrix of rf_matvec_q8_0_segments: its rows, and where token t's outputs go (y + t *
 * y_stride). */
struct rf_matvec_segment {
    const uint8_t *weights;
    uint32_t rows;
    float *y;
    size_t y_stride;
};

/*
 * rf_matvec_q8_0_tokens for 1 to RF_MATVEC_SEGMENTS_MAX matrices of the same k on the same
 * inputs, in one launch: each row with the bits it gets there. For the small products of one
 * input that a launch each would leave waiting on the launches.
 */
[[nodiscard]] hipError_t rf_matvec_q8_0_segments(const struct rf_matvec_segment *segments,
                                                 uint32_t count, uint32_t k, const float *x,
                                                 size_t x_stride, uint32_t tokens,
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

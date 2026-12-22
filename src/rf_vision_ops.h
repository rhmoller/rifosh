#ifndef RF_VISION_OPS_H
#define RF_VISION_OPS_H

/*
 * Launchers for the shared vision encoder GPU kernels (src/kernels/vision_attention.hip and
 * src/kernels/vision_ops.hip): non-causal WMMA flash attention, padded patch im2col, RMSNorm
 * and LayerNorm with optional f16 output, tanh/erf GELU, SwiGLU, layer scale and 2D RoPE.
 * Every pointer is a device pointer; every function only enqueues work on `stream` and returns
 * the launch's error.
 */

#include <hip/hip_runtime_api.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Non-causal multi-head self-attention on the 16x16x16 f16 matrix instructions (WMMA, f32
 * accumulation): every query token attends to every key token (0 .. tokens - 1).
 *
 * q16, k16, v16  tokens x heads x dim f16 values (row-major), 16-byte aligned.
 * tokens         > 0; heads > 0.
 * dim            head dimension: 64, 80 (for 72 padded to 80), 96, or 128.
 * scale          logit scale (typically 1 / sqrt(d_head)).
 * out            optional f32 output (tokens x heads x dim).
 * out16          optional f16 output (tokens x heads x dim). At least one of out, out16 must
 *                be non-null.
 */
struct rf_vision_attention_args {
    const uint16_t *q16;
    const uint16_t *k16;
    const uint16_t *v16;
    uint32_t tokens;
    uint32_t heads;
    uint32_t dim;
    float scale;
    float *out;
    uint16_t *out16;
};

[[nodiscard]] hipError_t rf_vision_attention(const struct rf_vision_attention_args *args,
                                             hipStream_t stream);

/*
 * Converts a planar CHW f32 image (3 x height x width) into n_patches = (height / patch) *
 * (width / patch) f16 rows of k_padded values for patch embedding via rf_gemm_bf16. Patch
 * (py, px) holds chw[((c * height) + py * patch + dy) * width + px * patch + dx] at column
 * (c * patch + dy) * patch + dx for c < 3, dy, dx < patch, zero-padded up to k_padded.
 * width and height must be positive multiples of patch; k_padded >= 3 * patch * patch and a
 * multiple of 4; out16 8-byte aligned.
 */
[[nodiscard]] hipError_t rf_vision_im2col_f16(const float *chw, uint32_t width, uint32_t height,
                                              uint32_t patch, uint32_t k_padded, uint16_t *out16,
                                              hipStream_t stream);

/*
 * Same as rf_vision_im2col_f16, but emits patch rows in 2x2 spatial-block order (matching
 * qwen3vl's temporal-merge + spatial-merge layout): row ((ty * (nx / 2) + tx) * 2 + dy) * 2 + dx
 * holds patch (py = ty * 2 + dy, px = tx * 2 + dx). width and height must be positive multiples
 * of 2 * patch.
 */
[[nodiscard]] hipError_t rf_vision_im2col_2x2_f16(const float *chw, uint32_t width, uint32_t height,
                                                  uint32_t patch, uint32_t k_padded,
                                                  uint16_t *out16, hipStream_t stream);

/*
 * Spatial 2x2 merge of an (ny * nx) x dim f32 grid into ((ny / 2) * (nx / 2)) x (4 * dim) f16
 * rows. nx and ny must be positive even integers; dim > 0.
 * - channel_first = true (Pixtral F.unfold): column (c * 2 + dy) * 2 + dx
 * - channel_first = false (Inkling / Qwen4): column (dy * 2 + dx) * dim + c
 */
[[nodiscard]] hipError_t rf_vision_merge_2x2_f16(const float *x, uint32_t nx, uint32_t ny,
                                                 uint32_t dim, bool channel_first, uint16_t *out16,
                                                 hipStream_t stream);

/*
 * RMSNorm of `rows` rows of `n` floats with optional weight and optional f16 output:
 *   r[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]
 * weight may be null; at least one of y (f32) and y16 (f16) must be non-null; y may be x.
 * Sums squares with pair_sum (double-equivalent precision); handles any n > 0.
 */
[[nodiscard]] hipError_t rf_vision_rms_norm(const float *x, const float *weight, uint32_t rows,
                                            uint32_t n, float eps, float *y, uint16_t *y16,
                                            hipStream_t stream);

/*
 * LayerNorm of `rows` rows of `n` floats with optional weight, optional bias and optional f16
 * output:
 *   r[i] = ((x[i] - mean(x)) / sqrt(var(x) + eps)) * weight[i] + bias[i]
 * weight and bias may be null; at least one of y (f32) and y16 (f16) must be non-null; y may
 * be x. Uses two-pass pair_sum for mean and variance; handles any n > 0.
 */
[[nodiscard]] hipError_t rf_layer_norm(const float *x, const float *weight, const float *bias,
                                       uint32_t rows, uint32_t n, float eps, float *y,
                                       uint16_t *y16, hipStream_t stream);

/*
 * Tanh-approximated GELU (ggml_gelu) with optional BF16 output (for rf_gemm_bf16 x_bf16):
 *   r = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
 * At least one of y (f32) and y16 (bf16) must be non-null; y may be x.
 */
[[nodiscard]] hipError_t rf_gelu_tanh(const float *x, uint32_t n, float *y, uint16_t *y16,
                                      hipStream_t stream);

/*
 * Exact erf GELU (ggml_gelu_erf) with optional BF16 output (for rf_gemm_bf16 x_bf16):
 *   r = 0.5 * x * (1 + erf(x / sqrt(2)))
 * At least one of y (f32) and y16 (bf16) must be non-null; y may be x.
 */
[[nodiscard]] hipError_t rf_gelu_erf(const float *x, uint32_t n, float *y, uint16_t *y16,
                                     hipStream_t stream);

/*
 * SwiGLU with optional BF16 output (for rf_gemm_bf16 x_bf16):
 *   r = (gate / (1 + exp(-gate))) * up
 * At least one of y (f32) and y16 (bf16) must be non-null; y may be gate or up.
 */
[[nodiscard]] hipError_t rf_swiglu(const float *gate, const float *up, uint32_t n, float *y,
                                   uint16_t *y16, hipStream_t stream);

/*
 * Layer scale with optional residual add over `rows` rows of `cols` floats:
 *   out[r * cols + c] = (resid != null ? resid[r * cols + c] : 0) + x[r * cols + c] * scale[c]
 * out may be resid or x.
 */
[[nodiscard]] hipError_t rf_layer_scale_add(const float *resid, const float *x, const float *scale,
                                            uint32_t rows, uint32_t cols, float *out,
                                            hipStream_t stream);

/*
 * 2D RoPE on `tokens` x `heads` x `dim` f32 values (matching llama.cpp's build_rope_2d):
 * - First half [0, dim / 2) rotates adjacent pairs (2p, 2p + 1) by pos_a[t] with frequency
 *   theta^(-4p / dim).
 * - Second half [dim / 2, dim) rotates adjacent pairs (dim/2 + 2p, dim/2 + 2p + 1) by pos_b[t]
 *   with frequency theta^(-4p / dim) * (interleaved ? theta^(-2 / dim) : 1).
 * Pixtral (NemoChonk): pos_a = h, pos_b = w, interleaved = true.
 * Inkling:             pos_a = w, pos_b = h, interleaved = false.
 * dim must be a positive multiple of 4; theta > 0; at least one of y (f32) and y16 (f16) must
 * be non-null; y may be x.
 */
[[nodiscard]] hipError_t rf_rope_2d(const float *x, const int32_t *pos_a, const int32_t *pos_b,
                                    uint32_t tokens, uint32_t heads, uint32_t dim, float theta,
                                    bool interleaved, float *y, uint16_t *y16, hipStream_t stream);

/*
 * Unpacks fused QKV (tokens x 3 x heads x dim f32), applies 2D NeoX vision M-RoPE
 * (GGML_ROPE_TYPE_VISION: pairs (ic, ic + dim/2), first quarter [0, dim/4) by pos_y, second
 * quarter [dim/4, dim/2) by pos_x, independent frequencies theta^(-4*p/dim)) to Q and K, and
 * writes Q, K, V as f16 into (tokens x heads x dim_pad) with [dim, dim_pad) zeroed.
 * dim must be a positive multiple of 4; dim_pad >= dim; theta > 0.
 */
struct rf_vision_qkv_rope_pad_args {
    const float *qkv;
    const int32_t *pos_y;
    const int32_t *pos_x;
    uint32_t tokens;
    uint32_t heads;
    uint32_t dim;
    uint32_t dim_pad;
    float theta;
    uint16_t *q16;
    uint16_t *k16;
    uint16_t *v16;
};

[[nodiscard]] hipError_t rf_vision_qkv_rope_pad_f16(const struct rf_vision_qkv_rope_pad_args *args,
                                                    hipStream_t stream);

/*
 * Unpads `rows` f16 rows from stride `dim_pad` down to contiguous stride `dim` (dim <= dim_pad).
 * Used after rf_vision_attention on padded head dims (e.g. Qwen4 ViT 80 -> 72).
 */
[[nodiscard]] hipError_t rf_vision_unpad_f16(const uint16_t *src, uint32_t rows, uint32_t dim_pad,
                                             uint32_t dim, uint16_t *dst, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

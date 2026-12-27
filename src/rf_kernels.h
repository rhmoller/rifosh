#ifndef RF_KERNELS_H
#define RF_KERNELS_H

/* Launchers for rifosh's GPU kernels, callable from C. Every pointer is a device pointer. */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Mixture-of-experts matrix-vector products, for one token (decode):
 *
 *   y[s][r] = sum_c W[ids[s]][r][c] * x_s[c]      for s < n_ids, r < rows, c < k
 *
 * One launcher per weight format (rf_quant.h); all share these arguments:
 *
 * weights  expert tensor: expert e starts at weights + e * expert_stride bytes and holds
 *          `rows` rows of k weights, each row a run of blocks.
 * ids      n_ids expert indices. Not checked: each must name an expert inside the tensor.
 * x        input of selected expert s at x + s * x_stride floats; x_stride 0 shares one input
 *          (gate+up), k gives each its own (down). 16-byte aligned, x_stride a multiple of 4.
 * y        n_ids * rows floats, row-major by selected expert.
 *
 * Each returns hipErrorInvalidValue, launching nothing, if k or an alignment breaks its rules,
 * and hipSuccess, launching nothing, if rows or n_ids is 0.
 */

/*
 * Q4_K (gate+up). k a positive multiple of 256; weights and expert_stride 16-byte aligned.
 * Also returns hipErrorInvalidDeviceFunction on a device whose wave size is not 32.
 */
[[nodiscard]] hipError_t rf_moe_matvec_q4_k(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

/* Q8_0 (down). k a positive multiple of 64; weights and expert_stride 4-byte aligned. */
[[nodiscard]] hipError_t rf_moe_matvec_q8_0(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

/* Q5_0 (down). k a positive multiple of 64; weights and expert_stride 4-byte aligned. */
[[nodiscard]] hipError_t rf_moe_matvec_q5_0(const uint8_t *weights, size_t expert_stride,
                                            uint32_t rows, uint32_t k, const int32_t *ids,
                                            uint32_t n_ids, const float *x, size_t x_stride,
                                            float *y, hipStream_t stream);

/* MXFP4. k a positive multiple of 128; weights and expert_stride 4-byte aligned. */
[[nodiscard]] hipError_t rf_moe_matvec_mxfp4(const uint8_t *weights, size_t expert_stride,
                                             uint32_t rows, uint32_t k, const int32_t *ids,
                                             uint32_t n_ids, const float *x, size_t x_stride,
                                             float *y, hipStream_t stream);

/* MXFP4 with clamped ReLU^2 epilogue: relu(limit * tanh(y / limit))^2, bit-identical to
 * rf_moe_matvec_mxfp4 followed by rf_nemochonk_relu2 (limit > 0). */
[[nodiscard]] hipError_t rf_moe_matvec_mxfp4_relu2(const uint8_t *weights, size_t expert_stride,
                                                   uint32_t rows, uint32_t k, const int32_t *ids,
                                                   uint32_t n_ids, const float *x, size_t x_stride,
                                                   float limit, float *y, hipStream_t stream);

/*
 * The gate+up product with the SITU activation on its output (rf_moe.h): for each selected
 * expert, rows / 2 values
 *
 *   s[i][j] = situ(sum_c W[ids[i]][j][c] x_i[c], sum_c W[ids[i]][rows/2 + j][c] x_i[c])
 *
 * since the first half of the rows is gate and the second up. rows must be even; beta > 0
 * (situ_beta); linear_beta <= 0 uses up as is. s is n_ids * rows / 2 floats. Otherwise as
 * rf_moe_matvec_q4_k.
 */
[[nodiscard]] hipError_t rf_moe_matvec_situ_q4_k(const uint8_t *weights, size_t expert_stride,
                                                 uint32_t rows, uint32_t k, const int32_t *ids,
                                                 uint32_t n_ids, const float *x, size_t x_stride,
                                                 float beta, float linear_beta, float *s,
                                                 hipStream_t stream);

/*
 * rf_moe_matvec_q4_k for `tokens` tokens (1 to 64) of n_ids experts each: ids holds tokens *
 * n_ids experts, token t's input is x + t * x_stride, and y gets tokens * n_ids rows of rows
 * values. Each value is the one-token call's (x_stride 0), bit for bit.
 */
[[nodiscard]] hipError_t rf_moe_matvec_q4_k_tokens(const uint8_t *weights, size_t expert_stride,
                                                   uint32_t rows, uint32_t k, const int32_t *ids,
                                                   uint32_t n_ids, uint32_t tokens, const float *x,
                                                   size_t x_stride, float *y, hipStream_t stream);

/*
 * The down product with the router-weighted sum of the selected experts on its output, for
 * one token:
 *
 *   y[r] = sum_i expert_weights[i] * sum_c W[ids[i]][r][c] * x[i * k + c]      r < rows
 *
 * Each d_i[r] * expert_weights[i] is rounded to float, and the products are added in order of
 * i, as llama.cpp adds its ffn_moe_weighted views.
 *
 * weights         as rf_moe_matvec_q8_0 / _q5_0: 4-byte aligned, expert_stride a multiple of 4.
 * expert_weights  n_ids router weights, already scaled (expert_weights_scale).
 * x               n_ids inputs of k floats, one per expert (the SITU output); 16-byte aligned.
 * y               rows floats.
 *
 * k a positive multiple of 64 (MXFP4: 128, u = 128 below), and one row's partial sums for all
 * experts must fit a workgroup's LDS: n_ids * (k / u + 1) <= 16384, u = 64. Returns
 * hipErrorInvalidValue, launching nothing, otherwise; hipSuccess, launching nothing, if rows or
 * n_ids is 0.
 */
[[nodiscard]] hipError_t rf_moe_matvec_sum_q8_0(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t k, const int32_t *ids,
                                                const float *expert_weights, uint32_t n_ids,
                                                const float *x, float *y, hipStream_t stream);

[[nodiscard]] hipError_t rf_moe_matvec_sum_q5_0(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t k, const int32_t *ids,
                                                const float *expert_weights, uint32_t n_ids,
                                                const float *x, float *y, hipStream_t stream);

[[nodiscard]] hipError_t rf_moe_matvec_sum_mxfp4(const uint8_t *weights, size_t expert_stride,
                                                 uint32_t rows, uint32_t k, const int32_t *ids,
                                                 const float *expert_weights, uint32_t n_ids,
                                                 const float *x, float *y, hipStream_t stream);

/*
 * Several dense Q4_K matrix-vector products in one launch (one row per output, no experts):
 *   segment s:  y_s[r] = sum_c W_s[r][c] * x_s[c]      for r < rows_s, c < k
 * Each segment has its own weights, input and output; all share k (a positive multiple of
 * 256). weights and x 16-byte aligned; at most RF_Q4_K_MAX_SEGMENTS segments, rows 0 allowed.
 * Each output equals rf_moe_matvec_q4_k's for the same matrix, bit for bit. Returns
 * hipErrorInvalidValue, launching nothing, if an argument breaks these rules.
 */
enum {
    RF_Q4_K_MAX_SEGMENTS = 8,
    RF_Q4_K_MAX_TOKENS = 8
};

struct rf_q4_k_segment {
    const uint8_t *weights;
    const float *x;
    const uint16_t *x16; /* rf_gemm_*: the input as f16 (or bf16 when x_bf16) in place of x */
    float *y;            /* rf_gemm_bf16: may be null when y16 is set */
    size_t x_stride;     /* values from one token's input to the next; 0: k (a multiple of 4) */
    size_t y_stride;     /* the same for outputs; 0: rows */
    const float *bias;   /* rf_gemm_bf16: optional rows floats added to each output row */
    uint16_t *y16;       /* rf_gemm_bf16: optional output as f16 (with or in place of y) */
    uint32_t rows;
    bool x_bf16; /* rf_gemm_bf16: x16 holds BF16 values (native BF16 WMMA) */
};

/*
 * Dense y = W x of `count` Q4_K weights of k, for `tokens` inputs (1 to RF_Q4_K_MAX_TOKENS) per
 * segment, read from the weights once: each output equals the one-token call's, bit for bit.
 */
[[nodiscard]] hipError_t rf_matvec_q4_k_segments_tokens(const struct rf_q4_k_segment *segments,
                                                        uint32_t count, uint32_t k, uint32_t tokens,
                                                        hipStream_t stream);

/*
 * rf_matvec_q4_k_segments_tokens for any number of tokens, for prefill: weights and inputs rounded
 * to f16, products summed in f32 by the matrix instructions (WMMA), so ~1e-3 relative from the
 * matrix-vector kernels. Same rules for the segments, but the inputs are x16 (8-byte aligned,
 * x unused); x_stride at least k, y_stride at least rows (or 0).
 */
[[nodiscard]] hipError_t rf_gemm_q4_k_segments(const struct rf_q4_k_segment *segments,
                                               uint32_t count, uint32_t k, uint32_t tokens,
                                               hipStream_t stream);

/*
 * The same for one Q6_K matrix (segment->weights: rows of k / 256 blocks of 210 bytes, 2-byte
 * aligned).
 */
[[nodiscard]] hipError_t rf_gemm_q6_k(const struct rf_q4_k_segment *segment, uint32_t k,
                                      uint32_t tokens, hipStream_t stream);

/*
 * The same for one Q8_0 matrix (segment->weights: rows of k / 32 blocks of 34 bytes, k a
 * multiple of 256, 2-byte aligned).
 */
[[nodiscard]] hipError_t rf_gemm_q8_0(const struct rf_q4_k_segment *segment, uint32_t k,
                                      uint32_t tokens, hipStream_t stream);

/*
 * y = W x for many tokens of F32 W (rows x k, k a multiple of 16; w, extra and x 16-byte
 * aligned): y[t * rows + r] for token t's input x + t * k, summed in f32 in order of k (not
 * the matrix-vector kernels' bits). extra, if not null, an extra row (a router's shared one),
 * into extra_y[t]; both null or neither.
 */
[[nodiscard]] hipError_t rf_gemm_f32(const float *w, uint32_t rows, const float *extra, uint32_t k,
                                     const float *x, uint32_t tokens, float *y, float *extra_y,
                                     hipStream_t stream);

/*
 * The same for one BF16 matrix (segment->weights: rows of k bf16 values, k a multiple of 16,
 * 16-byte aligned), the weights as f16 (exact in f16's normal range). segment->bias (if not null,
 * `rows` floats) is added to each output row; outputs go to segment->y (f32) and/or segment->y16
 * (f16), at least one non-null. With splits > 1 (up to ceil(k / 256)), k is cut into that many
 * parts, each summed by its own workgroups into partial (splits x tokens x rows floats), and the
 * parts added in order: for few rows, which alone make few workgroups.
 */
[[nodiscard]] hipError_t rf_gemm_bf16(const struct rf_q4_k_segment *segment, uint32_t k,
                                      uint32_t tokens, uint32_t splits, float *partial,
                                      hipStream_t stream);

/*
 * Experts for a prefill batch: the picks sorted by expert, each expert's list cut into tiles
 * of up to RF_MOE_TILE picks; each tile's inputs then go through its expert's rows on the
 * matrix instructions (f16 in, f32 sums, as rf_gemm_q4_k_segments).
 */
enum {
    RF_MOE_SORT_MAX_PICKS = 40960,
    RF_EXPERTS_SORT_MAX = 512,
    RF_MOE_TILE = 32,
    RF_MOE_MAX_TILES = RF_MOE_SORT_MAX_PICKS / RF_MOE_TILE + RF_EXPERTS_SORT_MAX
};

struct rf_moe_sorted {
    uint32_t n_tiles;
    uint32_t tile_expert[RF_MOE_MAX_TILES];
    uint32_t tile_start[RF_MOE_MAX_TILES]; /* into pick */
    uint32_t tile_count[RF_MOE_MAX_TILES];
    uint32_t pick[RF_MOE_SORT_MAX_PICKS]; /* expert by expert, each in order */
};

/* Sorts picks ids[0 .. n_picks - 1] (experts below n_experts, at most RF_EXPERTS_SORT_MAX). */
[[nodiscard]] hipError_t rf_moe_sort(const int32_t *ids, uint32_t n_picks, uint32_t n_experts,
                                     struct rf_moe_sorted *sorted, hipStream_t stream);

/*
 * y[r * y_stride + c] = x[r * x_stride + c] rounded to f16 (its bits), for the GEMMs' inputs,
 * which their products take as f16 anyway (n and the strides multiples of 4).
 */
[[nodiscard]] hipError_t rf_to_f16(const float *x, size_t x_stride, uint32_t rows, uint32_t n,
                                   uint16_t *y, size_t y_stride, hipStream_t stream);

/*
 * situ(gate_j . x_p, up_j . x_p) for each sorted pick p, gate_j row j and up_j row ff + j of
 * its expert (Q4_K, expert_stride bytes apart, k a multiple of 256), x_p the input of token
 * p / n_used (x + token * x_stride, f16 as rf_to_f16's, x_stride a multiple of 4), into
 * s[p * ff + j], or as f16 into s16[p * ff + j] (one of them). SITU as
 * rf_moe_matvec_situ_q4_k_grouped.
 */
[[nodiscard]] hipError_t rf_moe_gemm_situ_q4_k(const uint8_t *weights, size_t expert_stride,
                                               uint32_t ff, uint32_t k,
                                               const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                               uint32_t n_used, const uint16_t *x, size_t x_stride,
                                               float beta, float linear_beta, float *s,
                                               uint16_t *s16, hipStream_t stream);

/*
 * The same with SwiGLU, gate and up in matrices of their own (Qwen4): silu(gate_j . x_p) *
 * (up_j . x_p), gate_j and up_j row j of the pick's expert in each (expert_stride apart in
 * both), as f16 into s16[p * ff + j].
 */
[[nodiscard]] hipError_t rf_moe_gemm_swiglu_q4_k(const uint8_t *gate, const uint8_t *up,
                                                 size_t expert_stride, uint32_t ff, uint32_t k,
                                                 const struct rf_moe_sorted *sorted,
                                                 uint32_t n_picks, uint32_t n_used,
                                                 const uint16_t *x, size_t x_stride, uint16_t *s16,
                                                 hipStream_t stream);

/*
 * y[p * rows + r] = row r of pick p's expert (Q8_0, Q5_0, Q4_K or Q6_K) . x + p * k (f16, k a
 * multiple of 128, and of 256 for Q4_K and Q6_K; Q4_K weights and stride 16-byte aligned).
 */
[[nodiscard]] hipError_t rf_moe_gemm_q8_0(const uint8_t *weights, size_t expert_stride,
                                          uint32_t rows, uint32_t k,
                                          const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                          const uint16_t *x, float *y, hipStream_t stream);

/*
 * The same for MXFP4 experts (17-byte blocks, byte-aligned; k a multiple of 128), pick p's input
 * x + (p / per_row) * k: per_row 1 for an input a pick, n_used for a token's input shared by
 * its picks. Weights whose scale puts them under f16's subnormals count as 0.
 */
[[nodiscard]] hipError_t rf_moe_gemm_mxfp4(const uint8_t *weights, size_t expert_stride,
                                           uint32_t rows, uint32_t k,
                                           const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                           uint32_t per_row, const uint16_t *x, float *y,
                                           hipStream_t stream);

/* Fused MXFP4 MoE up projection + clamped ReLU^2 written directly as f16 (for NemoChonk prefill,
 * eliminating intermediate F32 up/relu2/to_f16 memory traffic). */
[[nodiscard]] hipError_t
rf_moe_gemm_mxfp4_relu2_f16(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                            const struct rf_moe_sorted *sorted, uint32_t n_picks, uint32_t per_row,
                            const uint16_t *x, float limit, uint16_t *y16, hipStream_t stream);

/* Pair-plane repacked MXFP4 experts (qs[kb][16][rows] then ex[kb/4][rows][4] per expert):
 * bit-identical to rf_moe_gemm_mxfp4 with coalesced pair-plane loads across rows. */
[[nodiscard]] hipError_t rf_moe_gemm_mxfp4_paired(const uint8_t *weights, size_t expert_stride,
                                                  uint32_t rows, uint32_t k,
                                                  const struct rf_moe_sorted *sorted,
                                                  uint32_t n_picks, const uint16_t *x, float *y,
                                                  hipStream_t stream);

[[nodiscard]] hipError_t rf_moe_gemm_q5_0(const uint8_t *weights, size_t expert_stride,
                                          uint32_t rows, uint32_t k,
                                          const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                          const uint16_t *x, float *y, hipStream_t stream);
[[nodiscard]] hipError_t rf_moe_gemm_q4_k(const uint8_t *weights, size_t expert_stride,
                                          uint32_t rows, uint32_t k,
                                          const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                          const uint16_t *x, float *y, hipStream_t stream);
[[nodiscard]] hipError_t rf_moe_gemm_q6_k(const uint8_t *weights, size_t expert_stride,
                                          uint32_t rows, uint32_t k,
                                          const struct rf_moe_sorted *sorted, uint32_t n_picks,
                                          const uint16_t *x, float *y, hipStream_t stream);

/*
 * Grouped experts for a batch (rifosh's MoE for 2 or more tokens): the batch's picks (token t's
 * n_used experts at ids[t * n_used ..]) grouped by expert, so that each expert's weights are
 * read once for all the tokens that picked it. Consecutive tokens share about half their
 * experts (notes/2026-12-04-batched-forward.md).
 *
 * rf_moe_group fills the table on the device: the distinct experts in order of first pick,
 * each with a mask of the picks (bit p for pick p) that chose it. The kernels below launch a
 * workgroup row for each possible group and skip the ones past count.
 */
enum {
    RF_MOE_MAX_PICKS = 64
};

struct rf_moe_groups {
    uint32_t count;
    int32_t expert[RF_MOE_MAX_PICKS];
    uint64_t members[RF_MOE_MAX_PICKS];
};

[[nodiscard]] hipError_t rf_moe_group(const int32_t *ids, uint32_t n_picks,
                                      struct rf_moe_groups *groups, hipStream_t stream);

/*
 * rf_moe_matvec_situ_q4_k for the grouped picks of several tokens, n_used a token: pick p's
 * input is x + (p / n_used) * x_stride, its rows / 2 values go to s + p * rows / 2, and each
 * equals the one-token kernel's, bit for bit.
 */
[[nodiscard]] hipError_t
rf_moe_matvec_situ_q4_k_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                uint32_t k, const struct rf_moe_groups *groups, uint32_t n_picks,
                                uint32_t n_used, const float *x, size_t x_stride, float beta,
                                float linear_beta, float *s, hipStream_t stream);

/*
 * The down projection of grouped picks, without the weighted sum: y[p * rows + r] = row r of
 * pick p's expert times pick p's input x + p * k, each the value rf_moe_matvec_sum_* scales
 * by the router weight. Then rf_moe_weighted_sum.
 */
[[nodiscard]] hipError_t rf_moe_matvec_q8_0_grouped(const uint8_t *weights, size_t expert_stride,
                                                    uint32_t rows, uint32_t k,
                                                    const struct rf_moe_groups *groups,
                                                    uint32_t n_picks, const float *x, float *y,
                                                    hipStream_t stream);

[[nodiscard]] hipError_t rf_moe_matvec_q5_0_grouped(const uint8_t *weights, size_t expert_stride,
                                                    uint32_t rows, uint32_t k,
                                                    const struct rf_moe_groups *groups,
                                                    uint32_t n_picks, const float *x, float *y,
                                                    hipStream_t stream);

/*
 * MXFP4 for the grouped picks of several tokens, n_used picks to an input: pick p's input is
 * x + (p / n_used) * x_stride (n_used experts a token for the up projection; 1 and k for the
 * down's, an input a pick), its rows go to y + p * rows, and each value is rf_moe_matvec_mxfp4's,
 * bit for bit. k a positive multiple of 128; weights and expert_stride 4-byte aligned, x
 * 16-byte aligned and x_stride a multiple of 4.
 */
[[nodiscard]] hipError_t
rf_moe_matvec_mxfp4_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                            const struct rf_moe_groups *groups, uint32_t n_picks, uint32_t n_used,
                            const float *x, size_t x_stride, float *y, hipStream_t stream);

/* Grouped MXFP4 with clamped ReLU^2 epilogue (limit > 0), bit-identical to
 * rf_moe_matvec_mxfp4_grouped followed by rf_nemochonk_relu2. */
[[nodiscard]] hipError_t
rf_moe_matvec_mxfp4_grouped_relu2(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                  uint32_t k, const struct rf_moe_groups *groups, uint32_t n_picks,
                                  uint32_t n_used, const float *x, size_t x_stride, float limit,
                                  float *y, hipStream_t stream);

/*
 * out[t * rows + r] = sum over j of y[(t * n_used + j) * rows + r] * expert_weights[t * n_used
 * + j], each product rounded, added in order of j: rf_moe_matvec_sum_*'s arithmetic. Up to
 * RF_TOKENS_MAX (rf_ops.h) tokens.
 */
[[nodiscard]] hipError_t rf_moe_weighted_sum(const float *y, const float *expert_weights,
                                             uint32_t n_used, uint32_t rows, uint32_t tokens,
                                             float *out, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

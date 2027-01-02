#ifndef RF_QUANT_H
#define RF_QUANT_H

/*
 * ggml's tensor types: the block size, byte size and name of every type a GGUF file can hold
 * (ggml.h, ggml.c), and, for the formats the stock model uses for its expert tensors, a CPU
 * dequantizer and a reference matrix-vector product. Formats from ggml-common.h and
 * ggml-quants.c; checked against gguf-py's independent dequantizer by tests/test_quant.c.
 *
 * Every format stores a row of k weights as k / block_weights consecutive blocks, and every
 * f16 field is little-endian IEEE binary16.
 *
 * Q4_K (ffn_gate_up_exps): 256 weights in 144 bytes.
 *   uint16  d           f16, scale of the 6-bit sub-block scales
 *   uint16  dmin        f16, scale of the 6-bit sub-block mins
 *   uint8   scales[12]  eight 6-bit scales sc[0..7] and eight 6-bit mins m[0..7], packed:
 *                       for j < 4:  sc[j] = scales[j] & 63,  m[j] = scales[j + 4] & 63
 *                       for j >= 4: sc[j] = (scales[j + 4] & 15) | (scales[j - 4] >> 6) << 4
 *                                   m[j]  = (scales[j + 4] >> 4) | (scales[j]     >> 6) << 4
 *   uint8   qs[128]     4-bit quants
 *   Weight 64g + i (g = 0..3, i = 0..31) is d*sc[2g]*q - dmin*m[2g] with q = qs[32g + i] & 15;
 *   weight 64g + 32 + i is d*sc[2g+1]*q - dmin*m[2g+1] with q = qs[32g + i] >> 4.
 *
 * Q8_0 (ffn_down_exps of 12 layers): 32 weights in 34 bytes.
 *   uint16  d           f16
 *   int8    qs[32]
 *   Weight i is d * qs[i].
 *
 * Q5_0 (ffn_down_exps of the other 12): 32 weights in 22 bytes.
 *   uint16  d           f16
 *   uint8   qh[4]       the fifth bit of each quant, as a little-endian uint32 h
 *   uint8   qs[16]      low 4 bits
 *   Weight i (i = 0..15) is d * (q - 16) with q = (qs[i] & 15) | ((h >> i) & 1) << 4;
 *   weight 16 + i is d * (q - 16) with q = (qs[i] >> 4) | ((h >> (16 + i)) & 1) << 4.
 *
 * Q6_K (output, and attn_v of some layers): 256 weights in 210 bytes.
 *   uint8   ql[128]     low 4 bits
 *   uint8   qh[64]      high 2 bits
 *   int8    scales[16]  one per 16 weights
 *   uint16  d           f16, at byte 208
 *   For half n (0, 1) and l = 0..31, with ql' = ql + 64n, qh' = qh + 32n, sc = scales + 8n,
 *   is = l / 16, each q taken minus 32:
 *     weight 128n + l      = d * sc[is]     * (ql'[l]      & 15 | (qh'[l]      & 3) << 4)
 *     weight 128n + l + 32 = d * sc[is + 2] * (ql'[l + 32] & 15 | (qh'[l] >> 2 & 3) << 4)
 *     weight 128n + l + 64 = d * sc[is + 4] * (ql'[l]     >> 4  | (qh'[l] >> 4 & 3) << 4)
 *     weight 128n + l + 96 = d * sc[is + 6] * (ql'[l + 32] >> 4 | (qh'[l] >> 6)     << 4)
 *
 * MXFP4 (ffn_up_exps and ffn_down_exps of a model trained in it): 32 weights in 17 bytes.
 *   uint8   e           E8M0 scale: d = 2^(e - 128), half the OCP scale 2^(e - 127), as
 *                       ggml_e8m0_to_fp32_half (e = 0 and 1 are the subnormals 2^-128, 2^-127)
 *   uint8   qs[16]      4-bit E2M1 codes, as the doubled values
 *                       kv = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
 *   Weight i (i = 0..15) is d * kv[qs[i] & 15]; weight 16 + i is d * kv[qs[i] >> 4]. Every
 *   product is exact (a power of two times a small integer) unless it overflows: past
 *   e = 252 the largest code gives infinity, as in ggml.
 *
 * NVFP4 (QAD checkpoints such as Muse Glimmer 1.5): 64 weights in 36 bytes (4 sub-blocks of 16).
 *   uint8   d[4]        UE4M3 scale per sub-block s (0..3), halved as ggml_ue4m3_to_fp32
 *                       (0 and 0x7F decode to 0; exp = (x >> 3) & 15, man = x & 7;
 *                       exp == 0: man * 2^-10; else: (1 + man / 8) * 2^(exp - 8))
 *   uint8   qs[32]      4-bit E2M1 codes, 8 bytes per sub-block s
 *   For sub-block s and j = 0..7: weight 16s + j is d_s * kv[qs[8s + j] & 15];
 *   weight 16s + 8 + j is d_s * kv[qs[8s + j] >> 4].
 *
 * F32 (norms, router, loop controllers): one weight per 4-byte "block".
 *
 * Q8_0 and Q5_0 blocks are only 2-byte aligned; a pair of blocks is 4-byte aligned. So are
 * Q6_K blocks. NVFP4 blocks are 4-byte aligned (four consecutive blocks are 144 bytes, 16-byte
 * aligned). MXFP4 blocks have no alignment at all.
 */

#include <stddef.h>
#include <stdint.h>

/*
 * ggml's type numbers, as GGUF stores them. Only the types rifosh names are listed; every
 * other number ggml defines (up to F8_E4M3 = 43) is known to the size and name functions too.
 */
enum rf_qtype : uint32_t { // NOLINT(performance-enum-size): GGUF stores it as uint32
    RF_F32 = 0,
    RF_F16 = 1,
    RF_Q4_0 = 2,
    RF_Q5_0 = 6,
    RF_Q8_0 = 8,
    RF_Q4_K = 12,
    RF_Q6_K = 14,
    RF_Q8_K = 15,
    RF_BF16 = 30,
    RF_MXFP4 = 39,
    RF_NVFP4 = 40,
};

#define RF_Q4_0_BLOCK_WEIGHTS 32
#define RF_Q4_0_BLOCK_BYTES 18
#define RF_Q4_K_BLOCK_WEIGHTS 256
#define RF_Q4_K_BLOCK_BYTES 144
#define RF_Q8_0_BLOCK_WEIGHTS 32
#define RF_Q8_0_BLOCK_BYTES 34
#define RF_Q5_0_BLOCK_WEIGHTS 32
#define RF_Q5_0_BLOCK_BYTES 22
#define RF_Q6_K_BLOCK_WEIGHTS 256
#define RF_Q6_K_BLOCK_BYTES 210
#define RF_MXFP4_BLOCK_WEIGHTS 32
#define RF_MXFP4_BLOCK_BYTES 17
#define RF_NVFP4_BLOCK_WEIGHTS 64
#define RF_NVFP4_BLOCK_BYTES 36
#define RF_NVFP4_SUB_WEIGHTS 16

/* Weights per block, or 0 for a number ggml does not define (or has removed). */
[[nodiscard]] size_t rf_qtype_block_weights(enum rf_qtype type);

/* Bytes per block, or 0 for a number ggml does not define (or has removed). */
[[nodiscard]] size_t rf_qtype_block_bytes(enum rf_qtype type);

/* The type's name as ggml spells it ("q4_K"), or "unknown". */
[[nodiscard]] const char *rf_qtype_name(enum rf_qtype type);

/*
 * Bytes of a row of k elements, or 0 if the type is unknown, k is not a whole number of
 * blocks, or the size overflows.
 */
[[nodiscard]] size_t rf_qtype_row_bytes(enum rf_qtype type, uint64_t k);

/* Whether rf_dequantize and rf_matvec_ref handle the type: F32, BF16, Q4_0, Q4_K, Q6_K, Q8_0,
 * Q5_0, MXFP4 and NVFP4. */
[[nodiscard]] bool rf_qtype_supported(enum rf_qtype type);

/* x rounded to bf16 bits (to nearest, ties to even; NaN quieted), as ggml_compute_fp32_to_bf16. */
[[nodiscard]] uint16_t rf_float_to_bf16(float x);

/* x rounded to bf16 and back, as ggml_compute_fp32_to_bf16 rounds it. */
[[nodiscard]] float rf_round_bf16(float x);

/*
 * n F32 weights (little-endian bytes, as a file holds them) as BF16 into out: each one's upper
 * half. True if every weight is a BF16 value (its lower half zero), so that out holds the
 * same numbers; false otherwise (out is then the weights truncated, of no use).
 */
[[nodiscard]] bool rf_f32_as_bf16(const uint8_t *f32, size_t n, uint16_t *out);

/*
 * Dequantizes `blocks` consecutive blocks into blocks * block_weights floats. Returns false,
 * writing nothing, for a type it does not support.
 */
[[nodiscard]] bool rf_dequantize(enum rf_qtype type, const uint8_t *src, size_t blocks, float *dst);

/* Row `row` of a table of rows of n weights (an embedding table), as n floats into dst. False
 * for a type rf_dequantize does not take or an n that is not whole blocks. */
[[nodiscard]] bool rf_dequantize_row(enum rf_qtype type, const uint8_t *table, size_t row,
                                     uint32_t n, float *dst);

/*
 * Reference matrix-vector product: y[r] = sum_c W[r][c] * x[c] for a row-major matrix of
 * `rows` rows of k weights (k a multiple of the block size). Accumulates in double.
 *
 * If magnitude is not null, magnitude[r] receives sum_c |W[r][c] * x[c]|, the scale against
 * which a float implementation's rounding error should be judged.
 *
 * Returns false, writing nothing, for an unknown type or a k that is not a whole number of
 * blocks.
 */
[[nodiscard]] bool rf_matvec_ref(enum rf_qtype type, const uint8_t *weights, size_t rows, size_t k,
                                 const float *x, float *y, double *magnitude);

/*
 * The input vector as llama.cpp's CPU backend feeds it to a dot product with weights of
 * `weight_type`: quantized to 8 bits and back, out[i] = scale * q[i] (checked in llama.cpp
 * 351214714, see notes/2026-12-03-down-projection.md):
 *
 *   Q4_K and Q6_K weights: Q8_K, per 256 inputs. max is the input of largest magnitude, with its
 * sign (the first, on ties); iscale = -127 / max; q = min(127, round(iscale * x)), rounding half to
 * even; scale = 1 / iscale, an f32. All zero if every input is. Q8_0 and Q5_0 weights: Q8_0, per 32
 * inputs, as the x86 AVX code does it. amax is the largest magnitude; q = round(x * (127 / amax)),
 * rounding half to even (0 if amax is 0); scale = (amax / 127) rounded to f16. MXFP4 and NVFP4
 * weights take Q8_0 inputs too (ggml-cpu's vec_dot_type for MXFP4 and NVFP4).
 *
 *   BF16 weights: each input rounded to bf16, to nearest, ties to even (a NaN stays a NaN), as
 * ggml_compute_fp32_to_bf16.
 *
 * A dot product of dequantized weights with `out` then equals llama.cpp's, up to the order of
 * float rounding. k must be a multiple of 256 (Q4_K, Q6_K) or 32 (Q8_0, Q5_0, MXFP4). F32 weights
 * take the input as it is, so there is nothing to round. Returns false, writing nothing, for
 * another weight type or k.
 */
[[nodiscard]] bool rf_ggml_round_input(enum rf_qtype weight_type, const float *x, size_t k,
                                       float *out);

/* Encodes `blocks` consecutive 256-weight blocks of floats into Q4_K or Q6_K (ggml's
 * quantize_row_q4_K_ref / quantize_row_q6_K_ref layout). */
void rf_quantize_q4_k(const float *src, size_t blocks, uint8_t *dst);
void rf_quantize_q6_k(const float *src, size_t blocks, uint8_t *dst);

#endif

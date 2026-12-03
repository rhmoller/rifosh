#ifndef RF_QUANT_H
#define RF_QUANT_H

/*
 * ggml's quantized weight formats that the stock model uses for its expert tensors, with a
 * CPU dequantizer and a reference matrix-vector product for each. Formats from ggml-common.h
 * and ggml-quants.c; checked against gguf-py's independent dequantizer by tests/test_quant.c.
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
 * Q8_0 and Q5_0 blocks are only 2-byte aligned; a pair of blocks is 4-byte aligned.
 */

#include <stddef.h>
#include <stdint.h>

/* ggml's type numbers, as GGUF stores them. */
enum rf_qtype : uint32_t {
    RF_Q5_0 = 6,
    RF_Q8_0 = 8,
    RF_Q4_K = 12,
};

#define RF_Q4_K_BLOCK_WEIGHTS 256
#define RF_Q4_K_BLOCK_BYTES 144
#define RF_Q8_0_BLOCK_WEIGHTS 32
#define RF_Q8_0_BLOCK_BYTES 34
#define RF_Q5_0_BLOCK_WEIGHTS 32
#define RF_Q5_0_BLOCK_BYTES 22

/* Weights per block, or 0 for a type this module does not know. */
[[nodiscard]] size_t rf_qtype_block_weights(enum rf_qtype type);

/* Bytes per block, or 0 for a type this module does not know. */
[[nodiscard]] size_t rf_qtype_block_bytes(enum rf_qtype type);

/* The type's name as ggml spells it ("q4_K"), or "unknown". */
[[nodiscard]] const char *rf_qtype_name(enum rf_qtype type);

/*
 * Dequantizes `blocks` consecutive blocks into blocks * block_weights floats. Returns false,
 * writing nothing, for an unknown type.
 */
[[nodiscard]] bool rf_dequantize(enum rf_qtype type, const uint8_t *src, size_t blocks, float *dst);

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

#endif

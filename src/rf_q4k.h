#ifndef RF_Q4K_H
#define RF_Q4K_H

/*
 * Q4_K, ggml's 4.5-bit format, as the stock model stores ffn_gate_up_exps.
 *
 * A block holds 256 weights in 144 bytes:
 *
 *   uint16  d         f16, scale of the 6-bit sub-block scales
 *   uint16  dmin      f16, scale of the 6-bit sub-block mins
 *   uint8   scales[12]  eight 6-bit scales sc[0..7] and eight 6-bit mins m[0..7], packed:
 *                       for j < 4: sc[j] = scales[j] & 63,  m[j] = scales[j + 4] & 63
 *                       for j >= 4: sc[j] = (scales[j + 4] & 15) | (scales[j - 4] >> 6) << 4
 *                                   m[j]  = (scales[j + 4] >> 4) | (scales[j]     >> 6) << 4
 *   uint8   qs[128]   4-bit quants
 *
 * Weight 64g + i (g = 0..3, i = 0..31) is d*sc[2g]*q - dmin*m[2g] with q = qs[32g + i] & 15;
 * weight 64g + 32 + i is d*sc[2g+1]*q - dmin*m[2g+1] with q = qs[32g + i] >> 4.
 *
 * A row of n weights is n/256 consecutive blocks. Source: ggml-common.h and
 * dequantize_row_q4_K in ggml-quants.c; checked against gguf-py's independent dequantizer by
 * tests/test_q4k.c.
 */

#include <stddef.h>
#include <stdint.h>

#define RF_Q4K_BLOCK_WEIGHTS 256
#define RF_Q4K_BLOCK_BYTES 144

/* Dequantizes `blocks` consecutive blocks into 256 * blocks floats. */
void rf_q4k_dequantize(const uint8_t *src, size_t blocks, float *dst);

/*
 * Reference matrix-vector product: y[r] = sum_c W[r][c] * x[c] for a row-major Q4_K matrix of
 * `rows` rows of k weights (k a multiple of 256). Accumulates in double.
 *
 * If magnitude is not null, magnitude[r] receives sum_c |W[r][c] * x[c]|, the scale against
 * which a float implementation's rounding error should be judged.
 */
void rf_q4k_matvec_ref(const uint8_t *weights, size_t rows, size_t k, const float *x, float *y,
                       double *magnitude);

#endif

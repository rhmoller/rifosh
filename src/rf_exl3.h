#ifndef RF_EXL3_H
#define RF_EXL3_H

/*
 * EXL3 trellis-coded quantization (ExLlamaV3 / QTIP):
 *
 * A weight matrix W of logical shape [rows, k] (stored transposed in EXL3 as [k, n_pad] with
 * both k and n_pad multiples of 128) is represented in a double-Hadamard rotated basis:
 *
 *   y = svh * H_128( (H_128(suh * x)) @ W_hat )
 *
 * where H_128 is the orthonormal 128-point Sylvester Walsh-Hadamard transform (factor
 * 1/sqrt(128) per side), suh is F16[k], svh is F16[n_pad], and W_hat is stored as 16x16 tiles
 * in `trellis`: int16[k / 16][n_pad / 16][tile_u16].
 *
 * Integer bitrates bits = 1..8 have tile_u16 = 16 * bits (32 * bits bytes per 16x16 tile).
 * Half-integer bitrates 1.5, 2.5, 3.5 (bits = 1..3, half_bit = true, RF_EXL3_MUL1 only) have
 * tile_u16 = 16 * bits + 8 (16 * (2 * bits + 1) bytes per 16x16 tile).
 *
 * Codebook decoding maps a 16-bit trellis state window to one IEEE binary16 weight via a
 * procedural hash (no lookup table):
 *   - RF_EXL3_3INST (0): x = idx * 89226354 + 64248484; lop3; low_f16 + high_f16
 *   - RF_EXL3_MCG   (1): x = idx * 0xCBAC1FED;          lop3; low_f16 + high_f16
 *   - RF_EXL3_MUL1  (2): x = idx * 0x83DCD12D; sum = 0x6400 + byte_sum(x);
 *                        fma_f16(bits_as_f16(sum), 0x1eee, 0xc931)
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    RF_EXL3_HAD_SIZE = 128,
    RF_EXL3_TILE_DIM = 16,
    RF_EXL3_TILE_WEIGHTS = 256,
    RF_EXL3_EMBED_GROUP = 256,
};

enum rf_exl3_cb : uint8_t {
    RF_EXL3_3INST = 0,
    RF_EXL3_MCG = 1,
    RF_EXL3_MUL1 = 2,
};

struct rf_exl3_weight {
    const uint16_t *trellis; /* [k/16, n_pad/16, tile_u16] (device or host for CPU ref) */
    const uint16_t *suh;     /* F16[k] */
    const uint16_t *svh;     /* F16[n_pad] */
    uint32_t k;              /* input dim, positive multiple of 128 */
    uint32_t n_pad;          /* padded output dim, positive multiple of 128 */
    uint32_t rows;           /* logical output dim, 1 <= rows <= n_pad */
    uint8_t bits;            /* 1..8 */
    bool half_bit;           /* true for 1.5, 2.5, 3.5 (MUL1 only) */
    enum rf_exl3_cb cb;
};

/* Contiguous stacked expert EXL3 weights for MoE layers (device pointers). */
struct rf_exl3_moe_weights {
    const uint16_t *trellis;   /* [n_experts, trellis_stride_u16] */
    const uint16_t *suh;       /* [n_experts, k] F16 */
    const uint16_t *svh;       /* [n_experts, n_pad] F16 */
    size_t trellis_stride_u16; /* (k/16) * (n_pad/16) * tile_u16 */
    uint32_t n_experts;
    uint32_t k;     /* positive multiple of 128 */
    uint32_t n_pad; /* positive multiple of 128 */
    uint32_t rows;  /* 1 <= rows <= n_pad */
    uint8_t bits;   /* 1..8 */
    bool half_bit;  /* true for 1.5, 2.5, 3.5 (MUL1 only) */
    enum rf_exl3_cb cb;
};

/* Whether (bits, half_bit, cb) is a valid EXL3 rate and codebook combination. */
[[nodiscard]] bool rf_exl3_valid_rate(uint8_t bits, bool half_bit, enum rf_exl3_cb cb);

/* Number of uint16 words per 16x16 tile, or 0 for an invalid rate. */
[[nodiscard]] uint32_t rf_exl3_tile_u16(uint8_t bits, bool half_bit);

/* Number of bytes per 16x16 tile, or 0 for an invalid rate. */
[[nodiscard]] size_t rf_exl3_tile_bytes(uint8_t bits, bool half_bit);

/* Decodes a tile's last dimension (tile_u16) into (bits, half_bit). False if invalid. */
[[nodiscard]] bool rf_exl3_rate_from_tile_u16(uint64_t tile_u16, enum rf_exl3_cb cb, uint8_t *bits,
                                              bool *half_bit);

/* Decodes one 16-bit trellis state to IEEE binary16 bits, bit-identical to ExLlamaV3. */
[[nodiscard]] uint16_t rf_exl3_decode_codeword(enum rf_exl3_cb cb, uint16_t idx);

/*
 * Reconstructs one 16x16 rotated-basis tile (256 weights) into row-major out[k * 16 + n]
 * (k in 0..15 input index, n in 0..15 output index) as IEEE binary16 bits.
 * False for an invalid rate.
 */
[[nodiscard]] bool rf_exl3_reconstruct_tile(const uint16_t *tile, uint8_t bits, bool half_bit,
                                            enum rf_exl3_cb cb, uint16_t out[RF_EXL3_TILE_WEIGHTS]);

/*
 * Orthonormal 128-point Sylvester Walsh-Hadamard transform on n floats (n a positive multiple
 * of 128). If pre_scale is non-null (F16[n]), multiplies x by pre_scale before H_128. If
 * post_scale is non-null (F16[n]), multiplies the transformed result by post_scale.
 * May be called in-place (y == x).
 */
void rf_exl3_had128(const float *x, const uint16_t *pre_scale, const uint16_t *post_scale,
                    uint32_t n, float *y);

/*
 * Exact CPU reference forward pass for one EXL3 linear layer on a single vector x[k] ->
 * y[w->rows] (with w->trellis, suh, svh pointing to host memory). Accumulates dot products in
 * double. If magnitude is non-null, writes sum_c |W_eff[r, c] * x_eff[c]| (in rotated space
 * before output Hadamard, scaled by |svh|) for error checks.
 */
[[nodiscard]] bool rf_exl3_matvec_ref(const struct rf_exl3_weight *w, const float *x, float *y,
                                      double *magnitude);

/*
 * Decodes one tail-biting EXL3 mul1 trellis ring (ngram_codec.py):
 *   packed: (1 + dim * bits / 16) uint16 words (word 0 = F16 scale, rest = ring bitstream).
 *   dim: ring width (positive multiple of 16, <= 256; power of 2 when signs != nullptr).
 *   bits: integer bitrate 1..8.
 *   signs: optional float[dim]; if non-null, applies orthonormal H_dim then multiplies by signs.
 *   bias: optional float[dim]; if non-null, adds bias after scaling/rotation.
 */
[[nodiscard]] bool rf_exl3_dequant_ring(const uint16_t *packed, uint32_t dim, uint8_t bits,
                                        const float *signs, const float *bias, float *out);

/*
 * Decodes one quantized EXL3 token embedding row (`embed.trellis` + `embed.signs`):
 *   groups = ceil(hidden / 256), each group is a 256-wide ring of (1 + 16 * bits) uint16 words,
 *   signs is float[groups * 256], writes `hidden` floats to `out`.
 */
[[nodiscard]] bool rf_exl3_dequant_embed_row(const uint16_t *row_packed, uint32_t hidden,
                                             uint8_t bits, const float *signs, float *out);

#ifdef __cplusplus
}
#endif

#endif

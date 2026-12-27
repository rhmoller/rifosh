#ifndef RF_DFLASH_OPS_H
#define RF_DFLASH_OPS_H

/*
 * Model-agnostic GPU kernels shared by DFlash / DFlash2 drafters (src/kernels/dflash.hip):
 * the k largest logits per row (for the candidate selector) and the 2-tap grouped dynamic
 * block convolution. Every pointer is a device pointer; every launcher only enqueues work on
 * `stream` and returns the launch's error.
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The k largest of each row's n logits, the largest first (of equals the lower index first;
 * NaNs passed over): row r's indices into ids + r * k and the logits themselves into
 * values + r * k, -1 and -inf where the row has fewer than k numbers. Rows are row_stride
 * apart. k up to RF_TOP_K_MAX, n up to RF_TOP_K_MAX_N. Two launches: workgroups that each
 * take a stretch of a row and leave its k largest in scratch (RF_TOP_K_SCRATCH floats a row),
 * and one a row that merges them.
 */
enum {
    RF_TOP_K_MAX = 32,
    RF_TOP_K_STRETCH = 4096,
    RF_TOP_K_PARTS = 64,
    RF_TOP_K_MAX_N = RF_TOP_K_PARTS * RF_TOP_K_STRETCH,
    RF_TOP_K_SCRATCH = 2 * RF_TOP_K_PARTS * RF_TOP_K_MAX
};

[[nodiscard]] hipError_t rf_top_k(const float *logits, uint32_t n, uint32_t rows, size_t row_stride,
                                  uint32_t k, float *scratch, int32_t *ids, float *values,
                                  hipStream_t stream);

/*
 * The DFlash2 drafter's convolution over a block's positions (llama.cpp's build_dflash2_conv),
 * of `taps` causal taps (0 means 2; 1 to RF_DFLASH_CONV_TAPS_MAX): for position t of the block
 * and channel c, of group g = c / group,
 *   out[t][c] = sum_{j = 0 .. min(t, taps - 1)} (coef[t][side][j][g] + base[side][j][c]) * x[t -
 * j][c] x and out: channels a position. coef: 2 sides x taps x (channels / group) a position. base:
 * 2 sides x taps x channels. out must not be x.
 */
enum {
    RF_DFLASH_CONV_TAPS_MAX = 4
};

struct rf_dflash_conv_args {
    const float *x;
    const float *coef;
    const float *base;
    float *out;
    uint32_t channels;
    uint32_t group; /* channels a group: divides channels */
    uint32_t tokens;
    uint32_t side; /* 0 or 1 */
    uint32_t taps; /* 0 means 2; 1..RF_DFLASH_CONV_TAPS_MAX */
};

[[nodiscard]] hipError_t rf_dflash_conv(const struct rf_dflash_conv_args *args, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

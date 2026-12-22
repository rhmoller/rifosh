#ifndef RF_MUSE_DFLASH_H
#define RF_MUSE_DFLASH_H

/*
 * DFlash-2 speculative drafter for Muse Glimmer 1.5 30B (GGUF architecture "dflash"):
 * 5 transformer layers, hidden 6656, SwiGLU 19968, 32Q / 8KV (4:1 GQA, d = 128), non-causal
 * block-diffusion attention over 16-token blocks with a 2048-token sliding window and NeoX RoPE,
 * 2-tap grouped dynamic convolutions (group = 16, coef = 1664), and a rank-256 top-16 candidate
 * selector walked on the host (rf_dflash_walk.h).
 *
 * Reads the trunk's layer input residuals (`inpL` before `attn_norm`) at the 5 target layers
 * [2, 14, 26, 38, 50], fuses them through `fc` + `enc.output_norm`, and injects per-layer K/V
 * into 5 fixed SWA KV rings. Shares the trunk's `token_embd.weight` and `output.weight`
 * (including `output.scale`).
 */

#include "rf_dflash_walk.h"
#include "rf_gguf.h"
#include "rf_muse.h"
#include "rf_quant.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_MUSE_DFLASH_LAYERS = 5,
    RF_MUSE_DFLASH_TARGETS = 5,
    RF_MUSE_DFLASH_FEATURES = RF_MUSE_DFLASH_TARGETS * RF_MUSE_HIDDEN, /* 33280 */
    RF_MUSE_DFLASH_HEADS = 32,
    RF_MUSE_DFLASH_KV_HEADS = 8,
    RF_MUSE_DFLASH_HEAD_DIM = 128,
    RF_MUSE_DFLASH_Q = RF_MUSE_DFLASH_HEADS * RF_MUSE_DFLASH_HEAD_DIM,     /* 4096 */
    RF_MUSE_DFLASH_KV = RF_MUSE_DFLASH_KV_HEADS * RF_MUSE_DFLASH_HEAD_DIM, /* 1024 */
    RF_MUSE_DFLASH_FF = 19968,
    RF_MUSE_DFLASH_BLOCK = 16,    /* 1 anchor + 15 mask tokens */
    RF_MUSE_DFLASH_WINDOW = 2048, /* SWA window */
    RF_MUSE_DFLASH_TAPS = 2,
    RF_MUSE_DFLASH_GROUP = 16,
    RF_MUSE_DFLASH_COEF = 2 * RF_MUSE_DFLASH_TAPS *
        (RF_MUSE_HIDDEN / RF_MUSE_DFLASH_GROUP), /* 1664 */
    RF_MUSE_DFLASH_RANK = RF_DFLASH_RANK_MAX,    /* 256 */
    RF_MUSE_DFLASH_TOP_K = RF_DFLASH_TOP_K_MAX,  /* 16 */
};

struct rf_muse_dflash_layer {
    const float *attn_norm; /* RF_MUSE_HIDDEN */
    const float *ffn_norm;  /* RF_MUSE_HIDDEN */
    const float *q_norm;    /* RF_MUSE_DFLASH_HEAD_DIM */
    const float *k_norm;    /* RF_MUSE_DFLASH_HEAD_DIM */

    struct rf_muse_weight q;    /* 6656 -> 4096 */
    struct rf_muse_weight k;    /* 6656 -> 1024 */
    struct rf_muse_weight v;    /* 6656 -> 1024 */
    struct rf_muse_weight o;    /* 4096 -> 6656 */
    struct rf_muse_weight gate; /* 6656 -> 19968 */
    struct rf_muse_weight up;   /* 6656 -> 19968 */
    struct rf_muse_weight down; /* 19968 -> 6656 */

    struct rf_muse_weight attn_conv; /* 6656 -> 1664 (BF16 / quant) */
    struct rf_muse_weight ffn_conv;  /* 6656 -> 1664 */
    const float *attn_conv_base;     /* [2][2][6656] F32 */
    const float *ffn_conv_base;      /* [2][2][6656] F32 */
};

struct rf_muse_dflash {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;

    float rms_eps;
    float rope_base;
    float logit_scale;         /* optional (0 = unused) */
    float final_logit_softcap; /* optional (0 = unused) */
    bool softcap_post;         /* optional dflash.selector_softcap_after_correction */
    int32_t mask_token;
    uint32_t targets[RF_MUSE_DFLASH_TARGETS];

    struct rf_muse_weight fc;         /* 33280 -> 6656 */
    const float *enc_norm;            /* 6656 */
    const float *out_norm;            /* 6656 */
    struct rf_muse_weight sel_hidden; /* 6656 -> 256 */

    /* Host-mapped selector tables: RF_MUSE_VOCAB rows of RF_MUSE_DFLASH_RANK. */
    const uint8_t *sel_prev;
    const uint8_t *sel_next;
    enum rf_qtype sel_type;

    struct rf_muse_dflash_layer layers[RF_MUSE_DFLASH_LAYERS];
};

[[nodiscard]] bool rf_muse_dflash_load(const char *path, struct rf_muse_dflash **out, char *error,
                                       size_t error_size);

void rf_muse_dflash_free(struct rf_muse_dflash *d);

#endif

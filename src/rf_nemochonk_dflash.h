#ifndef RF_NEMOCHONK_DFLASH_H
#define RF_NEMOCHONK_DFLASH_H

/*
 * DFlash2 speculative drafter for NemoChonk Nano 95B-A7B (HuggingFace DFlash2DraftModel
 * safetensors directory: config.json + model.safetensors, e.g.
 * sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code or TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
 *
 * 5 transformer layers, hidden 3072, SwiGLU 12288, 24Q / 8KV (3:1 GQA, d = 128), non-causal
 * block-diffusion attention over 16-token blocks with a 4096-token sliding window, NeoX RoPE on
 * layers 0..3 and NoPE on layer 4, 4-tap grouped dynamic convolutions (group = 16, coef = 1536),
 * and a rank-256 top-32 candidate selector walked on the host (rf_dflash_walk.h).
 *
 * Captures NemoChonk's exact `block_readout` taps at layers [0, 10, 19, 29, 39] (normed next-
 * block attention input for 0/10/19/29, final head readout norm for 39), fuses them through
 * `fc` + `hidden_norm`, and injects per-layer K/V into 5 fixed SWA KV rings (4224 slots).
 * Shares the trunk's `token_embd.weight` and `output.weight`.
 */

#include "rf_dflash_walk.h"
#include "rf_nemochonk.h"
#include "rf_quant.h"
#include "rf_safetensors.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_NEMOCHONK_DFLASH_LAYERS = 5,
    RF_NEMOCHONK_DFLASH_TARGETS = 5,
    RF_NEMOCHONK_DFLASH_FEATURES = RF_NEMOCHONK_DFLASH_TARGETS * RF_NEMOCHONK_HIDDEN, /* 15360 */
    RF_NEMOCHONK_DFLASH_HEADS = 24,
    RF_NEMOCHONK_DFLASH_KV_HEADS = 8,
    RF_NEMOCHONK_DFLASH_HEAD_DIM = 128,
    RF_NEMOCHONK_DFLASH_Q = RF_NEMOCHONK_DFLASH_HEADS * RF_NEMOCHONK_DFLASH_HEAD_DIM,     /* 3072 */
    RF_NEMOCHONK_DFLASH_KV = RF_NEMOCHONK_DFLASH_KV_HEADS * RF_NEMOCHONK_DFLASH_HEAD_DIM, /* 1024 */
    RF_NEMOCHONK_DFLASH_FF = 12288,
    RF_NEMOCHONK_DFLASH_BLOCK = 16,    /* 1 anchor + 15 mask tokens */
    RF_NEMOCHONK_DFLASH_WINDOW = 4096, /* SWA window */
    RF_NEMOCHONK_DFLASH_RING = 4224,   /* SWA ring capacity (>= WINDOW + BLOCK, mult of 128) */
    RF_NEMOCHONK_DFLASH_TAPS = 4,      /* 4-tap grouped dynamic causal conv */
    RF_NEMOCHONK_DFLASH_GROUP = 16,
    RF_NEMOCHONK_DFLASH_COEF = 2 * RF_NEMOCHONK_DFLASH_TAPS *
        (RF_NEMOCHONK_HIDDEN / RF_NEMOCHONK_DFLASH_GROUP), /* 1536 */
    RF_NEMOCHONK_DFLASH_RANK = RF_DFLASH_RANK_MAX,         /* 256 */
    RF_NEMOCHONK_DFLASH_TOP_K = 32,
};

struct rf_dflash_mat {
    struct rf_weight w;
    float scale; /* per-tensor output scale for NVFP4 (0.0f means 1.0f) */
};

struct rf_nemochonk_dflash_layer {
    const float *attn_norm; /* RF_NEMOCHONK_HIDDEN */
    const float *ffn_norm;  /* RF_NEMOCHONK_HIDDEN */
    const float *q_norm;    /* RF_NEMOCHONK_DFLASH_HEAD_DIM */
    const float *k_norm;    /* RF_NEMOCHONK_DFLASH_HEAD_DIM */

    struct rf_dflash_mat q;    /* 3072 -> 3072 */
    struct rf_dflash_mat k;    /* 3072 -> 1024 */
    struct rf_dflash_mat v;    /* 3072 -> 1024 */
    struct rf_dflash_mat o;    /* 3072 -> 3072 */
    struct rf_dflash_mat gate; /* 3072 -> 12288 */
    struct rf_dflash_mat up;   /* 3072 -> 12288 */
    struct rf_dflash_mat down; /* 12288 -> 3072 */

    struct rf_dflash_mat attn_conv; /* 3072 -> 1536 */
    struct rf_dflash_mat ffn_conv;  /* 3072 -> 1536 */
    const float *attn_conv_base;    /* [2][4][3072] F32 */
    const float *ffn_conv_base;     /* [2][4][3072] F32 */
    bool no_rope;                   /* true for layer 4 (NoPE) */
};

struct rf_nemochonk_dflash {
    struct rf_safetensors st; /* mapped safetensors (keeps selector codebooks on host) */
    uint8_t *device;          /* device allocation for all matmuls, norms, conv bases */
    size_t device_size;

    float rms_eps;
    float rope_base;
    int32_t mask_token;
    uint32_t targets[RF_NEMOCHONK_DFLASH_TARGETS];

    struct rf_dflash_mat fc;         /* 15360 -> 3072 */
    const float *enc_norm;           /* 3072 (hidden_norm) */
    const float *out_norm;           /* 3072 (norm) */
    struct rf_dflash_mat sel_hidden; /* 3072 -> 256 */

    /* Host-mapped BF16 selector codebooks: RF_NEMOCHONK_VOCAB rows of RF_NEMOCHONK_DFLASH_RANK. */
    const uint8_t *sel_prev;
    const uint8_t *sel_next;
    enum rf_qtype sel_type;

    struct rf_nemochonk_dflash_layer layers[RF_NEMOCHONK_DFLASH_LAYERS];
};

/*
 * Loads a NemoChonk DFlash2 drafter from a HuggingFace safetensors directory (`config.json` +
 * `model.safetensors`). Returns false with an error message on failure.
 */
[[nodiscard]] bool rf_nemochonk_dflash_load(const char *dir, struct rf_nemochonk_dflash **out,
                                            char *error, size_t error_size);

void rf_nemochonk_dflash_free(struct rf_nemochonk_dflash *d);

#endif

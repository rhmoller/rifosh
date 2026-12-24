#ifndef RF_MUSE_H
#define RF_MUSE_H

/*
 * Muse Glimmer 1.5 30B (GGUF architecture "muse-glimmer",
 * notes/2026-12-22-muse-glimmer-plan.md): 52 dense layers, hidden 6656, SwiGLU 19968, 32Q /
 * 2KV (16:1 GQA, d = 128), 3:1 sliding-window (2048, interleaved NORM RoPE) / global (NoPE)
 * pattern, pre+post RMSNorms (f_norm_rms_eps and 1e-8f), attention output gate, logit scaling
 * and final logit tanh softcapping.
 *
 * Supports native NVFP4 (including optional per-tensor `.scale` tensors from lossless ModelOpt
 * GGUFs), Q4_K, Q6_K, Q8_0 and BF16 weights. `token_embd.weight` stays in the file mapping and
 * is gathered on the host.
 */

#include "rf_exl3.h"
#include "rf_gguf.h"
#include "rf_safetensors.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_MUSE_LAYERS = 52,
    RF_MUSE_HIDDEN = 6656,
    RF_MUSE_FF = 19968,
    RF_MUSE_HEADS = 32,
    RF_MUSE_KV_HEADS = 2,
    RF_MUSE_HEAD_DIM = 128,
    RF_MUSE_Q = RF_MUSE_HEADS * RF_MUSE_HEAD_DIM,     /* 4096 */
    RF_MUSE_KV = RF_MUSE_KV_HEADS * RF_MUSE_HEAD_DIM, /* 256 */
    RF_MUSE_VOCAB = 202048,
    RF_MUSE_SWA_WINDOW = 2048,
    RF_MUSE_SWA_EVERY = 4, /* il % 4 == 3: Global (13 layers); else SWA (39 layers) */
    RF_MUSE_GLOBAL_LAYERS = RF_MUSE_LAYERS / RF_MUSE_SWA_EVERY,  /* 13 */
    RF_MUSE_SWA_LAYERS = RF_MUSE_LAYERS - RF_MUSE_GLOBAL_LAYERS, /* 39 */
};

/* A linear weight matrix (GGUF block-quantized or HF EXL3) plus optional scalar scale. */
struct rf_muse_weight {
    struct rf_weight w;
    float scale;
    struct rf_exl3_weight exl3;
    bool is_exl3;
};

struct rf_muse_layer {
    bool is_swa;     /* true: 2048 SWA + NORM RoPE; false: Global NoPE */
    uint32_t kv_idx; /* 0..38 for SWA layers, 0..12 for Global layers */

    const float *attn_norm;      /* RF_MUSE_HIDDEN */
    const float *attn_q_norm;    /* RF_MUSE_HEAD_DIM (with qk_scale_factor folded) */
    const float *attn_k_norm;    /* RF_MUSE_HEAD_DIM */
    const float *attn_post_norm; /* RF_MUSE_HIDDEN (applied with eps = 1e-8f) */
    const float *ffn_norm;       /* RF_MUSE_HIDDEN */
    const float *ffn_post_norm;  /* RF_MUSE_HIDDEN (applied with eps = 1e-8f) */

    struct rf_muse_weight wq;       /* 6656 -> 4096 */
    struct rf_muse_weight wk;       /* 6656 -> 256 */
    struct rf_muse_weight wv;       /* 6656 -> 256 */
    struct rf_muse_weight wgate;    /* 6656 -> 4096 */
    struct rf_muse_weight wo;       /* 4096 -> 6656 */
    struct rf_muse_weight ffn_gate; /* 6656 -> 19968 */
    struct rf_muse_weight ffn_up;   /* 6656 -> 19968 */
    struct rf_muse_weight ffn_down; /* 19968 -> 6656 */
};

struct rf_muse_dflash;

struct rf_muse_model {
    struct rf_gguf gguf;
    struct rf_safetensors st;
    bool is_exl3;
    bool neox_rope;
    int32_t eos_token_id;
    uint8_t *device;
    size_t device_size;

    float rms_eps;
    float post_norm_eps;
    float rope_base;
    float logit_scale;
    float final_logit_softcap;
    uint32_t swa_window;

    /* Host-mapped token embeddings (any supported qtype, e.g. Q8_0 / Q4_K / Q6_K). */
    const uint8_t *token_embd;
    enum rf_qtype token_embd_type;

    const float *output_norm;     /* RF_MUSE_HIDDEN */
    struct rf_muse_weight output; /* 6656 -> RF_MUSE_VOCAB */
    struct rf_muse_layer layers[RF_MUSE_LAYERS];

    struct rf_muse_dflash *dflash; /* optional DFlash-2 drafter */
};

[[nodiscard]] bool rf_muse_load(const char *path, struct rf_muse_model **out, char *error,
                                size_t error_size);

[[nodiscard]] bool rf_muse_load_dflash(struct rf_muse_model *m, const char *path, char *error,
                                       size_t error_size);

void rf_muse_free(struct rf_muse_model *m);

#endif

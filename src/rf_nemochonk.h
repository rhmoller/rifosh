#ifndef RF_NEMOCHONK_H
#define RF_NEMOCHONK_H

/*
 * NemoChonk Nano 95B-A7B (GGUF architecture "nemochonk", notes/2026-12-17-nemochonk-nano-plan.md):
 * the model file, checked against the shapes below and copied to the device, except the token
 * embeddings, which stay in the mapping and are read a row a token on the host.
 *
 * 40 blocks. Each block has a token mixer, GDP (a delta rule of three updates a token) or MQA
 * attention, by the file's head_count_kv. Then it has one of three things: no FFN, a dense
 * ReLU^2 FFN, or the latent MoE (512 MXFP4 experts in a 768-wide latent, top 10, and a shared
 * expert). Every block reads and writes 3 residual streams through fixed weights (wide
 * residuals).
 *
 * The MTP drafter is a file of its own (llama.cpp's convert_hf_to_gguf.py --mtp): block 40, an
 * MQA and latent MoE block on a plain residual, and the token's embedding and the model's
 * last hidden state joined in front of it (rf_nemochonk_load_drafter).
 */

#include "rf_gguf.h"
#include "rf_nemochonk_ops.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_NEMOCHONK_LAYERS = 40,
    RF_NEMOCHONK_HIDDEN = 3072,
    RF_NEMOCHONK_VOCAB = 262144,
    RF_NEMOCHONK_STREAMS = 3, /* residual streams */

    /* MQA attention: one KV head, no position encoding */
    RF_NEMOCHONK_HEADS = 16,
    RF_NEMOCHONK_HEAD_DIM = 256,
    RF_NEMOCHONK_INDEXER_HEADS = 4,
    RF_NEMOCHONK_INDEXER_DIM = 128,
    RF_NEMOCHONK_INDEXER_TOP_K = 2048,

    /* GDP: per head a 128-row state, values of 64, three delta updates a token */
    RF_NEMOCHONK_SSM_HEADS = 24,
    RF_NEMOCHONK_SSM_DIM = 128,
    RF_NEMOCHONK_SSM_VALUE = 64,
    RF_NEMOCHONK_SSM_STEPS = 3,
    RF_NEMOCHONK_SSM_CONV = 4,
    RF_NEMOCHONK_SSM_Q = RF_NEMOCHONK_SSM_HEADS * RF_NEMOCHONK_SSM_DIM,       /* 3072 */
    RF_NEMOCHONK_SSM_K = RF_NEMOCHONK_SSM_STEPS * RF_NEMOCHONK_SSM_Q,         /* 9216 */
    RF_NEMOCHONK_SSM_INNER = RF_NEMOCHONK_SSM_HEADS * RF_NEMOCHONK_SSM_VALUE, /* 1536 */
    RF_NEMOCHONK_SSM_V = RF_NEMOCHONK_SSM_STEPS * RF_NEMOCHONK_SSM_INNER,     /* 4608 */
    RF_NEMOCHONK_SSM_CHANNELS = RF_NEMOCHONK_SSM_Q + RF_NEMOCHONK_SSM_K +
        RF_NEMOCHONK_SSM_V, /* 16896 */

    /* FFNs: ReLU^2 with the input clamped by RF_NEMOCHONK_RELU_CLAMP * tanh(x / it) */
    RF_NEMOCHONK_DENSE_FF = 12288,
    RF_NEMOCHONK_EXPERTS = 512,
    RF_NEMOCHONK_EXPERTS_USED = 10,
    RF_NEMOCHONK_EXPERT_FF = 4096,
    RF_NEMOCHONK_LATENT = 768,
    RF_NEMOCHONK_RELU_CLAMP = 16,
};

enum rf_nemochonk_ffn {
    RF_NEMOCHONK_FFN_NONE,
    RF_NEMOCHONK_FFN_DENSE,
    RF_NEMOCHONK_FFN_MOE,
};

/* A block's wide-residual weights for one of its sublayers: the read (a weight per stream),
 * the write (the same) and the 3 x 3 mix (F16, row r is output stream r's). */
struct rf_nemochonk_hc {
    const float *read;
    const float *write;
    const uint16_t *mix;
};

/* One block. Float vectors are device pointers. */
struct rf_nemochonk_layer {
    bool attention; /* MQA; otherwise GDP */
    enum rf_nemochonk_ffn ffn;
    const float *attn_norm; /* HIDDEN */
    struct rf_nemochonk_hc hc_attn;

    /* the token mixer: q, k, v and o are both kinds' */
    struct rf_weight q, k, v, o; /* Q8_0 */

    /* GDP */
    struct rf_weight gate;  /* HIDDEN -> SSM_INNER */
    struct rf_weight alpha; /* HIDDEN -> SSM_HEADS */
    struct rf_weight beta;  /* HIDDEN -> SSM_STEPS x SSM_HEADS */
    const uint8_t *q3_q;    /* 3.50-bpw Q3_A copy of q, k, v, gate for decode/verify (or null) */
    const uint8_t *q3_k;
    const uint8_t *q3_v;
    const uint8_t *q3_gate;
    const float *ssm_conv; /* SSM_CHANNELS x 4 (tap fastest) */
    const float *ssm_a;    /* SSM_HEADS */
    const float *ssm_dt;   /* SSM_HEADS */
    const float *ssm_norm; /* SSM_INNER */

    /* MQA's indexer (DSA): loaded and checked, not used yet (dense attention) */
    struct rf_weight index_q, index_k, index_proj;
    const float *index_q_norm, *index_q_bias; /* HIDDEN */
    const float *index_k_norm, *index_k_bias; /* INDEXER_DIM */

    /* the FFN, if any */
    const float *ffn_norm; /* HIDDEN */
    struct rf_nemochonk_hc hc_ffn;
    struct rf_weight up, down;              /* the dense FFN's, or the MoE's shared expert's */
    struct rf_nemochonk_col_q8 down_col;    /* column-major Q8_0 copy of down (qs null if none) */
    struct rf_nemochonk_col_q4k down_col4k; /* lossless column-major Q4_K copy of down */

    /* MoE: the router and the latent down projection read the streams before the mixer */
    const float *hc_moe_read;    /* STREAMS */
    const float *pre_exp_norm;   /* HIDDEN */
    struct rf_weight router;     /* F32, HIDDEN -> EXPERTS */
    const uint16_t *router_bf16; /* BF16 copy of router when all F32 values are exact BF16 */
    const float *router_bias;    /* EXPERTS */
    struct rf_weight latent_down, latent_up;
    const float *routed_norm;                /* LATENT */
    struct rf_weight up_exps, down_exps;     /* MXFP4, per expert */
    struct rf_nemochonk_up_screen up_screen; /* RaBitQ 1+2-bit pre-ReLU^2 screen on up_exps */
    bool down_exps_paired;                   /* down_exps repacked in-place to pair-plane MXFP4 */
};

/* The MTP drafter's own tensors, on the device; its file's token_embd and output are the
 * model's (checked) and stay unread. */
struct rf_nemochonk_mtp {
    struct rf_gguf gguf; /* the mapped file */
    uint8_t *device;     /* its tensors, on the device */
    size_t device_size;
    uint16_t *routers_bf16;          /* BF16 router allocation (null if not exact BF16) */
    void *col_device;                /* column-major Q8_0 down_shexp (null if none) */
    void *up_screen_device;          /* RaBitQ 1+2-bit up_exps screen on block 40 (null if none) */
    struct rf_nemochonk_layer layer; /* MQA and the latent MoE; no wide residual */
    const float *enorm;              /* HIDDEN: the token's embedding's norm */
    const float *hnorm;              /* HIDDEN: the model's hidden state's */
    const float *head_norm;          /* HIDDEN: before the output */
    struct rf_weight eh_proj;        /* Q8_0, (embedding, hidden state) 2 HIDDEN -> HIDDEN */
};

struct rf_nemochonk_model {
    struct rf_gguf gguf; /* the mapped file */
    uint8_t *device;     /* the tensors copied, on the device */
    size_t device_size;
    uint16_t *routers_bf16; /* BF16 routers allocation (null if none are exact BF16) */

    float rms_eps;
    float norm_eps; /* the indexer's layer norms */
    float expert_scale;
    bool bias_on_logits; /* the router's bias is added to the logits, not the scores */

    const uint8_t *token_embd;     /* host, in the mapping: VOCAB rows of HIDDEN */
    enum rf_qtype token_embd_type; /* RF_Q8_0, RF_Q4_K or RF_Q6_K */
    const float *hc_head_read;     /* STREAMS */
    const float *output_norm;      /* HIDDEN */
    struct rf_weight output;       /* Q8_0 / Q6_K / Q4_K, HIDDEN -> VOCAB */
    void *screen_device;           /* RaBitQ rotated LM-head screen table (null if unsupported) */
    struct rf_nemochonk_screen screen;
    void *sign_device; /* 1,536-col 1-bit sign shortlist on output (shared by MTP and DFlash2) */
    struct rf_nemochonk_sign_head sign_head;
    void *col_device;       /* column-major Q8_0 dense_down + down_shexp across layers */
    void *up_screen_device; /* RaBitQ 1+2-bit up_exps screen tables across MoE layers */
    void *gdp_q3_device;    /* 3.50-bpw Q3_A copies of GDP q, k, v, gate across GDP layers */
    bool has_screen;
    bool has_sign_head;
    bool has_up_screen;
    bool has_gdp_q3;
    struct rf_nemochonk_layer layers[RF_NEMOCHONK_LAYERS];
    struct rf_nemochonk_mtp *mtp;       /* rf_nemochonk_load_drafter's (MTP GGUF), or null */
    struct rf_nemochonk_dflash *dflash; /* rf_nemochonk_load_drafter's (DFlash2), or null */
};

/*
 * Maps the file, checks it, and copies its tensors to the device. On failure returns false
 * with a message in error (if not null) and *out untouched. One file: a split model is merged
 * first (llama-gguf-split --merge).
 */
[[nodiscard]] bool rf_nemochonk_load(const char *path, struct rf_nemochonk_model **out, char *error,
                                     size_t error_size);

/*
 * Loads the MTP drafter's file for the model: checked against the model's shapes, its block's
 * tensors copied to the device. False with a message in error on failure, and the model has
 * no drafter.
 */
[[nodiscard]] bool rf_nemochonk_load_drafter(struct rf_nemochonk_model *model, const char *path,
                                             char *error, size_t error_size);

/* Frees the model and its drafter. */
void rf_nemochonk_free(struct rf_nemochonk_model *model);

#endif

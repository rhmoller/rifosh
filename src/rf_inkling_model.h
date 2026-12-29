#ifndef RF_INKLING_MODEL_H
#define RF_INKLING_MODEL_H

/*
 * Inkling 2 Mini, loaded for the GPU: the GGUF file mapped on the host, its whole data section
 * copied to device memory, and every tensor the forward pass needs looked up and checked
 * against the shapes LEARNINGS.md 2 gives. Layout and hyperparameters are those of the stock
 * Inkling-2-Mini GGUF (architecture inkling2_loop); anything else is refused.
 */

#include "rf_exl3.h"
#include "rf_gguf.h"
#include "rf_quant.h"
#include "rf_safetensors.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_INKLING_HIDDEN = 2304,
    RF_INKLING_LAYERS = 24,
    RF_INKLING_BLOCK = 6, /* attn_res.block_size: a new residual stream every 6 layers */
    RF_INKLING_CORE_FIRST = 6,
    RF_INKLING_CORE_END = 18,
    RF_INKLING_PASSES = 3,
    RF_INKLING_VISITS = 48,
    RF_INKLING_HEADS = 24,
    RF_INKLING_HEADS_KV = 8,
    RF_INKLING_HEAD_SIZE = 128,
    RF_INKLING_Q_WIDTH = RF_INKLING_HEADS * RF_INKLING_HEAD_SIZE,     /* 3072 */
    RF_INKLING_KV_WIDTH = RF_INKLING_HEADS_KV * RF_INKLING_HEAD_SIZE, /* 1024 */
    RF_INKLING_REL = 16,                                              /* relative_length */
    RF_INKLING_REL_EXTENT = 1024,
    RF_INKLING_WINDOW = 1024,
    RF_INKLING_CONV = 4,
    RF_INKLING_CONV_CHANNELS = 2 * RF_INKLING_KV_WIDTH + 2 * RF_INKLING_HIDDEN, /* 6656 */
    RF_INKLING_EXPERTS = 128,
    RF_INKLING_EXPERTS_USED = 8,
    RF_INKLING_EXPERT_FF = 1152,
    RF_INKLING_LOOP_RANK = 64,
    RF_INKLING_LOOP_CONTROLS = 4, /* q, k, v, ffn */
    RF_INKLING_VOCAB_PADDED = 201024,
    RF_INKLING_VOCAB = 200058,
};

enum {
    RF_INKLING_CTRL_NARROW = 3, /* q, k, v */
    RF_INKLING_CTRL_GAIN_AT = RF_INKLING_LOOP_RANK * 2 * RF_INKLING_HIDDEN,
    RF_INKLING_CTRL_FORGET_AT = RF_INKLING_CTRL_GAIN_AT + RF_INKLING_HIDDEN * RF_INKLING_LOOP_RANK,
    RF_INKLING_CTRL_WEIGHTS = RF_INKLING_CTRL_FORGET_AT + RF_INKLING_HIDDEN * RF_INKLING_LOOP_RANK
};

/* One physical layer. Float vectors are device pointers. */
struct rf_inkling_layer {
    bool global; /* full attention (layers 5, 11, 17, 23), else a 1024-token window */

    /* Attention inputs: one depth-mix query column on window layers, three (Q, K, V) on
     * global ones; null on layer 0. */
    const float *attn_res_query;
    uint32_t attn_res_columns;
    const float *attn_norm;                /* window layers */
    const float *q_norm, *k_norm, *v_norm; /* global layers */

    struct rf_weight q, k, v, out, gate, rel, sink;
    struct rf_exl3_weight exl3_q, exl3_k, exl3_v, exl3_out, exl3_gate, exl3_rel;
    struct rf_weight k_conv_proj, v_conv_proj;   /* global layers: dynamic conv taps */
    const float *q_clip;                         /* 128 x 24 */
    const float *rel_bias;                       /* 16 x 1024 */
    const float *rel_clip;                       /* 16 x 24 */
    const float *k_conv, *v_conv;                /* 4 x 1024 */
    const float *attn_post_conv, *ffn_post_conv; /* 4 x 2304 */

    const float *ffn_res_query;
    const float *ffn_norm;
    struct rf_weight router;  /* F32, 128 x 2304 */
    const float *router_bias; /* exp_probs_b, 128 */
    struct rf_weight gate_up; /* Q4_K, per expert 2304 x 2304 */
    struct rf_weight down;    /* Q8_0 or Q5_0, per expert 2304 x 1152 */
    size_t gate_up_stride;    /* bytes per expert */
    size_t down_stride;
    struct rf_exl3_moe_weights exl3_moe_gate, exl3_moe_up, exl3_moe_down;

    /* Core layers (6..17) only. */
    const float *msg_query;                                 /* 2304 x 4 */
    struct rf_weight ctrl_down[RF_INKLING_LOOP_CONTROLS];   /* F32, 64 x 4608 */
    struct rf_weight ctrl_gain[RF_INKLING_LOOP_CONTROLS];   /* F32, 2304 x 64 */
    struct rf_weight ctrl_forget[RF_INKLING_LOOP_CONTROLS]; /* F32, 2304 x 64 */
    /* The down, gain and forget of q's, k's and v's controllers (which share a launch, and
     * wait for memory there) as BF16, one after another (RF_INKLING_CTRL_GAIN_AT,
     * RF_INKLING_CTRL_FORGET_AT), when every weight of the three controllers is a BF16 value, as
     * the files' are: the same sums from half the bytes. All three, or all null. */
    const uint16_t *ctrl_bf16[RF_INKLING_CTRL_NARROW];
};

struct rf_inkling_model {
    struct rf_gguf gguf;      /* the mapped GGUF file (empty when is_exl3) */
    struct rf_safetensors st; /* mapped safetensors shards (when is_exl3) */
    bool is_exl3;
    uint8_t *device; /* the data section, on the device */
    size_t device_size;
    uint16_t *narrow; /* the layers' BF16 copies (ctrl_bf16), on the device; or null */

    float rms_eps;
    float qk_clip;
    float rel_clip;
    float log_scale_floor;
    float log_scale_alpha;
    float situ_beta;
    float situ_linear_beta;
    float expert_weights_scale;
    float logit_softcap;

    const uint8_t *token_embd; /* host (in the mapping): Q4_K, 201024 rows of 2304 */
    const uint16_t *exl3_embd; /* host (in st): I16 ring trellis, 201024 rows */
    float *exl3_embd_signs;    /* host: float[9 * 256] Hadamard signs for exl3_embd */
    uint8_t exl3_embd_bits;    /* 1..8 */
    const float *token_embd_norm;
    const float *output_res_query;
    const float *output_norm;
    struct rf_weight output;           /* Q6_K, 201024 x 2304 */
    struct rf_exl3_weight exl3_output; /* EXL3, 201024 x 2304 (n_pad = 201088) */
    void *screen_device;               /* RaBitQ LM-head screen storage (or null) */
    struct rf_lm_screen screen;
    bool has_screen;
    struct rf_inkling_layer layers[RF_INKLING_LAYERS];
};

/*
 * Maps the file, checks it, and copies its tensors to the device. On failure returns false
 * with a message in error (if not null) and *out untouched.
 */
[[nodiscard]] bool rf_inkling_model_load(const char *path, struct rf_inkling_model **out,
                                         char *error, size_t error_size);

void rf_inkling_model_free(struct rf_inkling_model *model);

#endif

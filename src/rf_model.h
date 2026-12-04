#ifndef RF_MODEL_H
#define RF_MODEL_H

/*
 * Inkling 2 Mini, loaded for the GPU: the GGUF file mapped on the host, its whole data section
 * copied to device memory, and every tensor the forward pass needs looked up and checked
 * against the shapes LEARNINGS.md 2 gives. Layout and hyperparameters are those of the stock
 * Inkling-2-Mini GGUF (architecture inkling2_loop); anything else is refused.
 */

#include "rf_gguf.h"
#include "rf_quant.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_HIDDEN = 2304,
    RF_LAYERS = 24,
    RF_BLOCK = 6, /* attn_res.block_size: a new residual stream every 6 layers */
    RF_CORE_FIRST = 6,
    RF_CORE_END = 18,
    RF_PASSES = 3,
    RF_VISITS = 48,
    RF_HEADS = 24,
    RF_HEADS_KV = 8,
    RF_HEAD_SIZE = 128,
    RF_Q_WIDTH = RF_HEADS * RF_HEAD_SIZE,     /* 3072 */
    RF_KV_WIDTH = RF_HEADS_KV * RF_HEAD_SIZE, /* 1024 */
    RF_REL = 16,                              /* relative_length */
    RF_REL_EXTENT = 1024,
    RF_WINDOW = 1024,
    RF_CONV = 4,
    RF_CONV_CHANNELS = 2 * RF_KV_WIDTH + 2 * RF_HIDDEN, /* 6656 */
    RF_EXPERTS = 128,
    RF_EXPERTS_USED = 8,
    RF_EXPERT_FF = 1152,
    RF_LOOP_RANK = 64,
    RF_LOOP_CONTROLS = 4, /* q, k, v, ffn */
    RF_VOCAB_PADDED = 201024,
    RF_VOCAB = 200058,
};

/* A weight matrix of `rows` rows of k, on the device. */
struct rf_weight {
    const uint8_t *data;
    enum rf_qtype type;
    uint32_t rows;
    uint32_t k;
};

/* One physical layer. Float vectors are device pointers. */
struct rf_layer {
    bool global; /* full attention (layers 5, 11, 17, 23), else a 1024-token window */

    /* Attention inputs: one depth-mix query column on window layers, three (Q, K, V) on
     * global ones; null on layer 0. */
    const float *attn_res_query;
    uint32_t attn_res_columns;
    const float *attn_norm;                /* window layers */
    const float *q_norm, *k_norm, *v_norm; /* global layers */

    struct rf_weight q, k, v, out, gate, rel, sink;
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

    /* Core layers (6..17) only. */
    const float *msg_query;                         /* 2304 x 4 */
    struct rf_weight ctrl_down[RF_LOOP_CONTROLS];   /* F32, 64 x 4608 */
    struct rf_weight ctrl_gain[RF_LOOP_CONTROLS];   /* F32, 2304 x 64 */
    struct rf_weight ctrl_forget[RF_LOOP_CONTROLS]; /* F32, 2304 x 64 */
};

struct rf_model {
    struct rf_gguf gguf; /* the mapped file */
    uint8_t *device;     /* the data section, on the device */
    size_t device_size;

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
    const float *token_embd_norm;
    const float *output_res_query;
    const float *output_norm;
    struct rf_weight output; /* Q6_K, 201024 x 2304 */
    struct rf_layer layers[RF_LAYERS];
};

/*
 * Maps the file, checks it, and copies its tensors to the device. On failure returns false
 * with a message in error (if not null) and *out untouched.
 */
[[nodiscard]] bool rf_model_load(const char *path, struct rf_model **out, char *error,
                                 size_t error_size);

void rf_model_free(struct rf_model *model);

#endif

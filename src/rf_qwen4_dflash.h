#ifndef RF_QWEN4_DFLASH_H
#define RF_QWEN4_DFLASH_H

/*
 * The DFlash2 drafter for Qwen4 35B-A3B (GGUF architecture "dflash" with a candidate
 * selector, notes/2026-12-10-dflash2.md): its file, checked against the shapes below and copied
 * to the device. The selector's greedy walk runs on the host (rf_dflash_walk.h).
 *
 * The drafter is a small transformer of its own (RF_QWEN4_DFLASH_LAYERS layers). It reads the
 * model through an attention cache: each token the model takes leaves keys and values there,
 * made from the model's mixed reads at RF_QWEN4_DFLASH_TARGETS of its layers. A block of the
 * next token and RF_QWEN4_DFLASH_BLOCK - 1 mask tokens then gives, in one pass, logits for
 * each of the positions after it. The selector picks among the RF_QWEN4_DFLASH_TOP_K most
 * likely tokens of each position, given the token picked before it. It embeds tokens and
 * makes logits with the model's own tables.
 */

#include "rf_dflash_walk.h"
#include "rf_gguf.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_QWEN4_DFLASH_LAYERS = 5,
    RF_QWEN4_DFLASH_TARGETS = 5, /* the model's layers it reads */
    RF_QWEN4_DFLASH_FEATURES = RF_QWEN4_DFLASH_TARGETS * RF_QWEN4_HIDDEN,
    RF_QWEN4_DFLASH_HEADS = 16,
    RF_QWEN4_DFLASH_KV_HEADS = 2,
    RF_QWEN4_DFLASH_HEAD_DIM = 128,
    RF_QWEN4_DFLASH_Q = RF_QWEN4_DFLASH_HEADS * RF_QWEN4_DFLASH_HEAD_DIM,     /* 2048 */
    RF_QWEN4_DFLASH_KV = RF_QWEN4_DFLASH_KV_HEADS * RF_QWEN4_DFLASH_HEAD_DIM, /* 256 */
    RF_QWEN4_DFLASH_FF = 6144,
    RF_QWEN4_DFLASH_BLOCK = 8,     /* the next token and 7 masks */
    RF_QWEN4_DFLASH_WINDOW = 2048, /* positions a query sees, its own included */
    /* the convolutions: 2 taps (a position and the one before it in the block), the weights
     * of a channel its own base plus what the position gives its group of 16 channels */
    RF_QWEN4_DFLASH_TAPS = 2,
    RF_QWEN4_DFLASH_GROUP = 16,
    RF_QWEN4_DFLASH_COEF = 2 * RF_QWEN4_DFLASH_TAPS * (RF_QWEN4_HIDDEN / RF_QWEN4_DFLASH_GROUP),
    RF_QWEN4_DFLASH_RANK = RF_DFLASH_RANK_MAX,
    RF_QWEN4_DFLASH_TOP_K = RF_DFLASH_TOP_K_MAX,
};

/* One layer. Float vectors are device pointers. */
struct rf_qwen4_dflash_layer {
    const float *attn_norm, *ffn_norm; /* RF_QWEN4_HIDDEN */
    const float *q_norm, *k_norm;      /* RF_QWEN4_DFLASH_HEAD_DIM */
    struct rf_weight q, o;             /* 2048 -> 2048 */
    struct rf_weight k, v;             /* 2048 -> RF_QWEN4_DFLASH_KV */
    struct rf_weight gate, up;         /* 2048 -> RF_QWEN4_DFLASH_FF */
    struct rf_weight down;             /* RF_QWEN4_DFLASH_FF -> 2048 */
    /* the convolutions before and after the attention and the feed-forward: what a position
     * gives its groups (RF_QWEN4_DFLASH_COEF: [side][tap][group]), and the channels' bases
     * (2 x RF_QWEN4_DFLASH_TAPS x RF_QWEN4_HIDDEN: [side][tap][channel]); side 0 is before */
    struct rf_weight attn_conv, ffn_conv;
    const float *attn_conv_base, *ffn_conv_base;
};

struct rf_qwen4_dflash {
    struct rf_gguf gguf; /* the mapped file */
    uint8_t *device;     /* its tensors, on the device */
    size_t device_size;

    float rms_eps;
    float rope_base;
    int32_t mask_token;
    /* the model's layers whose token mixer's mixed read ("hc_mixed") it takes, ascending */
    uint32_t targets[RF_QWEN4_DFLASH_TARGETS];

    struct rf_weight fc;         /* RF_QWEN4_DFLASH_FEATURES -> 2048 */
    const float *enc_norm;       /* 2048: of fc's output */
    const float *out_norm;       /* 2048: of the last layer's */
    struct rf_weight sel_hidden; /* 2048 -> RF_QWEN4_DFLASH_RANK: a position's gate */
    /* the selector's tables, host, in the mapping: a row of RF_QWEN4_DFLASH_RANK a token */
    const uint8_t *sel_prev, *sel_next;
    enum rf_qtype sel_type;
    struct rf_qwen4_dflash_layer layers[RF_QWEN4_DFLASH_LAYERS];
};

/*
 * Loads the drafter's file for the model: onto the device, but the selector's two tables.
 * False with a message, the model unchanged, if it is not a DFlash2 drafter for this model or
 * the model has a drafter already.
 */
[[nodiscard]] bool rf_qwen4_dflash_load(struct rf_qwen4_model *m, const char *path, char *error,
                                        size_t error_size);

/* Frees the model's DFlash2 drafter, if it has one. */
void rf_qwen4_dflash_free(struct rf_qwen4_model *m);

#endif

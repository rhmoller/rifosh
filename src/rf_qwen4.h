#ifndef RF_QWEN4_H
#define RF_QWEN4_H

/*
 * Qwen4 35B-A3B (GGUF architecture "qwen4exp", notes/2026-12-05-qwen4.md): the model file,
 * checked against the shapes below and copied to the device, except the two tables read a few
 * rows a token (the token embeddings and the PLE n-gram table, 14 GiB), which stay in the
 * mapping and are gathered on the host.
 */

#include "rf_exl3.h"
#include "rf_gguf.h"
#include "rf_safetensors.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_QWEN4_LAYERS = 40,
    RF_QWEN4_MTP_LAYER = RF_QWEN4_LAYERS, /* the drafter's block, after the model's */
    RF_QWEN4_HIDDEN = 2048,
    RF_QWEN4_VOCAB = 248320,
    RF_QWEN4_EOS = 248046, /* <|im_end|> */

    /* hyper-connections: RF_QWEN4_HC residual streams of RF_QWEN4_HIDDEN */
    RF_QWEN4_HC = 4,
    RF_QWEN4_HC_WIDTH = RF_QWEN4_HC * RF_QWEN4_HIDDEN,
    RF_QWEN4_HC_RANK = 256,

    /* attention: every RF_QWEN4_ATTENTION_EVERY-th layer (3, 7, ..., 39) */
    RF_QWEN4_ATTENTION_EVERY = 4,
    RF_QWEN4_HEADS = 16,
    RF_QWEN4_KV_HEADS = 2,
    RF_QWEN4_HEAD_DIM = 256,
    RF_QWEN4_ROPE_DIMS = 64,
    RF_QWEN4_INDEXER_HEADS = 4,
    RF_QWEN4_INDEXER_DIM = 128,
    RF_QWEN4_INDEXER_TOP_K = 2048,
    RF_QWEN4_COMPRESS = 4,

    /* Gated DeltaNet: the other layers */
    RF_QWEN4_SSM_DIM = 128,
    RF_QWEN4_SSM_K_HEADS = 16,
    RF_QWEN4_SSM_V_HEADS = 32,
    RF_QWEN4_SSM_CONV = 4,
    RF_QWEN4_SSM_QKV = 2 * RF_QWEN4_SSM_K_HEADS * RF_QWEN4_SSM_DIM +
        RF_QWEN4_SSM_V_HEADS * RF_QWEN4_SSM_DIM,                  /* 8192 */
    RF_QWEN4_SSM_INNER = RF_QWEN4_SSM_V_HEADS * RF_QWEN4_SSM_DIM, /* 4096 */

    /* mixture of experts, every layer */
    RF_QWEN4_EXPERTS = 256,
    RF_QWEN4_EXPERTS_USED = 8,
    RF_QWEN4_EXPERT_FF = 512,
    RF_QWEN4_SHARED_FF = 512,

    /* per-layer n-gram embeddings, before layer RF_QWEN4_PLE_LAYER's mixer */
    RF_QWEN4_PLE_LAYER = 1,
    RF_QWEN4_PLE_NGRAM = 3,
    RF_QWEN4_PLE_HEADS = 16, /* (RF_QWEN4_PLE_NGRAM - 1) n-gram sizes of 8 heads */
    RF_QWEN4_PLE_DIM = 128,
    RF_QWEN4_PLE_CONV = 4,
    RF_QWEN4_PLE_HISTORY = (RF_QWEN4_PLE_CONV - 1) * RF_QWEN4_PLE_NGRAM, /* 9 */
};

/* A hyper-connection mixer: the per-stream norm, the low-rank gate (and the injection). */
struct rf_qwen4_hc {
    const float *norm;     /* RF_QWEN4_HC_WIDTH, already 1 + w */
    struct rf_weight down; /* BF16, RF_QWEN4_HC_WIDTH -> RF_QWEN4_HC_RANK (+ RF_QWEN4_HC) */
    struct rf_weight up;   /* BF16, RF_QWEN4_HC_RANK -> RF_QWEN4_HC_WIDTH */
};

/* One layer. Float vectors are device pointers. */
struct rf_qwen4_layer {
    bool attention; /* full attention; otherwise Gated DeltaNet */
    struct rf_qwen4_hc hc_attn, hc_ffn;

    /* Gated DeltaNet */
    struct rf_weight qkv_gate;      /* 2048 -> 8192 qkv + 4096 z */
    struct rf_exl3_weight exl3_qkv; /* EXL3 2048 -> 8192 */
    struct rf_exl3_weight exl3_z;   /* EXL3 2048 -> 4096 */
    struct rf_weight beta_alpha;    /* BF16, 2048 -> 32 beta + 32 alpha */
    const float *ssm_a;             /* 32 */
    const float *ssm_dt;            /* 32 */
    const float *ssm_conv;          /* 8192 x 4 (tap fastest) */
    const float *ssm_norm;          /* 128 */
    struct rf_weight ssm_out;       /* 4096 -> 2048 */
    struct rf_exl3_weight exl3_ssm_out;

    /* attention */
    struct rf_weight q;    /* 2048 -> 16 x (256 query, 256 gate) */
    struct rf_weight k, v; /* 2048 -> 2 x 256 */
    struct rf_weight o;    /* 4096 -> 2048 */
    struct rf_exl3_weight exl3_q, exl3_k, exl3_v, exl3_o;
    const float *q_norm, *k_norm;             /* 256 */
    struct rf_weight index_q;                 /* BF16, 2048 -> 4 x 128 */
    struct rf_weight index_k;                 /* BF16, 2048 -> 128 */
    struct rf_exl3_weight exl3_index_qk;      /* EXL3, 2048 -> 512 index_q + 128 index_k */
    const float *index_q_norm, *index_k_norm; /* 128 */

    /* MoE */
    struct rf_weight router; /* F32, 2048 -> 256 */
    /* The router's rows and then the shared expert's gate row (shared_router) as BF16, when
     * every weight of both is a BF16 value, as the files' are: the same sums from half the
     * bytes. Null otherwise. */
    const uint16_t *router_bf16;
    struct rf_weight gate_exps; /* Q4_K, per expert 2048 -> 512 */
    struct rf_weight up_exps;   /* Q4_K, per expert 2048 -> 512 */
    struct rf_weight down_exps; /* Q6_K or Q4_K, per expert 512 -> 2048 */
    struct rf_exl3_moe_weights exl3_moe_gate, exl3_moe_up, exl3_moe_down;
    struct rf_weight shared_gate; /* 2048 -> 512 */
    struct rf_weight shared_up;   /* 2048 -> 512 */
    struct rf_weight shared_down; /* 512 -> 2048 */
    struct rf_exl3_weight exl3_shared_gate, exl3_shared_up, exl3_shared_down;
    const float *shared_router; /* 2048: the shared expert's gate */

    /* PLE (layer RF_QWEN4_PLE_LAYER only) */
    struct rf_weight ple_key;                                   /* 2048 -> 8192 */
    struct rf_weight ple_value;                                 /* 2048 -> 2048 */
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv; /* RF_QWEN4_HC_WIDTH */
    const uint16_t *ple_conv;                                   /* BF16, 8192 x 4 (tap fastest) */
};

/*
 * The MTP drafter (llama.cpp's graph_mtp), from its own file: one more layer (attention and
 * MoE, in the model's layers[RF_QWEN4_MTP_LAYER]) on the model's residual and the next
 * token's embedding. Its file carries copies of the model's token_embd.weight and
 * output.weight, which it uses: the published files' are the same bytes (checked once by
 * hash; at load only their shapes and types), so the drafter uses the model's and leaves its
 * own on the disk.
 */
struct rf_qwen4_mtp {
    struct rf_gguf gguf; /* the mapped file */
    uint8_t *device;     /* its block's tensors, on the device */
    size_t device_size;
    uint16_t *router_bf16;      /* its layer's (rf_qwen4_layer), on the device; or null */
    const float *enorm;         /* RF_QWEN4_HIDDEN: the token's embedding's norm */
    const float *hnorm;         /* RF_QWEN4_HC_WIDTH: the residual's, one over the 4 streams */
    struct rf_weight eh_proj;   /* Q4_K, (embedding, a stream of the residual) 4096 -> 2048 */
    struct rf_qwen4_hc hc_head; /* the final mixer (no injection) before the output */
};

struct rf_qwen4_dflash;

struct rf_qwen4_model {
    struct rf_gguf gguf;            /* the mapped GGUF file (empty when is_exl3) */
    struct rf_safetensors st;       /* mapped safetensors model shards (when is_exl3) */
    struct rf_safetensors st_ngram; /* mapped ngram_embedding.safetensors (when is_exl3) */
    bool is_exl3;
    bool has_screen;
    uint8_t *device; /* the tensors copied, on the device */
    size_t device_size;
    uint16_t *routers_bf16; /* the layers' router_bf16, on the device; or null */

    float rms_eps;
    float rope_base;
    uint32_t mrope_sections[3]; /* [t, y, x] pairs for 3D interleaved M-RoPE */

    /* host, in the mapping */
    const uint8_t *token_embd;        /* Q4_K, RF_QWEN4_VOCAB rows of 2048 */
    const uint16_t *exl3_embd;        /* host (in st): I16 ring trellis, RF_QWEN4_VOCAB rows */
    float *exl3_embd_signs;           /* host: float[8 * 256] Hadamard signs for exl3_embd */
    uint8_t exl3_embd_bits;           /* 1..8 */
    const uint8_t *ple_table;         /* Q5_0, rows of RF_QWEN4_PLE_DIM */
    const uint16_t **exl3_ple_shards; /* host pointers into st_ngram for each shard */
    uint32_t exl3_ple_n_shards;
    uint64_t exl3_ple_shard_rows; /* rows per shard (last shard may hold fewer) */
    uint32_t exl3_ple_row_u16;    /* 1 + 128 * bits / 16 */
    uint8_t exl3_ple_bits;        /* 1..8 */
    float *exl3_ple_bias;         /* host: float[RF_QWEN4_PLE_HEADS * RF_QWEN4_PLE_DIM] or null */
    uint64_t ple_rows;
    uint64_t ple_multipliers[RF_QWEN4_PLE_NGRAM];
    uint64_t ple_offsets[RF_QWEN4_PLE_HEADS];
    uint64_t ple_vocab[RF_QWEN4_PLE_HEADS];
    int32_t ple_eos;         /* cuts the n-gram window */
    int32_t ple_image_token; /* hashed on image embedding positions (fallback: ple_eos) */

    struct rf_qwen4_hc hc_head;        /* the final mixer, the output norm (no injection) */
    struct rf_weight output;           /* Q6_K, 2048 -> RF_QWEN4_VOCAB */
    struct rf_exl3_weight exl3_output; /* EXL3, 2048 -> RF_QWEN4_VOCAB */
    void *screen_device;               /* RaBitQ LM-head screen storage (or null) */
    struct rf_lm_screen screen;
    struct rf_qwen4_layer layers[RF_QWEN4_LAYERS + 1]; /* the last the MTP drafter's, if loaded */
    /* its drafter, one of the two or neither */
    struct rf_qwen4_mtp *mtp;
    struct rf_qwen4_dflash *dflash; /* rf_qwen4_dflash.h */
};

/*
 * Maps the file, checks it, and copies its tensors to the device. On failure returns false
 * with a message in error (if not null) and *out untouched.
 */
[[nodiscard]] bool rf_qwen4_load(const char *path, struct rf_qwen4_model **out, char *error,
                                 size_t error_size);

/*
 * Loads a drafter's file for the model, whichever of the two kinds it is (by its
 * general.architecture): the DFlash2 drafter ("dflash": rf_qwen4_dflash_load), or else the MTP
 * drafter (rf_qwen4_mtp), whose block goes onto the device. False with a message, the model
 * unchanged, if it is not a drafter for this model or one is loaded.
 */
[[nodiscard]] bool rf_qwen4_load_drafter(struct rf_qwen4_model *m, const char *path, char *error,
                                         size_t error_size);

/* Frees the model and its drafter. */
void rf_qwen4_free(struct rf_qwen4_model *model);

/*
 * The PLE table rows of the token at position pos, as llama.cpp hashes them: tokens[0 ..
 * pos] is the sequence so far. The window of RF_QWEN4_PLE_NGRAM tokens ends at pos; a
 * predecessor before the start, or at or before an ple_eos, reads as ple_eos (the token's own
 * eos does not cut it).
 */
void rf_qwen4_ple_rows(const struct rf_qwen4_model *m, const int32_t *tokens, uint32_t pos,
                       uint32_t rows[RF_QWEN4_PLE_HEADS]);

#endif

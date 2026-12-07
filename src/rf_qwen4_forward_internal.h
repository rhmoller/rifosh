#ifndef RF_QWEN4_FORWARD_INTERNAL_H
#define RF_QWEN4_FORWARD_INTERNAL_H

/*
 * What the forward pass (rf_qwen4_forward.c) and its setup and states (rf_qwen4_state.c) share:
 * the sizes they carve and run with, the scratch of a pass, and a sequence's state and
 * snapshots. Not part of the API: include rf_qwen4_forward.h.
 */

#include "rf_qwen4.h"
#include "rf_qwen4_forward.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

enum {
    BATCH = RF_QWEN4_BATCH_MAX,
    PREFILL = RF_QWEN4_PREFILL_MAX,
    HIDDEN = RF_QWEN4_HIDDEN,
    HC = RF_QWEN4_HC,
    WIDTH = RF_QWEN4_HC_WIDTH,
    RANK = RF_QWEN4_HC_RANK,
    USED = RF_QWEN4_EXPERTS_USED,
    FF = RF_QWEN4_EXPERT_FF,
    KV_WIDTH = RF_QWEN4_KV_HEADS * RF_QWEN4_HEAD_DIM,
    Q_WIDTH = RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM,
    SSM_QKVZ = RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER,
    SSM_HALF = RF_QWEN4_SSM_K_HEADS * RF_QWEN4_SSM_DIM, /* q (or k) of the convolution's output */
    SSM_STATE = RF_QWEN4_SSM_V_HEADS * RF_QWEN4_SSM_DIM * RF_QWEN4_SSM_DIM,
    CONV_STATE = RF_QWEN4_SSM_QKV * (RF_QWEN4_SSM_CONV - 1),
    IDX_DIM = RF_QWEN4_INDEXER_DIM,
    IDX_Q = RF_QWEN4_INDEXER_HEADS * RF_QWEN4_INDEXER_DIM,
    TOP_POOLS = RF_QWEN4_INDEXER_TOP_K / RF_QWEN4_KPOOL, /* blocks QSA keeps */
    /* a token's list of positions to attend to: its count, then up to TOP_POOLS blocks' and an
     * incomplete block's (rf_qwen4_index_visible_stride) */
    VISIBLE = 1 + RF_QWEN4_KPOOL * TOP_POOLS + RF_QWEN4_KPOOL - 1,
    /* the widest product input a token: the mixer's down (8192), 8 experts x 512 */
    ROUNDED_MAX = WIDTH * PREFILL,
    /* the drafter's tokens a pass: its projection takes HC inputs of 2 x HIDDEN a token */
    MTP_CHUNK = ROUNDED_MAX / (HC * 2 * HIDDEN),
    MTP = RF_QWEN4_MTP_LAYER,
    /* a prefill BF16 product of up to SPLIT_ROWS rows cuts k into up to SPLITS parts, into 8
     * for more than SPLITS_8_FROM tokens and 4 for more than SPLITS_4_FROM (splits) */
    SPLIT_ROWS = 512,
    SPLITS = 16,
    SPLITS_8_FROM = 512,
    SPLITS_4_FROM = 1024,
};

/* Device scratch for a pass: each buffer holds PREFILL tokens' values, token after token; the
 * attention's spans and QSA's selection BATCH tokens' (a prefill goes through them a tile of
 * BATCH at a time). */
struct scratch {
    float *rounded;
    uint16_t *x16;   /* a prefill product's input as f16 */
    float *hc_scale; /* a prefill mixer's streams' norm scales (rf_qwen4_hc_post_norm) */
    float *partial;  /* and a split product's parts */
    float *res;      /* the 4 residual streams */
    float *xn, *down, *lo, *inject_attn, *inject_ffn, *gate, *mixed, *block;
    /* DeltaNet */
    float *qkvz, *conv, *q_l2, *k_l2, *ba, *beta, *g, *delta, *normed, *gated;
    /* attention */
    float *q_full, *q, *k, *v, *attn_spans, *attn;
    /* QSA's indexer */
    float *idx_k, *idx_q, *pooled, *idx_score;
    uint8_t *pick;
    uint32_t *visible; /* a decode tile's positions to attend to (rf_qwen4_index_select) */
    /* MoE */
    float *logits, *probs, *weights, *e_gate, *e_up, *e_act, *e_down, *moe;
    float *s_gate, *s_up, *s_act, *s_down, *s_router;
    int32_t *ids;
    struct rf_moe_sorted *sorted; /* a prefill pass's picks by expert */
    uint16_t *e_act16;            /* and the experts' activations as f16 */
    /* PLE */
    float *ple_emb, *ple_key, *ple_value, *key_n, *query_n, *ple_gate, *ple_gated, *ple_normed,
        *ple_conv;
    /* output */
    float *out_logits;
    int32_t *argmax;
    float *top_p;     /* the drafter's pick's probability */
    float *top_parts; /* rf_qwen4_top_prob's scratch */
};

/* A snapshot: its position (UINT32_MAX: none), the drafter's then, and a copy of the
 * sequence's slot of each recurrent state and of the drafter's rows. */
struct snapshot {
    uint32_t pos, mpos;
    float *conv[RF_QWEN4_LAYERS];
    float *ssm[RF_QWEN4_LAYERS];
    float *ple;
    float *rows;
};

/*
 * A sequence's state (o.sequences of them, the current one f->sq): its positions, caches,
 * recurrent states and the drafter's, all on the device but `tokens`.
 */
struct sequence {
    /* No call on it has failed since its last reset (or since it became a sound one's clone).
     * A failed call leaves its states half written, so every later call is refused; the
     * other sequences are as they were. */
    bool ok;
    uint32_t pos; /* the batch's first position */
    /* The recurrent states (convolution histories, delta rule) are rings of f->slots (1, or
     * BATCH + 1 with o.rewind: rf_qwen4_ring); the sequence's are in slot `slot`. */
    uint32_t slot;
    /* the last pass, while it can be taken back (fewer tokens than slots, nothing since) */
    bool rewindable;
    uint32_t last_pos, last_slot, last_n;
    /* The drafter (o.drafter) holds positions below mpos (at most pos + 1); h_rows row r is the
     * model's residual at position mpos - 1 + r (r = 0 at position -1: zeros). */
    uint32_t mpos;
    int32_t *tokens; /* host: the sequence so far, for the PLE's n-grams */

    void *state_block; /* everything below, in one allocation of f->state_bytes */
    float *conv_history[RF_QWEN4_LAYERS]; /* DeltaNet: `slots` of 8192 x 3 */
    float *ssm_state[RF_QWEN4_LAYERS];    /* DeltaNet: `slots` of 32 x 128 x 128 */
    /* attention (and the drafter's, at MTP): max_context x 512, f16 */
    uint16_t *k_cache[RF_QWEN4_LAYERS + 1];
    uint16_t *v_cache[RF_QWEN4_LAYERS + 1];
    uint16_t *idx_raw[RF_QWEN4_LAYERS + 1];    /* QSA: max_context x 128 raw indexer keys, f16 */
    uint16_t *idx_pooled[RF_QWEN4_LAYERS + 1]; /* and a pooled key a block of 4 (f->pools) */
    float *ple_history;                        /* `slots` of WIDTH x 9 */
    float *h_rows;                             /* the drafter's: (PREFILL + 1) x WIDTH */

    void *snap_block; /* the snapshots' (o.snapshot), f->snap_bytes */
    struct snapshot snaps[RF_QWEN4_SNAPSHOTS];
};

struct rf_qwen4_forward {
    const struct rf_qwen4_model *m;
    struct rf_qwen4_forward_options o;
    hipStream_t stream;
    bool stream_made;
    uint32_t n;            /* the batch's tokens */
    uint32_t slots;        /* of each ring */
    size_t state_bytes;    /* a sequence's state_block */
    size_t snap_bytes;     /* and its snap_block */
    size_t pools;          /* blocks of max_context */
    struct sequence *seqs; /* o.sequences of them */
    uint32_t n_seqs;
    struct sequence *sq; /* the current one */
    /* Untraced, the mixer's steps run fused (rf_qwen4_hc_post_norm, rf_qwen4_hc_up: the same
     * bits, fewer launches), and a hyper-connection post waits for the next mixer: its inject,
     * or null. Traced, every step runs alone, so that a trace can replace its output. */
    const float *post_inject;

    void *scratch_block;
    struct scratch s;
    float *h_draft; /* the drafter's last residual: its next step's input */
    float host_rows[(size_t)HIDDEN * PREFILL];           /* staging for the gathers */
    uint32_t rows[(size_t)RF_QWEN4_PLE_HEADS * PREFILL]; /* the gathers' rows */
};

/* Notes a failed call (what: its text) on stderr and fails f's current sequence: every later
 * LAUNCH is skipped, and the call in progress returns false. */
void rf_qwen4_launch(struct rf_qwen4_forward *f, hipError_t err, const char *what);
#define LAUNCH(f, expr) rf_qwen4_launch((f), (f)->sq->ok ? (expr) : hipSuccess, #expr)

#endif

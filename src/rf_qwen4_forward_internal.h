#ifndef RF_QWEN4_FORWARD_INTERNAL_H
#define RF_QWEN4_FORWARD_INTERNAL_H

/*
 * What the forward pass (rf_qwen4_forward.c) and its setup and states (rf_qwen4_state.c) share:
 * the sizes they carve and run with, the scratch of a pass, and a sequence's state and
 * snapshots. Not part of the API: include rf_qwen4_forward.h.
 */

#include "rf_gpu.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash.h"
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
    /* the DFlash2 drafter's tokens a pass of its injection: its projection takes
     * RF_QWEN4_DFLASH_FEATURES a token */
    DFLASH_CHUNK = ROUNDED_MAX / RF_QWEN4_DFLASH_FEATURES,
    /* a block query's list of positions to attend to: its count, then a window of them */
    DFLASH_VISIBLE = 1 + RF_QWEN4_DFLASH_WINDOW,
};

/* The DFlash2 drafter's device scratch (rf_qwen4_forward_dflash.c). */
struct dflash_scratch {
    /* what a pass of the model leaves: PREFILL tokens' */
    float *features; /* the mixed reads of the target layers, RF_QWEN4_DFLASH_FEATURES a token */
    float *g;        /* their projection, HIDDEN */
    float *k, *v;    /* a layer's keys and values, RF_QWEN4_DFLASH_KV (and a block's) */
    /* a block's: RF_QWEN4_DFLASH_BLOCK tokens' */
    float *x, *xn, *coef, *conv, *q_full, *q, *attn, *out, *ffn_inp; /* HIDDEN but coef */
    float *gate, *up, *act;                                          /* RF_QWEN4_DFLASH_FF */
    float *spans;      /* rf_qwen4_attention's partial */
    uint32_t *visible; /* DFLASH_VISIBLE a token */
    /* the selector's inputs, a position after the block's first: its candidates, their logits,
     * its gate; and rf_top_k's scratch */
    int32_t *ids;
    float *unary, *sel_gate, *top;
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
    void *delta_wy;
    /* attention */
    float *q_full, *q, *k, *v, *attn_spans, *attn;
    /* QSA's indexer */
    float *idx_k, *idx_q, *idx_qk, *pooled, *idx_score;
    uint8_t *pick;
    uint32_t *visible; /* a decode tile's positions to attend to (rf_qwen4_index_select) */
    /* MoE */
    float *logits, *probs, *weights, *e_gate, *e_up, *e_act, *e_down, *moe;
    float *s_gate, *s_up, *s_act, *s_down, *s_router;
    int32_t *ids;
    struct rf_moe_groups *groups; /* EXL3 grouped batch picks */
    struct rf_moe_sorted *sorted; /* a prefill pass's picks by expert */
    uint16_t *e_act16;            /* and the experts' activations as f16 */
    uint16_t *exl3_moe_xh_g;      /* EXL3 MoE gate rotated FP16 inputs */
    uint16_t *exl3_moe_xh_u;      /* EXL3 MoE up rotated FP16 inputs */
    /* PLE */
    float *ple_emb, *ple_key, *ple_value, *key_n, *query_n, *ple_gate, *ple_gated, *ple_normed,
        *ple_conv;
    /* output */
    float *out_logits;
    void *screen_scratch;
    int32_t *argmax;
    float *top_p;                    /* the drafter's pick's probability */
    float *top_parts;                /* rf_top_prob's scratch */
    float *mtp_top;                  /* rf_top_k's scratch for sampled MTP drafting */
    int32_t *mtp_ids;                /* RF_TOP_K_MAX candidate token ids */
    float *mtp_vals;                 /* RF_TOP_K_MAX candidate logits */
    struct rf_qwen4_mpos *mpos;      /* PREFILL 3D M-RoPE positions for the pass */
    struct rf_qwen4_mpos *pool_mpos; /* QSA pooled-block 3D M-RoPE positions */
    struct dflash_scratch df;
};

/* A snapshot: its position (UINT32_MAX: none), the drafter's then, and a copy of the
 * sequence's slot of each recurrent state and of the drafter's rows. */
struct snapshot {
    uint32_t pos, mpos, rope_pos;
    bool has_mrope;
    float *conv[RF_QWEN4_LAYERS];
    float *ssm[RF_QWEN4_LAYERS];
    float *ple;
    float *rows;
};

/* Refcounted KV + QSA indexer + DFlash2 slab (packed per-32 INT4 K/V + INT8 QSA pooled keys in
 * production; F16 under llama_rounding or kv_f16). Shared read-only across cloned sequences as
 * prefix_kv [0 .. prefix_len) (prefix_len aligned to RF_QWEN4_PREFIX_ALIGN = 32), while each
 * sequence owns a private tail slab kv. */
struct qwen4_kv_slab {
    void *block;
    uint32_t cap;
    uint32_t refcount;
    void *k_cache[RF_QWEN4_LAYERS + 1]; /* F16 [cap, KV_WIDTH] or Q4 [cap, KV_HEADS * 144] */
    void *v_cache[RF_QWEN4_LAYERS + 1];
    uint16_t *idx_raw[RF_QWEN4_LAYERS + 1];       /* F16 [cap, IDX_DIM] */
    void *idx_pooled[RF_QWEN4_LAYERS + 1];        /* F16 or INT8 [pools, IDX_DIM] */
    float *idx_pooled_scale[RF_QWEN4_LAYERS + 1]; /* F32 [pools] when INT8, else nullptr */
    uint16_t *df_k[RF_QWEN4_DFLASH_LAYERS];       /* F16 [cap + DFLASH_BLOCK, DFLASH_KV] */
    uint16_t *df_v[RF_QWEN4_DFLASH_LAYERS];
};

/*
 * A sequence's state (o.sequences of them, the current one f->sq): its positions, caches,
 * recurrent states and the drafter's, all on the device but `tokens` and `slot_mpos`.
 */
struct sequence {
    /* No call on it has failed since its last reset (or since it became a sound one's clone).
     * A failed call leaves its states half written, so every later call is refused; the
     * other sequences are as they were. */
    bool ok;
    uint32_t pos;      /* the batch's first KV slot */
    uint32_t rope_pos; /* next 1D RoPE position (diverges from pos after an image) */
    bool has_mrope;    /* true once any image has been prefilled into this sequence */
    /* The recurrent states (convolution histories, delta rule) are rings of f->slots (1, or
     * BATCH + 1 with o.rewind: rf_ring); the sequence's are in slot `slot`. */
    uint32_t slot;
    /* the last pass, while it can be taken back (fewer tokens than slots, nothing since) */
    bool rewindable;
    uint32_t last_pos, last_rope_pos, last_slot, last_n;
    /* The MTP drafter (mtp_drafts) holds positions below mpos (at most pos + 1); h_rows row r is
     * the model's residual at position mpos - 1 + r (r = 0 at position -1: zeros). */
    uint32_t mpos;
    int32_t *tokens;                 /* host: the sequence so far, for the PLE's n-grams */
    struct rf_qwen4_mpos *slot_mpos; /* host: 3D M-RoPE position per KV slot */

    void *state_block;                    /* recurrent rings & h_rows, f->state_bytes */
    struct qwen4_kv_slab *prefix_kv;      /* shared immutable KV [0 .. prefix_len), nullable */
    uint32_t prefix_len;                  /* multiple of RF_QWEN4_PREFIX_ALIGN (32) */
    struct qwen4_kv_slab *kv;             /* private tail KV [prefix_len .. prefix_len + cap) */
    float *conv_history[RF_QWEN4_LAYERS]; /* DeltaNet: `slots` of 8192 x 3 */
    float *ssm_state[RF_QWEN4_LAYERS];    /* DeltaNet: `slots` of 32 x 128 x 128 */
    float *ple_history;                   /* `slots` of WIDTH x 9 */
    float *h_rows;                        /* the drafter's: (PREFILL + 1) x WIDTH */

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
    /* Current pass's RoPE state: when pass_mpos is non-null, attention and QSA use 3D
     * interleaved M-RoPE positions from pass_mpos; otherwise 1D positions starting at
     * pass_rope_pos. pass_mpos_const_t is true on image passes (all tokens share t =
     * pass_rope_pos). */
    const struct rf_qwen4_mpos *pass_mpos;
    uint32_t pass_rope_pos;
    bool pass_mpos_const_t;

    void *scratch_block;
    struct scratch s;
    float screen_margin;                    /* finite <= 0 to screen host logits; NaN to disable */
    struct rf_sparse_logits *sparse_logits; /* optional host sparse survivors [BATCH] */
    float *h_draft;                         /* the drafter's last residual: its next step's input */
    float host_rows[(size_t)HIDDEN * PREFILL];           /* staging for the gathers */
    uint32_t rows[(size_t)RF_QWEN4_PLE_HEADS * PREFILL]; /* the gathers' rows */
};

/* Which of the model's drafters the pass drafts with (o.drafter), if any. */
static inline bool mtp_drafts(const struct rf_qwen4_forward *f)
{
    return f->o.drafter && f->m->mtp != nullptr;
}

static inline bool dflash_drafts(const struct rf_qwen4_forward *f)
{
    return f->o.drafter && f->m->dflash != nullptr;
}

static inline bool qwen4_kv_q4(const struct rf_qwen4_forward *f)
{
    return !f->o.llama_rounding && !f->o.kv_f16;
}

static inline size_t qwen4_kv_row_bytes(const struct rf_qwen4_forward *f)
{
    return qwen4_kv_q4(f) ? (size_t)RF_QWEN4_KV_HEADS * RF_QWEN4_KV_Q4_HEAD_BYTES
                          : (size_t)KV_WIDTH * sizeof(uint16_t);
}

/* Ensures f->sq's KV cache holds at least `need` rows (up to max_context). */
[[nodiscard]] bool rf_qwen4_ensure_kv(struct rf_qwen4_forward *f, uint32_t need);

/* Catches up the MTP drafter to f->sq->pos and synchronizes the stream. */
void rf_qwen4_mtp_catch_up(struct rf_qwen4_forward *f);

/* Notes a failed call (what: its text) on stderr and fails f's current sequence: every later
 * LAUNCH is skipped, and the call in progress returns false. */
#define LAUNCH(f, expr) rf_hip_latch(&(f)->sq->ok, (f)->sq->ok ? (expr) : hipSuccess, #expr)

/* What the DFlash2 drafter's passes use of the forward pass (rf_qwen4_forward.c): a product
 * of the pass's f->n inputs, a trace of its values, and its tokens' embeddings (HIDDEN each). */
void rf_qwen4_forward_product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x,
                              float *y);
void rf_qwen4_forward_trace(struct rf_qwen4_forward *f, const char *name, int layer, int nth,
                            void *data, size_t count);
void rf_qwen4_forward_embeddings(struct rf_qwen4_forward *f, const int32_t *tokens, float *dst);

/*
 * The DFlash2 drafter's passes (rf_qwen4_forward_dflash.c). A pass of the model keeps the mixed
 * read of each target layer as it goes (rf_qwen4_dflash_feature, after the layer's token
 * mixer's hyper-connection mix), and at its end leaves its tokens in the drafter's caches
 * (rf_qwen4_dflash_inject). rf_qwen4_dflash_draft is rf_qwen4_forward_draft for this drafter,
 * its arguments checked.
 */
void rf_qwen4_dflash_feature(struct rf_qwen4_forward *f, int il);
void rf_qwen4_dflash_inject(struct rf_qwen4_forward *f);
void rf_qwen4_dflash_inject_batch(struct rf_qwen4_forward *f,
                                  const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                                  uint32_t n_slots);
[[nodiscard]] bool rf_qwen4_dflash_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n,
                                         float p_min, const struct rf_sample_params *sp,
                                         rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                         struct rf_draft_dist *dists, uint32_t *made);

#endif

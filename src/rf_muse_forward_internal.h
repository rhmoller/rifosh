#ifndef RF_MUSE_FORWARD_INTERNAL_H
#define RF_MUSE_FORWARD_INTERNAL_H

/*
 * Shared internal state between rf_muse_state.c, rf_muse_forward.c, and rf_muse_forward_dflash.c.
 * Not part of the public API: include rf_muse_forward.h.
 */

#include "rf_gpu.h"
#include "rf_muse.h"
#include "rf_muse_dflash.h"
#include "rf_muse_forward.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

enum {
    MUSE_BATCH = RF_MUSE_BATCH_MAX,
    MUSE_PREFILL = RF_MUSE_PREFILL_MAX,
    MUSE_HIDDEN = RF_MUSE_HIDDEN,
    MUSE_FF = RF_MUSE_FF,
    MUSE_Q = RF_MUSE_Q,
    MUSE_KV = RF_MUSE_KV,
    MUSE_VOCAB = RF_MUSE_VOCAB,
    MUSE_SWA_RING = RF_MUSE_SWA_WINDOW + RF_MUSE_PREFILL_MAX,       /* 2560 */
    MUSE_DFLASH_RING = RF_MUSE_DFLASH_WINDOW + RF_MUSE_PREFILL_MAX, /* 2560 */
    MUSE_SWA_KPS = 128, /* fixed SWA keys_per_split for bit-invariance */
    MUSE_PRUNED_BASE = 32768,
    MUSE_PRUNED_MAX = 40960, /* 32768 base + up to 8192 active context tokens */
    MUSE_DFLASH_CHUNK = 128, /* tokens per fc projection chunk during prefill */
};

struct muse_dflash_scratch {
    float *features;               /* MUSE_PREFILL * RF_MUSE_DFLASH_FEATURES (only for prefill) */
    float *g;                      /* MUSE_DFLASH_CHUNK * MUSE_HIDDEN */
    uint16_t *x16;                 /* max(MUSE_DFLASH_CHUNK * FEATURES, BLOCK * FF) */
    float *k;                      /* MUSE_DFLASH_CHUNK * RF_MUSE_DFLASH_KV */
    float *v;                      /* MUSE_DFLASH_CHUNK * RF_MUSE_DFLASH_KV */
    float *x;                      /* BLOCK * MUSE_HIDDEN */
    float *xn;                     /* BLOCK * MUSE_HIDDEN */
    float *coef;                   /* BLOCK * RF_MUSE_DFLASH_COEF */
    float *conv;                   /* BLOCK * MUSE_HIDDEN */
    float *q;                      /* BLOCK * RF_MUSE_DFLASH_Q */
    float *attn;                   /* BLOCK * RF_MUSE_DFLASH_Q */
    float *out;                    /* BLOCK * MUSE_HIDDEN */
    float *ffn_inp;                /* BLOCK * MUSE_HIDDEN */
    float *gate;                   /* BLOCK * RF_MUSE_DFLASH_FF */
    float *up;                     /* BLOCK * RF_MUSE_DFLASH_FF */
    float *act;                    /* BLOCK * RF_MUSE_DFLASH_FF */
    uint16_t *act16;               /* BLOCK * RF_MUSE_DFLASH_FF */
    int32_t *ids;                  /* (BLOCK - 1) * TOP_K */
    float *unary;                  /* (BLOCK - 1) * TOP_K */
    float *sel_gate;               /* (BLOCK - 1) * RANK */
    float *top;                    /* (BLOCK - 1) * RF_TOP_K_SCRATCH */
    uint32_t *row_ids;             /* MUSE_PRUNED_MAX active vocab row IDs on device */
    uint32_t *exl3_block_ids;      /* up to 1579 unique 128-wide blocks for pruned EXL3 lm_head */
    uint32_t *exl3_pos_map;        /* MUSE_PRUNED_MAX gather offsets into exl3_block_y */
    uint32_t *exl3_block_ids_host; /* host staging for async upload of exl3_block_ids */
    uint32_t *exl3_pos_map_host;   /* host staging for async upload of exl3_pos_map */
    float *exl3_block_y;           /* (BLOCK - 1) * padded_vocab temporary block logits */
    const void *active_uploaded_seq;
    uint32_t exl3_n_blocks;
};

struct muse_scratch {
    float *resid;       /* MUSE_PREFILL * MUSE_HIDDEN */
    float *xn;          /* MUSE_PREFILL * MUSE_HIDDEN */
    uint16_t *xn16;     /* MUSE_PREFILL * MUSE_HIDDEN */
    uint16_t *exl3_xh;  /* MUSE_PREFILL * MUSE_FF rotated f16 input (only when m->is_exl3) */
    float *post;        /* MUSE_PREFILL * MUSE_HIDDEN (traced post_norm) */
    float *rounded;     /* MUSE_BATCH * RF_MUSE_DFLASH_FEATURES (only when llama_rounding) */
    float *q;           /* MUSE_PREFILL * MUSE_Q */
    float *k;           /* MUSE_PREFILL * MUSE_KV */
    float *v;           /* MUSE_PREFILL * MUSE_KV */
    float *gate;        /* MUSE_PREFILL * MUSE_Q */
    uint16_t *q16;      /* MUSE_PREFILL * MUSE_Q */
    float *attn;        /* MUSE_PREFILL * MUSE_Q */
    float *gated;       /* MUSE_PREFILL * MUSE_Q */
    uint16_t *gated16;  /* MUSE_PREFILL * MUSE_Q */
    float *sub_out;     /* MUSE_PREFILL * MUSE_HIDDEN */
    float *ff_gate;     /* MUSE_PREFILL * MUSE_FF */
    float *ff_up;       /* MUSE_PREFILL * MUSE_FF */
    float *ff_act;      /* MUSE_PREFILL * MUSE_FF */
    uint16_t *ff_act16; /* MUSE_PREFILL * MUSE_FF */
    float *part_o;      /* MUSE_BATCH * 32 * max_splits * 128 */
    float *part_m;      /* MUSE_BATCH * 32 * max_splits */
    float *part_l;      /* MUSE_BATCH * 32 * max_splits */
    float *out_logits;  /* MUSE_BATCH * MUSE_VOCAB */
    int32_t *argmax;    /* MUSE_BATCH */
    struct muse_dflash_scratch df;
};

struct muse_snapshot {
    uint32_t pos;
    uint16_t *swa_k[RF_MUSE_SWA_LAYERS];
    uint16_t *swa_v[RF_MUSE_SWA_LAYERS];
    uint16_t *df_k[RF_MUSE_DFLASH_LAYERS];
    uint16_t *df_v[RF_MUSE_DFLASH_LAYERS];
};

/* Refcounted Global KV slab (13 layers: packed Q4 in production, F16 in ref/kv_f16).
 * Shared across slots for immutable prefixes [0 .. prefix_len) and private for each slot's tail. */
struct muse_kv_slab {
    uint32_t refcount;
    uint32_t cap;
    void *block;
    uint16_t *glob_k[RF_MUSE_GLOBAL_LAYERS];
    uint16_t *glob_v[RF_MUSE_GLOBAL_LAYERS];
    uint8_t *glob_k_q4[RF_MUSE_GLOBAL_LAYERS];
    uint8_t *glob_v_q4[RF_MUSE_GLOBAL_LAYERS];
};

struct muse_sequence {
    bool ok;
    uint32_t pos;
    bool rewindable;
    uint32_t last_pos;
    uint32_t last_n;

    /* Fixed-size state block: 39 SWA KV rings + optional 5 DFlash KV rings + pending features. */
    void *state_block;
    uint16_t *swa_k[RF_MUSE_SWA_LAYERS];
    uint16_t *swa_v[RF_MUSE_SWA_LAYERS];
    uint16_t *df_k[RF_MUSE_DFLASH_LAYERS];
    uint16_t *df_v[RF_MUSE_DFLASH_LAYERS];
    float *df_pending;    /* MUSE_BATCH * RF_MUSE_DFLASH_FEATURES */
    uint32_t df_injected; /* how many trunk tokens are already in df_k/df_v */

    /* Shared read-only Global KV prefix [0 .. prefix_len) (prefix_len % 16 == 0) + private
     * grow-on-demand Global KV tail [prefix_len .. prefix_len + kv->cap). */
    struct muse_kv_slab *prefix_kv;
    uint32_t prefix_len;
    struct muse_kv_slab *kv;

    /* Optional snapshots block. */
    void *snap_block;
    struct muse_snapshot snaps[RF_MUSE_SNAPSHOTS];

    /* Host token history for pruned draft head active-token set (up to max_context). */
    int32_t *tokens;
    uint32_t active_ids[MUSE_PRUNED_MAX];
    uint32_t n_active_ids;
    uint32_t active_scanned; /* tokens[0..active_scanned) already indexed in active_ids */
    uint8_t *active_seen;    /* bitset of (MUSE_VOCAB - MUSE_PRUNED_BASE) / 8 bytes */
    bool active_dirty;       /* device row_ids / exl3_block_ids need refresh */
};

struct rf_muse_forward {
    const struct rf_muse_model *m;
    struct rf_muse_forward_options o;
    hipStream_t stream;
    bool stream_made;
    uint32_t n;
    uint32_t global_kps;
    uint32_t max_splits;
    size_t state_bytes;
    size_t snap_bytes;
    struct muse_sequence *seqs;
    uint32_t n_seqs;
    struct muse_sequence *sq;

    void *scratch_block;
    struct muse_scratch s;

    /* Host staging buffer for embedding gathers (MUSE_PREFILL * MUSE_HIDDEN floats). */
    float *host_embd;
};

static inline bool muse_dflash_active(const struct rf_muse_forward *f)
{
    return f->o.drafter && f->m->dflash != nullptr;
}

static inline bool muse_use_ref(const struct rf_muse_forward *f)
{
    return f->o.llama_rounding || f->o.trace != nullptr;
}

static inline bool muse_global_q4(const struct rf_muse_forward *f)
{
    return !muse_use_ref(f) && !f->o.kv_f16;
}

#define MUSE_LAUNCH(f, expr) rf_hip_latch(&(f)->sq->ok, (f)->sq->ok ? (expr) : hipSuccess, #expr)

[[nodiscard]] bool rf_muse_ensure_kv(struct rf_muse_forward *f, uint32_t need);

/* Helpers exported by rf_muse_forward.c to rf_muse_forward_dflash.c. */
void rf_muse_forward_trace(struct rf_muse_forward *f, const char *name, int layer, int nth,
                           void *data, size_t count);
void rf_muse_forward_gather(struct rf_muse_forward *f, const int32_t *tokens, uint32_t n,
                            float *dst_device);
void rf_muse_forward_linear(struct rf_muse_forward *f, const struct rf_muse_weight *w,
                            const float *x, const uint16_t *x16, uint32_t n, float *y,
                            const uint32_t *row_ids, uint32_t rows_override);
void rf_muse_active_note(struct muse_sequence *q, int32_t tok);

/* Helpers exported by rf_muse_forward_dflash.c to rf_muse_forward.c and rf_muse_state.c. */
void rf_muse_dflash_capture(struct rf_muse_forward *f, int il, float *dst_features);
void rf_muse_dflash_inject_buf(struct rf_muse_forward *f, float *features, uint32_t pos0,
                               uint32_t n);
void rf_muse_dflash_flush(struct rf_muse_forward *f);
[[nodiscard]] bool rf_muse_dflash_draft(struct rf_muse_forward *f, int32_t next, uint32_t n,
                                        float p_min, const struct rf_sample_params *sp,
                                        rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                        struct rf_draft_dist *dists, uint32_t *made);

#endif

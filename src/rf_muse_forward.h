#ifndef RF_MUSE_FORWARD_H
#define RF_MUSE_FORWARD_H

/*
 * Muse Glimmer 1.5 30B forward pass on the GPU: token IDs or projected vision embeddings in,
 * logits / argmax out. Follows llama.cpp's src/models/muse-glimmer.cpp and src/models/dflash2.cpp.
 *
 * Three execution regimes:
 * - Reference (`llama_rounding` or `trace != null`): scalar f32 matvecs and scalar f32 GQA,
 *   matching llama.cpp's CPU golden dumps closely.
 * - Speculative decode (`rewind` or `drafter`, `T = 1..16`): bit-invariant WMMA16 dense matmuls,
 *   fused SwiGLU, fused post-norm + residual + pre-norm, and WMMA Split-K 16:1 GQA. Every token
 *   in a batch of up to 16 produces bit-for-bit identical logits to running it alone.
 * - Prefill (`T > 16`, up to `RF_MUSE_PREFILL_MAX`): 3-tile WMMA48 dense matmuls and causal
 *   WMMA flash attention.
 *
 * SWA layers (39/52) use fixed circular rings of 2064 rows (2048 window + 16 batch) so
 * speculative rewind up to 16 tokens is zero-copy; Global layers (13/52) use grow-on-demand
 * linear caches starting at 4096 rows.
 */

#include "rf_muse.h"
#include "rf_sample.h"

#include <stddef.h>
#include <stdint.h>

typedef void (*rf_muse_trace_fn)(void *ctx, const char *name, int layer, int nth, void *data,
                                 size_t count);

enum {
    RF_MUSE_BATCH_MAX = 16,    /* tokens per rf_muse_forward_batch (1 anchor + 15 drafts) */
    RF_MUSE_PREFILL_MAX = 512, /* tokens per rf_muse_forward_prefill pass */
    RF_MUSE_DRAFT_MAX = RF_MUSE_BATCH_MAX - 1, /* 15 drafts */
    RF_MUSE_SNAPSHOTS = 4,
};

struct rf_muse_forward_options {
    uint32_t max_context;
    bool llama_rounding;    /* exact scalar f32 kernels matching CPU reference */
    bool kv_f16;            /* force F16 Global KV instead of packed Q4 Global KV */
    bool full_draft_vocab;  /* disable pruned 40K draft head (always full 202K when tracing) */
    rf_muse_trace_fn trace; /* may be null */
    void *trace_ctx;
    bool drafter;       /* enable DFlash-2 drafter (rf_muse_load_dflash first) */
    bool rewind;        /* enable rf_muse_forward_rewind (zero-copy for SWA) */
    bool snapshot;      /* enable rf_muse_forward_save / restore (copies 39 SWA rings) */
    uint32_t sequences; /* concurrent sequences (0 -> 1) */
};

struct rf_muse_forward;

[[nodiscard]] bool rf_muse_forward_create(const struct rf_muse_model *model,
                                          const struct rf_muse_forward_options *options,
                                          struct rf_muse_forward **out);

void rf_muse_forward_free(struct rf_muse_forward *f);

[[nodiscard]] bool rf_muse_forward_use(struct rf_muse_forward *f, uint32_t sequence);
[[nodiscard]] uint32_t rf_muse_forward_sequences(const struct rf_muse_forward *f);

[[nodiscard]] bool rf_muse_forward_reset(struct rf_muse_forward *f);

[[nodiscard]] uint32_t rf_muse_forward_position(const struct rf_muse_forward *f);
[[nodiscard]] bool rf_muse_forward_speculates(const struct rf_muse_forward *f);

[[nodiscard]] bool rf_muse_forward_batch(struct rf_muse_forward *f, const int32_t *tokens,
                                         uint32_t n, float *logits, int32_t *argmax);

struct rf_muse_batch_slot {
    const int32_t *tokens;
    float *logits;
    int32_t *argmax;
    uint32_t seq;
    uint32_t n;
};

/* Runs `n_slots` distinct sequences in one shared weight pass (total tokens <= RF_MUSE_BATCH_MAX).
 */
[[nodiscard]] bool rf_muse_forward_step_batch(struct rf_muse_forward *f,
                                              const struct rf_muse_batch_slot *slots,
                                              uint32_t n_slots);

[[nodiscard]] bool rf_muse_forward_token(struct rf_muse_forward *f, int32_t token, float *logits,
                                         int32_t *argmax);

[[nodiscard]] bool rf_muse_forward_prompt(struct rf_muse_forward *f, const int32_t *tokens,
                                          size_t n, float *logits, int32_t *argmax);

/*
 * Prefills `n` projected vision embedding rows (`n * RF_MUSE_HIDDEN` f32 values on host) at
 * consecutive positions. Applies `embd_norm` (weightless RMSNorm) and injects DFlash-2 features
 * identically to text tokens. `logits` and `argmax` are for the last row, each if not null.
 */
[[nodiscard]] bool rf_muse_forward_embd(struct rf_muse_forward *f, const float *embd, size_t n,
                                        float *logits, int32_t *argmax);

[[nodiscard]] bool rf_muse_forward_save(struct rf_muse_forward *f, uint32_t snapshot);
[[nodiscard]] bool rf_muse_forward_restore(struct rf_muse_forward *f, uint32_t snapshot);
[[nodiscard]] uint32_t rf_muse_forward_saved(const struct rf_muse_forward *f, uint32_t snapshot);
[[nodiscard]] bool rf_muse_forward_clone(struct rf_muse_forward *f, uint32_t from);

[[nodiscard]] bool rf_muse_forward_rewind(struct rf_muse_forward *f, uint32_t keep);

[[nodiscard]] bool rf_muse_forward_draft(struct rf_muse_forward *f, int32_t next, uint32_t n,
                                         float p_min, int32_t *drafts, uint32_t *made);

[[nodiscard]] bool rf_muse_forward_draft_sample(struct rf_muse_forward *f, int32_t next, uint32_t n,
                                                float p_min, const struct rf_sample_params *sp,
                                                rf_uniform_fn uniform, void *rng_ctx,
                                                int32_t *drafts, struct rf_draft_dist *dists,
                                                uint32_t *made);

struct rf_kvcache_io;

/* Serializes or restores the current sequence's SWA rings, Global KV, and DFlash-2 state. */
[[nodiscard]] bool rf_muse_forward_save_state(struct rf_muse_forward *f, struct rf_kvcache_io *io);
[[nodiscard]] bool rf_muse_forward_load_state(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                                              uint32_t *pos_out);

#endif

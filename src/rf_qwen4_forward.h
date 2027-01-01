#ifndef RF_QWEN4_FORWARD_H
#define RF_QWEN4_FORWARD_H

/*
 * The Qwen4 forward pass on the GPU: token ids in, logits out. It follows
 * llama.cpp master's graph (src/models/qwen4exp.cpp, notes/2026-12-05-qwen4.md): the embedding
 * as 4 hyper-connection streams; 40 layers, each a token mixer (Gated DeltaNet, or attention
 * every 4th layer) and a mixture of experts, each behind a hyper-connection mixer; the PLE
 * n-gram embeddings before layer 1's mixer; the final mixer and the output.
 *
 * Tokens go in batches of up to RF_QWEN4_BATCH_MAX at consecutive positions, from 0. A
 * batch gives each token the same bits as running its tokens one at a time: every kernel does
 * each token's arithmetic as it would alone.
 *
 * Attention is dense: llama.cpp's sparse selection (QSA) picks every block up to 2048 + 3
 * positions, so the two agree there; past it they do not (milestone 6).
 */

#include "rf_qwen4.h"
#include "rf_sample.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Called with intermediate tensors under llama.cpp's names ("hc_norm", "Qcur", ...), layer -1
 * for those outside the layers; nth tells apart a name a layer repeats (0: the token mixer's
 * hyper-connection mixer, 1: the MoE's; "Kcur" 0 before rope, 1 after). After the stream has
 * been synchronized; data is a device pointer to count values: int32 for "ffn_moe_topk", float
 * otherwise. For a batch of n tokens count is n times one token's, token after token. The
 * callback may overwrite them; the pass goes on from what it leaves there.
 */
typedef void (*rf_qwen4_trace_fn)(void *ctx, const char *name, int layer, int nth, void *data,
                                  size_t count);

enum {
    RF_QWEN4_BATCH_MAX = 8, /* tokens of rf_qwen4_forward_batch */
    /* Tokens of rf_qwen4_forward_prefill. The scratch is sized for it (0.8 MiB a token at
     * max_context 65536: 1.7 GiB), as Inkling's is; 512 took 0.4 GiB and 15% longer. */
    RF_QWEN4_PREFILL_MAX = 2048,
    /* The drafter catches up with the model once more tokens than this wait for it, as a pass
     * of them: no more wait between calls, so a snapshot holds that many of its rows. */
    RF_QWEN4_CATCH_UP = 512,
    RF_QWEN4_DRAFT_MAX = RF_QWEN4_BATCH_MAX - 1 /* drafts of rf_qwen4_forward_draft */
};

struct rf_qwen4_forward_options {
    uint32_t max_context; /* tokens */
    /* Round every product's input as llama.cpp's CPU backend does (Q8_K, bf16): closer to its
     * golden dumps, for checking. Otherwise f32 inputs. */
    bool llama_rounding;
    /* Force F16 K/V and F16 QSA indexer keys instead of packed per-32 INT4 K/V + INT8 QSA
     * indexer keys (llama_rounding always uses F16). */
    bool kv_f16;
    rf_qwen4_trace_fn trace; /* may be null */
    void *trace_ctx;
    /* Drafting with the model's drafter (rf_qwen4_load_drafter before), for
     * rf_qwen4_forward_draft. */
    bool drafter;
    /* Passes can be taken back (rf_qwen4_forward_rewind): the recurrent states are kept as
     * they were after each token of a pass (RF_QWEN4_BATCH_MAX + 1 copies of each, 0.6 GiB). */
    bool rewind;
    /* A snapshot of the sequence can be kept (rf_qwen4_forward_save): ~80 MiB. */
    bool snapshot;
    /*
     * Sequences held at once (0: 1), each with its own caches, recurrent states, drafter state
     * and snapshot (at max_context 65536 with the drafter and rewinds ~2.4 GiB each); the
     * weights, scratch and stream are shared. One is current (rf_qwen4_forward_use): every
     * other call is about it.
     */
    uint32_t sequences;
};

struct rf_qwen4_forward;

/* Allocates caches and scratch for a model. False on a bad option or allocation failure. */
[[nodiscard]] bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                                           const struct rf_qwen4_forward_options *options,
                                           struct rf_qwen4_forward **out);

void rf_qwen4_forward_free(struct rf_qwen4_forward *f);

/*
 * Makes sequence `sequence` (below options.sequences) the current one: the calls after are about
 * it, and the others stay as they are. False if there is no such sequence.
 */
[[nodiscard]] bool rf_qwen4_forward_use(struct rf_qwen4_forward *f, uint32_t sequence);
[[nodiscard]] uint32_t rf_qwen4_forward_sequences(const struct rf_qwen4_forward *f);

/*
 * Forgets the sequence: back to position 0, states and caches cleared. A call that fails on a
 * HIP error leaves its sequence's states half written: every call about that sequence is
 * refused from then on, until this one or rf_qwen4_forward_clone starts it again. The other
 * sequences are not touched by it.
 */
[[nodiscard]] bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f);

/* The position the next token will take. */
[[nodiscard]] uint32_t rf_qwen4_forward_position(const struct rf_qwen4_forward *f);

/* Whether it was made for speculative decoding: with the drafter and rewinds. */
[[nodiscard]] bool rf_qwen4_forward_speculates(const struct rf_qwen4_forward *f);

/*
 * Runs n tokens (1 to RF_QWEN4_BATCH_MAX) at the next n positions. logits, if not null,
 * receives n x RF_QWEN4_VOCAB floats; argmax, if not null, each token's most likely next token
 * (the first of equal logits). With both null the output projection is skipped. False on a
 * bad token or count, a HIP error or a full context.
 */
[[nodiscard]] bool rf_qwen4_forward_batch(struct rf_qwen4_forward *f, const int32_t *tokens,
                                          uint32_t n, float *logits, int32_t *argmax);

struct rf_qwen4_batch_slot {
    const int32_t *tokens;
    float *logits;
    int32_t *argmax;
    uint32_t seq;
    uint32_t n;
};

/* Runs `n_slots` distinct sequences in one shared weight pass (total tokens <= RF_QWEN4_BATCH_MAX).
 */
[[nodiscard]] bool rf_qwen4_forward_step_batch(struct rf_qwen4_forward *f,
                                               const struct rf_qwen4_batch_slot *slots,
                                               uint32_t n_slots);

/*
 * Runs n tokens (1 to RF_QWEN4_PREFILL_MAX) of a prompt at the next n positions: logits and
 * argmax as rf_qwen4_forward_batch's, for the last token only. Its results differ from
 * batches of RF_QWEN4_BATCH_MAX in the last bits (the products' sums go in another order).
 */
[[nodiscard]] bool rf_qwen4_forward_prefill(struct rf_qwen4_forward *f, const int32_t *tokens,
                                            uint32_t n, float *logits, int32_t *argmax);

/* A prompt of any length (at least 1 token) in passes of rf_qwen4_forward_prefill; logits and
 * argmax for its last token, as there. */
[[nodiscard]] bool rf_qwen4_forward_prompt(struct rf_qwen4_forward *f, const int32_t *tokens,
                                           size_t n, float *logits, int32_t *argmax);

/*
 * Prefills an image's projected embedding rows (grid_w * grid_h rows of RF_QWEN4_HIDDEN floats)
 * using 3D interleaved M-RoPE (t = p0, y = p0 + row, x = p0 + col; text after resumes at
 * p0 + max(grid_w, grid_h)) and PLE image token id m->ple_image_token. Updates MTP/DFlash2
 * drafters over the image rows. logits and argmax are for the last row, each if not null.
 */
[[nodiscard]] bool rf_qwen4_forward_embd(struct rf_qwen4_forward *f, const float *embd,
                                         uint32_t grid_w, uint32_t grid_h, float *logits,
                                         int32_t *argmax);

/*
 * Snapshots of a sequence (options.snapshot), each kept until it is replaced, the sequence
 * resets, or it goes back to an earlier one: the recurrent states and the drafter's at a
 * position (the caches are by position and need none). Two, for a caller's two kinds of place
 * (rf_engine: where the model's reply starts, and where the prompt's first message ends).
 */
enum {
    RF_QWEN4_SNAPSHOTS = 4
};

/* Keeps snapshot `snapshot` (below RF_QWEN4_SNAPSHOTS) at the position. False without the
 * option, for no such snapshot, or on a HIP error. */
[[nodiscard]] bool rf_qwen4_forward_save(struct rf_qwen4_forward *f, uint32_t snapshot);

/*
 * Goes back to snapshot `snapshot`: the position becomes its position, and the model goes on
 * from there as if nothing had run since; snapshots past it go. Only while the position is at
 * or past it (nothing went back below it) and there was no reset since; the tokens before it
 * must be the sequence's, which the caller knows. False otherwise, and nothing changes.
 */
[[nodiscard]] bool rf_qwen4_forward_restore(struct rf_qwen4_forward *f, uint32_t snapshot);

/* Snapshot `snapshot`'s position, or UINT32_MAX for none. */
[[nodiscard]] uint32_t rf_qwen4_forward_saved(const struct rf_qwen4_forward *f, uint32_t snapshot);

/*
 * Makes the current sequence a copy of sequence `from`: its tokens, states and snapshots (a
 * copy of ~its state on the device: ~10 ms at max_context 65536). False on a HIP error, for
 * no such sequence or for one a call failed on.
 */
[[nodiscard]] bool rf_qwen4_forward_clone(struct rf_qwen4_forward *f, uint32_t from);

/*
 * Takes back the end of the last pass (options.rewind): keeps its first `keep` tokens (1 to
 * the pass's n), as if it had been a pass of those alone; their logits stand. Only after a pass
 * of up to RF_QWEN4_BATCH_MAX tokens and before anything else but another rewind, which
 * keeps no more than this one did (a snapshot too ends it: rf_qwen4_forward_save). False
 * otherwise, and nothing changes.
 */
[[nodiscard]] bool rf_qwen4_forward_rewind(struct rf_qwen4_forward *f, uint32_t keep);

/*
 * Drafts (options.drafter) up to n (1 to RF_QWEN4_DRAFT_MAX) tokens to follow `next`, the
 * token the model takes at its position next: each the drafter's most likely (the first of
 * equal logits), the first from next and the model's residual at the position before it, each
 * later from the draft before it and the drafter's own residual (llama.cpp's draft-mtp).
 * Stops before a draft whose probability is under p_min (0 to 1), or where next and the drafts
 * would no longer fit in the context in one batch; *made says how many were written to drafts.
 *
 * The drafter keeps an attention cache of its own, which follows the model's tokens: first it
 * catches up on those the model took since its last draft, each paired with the model's
 * residual at the position before (as llama.cpp's driver pairs them). A pass of the model
 * also does that first, when the drafter is behind. False on a bad argument, at position 0 or
 * on a HIP error.
 */
[[nodiscard]] bool rf_qwen4_forward_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n,
                                          float p_min, int32_t *drafts, uint32_t *made);

/*
 * Like rf_qwen4_forward_draft, but samples each draft from the drafter's top-16 candidates
 * shaped by `sp` (MTP or DFlash2) and writes each step's sparse proposal distribution to
 * `dists[0 .. *made)` for lossless rejection sampling (rf_sample_verify).
 */
[[nodiscard]] bool rf_qwen4_forward_draft_sample(struct rf_qwen4_forward *f, int32_t next,
                                                 uint32_t n, float p_min,
                                                 const struct rf_sample_params *sp,
                                                 rf_uniform_fn uniform, void *rng_ctx,
                                                 int32_t *drafts, struct rf_draft_dist *dists,
                                                 uint32_t *made);

/* rf_qwen4_forward_batch of one token. */
[[nodiscard]] bool rf_qwen4_forward_token(struct rf_qwen4_forward *f, int32_t token, float *logits,
                                          int32_t *argmax);

/* Set LM-head RaBitQ screening margin (finite <= 0 for min_p screening; NaN to disable). */
void rf_qwen4_forward_set_screen_margin(struct rf_qwen4_forward *f, float margin);

/* Optional host buffer (at least RF_QWEN4_BATCH_MAX entries) populated with exact surviving
 * (id, logit) pairs when LM-head screening runs, avoiding dense D2H vocab copies. */
void rf_qwen4_forward_set_sparse_logits(struct rf_qwen4_forward *f, struct rf_sparse_logits *out);

struct rf_kvcache_io;

/* Serializes or restores the current sequence's KV caches, recurrent states, and drafter state. */
[[nodiscard]] bool rf_qwen4_forward_save_state(struct rf_qwen4_forward *f,
                                               struct rf_kvcache_io *io);
[[nodiscard]] bool rf_qwen4_forward_load_state(struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                                               uint32_t *pos_out);

#endif

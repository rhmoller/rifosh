#ifndef RF_NEMOCHONK_FORWARD_H
#define RF_NEMOCHONK_FORWARD_H

/*
 * The NemoChonk forward pass on the GPU, a pass of one token or more: token ids in, logits out. It
 * follows llama.cpp's graph (src/models/nemochonk.cpp, notes/2026-12-18-nemochonk-forward.md).
 * The embedding goes into 3 residual streams; then 40 blocks, each a token mixer and maybe an
 * FFN, each read from and written to the streams through fixed weights; then the final read
 * and the output.
 *
 * Attention is dense: llama.cpp's sparse selection (DSA) keeps every position up to its
 * top_k (2048), so the two agree there; past it they do not.
 */

#include "rf_nemochonk.h"
#include "rf_ops.h"
#include "rf_sample.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Called with intermediate tensors under llama.cpp's names ("attn_norm", "l_out", ...),
 * layer -1 for those outside the blocks. After the stream has been synchronized; data is a
 * device pointer to count values, the pass's tokens' one after another (count / tokens a
 * token): int32 for "ffn_moe_topk", float otherwise. The callback may overwrite them; the pass
 * goes on from what it leaves there. A prefill pass traces the output's tensors of its last
 * token only.
 */
typedef void (*rf_nemochonk_trace_fn)(void *ctx, const char *name, int layer, void *data,
                                      size_t count, uint32_t tokens);

struct rf_nemochonk_forward_options {
    uint32_t max_context; /* tokens */
    /* The most tokens of a prefill pass (rf_nemochonk_forward_prefill), at least 1; batches
     * take up to RF_BATCH_MAX (rf_ops.h) whatever it is. The scratch grows with it. */
    uint32_t max_tokens;
    /* Round every product's input as llama.cpp's CPU backend does (Q8_0, for the Q8_0 and
     * MXFP4 weights): closer to its golden dumps, for checking. Otherwise f32 inputs. */
    bool llama_rounding;
    /* Force F16 MQA KV cache instead of packed per-32 symmetric INT4 KV cache (llama_rounding
     * and tracing always use F16). */
    bool kv_f16;
    /* Passes of up to RF_BATCH_MAX tokens can be taken back (rf_nemochonk_forward_rewind): GDP's
     * states are kept as they were after each token of a pass (RF_BATCH_MAX + 1 copies, ~225
     * MiB). */
    bool rewind;
    /* Drafting with the model's drafter (rf_nemochonk_load_drafter before, and rewind), for
     * rf_nemochonk_forward_draft: its picks come from the output's first draft_vocab rows
     * (1 to RF_NEMOCHONK_VOCAB), the vocabulary's most common tokens first. */
    bool drafter;
    uint32_t draft_vocab;
    /* And up to draft_context more (draft_vocab + draft_context at most RF_NEMOCHONK_VOCAB):
     * the context's tokens past draft_vocab, as they come, until a reset. 0: none. */
    uint32_t draft_context;
    /* Use the 1,536-col 1-bit sign shortlist + exact GatherGemv over all 262,144 vocab tokens
     * when drafting with MTP (requires draft_vocab == RF_NEMOCHONK_VOCAB and draft_context == 0).
     */
    bool draft_shortlist;
    /* Use the RaBitQ 1+2-bit Walsh-Hadamard pre-ReLU^2 screen on routed MXFP4 up_exps during
     * decode and speculative verify (T = 1..RF_BATCH_MAX) when built on model load. */
    bool up_screen;
    /* Use on-load 3.50-bpw asymmetric Q3_A copies of GDP q, k, v, gate during decode and
     * speculative verify (T = 1..RF_NEMOCHONK_BATCH_MAX) when built on model load. */
    bool gdp_q3;
    /* Independent conversations (each its KV caches, states and snapshots); 0 means 1.
     * Weights, scratch and stream are shared. */
    uint32_t sequences;
    rf_nemochonk_trace_fn trace; /* may be null */
    void *trace_ctx;
};

struct rf_nemochonk_forward;

/* Allocates the caches, states and scratch for a model. False on a bad option or an
 * allocation failure. */
[[nodiscard]] bool rf_nemochonk_forward_create(const struct rf_nemochonk_model *model,
                                               const struct rf_nemochonk_forward_options *options,
                                               struct rf_nemochonk_forward **out);

void rf_nemochonk_forward_free(struct rf_nemochonk_forward *f);

/*
 * Makes sequence `sequence` (below options.sequences) the current one: the calls after are about
 * it. The other sequences are untouched. False if out of range.
 */
[[nodiscard]] bool rf_nemochonk_forward_use(struct rf_nemochonk_forward *f, uint32_t sequence);
[[nodiscard]] uint32_t rf_nemochonk_forward_sequences(const struct rf_nemochonk_forward *f);

/*
 * Copies sequence `from` (its caches, states, snapshots and drafter state) into the current
 * sequence; after it the two go on independently. A sequence a call failed on starts again
 * here. False if `from` is out of range, failed, or on a HIP error.
 */
[[nodiscard]] bool rf_nemochonk_forward_clone(struct rf_nemochonk_forward *f, uint32_t from);

/*
 * Runs one token at the next position. logits, if not null, receives RF_NEMOCHONK_VOCAB
 * floats; argmax, if not null, the most likely next token (the first of equal logits). False
 * on a bad token, a HIP error (every later call fails too) or a full context.
 */
[[nodiscard]] bool rf_nemochonk_forward_token(struct rf_nemochonk_forward *f, int32_t token,
                                              float *logits, int32_t *argmax);

/*
 * Runs n tokens (1 to RF_BATCH_MAX) at the next n positions, each with the bits it gets in a
 * pass of its own: logits n x RF_NEMOCHONK_VOCAB and argmax n, each token's, if not null.
 */
[[nodiscard]] bool rf_nemochonk_forward_batch(struct rf_nemochonk_forward *f, const int32_t *tokens,
                                              uint32_t n, float *logits, int32_t *argmax);

struct rf_nemochonk_batch_slot {
    const int32_t *tokens;
    float *logits;
    int32_t *argmax;
    uint32_t seq;
    uint32_t n;
};

/* Runs `n_slots` distinct sequences in one shared weight pass (total tokens <=
 * RF_NEMOCHONK_BATCH_MAX). */
[[nodiscard]] bool rf_nemochonk_forward_step_batch(struct rf_nemochonk_forward *f,
                                                   const struct rf_nemochonk_batch_slot *slots,
                                                   uint32_t n_slots);

/*
 * Runs a speculative tree of n tokens (1 to RF_BATCH_MAX) in topological order: parents[0] == -1
 * (anchor at the current position) and 0 <= parents[i] < i for each draft node i > 0. Every
 * root-to-leaf path gets the exact bits of running those tokens one at a time. Follow with
 * rf_nemochonk_forward_keep_tree to compact the winning path into the KV cache and GDP state.
 */
[[nodiscard]] bool rf_nemochonk_forward_batch_tree(struct rf_nemochonk_forward *f,
                                                   const int32_t *tokens, const int8_t *parents,
                                                   uint32_t n, float *logits, int32_t *argmax);

/*
 * Compacts the winning root-to-leaf path[0..keep) (1 <= keep <= n, path[0] == 0) of the last
 * rf_nemochonk_forward_batch_tree call into the sequence's KV cache, GDP state, and drafter state.
 */
[[nodiscard]] bool rf_nemochonk_forward_keep_tree(struct rf_nemochonk_forward *f,
                                                  const uint32_t *path, uint32_t keep, uint32_t n);

/*
 * Runs n tokens (1 to max_tokens) at the next n positions, for the last one's logits and argmax
 * (each if not null). Up to RF_BATCH_MAX tokens with a batch's bits; more on the matrix
 * instructions, unless llama_rounding: the Q8_0 products and the experts' with f16 inputs, so
 * other bits (close: the tests bound the difference).
 */
[[nodiscard]] bool rf_nemochonk_forward_prefill(struct rf_nemochonk_forward *f,
                                                const int32_t *tokens, uint32_t n, float *logits,
                                                int32_t *argmax);

/* A prompt of any length (at least 1 token) in passes of rf_nemochonk_forward_prefill; logits
 * and argmax for its last token, as there. */
[[nodiscard]] bool rf_nemochonk_forward_prompt(struct rf_nemochonk_forward *f,
                                               const int32_t *tokens, size_t n, float *logits,
                                               int32_t *argmax);

/* Runs n pre-computed embedding rows (each RF_NEMOCHONK_HIDDEN floats, e.g. from the vision
 * encoder) in passes of up to max_tokens; logits and argmax for the last row, each if not null.
 * With a drafter, the MTP head catches up over the same rows immediately. */
[[nodiscard]] bool rf_nemochonk_forward_embd(struct rf_nemochonk_forward *f, const float *embd,
                                             size_t n, float *logits, int32_t *argmax);

/* Whether f drafts (options.drafter). */
[[nodiscard]] bool rf_nemochonk_forward_drafts(const struct rf_nemochonk_forward *f);

/* Whether f drafts with the 1-layer MTP head (options.drafter and model->mtp != null). */
[[nodiscard]] bool rf_nemochonk_forward_has_mtp(const struct rf_nemochonk_forward *f);

/*
 * Sets the RaBitQ LM-head screen margin for passes that return host logits (finite margin <= 0:
 * exact logits for every token within `margin` of the peak; NaN disables screening for host
 * logits, leaving argmax-only passes screened at margin 0).
 */
void rf_nemochonk_forward_set_screen_margin(struct rf_nemochonk_forward *f, float margin);

/*
 * Sets an optional host buffer of RF_NEMOCHONK_BATCH_MAX sparse-logit rows populated by the
 * RaBitQ LM-head screen on screened sampled passes (avoiding full-vocab D2H copies). Null
 * disables sparse output; when a pass falls back to dense logits, count is set to 0.
 */
void rf_nemochonk_forward_set_sparse_logits(struct rf_nemochonk_forward *f,
                                            struct rf_sparse_logits *out);

/* The position the next token takes. */
[[nodiscard]] uint32_t rf_nemochonk_forward_position(const struct rf_nemochonk_forward *f);

/*
 * Takes back the end of the last pass (options.rewind): keeps its first `keep` tokens (1 to the
 * pass's n), as if it had been a pass of those alone; their logits stand. Only after a pass of
 * up to RF_BATCH_MAX tokens and before anything else but another rewind, which keeps no more
 * than this one did (a snapshot, a restore or a reset too ends it). False otherwise, and
 * nothing changes.
 */
[[nodiscard]] bool rf_nemochonk_forward_rewind(struct rf_nemochonk_forward *f, uint32_t keep);

enum {
    RF_NEMOCHONK_DRAFT_MAX = RF_NEMOCHONK_BATCH_MAX - 1 /* drafts of rf_nemochonk_forward_draft */
};

/*
 * Drafts (options.drafter) up to n (1 to RF_NEMOCHONK_DRAFT_MAX) tokens to follow `next`, the
 * token the model takes at its position next: each the drafter's most likely (the first of
 * equal logits), the first from next and the model's hidden state at the position before it,
 * each later from the draft before it and the drafter's own hidden state (llama.cpp's
 * draft-mtp). Stops before a draft whose probability is under p_min (0 to 1), or where next
 * and the drafts would no longer fit in the context in one batch; *made says how many were
 * written to drafts.
 *
 * The drafter keeps an attention cache of its own, which follows the model's tokens: it takes
 * those the model took since it last drafted with next, in one pass (or first, when they are
 * many). A pass of the model also has it take them first when they no longer fit its waiting
 * room (more than max_tokens). Ends the last pass's rewind. False on a bad argument, at position
 * 0 or on a HIP error.
 */
[[nodiscard]] bool rf_nemochonk_forward_draft(struct rf_nemochonk_forward *f, int32_t next,
                                              uint32_t n, float p_min, int32_t *drafts,
                                              uint32_t *made);

/*
 * Like rf_nemochonk_forward_draft, but samples each draft from the MTP drafter's top-16
 * candidates shaped by `sp` (including remapped context rows past draft_vocab) and writes each
 * step's sparse proposal distribution to `dists[0 .. *made)` for lossless rejection sampling
 * (rf_sample_verify).
 */
[[nodiscard]] bool rf_nemochonk_forward_draft_sample(struct rf_nemochonk_forward *f, int32_t next,
                                                     uint32_t n, float p_min,
                                                     const struct rf_sample_params *sp,
                                                     rf_uniform_fn uniform, void *rng_ctx,
                                                     int32_t *drafts, struct rf_draft_dist *dists,
                                                     uint32_t *made);

/*
 * Adaptive Tree-MTP drafting (requires rf_nemochonk_forward_has_mtp): proposes up to n draft
 * nodes in topological order into drafts[0..*made) with parents in parents[0..*made) (relative to
 * the full batch where node 0 is `next`), branching up to width 2 when uncertain and staying a
 * pure linear chain when confident. When `sp` is non-null (sampled), fills dists[0..*made) with
 * each child's sparse proposal distribution for rf_sample_verify_tree.
 */
[[nodiscard]] bool rf_nemochonk_forward_draft_tree(struct rf_nemochonk_forward *f, int32_t next,
                                                   uint32_t n, float p_min,
                                                   const struct rf_sample_params *sp,
                                                   rf_uniform_fn uniform, void *rng_ctx,
                                                   int32_t *drafts, int8_t *parents,
                                                   struct rf_draft_dist *dists, uint32_t *made);

/* Back to position 0, the states zeroed and the snapshots gone; after a failed call too. False
 * on a HIP error. */
[[nodiscard]] bool rf_nemochonk_forward_reset(struct rf_nemochonk_forward *f);

/*
 * Snapshots, each kept until it is replaced, a reset, or a restore to an earlier one: GDP's
 * states at a position (~25 MiB; the caches are by position and need none). Two, for a caller's
 * two kinds of place (rf_engine: where the model's reply starts, and where the prompt's first
 * message ends).
 */
enum {
    RF_NEMOCHONK_SNAPSHOTS = 4
};

/* Keeps snapshot `snapshot` (below RF_NEMOCHONK_SNAPSHOTS) at the position. False for no such
 * snapshot, after a failed call, or on a HIP error. */
[[nodiscard]] bool rf_nemochonk_forward_save(struct rf_nemochonk_forward *f, uint32_t snapshot);

/*
 * Goes back to snapshot `snapshot`: the position becomes its position, and the model goes on
 * from there as if nothing had run since; snapshots past it go. Only while the position is at
 * or past it and there was no reset since; the tokens before it must be the ones it saw, which
 * the caller knows. False otherwise, and nothing changes.
 */
[[nodiscard]] bool rf_nemochonk_forward_restore(struct rf_nemochonk_forward *f, uint32_t snapshot);

/* Snapshot `snapshot`'s position, or UINT32_MAX for none. */
[[nodiscard]] uint32_t rf_nemochonk_forward_saved(const struct rf_nemochonk_forward *f,
                                                  uint32_t snapshot);

struct rf_kvcache_io;

/* Serializes or restores the current sequence's KV caches, GDP state, and MTP drafter state. */
[[nodiscard]] bool rf_nemochonk_forward_save_state(struct rf_nemochonk_forward *f,
                                                   struct rf_kvcache_io *io);
[[nodiscard]] bool rf_nemochonk_forward_load_state(struct rf_nemochonk_forward *f,
                                                   struct rf_kvcache_io *io, uint32_t *pos_out);

#endif

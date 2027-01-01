#ifndef RF_INKLING_FORWARD_H
#define RF_INKLING_FORWARD_H

/*
 * The Inkling 2 forward pass on the GPU, one token at a time: token id in, logits out. It
 * follows llama.cpp's graph (src/models/inkling2.cpp, inkling2-loop.cpp; LEARNINGS.md 2): six
 * prelude layers, the twelve core layers three times with loop messages from the second pass
 * on, six coda layers, then the output. Each of the 48 layer visits keeps its own KV cache
 * and short-convolution history.
 *
 * Tokens go in batches of up to RF_BATCH_MAX (rf_ops.h) at consecutive positions, from 0.
 * A batch gives each token the same bits as running its tokens one at a time: every kernel
 * does each token's arithmetic as it would alone. So a prompt can go in as batches, and a
 * speculative decoder can check several drafted tokens in one pass and keep a prefix of them
 * (rf_inkling_forward_rewind).
 */

#include "rf_inkling_model.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Called with intermediate tensors under llama.cpp's names ("Qcur", "l_out", ...), slot the
 * layer visit's cache slot (-1 for result_norm and result_output), after the stream has been
 * synchronized. data is a device pointer to count values: int32 for "ffn_moe_topk", float
 * otherwise. Only valid during the call. For a batch of n tokens, count is n times one
 * token's, token after token; "result_output" then has RF_INKLING_VOCAB_PADDED values per token.
 *
 * The callback may overwrite the values; the pass goes on from what it leaves there. A test
 * uses that to feed llama.cpp's own tensors back in, so that every op is checked on llama.cpp's
 * inputs.
 */
enum {
    RF_INKLING_FEATURES = 4 /* target features the DSpark drafter reads */
};

typedef void (*rf_inkling_trace_fn)(void *ctx, const char *name, int slot, void *data,
                                    size_t count);

struct rf_inkling_forward_options {
    uint32_t max_context; /* tokens; at most RF_INKLING_ATTENTION_MAX_KEYS (rf_ops.h) */
    /*
     * Round every matmul input as llama.cpp's CPU backend does (Q8_K, Q8_0): much closer to
     * its golden dumps, for checking. Otherwise f32 inputs.
     */
    bool llama_rounding;
    rf_inkling_trace_fn trace; /* may be null */
    void *trace_ctx;
    /*
     * Keep the DSpark drafter's target features of each batch (rf_inkling_forward_features): the
     * inputs of the layer visits in feature_visits, RF_INKLING_VISITS meaning the final norm
     * output.
     */
    bool features;
    uint32_t feature_visits[RF_INKLING_FEATURES];
    /*
     * Keep every row for the window layers too, instead of a ring of their window and a
     * batch: the same results with more memory, for testing the ring.
     */
    bool full_window_caches;
    /*
     * 0: exact attention only. Otherwise also keep the two-tier copy of the global keys and
     * values (rf_inkling_tier.h, 448 bytes a position for the 8 global visits), and let global
     * attention read only each query's tier_top best keys by it, and its newest
     * RF_INKLING_REL_EXTENT. rf_inkling_forward_set_tier_top changes how many (0: exact again).
     * Batches of more than RF_BATCH_MAX tokens (prefill) attend exactly, and fill the tier.
     */
    uint32_t tier_top;
    /*
     * With tier_top: also add what the keys global attention leaves out would give, from the
     * tier alone (rf_inkling_tier_tail: their approximate logits, values as scaled signs).
     * rf_inkling_forward_set_tier_tail turns it on and off.
     */
    bool tier_tail;
    /*
     * Sequences held at once (0: 1), each with its own caches, convolution histories, two-tier
     * copy and snapshots; the scratch and stream are shared. One is current
     * (rf_inkling_forward_use): every call is about it.
     */
    uint32_t sequences;
    /* Snapshots of a sequence can be kept (rf_inkling_forward_save): the histories and the
     * window layers' last RF_INKLING_WINDOW keys and values, 164 MiB each (40 window visits). */
    bool snapshot;
    /* Keep T = 1 and T <= RF_BATCH_MAX bit-invariant on EXL3 models (speculative verification). */
    bool batch_invariant;
};

struct rf_inkling_forward;

/* Allocates caches and scratch for a model. False on a bad option or allocation failure. */
[[nodiscard]] bool rf_inkling_forward_create(const struct rf_inkling_model *model,
                                             const struct rf_inkling_forward_options *options,
                                             struct rf_inkling_forward **out);

void rf_inkling_forward_free(struct rf_inkling_forward *f);

/* Forgets the sequence: back to position 0, caches and histories cleared.
 *
 * A sequence in which a pass, a rewind, a snapshot or a clone failed on the device holds what
 * nobody knows: every call about it is refused (false), and it lends nothing to a clone, until
 * it is reset or made a clone of another. The other sequences go on as they were. */
[[nodiscard]] bool rf_inkling_forward_reset(struct rf_inkling_forward *f);

/* The position the next token will take. */
[[nodiscard]] uint32_t rf_inkling_forward_position(const struct rf_inkling_forward *f);

/*
 * For benchmarks: the next token goes to position pos (below max_context), with whatever the
 * caches hold. What comes out is meaningless; how long it takes is that of real text.
 */
[[nodiscard]] bool rf_inkling_forward_seek(struct rf_inkling_forward *f, uint32_t pos);

/* How many keys global attention takes by the tier from the next batch on; 0: every key.
 * False if f keeps no tier (tier_top was 0) and top is not 0. */
[[nodiscard]] bool rf_inkling_forward_set_tier_top(struct rf_inkling_forward *f, uint32_t top);

/* Whether tiered attention adds the tail (options.tier_tail) from the next batch on. False if
 * f keeps no tier and on is true. */
[[nodiscard]] bool rf_inkling_forward_set_tier_tail(struct rf_inkling_forward *f, bool on);

/*
 * Runs one token at the next position. If logits is not null it receives RF_INKLING_VOCAB floats
 * (the padding dropped); otherwise the output projection is skipped. False on a HIP error or
 * a full context.
 */
[[nodiscard]] bool rf_inkling_forward_token(struct rf_inkling_forward *f, int32_t token,
                                            float *logits);

/*
 * Runs n tokens (1 to RF_BATCH_MAX) at the next n positions. logits, if not null, receives
 * n x RF_INKLING_VOCAB floats; argmax, if not null, each token's most likely next token (the first
 * of equal logits). With both null the output projection is skipped. False on a bad argument, a HIP
 * error or a full context.
 */
[[nodiscard]] bool rf_inkling_forward_batch(struct rf_inkling_forward *f, const int32_t *tokens,
                                            uint32_t n, float *logits, int32_t *argmax);

struct rf_inkling_batch_slot {
    const int32_t *tokens;
    float *logits;
    int32_t *argmax;
    uint32_t seq;
    uint32_t n;
};

/* Runs `n_slots` distinct sequences in one shared weight pass (total tokens <= RF_BATCH_MAX). */
[[nodiscard]] bool rf_inkling_forward_step_batch(struct rf_inkling_forward *f,
                                                 const struct rf_inkling_batch_slot *slots,
                                                 uint32_t n_slots);

enum {
    RF_INKLING_PREFILL_MAX = 2048 /* tokens of rf_inkling_forward_prefill */
};

/*
 * Makes sequence `sequence` (below options.sequences) the current one: the calls after are
 * about it, and the others stay as they are. False if there is no such sequence.
 */
[[nodiscard]] bool rf_inkling_forward_use(struct rf_inkling_forward *f, uint32_t sequence);
[[nodiscard]] uint32_t rf_inkling_forward_sequences(const struct rf_inkling_forward *f);

/*
 * Snapshots of the current sequence (options.snapshot), each kept until it is replaced, the
 * sequence resets, or it goes back to an earlier one: the convolution histories and the window
 * layers' rings at a position (the global layers' caches are by position and need none). Two,
 * as Qwen4's (rf_engine: where the model's reply starts, and where the first message ends).
 */
enum {
    RF_INKLING_SNAPSHOTS = 4
};

/* Keeps snapshot `snapshot` (below RF_INKLING_SNAPSHOTS) at the position; the last pass can no
 * longer be rewound. False without the option, for no such snapshot, or on a HIP error. */
[[nodiscard]] bool rf_inkling_forward_save(struct rf_inkling_forward *f, uint32_t snapshot);

/*
 * Goes back to snapshot `snapshot`: the position becomes its position, and the model goes on
 * from there as if nothing had run since; snapshots past it go. Only while the position is at
 * or past it and there was no reset since. False otherwise, and nothing changes.
 */
[[nodiscard]] bool rf_inkling_forward_restore(struct rf_inkling_forward *f, uint32_t snapshot);

/* Snapshot `snapshot`'s position, or UINT32_MAX for none. */
[[nodiscard]] uint32_t rf_inkling_forward_saved(const struct rf_inkling_forward *f,
                                                uint32_t snapshot);

/* Makes the current sequence a copy of sequence `from`: its position, state and snapshots.
 * False for no such sequence, or on a HIP error. */
[[nodiscard]] bool rf_inkling_forward_clone(struct rf_inkling_forward *f, uint32_t from);

/*
 * Runs n tokens (1 to RF_INKLING_PREFILL_MAX) at the next n positions, for a prompt: logits
 * (RF_INKLING_VOCAB floats) and argmax, either may be null, of the last token only. Not with a
 * trace, and not rewound (rf_inkling_forward_rewind refuses until the next batch). The first call
 * with more than RF_BATCH_MAX tokens grows the scratch to 4 GiB (2 MiB a token of
 * RF_INKLING_PREFILL_MAX).
 */
[[nodiscard]] bool rf_inkling_forward_prefill(struct rf_inkling_forward *f, const int32_t *tokens,
                                              uint32_t n, float *logits, int32_t *argmax);

/*
 * Runs n precomputed embedding rows (1 to RF_INKLING_PREFILL_MAX, each RF_INKLING_HIDDEN floats,
 * host memory) at the next n positions, bypassing token_embd_norm as llama.cpp does for vision
 * embeddings. logits and argmax (either may be null) receive the last row's output only. Not
 * rewound. Populates rf_inkling_forward_features when options.features is set.
 */
[[nodiscard]] bool rf_inkling_forward_embd(struct rf_inkling_forward *f, const float *embd,
                                           uint32_t n, float *logits, int32_t *argmax);

/*
 * Keeps only the first `keep` tokens of the last batch: the position goes back to just after
 * them, and the convolution histories to what they were then. (Their KV rows past it are
 * left; the next batch overwrites them.) False if keep is more than the last batch had, or
 * less than a batch of one token (single tokens keep no backup).
 */
[[nodiscard]] bool rf_inkling_forward_rewind(struct rf_inkling_forward *f, uint32_t keep);

/*
 * The last batch's target features, if options.features: up to RF_INKLING_PREFILL_MAX x
 * RF_INKLING_FEATURES x RF_INKLING_HIDDEN floats on the device, token after token. Null otherwise.
 */
[[nodiscard]] const float *rf_inkling_forward_features(const struct rf_inkling_forward *f);

/* Set LM-head RaBitQ screening margin (finite <= 0 for min_p screening; NaN to disable). */
void rf_inkling_forward_set_screen_margin(struct rf_inkling_forward *f, float margin);

struct rf_sparse_logits;

/* Optional host buffer (at least RF_BATCH_MAX entries) populated with exact surviving (id, logit)
 * pairs when LM-head screening runs, avoiding dense D2H vocab copies. */
void rf_inkling_forward_set_sparse_logits(struct rf_inkling_forward *f,
                                          struct rf_sparse_logits *out);

struct rf_kvcache_io;

/* Serializes or restores the current sequence's KV caches and convolution histories. */
[[nodiscard]] bool rf_inkling_forward_save_state(struct rf_inkling_forward *f,
                                                 struct rf_kvcache_io *io);
[[nodiscard]] bool rf_inkling_forward_load_state(struct rf_inkling_forward *f,
                                                 struct rf_kvcache_io *io, uint32_t *pos_out);

#endif

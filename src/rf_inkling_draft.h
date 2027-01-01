#ifndef RF_INKLING_DRAFT_H
#define RF_INKLING_DRAFT_H

/*
 * The DSpark drafter of Inkling 2 Mini (dspark-Inkling-2-Mini-Q8_0.gguf, architecture dflash;
 * LEARNINGS.md 2.6), after llama.cpp's src/models/dflash.cpp and dspark.cpp and the driver in
 * common/speculative.cpp:
 *
 * - Injection. Every token the target model commits at position p leaves its target features
 *   (the inputs of visits 5, 23 and 41 and the final norm output; rf_inkling_forward_features).
 * Each of the drafter's 3 layers mixes them into one vector (ctx_mix, rms_norm), projects it to a
 *   context K and V (K normed and rotated at p), and stores them at p in its KV cache. A
 *   fourth mix, f_rnn, is kept for the Markov head.
 * - A block. To draft n tokens after the last committed token `anchor` (at position pos0, not
 *   yet in the target), the drafter runs the block [anchor, mask_1 .. mask_n] at positions
 *   pos0 .. pos0 + n through its 3 dense layers. Attention is non-causal: every block token
 *   sees the whole block and the injected context (layers 0 and 2 only the last 1024
 *   positions before pos0). The target's output projection gives base logits at the mask
 *   positions, and the Markov head walks them in order: a recurrent state over the previous
 *   token, the block position's hidden state and f_rnn of pos0 - 1 adds a bias to the logits;
 *   the greedy pick is the draft and the next step's previous token.
 *
 * Token embeddings and the output projection are the target's.
 */

#include "rf_inkling_model.h"
#include "rf_sample.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_INKLING_DRAFT_LAYERS = 3,
    RF_INKLING_DRAFT_FF = 9216,
    RF_INKLING_DRAFT_BLOCK = 8,    /* anchor + up to 7 drafts */
    RF_INKLING_DRAFT_WINDOW = 1025 /* sliding window: a key at most 1024 positions back */
};

struct rf_inkling_draft_model;
struct rf_inkling_draft;

/* Maps and checks the drafter file and copies it to the device; false with a message. */
[[nodiscard]] bool rf_inkling_draft_model_load(const char *path,
                                               struct rf_inkling_draft_model **out, char *error,
                                               size_t error_size);

void rf_inkling_draft_model_free(struct rf_inkling_draft_model *model);

/* Caches and scratch for drafting against `target`, up to max_context positions. False if
 * the target's output head is not Q6_K, which rf_inkling_draft_block reads it as. */
[[nodiscard]] bool rf_inkling_draft_create(const struct rf_inkling_draft_model *model,
                                           const struct rf_inkling_model *target,
                                           uint32_t max_context, struct rf_inkling_draft **out);

void rf_inkling_draft_free(struct rf_inkling_draft *d);

/* Forgets every injected position. */
void rf_inkling_draft_reset(struct rf_inkling_draft *d);

/* For benchmarks: pos positions injected, with whatever the caches hold. */
[[nodiscard]] bool rf_inkling_draft_seek(struct rf_inkling_draft *d, uint32_t pos);

/* Positions injected so far: the next injection goes there, and a block's anchor too. */
[[nodiscard]] uint32_t rf_inkling_draft_position(const struct rf_inkling_draft *d);

/*
 * Snapshots, as the target's (rf_inkling_forward_save): the position and the state of its last
 * token (the caches are by position and need none). Each is kept until it is replaced, a reset,
 * or a restore to an earlier one.
 */
enum {
    RF_INKLING_DRAFT_SNAPSHOTS = 4
};

/* Keeps snapshot `snapshot` at the position. False for no such snapshot or on a HIP error. */
[[nodiscard]] bool rf_inkling_draft_save(struct rf_inkling_draft *d, uint32_t snapshot);

/* Goes back to snapshot `snapshot`, if there is one at or before the position; later ones go.
 * False otherwise, and nothing changes. */
[[nodiscard]] bool rf_inkling_draft_restore(struct rf_inkling_draft *d, uint32_t snapshot);

/* Makes d a copy of `from`, a drafter of the same model and context: its positions, caches and
 * snapshots. False on a HIP error, or if they differ. */
[[nodiscard]] bool rf_inkling_draft_copy(struct rf_inkling_draft *d,
                                         const struct rf_inkling_draft *from);

/*
 * Injects n target tokens' features (device, n x RF_INKLING_FEATURES x RF_INKLING_HIDDEN, as
 * rf_inkling_forward_features gives them) at the next n positions: any number, a whole prefill pass
 * at once. Waits for the work to finish, so the features may be overwritten after it returns.
 * False on a HIP error or a full context.
 */
[[nodiscard]] bool rf_inkling_draft_inject(struct rf_inkling_draft *d, const float *features,
                                           uint32_t n);

/*
 * Drafts up to n tokens (1 to RF_INKLING_DRAFT_BLOCK - 1) to follow `anchor`, the token at the next
 * position, greedily. Drafting stops before the first draft whose probability under the
 * drafter is below p_min (0 to 1; 0 drafts all n); *made says how many were written to
 * drafts (0 to n). Needs at least one injected position. False on a bad argument or HIP
 * error.
 */
[[nodiscard]] bool rf_inkling_draft_block(struct rf_inkling_draft *d, int32_t anchor, uint32_t n,
                                          float p_min, int32_t *drafts, uint32_t *made);

/*
 * Like rf_inkling_draft_block, but samples each draft from the Markov head's top-16 candidates
 * shaped by `sp` and writes each step's sparse proposal distribution to `dists[0 .. *made)` for
 * lossless rejection sampling (rf_sample_verify).
 */
[[nodiscard]] bool rf_inkling_draft_block_sample(struct rf_inkling_draft *d, int32_t anchor,
                                                 uint32_t n, float p_min,
                                                 const struct rf_sample_params *sp,
                                                 rf_uniform_fn uniform, void *rng_ctx,
                                                 int32_t *drafts, struct rf_draft_dist *dists,
                                                 uint32_t *made);

struct rf_kvcache_io;

/* Serializes or restores the drafter's KV caches and Markov context feature. */
[[nodiscard]] bool rf_inkling_draft_save_state(struct rf_inkling_draft *d,
                                               struct rf_kvcache_io *io);
[[nodiscard]] bool rf_inkling_draft_load_state(struct rf_inkling_draft *d, struct rf_kvcache_io *io,
                                               uint32_t *pos_out);

#endif

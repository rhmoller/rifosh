#ifndef RF_NEMOCHONK_FORWARD_H
#define RF_NEMOCHONK_FORWARD_H

/*
 * The NemoChonk forward pass on the GPU, a token at a time: token id in, logits out. It
 * follows llama.cpp's graph (src/models/nemochonk.cpp, notes/2026-12-18-nemochonk-forward.md).
 * The embedding goes into 3 residual streams; then 40 blocks, each a token mixer and maybe an
 * FFN, each read from and written to the streams through fixed weights; then the final read
 * and the output.
 *
 * Attention is dense: llama.cpp's sparse selection (DSA) keeps every position up to its
 * top_k (2048), so the two agree there; past it they do not.
 */

#include "rf_nemochonk.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Called with intermediate tensors under llama.cpp's names ("attn_norm", "l_out", ...),
 * layer -1 for those outside the blocks. After the stream has been synchronized; data is a
 * device pointer to count values: int32 for "ffn_moe_topk", float otherwise. The callback may
 * overwrite them; the pass goes on from what it leaves there.
 */
typedef void (*rf_nemochonk_trace_fn)(void *ctx, const char *name, int layer, void *data,
                                      size_t count);

struct rf_nemochonk_forward_options {
    uint32_t max_context; /* tokens */
    /* Round every product's input as llama.cpp's CPU backend does (Q8_0, for the Q8_0 and
     * MXFP4 weights): closer to its golden dumps, for checking. Otherwise f32 inputs. The KV
     * cache is f16 either way. */
    bool llama_rounding;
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
 * Runs one token at the next position. logits, if not null, receives RF_NEMOCHONK_VOCAB
 * floats; argmax, if not null, the most likely next token (the first of equal logits). False
 * on a bad token, a HIP error (every later call fails too) or a full context.
 */
[[nodiscard]] bool rf_nemochonk_forward_token(struct rf_nemochonk_forward *f, int32_t token,
                                              float *logits, int32_t *argmax);

#endif

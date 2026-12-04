#ifndef RF_FORWARD_H
#define RF_FORWARD_H

/*
 * The Inkling 2 forward pass on the GPU, one token at a time: token id in, logits out. It
 * follows llama.cpp's graph (src/models/inkling2.cpp, inkling2-loop.cpp; LEARNINGS.md 2): six
 * prelude layers, the twelve core layers three times with loop messages from the second pass
 * on, six coda layers, then the output. Each of the 48 layer visits keeps its own KV cache
 * and short-convolution history.
 *
 * A prompt is fed token by token; positions count up from 0.
 */

#include "rf_model.h"

#include <stddef.h>
#include <stdint.h>

/*
 * Called with intermediate tensors under llama.cpp's names ("Qcur", "l_out", ...), slot the
 * layer visit's cache slot (-1 for result_norm and result_output), after the stream has been
 * synchronized. data is a device pointer to count values: int32 for "ffn_moe_topk", float
 * otherwise. Only valid during the call.
 *
 * The callback may overwrite the values; the pass goes on from what it leaves there. A test
 * uses that to feed llama.cpp's own tensors back in, so that every op is checked on llama.cpp's
 * inputs.
 */
typedef void (*rf_trace_fn)(void *ctx, const char *name, int slot, void *data, size_t count);

struct rf_forward_options {
    uint32_t max_context; /* tokens; at most RF_ATTENTION_MAX_KEYS (rf_ops.h) */
    /*
     * Round every matmul input as llama.cpp's CPU backend does (Q8_K, Q8_0): much closer to
     * its golden dumps, for checking. Otherwise f32 inputs.
     */
    bool llama_rounding;
    rf_trace_fn trace; /* may be null */
    void *trace_ctx;
};

struct rf_forward;

/* Allocates caches and scratch for a model. False on a bad option or allocation failure. */
[[nodiscard]] bool rf_forward_create(const struct rf_model *model,
                                     const struct rf_forward_options *options,
                                     struct rf_forward **out);

void rf_forward_free(struct rf_forward *f);

/* Forgets the sequence: back to position 0, caches and histories cleared. */
[[nodiscard]] bool rf_forward_reset(struct rf_forward *f);

/* The position the next token will take. */
[[nodiscard]] uint32_t rf_forward_position(const struct rf_forward *f);

/*
 * Runs one token at the next position. If logits is not null it receives RF_VOCAB floats
 * (the padding dropped); otherwise the output projection is skipped. False on a HIP error or
 * a full context.
 */
[[nodiscard]] bool rf_forward_token(struct rf_forward *f, int32_t token, float *logits);

#endif

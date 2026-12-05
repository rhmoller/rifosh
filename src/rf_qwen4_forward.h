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
    RF_QWEN4_BATCH_MAX = 8,    /* tokens of rf_qwen4_forward_batch */
    RF_QWEN4_PREFILL_MAX = 512 /* tokens of rf_qwen4_forward_prefill */
};

struct rf_qwen4_forward_options {
    uint32_t max_context; /* tokens */
    /* Round every product's input as llama.cpp's CPU backend does (Q8_K, bf16): closer to its
     * golden dumps, for checking. Otherwise f32 inputs. */
    bool llama_rounding;
    rf_qwen4_trace_fn trace; /* may be null */
    void *trace_ctx;
};

struct rf_qwen4_forward;

/* Allocates caches and scratch for a model. False on a bad option or allocation failure. */
[[nodiscard]] bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                                           const struct rf_qwen4_forward_options *options,
                                           struct rf_qwen4_forward **out);

void rf_qwen4_forward_free(struct rf_qwen4_forward *f);

/* Forgets the sequence: back to position 0, states and caches cleared. */
[[nodiscard]] bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f);

/* The position the next token will take. */
[[nodiscard]] uint32_t rf_qwen4_forward_position(const struct rf_qwen4_forward *f);

/*
 * Runs n tokens (1 to RF_QWEN4_BATCH_MAX) at the next n positions. logits, if not null,
 * receives n x RF_QWEN4_VOCAB floats; argmax, if not null, each token's most likely next token
 * (the first of equal logits). With both null the output projection is skipped. False on a
 * bad token or count, a HIP error or a full context.
 */
[[nodiscard]] bool rf_qwen4_forward_batch(struct rf_qwen4_forward *f, const int32_t *tokens,
                                          uint32_t n, float *logits, int32_t *argmax);

/*
 * Runs n tokens (1 to RF_QWEN4_PREFILL_MAX) of a prompt at the next n positions: logits and
 * argmax as rf_qwen4_forward_batch's, for the last token only. Its results differ from
 * batches of RF_QWEN4_BATCH_MAX in the last bits (the products' sums go in another order).
 */
[[nodiscard]] bool rf_qwen4_forward_prefill(struct rf_qwen4_forward *f, const int32_t *tokens,
                                            uint32_t n, float *logits, int32_t *argmax);

/* rf_qwen4_forward_batch of one token. */
[[nodiscard]] bool rf_qwen4_forward_token(struct rf_qwen4_forward *f, int32_t token, float *logits,
                                          int32_t *argmax);

#endif

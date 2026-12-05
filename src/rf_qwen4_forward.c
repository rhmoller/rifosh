#include "rf_qwen4_forward.h"

#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(RF_QWEN4_PLE_CONV + 0 == RF_QWEN4_PLE_TAPS + 0 &&
              RF_QWEN4_PLE_HISTORY + 0 == RF_QWEN4_PLE_HIST + 0);
static_assert(RF_QWEN4_EXPERTS_USED + 0 <= RF_QWEN4_ROUTE_MAX_USED + 0);
/* the batched products: BF16 and Q6_K experts here, Q4_K and Q6_K dense Inkling's */
static_assert(RF_QWEN4_BATCH_MAX + 0 <= RF_QWEN4_TOKENS_MAX + 0 &&
              RF_QWEN4_BATCH_MAX + 0 <= RF_Q4_K_MAX_TOKENS + 0 &&
              RF_QWEN4_BATCH_MAX + 0 <= RF_BATCH_MAX + 0);

enum {
    BATCH = RF_QWEN4_BATCH_MAX,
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
    /* the widest product input a token: the mixer's down (8192), 8 experts x 512 */
    ROUNDED_MAX = WIDTH * BATCH,
};

/* Device scratch for a batch: each buffer holds BATCH tokens' values, token after token. */
struct scratch {
    float *rounded;
    float *res; /* the 4 residual streams */
    float *xn, *down, *lo, *inject_attn, *inject_ffn, *gate, *mixed, *block;
    /* DeltaNet */
    float *qkvz, *conv, *q_l2, *k_l2, *ba, *beta, *g, *delta, *normed, *gated;
    /* attention */
    float *q_full, *q, *k, *v, *scores, *attn;
    /* QSA's indexer */
    float *idx_k, *idx_q, *pooled, *idx_score;
    uint8_t *pick;
    /* MoE */
    float *logits, *probs, *weights, *e_gate, *e_up, *e_act, *e_down, *moe;
    float *s_gate, *s_up, *s_act, *s_down, *s_router;
    int32_t *ids;
    /* PLE */
    float *ple_emb, *ple_key, *ple_value, *key_n, *query_n, *ple_gate, *ple_gated, *ple_normed,
        *ple_conv;
    /* output */
    float *out_logits;
    int32_t *argmax;
};

struct rf_qwen4_forward {
    const struct rf_qwen4_model *m;
    struct rf_qwen4_forward_options o;
    hipStream_t stream;
    bool stream_made;
    bool ok;
    uint32_t pos; /* the batch's first position */
    uint32_t n;   /* its tokens */
    /* Untraced, the mixer's steps run fused (rf_qwen4_hc_post_norm, rf_qwen4_hc_up: the same
     * bits, fewer launches), and a hyper-connection post waits for the next mixer: its inject,
     * or null. Traced, every step runs alone, so that a trace can replace its output. */
    const float *post_inject;
    int32_t *tokens; /* host: the sequence so far, for the PLE's n-grams */

    void *state_block; /* everything below, in one allocation */
    size_t state_bytes;
    float *conv_history[RF_QWEN4_LAYERS]; /* DeltaNet: 8192 x 3 */
    float *ssm_state[RF_QWEN4_LAYERS];    /* DeltaNet: 32 x 128 x 128 */
    uint16_t *k_cache[RF_QWEN4_LAYERS];   /* attention: max_context x 512, f16 */
    uint16_t *v_cache[RF_QWEN4_LAYERS];
    uint16_t *idx_raw[RF_QWEN4_LAYERS];    /* QSA: max_context x 128 raw indexer keys, f16 */
    uint16_t *idx_pooled[RF_QWEN4_LAYERS]; /* and a pooled key a block of 4 */
    float *ple_history;                    /* WIDTH x 9 */
    size_t pools;                          /* blocks of max_context */

    void *scratch_block;
    struct scratch s;
    float host_rows[(size_t)HIDDEN * BATCH]; /* staging for the gathers */
};

static void launch(struct rf_qwen4_forward *f, hipError_t err, const char *what)
{
    if (f->ok && err != hipSuccess) {
        (void)fprintf(stderr, "rifosh: %s failed: %s\n", what, hipGetErrorString(err));
        f->ok = false;
    }
}

#define LAUNCH(f, expr) launch((f), (f)->ok ? (expr) : hipSuccess, #expr)

/* count: one token's values; the batch's are traced together. */
static void trace(struct rf_qwen4_forward *f, const char *name, int layer, int nth, void *data,
                  size_t count)
{
    if (f->o.trace == nullptr || !f->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->o.trace(f->o.trace_ctx, name, layer, nth, data, count * f->n);
    }
}

/* The input of a product with w, rounded as llama.cpp rounds it if asked: `inputs` inputs of
 * w->k, one after another. */
static const float *product_input(struct rf_qwen4_forward *f, enum rf_qtype type, uint32_t k,
                                  const float *x, uint32_t inputs)
{
    if (!f->o.llama_rounding || type == RF_F32) {
        return x;
    }
    const uint32_t n = k * inputs;
    if (n > ROUNDED_MAX) {
        f->ok = false;
        return x;
    }
    if (type == RF_BF16) {
        LAUNCH(f, rf_qwen4_round_bf16(x, n, f->s.rounded, f->stream));
    } else {
        LAUNCH(f, rf_round_input(type, x, n, f->s.rounded, f->stream));
    }
    return f->s.rounded;
}

/* y = W x for an F32 W of rows x k, the batch's tokens in one launch. */
static void matvec_f32(struct rf_qwen4_forward *f, const float *w, uint32_t rows, uint32_t k,
                       const float *x, float *y)
{
    LAUNCH(f, rf_qwen4_matvec_f32(w, rows, k, x, y, f->n, f->stream));
}

/* y = W x for a dense weight, each of the batch's inputs (w->k apart) to its output. */
static void product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    const uint32_t n = f->n;
    const float *in = product_input(f, w->type, w->k, x, n);
    switch (w->type) {
    case RF_F32:
        matvec_f32(f, (const float *)(const void *)w->data, w->rows, w->k, in, y);
        break;
    case RF_BF16:
        LAUNCH(f, rf_qwen4_matvec_bf16((const uint16_t *)(const void *)w->data, w->rows, w->k, in,
                                       y, n, f->stream));
        break;
    case RF_Q4_K: {
        const struct rf_q4_k_segment segment = {
            .weights = w->data, .x = in, .y = y, .rows = w->rows};
        if (n == 1) {
            LAUNCH(f, rf_matvec_q4_k_segments(&segment, 1, w->k, f->stream));
        } else {
            LAUNCH(f, rf_matvec_q4_k_segments_tokens(&segment, 1, w->k, n, f->stream));
        }
        break;
    }
    case RF_Q6_K:
        if (n == 1) {
            LAUNCH(f, rf_matvec_q6_k(w->data, w->rows, w->k, in, y, f->stream));
        } else {
            LAUNCH(f, rf_matvec_q6_k_tokens(w->data, w->rows, w->k, in, w->k, y, w->rows, n,
                                            f->stream));
        }
        break;
    default:
        f->ok = false;
    }
}

/* y[s] = W[ids[s]] x_s for the batch's selected experts (USED a token): `shared` gives a
 * token's experts its input (w->k a token), otherwise each its own (w->k each). */
static void experts(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x,
                    bool shared, float *y)
{
    const uint32_t n = f->n;
    const float *in = product_input(f, w->type, w->k, x, shared ? n : n * USED);
    const size_t stride = (size_t)w->rows * rf_qtype_row_bytes(w->type, w->k);
    if (w->type == RF_Q4_K && shared) {
        LAUNCH(f, rf_moe_matvec_q4_k_tokens(w->data, stride, w->rows, w->k, f->s.ids, USED, n, in,
                                            w->k, y, f->stream));
    } else if (w->type == RF_Q4_K) {
        LAUNCH(f, rf_moe_matvec_q4_k(w->data, stride, w->rows, w->k, f->s.ids, n * USED, in, w->k,
                                     y, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_moe_matvec_q6_k(w->data, stride, w->rows, w->k, f->s.ids, n * USED,
                                           shared ? USED : 1, in, w->k, y, f->stream));
    }
}

/* A shared expert's product: as an expert of stride 0 if Q4_K or Q6_K (so that it has the bits
 * of the fused kernels, rf_qwen4_gate_up_q4_k and rf_qwen4_down_*), else as any other. */
static void shared_product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x,
                           float *y)
{
    const float *in = product_input(f, w->type, w->k, x, f->n);
    if (w->type == RF_Q4_K) {
        LAUNCH(f, rf_moe_matvec_q4_k_tokens(w->data, 0, w->rows, w->k, f->s.ids, 1, f->n, in, w->k,
                                            y, f->stream));
    } else if (w->type == RF_Q6_K) {
        LAUNCH(f, rf_qwen4_moe_matvec_q6_k(w->data, 0, w->rows, w->k, f->s.ids, f->n, 1, in, w->k,
                                           y, f->stream));
    } else {
        product(f, w, x, y);
    }
}

/* The experts' and the shared expert's down products, in one launch (both Q4_K or Q6_K). */
static void down(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y)
{
    const struct scratch *s = &f->s;
    const uint32_t k = y->down_exps.k;
    const struct rf_qwen4_down_args a = {
        .weights = y->down_exps.data,
        .expert_stride = (size_t)y->down_exps.rows * rf_qtype_row_bytes(y->down_exps.type, k),
        .ids = s->ids,
        .n_ids = f->n * USED,
        .x = product_input(f, y->down_exps.type, k, s->e_act, f->n * USED),
        .shared = y->shared_down.data,
        .shared_x = s->s_act,
        .tokens = f->n,
        .rows = HIDDEN,
        .k = k,
        .y = s->e_down,
        .shared_y = s->s_down};
    if (y->down_exps.type == RF_Q4_K) {
        LAUNCH(f, rf_qwen4_down_q4_k(&a, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_down_q6_k(&a, f->stream));
    }
}

/* The picked experts' and the shared expert's gate, up and swiglu, in one launch (Q4_K). */
static void gate_up(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y)
{
    const struct scratch *s = &f->s;
    const uint32_t k = y->gate_exps.k;
    const struct rf_qwen4_gate_up_args a = {.gate = y->gate_exps.data,
                                            .up = y->up_exps.data,
                                            .expert_stride = (size_t)y->gate_exps.rows *
                                                             rf_qtype_row_bytes(RF_Q4_K, k),
                                            .ids = s->ids,
                                            .n_ids = f->n * USED,
                                            .ids_per_x = USED,
                                            .shared_gate = y->shared_gate.data,
                                            .shared_up = y->shared_up.data,
                                            .tokens = f->n,
                                            .x = product_input(f, RF_Q4_K, k, s->mixed, f->n),
                                            .x_stride = k,
                                            .ff = FF,
                                            .k = k,
                                            .e_act = s->e_act,
                                            .s_act = s->s_act};
    LAUNCH(f, rf_qwen4_gate_up_q4_k(&a, f->stream));
}

static void norm(struct rf_qwen4_forward *f, struct rf_qwen4_norm_args a)
{
    a.tokens = f->n;
    LAUNCH(f, rf_qwen4_norm(&a, f->stream));
}

/* Grouped RMS norm: each of the HC streams of x (HIDDEN apart) by its own part of weight. */
static void grouped_norm(struct rf_qwen4_forward *f, const float *x, const float *weight, float *y)
{
    norm(f, (struct rf_qwen4_norm_args){.x = x,
                                        .x_stride = HIDDEN,
                                        .x_token = WIDTH,
                                        .weight = weight,
                                        .w_stride = HIDDEN,
                                        .y = y,
                                        .y_stride = HIDDEN,
                                        .y_token = WIDTH,
                                        .rows = HC,
                                        .n = HIDDEN,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f});
}

/* RMS norm of `rows` rows of dim a token, contiguous, each by weight (null: none). */
static void head_norm(struct rf_qwen4_forward *f, const float *x, const float *weight,
                      uint32_t rows, uint32_t dim, float *y)
{
    const size_t token = (size_t)rows * dim;
    norm(f, (struct rf_qwen4_norm_args){.x = x,
                                        .x_stride = dim,
                                        .x_token = token,
                                        .weight = weight,
                                        .y = y,
                                        .y_stride = dim,
                                        .y_token = token,
                                        .rows = rows,
                                        .n = dim,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f});
}

/* The residual plus the block's output, weighted by inject ("hc_combine" or "l_last"): now
 * if traced, else with the next mixer's norm. */
static void hc_post(struct rf_qwen4_forward *f, const float *inject, const char *name, int layer)
{
    struct scratch *s = &f->s;
    if (f->o.trace == nullptr) {
        f->post_inject = inject;
        return;
    }
    LAUNCH(f, rf_qwen4_hc_post(s->block, inject, HIDDEN, HC, f->n, s->res, f->stream));
    trace(f, name, layer, 0, s->res, WIDTH);
}

/* A waiting post, now (before something other than a mixer reads the residual). */
static void flush_post(struct rf_qwen4_forward *f)
{
    struct scratch *s = &f->s;
    if (f->post_inject != nullptr) {
        LAUNCH(f, rf_qwen4_hc_post(s->block, f->post_inject, HIDDEN, HC, f->n, s->res, f->stream));
        f->post_inject = nullptr;
    }
}

/* hc_mix in three launches: post (if waiting) and norm, down, and the rest. */
static void hc_mix_fused(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, float *inject)
{
    struct scratch *s = &f->s;
    const struct rf_qwen4_hc_post_norm_args pn = {.block = f->post_inject != nullptr ? s->block
                                                                                     : nullptr,
                                                  .inject = f->post_inject,
                                                  .res = s->res,
                                                  .weight = hc->norm,
                                                  .xn = s->xn,
                                                  .n = HIDDEN,
                                                  .hc = HC,
                                                  .tokens = f->n,
                                                  .eps = f->m->rms_eps};
    f->post_inject = nullptr;
    LAUNCH(f, rf_qwen4_hc_post_norm(&pn, f->stream));
    product(f, &hc->down, s->xn, s->down);
    const struct rf_qwen4_hc_up_args up = {.weights = (const uint16_t *)(const void *)hc->up.data,
                                           .down = s->down,
                                           .xn = s->xn,
                                           .inject = inject,
                                           .gate = s->gate,
                                           .mixed = s->mixed,
                                           .n = HIDDEN,
                                           .hc = HC,
                                           .rank = RANK,
                                           .n_inject = inject != nullptr ? HC : 0,
                                           .tokens = f->n};
    LAUNCH(f, rf_qwen4_hc_up(&up, f->stream));
}

/* A hyper-connection mixer of the residual: into s.mixed, and inject (if not null). */
static void hc_mix(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, int layer, int nth,
                   float *inject)
{
    struct scratch *s = &f->s;
    /* Fused for one token only: in a batch each workgroup of rf_qwen4_hc_up makes every
     * token's lo, and the up product took 72 us for 8 tokens, the separate kernels 24. */
    if (f->o.trace == nullptr && f->n == 1 && hc->up.type == RF_BF16 && hc->up.k == RANK &&
        hc->up.rows == WIDTH && !f->o.llama_rounding) {
        hc_mix_fused(f, hc, inject);
        return;
    }
    flush_post(f);
    grouped_norm(f, s->res, hc->norm, s->xn);
    trace(f, "hc_norm", layer, nth, s->xn, WIDTH);
    product(f, &hc->down, s->xn, s->down);
    const uint32_t n_inject = inject != nullptr ? HC : 0;
    LAUNCH(f, rf_qwen4_hc_low(s->down, RANK, n_inject, HC, f->n, s->lo, inject, f->stream));
    if (inject != nullptr) {
        trace(f, "hc_inject", layer, nth, inject, HC);
    }
    product(f, &hc->up, s->lo, s->gate);
    trace(f, "hc_gate", layer, nth, s->gate, WIDTH);
    LAUNCH(f, rf_qwen4_hc_pre(s->xn, s->gate, HIDDEN, HC, f->n, s->mixed, f->stream));
    if (layer >= 0) { /* the final mixer's is "result_norm" */
        trace(f, "hc_mixed", layer, nth, s->mixed, HIDDEN);
    }
}

/* q or k of the convolution's output (at x), L2-normed per head: rms_norm with eps / 128,
 * times 1 / sqrt(128). */
static void l2_norm(struct rf_qwen4_forward *f, const float *x, float *y)
{
    const uint32_t dim = RF_QWEN4_SSM_DIM;
    norm(f, (struct rf_qwen4_norm_args){.x = x,
                                        .x_stride = dim,
                                        .x_token = RF_QWEN4_SSM_QKV,
                                        .y = y,
                                        .y_stride = dim,
                                        .y_token = SSM_HALF,
                                        .rows = RF_QWEN4_SSM_K_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps / (float)dim,
                                        .post = 1.0f / sqrtf((float)dim)});
}

static void deltanet(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_SSM_DIM;
    product(f, &y->qkv_gate, s->mixed, s->qkvz);
    trace(f, "linear_attn_qkvz", il, 0, s->qkvz, SSM_QKVZ);
    LAUNCH(f, rf_qwen4_ssm_conv(s->qkvz, SSM_QKVZ, y->ssm_conv, f->conv_history[il],
                                RF_QWEN4_SSM_QKV, f->n, s->conv, f->stream));
    trace(f, "conv_output_silu", il, 0, s->conv, RF_QWEN4_SSM_QKV);
    l2_norm(f, s->conv, s->q_l2);
    l2_norm(f, s->conv + SSM_HALF, s->k_l2);
    trace(f, "q_conv_predelta", il, 0, s->q_l2, SSM_HALF);
    trace(f, "k_conv_predelta", il, 0, s->k_l2, SSM_HALF);
    product(f, &y->beta_alpha, s->mixed, s->ba);
    trace(f, "beta_alpha", il, 0, s->ba, (size_t)2 * RF_QWEN4_SSM_V_HEADS);
    LAUNCH(f, rf_qwen4_ssm_gates(s->ba, y->ssm_dt, y->ssm_a, RF_QWEN4_SSM_V_HEADS, f->n, s->beta,
                                 s->g, f->stream));
    trace(f, "beta_sigmoid", il, 0, s->beta, RF_QWEN4_SSM_V_HEADS);
    trace(f, "gate", il, 0, s->g, RF_QWEN4_SSM_V_HEADS);
    const struct rf_qwen4_delta_args delta = {.q = s->q_l2,
                                              .k = s->k_l2,
                                              .qk_token = SSM_HALF,
                                              .v = s->conv + (size_t)2 * SSM_HALF,
                                              .v_token = RF_QWEN4_SSM_QKV,
                                              .g = s->g,
                                              .beta = s->beta,
                                              .k_heads = RF_QWEN4_SSM_K_HEADS,
                                              .v_heads = RF_QWEN4_SSM_V_HEADS,
                                              .tokens = f->n,
                                              .state = f->ssm_state[il],
                                              .out = s->delta};
    LAUNCH(f, rf_qwen4_delta(&delta, f->stream));
    trace(f, "attn_output", il, 0, s->delta, RF_QWEN4_SSM_INNER);
    head_norm(f, s->delta, y->ssm_norm, RF_QWEN4_SSM_V_HEADS, dim, s->normed);
    LAUNCH(f, rf_qwen4_mul_sigmoid(s->normed, s->qkvz + RF_QWEN4_SSM_QKV, dim, SSM_QKVZ,
                                   RF_QWEN4_SSM_V_HEADS, dim, f->n, s->gated, f->stream));
    trace(f, "final_output", il, 0, s->gated, RF_QWEN4_SSM_INNER);
    product(f, &y->ssm_out, s->gated, s->block);
    trace(f, "linear_attn_out", il, 0, s->block, HIDDEN);
}

/* QSA's indexer keys: the batch's raw keys into the cache, then the pooled key of each block
 * the batch completes (its mean, normed, roped at its first position). */
static void index_keys(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    product(f, &y->index_k, s->mixed, s->idx_k);
    trace(f, "indexer_k_raw", il, 0, s->idx_k, IDX_DIM);
    LAUNCH(f, rf_qwen4_to_f16(s->idx_k, f->n * IDX_DIM, f->idx_raw[il] + (size_t)f->pos * IDX_DIM,
                              f->stream));
    const uint32_t first = f->pos / RF_QWEN4_KPOOL;
    const uint32_t blocks = (f->pos + f->n) / RF_QWEN4_KPOOL - first;
    if (blocks == 0) {
        return;
    }
    LAUNCH(f, rf_qwen4_pool_mean(f->idx_raw[il], IDX_DIM, first, blocks, s->pooled, f->stream));
    LAUNCH(f, rf_qwen4_norm(&(struct rf_qwen4_norm_args){.x = s->pooled,
                                                         .x_token = IDX_DIM,
                                                         .weight = y->index_k_norm,
                                                         .y = s->pooled,
                                                         .y_token = IDX_DIM,
                                                         .rows = 1,
                                                         .tokens = blocks,
                                                         .n = IDX_DIM,
                                                         .eps = f->m->rms_eps,
                                                         .post = 1.0f},
                            f->stream));
    LAUNCH(f, rf_qwen4_rope(s->pooled, 1, IDX_DIM, RF_QWEN4_ROPE_DIMS, first * RF_QWEN4_KPOOL,
                            RF_QWEN4_KPOOL, blocks, f->m->rope_base, f->stream));
    LAUNCH(f, rf_qwen4_to_f16(s->pooled, blocks * IDX_DIM,
                              f->idx_pooled[il] + (size_t)first * IDX_DIM, f->stream));
}

/* QSA's selection for the batch, when a token of it sees more blocks than it keeps: the
 * picks, or null (every position). */
static const uint8_t *index_select(struct rf_qwen4_forward *f, int il)
{
    if ((f->pos + f->n) / RF_QWEN4_KPOOL <= TOP_POOLS) {
        return nullptr;
    }
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = IDX_DIM;
    product(f, &y->index_q, s->mixed, s->idx_q);
    head_norm(f, s->idx_q, y->index_q_norm, RF_QWEN4_INDEXER_HEADS, dim, s->idx_q);
    LAUNCH(f, rf_qwen4_rope(s->idx_q, RF_QWEN4_INDEXER_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pos, 1,
                            f->n, f->m->rope_base, f->stream));
    trace(f, "indexer_q", il, 0, s->idx_q, IDX_Q);
    const struct rf_qwen4_index_args args = {.q = s->idx_q,
                                             .keys = f->idx_pooled[il],
                                             .heads = RF_QWEN4_INDEXER_HEADS,
                                             .dim = dim,
                                             .pos = f->pos,
                                             .tokens = f->n,
                                             .weight = 1.0f / sqrtf((float)dim),
                                             .score = s->idx_score,
                                             .score_stride = f->pools};
    LAUNCH(f, rf_qwen4_index_score(&args, f->stream));
    LAUNCH(f, rf_qwen4_index_select(s->idx_score, f->pos, f->n, TOP_POOLS, f->pools, s->pick,
                                    f->stream));
    trace(f, "indexer_top_k", il, 0, s->pick, f->pools);
    return s->pick;
}

static void attention(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    index_keys(f, il);
    const uint8_t *pick = index_select(f, il);
    product(f, &y->q, s->mixed, s->q_full);
    trace(f, "Qcur_full", il, 0, s->q_full, (size_t)2 * Q_WIDTH);
    norm(f, (struct rf_qwen4_norm_args){.x = s->q_full,
                                        .x_stride = (size_t)2 * dim,
                                        .x_token = (size_t)2 * Q_WIDTH,
                                        .weight = y->q_norm,
                                        .y = s->q,
                                        .y_stride = dim,
                                        .y_token = Q_WIDTH,
                                        .rows = RF_QWEN4_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f});
    trace(f, "Qcur_normed", il, 0, s->q, Q_WIDTH);
    product(f, &y->k, s->mixed, s->k);
    trace(f, "Kcur", il, 0, s->k, KV_WIDTH);
    product(f, &y->v, s->mixed, s->v);
    trace(f, "Vcur", il, 0, s->v, KV_WIDTH);
    head_norm(f, s->k, y->k_norm, RF_QWEN4_KV_HEADS, dim, s->k);
    trace(f, "Kcur_normed", il, 0, s->k, KV_WIDTH);
    LAUNCH(f, rf_qwen4_rope(s->q, RF_QWEN4_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pos, 1, f->n,
                            f->m->rope_base, f->stream));
    trace(f, "Qcur", il, 0, s->q, Q_WIDTH);
    LAUNCH(f, rf_qwen4_rope(s->k, RF_QWEN4_KV_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pos, 1, f->n,
                            f->m->rope_base, f->stream));
    trace(f, "Kcur", il, 1, s->k, KV_WIDTH);
    for (uint32_t t = 0; t < f->n; t++) {
        const size_t at = (size_t)t * KV_WIDTH;
        LAUNCH(f, rf_store_kv(s->k + at, s->v + at, KV_WIDTH, f->k_cache[il], f->v_cache[il],
                              f->pos + t, f->stream));
    }
    const struct rf_qwen4_attention_args args = {.q = s->q,
                                                 .k_cache = f->k_cache[il],
                                                 .v_cache = f->v_cache[il],
                                                 .heads = RF_QWEN4_HEADS,
                                                 .kv_heads = RF_QWEN4_KV_HEADS,
                                                 .head_dim = dim,
                                                 .n_kv = f->pos + 1,
                                                 .tokens = f->n,
                                                 .scale = 1.0f / sqrtf((float)dim),
                                                 .pick = pick,
                                                 .pick_stride = f->pools,
                                                 .scores = s->scores,
                                                 .out = s->attn};
    LAUNCH(f, rf_qwen4_attention(&args, f->stream));
    trace(f, "attn_pregate", il, 0, s->attn, Q_WIDTH);
    LAUNCH(f, rf_qwen4_mul_sigmoid(s->attn, s->q_full + dim, (size_t)2 * dim, (size_t)2 * Q_WIDTH,
                                   RF_QWEN4_HEADS, dim, f->n, s->attn, f->stream));
    trace(f, "attn_gated", il, 0, s->attn, Q_WIDTH);
    product(f, &y->o, s->attn, s->block);
    trace(f, "attn_output", il, 0, s->block, HIDDEN);
}

/* The MoE block, traced: every step alone. */
static void moe_traced(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t n = f->n;
    product(f, &y->router, s->mixed, s->logits);
    trace(f, "ffn_moe_logits", il, 0, s->logits, RF_QWEN4_EXPERTS);
    LAUNCH(f, rf_qwen4_route(s->logits, RF_QWEN4_EXPERTS, USED, n, s->probs, s->ids, s->weights,
                             f->stream));
    trace(f, "ffn_moe_probs", il, 0, s->probs, RF_QWEN4_EXPERTS);
    trace(f, "ffn_moe_topk", il, 0, s->ids, USED);
    trace(f, "ffn_moe_weights_norm", il, 0, s->weights, USED);
    experts(f, &y->gate_exps, s->mixed, true, s->e_gate);
    trace(f, "ffn_moe_gate", il, 0, s->e_gate, (size_t)USED * FF);
    experts(f, &y->up_exps, s->mixed, true, s->e_up);
    trace(f, "ffn_moe_up", il, 0, s->e_up, (size_t)USED * FF);
    LAUNCH(f, rf_qwen4_swiglu(s->e_gate, s->e_up, n * USED * FF, s->e_act, f->stream));
    trace(f, "ffn_moe_swiglu", il, 0, s->e_act, (size_t)USED * FF);
    experts(f, &y->down_exps, s->e_act, false, s->e_down);
    trace(f, "ffn_moe_down", il, 0, s->e_down, (size_t)USED * HIDDEN);
    LAUNCH(f, rf_moe_weighted_sum(s->e_down, s->weights, USED, HIDDEN, n, s->moe, f->stream));
    trace(f, "ffn_moe_out", il, 0, s->moe, HIDDEN);
    shared_product(f, &y->shared_gate, s->mixed, s->s_gate);
    trace(f, "ffn_gate", il, 0, s->s_gate, RF_QWEN4_SHARED_FF);
    shared_product(f, &y->shared_up, s->mixed, s->s_up);
    trace(f, "ffn_up", il, 0, s->s_up, RF_QWEN4_SHARED_FF);
    LAUNCH(f, rf_qwen4_swiglu(s->s_gate, s->s_up, n * RF_QWEN4_SHARED_FF, s->s_act, f->stream));
    trace(f, "ffn_swiglu", il, 0, s->s_act, RF_QWEN4_SHARED_FF);
    shared_product(f, &y->shared_down, s->s_act, s->s_down);
    trace(f, "ffn_shexp", il, 0, s->s_down, HIDDEN);
    matvec_f32(f, y->shared_router, 1, HIDDEN, s->mixed, s->s_router);
    trace(f, "shared_expert_gate", il, 0, s->s_router, 1);
    LAUNCH(f, rf_qwen4_ffn_out(s->moe, s->s_down, s->s_router, HIDDEN, n, s->block, f->stream));
    trace(f, "ffn_out", il, 0, s->block, HIDDEN);
}

/* The MoE block: untraced, in 5 launches, with the traced pass's bits. */
static void moe(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const bool q4_k_gate_up = y->gate_exps.type == RF_Q4_K && y->up_exps.type == RF_Q4_K &&
                              y->shared_gate.type == RF_Q4_K && y->shared_up.type == RF_Q4_K;
    const bool downs_alike = y->down_exps.type == y->shared_down.type &&
                             (y->down_exps.type == RF_Q4_K || y->down_exps.type == RF_Q6_K) &&
                             !f->o.llama_rounding;
    if (f->o.trace != nullptr || !q4_k_gate_up || !downs_alike || y->router.type != RF_F32 ||
        y->shared_gate.rows != FF) {
        moe_traced(f, il);
        return;
    }
    LAUNCH(f, rf_qwen4_router((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                              y->shared_router, HIDDEN, s->mixed, f->n, s->logits, s->s_router,
                              f->stream));
    LAUNCH(f, rf_qwen4_route(s->logits, RF_QWEN4_EXPERTS, USED, f->n, s->probs, s->ids, s->weights,
                             f->stream));
    gate_up(f, y);
    down(f, y);
    LAUNCH(f, rf_qwen4_moe_out(s->e_down, s->weights, USED, s->s_down, s->s_router, HIDDEN, f->n,
                               s->block, f->stream));
}

/* Gathers rows of a host table (row_bytes each, `type`) into the device buffer, n floats a
 * row, through the staging rows. */
static void gather(struct rf_qwen4_forward *f, const uint8_t *table, enum rf_qtype type,
                   size_t row_bytes, const uint32_t *rows, uint32_t count, uint32_t n, float *dst)
{
    float *host = f->host_rows;
    if ((size_t)count * n > sizeof f->host_rows / sizeof *host) {
        f->ok = false;
        return;
    }
    for (uint32_t r = 0; r < count; r++) {
        if (!rf_dequantize(type, table + (size_t)rows[r] * row_bytes,
                           n / rf_qtype_block_weights(type), host + (size_t)r * n)) {
            f->ok = false;
        }
    }
    /* synchronous: the staging rows are reused by the next gather */
    LAUNCH(f, hipMemcpy(dst, host, (size_t)count * n * sizeof(float), hipMemcpyHostToDevice));
}

static void ple(struct rf_qwen4_forward *f, int il)
{
    flush_post(f);
    const struct rf_qwen4_model *m = f->m;
    const struct rf_qwen4_layer *y = &m->layers[il];
    struct scratch *s = &f->s;
    uint32_t rows[(size_t)RF_QWEN4_PLE_HEADS * BATCH] = {0};
    for (uint32_t t = 0; t < f->n; t++) {
        rf_qwen4_ple_rows(m, f->tokens, f->pos + t, rows + (size_t)t * RF_QWEN4_PLE_HEADS);
    }
    static_assert(RF_QWEN4_PLE_HEADS * RF_QWEN4_PLE_DIM == HIDDEN);
    gather(f, m->ple_table, RF_Q5_0, rf_qtype_row_bytes(RF_Q5_0, RF_QWEN4_PLE_DIM), rows,
           f->n * RF_QWEN4_PLE_HEADS, RF_QWEN4_PLE_DIM, s->ple_emb);
    trace(f, "ple_embd", -1, 0, s->ple_emb, HIDDEN);
    product(f, &y->ple_key, s->ple_emb, s->ple_key);
    product(f, &y->ple_value, s->ple_emb, s->ple_value);
    grouped_norm(f, s->ple_key, y->ple_norm_key, s->key_n);
    grouped_norm(f, s->res, y->ple_norm_query, s->query_n);
    LAUNCH(f, rf_qwen4_ple_gate(s->key_n, s->query_n, s->ple_value, HIDDEN, HC, f->n, s->ple_gate,
                                s->ple_gated, f->stream));
    trace(f, "ple_gate", il, 0, s->ple_gate, HC);
    trace(f, "ple_gated_value", il, 0, s->ple_gated, WIDTH);
    grouped_norm(f, s->ple_gated, y->ple_norm_conv, s->ple_normed);
    const struct rf_qwen4_ple_conv_args conv = {.x = s->ple_normed,
                                                .weight = y->ple_conv,
                                                .history = f->ple_history,
                                                .gated = s->ple_gated,
                                                .channels = WIDTH,
                                                .tokens = f->n,
                                                .round_inputs = f->o.llama_rounding,
                                                .conv = s->ple_conv,
                                                .res = s->res};
    LAUNCH(f, rf_qwen4_ple_conv(&conv, f->stream));
    trace(f, "ple_conv_out", il, 0, s->ple_conv, WIDTH);
}

static void output(struct rf_qwen4_forward *f, float *logits, int32_t *argmax)
{
    struct scratch *s = &f->s;
    hc_mix(f, &f->m->hc_head, -1, 0, nullptr);
    trace(f, "result_norm", -1, 0, s->mixed, HIDDEN);
    if (logits == nullptr && argmax == nullptr) {
        return;
    }
    product(f, &f->m->output, s->mixed, s->out_logits);
    trace(f, "result_output", -1, 0, s->out_logits, RF_QWEN4_VOCAB);
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(s->out_logits, f->n, RF_QWEN4_VOCAB, RF_QWEN4_VOCAB, s->argmax,
                                 f->stream));
        LAUNCH(f, hipMemcpyAsync(argmax, s->argmax, f->n * sizeof *argmax, hipMemcpyDeviceToHost,
                                 f->stream));
    }
    if (logits != nullptr) {
        LAUNCH(f,
               hipMemcpyAsync(logits, s->out_logits, (size_t)f->n * RF_QWEN4_VOCAB * sizeof *logits,
                              hipMemcpyDeviceToHost, f->stream));
    }
}

/* The batch's embeddings, as 4 streams each. */
static void embed(struct rf_qwen4_forward *f, const int32_t *tokens)
{
    struct scratch *s = &f->s;
    uint32_t rows[BATCH] = {0};
    for (uint32_t t = 0; t < f->n; t++) {
        rows[t] = (uint32_t)tokens[t];
    }
    gather(f, f->m->token_embd, RF_Q4_K, rf_qtype_row_bytes(RF_Q4_K, HIDDEN), rows, f->n, HIDDEN,
           s->block);
    trace(f, "model.input_embed", -1, 0, s->block, HIDDEN);
    for (uint32_t t = 0; t < f->n; t++) {
        for (uint32_t h = 0; h < HC; h++) {
            LAUNCH(f, hipMemcpyAsync(s->res + (size_t)t * WIDTH + (size_t)h * HIDDEN,
                                     s->block + (size_t)t * HIDDEN, HIDDEN * sizeof(float),
                                     hipMemcpyDeviceToDevice, f->stream));
        }
    }
    trace(f, "hc_init", -1, 0, s->res, WIDTH);
}

bool rf_qwen4_forward_batch(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n,
                            float *logits, int32_t *argmax)
{
    if (!f->ok || n == 0 || n > BATCH || n > f->o.max_context - f->pos) {
        return false;
    }
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_QWEN4_VOCAB) {
            return false;
        }
    }
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    memcpy(f->tokens + f->pos, tokens, n * sizeof *tokens);
    f->n = n;
    f->post_inject = nullptr;
    embed(f, tokens);
    for (int il = 0; il < RF_QWEN4_LAYERS && f->ok; il++) {
        if (il == RF_QWEN4_PLE_LAYER) {
            ple(f, il);
        }
        hc_mix(f, &m->layers[il].hc_attn, il, 0, s->inject_attn);
        if (m->layers[il].attention) {
            attention(f, il);
        } else {
            deltanet(f, il);
        }
        hc_post(f, s->inject_attn, "hc_combine", il);
        hc_mix(f, &m->layers[il].hc_ffn, il, 1, s->inject_ffn);
        moe(f, il);
        hc_post(f, s->inject_ffn, "l_last", il);
    }
    output(f, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->pos += n;
    }
    return f->ok;
}

bool rf_qwen4_forward_token(struct rf_qwen4_forward *f, int32_t token, float *logits,
                            int32_t *argmax)
{
    return rf_qwen4_forward_batch(f, &token, 1, logits, argmax);
}

/* ------------------------------------------------------------------- setup */

/* Hands out 256-byte aligned pieces of a block, or counts them (base null). */
struct carver {
    uint8_t *base;
    size_t used;
};

static void *carve(struct carver *c, size_t bytes)
{
    void *p = c->base != nullptr ? c->base + c->used : nullptr;
    c->used += (bytes + 255) & ~(size_t)255;
    return p;
}

#define FLOATS(c, n) ((float *)carve((c), (size_t)(n) * sizeof(float)))

static void carve_state(struct rf_qwen4_forward *f, struct carver *c)
{
    const size_t kv = (size_t)f->o.max_context * KV_WIDTH;
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (f->m->layers[il].attention) {
            f->k_cache[il] = carve(c, kv * sizeof(uint16_t));
            f->v_cache[il] = carve(c, kv * sizeof(uint16_t));
            f->idx_raw[il] = carve(c, (size_t)f->o.max_context * IDX_DIM * sizeof(uint16_t));
            f->idx_pooled[il] = carve(c, f->pools * IDX_DIM * sizeof(uint16_t));
        } else {
            f->conv_history[il] = FLOATS(c, CONV_STATE);
            f->ssm_state[il] = FLOATS(c, SSM_STATE);
        }
    }
    f->ple_history = FLOATS(c, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY);
}

static void carve_scratch(struct rf_qwen4_forward *f, struct carver *c)
{
    struct scratch *s = &f->s;
    s->rounded = FLOATS(c, ROUNDED_MAX);
    s->res = FLOATS(c, WIDTH * BATCH);
    s->xn = FLOATS(c, WIDTH * BATCH);
    s->down = FLOATS(c, (RANK + HC) * BATCH);
    s->lo = FLOATS(c, RANK * BATCH);
    s->inject_attn = FLOATS(c, HC * BATCH);
    s->inject_ffn = FLOATS(c, HC * BATCH);
    s->gate = FLOATS(c, WIDTH * BATCH);
    s->mixed = FLOATS(c, HIDDEN * BATCH);
    s->block = FLOATS(c, HIDDEN * BATCH);
    s->qkvz = FLOATS(c, SSM_QKVZ * BATCH);
    s->conv = FLOATS(c, RF_QWEN4_SSM_QKV * BATCH);
    s->q_l2 = FLOATS(c, SSM_HALF * BATCH);
    s->k_l2 = FLOATS(c, SSM_HALF * BATCH);
    s->ba = FLOATS(c, 2 * RF_QWEN4_SSM_V_HEADS * BATCH);
    s->beta = FLOATS(c, RF_QWEN4_SSM_V_HEADS * BATCH);
    s->g = FLOATS(c, RF_QWEN4_SSM_V_HEADS * BATCH);
    s->delta = FLOATS(c, RF_QWEN4_SSM_INNER * BATCH);
    s->normed = FLOATS(c, RF_QWEN4_SSM_INNER * BATCH);
    s->gated = FLOATS(c, RF_QWEN4_SSM_INNER * BATCH);
    s->q_full = FLOATS(c, 2 * Q_WIDTH * BATCH);
    s->q = FLOATS(c, Q_WIDTH * BATCH);
    s->k = FLOATS(c, KV_WIDTH * BATCH);
    s->v = FLOATS(c, KV_WIDTH * BATCH);
    s->scores = FLOATS(c, (size_t)RF_QWEN4_HEADS * BATCH * f->o.max_context);
    s->attn = FLOATS(c, Q_WIDTH * BATCH);
    s->idx_k = FLOATS(c, IDX_DIM * BATCH);
    s->idx_q = FLOATS(c, IDX_Q * BATCH);
    s->pooled = FLOATS(c, IDX_DIM * BATCH);
    s->idx_score = FLOATS(c, f->pools * BATCH);
    s->pick = carve(c, f->pools * BATCH);
    s->logits = FLOATS(c, RF_QWEN4_EXPERTS * BATCH);
    s->probs = FLOATS(c, RF_QWEN4_EXPERTS * BATCH);
    s->weights = FLOATS(c, USED * BATCH);
    s->ids = (int32_t *)carve(c, (size_t)USED * BATCH * sizeof(int32_t));
    s->e_gate = FLOATS(c, USED * FF * BATCH);
    s->e_up = FLOATS(c, USED * FF * BATCH);
    s->e_act = FLOATS(c, USED * FF * BATCH);
    s->e_down = FLOATS(c, USED * HIDDEN * BATCH);
    s->moe = FLOATS(c, HIDDEN * BATCH);
    s->s_gate = FLOATS(c, RF_QWEN4_SHARED_FF * BATCH);
    s->s_up = FLOATS(c, RF_QWEN4_SHARED_FF * BATCH);
    s->s_act = FLOATS(c, RF_QWEN4_SHARED_FF * BATCH);
    s->s_down = FLOATS(c, HIDDEN * BATCH);
    s->s_router = FLOATS(c, BATCH);
    s->ple_emb = FLOATS(c, HIDDEN * BATCH);
    s->ple_key = FLOATS(c, WIDTH * BATCH);
    s->ple_value = FLOATS(c, HIDDEN * BATCH);
    s->key_n = FLOATS(c, WIDTH * BATCH);
    s->query_n = FLOATS(c, WIDTH * BATCH);
    s->ple_gate = FLOATS(c, HC * BATCH);
    s->ple_gated = FLOATS(c, WIDTH * BATCH);
    s->ple_normed = FLOATS(c, WIDTH * BATCH);
    s->ple_conv = FLOATS(c, WIDTH * BATCH);
    s->out_logits = FLOATS(c, (size_t)RF_QWEN4_VOCAB * BATCH);
    s->argmax = (int32_t *)carve(c, BATCH * sizeof(int32_t));
}

bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f)
{
    f->ok = f->ok && RF_HIP_CHECK(hipMemsetAsync(f->state_block, 0, f->state_bytes, f->stream)) &&
            RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    f->pos = 0;
    return f->ok;
}

uint32_t rf_qwen4_forward_position(const struct rf_qwen4_forward *f)
{
    return f->pos;
}

bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                             const struct rf_qwen4_forward_options *options,
                             struct rf_qwen4_forward **out)
{
    if (options->max_context == 0) {
        return false;
    }
    struct rf_qwen4_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->ok = true;
    f->pools = options->max_context / RF_QWEN4_KPOOL + 1;
    f->tokens = calloc(options->max_context, sizeof *f->tokens);
    struct carver state = {0};
    carve_state(f, &state);
    struct carver scratch = {0};
    carve_scratch(f, &scratch);
    f->state_bytes = state.used;
    bool ok = f->tokens != nullptr && RF_HIP_CHECK(hipStreamCreate(&f->stream));
    f->stream_made = ok;
    ok = ok && RF_HIP_CHECK(hipMalloc(&f->state_block, state.used)) &&
         RF_HIP_CHECK(hipMalloc(&f->scratch_block, scratch.used));
    if (!ok) {
        rf_qwen4_forward_free(f);
        return false;
    }
    state = (struct carver){.base = f->state_block};
    carve_state(f, &state);
    scratch = (struct carver){.base = f->scratch_block};
    carve_scratch(f, &scratch);
    if (!rf_qwen4_forward_reset(f)) {
        rf_qwen4_forward_free(f);
        return false;
    }
    *out = f;
    return true;
}

void rf_qwen4_forward_free(struct rf_qwen4_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->state_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->state_block));
    }
    if (f->scratch_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->scratch_block));
    }
    if (f->stream_made) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->tokens);
    free(f);
}

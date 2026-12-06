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
    PREFILL = RF_QWEN4_PREFILL_MAX,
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
    /* a token's list of positions to attend to: its count, then up to TOP_POOLS blocks' and an
     * incomplete block's (rf_qwen4_index_visible_stride) */
    VISIBLE = 1 + RF_QWEN4_KPOOL * TOP_POOLS + RF_QWEN4_KPOOL - 1,
    /* the widest product input a token: the mixer's down (8192), 8 experts x 512 */
    ROUNDED_MAX = WIDTH * PREFILL,
    /* the drafter's tokens a pass: its projection takes HC inputs of 2 x HIDDEN a token */
    MTP_CHUNK = ROUNDED_MAX / (HC * 2 * HIDDEN),
    MTP = RF_QWEN4_MTP_LAYER,
    /* a prefill BF16 product of up to SPLIT_ROWS rows cuts k into up to SPLITS parts */
    SPLIT_ROWS = 512,
    SPLITS = 16,
};

/* Device scratch for a pass: each buffer holds PREFILL tokens' values, token after token; the
 * attention's spans and QSA's selection BATCH tokens' (a prefill goes through them a tile of
 * BATCH at a time). */
struct scratch {
    float *rounded;
    uint16_t *x16;  /* a prefill product's input as f16 */
    float *partial; /* and a split product's parts */
    float *res;     /* the 4 residual streams */
    float *xn, *down, *lo, *inject_attn, *inject_ffn, *gate, *mixed, *block;
    /* DeltaNet */
    float *qkvz, *conv, *q_l2, *k_l2, *ba, *beta, *g, *delta, *normed, *gated;
    /* attention */
    float *q_full, *q, *k, *v, *attn_spans, *attn;
    /* QSA's indexer */
    float *idx_k, *idx_q, *pooled, *idx_score;
    uint8_t *pick;
    uint32_t *visible; /* a decode tile's positions to attend to (rf_qwen4_index_select) */
    /* MoE */
    float *logits, *probs, *weights, *e_gate, *e_up, *e_act, *e_down, *moe;
    float *s_gate, *s_up, *s_act, *s_down, *s_router;
    int32_t *ids;
    struct rf_moe_sorted *sorted; /* a prefill pass's picks by expert */
    uint16_t *e_act16;            /* and the experts' activations as f16 */
    /* PLE */
    float *ple_emb, *ple_key, *ple_value, *key_n, *query_n, *ple_gate, *ple_gated, *ple_normed,
        *ple_conv;
    /* output */
    float *out_logits;
    int32_t *argmax;
    float *top_p; /* the drafter's pick's probability */
};

/* A snapshot: its position (UINT32_MAX: none), the drafter's then, and a copy of the
 * sequence's slot of each recurrent state and of the drafter's rows. */
struct snapshot {
    uint32_t pos, mpos;
    float *conv[RF_QWEN4_LAYERS];
    float *ssm[RF_QWEN4_LAYERS];
    float *ple;
    float *rows;
};

/*
 * A sequence's state (o.sequences of them, the current one f->sq): its positions, caches,
 * recurrent states and the drafter's, all on the device but `tokens`.
 */
struct sequence {
    uint32_t pos; /* the batch's first position */
    /* The recurrent states (convolution histories, delta rule) are rings of f->slots (1, or
     * BATCH + 1 with o.rewind: rf_qwen4_ring); the sequence's are in slot `slot`. */
    uint32_t slot;
    /* the last pass, while it can be taken back (fewer tokens than slots, nothing since) */
    bool rewindable;
    uint32_t last_pos, last_slot, last_n;
    /* The drafter (o.drafter) holds positions below mpos (at most pos + 1); h_rows row r is the
     * model's residual at position mpos - 1 + r (r = 0 at position -1: zeros). */
    uint32_t mpos;
    int32_t *tokens; /* host: the sequence so far, for the PLE's n-grams */

    void *state_block; /* everything below, in one allocation of f->state_bytes */
    float *conv_history[RF_QWEN4_LAYERS]; /* DeltaNet: `slots` of 8192 x 3 */
    float *ssm_state[RF_QWEN4_LAYERS];    /* DeltaNet: `slots` of 32 x 128 x 128 */
    /* attention (and the drafter's, at MTP): max_context x 512, f16 */
    uint16_t *k_cache[RF_QWEN4_LAYERS + 1];
    uint16_t *v_cache[RF_QWEN4_LAYERS + 1];
    uint16_t *idx_raw[RF_QWEN4_LAYERS + 1];    /* QSA: max_context x 128 raw indexer keys, f16 */
    uint16_t *idx_pooled[RF_QWEN4_LAYERS + 1]; /* and a pooled key a block of 4 (f->pools) */
    float *ple_history;                        /* `slots` of WIDTH x 9 */
    float *h_rows;                             /* the drafter's: (PREFILL + 1) x WIDTH */

    void *snap_block; /* the snapshots' (o.snapshot), f->snap_bytes */
    struct snapshot snaps[RF_QWEN4_SNAPSHOTS];
};

struct rf_qwen4_forward {
    const struct rf_qwen4_model *m;
    struct rf_qwen4_forward_options o;
    hipStream_t stream;
    bool stream_made;
    bool ok;
    uint32_t n;            /* the batch's tokens */
    uint32_t slots;        /* of each ring */
    size_t state_bytes;    /* a sequence's state_block */
    size_t snap_bytes;     /* and its snap_block */
    size_t pools;          /* blocks of max_context */
    struct sequence *seqs; /* o.sequences of them */
    uint32_t n_seqs;
    struct sequence *sq; /* the current one */
    /* Untraced, the mixer's steps run fused (rf_qwen4_hc_post_norm, rf_qwen4_hc_up: the same
     * bits, fewer launches), and a hyper-connection post waits for the next mixer: its inject,
     * or null. Traced, every step runs alone, so that a trace can replace its output. */
    const float *post_inject;

    void *scratch_block;
    struct scratch s;
    float *h_draft; /* the drafter's last residual: its next step's input */
    float host_rows[(size_t)HIDDEN * PREFILL];           /* staging for the gathers */
    uint32_t rows[(size_t)RF_QWEN4_PLE_HEADS * PREFILL]; /* the gathers' rows */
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

/* The tokens of the tile from t0: BATCH, or what is left of the pass. */
static uint32_t tile(const struct rf_qwen4_forward *f, uint32_t t0)
{
    return f->n - t0 < BATCH ? f->n - t0 : BATCH;
}

/* y = W x for an F32 W of rows x k, a tile of tokens a launch. */
static void matvec_f32(struct rf_qwen4_forward *f, const float *w, uint32_t rows, uint32_t k,
                       const float *x, float *y)
{
    for (uint32_t t0 = 0; t0 < f->n; t0 += BATCH) {
        LAUNCH(f, rf_qwen4_matvec_f32(w, rows, k, x + (size_t)t0 * k, y + (size_t)t0 * rows,
                                      tile(f, t0), f->stream));
    }
}

/* y = W x for n tokens (1 to BATCH) of input in (already rounded). */
static void product_tile(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *in,
                         float *y, uint32_t n)
{
    switch (w->type) {
    case RF_F32:
        LAUNCH(f, rf_qwen4_matvec_f32((const float *)(const void *)w->data, w->rows, w->k, in, y, n,
                                      f->stream));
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

/* Whether a pass's product with w goes on the matrix instructions: a prefill pass (more than
 * BATCH tokens), weights the GEMMs take, not rounding as llama.cpp does (the GEMMs take f16
 * inputs). */
static bool gemm_product(const struct rf_qwen4_forward *f, const struct rf_weight *w)
{
    return f->n > BATCH && (w->type == RF_Q4_K || w->type == RF_Q6_K || w->type == RF_BF16) &&
           w->k % 256 == 0 && !f->o.llama_rounding;
}

/* The parts a prefill BF16 product cuts k into: few rows make few workgroups (the mixers' down,
 * 260 rows of 8192, took 700 us for 512 tokens on 22 of them). */
static uint32_t splits(const struct rf_weight *w)
{
    if (w->rows > SPLIT_ROWS) {
        return 1;
    }
    return w->k / 256 < SPLITS ? w->k / 256 : SPLITS;
}

/* y = W x on the matrix instructions (gemm_product), the inputs and weights as f16. */
static void gemm(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    uint16_t *x16 = f->s.x16;
    LAUNCH(f, rf_to_f16(x, w->k, f->n, w->k, x16, w->k, f->stream));
    const struct rf_q4_k_segment segment = {
        .weights = w->data, .x16 = x16, .y = y, .rows = w->rows};
    if (w->type == RF_Q4_K) {
        LAUNCH(f, rf_gemm_q4_k_segments(&segment, 1, w->k, f->n, f->stream));
    } else if (w->type == RF_Q6_K) {
        LAUNCH(f, rf_gemm_q6_k(&segment, w->k, f->n, f->stream));
    } else {
        LAUNCH(f, rf_gemm_bf16(&segment, w->k, f->n, splits(w), f->s.partial, f->stream));
    }
}

/* y = W x for a dense weight, each of the pass's inputs (w->k apart) to its output. */
static void product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    if (gemm_product(f, w)) {
        gemm(f, w, x, y);
        return;
    }
    const float *in = product_input(f, w->type, w->k, x, f->n);
    for (uint32_t t0 = 0; t0 < f->n; t0 += BATCH) {
        product_tile(f, w, in + (size_t)t0 * w->k, y + (size_t)t0 * w->rows, tile(f, t0));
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
        for (uint32_t t0 = 0; t0 < n; t0 += BATCH) {
            LAUNCH(f, rf_moe_matvec_q4_k_tokens(w->data, stride, w->rows, w->k,
                                                f->s.ids + (size_t)t0 * USED, USED, tile(f, t0),
                                                in + (size_t)t0 * w->k, w->k,
                                                y + (size_t)t0 * USED * w->rows, f->stream));
        }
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
        for (uint32_t t0 = 0; t0 < f->n; t0 += BATCH) {
            LAUNCH(f, rf_moe_matvec_q4_k_tokens(w->data, 0, w->rows, w->k, f->s.ids, 1, tile(f, t0),
                                                in + (size_t)t0 * w->k, w->k,
                                                y + (size_t)t0 * w->rows, f->stream));
        }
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
static void hc_post(struct rf_qwen4_forward *f, const float *inject, const char *name, int layer,
                    int nth)
{
    struct scratch *s = &f->s;
    if (f->o.trace == nullptr) {
        f->post_inject = inject;
        return;
    }
    LAUNCH(f, rf_qwen4_hc_post(s->block, inject, HIDDEN, HC, f->n, s->res, f->stream));
    trace(f, name, layer, nth, s->res, WIDTH);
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
    if (inject != nullptr) { /* a final mixer's is "result_norm" */
        trace(f, "hc_mixed", layer, nth, s->mixed, HIDDEN);
    }
}

/* A recurrent state's ring (slots of stride floats from base), the pass starting at the
 * sequence's slot. */
static struct rf_qwen4_ring ring(const struct rf_qwen4_forward *f, float *base, size_t stride)
{
    return (struct rf_qwen4_ring){
        .base = base, .stride = stride, .slots = f->slots, .from = f->sq->slot};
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
    LAUNCH(f, rf_qwen4_ssm_conv(s->qkvz, SSM_QKVZ, y->ssm_conv,
                                ring(f, f->sq->conv_history[il], CONV_STATE), RF_QWEN4_SSM_QKV,
                                f->n, s->conv, f->stream));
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
                                              .state = ring(f, f->sq->ssm_state[il], SSM_STATE),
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
    LAUNCH(f, rf_qwen4_to_f16(s->idx_k, f->n * IDX_DIM,
                              f->sq->idx_raw[il] + (size_t)f->sq->pos * IDX_DIM, f->stream));
    const uint32_t first = f->sq->pos / RF_QWEN4_KPOOL;
    const uint32_t blocks = (f->sq->pos + f->n) / RF_QWEN4_KPOOL - first;
    if (blocks == 0) {
        return;
    }
    LAUNCH(f, rf_qwen4_pool_mean(f->sq->idx_raw[il], IDX_DIM, first, blocks, s->pooled, f->stream));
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
                              f->sq->idx_pooled[il] + (size_t)first * IDX_DIM, f->stream));
}

/* QSA's indexer queries for the pass, if a token of it sees more blocks than it keeps. */
static bool index_queries(struct rf_qwen4_forward *f, int il)
{
    if ((f->sq->pos + f->n) / RF_QWEN4_KPOOL <= TOP_POOLS) {
        return false;
    }
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = IDX_DIM;
    product(f, &y->index_q, s->mixed, s->idx_q);
    head_norm(f, s->idx_q, y->index_q_norm, RF_QWEN4_INDEXER_HEADS, dim, s->idx_q);
    LAUNCH(f, rf_qwen4_rope(s->idx_q, RF_QWEN4_INDEXER_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->sq->pos,
                            1, f->n, f->m->rope_base, f->stream));
    trace(f, "indexer_q", il, 0, s->idx_q, IDX_Q);
    return true;
}

/* QSA's selection for the tile of tokens from t0 (with index_queries' queries), when a token of
 * it sees more blocks than it keeps: the positions each sees (VISIBLE apart), or null (every
 * position). */
static const uint32_t *index_select(struct rf_qwen4_forward *f, int il, uint32_t t0)
{
    const uint32_t pos = f->sq->pos + t0;
    const uint32_t n = tile(f, t0);
    if ((pos + n) / RF_QWEN4_KPOOL <= TOP_POOLS) {
        return nullptr;
    }
    const struct scratch *s = &f->s;
    const uint32_t dim = IDX_DIM;
    const struct rf_qwen4_index_args args = {.q = s->idx_q + (size_t)t0 * IDX_Q,
                                             .keys = f->sq->idx_pooled[il],
                                             .heads = RF_QWEN4_INDEXER_HEADS,
                                             .dim = dim,
                                             .pos = pos,
                                             .tokens = n,
                                             .weight = 1.0f / sqrtf((float)dim),
                                             .score = s->idx_score,
                                             .score_stride = f->pools};
    LAUNCH(f, rf_qwen4_index_score(&args, f->stream));
    if (s->pick == nullptr || s->visible == nullptr) {
        return nullptr; /* not reached: scratch is carved before any pass */
    }
    uint8_t *pick = s->pick + (size_t)t0 * f->pools;
    LAUNCH(f, rf_qwen4_index_select(s->idx_score, pos, n, TOP_POOLS, f->pools, pick, s->visible,
                                    VISIBLE, f->stream));
    trace(f, "indexer_top_k", il, 0, pick, f->pools);
    return s->visible;
}

/* A prefill pass's attention on the matrix instructions: QSA's scores and selection for the
 * whole pass (a token that sees few enough blocks keeps them all), then the attention. */
static void prefill_attention(struct rf_qwen4_forward *f, int il, bool selecting)
{
    struct scratch *s = &f->s;
    if (selecting) {
        const struct rf_qwen4_index_args index = {.q = s->idx_q,
                                                  .keys = f->sq->idx_pooled[il],
                                                  .heads = RF_QWEN4_INDEXER_HEADS,
                                                  .dim = IDX_DIM,
                                                  .pos = f->sq->pos,
                                                  .tokens = f->n,
                                                  .weight = 1.0f / sqrtf((float)IDX_DIM),
                                                  .score = s->idx_score,
                                                  .score_stride = f->pools};
        LAUNCH(f, rf_qwen4_index_score_prefill(&index, f->stream));
        LAUNCH(f, rf_qwen4_index_select(s->idx_score, f->sq->pos, f->n, TOP_POOLS, f->pools,
                                        s->pick, nullptr, 0, f->stream));
    }
    const struct rf_qwen4_prefill_attention_args args = {.q = s->q,
                                                         .k_cache = f->sq->k_cache[il],
                                                         .v_cache = f->sq->v_cache[il],
                                                         .heads = RF_QWEN4_HEADS,
                                                         .kv_heads = RF_QWEN4_KV_HEADS,
                                                         .pos = f->sq->pos,
                                                         .tokens = f->n,
                                                         .scale =
                                                             1.0f / sqrtf((float)RF_QWEN4_HEAD_DIM),
                                                         .pick = selecting ? s->pick : nullptr,
                                                         .pick_stride = f->pools,
                                                         .pick_from = 0,
                                                         .out = s->attn};
    LAUNCH(f, rf_qwen4_attention_prefill(&args, f->stream));
}

static void attention(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    index_keys(f, il);
    const bool selecting = index_queries(f, il);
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
    LAUNCH(f, rf_qwen4_rope(s->q, RF_QWEN4_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->sq->pos, 1, f->n,
                            f->m->rope_base, f->stream));
    trace(f, "Qcur", il, 0, s->q, Q_WIDTH);
    LAUNCH(f, rf_qwen4_rope(s->k, RF_QWEN4_KV_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->sq->pos, 1, f->n,
                            f->m->rope_base, f->stream));
    trace(f, "Kcur", il, 1, s->k, KV_WIDTH);
    const size_t row = (size_t)f->sq->pos * KV_WIDTH;
    LAUNCH(f, rf_qwen4_to_f16(s->k, f->n * KV_WIDTH, f->sq->k_cache[il] + row, f->stream));
    LAUNCH(f, rf_qwen4_to_f16(s->v, f->n * KV_WIDTH, f->sq->v_cache[il] + row, f->stream));
    if (f->n > BATCH) {
        prefill_attention(f, il, selecting);
    }
    /* the pass's keys are all in the caches: each tile's queries see theirs */
    for (uint32_t t0 = 0; f->n <= BATCH && t0 < f->n; t0 += BATCH) {
        const uint32_t *visible = selecting ? index_select(f, il, t0) : nullptr;
        const struct rf_qwen4_attention_args args = {.q = s->q + (size_t)t0 * Q_WIDTH,
                                                     .k_cache = f->sq->k_cache[il],
                                                     .v_cache = f->sq->v_cache[il],
                                                     .heads = RF_QWEN4_HEADS,
                                                     .kv_heads = RF_QWEN4_KV_HEADS,
                                                     .head_dim = dim,
                                                     .n_kv = f->sq->pos + t0 + 1,
                                                     .tokens = tile(f, t0),
                                                     .scale = 1.0f / sqrtf((float)dim),
                                                     .visible = visible,
                                                     .visible_stride = VISIBLE,
                                                     .partial = s->attn_spans,
                                                     .out = s->attn + (size_t)t0 * Q_WIDTH};
        LAUNCH(f, rf_qwen4_attention(&args, f->stream));
    }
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

/* The experts of a prefill pass on the matrix instructions (after the router): the picks
 * sorted by expert, gate+up and down a tile of picks at a time; the shared expert's products
 * as dense GEMMs. */
static void moe_prefill(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y)
{
    struct scratch *s = &f->s;
    const uint32_t n = f->n;
    const uint32_t picks = n * USED;
    LAUNCH(f, rf_moe_sort(s->ids, picks, RF_QWEN4_EXPERTS, s->sorted, f->stream));
    uint16_t *x16 = s->x16;
    LAUNCH(f, rf_to_f16(s->mixed, HIDDEN, n, HIDDEN, x16, HIDDEN, f->stream));
    const size_t gate_stride = (size_t)FF * rf_qtype_row_bytes(RF_Q4_K, HIDDEN);
    LAUNCH(f, rf_moe_gemm_swiglu_q4_k(y->gate_exps.data, y->up_exps.data, gate_stride, FF, HIDDEN,
                                      s->sorted, picks, USED, x16, HIDDEN, s->e_act16, f->stream));
    const size_t down_stride = (size_t)HIDDEN * rf_qtype_row_bytes(y->down_exps.type, FF);
    LAUNCH(f, (y->down_exps.type == RF_Q4_K ? rf_moe_gemm_q4_k : rf_moe_gemm_q6_k)(
                  y->down_exps.data, down_stride, HIDDEN, FF, s->sorted, picks, s->e_act16,
                  s->e_down, f->stream));
    const struct rf_q4_k_segment shared[2] = {
        {.weights = y->shared_gate.data, .x16 = x16, .y = s->s_gate, .rows = FF},
        {.weights = y->shared_up.data, .x16 = x16, .y = s->s_up, .rows = FF}};
    LAUNCH(f, rf_gemm_q4_k_segments(shared, 2, HIDDEN, n, f->stream));
    LAUNCH(f, rf_qwen4_swiglu(s->s_gate, s->s_up, n * FF, s->s_act, f->stream));
    product(f, &y->shared_down, s->s_act, s->s_down);
}

/* The MoE block: untraced, in 5 launches, with the traced pass's bits; a prefill pass on the
 * matrix instructions. */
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
    if (f->n > BATCH) {
        LAUNCH(f, rf_qwen4_router_prefill((const float *)(const void *)y->router.data,
                                          RF_QWEN4_EXPERTS, y->shared_router, HIDDEN, s->mixed,
                                          f->n, s->logits, s->s_router, f->stream));
    }
    for (uint32_t t0 = 0; f->n <= BATCH && t0 < f->n; t0 += BATCH) {
        LAUNCH(f, rf_qwen4_router((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                                  y->shared_router, HIDDEN, s->mixed + (size_t)t0 * HIDDEN,
                                  tile(f, t0), s->logits + (size_t)t0 * RF_QWEN4_EXPERTS,
                                  s->s_router + t0, f->stream));
    }
    LAUNCH(f, rf_qwen4_route(s->logits, RF_QWEN4_EXPERTS, USED, f->n, s->probs, s->ids, s->weights,
                             f->stream));
    if (f->n > BATCH && gemm_product(f, &y->shared_down) && gemm_product(f, &y->shared_gate) &&
        y->shared_up.rows == FF) {
        moe_prefill(f, y);
    } else {
        gate_up(f, y);
        down(f, y);
    }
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
    uint32_t *rows = f->rows;
    for (uint32_t t = 0; t < f->n; t++) {
        rf_qwen4_ple_rows(m, f->sq->tokens, f->sq->pos + t, rows + (size_t)t * RF_QWEN4_PLE_HEADS);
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
    const struct rf_qwen4_ple_conv_args conv = {
        .x = s->ple_normed,
        .weight = y->ple_conv,
        .history = ring(f, f->sq->ple_history, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY),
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
    uint32_t *rows = f->rows;
    for (uint32_t t = 0; t < f->n; t++) {
        rows[t] = (uint32_t)tokens[t];
    }
    gather(f, f->m->token_embd, RF_Q4_K, rf_qtype_row_bytes(RF_Q4_K, HIDDEN), rows, f->n, HIDDEN,
           s->block);
    trace(f, "model.input_embed", -1, 0, s->block, HIDDEN);
    for (uint32_t h = 0; h < HC; h++) {
        LAUNCH(f, hipMemcpy2DAsync(s->res + (size_t)h * HIDDEN, WIDTH * sizeof(float), s->block,
                                   HIDDEN * sizeof(float), HIDDEN * sizeof(float), f->n,
                                   hipMemcpyDeviceToDevice, f->stream));
    }
    trace(f, "hc_init", -1, 0, s->res, WIDTH);
}

/* ------------------------------------------------------------------- the drafter */

/* The pass's residuals (before the final mixer) into the drafter's rows. */
static void keep_rows(struct rf_qwen4_forward *f)
{
    flush_post(f);
    const size_t row = f->sq->pos + 1 - f->sq->mpos;
    if (row + f->n > PREFILL + 1) {
        f->ok = false;
        return;
    }
    LAUNCH(f, hipMemcpyAsync(f->sq->h_rows + row * WIDTH, f->s.res,
                             (size_t)f->n * WIDTH * sizeof(float), hipMemcpyDeviceToDevice,
                             f->stream));
}

/* The drafter's input: (the token's embedding normed, a stream of the residual h normed over
 * all 4) for each stream, through eh_proj, as the 4 streams of its residual. */
static void mtp_input(struct rf_qwen4_forward *f, const int32_t *tokens, float *h)
{
    const struct rf_qwen4_mtp *d = f->m->mtp;
    struct scratch *s = &f->s;
    for (uint32_t t = 0; t < f->n; t++) {
        f->rows[t] = (uint32_t)tokens[t];
    }
    gather(f, f->m->token_embd, RF_Q4_K, rf_qtype_row_bytes(RF_Q4_K, HIDDEN), f->rows, f->n, HIDDEN,
           s->block);
    trace(f, "mtp_tok_embd", MTP, 0, s->block, HIDDEN);
    norm(f, (struct rf_qwen4_norm_args){.x = s->block,
                                        .x_token = HIDDEN,
                                        .weight = d->enorm,
                                        .y = s->gate,
                                        .y_stride = HIDDEN,
                                        .y_token = WIDTH,
                                        .rows = HC, /* one norm, written to each stream */
                                        .n = HIDDEN,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f});
    trace(f, "mtp_enorm", MTP, 0, s->gate, WIDTH);
    trace(f, "mtp_h_input", MTP, 0, h, WIDTH);
    norm(f, (struct rf_qwen4_norm_args){.x = h,
                                        .x_token = WIDTH,
                                        .weight = d->hnorm,
                                        .y = s->xn,
                                        .y_token = WIDTH,
                                        .rows = 1,
                                        .n = WIDTH,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f});
    trace(f, "mtp_hnorm", MTP, 0, s->xn, WIDTH);
    float *eh = s->q_full; /* HC rows of 2 x HIDDEN a token */
    const size_t row = HIDDEN * sizeof(float);
    LAUNCH(f, hipMemcpy2DAsync(eh, 2 * row, s->gate, row, row, (size_t)HC * f->n,
                               hipMemcpyDeviceToDevice, f->stream));
    LAUNCH(f, hipMemcpy2DAsync(eh + HIDDEN, 2 * row, s->xn, row, row, (size_t)HC * f->n,
                               hipMemcpyDeviceToDevice, f->stream));
    const uint32_t n = f->n;
    f->n = HC * n; /* a product input a stream */
    product(f, &d->eh_proj, eh, s->res);
    f->n = n;
    trace(f, "mtp_eh_proj", MTP, 0, s->res, WIDTH);
}

/*
 * The drafter on n tokens (up to MTP_CHUNK) at positions from pos, token t with the residual
 * h + t x WIDTH (llama.cpp's graph_mtp). With pick: the last one's residual into h_draft, and
 * its most likely next token and that token's probability into s.argmax[0] and s.top_p.
 */
static void mtp_pass(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n, uint32_t pos,
                     float *h, bool pick)
{
    const struct rf_qwen4_layer *y = &f->m->layers[MTP];
    struct scratch *s = &f->s;
    const uint32_t model_pos = f->sq->pos;
    f->sq->pos = pos;
    f->n = n;
    f->post_inject = nullptr;
    mtp_input(f, tokens, h);
    hc_mix(f, &y->hc_attn, MTP, 0, s->inject_attn);
    attention(f, MTP);
    hc_post(f, s->inject_attn, "hc_combine", MTP, 0);
    hc_mix(f, &y->hc_ffn, MTP, 1, s->inject_ffn);
    moe(f, MTP);
    hc_post(f, s->inject_ffn, "hc_combine", MTP, 1);
    flush_post(f);
    trace(f, "h_nextn", MTP, 0, s->res, WIDTH);
    if (pick) {
        const float *last = s->res + (size_t)(n - 1) * WIDTH;
        LAUNCH(f, hipMemcpyAsync(f->h_draft, last, WIDTH * sizeof(float), hipMemcpyDeviceToDevice,
                                 f->stream));
        if (n > 1) {
            LAUNCH(f, hipMemcpyAsync(s->res, last, WIDTH * sizeof(float), hipMemcpyDeviceToDevice,
                                     f->stream));
            f->n = 1;
        }
        hc_mix(f, &f->m->mtp->hc_head, MTP, 2, nullptr);
        trace(f, "result_norm", -1, 0, s->mixed, HIDDEN);
        product(f, &f->m->output, s->mixed, s->out_logits);
        trace(f, "result_output", -1, 0, s->out_logits, RF_QWEN4_VOCAB);
        LAUNCH(f, rf_qwen4_top_prob(s->out_logits, RF_QWEN4_VOCAB, s->argmax, s->top_p, f->stream));
    }
    f->sq->pos = model_pos;
}

/* The drafter catches up with the model: the tokens it took since, each with the model's
 * residual at the position before; then the last of those residuals is row 0. */
static void catch_up(struct rf_qwen4_forward *f)
{
    const uint32_t total = f->sq->pos - f->sq->mpos;
    for (uint32_t done = 0; done < total && f->ok;) {
        const uint32_t n = total - done < MTP_CHUNK ? total - done : MTP_CHUNK;
        mtp_pass(f, f->sq->tokens + f->sq->mpos + done, n, f->sq->mpos + done,
                 f->sq->h_rows + (size_t)done * WIDTH, false);
        done += n;
    }
    LAUNCH(f, hipMemcpyAsync(f->sq->h_rows, f->sq->h_rows + (size_t)total * WIDTH,
                             WIDTH * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
    f->sq->mpos = f->sq->pos;
}

/* A pass of n tokens (at most `most`); output for each of them, or (last) the last only. */
static bool run(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n, uint32_t most,
                bool last, float *logits, int32_t *argmax)
{
    if (!f->ok || n == 0 || n > most || n > f->o.max_context - f->sq->pos) {
        return false;
    }
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_QWEN4_VOCAB) {
            return false;
        }
    }
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    /* the drafter catches up when it drafts, or when the pass's residuals would not fit in
     * its rows: a stream of single tokens without drafts (sampling) pays for it once in a
     * few hundred tokens, as a pass of them, not once a token */
    if (f->o.drafter && f->sq->mpos < f->sq->pos && f->sq->pos - f->sq->mpos + n > PREFILL) {
        catch_up(f);
    }
    memcpy(f->sq->tokens + f->sq->pos, tokens, n * sizeof *tokens);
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
        hc_post(f, s->inject_attn, "hc_combine", il, 0);
        hc_mix(f, &m->layers[il].hc_ffn, il, 1, s->inject_ffn);
        moe(f, il);
        hc_post(f, s->inject_ffn, "l_last", il, 0);
    }
    if (f->o.drafter) {
        keep_rows(f);
    }
    if (last && n > 1) { /* the last token's residual, as a pass of one */
        flush_post(f);
        LAUNCH(f, hipMemcpyAsync(s->res, s->res + (size_t)(n - 1) * WIDTH, WIDTH * sizeof(float),
                                 hipMemcpyDeviceToDevice, f->stream));
        f->n = 1;
    }
    output(f, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->ok) {
        f->sq->rewindable = n < f->slots;
        f->sq->last_pos = f->sq->pos;
        f->sq->last_slot = f->sq->slot;
        f->sq->last_n = n;
        f->sq->pos += n;
        f->sq->slot = (f->sq->slot + n) % f->slots;
    }
    return f->ok;
}

bool rf_qwen4_forward_rewind(struct rf_qwen4_forward *f, uint32_t keep)
{
    if (!f->ok || !f->sq->rewindable || keep == 0 || keep > f->sq->last_n) {
        return false;
    }
    f->sq->pos = f->sq->last_pos + keep;
    f->sq->slot = (f->sq->last_slot + keep) % f->slots;
    return true;
}

bool rf_qwen4_forward_batch(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n,
                            float *logits, int32_t *argmax)
{
    return run(f, tokens, n, BATCH, false, logits, argmax);
}

bool rf_qwen4_forward_prefill(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n,
                              float *logits, int32_t *argmax)
{
    return run(f, tokens, n, PREFILL, true, logits, argmax);
}

bool rf_qwen4_forward_prompt(struct rf_qwen4_forward *f, const int32_t *tokens, size_t n,
                             float *logits, int32_t *argmax)
{
    if (n == 0) {
        return false;
    }
    for (size_t at = 0; at < n;) {
        const size_t left = n - at;
        const uint32_t k = left < PREFILL ? (uint32_t)left : PREFILL;
        const bool last = k == left;
        if (!rf_qwen4_forward_prefill(f, tokens + at, k, last ? logits : nullptr,
                                      last ? argmax : nullptr)) {
            return false;
        }
        at += k;
    }
    return true;
}

bool rf_qwen4_forward_token(struct rf_qwen4_forward *f, int32_t token, float *logits,
                            int32_t *argmax)
{
    return rf_qwen4_forward_batch(f, &token, 1, logits, argmax);
}

bool rf_qwen4_forward_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n, float p_min,
                            int32_t *drafts, uint32_t *made)
{
    *made = 0;
    if (!f->o.drafter || !f->ok || n == 0 || n > RF_QWEN4_DRAFT_MAX || next < 0 ||
        next >= RF_QWEN4_VOCAB || !(p_min >= 0.0f && p_min <= 1.0f) || f->sq->pos == 0) {
        return false;
    }
    if (f->sq->mpos < f->sq->pos) {
        catch_up(f);
    }
    f->sq->rewindable = false; /* the drafter is past the model's last pass */
    /* next and the drafts must fit in the caches, in the batch that checks them */
    const uint32_t room = f->sq->pos < f->o.max_context ? f->o.max_context - f->sq->pos - 1 : 0;
    const uint32_t most = n < room ? n : room;
    int32_t token = next;
    for (uint32_t i = 0; i < most && f->ok; i++) {
        mtp_pass(f, &token, 1, f->sq->pos + i, i == 0 ? f->sq->h_rows : f->h_draft, true);
        int32_t pick = -1;
        float p = 0.0f;
        LAUNCH(f,
               hipMemcpyAsync(&pick, f->s.argmax, sizeof pick, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f, hipMemcpyAsync(&p, f->s.top_p, sizeof p, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!f->ok || pick < 0 || p < p_min) {
            break;
        }
        drafts[i] = pick;
        (*made)++;
        token = pick;
    }
    /* next's position is the drafter's now (if it drafted at all); the later ones are the
     * drafts', which the next catch-up writes over */
    if (most > 0) {
        f->sq->mpos = f->sq->pos + 1;
    }
    return f->ok;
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
    const int layers = f->o.drafter ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (f->m->layers[il].attention) {
            f->sq->k_cache[il] = carve(c, kv * sizeof(uint16_t));
            f->sq->v_cache[il] = carve(c, kv * sizeof(uint16_t));
            f->sq->idx_raw[il] = carve(c, (size_t)f->o.max_context * IDX_DIM * sizeof(uint16_t));
            f->sq->idx_pooled[il] = carve(c, f->pools * IDX_DIM * sizeof(uint16_t));
        } else {
            f->sq->conv_history[il] = FLOATS(c, (size_t)CONV_STATE * f->slots);
            f->sq->ssm_state[il] = FLOATS(c, (size_t)SSM_STATE * f->slots);
        }
    }
    f->sq->ple_history = FLOATS(c, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY * f->slots);
    if (f->o.drafter) {
        f->sq->h_rows = FLOATS(c, (size_t)WIDTH * (PREFILL + 1));
    }
}

static void carve_snapshots(struct rf_qwen4_forward *f, struct carver *c)
{
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) {
        struct snapshot *sn = &f->sq->snaps[k];
        for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
            if (!f->m->layers[il].attention) {
                sn->conv[il] = FLOATS(c, CONV_STATE);
                sn->ssm[il] = FLOATS(c, SSM_STATE);
            }
        }
        sn->ple = FLOATS(c, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY);
        if (f->o.drafter) {
            sn->rows = FLOATS(c, (size_t)WIDTH * (PREFILL + 1));
        }
    }
}

static void carve_scratch(struct rf_qwen4_forward *f, struct carver *c)
{
    struct scratch *s = &f->s;
    s->rounded = FLOATS(c, ROUNDED_MAX);
    s->x16 = carve(c, (size_t)ROUNDED_MAX * sizeof(uint16_t));
    s->partial = FLOATS(c, (size_t)SPLITS * SPLIT_ROWS * PREFILL);
    s->res = FLOATS(c, WIDTH * PREFILL);
    s->xn = FLOATS(c, WIDTH * PREFILL);
    s->down = FLOATS(c, (RANK + HC) * PREFILL);
    s->lo = FLOATS(c, RANK * PREFILL);
    s->inject_attn = FLOATS(c, HC * PREFILL);
    s->inject_ffn = FLOATS(c, HC * PREFILL);
    s->gate = FLOATS(c, WIDTH * PREFILL);
    s->mixed = FLOATS(c, HIDDEN * PREFILL);
    s->block = FLOATS(c, HIDDEN * PREFILL);
    s->qkvz = FLOATS(c, SSM_QKVZ * PREFILL);
    s->conv = FLOATS(c, RF_QWEN4_SSM_QKV * PREFILL);
    s->q_l2 = FLOATS(c, SSM_HALF * PREFILL);
    s->k_l2 = FLOATS(c, SSM_HALF * PREFILL);
    s->ba = FLOATS(c, 2 * RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->beta = FLOATS(c, RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->g = FLOATS(c, RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->delta = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->normed = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->gated = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->q_full = FLOATS(c, 2 * Q_WIDTH * PREFILL);
    s->q = FLOATS(c, Q_WIDTH * PREFILL);
    s->k = FLOATS(c, KV_WIDTH * PREFILL);
    s->v = FLOATS(c, KV_WIDTH * PREFILL);
    /* a decode tile sees no more: QSA's picks and an incomplete block, or no more blocks */
    s->attn_spans = FLOATS(
        c, rf_qwen4_attention_partial_floats(RF_QWEN4_HEADS, RF_QWEN4_HEAD_DIM, BATCH, VISIBLE));
    s->attn = FLOATS(c, Q_WIDTH * PREFILL);
    s->idx_k = FLOATS(c, IDX_DIM * PREFILL);
    s->idx_q = FLOATS(c, IDX_Q * PREFILL);
    s->pooled = FLOATS(c, IDX_DIM * PREFILL);
    s->idx_score = FLOATS(c, f->pools * PREFILL);
    s->pick = carve(c, f->pools * PREFILL);
    s->visible = (uint32_t *)carve(c, (size_t)VISIBLE * BATCH * sizeof(uint32_t));
    s->logits = FLOATS(c, RF_QWEN4_EXPERTS * PREFILL);
    s->probs = FLOATS(c, RF_QWEN4_EXPERTS * PREFILL);
    s->weights = FLOATS(c, USED * PREFILL);
    s->ids = (int32_t *)carve(c, (size_t)USED * PREFILL * sizeof(int32_t));
    s->e_gate = FLOATS(c, USED * FF * PREFILL);
    s->e_up = FLOATS(c, USED * FF * PREFILL);
    s->e_act = FLOATS(c, USED * FF * PREFILL);
    s->sorted = carve(c, sizeof(struct rf_moe_sorted));
    s->e_act16 = carve(c, (size_t)USED * FF * PREFILL * sizeof(uint16_t));
    s->e_down = FLOATS(c, USED * HIDDEN * PREFILL);
    s->moe = FLOATS(c, HIDDEN * PREFILL);
    s->s_gate = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_up = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_act = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_down = FLOATS(c, HIDDEN * PREFILL);
    s->s_router = FLOATS(c, PREFILL);
    s->ple_emb = FLOATS(c, HIDDEN * PREFILL);
    s->ple_key = FLOATS(c, WIDTH * PREFILL);
    s->ple_value = FLOATS(c, HIDDEN * PREFILL);
    s->key_n = FLOATS(c, WIDTH * PREFILL);
    s->query_n = FLOATS(c, WIDTH * PREFILL);
    s->ple_gate = FLOATS(c, HC * PREFILL);
    s->ple_gated = FLOATS(c, WIDTH * PREFILL);
    s->ple_normed = FLOATS(c, WIDTH * PREFILL);
    s->ple_conv = FLOATS(c, WIDTH * PREFILL);
    s->out_logits = FLOATS(c, (size_t)RF_QWEN4_VOCAB * BATCH);
    s->argmax = (int32_t *)carve(c, BATCH * sizeof(int32_t));
    s->top_p = FLOATS(c, 1);
    if (f->o.drafter) {
        f->h_draft = FLOATS(c, WIDTH);
    }
}

bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f)
{
    f->ok = f->ok &&
            RF_HIP_CHECK(hipMemsetAsync(f->sq->state_block, 0, f->state_bytes, f->stream)) &&
            RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    f->sq->pos = 0;
    f->sq->mpos = 0;
    f->sq->slot = 0;
    f->sq->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) {
        f->sq->snaps[k].pos = UINT32_MAX;
    }
    return f->ok;
}

uint32_t rf_qwen4_forward_position(const struct rf_qwen4_forward *f)
{
    return f->sq->pos;
}

/* The recurrent states of the sequence's slot to snapshot sn (to_snapshot) or back. */
static void copy_snapshot(struct rf_qwen4_forward *f, const struct snapshot *sn, bool to_snapshot)
{
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    struct sequence *q = f->sq;
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (f->m->layers[il].attention) {
            continue;
        }
        float *conv = q->conv_history[il] + (size_t)q->slot * CONV_STATE;
        float *ssm = q->ssm_state[il] + (size_t)q->slot * SSM_STATE;
        LAUNCH(f,
               hipMemcpyAsync(to_snapshot ? sn->conv[il] : conv, to_snapshot ? conv : sn->conv[il],
                              CONV_STATE * sizeof(float), kind, f->stream));
        LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->ssm[il] : ssm, to_snapshot ? ssm : sn->ssm[il],
                                 SSM_STATE * sizeof(float), kind, f->stream));
    }
    const size_t history_floats = (size_t)WIDTH * RF_QWEN4_PLE_HISTORY;
    float *history = q->ple_history + q->slot * history_floats;
    LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->ple : history, to_snapshot ? history : sn->ple,
                             history_floats * sizeof(float), kind, f->stream));
    if (f->o.drafter) { /* its rows from mpos - 1 to the position */
        const size_t rows = (size_t)(sn->pos - sn->mpos) + 1;
        LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->rows : q->h_rows,
                                 to_snapshot ? q->h_rows : sn->rows, rows * WIDTH * sizeof(float),
                                 kind, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
}

bool rf_qwen4_forward_save(struct rf_qwen4_forward *f, uint32_t snapshot)
{
    if (!f->ok || !f->o.snapshot || snapshot >= RF_QWEN4_SNAPSHOTS) {
        return false;
    }
    struct snapshot *sn = &f->sq->snaps[snapshot];
    /* just after a draft the drafter holds the next position too, with a token that may not
     * be the one that comes: it goes on from the position, whose row 0 it still has */
    sn->pos = f->sq->pos;
    sn->mpos = f->sq->mpos > f->sq->pos ? f->sq->pos : f->sq->mpos;
    copy_snapshot(f, sn, true);
    if (!f->ok) {
        sn->pos = UINT32_MAX;
    }
    return f->ok;
}

bool rf_qwen4_forward_restore(struct rf_qwen4_forward *f, uint32_t snapshot)
{
    if (!f->ok || snapshot >= RF_QWEN4_SNAPSHOTS) {
        return false;
    }
    struct sequence *q = f->sq;
    const struct snapshot *sn = &q->snaps[snapshot];
    if (sn->pos == UINT32_MAX || sn->pos > q->pos) {
        return false;
    }
    copy_snapshot(f, sn, false);
    q->pos = sn->pos;
    q->mpos = sn->mpos;
    q->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) { /* those after it are of what went */
        if (q->snaps[k].pos != UINT32_MAX && q->snaps[k].pos > q->pos) {
            q->snaps[k].pos = UINT32_MAX;
        }
    }
    return f->ok;
}

uint32_t rf_qwen4_forward_saved(const struct rf_qwen4_forward *f, uint32_t snapshot)
{
    return snapshot < RF_QWEN4_SNAPSHOTS ? f->sq->snaps[snapshot].pos : UINT32_MAX;
}

bool rf_qwen4_forward_clone(struct rf_qwen4_forward *f, uint32_t from)
{
    if (!f->ok || from >= f->n_seqs) {
        return false;
    }
    struct sequence *src = &f->seqs[from];
    struct sequence *dst = f->sq;
    if (src == dst) {
        return true;
    }
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    LAUNCH(f, hipMemcpyAsync(dst->state_block, src->state_block, f->state_bytes, kind, f->stream));
    if (f->snap_bytes > 0) {
        LAUNCH(f, hipMemcpyAsync(dst->snap_block, src->snap_block, f->snap_bytes, kind, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    memcpy(dst->tokens, src->tokens, (size_t)src->pos * sizeof *dst->tokens);
    dst->pos = src->pos;
    dst->slot = src->slot;
    dst->mpos = src->mpos;
    dst->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) {
        dst->snaps[k].pos = src->snaps[k].pos;
        dst->snaps[k].mpos = src->snaps[k].mpos;
    }
    return f->ok;
}

bool rf_qwen4_forward_speculates(const struct rf_qwen4_forward *f)
{
    return f->o.drafter && f->o.rewind;
}

/* The current sequence's allocations, its pointers carved; false on an error. */
static bool make_sequence(struct rf_qwen4_forward *f)
{
    struct sequence *q = f->sq;
    q->tokens = calloc(f->o.max_context, sizeof *q->tokens);
    if (q->tokens == nullptr || !RF_HIP_CHECK(hipMalloc(&q->state_block, f->state_bytes))) {
        return false;
    }
    struct carver state = {.base = q->state_block};
    carve_state(f, &state);
    if (f->o.snapshot) {
        if (!RF_HIP_CHECK(hipMalloc(&q->snap_block, f->snap_bytes))) {
            return false;
        }
        struct carver snap = {.base = q->snap_block};
        carve_snapshots(f, &snap);
    }
    return rf_qwen4_forward_reset(f);
}

bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                             const struct rf_qwen4_forward_options *options,
                             struct rf_qwen4_forward **out)
{
    if (options->max_context == 0 || (options->drafter && model->mtp == nullptr)) {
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
    f->slots = options->rewind ? BATCH + 1 : 1;
    f->n_seqs = options->sequences > 0 ? options->sequences : 1;
    f->seqs = calloc(f->n_seqs, sizeof *f->seqs);
    if (f->seqs == nullptr) {
        free(f);
        return false;
    }
    f->sq = &f->seqs[0];
    struct carver state = {0};
    carve_state(f, &state);
    f->state_bytes = state.used;
    if (options->snapshot) {
        struct carver snap = {0};
        carve_snapshots(f, &snap);
        f->snap_bytes = snap.used;
    }
    struct carver scratch = {0};
    carve_scratch(f, &scratch);
    bool ok = RF_HIP_CHECK(hipStreamCreate(&f->stream));
    f->stream_made = ok;
    ok = ok && RF_HIP_CHECK(hipMalloc(&f->scratch_block, scratch.used));
    if (ok) {
        scratch = (struct carver){.base = f->scratch_block};
        carve_scratch(f, &scratch);
    }
    for (uint32_t i = 0; i < f->n_seqs && ok; i++) {
        f->sq = &f->seqs[i];
        ok = make_sequence(f);
    }
    f->sq = &f->seqs[0];
    if (!ok) {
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
    for (uint32_t i = 0; i < f->n_seqs; i++) {
        struct sequence *q = &f->seqs[i];
        if (q->state_block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(q->state_block));
        }
        if (q->snap_block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(q->snap_block));
        }
        free(q->tokens);
    }
    if (f->scratch_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->scratch_block));
    }
    if (f->stream_made) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->seqs);
    free(f);
}

bool rf_qwen4_forward_use(struct rf_qwen4_forward *f, uint32_t sequence)
{
    if (sequence >= f->n_seqs) {
        return false;
    }
    f->sq = &f->seqs[sequence];
    return true;
}

uint32_t rf_qwen4_forward_sequences(const struct rf_qwen4_forward *f)
{
    return f->n_seqs;
}

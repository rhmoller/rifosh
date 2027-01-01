/*
 * The Qwen4 forward pass (rf_qwen4_forward.h): the products, hyper-connections, DeltaNet,
 * attention with QSA's selection, MoE and PLE of each layer, the drafter's passes, and the
 * passes the API offers. Its setup, sequences and snapshots are rf_qwen4_state.c.
 */
#include "rf_qwen4_forward.h"
#include "rf_linear.h"
#include "rf_qwen4_forward_internal.h"

#include "rf_dflash_ops.h"
#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_qwen4_ops.h"
#include "rf_sample.h"
#include "rf_screen.h"
#include "rf_weight.h"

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
static_assert(RF_QWEN4_VOCAB + 0 <= RF_TOP_K_MAX_N + 0 &&
              RF_TOP_K_MAX + 0 <= RF_DRAFT_DIST_MAX + 0);

/* count: one token's values; the batch's are traced together. */
static void trace(struct rf_qwen4_forward *f, const char *name, int layer, int nth, void *data,
                  size_t count)
{
    if (f->o.trace == nullptr || !f->sq->ok) {
        return;
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->sq->ok) {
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
        f->sq->ok = false;
        return x;
    }
    LAUNCH(f, rf_round_input(type, x, n, f->s.rounded, f->stream));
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
    case RF_Q4_K:
    case RF_Q6_K:
        LAUNCH(f, rf_linear(w, in, w->k, n, y, f->stream));
        break;
    default:
        f->sq->ok = false;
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

/* The parts a prefill BF16 product cuts k into. Few rows make few workgroups, each as long as
 * its part of k: the mixers' down, 260 rows of 8192, took 690 us for 479 tokens in one part and
 * 300 in 16. But every part writes its sums for every token, to be added: for 2048 tokens 16
 * parts took 1290 us and 120 to add, 4 took 930 and 23. */
static uint32_t splits(const struct rf_qwen4_forward *f, const struct rf_weight *w)
{
    if (w->rows > SPLIT_ROWS) {
        return 1;
    }
    uint32_t most = SPLITS;
    if (f->n > SPLITS_8_FROM) {
        most = f->n > SPLITS_4_FROM ? 4 : 8;
    }
    return w->k / 256 < most ? w->k / 256 : most;
}

/* y = W x on the matrix instructions (gemm_product), the weights as f16, of inputs that are. */
static void gemm16(struct rf_qwen4_forward *f, const struct rf_weight *w, const uint16_t *x16,
                   float *y)
{
    if (w->type == RF_BF16) {
        const struct rf_q4_k_segment segment = {
            .weights = w->data, .x16 = x16, .y = y, .rows = w->rows};
        LAUNCH(f, rf_gemm_bf16(&segment, w->k, f->n, splits(f, w), f->s.partial, f->stream));
    } else {
        LAUNCH(f, rf_linear_f16(w, x16, f->n, y, f->stream));
    }
}

/* The same of float inputs, rounded to f16 first. */
static void gemm(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    LAUNCH(f, rf_to_f16(x, w->k, f->n, w->k, f->s.x16, w->k, f->stream));
    gemm16(f, w, f->s.x16, y);
}

/* y = W x for an EXL3 dense weight on f->n tokens (y_stride == 0 means w->rows). */
static void exl3_linear_run(struct rf_qwen4_forward *f, const struct rf_exl3_weight *w,
                            const float *x, float *y, size_t y_stride)
{
    LAUNCH(f, rf_exl3_had128_in(x, nullptr, w->k, w->suh, w->k, f->n, f->s.x16, f->stream));
    const bool inv = (f->o.drafter || f->o.rewind) && f->n <= BATCH;
    LAUNCH(f, rf_exl3_linear(w, f->s.x16, f->n, y, y_stride, nullptr, 0, inv, f->stream));
}

/* y = W x for a dense weight, each of the pass's inputs (w->k apart) to its output. */
static void product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    if (w == &f->m->output && f->m->is_exl3) {
        exl3_linear_run(f, &f->m->exl3_output, x, y, 0);
        return;
    }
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

/* hc_mix in three launches for a token (post, if waiting, and norm; down; the rest), five
 * for more. */
/* The waiting post (if any) and the mixer's norm, in one launch. */
static void post_norm(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, bool halves)
{
    struct scratch *s = &f->s;
    const struct rf_qwen4_hc_post_norm_args pn = {.block = f->post_inject != nullptr ? s->block
                                                                                     : nullptr,
                                                  .inject = f->post_inject,
                                                  .res = s->res,
                                                  .weight = hc->norm,
                                                  .xn = halves ? nullptr : s->xn,
                                                  .xn16 = halves ? s->x16 : nullptr,
                                                  .scales = halves ? s->hc_scale : nullptr,
                                                  .n = HIDDEN,
                                                  .hc = HC,
                                                  .tokens = f->n,
                                                  .eps = f->m->rms_eps};
    f->post_inject = nullptr;
    LAUNCH(f, rf_qwen4_hc_post_norm(&pn, f->stream));
}

static void hc_mix_fused(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, float *inject)
{
    struct scratch *s = &f->s;
    post_norm(f, hc, false);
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
/* Whether a mixer of this pass is hc_mix_prefill's: the GEMMs' shapes, and nothing traced. */
static bool prefill_mixer(const struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc)
{
    static_assert(HC == 4 && RANK == 256, "rf_qwen4_hc_up_gemm's streams and rank");
    return f->o.trace == nullptr && gemm_product(f, &hc->down) && gemm_product(f, &hc->up) &&
           hc->down.k == WIDTH && hc->up.type == RF_BF16 && hc->up.k == RANK &&
           hc->up.rows == WIDTH;
}

/*
 * A prefill's mixer, moving 256 MB less a pass of 2048 tokens than the separate kernels (of
 * ~610; the kernels are at the bus): the norm is stored as f16 only, what the down product
 * reads, and the up product mixes in its launch, the normed streams from res again
 * (rf_qwen4_hc_up_gemm), so the gates are not stored. The bits of hc_mix's other path.
 */
static void hc_mix_prefill(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, float *inject)
{
    struct scratch *s = &f->s;
    post_norm(f, hc, true);
    gemm16(f, &hc->down, s->x16, s->down);
    const uint32_t n_inject = inject != nullptr ? HC : 0;
    LAUNCH(f, rf_qwen4_hc_low(s->down, RANK, n_inject, HC, f->n, s->lo, inject, f->stream));
    LAUNCH(f, rf_to_f16(s->lo, RANK, f->n, RANK, s->x16, RANK, f->stream));
    const struct rf_qwen4_hc_up_gemm_args up = {.weights =
                                                    (const uint16_t *)(const void *)hc->up.data,
                                                .lo16 = s->x16,
                                                .res = s->res,
                                                .scales = s->hc_scale,
                                                .norm = hc->norm,
                                                .mixed = s->mixed,
                                                .n = HIDDEN,
                                                .tokens = f->n};
    LAUNCH(f, rf_qwen4_hc_up_gemm(&up, f->stream));
}

static void hc_mix(struct rf_qwen4_forward *f, const struct rf_qwen4_hc *hc, int layer, int nth,
                   float *inject)
{
    struct scratch *s = &f->s;
    /* The up half is fused for one token only: in a batch each workgroup of rf_qwen4_hc_up
     * makes every token's lo, and the up product took 72 us for 8 tokens, the separate kernels
     * 24 (drafted decoding with it for 2, 3, 4 and 8 tokens: 13.38, 13.48, 13.57 and 13.57 ms
     * a token against 13.37). */
    if (f->o.trace == nullptr && f->n == 1 && hc->up.type == RF_BF16 && hc->up.k == RANK &&
        hc->up.rows == WIDTH && !f->o.llama_rounding) {
        hc_mix_fused(f, hc, inject);
        return;
    }
    if (prefill_mixer(f, hc)) {
        hc_mix_prefill(f, hc, inject);
        return;
    }
    if (f->o.trace == nullptr) {
        post_norm(f, hc, false); /* one launch for any number of tokens */
    } else {
        flush_post(f);
        grouped_norm(f, s->res, hc->norm, s->xn);
    }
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
static struct rf_ring ring(const struct rf_qwen4_forward *f, float *base, size_t stride)
{
    return (struct rf_ring){.base = base, .stride = stride, .slots = f->slots, .from = f->sq->slot};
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

/* The delta rule of layer il on the convolution's output, into s->gated; traced: every step
 * alone. */
static void delta_rule_traced(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_SSM_DIM;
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
                                              .out = s->delta,
                                              .k_head_grouped = f->m->is_exl3};
    LAUNCH(f, rf_qwen4_delta(&delta, f->stream));
    trace(f, "attn_output", il, 0, s->delta, RF_QWEN4_SSM_INNER);
    head_norm(f, s->delta, y->ssm_norm, RF_QWEN4_SSM_V_HEADS, dim, s->normed);
    LAUNCH(f, rf_qwen4_mul_sigmoid(s->normed, s->qkvz + RF_QWEN4_SSM_QKV, dim, SSM_QKVZ,
                                   RF_QWEN4_SSM_V_HEADS, dim, f->n, s->gated, f->stream));
    trace(f, "final_output", il, 0, s->gated, RF_QWEN4_SSM_INNER);
}

/*
 * The same in three launches fewer, with the same bits: q's and k's norms in one (a token's
 * q and k then lie together, in q_l2), the gates in the rule's kernel (but for prefill), and
 * the heads' norm with the output gate.
 */
static void delta_rule(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_SSM_DIM;
    static_assert(SSM_HALF == RF_QWEN4_SSM_K_HEADS * RF_QWEN4_SSM_DIM);
    norm(f, (struct rf_qwen4_norm_args){.x = s->conv, /* q's heads, then k's */
                                        .x_stride = dim,
                                        .x_token = RF_QWEN4_SSM_QKV,
                                        .y = s->q_l2,
                                        .y_stride = dim,
                                        .y_token = (size_t)2 * SSM_HALF,
                                        .rows = 2 * RF_QWEN4_SSM_K_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps / (float)dim,
                                        .post = 1.0f / sqrtf((float)dim)});
    product(f, &y->beta_alpha, s->mixed, s->ba);
    /* a prefill pass keeps the gates' launch: computed in the rule's loop over its tokens they
     * cost it 1.4% (7896 tokens in 5.08 s against 5.01) */
    const bool gates_inside = f->n <= BATCH;
    if (!gates_inside) {
        LAUNCH(f, rf_qwen4_ssm_gates(s->ba, y->ssm_dt, y->ssm_a, RF_QWEN4_SSM_V_HEADS, f->n,
                                     s->beta, s->g, f->stream));
    }
    const struct rf_qwen4_delta_args delta = {.q = s->q_l2,
                                              .k = s->q_l2 + SSM_HALF,
                                              .qk_token = (size_t)2 * SSM_HALF,
                                              .v = s->conv + (size_t)2 * SSM_HALF,
                                              .v_token = RF_QWEN4_SSM_QKV,
                                              .g = s->g,
                                              .beta = s->beta,
                                              .ba = gates_inside ? s->ba : nullptr,
                                              .dt = y->ssm_dt,
                                              .a = y->ssm_a,
                                              .k_heads = RF_QWEN4_SSM_K_HEADS,
                                              .v_heads = RF_QWEN4_SSM_V_HEADS,
                                              .tokens = f->n,
                                              .state = ring(f, f->sq->ssm_state[il], SSM_STATE),
                                              .out = s->delta,
                                              .k_head_grouped = f->m->is_exl3};
    /* WY-WMMA pays two launches + scratch traffic; below 64 tokens scalar F32 is faster and exact
     */
    if (f->n >= 64U && !f->o.llama_rounding && f->o.trace == nullptr) {
        LAUNCH(f, rf_qwen4_delta_prefill_wy(&delta, s->delta_wy, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_delta(&delta, f->stream));
    }
    norm(f, (struct rf_qwen4_norm_args){.x = s->delta,
                                        .x_stride = dim,
                                        .x_token = RF_QWEN4_SSM_INNER,
                                        .weight = y->ssm_norm,
                                        .y = s->gated,
                                        .y_stride = dim,
                                        .y_token = RF_QWEN4_SSM_INNER,
                                        .rows = RF_QWEN4_SSM_V_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f,
                                        .gate = s->qkvz + RF_QWEN4_SSM_QKV,
                                        .gate_stride = dim,
                                        .gate_token = SSM_QKVZ});
}

static void deltanet(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    if (y->exl3_qkv.trellis != nullptr) {
        if (y->exl3_qkv.bits == y->exl3_z.bits && y->exl3_qkv.half_bit == y->exl3_z.half_bit &&
            y->exl3_qkv.cb == y->exl3_z.cb) {
            const size_t xh_step = (size_t)f->n * HIDDEN;
            uint16_t *xh0 = s->x16;
            uint16_t *xh1 = xh0 + xh_step;
            const struct rf_exl3_had_seg hsegs[2] = {
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_qkv.suh, .xh = xh0},
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_z.suh, .xh = xh1},
            };
            const struct rf_exl3_linear_seg lsegs[2] = {
                {.w = &y->exl3_qkv, .xh = xh0, .y = s->qkvz, .y_stride = SSM_QKVZ},
                {.w = &y->exl3_z, .xh = xh1, .y = s->qkvz + RF_QWEN4_SSM_QKV, .y_stride = SSM_QKVZ},
            };
            const bool inv = (f->o.drafter || f->o.rewind) && f->n <= BATCH;
            LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 2, HIDDEN, f->n, f->stream));
            LAUNCH(f, rf_exl3_linear_segments(lsegs, 2, f->n, inv, nullptr, f->stream));
        } else {
            exl3_linear_run(f, &y->exl3_qkv, s->mixed, s->qkvz, SSM_QKVZ);
            exl3_linear_run(f, &y->exl3_z, s->mixed, s->qkvz + RF_QWEN4_SSM_QKV, SSM_QKVZ);
        }
    } else {
        product(f, &y->qkv_gate, s->mixed, s->qkvz);
    }
    trace(f, "linear_attn_qkvz", il, 0, s->qkvz, SSM_QKVZ);
    LAUNCH(f, rf_qwen4_ssm_conv(s->qkvz, SSM_QKVZ, y->ssm_conv,
                                ring(f, f->sq->conv_history[il], CONV_STATE), RF_QWEN4_SSM_QKV,
                                f->n, s->conv, f->stream));
    trace(f, "conv_output_silu", il, 0, s->conv, RF_QWEN4_SSM_QKV);
    if (f->o.trace != nullptr) {
        delta_rule_traced(f, il);
    } else {
        delta_rule(f, il);
    }
    if (y->exl3_ssm_out.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_ssm_out, s->gated, s->block, 0);
    } else {
        product(f, &y->ssm_out, s->gated, s->block);
    }
    trace(f, "linear_attn_out", il, 0, s->block, HIDDEN);
}

static void fill_index_key_args(const struct rf_qwen4_forward *f, const struct sequence *q, int il,
                                struct rf_qwen4_index_args *args)
{
    const bool q4 = qwen4_kv_q4(f);
    const uint32_t pfx_pools = q->prefix_len / RF_QWEN4_KPOOL;
    if (q4) {
        args->keys_i8 = (const int8_t *)q->kv->idx_pooled[il];
        args->key_scales = q->kv->idx_pooled_scale[il];
    } else {
        args->keys = (const uint16_t *)q->kv->idx_pooled[il];
    }
    if (pfx_pools > 0 && q->prefix_kv != nullptr) {
        args->prefix_keys = q->prefix_kv->idx_pooled[il];
        args->prefix_key_scales = q4 ? q->prefix_kv->idx_pooled_scale[il] : nullptr;
        args->prefix_blocks = pfx_pools;
    }
}

static void fill_attn_kv_args(const struct rf_qwen4_forward *f, const struct sequence *q, int il,
                              struct rf_qwen4_attention_args *args)
{
    if (qwen4_kv_q4(f)) {
        args->k_cache_q4 = (const uint8_t *)q->kv->k_cache[il];
        args->v_cache_q4 = (const uint8_t *)q->kv->v_cache[il];
    } else {
        args->k_cache = (const uint16_t *)q->kv->k_cache[il];
        args->v_cache = (const uint16_t *)q->kv->v_cache[il];
    }
    if (q->prefix_len > 0 && q->prefix_kv != nullptr) {
        args->prefix_k = q->prefix_kv->k_cache[il];
        args->prefix_v = q->prefix_kv->v_cache[il];
        args->prefix_len = q->prefix_len;
    }
}

/* QSA's indexer keys: the batch's raw keys into the cache, then the pooled key of each block
 * the batch completes (its mean, normed, roped at its first position). */
static void index_keys(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    if (q->pos < q->prefix_len || q->kv == nullptr) {
        f->sq->ok = false;
        return;
    }
    const uint32_t slot = q->pos - q->prefix_len;
    const uint32_t pfx_pools = q->prefix_len / RF_QWEN4_KPOOL;
    if (y->exl3_index_qk.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_index_qk, s->mixed, s->idx_qk, 0);
        const size_t qk_pitch = (size_t)(IDX_Q + IDX_DIM) * sizeof(float);
        LAUNCH(f,
               hipMemcpy2DAsync(s->idx_k, IDX_DIM * sizeof(float), s->idx_qk + IDX_Q, qk_pitch,
                                IDX_DIM * sizeof(float), f->n, hipMemcpyDeviceToDevice, f->stream));
    } else {
        product(f, &y->index_k, s->mixed, s->idx_k);
    }
    trace(f, "indexer_k_raw", il, 0, s->idx_k, IDX_DIM);
    LAUNCH(f, rf_to_f16(s->idx_k, IDX_DIM, f->n, IDX_DIM,
                        q->kv->idx_raw[il] + (size_t)slot * IDX_DIM, IDX_DIM, f->stream));
    const uint32_t first = q->pos / RF_QWEN4_KPOOL;
    const uint32_t blocks = (q->pos + f->n) / RF_QWEN4_KPOOL - first;
    if (blocks == 0) {
        return;
    }
    const uint32_t tail_first = first - pfx_pools;
    LAUNCH(f, rf_qwen4_pool_mean(q->kv->idx_raw[il], IDX_DIM, tail_first, blocks, s->pooled,
                                 f->stream));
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
    if (q->has_mrope) {
        LAUNCH(f, rf_qwen4_mrope(s->pooled, 1, IDX_DIM, RF_QWEN4_ROPE_DIMS, s->pool_mpos,
                                 f->m->mrope_sections[1], f->m->mrope_sections[2], blocks,
                                 f->m->rope_base, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_rope(s->pooled, 1, IDX_DIM, RF_QWEN4_ROPE_DIMS, first * RF_QWEN4_KPOOL,
                                RF_QWEN4_KPOOL, blocks, f->m->rope_base, f->stream));
    }
    if (qwen4_kv_q4(f)) {
        LAUNCH(f,
               rf_qwen4_quantize_i8(s->pooled, IDX_DIM, blocks,
                                    (int8_t *)q->kv->idx_pooled[il] + (size_t)tail_first * IDX_DIM,
                                    q->kv->idx_pooled_scale[il] + tail_first, f->stream));
    } else {
        LAUNCH(f, rf_to_f16(s->pooled, IDX_DIM, blocks, IDX_DIM,
                            (uint16_t *)q->kv->idx_pooled[il] + (size_t)tail_first * IDX_DIM,
                            IDX_DIM, f->stream));
    }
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
    if (y->exl3_index_qk.trellis != nullptr) {
        const size_t qk_pitch = (size_t)(IDX_Q + IDX_DIM) * sizeof(float);
        LAUNCH(f,
               hipMemcpy2DAsync(s->idx_q, IDX_Q * sizeof(float), s->idx_qk, qk_pitch,
                                IDX_Q * sizeof(float), f->n, hipMemcpyDeviceToDevice, f->stream));
    } else {
        product(f, &y->index_q, s->mixed, s->idx_q);
    }
    head_norm(f, s->idx_q, y->index_q_norm, RF_QWEN4_INDEXER_HEADS, dim, s->idx_q);
    if (f->pass_mpos != nullptr) {
        LAUNCH(f, rf_qwen4_mrope(s->idx_q, RF_QWEN4_INDEXER_HEADS, dim, RF_QWEN4_ROPE_DIMS,
                                 f->pass_mpos, f->m->mrope_sections[1], f->m->mrope_sections[2],
                                 f->n, f->m->rope_base, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_rope(s->idx_q, RF_QWEN4_INDEXER_HEADS, dim, RF_QWEN4_ROPE_DIMS,
                                f->pass_rope_pos, 1, f->n, f->m->rope_base, f->stream));
    }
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
    struct rf_qwen4_index_args args = {.q = s->idx_q + (size_t)t0 * IDX_Q,
                                       .heads = RF_QWEN4_INDEXER_HEADS,
                                       .dim = dim,
                                       .pos = pos,
                                       .tokens = n,
                                       .weight = 1.0f / sqrtf((float)dim),
                                       .score = s->idx_score,
                                       .score_stride = f->pools};
    fill_index_key_args(f, f->sq, il, &args);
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
    const struct sequence *q = f->sq;
    if (selecting) {
        struct rf_qwen4_index_args index = {.q = s->idx_q,
                                            .heads = RF_QWEN4_INDEXER_HEADS,
                                            .dim = IDX_DIM,
                                            .pos = q->pos,
                                            .tokens = f->n,
                                            .weight = 1.0f / sqrtf((float)IDX_DIM),
                                            .score = s->idx_score,
                                            .score_stride = f->pools};
        fill_index_key_args(f, q, il, &index);
        LAUNCH(f, rf_qwen4_index_score_prefill(&index, f->stream));
        LAUNCH(f, rf_qwen4_index_select(s->idx_score, q->pos, f->n, TOP_POOLS, f->pools, s->pick,
                                        nullptr, 0, f->stream));
    }
    struct rf_qwen4_prefill_attention_args args = {.q = s->q,
                                                   .heads = RF_QWEN4_HEADS,
                                                   .kv_heads = RF_QWEN4_KV_HEADS,
                                                   .pos = q->pos,
                                                   .tokens = f->n,
                                                   .scale = 1.0f / sqrtf((float)RF_QWEN4_HEAD_DIM),
                                                   .pick = selecting ? s->pick : nullptr,
                                                   .pick_stride = f->pools,
                                                   .pick_from = 0,
                                                   .out = s->attn};
    if (qwen4_kv_q4(f)) {
        args.k_cache_q4 = (const uint8_t *)q->kv->k_cache[il];
        args.v_cache_q4 = (const uint8_t *)q->kv->v_cache[il];
    } else {
        args.k_cache = (const uint16_t *)q->kv->k_cache[il];
        args.v_cache = (const uint16_t *)q->kv->v_cache[il];
    }
    if (q->prefix_len > 0 && q->prefix_kv != nullptr) {
        args.prefix_k = q->prefix_kv->k_cache[il];
        args.prefix_v = q->prefix_kv->v_cache[il];
        args.prefix_len = q->prefix_len;
    }
    LAUNCH(f, rf_qwen4_attention_prefill(&args, f->stream));
}

/* Layer il's queries (s->q), and the pass's keys and values into the caches; traced: every
 * step alone. */
static void attention_inputs_traced(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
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
    if (f->pass_mpos != nullptr) {
        LAUNCH(f, rf_qwen4_mrope(s->q, RF_QWEN4_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pass_mpos,
                                 f->m->mrope_sections[1], f->m->mrope_sections[2], f->n,
                                 f->m->rope_base, f->stream));
        trace(f, "Qcur", il, 0, s->q, Q_WIDTH);
        LAUNCH(f, rf_qwen4_mrope(s->k, RF_QWEN4_KV_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pass_mpos,
                                 f->m->mrope_sections[1], f->m->mrope_sections[2], f->n,
                                 f->m->rope_base, f->stream));
        trace(f, "Kcur", il, 1, s->k, KV_WIDTH);
    } else {
        LAUNCH(f, rf_qwen4_rope(s->q, RF_QWEN4_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pass_rope_pos, 1,
                                f->n, f->m->rope_base, f->stream));
        trace(f, "Qcur", il, 0, s->q, Q_WIDTH);
        LAUNCH(f, rf_qwen4_rope(s->k, RF_QWEN4_KV_HEADS, dim, RF_QWEN4_ROPE_DIMS, f->pass_rope_pos,
                                1, f->n, f->m->rope_base, f->stream));
        trace(f, "Kcur", il, 1, s->k, KV_WIDTH);
    }
    const uint32_t slot = f->sq->pos - f->sq->prefix_len;
    if (qwen4_kv_q4(f)) {
        const size_t qoff = (size_t)slot * qwen4_kv_row_bytes(f);
        LAUNCH(f, rf_qwen4_kv_store_q4(s->k, s->v, RF_QWEN4_KV_HEADS, f->n,
                                       (uint8_t *)f->sq->kv->k_cache[il] + qoff,
                                       (uint8_t *)f->sq->kv->v_cache[il] + qoff, f->stream));
    } else {
        const size_t row = (size_t)slot * KV_WIDTH;
        LAUNCH(f, rf_to_f16(s->k, KV_WIDTH, f->n, KV_WIDTH,
                            (uint16_t *)f->sq->kv->k_cache[il] + row, KV_WIDTH, f->stream));
        LAUNCH(f, rf_to_f16(s->v, KV_WIDTH, f->n, KV_WIDTH,
                            (uint16_t *)f->sq->kv->v_cache[il] + row, KV_WIDTH, f->stream));
    }
}

/* The same with the norms, the turns and the caches' f16 in one launch (five fewer). */
static void attention_inputs(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    if (y->exl3_q.trellis != nullptr) {
        if (y->exl3_q.bits == y->exl3_k.bits && y->exl3_q.bits == y->exl3_v.bits &&
            y->exl3_q.half_bit == y->exl3_k.half_bit && y->exl3_q.half_bit == y->exl3_v.half_bit &&
            y->exl3_q.cb == y->exl3_k.cb && y->exl3_q.cb == y->exl3_v.cb) {
            const size_t xh_step = (size_t)f->n * HIDDEN;
            uint16_t *xh0 = s->x16;
            uint16_t *xh1 = xh0 + xh_step;
            uint16_t *xh2 = xh1 + xh_step;
            const struct rf_exl3_had_seg hsegs[3] = {
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_q.suh, .xh = xh0},
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_k.suh, .xh = xh1},
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_v.suh, .xh = xh2},
            };
            const struct rf_exl3_linear_seg lsegs[3] = {
                {.w = &y->exl3_q, .xh = xh0, .y = s->q_full, .y_stride = 0},
                {.w = &y->exl3_k, .xh = xh1, .y = s->k, .y_stride = 0},
                {.w = &y->exl3_v, .xh = xh2, .y = s->v, .y_stride = 0},
            };
            const bool inv = (f->o.drafter || f->o.rewind) && f->n <= BATCH;
            LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 3, HIDDEN, f->n, f->stream));
            LAUNCH(f, rf_exl3_linear_segments(lsegs, 3, f->n, inv, nullptr, f->stream));
        } else {
            exl3_linear_run(f, &y->exl3_q, s->mixed, s->q_full, 0);
            exl3_linear_run(f, &y->exl3_k, s->mixed, s->k, 0);
            exl3_linear_run(f, &y->exl3_v, s->mixed, s->v, 0);
        }
    } else {
        product(f, &y->q, s->mixed, s->q_full);
        product(f, &y->k, s->mixed, s->k);
        product(f, &y->v, s->mixed, s->v);
    }
    const uint32_t slot = f->sq->pos - f->sq->prefix_len;
    struct rf_qwen4_attention_prep_args prep = {.q_full = s->q_full,
                                                .q_stride = (size_t)2 * dim,
                                                .q_token = (size_t)2 * Q_WIDTH,
                                                .q_norm = y->q_norm,
                                                .q = s->q,
                                                .k = s->k,
                                                .k_norm = y->k_norm,
                                                .v = s->v,
                                                .heads = RF_QWEN4_HEADS,
                                                .kv_heads = RF_QWEN4_KV_HEADS,
                                                .dim = dim,
                                                .rope_dims = RF_QWEN4_ROPE_DIMS,
                                                .pos = f->pass_rope_pos,
                                                .mpos = f->pass_mpos,
                                                .mrope_sec_y = f->m->mrope_sections[1],
                                                .mrope_sec_x = f->m->mrope_sections[2],
                                                .tokens = f->n,
                                                .eps = f->m->rms_eps,
                                                .rope_base = f->m->rope_base};
    if (qwen4_kv_q4(f)) {
        const size_t qoff = (size_t)slot * qwen4_kv_row_bytes(f);
        prep.k_cache_q4 = (uint8_t *)f->sq->kv->k_cache[il] + qoff;
        prep.v_cache_q4 = (uint8_t *)f->sq->kv->v_cache[il] + qoff;
    } else {
        const size_t row = (size_t)slot * KV_WIDTH;
        prep.k_cache = (uint16_t *)f->sq->kv->k_cache[il] + row;
        prep.v_cache = (uint16_t *)f->sq->kv->v_cache[il] + row;
    }
    LAUNCH(f, rf_qwen4_attention_prep(&prep, f->stream));
}

static void attention(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    index_keys(f, il);
    const bool selecting = index_queries(f, il);
    const bool traced = f->o.trace != nullptr;
    if (traced) {
        attention_inputs_traced(f, il);
    } else {
        attention_inputs(f, il);
    }
    if (f->n > BATCH) {
        prefill_attention(f, il, selecting);
    }
    /* the output gate with the attention's last launch, but when traced or in prefill */
    const bool gate_inside = !traced && f->n <= BATCH;
    /* the pass's keys are all in the caches: each tile's queries see theirs */
    for (uint32_t t0 = 0; f->n <= BATCH && t0 < f->n; t0 += BATCH) {
        const uint32_t *visible = selecting ? index_select(f, il, t0) : nullptr;
        struct rf_qwen4_attention_args args = {
            .q = s->q + (size_t)t0 * Q_WIDTH,
            .heads = RF_QWEN4_HEADS,
            .kv_heads = RF_QWEN4_KV_HEADS,
            .head_dim = dim,
            .n_kv = f->sq->pos + t0 + 1,
            .tokens = tile(f, t0),
            .scale = 1.0f / sqrtf((float)dim),
            .visible = visible,
            .visible_stride = VISIBLE,
            .partial = s->attn_spans,
            .out = s->attn + (size_t)t0 * Q_WIDTH,
            .gate = gate_inside ? s->q_full + (size_t)t0 * 2 * Q_WIDTH + dim : nullptr,
            .gate_stride = (size_t)2 * dim,
            .gate_token = (size_t)2 * Q_WIDTH};
        fill_attn_kv_args(f, f->sq, il, &args);
        LAUNCH(f, rf_qwen4_attention(&args, f->stream));
    }
    trace(f, "attn_pregate", il, 0, s->attn, Q_WIDTH);
    if (!gate_inside) {
        LAUNCH(f,
               rf_qwen4_mul_sigmoid(s->attn, s->q_full + dim, (size_t)2 * dim, (size_t)2 * Q_WIDTH,
                                    RF_QWEN4_HEADS, dim, f->n, s->attn, f->stream));
    }
    trace(f, "attn_gated", il, 0, s->attn, Q_WIDTH);
    if (y->exl3_o.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_o, s->attn, s->block, 0);
    } else {
        product(f, &y->o, s->attn, s->block);
    }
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
    LAUNCH(f, rf_silu_mul(s->e_gate, s->e_up, n * USED * FF, s->e_act, f->stream));
    trace(f, "ffn_moe_swiglu", il, 0, s->e_act, (size_t)USED * FF);
    experts(f, &y->down_exps, s->e_act, false, s->e_down);
    trace(f, "ffn_moe_down", il, 0, s->e_down, (size_t)USED * HIDDEN);
    LAUNCH(f, rf_moe_weighted_sum(s->e_down, s->weights, USED, HIDDEN, n, s->moe, f->stream));
    trace(f, "ffn_moe_out", il, 0, s->moe, HIDDEN);
    shared_product(f, &y->shared_gate, s->mixed, s->s_gate);
    trace(f, "ffn_gate", il, 0, s->s_gate, RF_QWEN4_SHARED_FF);
    shared_product(f, &y->shared_up, s->mixed, s->s_up);
    trace(f, "ffn_up", il, 0, s->s_up, RF_QWEN4_SHARED_FF);
    LAUNCH(f, rf_silu_mul(s->s_gate, s->s_up, n * RF_QWEN4_SHARED_FF, s->s_act, f->stream));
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
    LAUNCH(f, rf_silu_mul(s->s_gate, s->s_up, n * FF, s->s_act, f->stream));
    product(f, &y->shared_down, s->s_act, s->s_down);
}

static void moe_exl3(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y)
{
    struct scratch *s = &f->s;
    const uint32_t n = f->n;
    const uint32_t picks = n * USED;

    if (n > BATCH) {
        LAUNCH(f, rf_gemm_f32((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                              y->shared_router, HIDDEN, s->mixed, n, s->logits, s->s_router,
                              f->stream));
    } else if (y->router_bf16 != nullptr) {
        LAUNCH(f, rf_qwen4_router_bf16(y->router_bf16, RF_QWEN4_EXPERTS,
                                       y->router_bf16 + (size_t)RF_QWEN4_EXPERTS * HIDDEN, HIDDEN,
                                       s->mixed, n, s->logits, s->s_router, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_router((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                                  y->shared_router, HIDDEN, s->mixed, n, s->logits, s->s_router,
                                  f->stream));
    }
    LAUNCH(f, rf_qwen4_route(s->logits, RF_QWEN4_EXPERTS, USED, n, s->probs, s->ids, s->weights,
                             f->stream));

    /* Shared expert (EXL3 dense) */
    const bool inv = (f->o.drafter || f->o.rewind) && n <= BATCH;
    if (y->exl3_shared_gate.bits == y->exl3_shared_up.bits &&
        y->exl3_shared_gate.half_bit == y->exl3_shared_up.half_bit &&
        y->exl3_shared_gate.cb == y->exl3_shared_up.cb) {
        const size_t xh_step = (size_t)n * HIDDEN;
        uint16_t *xh_g = s->x16;
        uint16_t *xh_u = xh_g + xh_step;
        const struct rf_exl3_had_seg hsegs[2] = {
            {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_shared_gate.suh, .xh = xh_g},
            {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_shared_up.suh, .xh = xh_u},
        };
        const struct rf_exl3_linear_seg lsegs[2] = {
            {.w = &y->exl3_shared_gate, .xh = xh_g, .y = s->s_gate, .y_stride = 0},
            {.w = &y->exl3_shared_up, .xh = xh_u, .y = s->s_up, .y_stride = 0},
        };
        bool sh_had_done = true;
        LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 2, HIDDEN, n, f->stream));
        LAUNCH(f, rf_exl3_linear_segments(lsegs, 2, n, inv, &sh_had_done, f->stream));
        LAUNCH(f, rf_exl3_swiglu_had128_in(
                      s->s_gate, s->s_up, sh_had_done ? nullptr : y->exl3_shared_gate.svh,
                      sh_had_done ? nullptr : y->exl3_shared_up.svh, y->exl3_shared_down.suh,
                      RF_QWEN4_SHARED_FF, n, s->x16, f->stream));
        LAUNCH(f, rf_exl3_linear(&y->exl3_shared_down, s->x16, n, s->s_down, 0, nullptr, 0, inv,
                                 f->stream));
    } else {
        exl3_linear_run(f, &y->exl3_shared_gate, s->mixed, s->s_gate, 0);
        exl3_linear_run(f, &y->exl3_shared_up, s->mixed, s->s_up, 0);
        LAUNCH(f, rf_silu_mul(s->s_gate, s->s_up, n * RF_QWEN4_SHARED_FF, s->s_act, f->stream));
        exl3_linear_run(f, &y->exl3_shared_down, s->s_act, s->s_down, 0);
    }

    /* Routed experts (EXL3 MoE) */
    LAUNCH(f, rf_exl3_moe_had128_in_dual(s->mixed, nullptr, HIDDEN, y->exl3_moe_gate.suh,
                                         y->exl3_moe_up.suh, s->ids, HIDDEN, picks, USED,
                                         s->exl3_moe_xh_g, s->exl3_moe_xh_u, f->stream));
    if (n > BATCH) {
        LAUNCH(f, rf_moe_sort(s->ids, picks, RF_QWEN4_EXPERTS, s->sorted, f->stream));
        LAUNCH(f, rf_exl3_moe_pack64(s->sorted, f->stream));
        uint32_t max_tiles = picks / 64U + RF_QWEN4_EXPERTS;
        if (max_tiles > RF_MOE_MAX_TILES) {
            max_tiles = RF_MOE_MAX_TILES;
        }
        LAUNCH(f, rf_exl3_moe_gemm_dual(&y->exl3_moe_gate, &y->exl3_moe_up, s->exl3_moe_xh_g,
                                        s->exl3_moe_xh_u, s->sorted, max_tiles, s->e_gate, s->e_up,
                                        f->stream));
        LAUNCH(f, rf_exl3_moe_swiglu_had128_in(s->e_gate, s->e_up, nullptr, nullptr, 0.0f, 0.0f,
                                               y->exl3_moe_down.suh, s->ids, FF, picks, s->e_act16,
                                               f->stream));
        LAUNCH(f, rf_exl3_moe_gemm(&y->exl3_moe_down, s->e_act16, s->sorted, max_tiles, s->e_down,
                                   f->stream));
    } else {
        const bool use_groups = n > 1 || f->o.drafter || f->o.rewind;
        if (use_groups) {
            LAUNCH(f, rf_moe_group(s->ids, picks, s->groups, f->stream));
        }
        const struct rf_moe_groups *grp = use_groups ? s->groups : nullptr;
        bool moe_had_done = true;
        LAUNCH(f, rf_exl3_moe_matvec_dual(&y->exl3_moe_gate, &y->exl3_moe_up, s->exl3_moe_xh_g,
                                          s->exl3_moe_xh_u, s->ids, grp, picks, s->e_gate, s->e_up,
                                          &moe_had_done, f->stream));
        LAUNCH(f, rf_exl3_moe_swiglu_had128_in(
                      s->e_gate, s->e_up, moe_had_done ? nullptr : y->exl3_moe_gate.svh,
                      moe_had_done ? nullptr : y->exl3_moe_up.svh, 0.0f, 0.0f, y->exl3_moe_down.suh,
                      s->ids, FF, picks, s->e_act16, f->stream));
        LAUNCH(f, rf_exl3_moe_matvec(&y->exl3_moe_down, s->e_act16, s->ids, grp, picks, s->e_down,
                                     f->stream));
    }
    LAUNCH(f, rf_qwen4_moe_out(s->e_down, s->weights, USED, s->s_down, s->s_router, HIDDEN, n,
                               s->block, f->stream));
}

/* The MoE block: untraced, in 5 launches, with the traced pass's bits; a prefill pass on the
 * matrix instructions. */
static void moe(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    if (y->exl3_moe_gate.trellis != nullptr) {
        moe_exl3(f, y);
        return;
    }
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
        LAUNCH(f, rf_gemm_f32((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                              y->shared_router, HIDDEN, s->mixed, f->n, s->logits, s->s_router,
                              f->stream));
    }
    if (f->n <= BATCH && y->router_bf16 != nullptr) { /* the same bits from half the bytes */
        LAUNCH(f, rf_qwen4_router_bf16(y->router_bf16, RF_QWEN4_EXPERTS,
                                       y->router_bf16 + (size_t)RF_QWEN4_EXPERTS * HIDDEN, HIDDEN,
                                       s->mixed, f->n, s->logits, s->s_router, f->stream));
    } else if (f->n <= BATCH) {
        LAUNCH(f, rf_qwen4_router((const float *)(const void *)y->router.data, RF_QWEN4_EXPERTS,
                                  y->shared_router, HIDDEN, s->mixed, f->n, s->logits, s->s_router,
                                  f->stream));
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

/* Gathers rows of a host table (n weights of `type` each) into the device buffer, n floats a
 * row, through the staging rows. */
static void gather(struct rf_qwen4_forward *f, const uint8_t *table, enum rf_qtype type,
                   const uint32_t *rows, uint32_t count, uint32_t n, float *dst)
{
    float *host = f->host_rows;
    if ((size_t)count * n > sizeof f->host_rows / sizeof *host) {
        f->sq->ok = false;
        return;
    }
    for (uint32_t r = 0; r < count; r++) {
        if (!rf_dequantize_row(type, table, rows[r], n, host + (size_t)r * n)) {
            f->sq->ok = false;
        }
    }
    /* synchronous: the staging rows are reused by the next gather */
    LAUNCH(f, hipMemcpy(dst, host, (size_t)count * n * sizeof(float), hipMemcpyHostToDevice));
}

/* Gathers token embedding rows into dst (n rows of HIDDEN floats). */
static void gather_embed(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n, float *dst)
{
    if (f->m->is_exl3) {
        float *host = f->host_rows;
        if ((size_t)n * HIDDEN > sizeof f->host_rows / sizeof *host) {
            f->sq->ok = false;
            return;
        }
        const size_t row_u16 = (size_t)((HIDDEN + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP) *
                               (1U + 16U * f->m->exl3_embd_bits);
        for (uint32_t t = 0; t < n; t++) {
            if (!rf_exl3_dequant_embed_row(f->m->exl3_embd + (size_t)tokens[t] * row_u16, HIDDEN,
                                           f->m->exl3_embd_bits, f->m->exl3_embd_signs,
                                           host + (size_t)t * HIDDEN)) {
                f->sq->ok = false;
            }
        }
        LAUNCH(f, hipMemcpy(dst, host, (size_t)n * HIDDEN * sizeof(float), hipMemcpyHostToDevice));
        return;
    }
    for (uint32_t t = 0; t < n; t++) {
        f->rows[t] = (uint32_t)tokens[t];
    }
    gather(f, f->m->token_embd, RF_Q4_K, f->rows, n, HIDDEN, dst);
}

/* Gathers PLE n-gram rows (f->n * RF_QWEN4_PLE_HEADS rows of RF_QWEN4_PLE_DIM) into dst. */
static void gather_ple(struct rf_qwen4_forward *f, const uint32_t *rows, float *dst)
{
    const struct rf_qwen4_model *m = f->m;
    const uint32_t count = f->n * RF_QWEN4_PLE_HEADS;
    if (!m->is_exl3) {
        gather(f, m->ple_table, RF_Q5_0, rows, count, RF_QWEN4_PLE_DIM, dst);
        return;
    }
    float *host = f->host_rows;
    if ((size_t)count * RF_QWEN4_PLE_DIM > sizeof f->host_rows / sizeof *host) {
        f->sq->ok = false;
        return;
    }
    for (uint32_t r = 0; r < count; r++) {
        const uint64_t row = rows[r];
        const uint64_t shard = row / m->exl3_ple_shard_rows;
        const uint64_t local = row % m->exl3_ple_shard_rows;
        const uint32_t head = r % RF_QWEN4_PLE_HEADS;
        const float *bias = m->exl3_ple_bias != nullptr
                                ? m->exl3_ple_bias + (size_t)head * RF_QWEN4_PLE_DIM
                                : nullptr;
        if (shard >= m->exl3_ple_n_shards ||
            !rf_exl3_dequant_ring(m->exl3_ple_shards[shard] + local * m->exl3_ple_row_u16,
                                  RF_QWEN4_PLE_DIM, m->exl3_ple_bits, nullptr, bias,
                                  host + (size_t)r * RF_QWEN4_PLE_DIM)) {
            f->sq->ok = false;
        }
    }
    LAUNCH(f, hipMemcpy(dst, host, (size_t)count * RF_QWEN4_PLE_DIM * sizeof(float),
                        hipMemcpyHostToDevice));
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
    gather_ple(f, rows, s->ple_emb);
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

static void clear_sparse_range(struct rf_qwen4_forward *f, uint32_t rows)
{
    if (f->sparse_logits == nullptr) {
        return;
    }
    const uint32_t clr = rows <= BATCH ? rows : BATCH;
    for (uint32_t i = 0; i < clr; i++) {
        f->sparse_logits[i].count = 0;
    }
}

static bool range_has_sparse(const struct rf_qwen4_forward *f, uint32_t off, uint32_t count)
{
    if (f->sparse_logits == nullptr) {
        return false;
    }
    for (uint32_t i = 0; i < count; i++) {
        if (f->sparse_logits[off + i].count == 0) {
            return false;
        }
    }
    return true;
}

static void output(struct rf_qwen4_forward *f, float *logits, int32_t *argmax)
{
    struct scratch *s = &f->s;
    hc_mix(f, &f->m->hc_head, -1, 0, nullptr);
    trace(f, "result_norm", -1, 0, s->mixed, HIDDEN);
    if (logits == nullptr && argmax == nullptr) {
        return;
    }
    const bool screen_ok = f->m->has_screen && !f->o.llama_rounding && f->o.trace == nullptr &&
                           f->n <= BATCH && s->screen_scratch != nullptr;
    const bool use_screen = screen_ok && ((logits == nullptr && argmax != nullptr) ||
                                          (logits != nullptr && isfinite(f->screen_margin)));
    const bool want_sparse =
        use_screen && logits != nullptr && argmax == nullptr && f->sparse_logits != nullptr;
    bool sparse_ok = false;
    if (use_screen) {
        const struct rf_lm_screen_args args = {
            .type = f->m->output.type,
            .weights = f->m->output.data,
            .screen = &f->m->screen,
            .x = s->mixed,
            .tokens = f->n,
            .margin = logits == nullptr ? 0.0f : f->screen_margin,
            .softcap = 0.0f,
            .logits_stride = RF_QWEN4_VOCAB,
            .scratch = s->screen_scratch,
            .logits = s->out_logits,
        };
        LAUNCH(f, rf_lm_screen_head(&args, f->stream));
        if (want_sparse) {
            bool fell_back = true;
            LAUNCH(f, rf_lm_screen_read_sparse(s->screen_scratch, RF_QWEN4_VOCAB, f->n,
                                               f->sparse_logits, &fell_back, f->stream));
            sparse_ok = !fell_back;
        }
    } else {
        clear_sparse_range(f, f->n);
        product(f, &f->m->output, s->mixed, s->out_logits);
    }
    trace(f, "result_output", -1, 0, s->out_logits, RF_QWEN4_VOCAB);
    if (argmax != nullptr) {
        LAUNCH(f, rf_argmax_rows(s->out_logits, f->n, RF_QWEN4_VOCAB, RF_QWEN4_VOCAB, s->argmax,
                                 f->stream));
        LAUNCH(f, hipMemcpyAsync(argmax, s->argmax, f->n * sizeof *argmax, hipMemcpyDeviceToHost,
                                 f->stream));
    }
    if (logits != nullptr && !sparse_ok) {
        LAUNCH(f,
               hipMemcpyAsync(logits, s->out_logits, (size_t)f->n * RF_QWEN4_VOCAB * sizeof *logits,
                              hipMemcpyDeviceToHost, f->stream));
    }
}

void rf_qwen4_forward_set_screen_margin(struct rf_qwen4_forward *f, float margin)
{
    f->screen_margin = margin;
}

void rf_qwen4_forward_set_sparse_logits(struct rf_qwen4_forward *f, struct rf_sparse_logits *out)
{
    f->sparse_logits = out;
}

/* The batch's embeddings, as 4 streams each. */
static void embed_streams(struct rf_qwen4_forward *f)
{
    struct scratch *s = &f->s;
    trace(f, "model.input_embed", -1, 0, s->block, HIDDEN);
    for (uint32_t h = 0; h < HC; h++) {
        LAUNCH(f, hipMemcpy2DAsync(s->res + (size_t)h * HIDDEN, WIDTH * sizeof(float), s->block,
                                   HIDDEN * sizeof(float), HIDDEN * sizeof(float), f->n,
                                   hipMemcpyDeviceToDevice, f->stream));
    }
    trace(f, "hc_init", -1, 0, s->res, WIDTH);
}

static void embed(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n)
{
    gather_embed(f, tokens, n, f->s.block);
    embed_streams(f);
}

static void embed_rows(struct rf_qwen4_forward *f, const float *embd)
{
    LAUNCH(f, hipMemcpy(f->s.block, embd, (size_t)f->n * HIDDEN * sizeof(float),
                        hipMemcpyHostToDevice));
    embed_streams(f);
}

/* Sets up pass_mpos / pass_rope_pos and uploads QSA pooled-block M-RoPE positions when needed. */
static void prepare_pass_mpos(struct rf_qwen4_forward *f, uint32_t slot0, uint32_t n, bool use_3d,
                              uint32_t rope_pos0, bool const_t)
{
    f->pass_rope_pos = rope_pos0;
    f->pass_mpos = nullptr;
    f->pass_mpos_const_t = const_t;
    if (!f->sq->has_mrope) {
        return;
    }
    if (use_3d) {
        LAUNCH(f, hipMemcpy(f->s.mpos, f->sq->slot_mpos + slot0, (size_t)n * sizeof *f->s.mpos,
                            hipMemcpyHostToDevice));
        f->pass_mpos = f->s.mpos;
    }
    const uint32_t first = slot0 / RF_QWEN4_KPOOL;
    const uint32_t blocks = (slot0 + n) / RF_QWEN4_KPOOL - first;
    if (blocks > 0) {
        struct rf_qwen4_mpos pool_host[PREFILL / RF_QWEN4_KPOOL + 2];
        for (uint32_t b = 0; b < blocks; b++) {
            pool_host[b] = f->sq->slot_mpos[(size_t)(first + b) * RF_QWEN4_KPOOL];
        }
        LAUNCH(f, hipMemcpy(f->s.pool_mpos, pool_host, (size_t)blocks * sizeof *pool_host,
                            hipMemcpyHostToDevice));
    }
}

void rf_qwen4_forward_product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x,
                              float *y)
{
    product(f, w, x, y);
}

void rf_qwen4_forward_trace(struct rf_qwen4_forward *f, const char *name, int layer, int nth,
                            void *data, size_t count)
{
    trace(f, name, layer, nth, data, count);
}

void rf_qwen4_forward_embeddings(struct rf_qwen4_forward *f, const int32_t *tokens, float *dst)
{
    gather_embed(f, tokens, f->n, dst);
}

/* ------------------------------------------------------------------- the MTP drafter */

/* The pass's residuals (before the final mixer) into the drafter's rows. */
static void keep_rows(struct rf_qwen4_forward *f)
{
    flush_post(f);
    const size_t row = f->sq->pos + 1 - f->sq->mpos;
    if (row + f->n > PREFILL + 1) {
        f->sq->ok = false;
        return;
    }
    LAUNCH(f, hipMemcpyAsync(f->sq->h_rows + row * WIDTH, f->s.res,
                             (size_t)f->n * WIDTH * sizeof(float), hipMemcpyDeviceToDevice,
                             f->stream));
}

/* The drafter's input: (the token's embedding normed, a stream of the residual h normed over
 * all 4) for each stream, through eh_proj, as the 4 streams of its residual. Either tokens or
 * embd_host (n x HIDDEN floats on host) is provided. */
static void mtp_input(struct rf_qwen4_forward *f, const int32_t *tokens, const float *embd_host,
                      uint32_t n, float *h)
{
    const struct rf_qwen4_mtp *d = f->m->mtp;
    struct scratch *s = &f->s;
    if (embd_host != nullptr) {
        LAUNCH(f, hipMemcpy(s->block, embd_host, (size_t)n * HIDDEN * sizeof(float),
                            hipMemcpyHostToDevice));
    } else {
        gather_embed(f, tokens, n, s->block);
    }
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
    LAUNCH(f, hipMemcpy2DAsync(eh, 2 * row, s->gate, row, row, (size_t)HC * n,
                               hipMemcpyDeviceToDevice, f->stream));
    LAUNCH(f, hipMemcpy2DAsync(eh + HIDDEN, 2 * row, s->xn, row, row, (size_t)HC * n,
                               hipMemcpyDeviceToDevice, f->stream));
    f->n = HC * n; /* a product input a stream */
    product(f, &d->eh_proj, eh, s->res);
    f->n = n;
    trace(f, "mtp_eh_proj", MTP, 0, s->res, WIDTH);
}

enum mtp_pick {
    MTP_NO_PICK = 0,
    MTP_TOP1,
    MTP_TOPK
};

/*
 * The drafter on n tokens (up to MTP_CHUNK) at positions from pos, token t with the residual
 * h + t x WIDTH (llama.cpp's graph_mtp). With MTP_TOP1: the last one's residual into h_draft,
 * and its most likely next token and probability into s.argmax[0] and s.top_p. With MTP_TOPK:
 * its top RF_TOP_K_MAX candidate ids and logits into s.mtp_ids and s.mtp_vals.
 */
static void mtp_pass(struct rf_qwen4_forward *f, const int32_t *tokens, const float *embd_host,
                     uint32_t n, uint32_t pos, bool use_3d, float *h, enum mtp_pick pick)
{
    const struct rf_qwen4_layer *y = &f->m->layers[MTP];
    struct scratch *s = &f->s;
    const uint32_t model_pos = f->sq->pos;
    f->sq->pos = pos;
    f->n = n;
    f->post_inject = nullptr;
    const uint32_t rope_pos0 = f->sq->has_mrope ? f->sq->slot_mpos[pos].t : pos;
    prepare_pass_mpos(f, pos, n, use_3d, rope_pos0, false);
    mtp_input(f, tokens, embd_host, n, h);
    hc_mix(f, &y->hc_attn, MTP, 0, s->inject_attn);
    attention(f, MTP);
    hc_post(f, s->inject_attn, "hc_combine", MTP, 0);
    hc_mix(f, &y->hc_ffn, MTP, 1, s->inject_ffn);
    moe(f, MTP);
    hc_post(f, s->inject_ffn, "hc_combine", MTP, 1);
    flush_post(f);
    trace(f, "h_nextn", MTP, 0, s->res, WIDTH);
    if (pick != MTP_NO_PICK) {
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
        if (f->m->has_screen && !f->o.llama_rounding && f->o.trace == nullptr &&
            s->screen_scratch != nullptr) {
            const struct rf_lm_screen_args scr_args = {
                .type = f->m->output.type,
                .weights = f->m->output.data,
                .screen = &f->m->screen,
                .x = s->mixed,
                .tokens = 1,
                .margin = -6.0f,
                .softcap = 0.0f,
                .logits_stride = RF_QWEN4_VOCAB,
                .scratch = s->screen_scratch,
                .logits = s->out_logits,
            };
            LAUNCH(f, rf_lm_screen_head(&scr_args, f->stream));
        } else {
            product(f, &f->m->output, s->mixed, s->out_logits);
        }
        trace(f, "result_output", -1, 0, s->out_logits, RF_QWEN4_VOCAB);
        if (pick == MTP_TOPK) {
            LAUNCH(f, rf_top_k(s->out_logits, RF_QWEN4_VOCAB, 1, RF_QWEN4_VOCAB, RF_TOP_K_MAX,
                               s->mtp_top, s->mtp_ids, s->mtp_vals, f->stream));
        } else {
            LAUNCH(f, rf_top_prob(s->out_logits, RF_QWEN4_VOCAB, s->top_parts, s->argmax, s->top_p,
                                  f->stream));
        }
    }
    f->sq->pos = model_pos;
}

/* The drafter catches up with the model: the tokens it took since, each with the model's
 * residual at the position before; then the last of those residuals is row 0. */
static void catch_up(struct rf_qwen4_forward *f)
{
    const uint32_t total = f->sq->pos - f->sq->mpos;
    for (uint32_t done = 0; done < total && f->sq->ok;) {
        const uint32_t n = total - done < MTP_CHUNK ? total - done : MTP_CHUNK;
        mtp_pass(f, f->sq->tokens + f->sq->mpos + done, nullptr, n, f->sq->mpos + done,
                 f->sq->has_mrope, f->sq->h_rows + (size_t)done * WIDTH, MTP_NO_PICK);
        done += n;
    }
    LAUNCH(f, hipMemcpyAsync(f->sq->h_rows, f->sq->h_rows + (size_t)total * WIDTH,
                             WIDTH * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
    f->sq->mpos = f->sq->pos;
}

void rf_qwen4_mtp_catch_up(struct rf_qwen4_forward *f)
{
    if (!mtp_drafts(f) || !f->sq->ok) {
        return;
    }
    if (f->sq->mpos > f->sq->pos) {
        f->sq->mpos = f->sq->pos;
    }
    if (f->sq->mpos < f->sq->pos) {
        catch_up(f);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
}

/* Immediate MTP catch-up over a freshly prefilled image chunk of n rows starting at slot0. */
static void catch_up_embd(struct rf_qwen4_forward *f, const float *embd_host, uint32_t slot0,
                          uint32_t n)
{
    for (uint32_t done = 0; done < n && f->sq->ok;) {
        const uint32_t k = n - done < MTP_CHUNK ? n - done : MTP_CHUNK;
        mtp_pass(f, nullptr, embd_host + (size_t)done * HIDDEN, k, slot0 + done, true,
                 f->sq->h_rows + (size_t)done * WIDTH, MTP_NO_PICK);
        done += k;
    }
    LAUNCH(f, hipMemcpyAsync(f->sq->h_rows, f->sq->h_rows + (size_t)n * WIDTH,
                             WIDTH * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
    f->sq->mpos = slot0 + n;
}

static void run_layers(struct rf_qwen4_forward *f)
{
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    const bool dflash = dflash_drafts(f);
    for (int il = 0; il < RF_QWEN4_LAYERS && f->sq->ok; il++) {
        if (il == RF_QWEN4_PLE_LAYER) {
            ple(f, il);
        }
        hc_mix(f, &m->layers[il].hc_attn, il, 0, s->inject_attn);
        if (dflash) {
            rf_qwen4_dflash_feature(f, il);
        }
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
}

/* A pass of n tokens (at most `most`); output for each of them, or (last) the last only. */
static bool run(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n, uint32_t most,
                bool last, float *logits, int32_t *argmax)
{
    if (!f->sq->ok || n == 0 || n > most || n > f->o.max_context - f->sq->pos) {
        return false;
    }
    if (!rf_qwen4_ensure_kv(f, f->sq->pos + n)) {
        return false;
    }
    for (uint32_t t = 0; t < n; t++) {
        if (tokens[t] < 0 || tokens[t] >= RF_QWEN4_VOCAB) {
            return false;
        }
    }
    struct scratch *s = &f->s;
    /* the drafter catches up when it drafts, or when more than RF_QWEN4_CATCH_UP tokens would
     * wait for it: a stream of single tokens without drafts (sampling) pays for it once in a
     * few hundred tokens, as a pass of them, not once a token */
    const bool mtp = mtp_drafts(f);
    const bool dflash = dflash_drafts(f);
    if (mtp && f->sq->mpos < f->sq->pos && f->sq->pos - f->sq->mpos + n > RF_QWEN4_CATCH_UP) {
        catch_up(f);
    }
    memcpy(f->sq->tokens + f->sq->pos, tokens, n * sizeof *tokens);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t rp = f->sq->rope_pos + t;
        f->sq->slot_mpos[f->sq->pos + t] = (struct rf_qwen4_mpos){rp, rp, rp};
    }
    f->n = n;
    f->post_inject = nullptr;
    prepare_pass_mpos(f, f->sq->pos, n, false, f->sq->rope_pos, false);
    embed(f, tokens, n);
    run_layers(f);
    if (mtp) {
        keep_rows(f);
    }
    if (dflash) {
        rf_qwen4_dflash_inject(f);
    }
    if (last && n > 1) { /* the last token's residual, as a pass of one */
        flush_post(f);
        LAUNCH(f, hipMemcpyAsync(s->res, s->res + (size_t)(n - 1) * WIDTH, WIDTH * sizeof(float),
                                 hipMemcpyDeviceToDevice, f->stream));
        f->n = 1;
    }
    output(f, logits, argmax);
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->sq->ok) {
        f->sq->rewindable = n < f->slots;
        f->sq->last_pos = f->sq->pos;
        f->sq->last_rope_pos = f->sq->rope_pos;
        f->sq->last_slot = f->sq->slot;
        f->sq->last_n = n;
        f->sq->pos += n;
        f->sq->rope_pos += n;
        f->sq->slot = (f->sq->slot + n) % f->slots;
        /* a pass of more than may wait (a prompt's) is caught up with at once: it would be
         * before the next pass or draft anyway */
        if (mtp && f->sq->mpos < f->sq->pos && f->sq->pos - f->sq->mpos > RF_QWEN4_CATCH_UP) {
            catch_up(f);
            LAUNCH(f, hipStreamSynchronize(f->stream));
        }
    }
    return f->sq->ok;
}

static void run_embd_chunk(struct rf_qwen4_forward *f, const float *embd, uint32_t at, uint32_t k,
                           uint32_t grid_w, uint32_t p0, bool is_last, bool mtp, bool dflash,
                           float *logits, int32_t *argmax)
{
    const uint32_t slot0 = f->sq->pos;
    for (uint32_t i = 0; i < k; i++) {
        const uint32_t idx = at + i;
        f->sq->tokens[slot0 + i] = f->m->ple_image_token;
        f->sq->slot_mpos[slot0 + i] =
            (struct rf_qwen4_mpos){p0, p0 + idx / grid_w, p0 + idx % grid_w};
    }
    f->n = k;
    f->post_inject = nullptr;
    prepare_pass_mpos(f, slot0, k, true, p0, true);
    embed_rows(f, embd + (size_t)at * HIDDEN);
    run_layers(f);
    if (mtp) {
        keep_rows(f);
    }
    if (dflash) {
        rf_qwen4_dflash_inject(f);
    }
    if (is_last && (logits != nullptr || argmax != nullptr)) {
        if (k > 1) {
            flush_post(f);
            LAUNCH(f, hipMemcpyAsync(f->s.res, f->s.res + (size_t)(k - 1) * WIDTH,
                                     WIDTH * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
            f->n = 1;
        }
        output(f, logits, argmax);
    } else {
        flush_post(f);
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!f->sq->ok) {
        return;
    }
    f->sq->rewindable = false;
    f->sq->pos += k;
    f->sq->slot = (f->sq->slot + k) % f->slots;
    if (mtp) {
        catch_up_embd(f, embd + (size_t)at * HIDDEN, slot0, k);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
}

bool rf_qwen4_forward_embd(struct rf_qwen4_forward *f, const float *embd, uint32_t grid_w,
                           uint32_t grid_h, float *logits, int32_t *argmax)
{
    if (f == nullptr || embd == nullptr || !f->sq->ok || grid_w == 0 || grid_h == 0) {
        return false;
    }
    const uint64_t total64 = (uint64_t)grid_w * (uint64_t)grid_h;
    if (total64 > f->o.max_context - f->sq->pos) {
        return false;
    }
    const uint32_t total = (uint32_t)total64;
    if (!rf_qwen4_ensure_kv(f, f->sq->pos + total)) {
        return false;
    }
    const bool mtp = mtp_drafts(f);
    const bool dflash = dflash_drafts(f);
    if (mtp && f->sq->mpos < f->sq->pos) {
        catch_up(f);
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!f->sq->ok) {
            return false;
        }
    }

    const uint32_t p0 = f->sq->rope_pos;
    const uint32_t n_pos_adv = grid_w > grid_h ? grid_w : grid_h;
    f->sq->has_mrope = true;
    for (uint32_t at = 0; at < total && f->sq->ok;) {
        const uint32_t k = total - at < PREFILL ? total - at : PREFILL;
        run_embd_chunk(f, embd, at, k, grid_w, p0, at + k == total, mtp, dflash, logits, argmax);
        at += k;
    }
    if (f->sq->ok) {
        f->sq->rope_pos = p0 + n_pos_adv;
    }
    return f->sq->ok;
}

bool rf_qwen4_forward_rewind(struct rf_qwen4_forward *f, uint32_t keep)
{
    if (!f->sq->ok || !f->sq->rewindable || keep == 0 || keep > f->sq->last_n) {
        return false;
    }
    f->sq->pos = f->sq->last_pos + keep;
    f->sq->rope_pos = f->sq->last_rope_pos + keep;
    f->sq->slot = (f->sq->last_slot + keep) % f->slots;
    f->sq->last_n = keep; /* as if it had been a pass of those alone: no rewind takes more */
    return true;
}

bool rf_qwen4_forward_batch(struct rf_qwen4_forward *f, const int32_t *tokens, uint32_t n,
                            float *logits, int32_t *argmax)
{
    return run(f, tokens, n, BATCH, false, logits, argmax);
}

static void ple_step_batch(struct rf_qwen4_forward *f, int il,
                           const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                           uint32_t n_slots)
{
    flush_post(f);
    const struct rf_qwen4_model *m = f->m;
    const struct rf_qwen4_layer *y = &m->layers[il];
    struct scratch *s = &f->s;
    uint32_t *rows = f->rows;
    for (uint32_t b = 0; b < n_slots; b++) {
        const struct sequence *q = &f->seqs[slots[b].seq];
        for (uint32_t t = 0; t < slots[b].n; t++) {
            rf_qwen4_ple_rows(m, q->tokens, q->pos + t,
                              rows + (size_t)(offs[b] + t) * RF_QWEN4_PLE_HEADS);
        }
    }
    gather_ple(f, rows, s->ple_emb);
    product(f, &y->ple_key, s->ple_emb, s->ple_key);
    product(f, &y->ple_value, s->ple_emb, s->ple_value);
    grouped_norm(f, s->ple_key, y->ple_norm_key, s->key_n);
    grouped_norm(f, s->res, y->ple_norm_query, s->query_n);
    LAUNCH(f, rf_qwen4_ple_gate(s->key_n, s->query_n, s->ple_value, HIDDEN, HC, f->n, s->ple_gate,
                                s->ple_gated, f->stream));
    grouped_norm(f, s->ple_gated, y->ple_norm_conv, s->ple_normed);
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        const uint32_t off = offs[b];
        const struct rf_qwen4_ple_conv_args conv = {
            .x = s->ple_normed + (size_t)off * WIDTH,
            .weight = y->ple_conv,
            .history = ring(f, f->sq->ple_history, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY),
            .gated = s->ple_gated + (size_t)off * WIDTH,
            .channels = WIDTH,
            .tokens = slots[b].n,
            .round_inputs = f->o.llama_rounding,
            .conv = s->ple_conv + (size_t)off * WIDTH,
            .res = s->res + (size_t)off * WIDTH};
        LAUNCH(f, rf_qwen4_ple_conv(&conv, f->stream));
    }
    f->sq = &f->seqs[slots[0].seq];
}

static void deltanet_step_batch(struct rf_qwen4_forward *f, int il,
                                const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                                uint32_t n_slots)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    const uint32_t dim = RF_QWEN4_SSM_DIM;
    if (y->exl3_qkv.trellis != nullptr) {
        if (y->exl3_qkv.bits == y->exl3_z.bits && y->exl3_qkv.half_bit == y->exl3_z.half_bit &&
            y->exl3_qkv.cb == y->exl3_z.cb) {
            const size_t xh_step = (size_t)f->n * HIDDEN;
            uint16_t *xh0 = s->x16;
            uint16_t *xh1 = xh0 + xh_step;
            const struct rf_exl3_had_seg hsegs[2] = {
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_qkv.suh, .xh = xh0},
                {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_z.suh, .xh = xh1},
            };
            const struct rf_exl3_linear_seg lsegs[2] = {
                {.w = &y->exl3_qkv, .xh = xh0, .y = s->qkvz, .y_stride = SSM_QKVZ},
                {.w = &y->exl3_z, .xh = xh1, .y = s->qkvz + RF_QWEN4_SSM_QKV, .y_stride = SSM_QKVZ},
            };
            const bool inv = (f->o.drafter || f->o.rewind) && f->n <= BATCH;
            LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 2, HIDDEN, f->n, f->stream));
            LAUNCH(f, rf_exl3_linear_segments(lsegs, 2, f->n, inv, nullptr, f->stream));
        } else {
            exl3_linear_run(f, &y->exl3_qkv, s->mixed, s->qkvz, SSM_QKVZ);
            exl3_linear_run(f, &y->exl3_z, s->mixed, s->qkvz + RF_QWEN4_SSM_QKV, SSM_QKVZ);
        }
    } else {
        product(f, &y->qkv_gate, s->mixed, s->qkvz);
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        const uint32_t off = offs[b];
        LAUNCH(f,
               rf_qwen4_ssm_conv(s->qkvz + (size_t)off * SSM_QKVZ, SSM_QKVZ, y->ssm_conv,
                                 ring(f, f->sq->conv_history[il], CONV_STATE), RF_QWEN4_SSM_QKV,
                                 slots[b].n, s->conv + (size_t)off * RF_QWEN4_SSM_QKV, f->stream));
    }
    f->sq = &f->seqs[slots[0].seq];
    norm(f, (struct rf_qwen4_norm_args){.x = s->conv,
                                        .x_stride = dim,
                                        .x_token = RF_QWEN4_SSM_QKV,
                                        .y = s->q_l2,
                                        .y_stride = dim,
                                        .y_token = (size_t)2 * SSM_HALF,
                                        .rows = 2 * RF_QWEN4_SSM_K_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps / (float)dim,
                                        .post = 1.0f / sqrtf((float)dim)});
    product(f, &y->beta_alpha, s->mixed, s->ba);
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        const uint32_t off = offs[b];
        const struct rf_qwen4_delta_args delta = {
            .q = s->q_l2 + (size_t)off * 2 * SSM_HALF,
            .k = s->q_l2 + (size_t)off * 2 * SSM_HALF + SSM_HALF,
            .qk_token = (size_t)2 * SSM_HALF,
            .v = s->conv + (size_t)off * RF_QWEN4_SSM_QKV + (size_t)2 * SSM_HALF,
            .v_token = RF_QWEN4_SSM_QKV,
            .g = s->g,
            .beta = s->beta,
            .ba = s->ba + (size_t)off * 2 * RF_QWEN4_SSM_V_HEADS,
            .dt = y->ssm_dt,
            .a = y->ssm_a,
            .k_heads = RF_QWEN4_SSM_K_HEADS,
            .v_heads = RF_QWEN4_SSM_V_HEADS,
            .tokens = slots[b].n,
            .state = ring(f, f->sq->ssm_state[il], SSM_STATE),
            .out = s->delta + (size_t)off * RF_QWEN4_SSM_INNER,
            .k_head_grouped = f->m->is_exl3};
        LAUNCH(f, rf_qwen4_delta(&delta, f->stream));
    }
    f->sq = &f->seqs[slots[0].seq];
    norm(f, (struct rf_qwen4_norm_args){.x = s->delta,
                                        .x_stride = dim,
                                        .x_token = RF_QWEN4_SSM_INNER,
                                        .weight = y->ssm_norm,
                                        .y = s->gated,
                                        .y_stride = dim,
                                        .y_token = RF_QWEN4_SSM_INNER,
                                        .rows = RF_QWEN4_SSM_V_HEADS,
                                        .n = dim,
                                        .eps = f->m->rms_eps,
                                        .post = 1.0f,
                                        .gate = s->qkvz + RF_QWEN4_SSM_QKV,
                                        .gate_stride = dim,
                                        .gate_token = SSM_QKVZ});
    if (y->exl3_ssm_out.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_ssm_out, s->gated, s->block, 0);
    } else {
        product(f, &y->ssm_out, s->gated, s->block);
    }
}

static void attention_qkv_proj(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y)
{
    struct scratch *s = &f->s;
    if (y->exl3_q.trellis == nullptr) {
        product(f, &y->q, s->mixed, s->q_full);
        product(f, &y->k, s->mixed, s->k);
        product(f, &y->v, s->mixed, s->v);
        return;
    }
    if (y->exl3_q.bits == y->exl3_k.bits && y->exl3_q.bits == y->exl3_v.bits &&
        y->exl3_q.half_bit == y->exl3_k.half_bit && y->exl3_q.half_bit == y->exl3_v.half_bit &&
        y->exl3_q.cb == y->exl3_k.cb && y->exl3_q.cb == y->exl3_v.cb) {
        const size_t xh_step = (size_t)f->n * HIDDEN;
        uint16_t *xh0 = s->x16;
        uint16_t *xh1 = xh0 + xh_step;
        uint16_t *xh2 = xh1 + xh_step;
        const struct rf_exl3_had_seg hsegs[3] = {
            {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_q.suh, .xh = xh0},
            {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_k.suh, .xh = xh1},
            {.x_f32 = s->mixed, .x_stride = HIDDEN, .suh = y->exl3_v.suh, .xh = xh2},
        };
        const struct rf_exl3_linear_seg lsegs[3] = {
            {.w = &y->exl3_q, .xh = xh0, .y = s->q_full, .y_stride = 0},
            {.w = &y->exl3_k, .xh = xh1, .y = s->k, .y_stride = 0},
            {.w = &y->exl3_v, .xh = xh2, .y = s->v, .y_stride = 0},
        };
        const bool inv = (f->o.drafter || f->o.rewind) && f->n <= BATCH;
        LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 3, HIDDEN, f->n, f->stream));
        LAUNCH(f, rf_exl3_linear_segments(lsegs, 3, f->n, inv, nullptr, f->stream));
        return;
    }
    exl3_linear_run(f, &y->exl3_q, s->mixed, s->q_full, 0);
    exl3_linear_run(f, &y->exl3_k, s->mixed, s->k, 0);
    exl3_linear_run(f, &y->exl3_v, s->mixed, s->v, 0);
}

static void index_pool_slot(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y, int il,
                            uint32_t off, uint32_t nb)
{
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    if (q->pos < q->prefix_len || q->kv == nullptr) {
        f->sq->ok = false;
        return;
    }
    const uint32_t slot = q->pos - q->prefix_len;
    const uint32_t pfx_pools = q->prefix_len / RF_QWEN4_KPOOL;
    LAUNCH(f, rf_to_f16(s->idx_k + (size_t)off * IDX_DIM, IDX_DIM, nb, IDX_DIM,
                        q->kv->idx_raw[il] + (size_t)slot * IDX_DIM, IDX_DIM, f->stream));
    const uint32_t first = q->pos / RF_QWEN4_KPOOL;
    const uint32_t blocks = (q->pos + nb) / RF_QWEN4_KPOOL - first;
    if (blocks == 0) {
        return;
    }
    const uint32_t tail_first = first - pfx_pools;
    LAUNCH(f, rf_qwen4_pool_mean(q->kv->idx_raw[il], IDX_DIM, tail_first, blocks, s->pooled,
                                 f->stream));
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
    if (q->has_mrope) {
        struct rf_qwen4_mpos pool_host[BATCH / RF_QWEN4_KPOOL + 2];
        for (uint32_t pb = 0; pb < blocks; pb++) {
            pool_host[pb] = q->slot_mpos[(size_t)(first + pb) * RF_QWEN4_KPOOL];
        }
        LAUNCH(f, hipMemcpy(s->pool_mpos, pool_host, (size_t)blocks * sizeof *pool_host,
                            hipMemcpyHostToDevice));
        LAUNCH(f, rf_qwen4_mrope(s->pooled, 1, IDX_DIM, RF_QWEN4_ROPE_DIMS, s->pool_mpos,
                                 f->m->mrope_sections[1], f->m->mrope_sections[2], blocks,
                                 f->m->rope_base, f->stream));
    } else {
        LAUNCH(f, rf_qwen4_rope(s->pooled, 1, IDX_DIM, RF_QWEN4_ROPE_DIMS, first * RF_QWEN4_KPOOL,
                                RF_QWEN4_KPOOL, blocks, f->m->rope_base, f->stream));
    }
    if (qwen4_kv_q4(f)) {
        LAUNCH(f,
               rf_qwen4_quantize_i8(s->pooled, IDX_DIM, blocks,
                                    (int8_t *)q->kv->idx_pooled[il] + (size_t)tail_first * IDX_DIM,
                                    q->kv->idx_pooled_scale[il] + tail_first, f->stream));
    } else {
        LAUNCH(f, rf_to_f16(s->pooled, IDX_DIM, blocks, IDX_DIM,
                            (uint16_t *)q->kv->idx_pooled[il] + (size_t)tail_first * IDX_DIM,
                            IDX_DIM, f->stream));
    }
}

static void attend_qwen4_slot(struct rf_qwen4_forward *f, const struct rf_qwen4_layer *y, int il,
                              uint32_t off, uint32_t nb)
{
    struct scratch *s = &f->s;
    const struct sequence *q = f->sq;
    const uint32_t dim = RF_QWEN4_HEAD_DIM;
    index_pool_slot(f, y, il, off, nb);

    const uint32_t *visible = nullptr;
    if ((q->pos + nb) / RF_QWEN4_KPOOL > TOP_POOLS) {
        LAUNCH(f,
               rf_qwen4_rope(s->idx_q + (size_t)off * IDX_Q, RF_QWEN4_INDEXER_HEADS, IDX_DIM,
                             RF_QWEN4_ROPE_DIMS, q->rope_pos, 1, nb, f->m->rope_base, f->stream));
        struct rf_qwen4_index_args iargs = {.q = s->idx_q + (size_t)off * IDX_Q,
                                            .heads = RF_QWEN4_INDEXER_HEADS,
                                            .dim = IDX_DIM,
                                            .pos = q->pos,
                                            .tokens = nb,
                                            .weight = 1.0f / sqrtf((float)IDX_DIM),
                                            .score = s->idx_score,
                                            .score_stride = f->pools};
        fill_index_key_args(f, q, il, &iargs);
        LAUNCH(f, rf_qwen4_index_score(&iargs, f->stream));
        if (s->pick != nullptr && s->visible != nullptr) {
            LAUNCH(f, rf_qwen4_index_select(s->idx_score, q->pos, nb, TOP_POOLS, f->pools, s->pick,
                                            s->visible, VISIBLE, f->stream));
            visible = s->visible;
        }
    }

    const uint32_t slot = q->pos - q->prefix_len;
    struct rf_qwen4_attention_prep_args prep = {.q_full = s->q_full + (size_t)off * 2 * Q_WIDTH,
                                                .q_stride = (size_t)2 * dim,
                                                .q_token = (size_t)2 * Q_WIDTH,
                                                .q_norm = y->q_norm,
                                                .q = s->q + (size_t)off * Q_WIDTH,
                                                .k = s->k + (size_t)off * KV_WIDTH,
                                                .k_norm = y->k_norm,
                                                .v = s->v + (size_t)off * KV_WIDTH,
                                                .heads = RF_QWEN4_HEADS,
                                                .kv_heads = RF_QWEN4_KV_HEADS,
                                                .dim = dim,
                                                .rope_dims = RF_QWEN4_ROPE_DIMS,
                                                .pos = q->rope_pos,
                                                .mpos = nullptr,
                                                .mrope_sec_y = f->m->mrope_sections[1],
                                                .mrope_sec_x = f->m->mrope_sections[2],
                                                .tokens = nb,
                                                .eps = f->m->rms_eps,
                                                .rope_base = f->m->rope_base};
    if (qwen4_kv_q4(f)) {
        const size_t qoff = (size_t)slot * qwen4_kv_row_bytes(f);
        prep.k_cache_q4 = (uint8_t *)q->kv->k_cache[il] + qoff;
        prep.v_cache_q4 = (uint8_t *)q->kv->v_cache[il] + qoff;
    } else {
        const size_t row = (size_t)slot * KV_WIDTH;
        prep.k_cache = (uint16_t *)q->kv->k_cache[il] + row;
        prep.v_cache = (uint16_t *)q->kv->v_cache[il] + row;
    }
    LAUNCH(f, rf_qwen4_attention_prep(&prep, f->stream));

    struct rf_qwen4_attention_args aargs = {.q = s->q + (size_t)off * Q_WIDTH,
                                            .heads = RF_QWEN4_HEADS,
                                            .kv_heads = RF_QWEN4_KV_HEADS,
                                            .head_dim = dim,
                                            .n_kv = q->pos + 1,
                                            .tokens = nb,
                                            .scale = 1.0f / sqrtf((float)dim),
                                            .visible = visible,
                                            .visible_stride = VISIBLE,
                                            .partial = s->attn_spans,
                                            .out = s->attn + (size_t)off * Q_WIDTH,
                                            .gate = s->q_full + (size_t)off * 2 * Q_WIDTH + dim,
                                            .gate_stride = (size_t)2 * dim,
                                            .gate_token = (size_t)2 * Q_WIDTH};
    fill_attn_kv_args(f, q, il, &aargs);
    LAUNCH(f, rf_qwen4_attention(&aargs, f->stream));
}

static void attention_step_batch(struct rf_qwen4_forward *f, int il,
                                 const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                                 uint32_t n_slots)
{
    const struct rf_qwen4_layer *y = &f->m->layers[il];
    struct scratch *s = &f->s;
    bool any_selecting = false;
    for (uint32_t b = 0; b < n_slots; b++) {
        if ((f->seqs[slots[b].seq].pos + slots[b].n) / RF_QWEN4_KPOOL > TOP_POOLS) {
            any_selecting = true;
        }
    }
    if (y->exl3_index_qk.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_index_qk, s->mixed, s->idx_qk, 0);
        const size_t qk_pitch = (size_t)(IDX_Q + IDX_DIM) * sizeof(float);
        LAUNCH(f,
               hipMemcpy2DAsync(s->idx_k, IDX_DIM * sizeof(float), s->idx_qk + IDX_Q, qk_pitch,
                                IDX_DIM * sizeof(float), f->n, hipMemcpyDeviceToDevice, f->stream));
        if (any_selecting) {
            LAUNCH(f, hipMemcpy2DAsync(s->idx_q, IDX_Q * sizeof(float), s->idx_qk, qk_pitch,
                                       IDX_Q * sizeof(float), f->n, hipMemcpyDeviceToDevice,
                                       f->stream));
        }
    } else {
        product(f, &y->index_k, s->mixed, s->idx_k);
        if (any_selecting) {
            product(f, &y->index_q, s->mixed, s->idx_q);
        }
    }
    if (any_selecting) {
        head_norm(f, s->idx_q, y->index_q_norm, RF_QWEN4_INDEXER_HEADS, IDX_DIM, s->idx_q);
    }

    attention_qkv_proj(f, y);
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        attend_qwen4_slot(f, y, il, offs[b], slots[b].n);
    }
    f->sq = &f->seqs[slots[0].seq];
    if (y->exl3_o.trellis != nullptr) {
        exl3_linear_run(f, &y->exl3_o, s->attn, s->block, 0);
    } else {
        product(f, &y->o, s->attn, s->block);
    }
}

static bool validate_qwen4_step_batch(const struct rf_qwen4_forward *f,
                                      const struct rf_qwen4_batch_slot *slots, uint32_t n_slots,
                                      int32_t *all_tokens, uint32_t *offs, uint32_t *total_out,
                                      bool *any_logits, bool *any_argmax)
{
    uint32_t total = 0;
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].seq >= f->n_seqs || slots[b].tokens == nullptr || slots[b].n == 0 ||
            slots[b].n > BATCH - total) {
            return false;
        }
        for (uint32_t j = 0; j < b; j++) {
            if (slots[j].seq == slots[b].seq) {
                return false;
            }
        }
        const struct sequence *q = &f->seqs[slots[b].seq];
        if (!q->ok || slots[b].n > f->o.max_context - q->pos) {
            return false;
        }
        for (uint32_t i = 0; i < slots[b].n; i++) {
            if (slots[b].tokens[i] < 0 || slots[b].tokens[i] >= RF_QWEN4_VOCAB) {
                return false;
            }
            all_tokens[total + i] = slots[b].tokens[i];
        }
        offs[b] = total;
        total += slots[b].n;
        *any_logits = *any_logits || slots[b].logits != nullptr;
        *any_argmax = *any_argmax || slots[b].argmax != nullptr;
    }
    *total_out = total;
    return true;
}

static bool prepare_qwen4_step_batch(struct rf_qwen4_forward *f,
                                     const struct rf_qwen4_batch_slot *slots, uint32_t n_slots,
                                     bool mtp)
{
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        if (!rf_qwen4_ensure_kv(f, f->sq->pos + slots[b].n)) {
            return false;
        }
        if (mtp && f->sq->mpos < f->sq->pos &&
            f->sq->pos - f->sq->mpos + slots[b].n > RF_QWEN4_CATCH_UP) {
            catch_up(f);
            if (!f->sq->ok) {
                return false;
            }
        }
        memcpy(f->sq->tokens + f->sq->pos, slots[b].tokens, slots[b].n * sizeof(int32_t));
        for (uint32_t t = 0; t < slots[b].n; t++) {
            const uint32_t rp = f->sq->rope_pos + t;
            f->sq->slot_mpos[f->sq->pos + t] = (struct rf_qwen4_mpos){rp, rp, rp};
        }
    }
    return true;
}

static void output_qwen4_step_batch(struct rf_qwen4_forward *f,
                                    const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                                    uint32_t n_slots, uint32_t total, bool any_logits,
                                    bool any_argmax)
{
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    hc_mix(f, &m->hc_head, -1, 0, nullptr);
    if (!any_logits && !any_argmax) {
        return;
    }
    const bool screen_ok = m->has_screen && !f->o.llama_rounding && f->o.trace == nullptr &&
                           total <= BATCH && s->screen_scratch != nullptr;
    const bool use_screen =
        screen_ok && ((!any_logits && any_argmax) || (any_logits && isfinite(f->screen_margin)));
    const bool want_sparse = use_screen && any_logits && f->sparse_logits != nullptr;
    if (use_screen) {
        const struct rf_lm_screen_args args = {
            .type = m->output.type,
            .weights = m->output.data,
            .screen = &m->screen,
            .x = s->mixed,
            .tokens = total,
            .margin = !any_logits ? 0.0f : f->screen_margin,
            .softcap = 0.0f,
            .logits_stride = RF_QWEN4_VOCAB,
            .scratch = s->screen_scratch,
            .logits = s->out_logits,
        };
        LAUNCH(f, rf_lm_screen_head(&args, f->stream));
        if (want_sparse) {
            bool fell_back = true;
            LAUNCH(f, rf_lm_screen_read_sparse(s->screen_scratch, RF_QWEN4_VOCAB, total,
                                               f->sparse_logits, &fell_back, f->stream));
            (void)fell_back;
        }
    } else {
        clear_sparse_range(f, total);
        product(f, &m->output, s->mixed, s->out_logits);
    }
    if (any_argmax) {
        LAUNCH(f, rf_argmax_rows(s->out_logits, total, RF_QWEN4_VOCAB, RF_QWEN4_VOCAB, s->argmax,
                                 f->stream));
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].logits != nullptr &&
            !(want_sparse && range_has_sparse(f, offs[b], slots[b].n))) {
            LAUNCH(f,
                   hipMemcpyAsync(slots[b].logits, s->out_logits + (size_t)offs[b] * RF_QWEN4_VOCAB,
                                  (size_t)slots[b].n * RF_QWEN4_VOCAB * sizeof(float),
                                  hipMemcpyDeviceToHost, f->stream));
        }
        if (slots[b].argmax != nullptr) {
            LAUNCH(f, hipMemcpyAsync(slots[b].argmax, s->argmax + offs[b],
                                     (size_t)slots[b].n * sizeof(int32_t), hipMemcpyDeviceToHost,
                                     f->stream));
        }
    }
}

static void finish_qwen4_step_batch_drafter(struct rf_qwen4_forward *f,
                                            const struct rf_qwen4_batch_slot *slots,
                                            const uint32_t *offs, uint32_t n_slots, bool mtp,
                                            bool dflash)
{
    if (mtp) {
        flush_post(f);
        for (uint32_t b = 0; b < n_slots; b++) {
            struct sequence *q = &f->seqs[slots[b].seq];
            const size_t row = q->pos + 1 - q->mpos;
            if (row + slots[b].n > PREFILL + 1) {
                q->ok = false;
            } else {
                LAUNCH(f,
                       hipMemcpyAsync(q->h_rows + row * WIDTH, f->s.res + (size_t)offs[b] * WIDTH,
                                      (size_t)slots[b].n * WIDTH * sizeof(float),
                                      hipMemcpyDeviceToDevice, f->stream));
            }
        }
    }
    if (dflash) {
        rf_qwen4_dflash_inject_batch(f, slots, offs, n_slots);
    }
}

static void run_layers_qwen4_step_batch(struct rf_qwen4_forward *f,
                                        const struct rf_qwen4_batch_slot *slots,
                                        const uint32_t *offs, uint32_t n_slots, bool dflash)
{
    const struct rf_qwen4_model *m = f->m;
    struct scratch *s = &f->s;
    for (int il = 0; il < RF_QWEN4_LAYERS && f->sq->ok; il++) {
        if (il == RF_QWEN4_PLE_LAYER) {
            ple_step_batch(f, il, slots, offs, n_slots);
        }
        hc_mix(f, &m->layers[il].hc_attn, il, 0, s->inject_attn);
        if (dflash) {
            rf_qwen4_dflash_feature(f, il);
        }
        if (m->layers[il].attention) {
            attention_step_batch(f, il, slots, offs, n_slots);
        } else {
            deltanet_step_batch(f, il, slots, offs, n_slots);
        }
        hc_post(f, s->inject_attn, "hc_combine", il, 0);
        hc_mix(f, &m->layers[il].hc_ffn, il, 1, s->inject_ffn);
        moe(f, il);
        hc_post(f, s->inject_ffn, "l_last", il, 0);
    }
}

bool rf_qwen4_forward_step_batch(struct rf_qwen4_forward *f,
                                 const struct rf_qwen4_batch_slot *slots, uint32_t n_slots)
{
    if (f == nullptr || slots == nullptr || n_slots == 0 || n_slots > BATCH) {
        return false;
    }
    struct sequence *const prev_sq = f->sq;
    if (n_slots == 1) {
        if (slots[0].seq >= f->n_seqs) {
            return false;
        }
        f->sq = &f->seqs[slots[0].seq];
        const bool ok = rf_qwen4_forward_batch(f, slots[0].tokens, slots[0].n, slots[0].logits,
                                               slots[0].argmax);
        f->sq = prev_sq;
        return ok;
    }

    int32_t all_tokens[BATCH] = {0};
    uint32_t offs[BATCH];
    uint32_t total = 0;
    bool any_logits = false;
    bool any_argmax = false;
    const bool mtp = mtp_drafts(f);
    const bool dflash = dflash_drafts(f);
    if (!validate_qwen4_step_batch(f, slots, n_slots, all_tokens, offs, &total, &any_logits,
                                   &any_argmax) ||
        !prepare_qwen4_step_batch(f, slots, n_slots, mtp)) {
        f->sq = prev_sq;
        return false;
    }

    f->sq = &f->seqs[slots[0].seq];
    f->n = total;
    f->post_inject = nullptr;
    embed(f, all_tokens, total);
    run_layers_qwen4_step_batch(f, slots, offs, n_slots, dflash);
    finish_qwen4_step_batch_drafter(f, slots, offs, n_slots, mtp, dflash);
    output_qwen4_step_batch(f, slots, offs, n_slots, total, any_logits, any_argmax);

    LAUNCH(f, hipStreamSynchronize(f->stream));
    bool all_ok = true;
    for (uint32_t b = 0; b < n_slots; b++) {
        all_ok = all_ok && f->seqs[slots[b].seq].ok;
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        struct sequence *q = &f->seqs[slots[b].seq];
        if (all_ok) {
            q->rewindable = slots[b].n < f->slots;
            q->last_pos = q->pos;
            q->last_rope_pos = q->rope_pos;
            q->last_slot = q->slot;
            q->last_n = slots[b].n;
            q->pos += slots[b].n;
            q->rope_pos += slots[b].n;
            q->slot = (q->slot + slots[b].n) % f->slots;
        } else {
            q->ok = false;
        }
    }
    f->sq = prev_sq;
    return all_ok;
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

static bool draft_args_ok(const struct rf_qwen4_forward *f, int32_t next, uint32_t n, float p_min)
{
    return f->o.drafter && f->sq->ok && n > 0 && n <= RF_QWEN4_DRAFT_MAX && next >= 0 &&
           next < RF_QWEN4_VOCAB && (p_min >= 0.0f && p_min <= 1.0f) && f->sq->pos > 0;
}

static bool mtp_read_pick(struct rf_qwen4_forward *f, float p_min,
                          const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                          int32_t *pick_out, struct rf_draft_dist *dist_out)
{
    if (sp != nullptr && sp->temperature > 0.0f && uniform != nullptr) {
        int32_t ids[RF_TOP_K_MAX] = {0};
        float vals[RF_TOP_K_MAX] = {0};
        LAUNCH(f, hipMemcpyAsync(ids, f->s.mtp_ids, sizeof ids, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f,
               hipMemcpyAsync(vals, f->s.mtp_vals, sizeof vals, hipMemcpyDeviceToHost, f->stream));
        LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!f->sq->ok) {
            return false;
        }
        int32_t pick = -1;
        if (!rf_sample_topk_draft(ids, vals, RF_TOP_K_MAX, p_min, sp, uniform, rng_ctx, &pick,
                                  dist_out) ||
            pick < 0 || pick >= RF_QWEN4_VOCAB) {
            return false;
        }
        *pick_out = pick;
        return true;
    }
    int32_t pick = -1;
    float p = 0.0f;
    LAUNCH(f, hipMemcpyAsync(&pick, f->s.argmax, sizeof pick, hipMemcpyDeviceToHost, f->stream));
    LAUNCH(f, hipMemcpyAsync(&p, f->s.top_p, sizeof p, hipMemcpyDeviceToHost, f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!f->sq->ok || pick < 0 || p < p_min) {
        return false;
    }
    *pick_out = pick;
    if (dist_out != nullptr) {
        *dist_out = (struct rf_draft_dist){.ids = {pick}, .probs = {1.0f}, .count = 1};
    }
    return true;
}

static bool mtp_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n, float p_min,
                      const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                      int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    /* next and the drafts must fit in the caches, in the batch that checks them */
    const uint32_t room = f->sq->pos < f->o.max_context ? f->o.max_context - f->sq->pos - 1 : 0;
    const uint32_t most = n < room ? n : room;
    if (most > 0 && !rf_qwen4_ensure_kv(f, f->sq->pos + most)) {
        return false;
    }
    /* The drafter catches up first. A few tokens behind (a round's) go through its layer with
     * next, in the first draft's pass: one pass instead of two, each token with the bits it
     * gets alone. Traced, every pass is of the tokens llama.cpp's graph takes. (After a draft
     * mpos is pos + 1 until the model's next pass: nothing waits.) */
    const uint32_t behind = f->sq->mpos < f->sq->pos ? f->sq->pos - f->sq->mpos : 0;
    const bool together = behind > 0 && behind < BATCH && most > 0 && f->o.trace == nullptr;
    if (behind > 0 && !together) {
        catch_up(f);
    }
    f->sq->rewindable = false; /* the drafter is past the model's last pass */
    const enum mtp_pick mode =
        (sp != nullptr && sp->temperature > 0.0f && uniform != nullptr) ? MTP_TOPK : MTP_TOP1;
    int32_t token = next;
    for (uint32_t i = 0; i < most && f->sq->ok; i++) {
        const uint32_t rp = f->sq->rope_pos + i;
        f->sq->slot_mpos[f->sq->pos + i] = (struct rf_qwen4_mpos){rp, rp, rp};
        if (i == 0 && together) {
            static_assert(BATCH + 0 <= MTP_CHUNK + 0);
            int32_t tokens[BATCH];
            memcpy(tokens, f->sq->tokens + f->sq->mpos, behind * sizeof *tokens);
            tokens[behind] = next;
            mtp_pass(f, tokens, nullptr, behind + 1, f->sq->mpos, f->sq->has_mrope, f->sq->h_rows,
                     mode);
            /* as catch_up leaves the rows: the model's last residual is row 0, for a draft or
             * a snapshot before the model's next pass */
            LAUNCH(f, hipMemcpyAsync(f->sq->h_rows, f->sq->h_rows + (size_t)behind * WIDTH,
                                     WIDTH * sizeof(float), hipMemcpyDeviceToDevice, f->stream));
        } else {
            mtp_pass(f, &token, nullptr, 1, f->sq->pos + i, false,
                     i == 0 ? f->sq->h_rows : f->h_draft, mode);
        }
        int32_t pick = -1;
        if (!mtp_read_pick(f, p_min, sp, uniform, rng_ctx, &pick,
                           dists != nullptr ? &dists[i] : nullptr)) {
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
    return f->sq->ok;
}

bool rf_qwen4_forward_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n, float p_min,
                            int32_t *drafts, uint32_t *made)
{
    if (drafts == nullptr || made == nullptr) {
        return false;
    }
    *made = 0;
    if (!draft_args_ok(f, next, n, p_min)) {
        return false;
    }
    if (dflash_drafts(f)) {
        return rf_qwen4_dflash_draft(f, next, n, p_min, nullptr, nullptr, nullptr, drafts, nullptr,
                                     made);
    }
    return mtp_draft(f, next, n, p_min, nullptr, nullptr, nullptr, drafts, nullptr, made);
}

bool rf_qwen4_forward_draft_sample(struct rf_qwen4_forward *f, int32_t next, uint32_t n,
                                   float p_min, const struct rf_sample_params *sp,
                                   rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                   struct rf_draft_dist *dists, uint32_t *made)
{
    if (drafts == nullptr || made == nullptr || sp == nullptr || uniform == nullptr ||
        dists == nullptr || !draft_args_ok(f, next, n, p_min)) {
        return false;
    }
    *made = 0;
    if (dflash_drafts(f)) {
        return rf_qwen4_dflash_draft(f, next, n, p_min, sp, uniform, rng_ctx, drafts, dists, made);
    }
    return mtp_draft(f, next, n, p_min, sp, uniform, rng_ctx, drafts, dists, made);
}

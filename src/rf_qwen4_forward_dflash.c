/*
 * The DFlash2 drafter's passes (rf_qwen4_dflash.h, notes/2026-12-10-dflash2.md), following
 * llama.cpp master's graphs (src/models/dflash.cpp and dflash2.cpp): what a pass of the model
 * leaves in the drafter's caches, and the block that drafts. Traced under llama.cpp's names
 * with "dflash_" before them, the drafter's layer as the layer.
 */
#include "rf_qwen4_forward.h"
#include "rf_qwen4_forward_internal.h"

#include "rf_dflash_ops.h"
#include "rf_dflash_walk.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash.h"
#include "rf_qwen4_ops.h"
#include "rf_sample.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

enum {
    TARGETS = RF_QWEN4_DFLASH_TARGETS,
    FEATURES = RF_QWEN4_DFLASH_FEATURES,
    D_LAYERS = RF_QWEN4_DFLASH_LAYERS,
    D_HEADS = RF_QWEN4_DFLASH_HEADS,
    D_KV_HEADS = RF_QWEN4_DFLASH_KV_HEADS,
    D_DIM = RF_QWEN4_DFLASH_HEAD_DIM,
    D_Q = RF_QWEN4_DFLASH_Q,
    D_KV = RF_QWEN4_DFLASH_KV,
    D_FF = RF_QWEN4_DFLASH_FF,
    BLOCK = RF_QWEN4_DFLASH_BLOCK,
    WINDOW = RF_QWEN4_DFLASH_WINDOW,
    COEF = RF_QWEN4_DFLASH_COEF,
    SEL_RANK = RF_QWEN4_DFLASH_RANK,
    TOP_K = RF_QWEN4_DFLASH_TOP_K,
};

static_assert(BLOCK + 0 <= RF_QWEN4_TOKENS_MAX + 0 && BLOCK - 1 == RF_QWEN4_DRAFT_MAX + 0);
static_assert(TOP_K + 0 <= RF_TOP_K_MAX + 0 && RF_QWEN4_VOCAB + 0 <= RF_TOP_K_MAX_N + 0);
static_assert(D_Q + 0 == HIDDEN + 0);

static void product(struct rf_qwen4_forward *f, const struct rf_weight *w, const float *x, float *y)
{
    rf_qwen4_forward_product(f, w, x, y);
}

/* One token's values under the drafter's name; the pass's f->n tokens' are traced. */
static void trace(struct rf_qwen4_forward *f, const char *name, int layer, void *data, size_t count)
{
    rf_qwen4_forward_trace(f, name, layer, 0, data, count);
}

/* RMS norm of `rows` rows of dim a token, contiguous, each by weight. */
static void norm(struct rf_qwen4_forward *f, const float *x, const float *weight, uint32_t rows,
                 uint32_t dim, float *y)
{
    const size_t token = (size_t)rows * dim;
    const struct rf_qwen4_norm_args a = {.x = x,
                                         .x_stride = dim,
                                         .x_token = token,
                                         .weight = weight,
                                         .y = y,
                                         .y_stride = dim,
                                         .y_token = token,
                                         .rows = rows,
                                         .tokens = f->n,
                                         .n = dim,
                                         .eps = f->m->dflash->rms_eps,
                                         .post = 1.0f};
    LAUNCH(f, rf_qwen4_norm(&a, f->stream));
}

/* ------------------------------------------------------------------- what a pass leaves */

void rf_qwen4_dflash_feature(struct rf_qwen4_forward *f, int il)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    const size_t row = HIDDEN * sizeof(float);
    for (uint32_t k = 0; k < TARGETS; k++) {
        if (d->targets[k] == (uint32_t)il) {
            LAUNCH(f, hipMemcpy2DAsync(f->s.df.features + (size_t)k * HIDDEN, TARGETS * row,
                                       f->s.mixed, row, row, f->n, hipMemcpyDeviceToDevice,
                                       f->stream));
        }
    }
}

/* The keys and values of f->n tokens at KV slots from slot_pos (with RoPE positions from
 * rope_pos, step rope_step), of their projected features g (llama.cpp's build_inject): each
 * layer's own, into its caches. */
static void inject(struct rf_qwen4_forward *f, uint32_t slot_pos, uint32_t rope_pos,
                   uint32_t rope_step)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    struct dflash_scratch *s = &f->s.df;
    const size_t row = (size_t)slot_pos * D_KV;
    for (int il = 0; il < D_LAYERS; il++) {
        const struct rf_qwen4_dflash_layer *y = &d->layers[il];
        product(f, &y->k, s->g, s->k);
        product(f, &y->v, s->g, s->v);
        norm(f, s->k, y->k_norm, D_KV_HEADS, D_DIM, s->k);
        LAUNCH(f, rf_qwen4_rope(s->k, D_KV_HEADS, D_DIM, D_DIM, rope_pos, rope_step, f->n,
                                d->rope_base, f->stream));
        trace(f, "dflash_Kcur_injected", il, s->k, D_KV);
        trace(f, "dflash_Vcur_injected", il, s->v, D_KV);
        LAUNCH(f, rf_to_f16(s->k, D_KV, f->n, D_KV, f->sq->df_k[il] + row, D_KV, f->stream));
        LAUNCH(f, rf_to_f16(s->v, D_KV, f->n, D_KV, f->sq->df_v[il] + row, D_KV, f->stream));
    }
}

void rf_qwen4_dflash_inject(struct rf_qwen4_forward *f)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    struct dflash_scratch *s = &f->s.df;
    const uint32_t n = f->n;
    const bool const_t = f->pass_mpos_const_t;
    trace(f, "dflash_features", -1, s->features, FEATURES);
    for (uint32_t t0 = 0; t0 < n && f->sq->ok; t0 += DFLASH_CHUNK) {
        f->n = n - t0 < DFLASH_CHUNK ? n - t0 : DFLASH_CHUNK;
        product(f, &d->fc, s->features + (size_t)t0 * FEATURES, s->g);
        norm(f, s->g, d->enc_norm, 1, HIDDEN, s->g);
        trace(f, "dflash_inp_g_embeddings", -1, s->g, HIDDEN);
        const uint32_t rope0 =
            f->sq->has_mrope ? f->sq->slot_mpos[f->sq->pos + t0].t : f->sq->pos + t0;
        inject(f, f->sq->pos + t0, rope0, const_t ? 0 : 1);
    }
    f->n = n;
}

void rf_qwen4_dflash_inject_batch(struct rf_qwen4_forward *f,
                                  const struct rf_qwen4_batch_slot *slots, const uint32_t *offs,
                                  uint32_t n_slots)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    struct dflash_scratch *s = &f->s.df;
    struct sequence *const saved_sq = f->sq;
    const uint32_t total = f->n;
    f->sq = &f->seqs[slots[0].seq];
    product(f, &d->fc, s->features, s->g);
    norm(f, s->g, d->enc_norm, 1, HIDDEN, s->g);
    for (int il = 0; il < D_LAYERS; il++) {
        const struct rf_qwen4_dflash_layer *y = &d->layers[il];
        f->sq = &f->seqs[slots[0].seq];
        f->n = total;
        product(f, &y->k, s->g, s->k);
        product(f, &y->v, s->g, s->v);
        norm(f, s->k, y->k_norm, D_KV_HEADS, D_DIM, s->k);
        for (uint32_t b = 0; b < n_slots; b++) {
            f->sq = &f->seqs[slots[b].seq];
            const uint32_t off = offs[b];
            const uint32_t nb = slots[b].n;
            const uint32_t rope0 = f->sq->has_mrope ? f->sq->slot_mpos[f->sq->pos].t : f->sq->pos;
            const size_t row = (size_t)f->sq->pos * D_KV;
            LAUNCH(f, rf_qwen4_rope(s->k + (size_t)off * D_KV, D_KV_HEADS, D_DIM, D_DIM, rope0, 1,
                                    nb, d->rope_base, f->stream));
            LAUNCH(f, rf_to_f16(s->k + (size_t)off * D_KV, D_KV, nb, D_KV, f->sq->df_k[il] + row,
                                D_KV, f->stream));
            LAUNCH(f, rf_to_f16(s->v + (size_t)off * D_KV, D_KV, nb, D_KV, f->sq->df_v[il] + row,
                                D_KV, f->stream));
        }
    }
    f->n = total;
    f->sq = saved_sq;
}

/* ------------------------------------------------------------------- the block */

static void conv(struct rf_qwen4_forward *f, const float *x, const float *base, uint32_t side,
                 float *out)
{
    const struct rf_dflash_conv_args a = {.x = x,
                                          .coef = f->s.df.coef,
                                          .base = base,
                                          .out = out,
                                          .channels = HIDDEN,
                                          .group = RF_QWEN4_DFLASH_GROUP,
                                          .tokens = f->n,
                                          .side = side};
    LAUNCH(f, rf_dflash_conv(&a, f->stream));
}

/* A layer's attention of the block at positions from pos, s->conv to s->out: the block's own
 * keys and values go to the caches after the model's, and each query sees up to its own. */
static void block_attention(struct rf_qwen4_forward *f, int il, uint32_t pos,
                            const uint32_t *visible)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    const struct rf_qwen4_dflash_layer *y = &d->layers[il];
    struct dflash_scratch *s = &f->s.df;
    product(f, &y->q, s->conv, s->q_full);
    product(f, &y->k, s->conv, s->k);
    product(f, &y->v, s->conv, s->v);
    const size_t row = (size_t)pos * D_KV;
    const struct rf_qwen4_attention_prep_args prep = {.q_full = s->q_full,
                                                      .q_stride = D_DIM,
                                                      .q_token = D_Q,
                                                      .q_norm = y->q_norm,
                                                      .q = s->q,
                                                      .k = s->k,
                                                      .k_norm = y->k_norm,
                                                      .v = s->v,
                                                      .k_cache = f->sq->df_k[il] + row,
                                                      .v_cache = f->sq->df_v[il] + row,
                                                      .heads = D_HEADS,
                                                      .kv_heads = D_KV_HEADS,
                                                      .dim = D_DIM,
                                                      .rope_dims = D_DIM,
                                                      .pos = f->sq->rope_pos,
                                                      .tokens = f->n,
                                                      .eps = d->rms_eps,
                                                      .rope_base = d->rope_base};
    LAUNCH(f, rf_qwen4_attention_prep(&prep, f->stream));
    trace(f, "dflash_Qcur", il, s->q, D_Q);
    trace(f, "dflash_Kcur", il, s->k, D_KV);
    trace(f, "dflash_Vcur", il, s->v, D_KV);
    const struct rf_qwen4_attention_args args = {.q = s->q,
                                                 .k_cache = f->sq->df_k[il],
                                                 .v_cache = f->sq->df_v[il],
                                                 .heads = D_HEADS,
                                                 .kv_heads = D_KV_HEADS,
                                                 .head_dim = D_DIM,
                                                 .n_kv = pos + 1,
                                                 .tokens = f->n,
                                                 .scale = 1.0f / sqrtf((float)D_DIM),
                                                 .visible = visible,
                                                 .visible_stride = DFLASH_VISIBLE,
                                                 .partial = s->spans,
                                                 .out = s->attn};
    LAUNCH(f, rf_qwen4_attention(&args, f->stream));
    trace(f, "dflash_kqv_out", il, s->attn, D_Q);
    product(f, &y->o, s->attn, s->out);
}

/* A layer of the block (llama.cpp's build_layers), s->x to s->x. */
static void block_layer(struct rf_qwen4_forward *f, int il, uint32_t pos, const uint32_t *visible)
{
    const struct rf_qwen4_dflash_layer *y = &f->m->dflash->layers[il];
    struct dflash_scratch *s = &f->s.df;
    const uint32_t width = f->n * HIDDEN;
    norm(f, s->x, y->attn_norm, 1, HIDDEN, s->xn);
    trace(f, "dflash_noise_norm", il, s->xn, HIDDEN);
    product(f, &y->attn_conv, s->xn, s->coef);
    conv(f, s->xn, y->attn_conv_base, 0, s->conv);
    trace(f, "dflash_attn_conv_in", il, s->conv, HIDDEN);
    block_attention(f, il, pos, visible);
    conv(f, s->out, y->attn_conv_base, 1, s->conv);
    trace(f, "dflash_attn_conv_out", il, s->conv, HIDDEN);
    LAUNCH(f, rf_add(s->conv, s->x, width, s->ffn_inp, f->stream));
    trace(f, "dflash_ffn_inp", il, s->ffn_inp, HIDDEN);

    norm(f, s->ffn_inp, y->ffn_norm, 1, HIDDEN, s->xn);
    trace(f, "dflash_ffn_norm", il, s->xn, HIDDEN);
    product(f, &y->ffn_conv, s->xn, s->coef);
    conv(f, s->xn, y->ffn_conv_base, 0, s->conv);
    trace(f, "dflash_ffn_conv_in", il, s->conv, HIDDEN);
    product(f, &y->gate, s->conv, s->gate);
    product(f, &y->up, s->conv, s->up);
    LAUNCH(f, rf_silu_mul(s->gate, s->up, f->n * D_FF, s->act, f->stream));
    product(f, &y->down, s->act, s->out);
    trace(f, "dflash_ffn_out", il, s->out, HIDDEN);
    conv(f, s->out, y->ffn_conv_base, 1, s->conv);
    trace(f, "dflash_ffn_conv_out", il, s->conv, HIDDEN);
    LAUNCH(f, rf_add(s->conv, s->ffn_inp, width, s->x, f->stream));
    trace(f, "dflash_l_out", il, s->x, HIDDEN);
}

/*
 * The block of next and rows - 1 mask tokens at the model's position on: for each position
 * after the first, its TOP_K candidates and their logits (s->ids, s->unary) and the selector's
 * gate (s->sel_gate). The attention is causal and the convolutions look back, so a block of
 * fewer rows gives its rows what a whole block gives them.
 */
static void block(struct rf_qwen4_forward *f, int32_t next, uint32_t rows)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    struct dflash_scratch *s = &f->s.df;
    const uint32_t pos = f->sq->pos;
    int32_t tokens[BLOCK];
    tokens[0] = next;
    for (uint32_t i = 1; i < rows; i++) {
        tokens[i] = d->mask_token;
    }
    f->n = rows;
    rf_qwen4_forward_embeddings(f, tokens, s->x);
    trace(f, "dflash_inp_noise_embd", -1, s->x, HIDDEN);
    const uint32_t *visible = nullptr;
    if (pos + rows > WINDOW) { /* the last query's window does not reach position 0 */
        LAUNCH(f,
               rf_qwen4_window_visible(pos, WINDOW, rows, s->visible, DFLASH_VISIBLE, f->stream));
        visible = s->visible;
    }
    for (int il = 0; il < D_LAYERS && f->sq->ok; il++) {
        block_layer(f, il, pos, visible);
    }
    norm(f, s->x, d->out_norm, 1, HIDDEN, s->xn);
    trace(f, "dflash_result_norm", -1, s->xn, HIDDEN);
    /* the first row's logits are of next's own position, which the model has decided */
    f->n = rows - 1;
    if (f->m->has_screen && !f->o.llama_rounding && f->o.trace == nullptr && f->n <= BATCH &&
        f->s.screen_scratch != nullptr) {
        const struct rf_lm_screen_args scr_args = {
            .type = f->m->output.type,
            .weights = f->m->output.data,
            .screen = &f->m->screen,
            .x = s->xn + HIDDEN,
            .tokens = f->n,
            .margin = -6.0f,
            .softcap = 0.0f,
            .logits_stride = RF_QWEN4_VOCAB,
            .scratch = f->s.screen_scratch,
            .logits = f->s.out_logits,
        };
        LAUNCH(f, rf_lm_screen_head(&scr_args, f->stream));
    } else {
        product(f, &f->m->output, s->xn + HIDDEN, f->s.out_logits);
    }
    trace(f, "dflash_result_output", -1, f->s.out_logits, RF_QWEN4_VOCAB);
    LAUNCH(f, rf_top_k(f->s.out_logits, RF_QWEN4_VOCAB, f->n, RF_QWEN4_VOCAB, TOP_K, s->top, s->ids,
                       s->unary, f->stream));
    product(f, &d->sel_hidden, s->xn + HIDDEN, s->sel_gate);
    trace(f, "dflash_selector_gate", -1, s->sel_gate, SEL_RANK);
}

bool rf_qwen4_dflash_draft(struct rf_qwen4_forward *f, int32_t next, uint32_t n, float p_min,
                           const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                           int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    const struct rf_qwen4_dflash *d = f->m->dflash;
    struct dflash_scratch *s = &f->s.df;
    /* next and the drafts must fit in the context, in the batch that checks them */
    const uint32_t room = f->sq->pos < f->o.max_context ? f->o.max_context - f->sq->pos - 1 : 0;
    const uint32_t most = n < room ? n : room;
    if (most == 0) {
        return true;
    }
    f->sq->rewindable = false; /* the caches hold the block past the model's last pass */
    block(f, next, most + 1);
    int32_t ids[(BLOCK - 1) * TOP_K];
    float unary[(BLOCK - 1) * TOP_K];
    float gate[(BLOCK - 1) * SEL_RANK];
    const hipMemcpyKind kind = hipMemcpyDeviceToHost;
    LAUNCH(f, hipMemcpyAsync(ids, s->ids, (size_t)most * TOP_K * sizeof *ids, kind, f->stream));
    LAUNCH(f,
           hipMemcpyAsync(unary, s->unary, (size_t)most * TOP_K * sizeof *unary, kind, f->stream));
    LAUNCH(f, hipMemcpyAsync(gate, s->sel_gate, (size_t)most * SEL_RANK * sizeof *gate, kind,
                             f->stream));
    LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!f->sq->ok) {
        return false;
    }
    const struct rf_dflash_tables tables = {.prev = d->sel_prev,
                                            .next = d->sel_next,
                                            .type = d->sel_type,
                                            .rank = SEL_RANK,
                                            .top_k = TOP_K,
                                            .vocab = RF_QWEN4_VOCAB};
    *made = sp != nullptr
                ? rf_dflash_walk_sample(&tables, next, ids, unary, gate, most, p_min, sp, uniform,
                                        rng_ctx, drafts, dists)
                : rf_dflash_walk(&tables, next, ids, unary, gate, most, p_min, drafts, nullptr);
    return true;
}

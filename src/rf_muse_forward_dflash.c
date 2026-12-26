/*
 * Muse Glimmer 1.5 DFlash-2 drafter forward pass (rf_muse_dflash.h, llama.cpp dflash2.cpp):
 * - Captures trunk `inpL` at target layers [2, 14, 26, 38, 50].
 * - Projects target features via `fc` + `enc.output_norm`, then injects per-layer K/V with
 *   NeoX RoPE into 5 fixed SWA KV rings (ring_cap = 2064).
 * - Runs the 5-layer non-causal block-diffusion drafter on a 16-token block [anchor, 15 masks],
 *   projects the 15 draft positions through the shared `output.weight` (using the pruned 40K
 *   active vocabulary head in production mode or full 202K in reference/trace mode), extracts
 *   top-16 candidates per position + rank-256 selector gates, and walks the selector on the host
 *   (rf_dflash_walk).
 */
#include "rf_muse_forward.h"
#include "rf_muse_forward_internal.h"

#include "rf_dense_ops.h"
#include "rf_dflash_ops.h"
#include "rf_dflash_walk.h"
#include "rf_exl3_ops.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_muse.h"
#include "rf_muse_dflash.h"
#include "rf_muse_ops.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

enum {
    DF_TARGETS = RF_MUSE_DFLASH_TARGETS,
    DF_FEATURES = RF_MUSE_DFLASH_FEATURES,
    DF_LAYERS = RF_MUSE_DFLASH_LAYERS,
    DF_Q = RF_MUSE_DFLASH_Q,
    DF_KV = RF_MUSE_DFLASH_KV,
    DF_FF = RF_MUSE_DFLASH_FF,
    DF_BLOCK = RF_MUSE_DFLASH_BLOCK,
    DF_WINDOW = RF_MUSE_DFLASH_WINDOW,
    DF_COEF = RF_MUSE_DFLASH_COEF,
    DF_RANK = RF_MUSE_DFLASH_RANK,
    DF_TOP_K = RF_MUSE_DFLASH_TOP_K,
};

static_assert(DF_BLOCK - 1 == RF_MUSE_DRAFT_MAX);
static_assert(DF_TOP_K + 0 <= RF_TOP_K_MAX + 0 && RF_MUSE_VOCAB + 0 <= RF_TOP_K_MAX_N + 0);

static void df_trace(struct rf_muse_forward *f, const char *name, int layer, void *data,
                     size_t count)
{
    rf_muse_forward_trace(f, name, layer, 0, data, count);
}

/* Linear projection helper for DFlash layers (always converts f32->f16 into df.x16 when using
 * WMMA so it never collides with trunk scratch buffers). */
static void df_linear(struct rf_muse_forward *f, const struct rf_muse_weight *w, const float *x,
                      const uint16_t *x16, uint32_t n, float *y, const uint32_t *row_ids,
                      uint32_t rows_override)
{
    const uint32_t rows = rows_override > 0 ? rows_override : w->w.rows;
    const uint32_t k = w->w.k;
    if (muse_use_ref(f)) {
        rf_muse_forward_linear(f, w, x, nullptr, n, y, row_ids, rows);
        return;
    }
    const uint16_t *in16 = x16;
    if (in16 == nullptr) {
        MUSE_LAUNCH(f, rf_to_f16(x, k, n, k, f->s.df.x16, k, f->stream));
        in16 = f->s.df.x16;
    }
    rf_muse_forward_linear(f, w, nullptr, in16, n, y, row_ids, rows);
}

void rf_muse_dflash_capture(struct rf_muse_forward *f, int il, float *dst_features)
{
    const struct rf_muse_dflash *d = f->m->dflash;
    const size_t row = (size_t)MUSE_HIDDEN * sizeof(float);
    for (uint32_t k = 0; k < DF_TARGETS; k++) {
        if (d->targets[k] == (uint32_t)il) {
            MUSE_LAUNCH(f, hipMemcpy2DAsync(dst_features + (size_t)k * MUSE_HIDDEN,
                                            DF_TARGETS * row, f->s.resid, row, row, f->n,
                                            hipMemcpyDeviceToDevice, f->stream));
        }
    }
}

void rf_muse_dflash_inject_buf(struct rf_muse_forward *f, float *features, uint32_t pos0,
                               uint32_t n)
{
    const struct rf_muse_dflash *d = f->m->dflash;
    struct muse_dflash_scratch *s = &f->s.df;
    const struct muse_sequence *q = f->sq;
    const uint32_t saved_n = f->n;
    f->n = n;
    df_trace(f, "dflash_features", -1, features, DF_FEATURES);

    for (uint32_t t0 = 0; t0 < n && q->ok; t0 += MUSE_DFLASH_CHUNK) {
        const uint32_t tn = n - t0 < MUSE_DFLASH_CHUNK ? n - t0 : MUSE_DFLASH_CHUNK;
        f->n = tn;
        df_linear(f, &d->fc, features + (size_t)t0 * DF_FEATURES, nullptr, tn, s->g, nullptr, 0);
        MUSE_LAUNCH(f,
                    rf_rms_norm(s->g, d->enc_norm, tn, MUSE_HIDDEN, d->rms_eps, s->g, f->stream));
        df_trace(f, "dflash_inp_g_embeddings", -1, s->g, MUSE_HIDDEN);

        const uint16_t *g16 = nullptr;
        if (!muse_use_ref(f)) {
            MUSE_LAUNCH(
                f, rf_to_f16(s->g, MUSE_HIDDEN, tn, MUSE_HIDDEN, s->x16, MUSE_HIDDEN, f->stream));
            g16 = s->x16;
        }
        for (uint32_t il = 0; il < DF_LAYERS && q->ok; il++) {
            const struct rf_muse_dflash_layer *ly = &d->layers[il];
            if (!muse_use_ref(f) && ly->k.w.type == ly->v.w.type &&
                (tn <= MUSE_BATCH || ly->k.w.type == RF_NVFP4)) {
                const struct rf_dense_segment segs[2] = {
                    {.weights = ly->k.w.data,
                     .y = s->k,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->k.scale},
                    {.weights = ly->v.w.data,
                     .y = s->v,
                     .y_stride = DF_KV,
                     .rows = DF_KV,
                     .scale = ly->v.scale},
                };
                if (tn <= MUSE_BATCH) {
                    MUSE_LAUNCH(f, rf_gemm_wmma16_segments(ly->k.w.type, segs, 2, MUSE_HIDDEN, g16,
                                                           MUSE_HIDDEN, tn, f->stream));
                } else {
                    MUSE_LAUNCH(f, rf_gemm_nvfp4_segments(segs, 2, MUSE_HIDDEN, g16, MUSE_HIDDEN,
                                                          tn, f->stream));
                }
            } else {
                df_linear(f, &ly->k, s->g, g16, tn, s->k, nullptr, 0);
                df_linear(f, &ly->v, s->g, g16, tn, s->v, nullptr, 0);
            }
            const struct rf_muse_dflash_rope_args ra = {
                .k = s->k,
                .v = s->v,
                .k_norm = ly->k_norm,
                .k_out = f->o.trace != nullptr ? s->k : nullptr,
                .k_cache = q->df_k[il],
                .v_cache = q->df_v[il],
                .tokens = tn,
                .pos0 = pos0 + t0,
                .ring_cap = MUSE_DFLASH_RING,
                .eps = d->rms_eps,
                .rope_theta = d->rope_base,
            };
            MUSE_LAUNCH(f, rf_muse_dflash_qk_rope_kv(&ra, f->stream));
            df_trace(f, "dflash_Kcur_injected", (int)il, s->k, DF_KV);
            df_trace(f, "dflash_Vcur_injected", (int)il, s->v, DF_KV);
        }
    }
    f->n = saved_n;
}

void rf_muse_dflash_flush(struct rf_muse_forward *f)
{
    struct muse_sequence *q = f->sq;
    if (!muse_dflash_active(f) || q->df_injected >= q->pos) {
        return;
    }
    const uint32_t pending = q->pos - q->df_injected;
    if (pending > MUSE_BATCH) {
        q->ok = false;
        return;
    }
    rf_muse_dflash_inject_buf(f, q->df_pending, q->df_injected, pending);
    if (q->ok) {
        q->df_injected = q->pos;
    }
}

static void df_conv(struct rf_muse_forward *f, const float *x, const float *base, uint32_t side,
                    uint32_t rows, float *out)
{
    const struct rf_dflash_conv_args a = {
        .x = x,
        .coef = f->s.df.coef,
        .base = base,
        .out = out,
        .channels = MUSE_HIDDEN,
        .group = RF_MUSE_DFLASH_GROUP,
        .tokens = rows,
        .side = side,
    };
    MUSE_LAUNCH(f, rf_dflash_conv(&a, f->stream));
}

static void df_block_layer(struct rf_muse_forward *f, uint32_t il, uint32_t pos0, uint32_t rows)
{
    const struct rf_muse_dflash *d = f->m->dflash;
    const struct rf_muse_dflash_layer *ly = &d->layers[il];
    struct muse_dflash_scratch *s = &f->s.df;
    const struct muse_sequence *q = f->sq;
    const uint32_t width = rows * MUSE_HIDDEN;
    const bool ref = muse_use_ref(f);

    /* Pre-attention norm + dynamic conv_in. */
    MUSE_LAUNCH(f,
                rf_rms_norm(s->x, ly->attn_norm, rows, MUSE_HIDDEN, d->rms_eps, s->xn, f->stream));
    df_trace(f, "dflash_noise_norm", (int)il, s->xn, MUSE_HIDDEN);
    df_linear(f, &ly->attn_conv, s->xn, nullptr, rows, s->coef, nullptr, 0);
    df_conv(f, s->xn, ly->attn_conv_base, 0, rows, s->conv);
    df_trace(f, "dflash_attn_conv_in", (int)il, s->conv, MUSE_HIDDEN);

    /* Q, K, V projections (fused into 1 WMMA16 launch when same qtype). */
    if (!ref && ly->q.w.type == ly->k.w.type && ly->q.w.type == ly->v.w.type) {
        MUSE_LAUNCH(
            f, rf_to_f16(s->conv, MUSE_HIDDEN, rows, MUSE_HIDDEN, s->x16, MUSE_HIDDEN, f->stream));
        const struct rf_dense_segment segs[3] = {
            {.weights = ly->q.w.data,
             .y = s->q,
             .y_stride = DF_Q,
             .rows = DF_Q,
             .scale = ly->q.scale},
            {.weights = ly->k.w.data,
             .y = s->k,
             .y_stride = DF_KV,
             .rows = DF_KV,
             .scale = ly->k.scale},
            {.weights = ly->v.w.data,
             .y = s->v,
             .y_stride = DF_KV,
             .rows = DF_KV,
             .scale = ly->v.scale},
        };
        MUSE_LAUNCH(f, rf_gemm_wmma16_segments(ly->q.w.type, segs, 3, MUSE_HIDDEN, s->x16,
                                               MUSE_HIDDEN, rows, f->stream));
    } else {
        df_linear(f, &ly->q, s->conv, nullptr, rows, s->q, nullptr, 0);
        df_linear(f, &ly->k, s->conv, nullptr, rows, s->k, nullptr, 0);
        df_linear(f, &ly->v, s->conv, nullptr, rows, s->v, nullptr, 0);
    }

    /* QK-norm + NeoX RoPE on block Q and K. */
    const struct rf_muse_dflash_rope_args ra = {
        .q = s->q,
        .k = s->k,
        .q_norm = ly->q_norm,
        .k_norm = ly->k_norm,
        .q_out = s->q,
        .k_out = s->k,
        .tokens = rows,
        .pos0 = pos0,
        .eps = d->rms_eps,
        .rope_theta = d->rope_base,
    };
    MUSE_LAUNCH(f, rf_muse_dflash_qk_rope_kv(&ra, f->stream));
    df_trace(f, "dflash_Qcur", (int)il, s->q, DF_Q);
    df_trace(f, "dflash_Kcur", (int)il, s->k, DF_KV);
    df_trace(f, "dflash_Vcur", (int)il, s->v, DF_KV);

    /* Non-causal block-diffusion 4:1 GQA attention over context SWA ring + block K/V. */
    const struct rf_muse_dflash_attn_args aa = {
        .q = s->q,
        .k_ctx = q->df_k[il],
        .v_ctx = q->df_v[il],
        .k_blk = s->k,
        .v_blk = s->v,
        .part_o = ref ? nullptr : f->s.part_o,
        .part_m = ref ? nullptr : f->s.part_m,
        .part_l = ref ? nullptr : f->s.part_l,
        .out = s->attn,
        .block = rows,
        .ctx_len = pos0,
        .window = DF_WINDOW,
        .ring_cap = MUSE_DFLASH_RING,
        .max_splits = ref ? 0 : f->max_splits,
        .scale = 1.0f / sqrtf((float)RF_MUSE_DFLASH_HEAD_DIM),
    };
    MUSE_LAUNCH(f, rf_muse_dflash_attention(&aa, f->stream));
    df_trace(f, "dflash_kqv_out", (int)il, s->attn, DF_Q);

    /* Attention output projection + conv_out + residual add. */
    df_linear(f, &ly->o, s->attn, nullptr, rows, s->out, nullptr, 0);
    df_conv(f, s->out, ly->attn_conv_base, 1, rows, s->conv);
    df_trace(f, "dflash_attn_conv_out", (int)il, s->conv, MUSE_HIDDEN);
    MUSE_LAUNCH(f, rf_add(s->conv, s->x, width, s->ffn_inp, f->stream));
    df_trace(f, "dflash_ffn_inp", (int)il, s->ffn_inp, MUSE_HIDDEN);

    /* Pre-FFN norm + dynamic conv_in. */
    MUSE_LAUNCH(
        f, rf_rms_norm(s->ffn_inp, ly->ffn_norm, rows, MUSE_HIDDEN, d->rms_eps, s->xn, f->stream));
    df_trace(f, "dflash_ffn_norm", (int)il, s->xn, MUSE_HIDDEN);
    df_linear(f, &ly->ffn_conv, s->xn, nullptr, rows, s->coef, nullptr, 0);
    df_conv(f, s->xn, ly->ffn_conv_base, 0, rows, s->conv);
    df_trace(f, "dflash_ffn_conv_in", (int)il, s->conv, MUSE_HIDDEN);

    /* Dense SwiGLU FFN + conv_out + residual add. */
    if (!ref && ly->gate.w.type == ly->up.w.type) {
        MUSE_LAUNCH(
            f, rf_to_f16(s->conv, MUSE_HIDDEN, rows, MUSE_HIDDEN, s->x16, MUSE_HIDDEN, f->stream));
        MUSE_LAUNCH(f, rf_gemm_swiglu(ly->gate.w.type, ly->gate.w.data, ly->gate.scale,
                                      ly->up.w.data, ly->up.scale, DF_FF, MUSE_HIDDEN, s->x16,
                                      MUSE_HIDDEN, rows, nullptr, s->act16, DF_FF, f->stream));
        df_linear(f, &ly->down, nullptr, s->act16, rows, s->out, nullptr, 0);
    } else {
        df_linear(f, &ly->gate, s->conv, nullptr, rows, s->gate, nullptr, 0);
        df_linear(f, &ly->up, s->conv, nullptr, rows, s->up, nullptr, 0);
        MUSE_LAUNCH(f, rf_silu_mul(s->gate, s->up, rows * DF_FF, s->act, f->stream));
        df_linear(f, &ly->down, s->act, nullptr, rows, s->out, nullptr, 0);
    }
    df_trace(f, "dflash_ffn_out", (int)il, s->out, MUSE_HIDDEN);
    df_conv(f, s->out, ly->ffn_conv_base, 1, rows, s->conv);
    df_trace(f, "dflash_ffn_conv_out", (int)il, s->conv, MUSE_HIDDEN);
    MUSE_LAUNCH(f, rf_add(s->conv, s->ffn_inp, width, s->x, f->stream));
    df_trace(f, "dflash_l_out", (int)il, s->x, MUSE_HIDDEN);
}

static void df_upload_exl3_active(struct rf_muse_forward *f, uint32_t vocab_rows)
{
    struct muse_dflash_scratch *s = &f->s.df;
    struct muse_sequence *q = f->sq;
    const uint32_t max_blocks = f->m->output.exl3.n_pad / 128U;
    int32_t blk_slot[2048];
    for (uint32_t b = 0; b < max_blocks; b++) {
        blk_slot[b] = -1;
    }
    uint32_t n_blocks = 0;
    for (uint32_t i = 0; i < vocab_rows; i++) {
        const uint32_t row = q->active_ids[i];
        const uint32_t blk = row >> 7U;
        if (blk_slot[blk] < 0) {
            blk_slot[blk] = (int32_t)n_blocks;
            s->exl3_block_ids_host[n_blocks++] = blk;
        }
        s->exl3_pos_map_host[i] = (uint32_t)blk_slot[blk] * 128U + (row & 127U);
    }
    s->exl3_n_blocks = n_blocks;
    MUSE_LAUNCH(f, hipMemcpyAsync(s->exl3_block_ids, s->exl3_block_ids_host,
                                  (size_t)n_blocks * sizeof(uint32_t), hipMemcpyHostToDevice,
                                  f->stream));
    MUSE_LAUNCH(f, hipMemcpyAsync(s->exl3_pos_map, s->exl3_pos_map_host,
                                  (size_t)vocab_rows * sizeof(uint32_t), hipMemcpyHostToDevice,
                                  f->stream));
    q->active_dirty = false;
    s->active_uploaded_seq = q;
}

static void df_project_head(struct rf_muse_forward *f, const float *draft_h, uint32_t n_draft,
                            bool use_pruned, uint32_t vocab_rows)
{
    const struct rf_muse_dflash *d = f->m->dflash;
    struct muse_dflash_scratch *s = &f->s.df;
    struct muse_sequence *q = f->sq;
    const bool need_upload = use_pruned && (q->active_dirty || s->active_uploaded_seq != q);
    if (use_pruned && f->m->output.is_exl3) {
        if (need_upload) {
            df_upload_exl3_active(f, vocab_rows);
        }
        const uint32_t n_blocks = s->exl3_n_blocks;
        MUSE_LAUNCH(f, rf_exl3_had128_in(draft_h, nullptr, MUSE_HIDDEN, f->m->output.exl3.suh,
                                         MUSE_HIDDEN, n_draft, f->s.exl3_xh, f->stream));
        MUSE_LAUNCH(f, rf_exl3_linear(&f->m->output.exl3, f->s.exl3_xh, n_draft, s->exl3_block_y,
                                      (size_t)n_blocks * 128U, s->exl3_block_ids, n_blocks, true,
                                      f->stream));
        MUSE_LAUNCH(f, rf_exl3_gather_rows(s->exl3_block_y, (size_t)n_blocks * 128U,
                                           s->exl3_pos_map, vocab_rows, n_draft, f->s.out_logits,
                                           vocab_rows, f->stream));
    } else {
        const uint32_t *head_ids = nullptr;
        if (use_pruned) {
            if (need_upload) {
                MUSE_LAUNCH(f, hipMemcpyAsync(s->row_ids, q->active_ids,
                                              (size_t)vocab_rows * sizeof(uint32_t),
                                              hipMemcpyHostToDevice, f->stream));
                q->active_dirty = false;
                s->active_uploaded_seq = q;
            }
            head_ids = s->row_ids;
        }
        df_linear(f, &f->m->output, draft_h, nullptr, n_draft, f->s.out_logits, head_ids,
                  vocab_rows);
    }
    if (d->logit_scale != 0.0f || (d->final_logit_softcap > 0.0f && !d->softcap_post)) {
        const float sc = d->logit_scale != 0.0f ? d->logit_scale : 1.0f;
        const float cap = d->softcap_post ? 0.0f : d->final_logit_softcap;
        MUSE_LAUNCH(f, rf_muse_logit_scale_cap(f->s.out_logits, (size_t)n_draft * vocab_rows, sc,
                                               cap, f->stream));
    }
    if (!use_pruned) {
        df_trace(f, "dflash_result_output", -1, f->s.out_logits, MUSE_VOCAB);
    }

    const uint32_t row_stride = vocab_rows;
    MUSE_LAUNCH(f, rf_top_k(f->s.out_logits, vocab_rows, n_draft, row_stride, DF_TOP_K, s->top,
                            s->ids, s->unary, f->stream));
    df_linear(f, &d->sel_hidden, draft_h, nullptr, n_draft, s->sel_gate, nullptr, 0);
    df_trace(f, "dflash_selector_gate", -1, s->sel_gate, DF_RANK);
}

bool rf_muse_dflash_draft(struct rf_muse_forward *f, int32_t next, uint32_t n, float p_min,
                          const struct rf_sample_params *sp, rf_uniform_fn uniform, void *rng_ctx,
                          int32_t *drafts, struct rf_draft_dist *dists, uint32_t *made)
{
    const struct rf_muse_dflash *d = f->m->dflash;
    struct muse_dflash_scratch *s = &f->s.df;
    struct muse_sequence *q = f->sq;

    /* Flush any deferred trunk features (only the kept tokens after speculative rewind!). */
    rf_muse_dflash_flush(f);
    if (!q->ok) {
        return false;
    }

    /* next + drafts must fit in max_context for the verification batch. */
    const uint32_t room = q->pos < f->o.max_context ? f->o.max_context - q->pos - 1 : 0;
    const uint32_t n_draft = n < room ? n : room;
    if (n_draft == 0) {
        return true;
    }

    /* Non-causal block attention: run a full 16-token block (clamped only at max_context) so
     * every mask position sees the exact training block size. */
    const uint32_t max_rows = f->o.max_context - q->pos;
    const uint32_t rows = max_rows < DF_BLOCK ? max_rows : DF_BLOCK;
    const uint32_t pos0 = q->pos;

    int32_t block_tokens[DF_BLOCK];
    block_tokens[0] = next;
    for (uint32_t i = 1; i < rows; i++) {
        block_tokens[i] = d->mask_token;
    }
    rf_muse_active_note(q, next);

    f->n = rows;
    /* Raw target token embeddings (no embd_norm: llama.cpp dflash.cpp uses raw tok_embd). */
    rf_muse_forward_gather(f, block_tokens, rows, s->x);
    df_trace(f, "dflash_inp_noise_embd", -1, s->x, MUSE_HIDDEN);

    for (uint32_t il = 0; il < DF_LAYERS && q->ok; il++) {
        df_block_layer(f, il, pos0, rows);
    }

    MUSE_LAUNCH(f, rf_rms_norm(s->x, d->out_norm, rows, MUSE_HIDDEN, d->rms_eps, s->xn, f->stream));
    df_trace(f, "dflash_result_norm", -1, s->xn, MUSE_HIDDEN);

    /* Project positions 1..n_draft through the shared LM head and selector_hidden. */
    f->n = n_draft;
    const bool use_pruned = !muse_use_ref(f) && !f->o.full_draft_vocab;
    const uint32_t vocab_rows = use_pruned ? q->n_active_ids : (uint32_t)MUSE_VOCAB;
    df_project_head(f, s->xn + MUSE_HIDDEN, n_draft, use_pruned, vocab_rows);

    int32_t ids[(DF_BLOCK - 1) * DF_TOP_K];
    float unary[(DF_BLOCK - 1) * DF_TOP_K];
    float gate[(DF_BLOCK - 1) * DF_RANK];
    MUSE_LAUNCH(f, hipMemcpyAsync(ids, s->ids, (size_t)n_draft * DF_TOP_K * sizeof *ids,
                                  hipMemcpyDeviceToHost, f->stream));
    MUSE_LAUNCH(f, hipMemcpyAsync(unary, s->unary, (size_t)n_draft * DF_TOP_K * sizeof *unary,
                                  hipMemcpyDeviceToHost, f->stream));
    MUSE_LAUNCH(f, hipMemcpyAsync(gate, s->sel_gate, (size_t)n_draft * DF_RANK * sizeof *gate,
                                  hipMemcpyDeviceToHost, f->stream));
    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!q->ok) {
        return false;
    }

    if (use_pruned) {
        for (uint32_t i = 0; i < n_draft * DF_TOP_K; i++) {
            if (ids[i] >= 0 && (uint32_t)ids[i] < vocab_rows) {
                ids[i] = (int32_t)q->active_ids[ids[i]];
            }
        }
    }

    const struct rf_dflash_tables tables = {
        .prev = d->sel_prev,
        .next = d->sel_next,
        .type = d->sel_type,
        .rank = DF_RANK,
        .top_k = DF_TOP_K,
        .vocab = MUSE_VOCAB,
        .softcap = d->softcap_post ? d->final_logit_softcap : 0.0f,
    };
    *made = sp != nullptr
                ? rf_dflash_walk_sample(&tables, next, ids, unary, gate, n_draft, p_min, sp,
                                        uniform, rng_ctx, drafts, dists)
                : rf_dflash_walk(&tables, next, ids, unary, gate, n_draft, p_min, drafts, nullptr);
    return true;
}

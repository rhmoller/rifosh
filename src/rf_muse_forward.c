/*
 * Muse Glimmer 1.5 30B forward pass (rf_muse_forward.h):
 * - Reference regime (llama_rounding || trace): exact scalar f32 matvecs + scalar f32 GQA.
 * - Speculative / fast decode regime (T = 1..16): bit-invariant WMMA16 fused QKVG + fused SwiGLU +
 *   fused post-norm/residual/pre-norm + WMMA Split-K 16:1 GQA.
 * - Prefill regime (T > 16): 3-tile WMMA48 + fused SwiGLU + causal WMMA flash attention.
 */
#include "rf_muse_forward.h"
#include "rf_muse_forward_internal.h"

#include "rf_dense_ops.h"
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
#include <string.h>

static_assert(RF_MUSE_BATCH_MAX + 0 <= RF_DENSE_WMMA16_MAX_TOKENS + 0);

void rf_muse_forward_trace(struct rf_muse_forward *f, const char *name, int layer, int nth,
                           void *data, size_t count)
{
    if (f->o.trace == nullptr || !f->sq->ok) {
        return;
    }
    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    if (f->sq->ok) {
        f->o.trace(f->o.trace_ctx, name, layer, nth, data, count * f->n);
    }
}

void rf_muse_forward_gather(struct rf_muse_forward *f, const int32_t *tokens, uint32_t n,
                            float *dst_device)
{
    const struct rf_muse_model *m = f->m;
    const size_t row_bytes = rf_qtype_row_bytes(m->token_embd_type, MUSE_HIDDEN);
    const size_t blocks = (size_t)MUSE_HIDDEN / rf_qtype_block_weights(m->token_embd_type);
    for (uint32_t t = 0; t < n; t++) {
        if (!rf_dequantize(m->token_embd_type, m->token_embd + (size_t)tokens[t] * row_bytes,
                           blocks, f->host_embd + (size_t)t * MUSE_HIDDEN)) {
            f->sq->ok = false;
            return;
        }
    }
    MUSE_LAUNCH(f, hipMemcpyAsync(dst_device, f->host_embd, (size_t)n * MUSE_HIDDEN * sizeof(float),
                                  hipMemcpyHostToDevice, f->stream));
}

static void apply_scale_if_needed(struct rf_muse_forward *f, float *y, uint32_t count, float scale)
{
    if (scale != 1.0f) {
        MUSE_LAUNCH(f, rf_scale(y, count, scale, y, f->stream));
    }
}

static void linear_scalar_chunk(struct rf_muse_forward *f, const struct rf_muse_weight *w,
                                const float *xt, uint32_t tn, float *yt, const uint32_t *row_ids,
                                uint32_t rows)
{
    const uint32_t k = w->w.k;
    if (w->w.type == RF_NVFP4) {
        const struct rf_dense_segment seg = {
            .weights = w->w.data,
            .y = yt,
            .y_stride = rows,
            .row_ids = row_ids,
            .rows = rows,
            .scale = w->scale,
        };
        MUSE_LAUNCH(f, rf_matvec_nvfp4_segments(&seg, 1, k, xt, k, tn, f->stream));
        return;
    }
    if (w->w.type == RF_Q4_K && row_ids == nullptr) {
        const struct rf_q4_k_segment seg = {
            .weights = w->w.data,
            .x = xt,
            .y = yt,
            .x_stride = k,
            .y_stride = rows,
            .rows = rows,
        };
        MUSE_LAUNCH(f, rf_matvec_q4_k_segments_tokens(&seg, 1, k, tn, f->stream));
        apply_scale_if_needed(f, yt, tn * rows, w->scale);
        return;
    }
    if (w->w.type == RF_Q6_K && row_ids == nullptr) {
        MUSE_LAUNCH(f, rf_matvec_q6_k_tokens(w->w.data, rows, k, xt, k, yt, rows, tn, f->stream));
        apply_scale_if_needed(f, yt, tn * rows, w->scale);
        return;
    }
    if (w->w.type == RF_Q8_0 && row_ids == nullptr) {
        MUSE_LAUNCH(f, rf_matvec_q8_0_tokens(w->w.data, rows, k, xt, k, yt, rows, tn, f->stream));
        apply_scale_if_needed(f, yt, tn * rows, w->scale);
        return;
    }
    /* BF16 or row_ids on non-NVFP4: use bit-invariant WMMA16. */
    MUSE_LAUNCH(f, rf_to_f16(xt, k, tn, k, f->s.xn16, k, f->stream));
    const struct rf_dense_segment seg = {
        .weights = w->w.data,
        .y = yt,
        .y_stride = rows,
        .row_ids = row_ids,
        .rows = rows,
        .scale = w->scale,
    };
    MUSE_LAUNCH(f, rf_gemm_wmma16_segments(w->w.type, &seg, 1, k, f->s.xn16, k, tn, f->stream));
}

/* Scalar exact matvec for 1..n tokens (tiles by 8), applying w->scale if != 1.0f. */
static void linear_scalar(struct rf_muse_forward *f, const struct rf_muse_weight *w, const float *x,
                          uint32_t n, float *y, const uint32_t *row_ids, uint32_t rows)
{
    const uint32_t k = w->w.k;
    for (uint32_t t0 = 0; t0 < n; t0 += RF_DENSE_MATVEC_MAX_TOKENS) {
        const uint32_t tn =
            n - t0 < RF_DENSE_MATVEC_MAX_TOKENS ? n - t0 : RF_DENSE_MATVEC_MAX_TOKENS;
        const float *xt = x + (size_t)t0 * k;
        if (f->o.llama_rounding && f->s.rounded != nullptr && w->w.type != RF_F32) {
            const enum rf_qtype rt = w->w.type == RF_NVFP4 ? RF_Q8_0 : w->w.type;
            MUSE_LAUNCH(f, rf_round_input(rt, xt, tn * k, f->s.rounded, f->stream));
            xt = f->s.rounded;
        }
        linear_scalar_chunk(f, w, xt, tn, y + (size_t)t0 * rows, row_ids, rows);
    }
}

static void linear_exl3(struct rf_muse_forward *f, const struct rf_muse_weight *w, const float *x,
                        const uint16_t *x16, uint32_t n, float *y, uint32_t rows)
{
    const uint32_t k = w->w.k;
    const bool single_plain = n == 1 && !f->o.rewind && !f->o.drafter;
    const bool prefer_f16 = x16 != nullptr && (x == nullptr || (!muse_use_ref(f) && !single_plain));
    MUSE_LAUNCH(f, rf_exl3_had128_in(prefer_f16 ? nullptr : x, prefer_f16 ? x16 : nullptr, k,
                                     w->exl3.suh, k, n, f->s.exl3_xh, f->stream));
    const bool batch_inv = !muse_use_ref(f) && (f->o.rewind || f->o.drafter) && n <= MUSE_BATCH;
    MUSE_LAUNCH(
        f, rf_exl3_linear(&w->exl3, f->s.exl3_xh, n, y, rows, nullptr, 0, batch_inv, f->stream));
}

void rf_muse_forward_linear(struct rf_muse_forward *f, const struct rf_muse_weight *w,
                            const float *x, const uint16_t *x16, uint32_t n, float *y,
                            const uint32_t *row_ids, uint32_t rows_override)
{
    const uint32_t rows = rows_override > 0 ? rows_override : w->w.rows;
    const uint32_t k = w->w.k;

    if (w->is_exl3) {
        linear_exl3(f, w, x, x16, n, y, rows);
        return;
    }

    if (muse_use_ref(f)) {
        linear_scalar(f, w, x, n, y, row_ids, rows);
        return;
    }

    /* Plain single-token decode (not speculating) on NVFP4: scalar matvec has zero f16 conversion
     * overhead and hits peak memory bandwidth. In speculative mode (rewind/drafter), ALL T=1..16
     * use WMMA16 so T=1 and T=16 are bit-for-bit identical. */
    if (n == 1 && !f->o.rewind && !f->o.drafter && x != nullptr && w->w.type == RF_NVFP4) {
        linear_scalar(f, w, x, 1, y, row_ids, rows);
        return;
    }

    const uint16_t *in16 = x16;
    if (in16 == nullptr) {
        /* Convert f32 input into a non-overlapping f16 staging buffer. */
        uint16_t *dst16 = k <= MUSE_HIDDEN ? f->s.xn16 : f->s.ff_act16;
        MUSE_LAUNCH(f, rf_to_f16(x, k, n, k, dst16, k, f->stream));
        in16 = dst16;
    }

    const struct rf_dense_segment seg = {
        .weights = w->w.data,
        .y = y,
        .y_stride = rows,
        .row_ids = row_ids,
        .rows = rows,
        .scale = w->scale,
    };

    if (n <= MUSE_BATCH) {
        MUSE_LAUNCH(f, rf_gemm_wmma16_segments(w->w.type, &seg, 1, k, in16, k, n, f->stream));
        return;
    }

    /* Prefill (n > 16): 3-tile WMMA48. */
    if (w->w.type == RF_NVFP4) {
        MUSE_LAUNCH(f, rf_gemm_nvfp4_segments(&seg, 1, k, in16, k, n, f->stream));
    } else if (w->w.type == RF_Q4_K && row_ids == nullptr) {
        const struct rf_q4_k_segment qseg = {.weights = w->w.data,
                                             .x16 = in16,
                                             .y = y,
                                             .x_stride = k,
                                             .y_stride = rows,
                                             .rows = rows};
        MUSE_LAUNCH(f, rf_gemm_q4_k_segments(&qseg, 1, k, n, f->stream));
        if (w->scale != 1.0f) {
            MUSE_LAUNCH(f, rf_scale(y, n * rows, w->scale, y, f->stream));
        }
    } else if (w->w.type == RF_Q6_K && row_ids == nullptr) {
        const struct rf_q4_k_segment qseg = {.weights = w->w.data,
                                             .x16 = in16,
                                             .y = y,
                                             .x_stride = k,
                                             .y_stride = rows,
                                             .rows = rows};
        MUSE_LAUNCH(f, rf_gemm_q6_k(&qseg, k, n, f->stream));
        if (w->scale != 1.0f) {
            MUSE_LAUNCH(f, rf_scale(y, n * rows, w->scale, y, f->stream));
        }
    } else if (w->w.type == RF_Q8_0 && row_ids == nullptr) {
        const struct rf_q4_k_segment qseg = {.weights = w->w.data,
                                             .x16 = in16,
                                             .y = y,
                                             .x_stride = k,
                                             .y_stride = rows,
                                             .rows = rows};
        MUSE_LAUNCH(f, rf_gemm_q8_0(&qseg, k, n, f->stream));
        if (w->scale != 1.0f) {
            MUSE_LAUNCH(f, rf_scale(y, n * rows, w->scale, y, f->stream));
        }
    } else {
        const struct rf_q4_k_segment qseg = {.weights = w->w.data,
                                             .x16 = in16,
                                             .y = y,
                                             .x_stride = k,
                                             .y_stride = rows,
                                             .rows = rows};
        MUSE_LAUNCH(f, rf_gemm_bf16(&qseg, k, n, 1, nullptr, f->stream));
        if (w->scale != 1.0f) {
            MUSE_LAUNCH(f, rf_scale(y, n * rows, w->scale, y, f->stream));
        }
    }
}

static bool project_qkvg_exl3(struct rf_muse_forward *f, const struct rf_muse_layer *ly, uint32_t n,
                              bool use_f32)
{
    if (!ly->wq.is_exl3 || !ly->wk.is_exl3 || !ly->wv.is_exl3 || !ly->wgate.is_exl3 ||
        ly->wq.exl3.bits != ly->wk.exl3.bits || ly->wq.exl3.bits != ly->wv.exl3.bits ||
        ly->wq.exl3.bits != ly->wgate.exl3.bits || ly->wq.exl3.half_bit != ly->wk.exl3.half_bit ||
        ly->wq.exl3.half_bit != ly->wv.exl3.half_bit ||
        ly->wq.exl3.half_bit != ly->wgate.exl3.half_bit || ly->wq.exl3.cb != ly->wk.exl3.cb ||
        ly->wq.exl3.cb != ly->wv.exl3.cb || ly->wq.exl3.cb != ly->wgate.exl3.cb) {
        return false;
    }
    struct muse_scratch *s = &f->s;
    const float *x = use_f32 ? s->xn : nullptr;
    const uint16_t *x16 = use_f32 ? nullptr : s->xn16;
    const size_t xh_step = (size_t)n * MUSE_HIDDEN;
    uint16_t *xh0 = s->exl3_xh;
    uint16_t *xh1 = xh0 + xh_step;
    uint16_t *xh2 = xh1 + xh_step;
    uint16_t *xh3 = xh2 + xh_step;
    const struct rf_exl3_had_seg hsegs[4] = {
        {.x_f32 = x, .x_f16 = x16, .x_stride = MUSE_HIDDEN, .suh = ly->wq.exl3.suh, .xh = xh0},
        {.x_f32 = x, .x_f16 = x16, .x_stride = MUSE_HIDDEN, .suh = ly->wk.exl3.suh, .xh = xh1},
        {.x_f32 = x, .x_f16 = x16, .x_stride = MUSE_HIDDEN, .suh = ly->wv.exl3.suh, .xh = xh2},
        {.x_f32 = x, .x_f16 = x16, .x_stride = MUSE_HIDDEN, .suh = ly->wgate.exl3.suh, .xh = xh3},
    };
    const struct rf_exl3_linear_seg lsegs[4] = {
        {.w = &ly->wq.exl3, .xh = xh0, .y = s->q, .y_stride = MUSE_Q},
        {.w = &ly->wk.exl3, .xh = xh1, .y = s->k, .y_stride = MUSE_KV},
        {.w = &ly->wv.exl3, .xh = xh2, .y = s->v, .y_stride = MUSE_KV},
        {.w = &ly->wgate.exl3, .xh = xh3, .y = s->gate, .y_stride = MUSE_Q},
    };
    const bool batch_inv = (f->o.rewind || f->o.drafter) && n <= MUSE_BATCH;
    MUSE_LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 4, MUSE_HIDDEN, n, f->stream));
    MUSE_LAUNCH(f, rf_exl3_linear_segments(lsegs, 4, n, batch_inv, nullptr, f->stream));
    return true;
}

/* Fused Q + K + V + Gate projection when all 4 share weight type (common case: all NVFP4/Q4_K). */
static void project_qkvg(struct rf_muse_forward *f, const struct rf_muse_layer *ly, uint32_t n,
                         bool use_f32)
{
    struct muse_scratch *s = &f->s;
    const enum rf_qtype t0 = ly->wq.w.type;
    const bool same = ly->wk.w.type == t0 && ly->wv.w.type == t0 && ly->wgate.w.type == t0;
    const struct rf_dense_segment segs[4] = {
        {.weights = ly->wq.w.data,
         .y = s->q,
         .y_stride = MUSE_Q,
         .rows = MUSE_Q,
         .scale = ly->wq.scale},
        {.weights = ly->wk.w.data,
         .y = s->k,
         .y_stride = MUSE_KV,
         .rows = MUSE_KV,
         .scale = ly->wk.scale},
        {.weights = ly->wv.w.data,
         .y = s->v,
         .y_stride = MUSE_KV,
         .rows = MUSE_KV,
         .scale = ly->wv.scale},
        {.weights = ly->wgate.w.data,
         .y = s->gate,
         .y_stride = MUSE_Q,
         .rows = MUSE_Q,
         .scale = ly->wgate.scale},
    };

    if (same && !muse_use_ref(f)) {
        if (project_qkvg_exl3(f, ly, n, use_f32)) {
            return;
        }
        if (!ly->wq.is_exl3) {
            if (n == 1 && !f->o.rewind && !f->o.drafter && t0 == RF_NVFP4) {
                MUSE_LAUNCH(f, rf_matvec_nvfp4_segments(segs, 4, MUSE_HIDDEN, s->xn, MUSE_HIDDEN, 1,
                                                        f->stream));
                return;
            }
            if (n <= MUSE_BATCH) {
                MUSE_LAUNCH(f, rf_gemm_wmma16_segments(t0, segs, 4, MUSE_HIDDEN, s->xn16,
                                                       MUSE_HIDDEN, n, f->stream));
                return;
            }
            if (t0 == RF_NVFP4) {
                MUSE_LAUNCH(f, rf_gemm_nvfp4_segments(segs, 4, MUSE_HIDDEN, s->xn16, MUSE_HIDDEN, n,
                                                      f->stream));
                return;
            }
        }
    }

    const float *x = use_f32 ? s->xn : nullptr;
    const uint16_t *x16 = use_f32 ? nullptr : s->xn16;
    rf_muse_forward_linear(f, &ly->wq, x, x16, n, s->q, nullptr, 0);
    rf_muse_forward_linear(f, &ly->wk, x, x16, n, s->k, nullptr, 0);
    rf_muse_forward_linear(f, &ly->wv, x, x16, n, s->v, nullptr, 0);
    rf_muse_forward_linear(f, &ly->wgate, x, x16, n, s->gate, nullptr, 0);
}

static uint32_t pick_dynamic_global_kps(uint32_t span, uint32_t max_splits)
{
    uint32_t kps = 128;
    const uint32_t cap = max_splits < 32 ? max_splits : 32;
    while (kps < 65536 && (span + kps - 1) / kps > cap) {
        kps *= 2;
    }
    return kps;
}

static void run_layer_gqa(struct rf_muse_forward *f, const struct rf_muse_layer *ly,
                          const uint16_t *k_cache, const uint16_t *v_cache,
                          const uint8_t *k_cache_q4, const uint8_t *v_cache_q4,
                          const uint16_t *k_pfx, const uint16_t *v_pfx, const uint8_t *k_pfx_q4,
                          const uint8_t *v_pfx_q4, uint32_t prefix_len, uint32_t tok_off,
                          uint32_t pos0, uint32_t n, uint32_t window, uint32_t ring_cap,
                          float attn_scale)
{
    const struct muse_scratch *s = &f->s;
    if (muse_use_ref(f)) {
        for (uint32_t t0 = 0; t0 < n; t0 += MUSE_BATCH) {
            const uint32_t tn = n - t0 < MUSE_BATCH ? n - t0 : MUSE_BATCH;
            const struct rf_muse_gqa_f32_args gqa = {
                .q = s->q + (size_t)(tok_off + t0) * MUSE_Q,
                .k_cache = k_cache,
                .v_cache = v_cache,
                .k_pfx = k_pfx,
                .v_pfx = v_pfx,
                .out = s->attn + (size_t)(tok_off + t0) * MUSE_Q,
                .tokens = tn,
                .pos0 = pos0 + t0,
                .window = window,
                .ring_cap = ring_cap,
                .prefix_len = prefix_len,
                .scale = attn_scale,
            };
            MUSE_LAUNCH(f, rf_muse_gqa_decode_f32(&gqa, f->stream));
        }
        return;
    }
    if (n <= MUSE_BATCH) {
        const uint32_t kps =
            ly->is_swa ? MUSE_SWA_KPS : pick_dynamic_global_kps(pos0 + n, f->max_splits);
        const struct rf_muse_gqa_decode_args gqa = {
            .q16 = s->q16 + (size_t)tok_off * MUSE_Q,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .k_cache_q4 = k_cache_q4,
            .v_cache_q4 = v_cache_q4,
            .k_pfx = k_pfx,
            .v_pfx = v_pfx,
            .k_pfx_q4 = k_pfx_q4,
            .v_pfx_q4 = v_pfx_q4,
            .part_o = s->part_o,
            .part_m = s->part_m,
            .part_l = s->part_l,
            .out = s->attn + (size_t)tok_off * MUSE_Q,
            .tokens = n,
            .pos0 = pos0,
            .window = window,
            .ring_cap = ring_cap,
            .prefix_len = prefix_len,
            .keys_per_split = kps,
        };
        MUSE_LAUNCH(f, rf_muse_gqa_decode(&gqa, f->stream));
        return;
    }
    const struct rf_muse_gqa_prefill_args gqa = {
        .q16 = s->q16 + (size_t)tok_off * MUSE_Q,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .k_cache_q4 = k_cache_q4,
        .v_cache_q4 = v_cache_q4,
        .k_pfx = k_pfx,
        .v_pfx = v_pfx,
        .k_pfx_q4 = k_pfx_q4,
        .v_pfx_q4 = v_pfx_q4,
        .out = s->attn + (size_t)tok_off * MUSE_Q,
        .tokens = n,
        .pos0 = pos0,
        .window = window,
        .ring_cap = ring_cap,
        .prefix_len = prefix_len,
    };
    MUSE_LAUNCH(f, rf_muse_gqa_prefill(&gqa, f->stream));
}

static void run_post_add_pre(struct rf_muse_forward *f, const float *post_w, const float *next_w,
                             uint32_t n, bool use_f32, const char *post_name,
                             const char *resid_name, const char *pre_name, int il)
{
    const struct rf_muse_model *m = f->m;
    struct muse_scratch *s = &f->s;
    if (f->o.trace != nullptr) {
        const struct rf_muse_post_pre_args pp = {
            .resid = s->resid,
            .sub_out = s->sub_out,
            .post_norm_w = post_w,
            .next_pre_w = nullptr,
            .post_out = s->post,
            .tokens = n,
            .n = MUSE_HIDDEN,
            .post_eps = m->post_norm_eps,
            .pre_eps = m->rms_eps,
        };
        MUSE_LAUNCH(f, rf_muse_post_add_pre_norm(&pp, f->stream));
        rf_muse_forward_trace(f, post_name, il, 0, s->post, MUSE_HIDDEN);
        rf_muse_forward_trace(f, resid_name, il, 0, s->resid, MUSE_HIDDEN);
        if (pre_name != nullptr) {
            MUSE_LAUNCH(
                f, rf_rms_norm(s->resid, next_w, n, MUSE_HIDDEN, m->rms_eps, s->xn, f->stream));
            rf_muse_forward_trace(f, pre_name, il, 0, s->xn, MUSE_HIDDEN);
        }
        return;
    }
    const struct rf_muse_post_pre_args pp = {
        .resid = s->resid,
        .sub_out = s->sub_out,
        .post_norm_w = post_w,
        .next_pre_w = next_w,
        .pre_out = use_f32 ? s->xn : nullptr,
        .pre_out16 = use_f32 ? nullptr : s->xn16,
        .tokens = n,
        .n = MUSE_HIDDEN,
        .post_eps = m->post_norm_eps,
        .pre_eps = m->rms_eps,
    };
    MUSE_LAUNCH(f, rf_muse_post_add_pre_norm(&pp, f->stream));
}

static void run_layer_ffn(struct rf_muse_forward *f, const struct rf_muse_layer *ly, uint32_t n,
                          bool ref, bool plain_nvfp4_t1)
{
    struct muse_scratch *s = &f->s;
    if (!ref && !plain_nvfp4_t1 && !ly->ffn_gate.is_exl3 &&
        ly->ffn_gate.w.type == ly->ffn_up.w.type) {
        MUSE_LAUNCH(f, rf_gemm_swiglu(ly->ffn_gate.w.type, ly->ffn_gate.w.data, ly->ffn_gate.scale,
                                      ly->ffn_up.w.data, ly->ffn_up.scale, MUSE_FF, MUSE_HIDDEN,
                                      s->xn16, MUSE_HIDDEN, n, nullptr, s->ff_act16, MUSE_FF,
                                      f->stream));
        rf_muse_forward_linear(f, &ly->ffn_down, nullptr, s->ff_act16, n, s->sub_out, nullptr, 0);
        return;
    }
    if (plain_nvfp4_t1 && !ly->ffn_gate.is_exl3 && ly->ffn_gate.w.type == RF_NVFP4 &&
        ly->ffn_up.w.type == RF_NVFP4) {
        const struct rf_dense_segment segs[2] = {
            {.weights = ly->ffn_gate.w.data,
             .y = s->ff_gate,
             .y_stride = MUSE_FF,
             .rows = MUSE_FF,
             .scale = ly->ffn_gate.scale},
            {.weights = ly->ffn_up.w.data,
             .y = s->ff_up,
             .y_stride = MUSE_FF,
             .rows = MUSE_FF,
             .scale = ly->ffn_up.scale},
        };
        MUSE_LAUNCH(
            f, rf_matvec_nvfp4_segments(segs, 2, MUSE_HIDDEN, s->xn, MUSE_HIDDEN, 1, f->stream));
        MUSE_LAUNCH(f, rf_silu_mul(s->ff_gate, s->ff_up, MUSE_FF, s->ff_act, f->stream));
        rf_muse_forward_linear(f, &ly->ffn_down, s->ff_act, nullptr, 1, s->sub_out, nullptr, 0);
        return;
    }
    const bool use_f32 = ref || plain_nvfp4_t1;
    const float *x = use_f32 ? s->xn : nullptr;
    const uint16_t *x16 = use_f32 ? nullptr : s->xn16;
    if (!ref && ly->ffn_gate.is_exl3 && ly->ffn_up.is_exl3 && ly->ffn_down.is_exl3 &&
        ly->ffn_gate.exl3.bits == ly->ffn_up.exl3.bits &&
        ly->ffn_gate.exl3.half_bit == ly->ffn_up.exl3.half_bit &&
        ly->ffn_gate.exl3.cb == ly->ffn_up.exl3.cb) {
        const size_t xh_step = (size_t)n * MUSE_HIDDEN;
        uint16_t *xh_g = s->exl3_xh;
        uint16_t *xh_u = xh_g + xh_step;
        const struct rf_exl3_had_seg hsegs[2] = {
            {.x_f32 = x,
             .x_f16 = x16,
             .x_stride = MUSE_HIDDEN,
             .suh = ly->ffn_gate.exl3.suh,
             .xh = xh_g},
            {.x_f32 = x,
             .x_f16 = x16,
             .x_stride = MUSE_HIDDEN,
             .suh = ly->ffn_up.exl3.suh,
             .xh = xh_u},
        };
        const struct rf_exl3_linear_seg lsegs[2] = {
            {.w = &ly->ffn_gate.exl3, .xh = xh_g, .y = s->ff_gate, .y_stride = MUSE_FF},
            {.w = &ly->ffn_up.exl3, .xh = xh_u, .y = s->ff_up, .y_stride = MUSE_FF},
        };
        const bool batch_inv = (f->o.rewind || f->o.drafter) && n <= MUSE_BATCH;
        bool had_done = true;
        MUSE_LAUNCH(f, rf_exl3_had128_in_multi(hsegs, 2, MUSE_HIDDEN, n, f->stream));
        MUSE_LAUNCH(f, rf_exl3_linear_segments(lsegs, 2, n, batch_inv, &had_done, f->stream));
        MUSE_LAUNCH(f, rf_exl3_swiglu_had128_in(
                           s->ff_gate, s->ff_up, had_done ? nullptr : ly->ffn_gate.exl3.svh,
                           had_done ? nullptr : ly->ffn_up.exl3.svh, ly->ffn_down.exl3.suh, MUSE_FF,
                           n, s->exl3_xh, f->stream));
        MUSE_LAUNCH(f, rf_exl3_linear(&ly->ffn_down.exl3, s->exl3_xh, n, s->sub_out, MUSE_HIDDEN,
                                      nullptr, 0, batch_inv, f->stream));
        return;
    }
    rf_muse_forward_linear(f, &ly->ffn_gate, x, x16, n, s->ff_gate, nullptr, 0);
    rf_muse_forward_linear(f, &ly->ffn_up, x, x16, n, s->ff_up, nullptr, 0);
    MUSE_LAUNCH(f, rf_silu_mul(s->ff_gate, s->ff_up, n * MUSE_FF, s->ff_act, f->stream));
    rf_muse_forward_linear(f, &ly->ffn_down, s->ff_act, nullptr, n, s->sub_out, nullptr, 0);
}

struct muse_layer_kv {
    uint16_t *k;
    uint16_t *v;
    uint8_t *k_q4;
    uint8_t *v_q4;
    const uint16_t *k_pfx;
    const uint16_t *v_pfx;
    const uint8_t *k_pfx_q4;
    const uint8_t *v_pfx_q4;
    uint32_t prefix_len;
    uint32_t ring_cap;
    uint32_t window;
};

static struct muse_layer_kv resolve_layer_kv(const struct rf_muse_forward *f,
                                             const struct rf_muse_layer *ly)
{
    const struct muse_sequence *q = f->sq;
    struct muse_layer_kv kv = {0};
    if (ly->is_swa) {
        kv.k = q->swa_k[ly->kv_idx];
        kv.v = q->swa_v[ly->kv_idx];
        kv.ring_cap = MUSE_SWA_RING;
        kv.window = f->m->swa_window;
        return kv;
    }
    kv.prefix_len = q->prefix_len;
    if (muse_global_q4(f)) {
        kv.k_q4 = q->kv->glob_k_q4[ly->kv_idx];
        kv.v_q4 = q->kv->glob_v_q4[ly->kv_idx];
        if (kv.prefix_len > 0) {
            kv.k_pfx_q4 = q->prefix_kv->glob_k_q4[ly->kv_idx];
            kv.v_pfx_q4 = q->prefix_kv->glob_v_q4[ly->kv_idx];
        }
    } else {
        kv.k = q->kv->glob_k[ly->kv_idx];
        kv.v = q->kv->glob_v[ly->kv_idx];
        if (kv.prefix_len > 0) {
            kv.k_pfx = q->prefix_kv->glob_k[ly->kv_idx];
            kv.v_pfx = q->prefix_kv->glob_v[ly->kv_idx];
        }
    }
    return kv;
}

static void run_layer(struct rf_muse_forward *f, uint32_t il, uint32_t pos0, uint32_t n,
                      float *df_features, bool xn_ready)
{
    const struct rf_muse_model *m = f->m;
    const struct rf_muse_layer *ly = &m->layers[il];
    struct muse_scratch *s = &f->s;
    const bool ref = muse_use_ref(f);
    const bool plain_nvfp4_t1 = !ref && n == 1 && !f->o.rewind && !f->o.drafter;
    const bool use_f32 = ref || plain_nvfp4_t1;

    if (df_features != nullptr) {
        rf_muse_dflash_capture(f, (int)il, df_features);
    }

    if (!xn_ready) {
        MUSE_LAUNCH(
            f, rf_rms_norm(s->resid, ly->attn_norm, n, MUSE_HIDDEN, m->rms_eps, s->xn, f->stream));
        rf_muse_forward_trace(f, "attn_norm", (int)il, 0, s->xn, MUSE_HIDDEN);
        if (!use_f32) {
            MUSE_LAUNCH(
                f, rf_to_f16(s->xn, MUSE_HIDDEN, n, MUSE_HIDDEN, s->xn16, MUSE_HIDDEN, f->stream));
        }
    }

    project_qkvg(f, ly, n, use_f32);

    const struct muse_layer_kv kv = resolve_layer_kv(f, ly);
    const float attn_scale = 1.0f / sqrtf((float)RF_MUSE_HEAD_DIM);

    const struct rf_muse_qk_rope_args qkr = {
        .q = s->q,
        .k = s->k,
        .v = s->v,
        .q_norm = ly->attn_q_norm,
        .k_norm = ly->attn_k_norm,
        .q16 = ref ? nullptr : s->q16,
        .q_f32 = ref ? s->q : nullptr,
        .k_f32 = f->o.trace != nullptr ? s->k : nullptr,
        .k_cache = kv.k,
        .v_cache = kv.v,
        .k_cache_q4 = kv.k_q4,
        .v_cache_q4 = kv.v_q4,
        .tokens = n,
        .pos0 = pos0,
        .ring_cap = kv.ring_cap,
        .kv_offset = kv.prefix_len,
        .eps = m->rms_eps,
        .rope_theta = ly->is_swa ? m->rope_base : 0.0f,
        .attn_scale = attn_scale,
        .neox_rope = m->neox_rope,
    };
    MUSE_LAUNCH(f, rf_muse_qk_norm_rope(&qkr, f->stream));
    rf_muse_forward_trace(f, "Qcur_rope", (int)il, 0, s->q, MUSE_Q);
    rf_muse_forward_trace(f, "Kcur_rope", (int)il, 0, s->k, MUSE_KV);

    run_layer_gqa(f, ly, kv.k, kv.v, kv.k_q4, kv.v_q4, kv.k_pfx, kv.v_pfx, kv.k_pfx_q4, kv.v_pfx_q4,
                  kv.prefix_len, 0, pos0, n, kv.window, kv.ring_cap, attn_scale);
    rf_muse_forward_trace(f, "attn_out", (int)il, 0, s->attn, MUSE_Q);
    rf_muse_forward_trace(f, "attn_gate_proj", (int)il, 0, s->gate, MUSE_Q);

    MUSE_LAUNCH(f, rf_muse_attn_gate(s->attn, s->gate, n * MUSE_Q, use_f32 ? s->gated : nullptr,
                                     use_f32 ? nullptr : s->gated16, f->stream));
    rf_muse_forward_trace(f, "attn_gated", (int)il, 0, s->gated, MUSE_Q);

    rf_muse_forward_linear(f, &ly->wo, use_f32 ? s->gated : nullptr, use_f32 ? nullptr : s->gated16,
                           n, s->sub_out, nullptr, 0);
    rf_muse_forward_trace(f, "attn_o_proj", (int)il, 0, s->sub_out, MUSE_HIDDEN);

    run_post_add_pre(f, ly->attn_post_norm, ly->ffn_norm, n, use_f32, "attn_post_norm", "ffn_inp",
                     "ffn_norm", (int)il);

    run_layer_ffn(f, ly, n, ref, plain_nvfp4_t1);
    rf_muse_forward_trace(f, "ffn_out", (int)il, 0, s->sub_out, MUSE_HIDDEN);

    const float *next_w = il + 1 < RF_MUSE_LAYERS ? m->layers[il + 1].attn_norm : m->output_norm;
    run_post_add_pre(f, ly->ffn_post_norm, next_w, n, use_f32, "ffn_post_norm", "l_out", nullptr,
                     (int)il);
}

static void run_output_head(struct rf_muse_forward *f, uint32_t n, bool last_only, bool use_f32,
                            float *logits, int32_t *argmax)
{
    const struct rf_muse_model *m = f->m;
    struct muse_scratch *s = &f->s;
    const uint32_t out_n = last_only ? 1 : n;
    const size_t off = last_only ? (size_t)(n - 1) * MUSE_HIDDEN : 0;
    rf_muse_forward_linear(f, &m->output, use_f32 ? s->xn + off : nullptr,
                           use_f32 ? nullptr : s->xn16 + off, out_n, s->out_logits, nullptr, 0);
    MUSE_LAUNCH(f, rf_muse_logit_scale_cap(s->out_logits, (size_t)out_n * MUSE_VOCAB,
                                           m->logit_scale, m->final_logit_softcap, f->stream));
    if (f->o.trace != nullptr) {
        f->n = out_n;
        rf_muse_forward_trace(f, "result_output", -1, 0, s->out_logits, MUSE_VOCAB);
        f->n = n;
    }
    if (argmax != nullptr) {
        MUSE_LAUNCH(
            f, rf_argmax_rows(s->out_logits, out_n, MUSE_VOCAB, MUSE_VOCAB, s->argmax, f->stream));
        MUSE_LAUNCH(f, hipMemcpyAsync(argmax, s->argmax, (size_t)out_n * sizeof(int32_t),
                                      hipMemcpyDeviceToHost, f->stream));
    }
    if (logits != nullptr) {
        MUSE_LAUNCH(f, hipMemcpyAsync(logits, s->out_logits,
                                      (size_t)out_n * MUSE_VOCAB * sizeof(float),
                                      hipMemcpyDeviceToHost, f->stream));
    }
}

/*
 * Core trunk pass for `n` tokens (1..MUSE_PREFILL) already placed in `s->resid` (before embd_norm).
 * If `last_only` is true, computes logits/argmax only for token `n - 1`.
 */
static bool run_pass(struct rf_muse_forward *f, uint32_t n, bool last_only, bool defer_dflash,
                     float *logits, int32_t *argmax)
{
    const struct rf_muse_model *m = f->m;
    struct muse_scratch *s = &f->s;
    struct muse_sequence *q = f->sq;
    const uint32_t pos0 = q->pos;
    const bool use_f32 = muse_use_ref(f) || (n == 1 && !f->o.rewind && !f->o.drafter);

    f->n = n;

    MUSE_LAUNCH(f, rf_rms_norm(s->resid, nullptr, n, MUSE_HIDDEN, m->rms_eps, s->resid, f->stream));
    rf_muse_forward_trace(f, "embd_norm", -1, 0, s->resid, MUSE_HIDDEN);

    float *df_features = nullptr;
    if (muse_dflash_active(f)) {
        df_features = defer_dflash ? q->df_pending : s->df.features;
    }

    for (uint32_t il = 0; il < RF_MUSE_LAYERS && q->ok; il++) {
        run_layer(f, il, pos0, n, df_features, il > 0 && f->o.trace == nullptr);
    }

    if (f->o.trace != nullptr) {
        MUSE_LAUNCH(
            f, rf_rms_norm(s->resid, m->output_norm, n, MUSE_HIDDEN, m->rms_eps, s->xn, f->stream));
        rf_muse_forward_trace(f, "result_norm", -1, 0, s->xn, MUSE_HIDDEN);
    }

    if ((logits != nullptr || argmax != nullptr || f->o.trace != nullptr) && q->ok) {
        run_output_head(f, n, last_only, use_f32, logits, argmax);
    }

    if (muse_dflash_active(f) && !defer_dflash && q->ok) {
        rf_muse_dflash_inject_buf(f, s->df.features, pos0, n);
        q->df_injected = pos0 + n;
    }

    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!q->ok) {
        return false;
    }
    q->pos = pos0 + n;
    return true;
}

bool rf_muse_forward_batch(struct rf_muse_forward *f, const int32_t *tokens, uint32_t n,
                           float *logits, int32_t *argmax)
{
    if (f == nullptr || !f->sq->ok || tokens == nullptr || n == 0 || n > MUSE_BATCH) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    if (q->pos > f->o.max_context - n) {
        return false;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= MUSE_VOCAB) {
            return false;
        }
    }
    if (!rf_muse_ensure_kv(f, q->pos + n)) {
        return false;
    }
    if (muse_dflash_active(f)) {
        rf_muse_dflash_flush(f);
        if (!q->ok) {
            return false;
        }
        for (uint32_t i = 0; i < n; i++) {
            q->tokens[q->pos + i] = tokens[i];
            rf_muse_active_note(q, tokens[i]);
        }
    }
    const uint32_t pos0 = q->pos;
    rf_muse_forward_gather(f, tokens, n, f->s.resid);
    const bool defer_df = muse_dflash_active(f) && f->o.trace == nullptr;
    if (!run_pass(f, n, false, defer_df, logits, argmax)) {
        return false;
    }
    q->rewindable = f->o.rewind;
    q->last_pos = pos0;
    q->last_n = n;
    return true;
}

bool rf_muse_forward_token(struct rf_muse_forward *f, int32_t token, float *logits, int32_t *argmax)
{
    return rf_muse_forward_batch(f, &token, 1, logits, argmax);
}

static void run_layer_step_batch(struct rf_muse_forward *f, uint32_t il,
                                 const struct rf_muse_batch_slot *slots, const uint32_t *offs,
                                 const uint32_t *pos0s, uint32_t n_slots, uint32_t total,
                                 float *df_features, bool xn_ready)
{
    const struct rf_muse_model *m = f->m;
    const struct rf_muse_layer *ly = &m->layers[il];
    struct muse_scratch *s = &f->s;
    const bool ref = muse_use_ref(f);
    const bool plain_nvfp4_t1 = !ref && total == 1 && !f->o.rewind && !f->o.drafter;
    const bool use_f32 = ref || plain_nvfp4_t1;

    if (df_features != nullptr) {
        rf_muse_dflash_capture(f, (int)il, df_features);
    }
    if (!xn_ready) {
        MUSE_LAUNCH(f, rf_rms_norm(s->resid, ly->attn_norm, total, MUSE_HIDDEN, m->rms_eps, s->xn,
                                   f->stream));
        if (!use_f32) {
            MUSE_LAUNCH(f, rf_to_f16(s->xn, MUSE_HIDDEN, total, MUSE_HIDDEN, s->xn16, MUSE_HIDDEN,
                                     f->stream));
        }
    }
    project_qkvg(f, ly, total, use_f32);

    const float attn_scale = 1.0f / sqrtf((float)RF_MUSE_HEAD_DIM);
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        if (!f->sq->ok) {
            continue;
        }
        const struct muse_layer_kv kv = resolve_layer_kv(f, ly);
        const struct rf_muse_qk_rope_args qkr = {
            .q = s->q + (size_t)offs[b] * MUSE_Q,
            .k = s->k + (size_t)offs[b] * MUSE_KV,
            .v = s->v + (size_t)offs[b] * MUSE_KV,
            .q_norm = ly->attn_q_norm,
            .k_norm = ly->attn_k_norm,
            .q16 = ref ? nullptr : s->q16 + (size_t)offs[b] * MUSE_Q,
            .q_f32 = ref ? s->q + (size_t)offs[b] * MUSE_Q : nullptr,
            .k_f32 = nullptr,
            .k_cache = kv.k,
            .v_cache = kv.v,
            .k_cache_q4 = kv.k_q4,
            .v_cache_q4 = kv.v_q4,
            .tokens = slots[b].n,
            .pos0 = pos0s[b],
            .ring_cap = kv.ring_cap,
            .kv_offset = kv.prefix_len,
            .eps = m->rms_eps,
            .rope_theta = ly->is_swa ? m->rope_base : 0.0f,
            .attn_scale = attn_scale,
            .neox_rope = m->neox_rope,
        };
        MUSE_LAUNCH(f, rf_muse_qk_norm_rope(&qkr, f->stream));
        run_layer_gqa(f, ly, kv.k, kv.v, kv.k_q4, kv.v_q4, kv.k_pfx, kv.v_pfx, kv.k_pfx_q4,
                      kv.v_pfx_q4, kv.prefix_len, offs[b], pos0s[b], slots[b].n, kv.window,
                      kv.ring_cap, attn_scale);
    }
    f->sq = &f->seqs[slots[0].seq];

    MUSE_LAUNCH(f, rf_muse_attn_gate(s->attn, s->gate, total * MUSE_Q, use_f32 ? s->gated : nullptr,
                                     use_f32 ? nullptr : s->gated16, f->stream));
    rf_muse_forward_linear(f, &ly->wo, use_f32 ? s->gated : nullptr, use_f32 ? nullptr : s->gated16,
                           total, s->sub_out, nullptr, 0);
    run_post_add_pre(f, ly->attn_post_norm, ly->ffn_norm, total, use_f32, "attn_post_norm",
                     "ffn_inp", "ffn_norm", (int)il);
    run_layer_ffn(f, ly, total, ref, plain_nvfp4_t1);
    const float *next_w = il + 1 < RF_MUSE_LAYERS ? m->layers[il + 1].attn_norm : m->output_norm;
    run_post_add_pre(f, ly->ffn_post_norm, next_w, total, use_f32, "ffn_post_norm", "l_out",
                     nullptr, (int)il);
}

static bool validate_muse_step_batch(const struct rf_muse_forward *f,
                                     const struct rf_muse_batch_slot *slots, uint32_t n_slots,
                                     int32_t *all_tokens, uint32_t *offs, uint32_t *pos0s,
                                     uint32_t *total_out, bool *any_logits, bool *any_argmax)
{
    uint32_t total = 0;
    for (uint32_t b = 0; b < n_slots; b++) {
        if (slots[b].seq >= f->n_seqs || slots[b].tokens == nullptr || slots[b].n == 0 ||
            slots[b].n > MUSE_BATCH - total) {
            return false;
        }
        for (uint32_t j = 0; j < b; j++) {
            if (slots[j].seq == slots[b].seq) {
                return false;
            }
        }
        const struct muse_sequence *q = &f->seqs[slots[b].seq];
        if (!q->ok || q->pos > f->o.max_context - slots[b].n) {
            return false;
        }
        for (uint32_t i = 0; i < slots[b].n; i++) {
            if (slots[b].tokens[i] < 0 || slots[b].tokens[i] >= MUSE_VOCAB) {
                return false;
            }
            all_tokens[total + i] = slots[b].tokens[i];
        }
        offs[b] = total;
        pos0s[b] = q->pos;
        total += slots[b].n;
        *any_logits = *any_logits || slots[b].logits != nullptr;
        *any_argmax = *any_argmax || slots[b].argmax != nullptr;
    }
    *total_out = total;
    return true;
}

static bool prepare_muse_step_batch(struct rf_muse_forward *f,
                                    const struct rf_muse_batch_slot *slots, const uint32_t *pos0s,
                                    uint32_t n_slots)
{
    for (uint32_t b = 0; b < n_slots; b++) {
        f->sq = &f->seqs[slots[b].seq];
        if (!rf_muse_ensure_kv(f, pos0s[b] + slots[b].n)) {
            return false;
        }
        if (muse_dflash_active(f)) {
            rf_muse_dflash_flush(f);
            if (!f->sq->ok) {
                return false;
            }
            for (uint32_t i = 0; i < slots[b].n; i++) {
                f->sq->tokens[pos0s[b] + i] = slots[b].tokens[i];
                rf_muse_active_note(f->sq, slots[b].tokens[i]);
            }
        }
    }
    return true;
}

static void output_muse_step_batch(struct rf_muse_forward *f,
                                   const struct rf_muse_batch_slot *slots, const uint32_t *offs,
                                   uint32_t n_slots, uint32_t total, bool any_logits,
                                   bool any_argmax)
{
    const bool use_f32 = muse_use_ref(f);
    if (f->o.trace != nullptr) {
        MUSE_LAUNCH(f, rf_rms_norm(f->s.resid, f->m->output_norm, total, MUSE_HIDDEN, f->m->rms_eps,
                                   f->s.xn, f->stream));
    }
    if ((any_logits || any_argmax) && f->sq->ok) {
        rf_muse_forward_linear(f, &f->m->output, use_f32 ? f->s.xn : nullptr,
                               use_f32 ? nullptr : f->s.xn16, total, f->s.out_logits, nullptr, 0);
        MUSE_LAUNCH(f, rf_muse_logit_scale_cap(f->s.out_logits, (size_t)total * MUSE_VOCAB,
                                               f->m->logit_scale, f->m->final_logit_softcap,
                                               f->stream));
        if (any_argmax) {
            MUSE_LAUNCH(f, rf_argmax_rows(f->s.out_logits, total, MUSE_VOCAB, MUSE_VOCAB,
                                          f->s.argmax, f->stream));
        }
        for (uint32_t b = 0; b < n_slots; b++) {
            if (slots[b].logits != nullptr) {
                MUSE_LAUNCH(f, hipMemcpyAsync(slots[b].logits,
                                              f->s.out_logits + (size_t)offs[b] * MUSE_VOCAB,
                                              (size_t)slots[b].n * MUSE_VOCAB * sizeof(float),
                                              hipMemcpyDeviceToHost, f->stream));
            }
            if (slots[b].argmax != nullptr) {
                MUSE_LAUNCH(f, hipMemcpyAsync(slots[b].argmax, f->s.argmax + offs[b],
                                              (size_t)slots[b].n * sizeof(int32_t),
                                              hipMemcpyDeviceToHost, f->stream));
            }
        }
    }
    if (muse_dflash_active(f) && f->sq->ok) {
        for (uint32_t b = 0; b < n_slots; b++) {
            const struct muse_sequence *q = &f->seqs[slots[b].seq];
            MUSE_LAUNCH(f,
                        hipMemcpyAsync(q->df_pending,
                                       f->s.df.features + (size_t)offs[b] * RF_MUSE_DFLASH_FEATURES,
                                       (size_t)slots[b].n * RF_MUSE_DFLASH_FEATURES * sizeof(float),
                                       hipMemcpyDeviceToDevice, f->stream));
        }
    }
}

bool rf_muse_forward_step_batch(struct rf_muse_forward *f, const struct rf_muse_batch_slot *slots,
                                uint32_t n_slots)
{
    if (f == nullptr || slots == nullptr || n_slots == 0 || n_slots > MUSE_BATCH) {
        return false;
    }
    struct muse_sequence *const prev_sq = f->sq;
    if (n_slots == 1) {
        if (slots[0].seq >= f->n_seqs) {
            return false;
        }
        f->sq = &f->seqs[slots[0].seq];
        const bool ok =
            rf_muse_forward_batch(f, slots[0].tokens, slots[0].n, slots[0].logits, slots[0].argmax);
        f->sq = prev_sq;
        return ok;
    }

    int32_t all_tokens[MUSE_BATCH] = {0};
    uint32_t offs[MUSE_BATCH];
    uint32_t pos0s[MUSE_BATCH];
    uint32_t total = 0;
    bool any_logits = false;
    bool any_argmax = false;
    if (!validate_muse_step_batch(f, slots, n_slots, all_tokens, offs, pos0s, &total, &any_logits,
                                  &any_argmax) ||
        !prepare_muse_step_batch(f, slots, pos0s, n_slots)) {
        f->sq = prev_sq;
        return false;
    }

    f->sq = &f->seqs[slots[0].seq];
    f->n = total;
    rf_muse_forward_gather(f, all_tokens, total, f->s.resid);
    MUSE_LAUNCH(f, rf_rms_norm(f->s.resid, nullptr, total, MUSE_HIDDEN, f->m->rms_eps, f->s.resid,
                               f->stream));

    float *df_features = muse_dflash_active(f) ? f->s.df.features : nullptr;
    for (uint32_t il = 0; il < RF_MUSE_LAYERS && f->sq->ok; il++) {
        run_layer_step_batch(f, il, slots, offs, pos0s, n_slots, total, df_features,
                             il > 0 && f->o.trace == nullptr);
    }
    output_muse_step_batch(f, slots, offs, n_slots, total, any_logits, any_argmax);

    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    bool all_ok = true;
    for (uint32_t b = 0; b < n_slots; b++) {
        all_ok = all_ok && f->seqs[slots[b].seq].ok;
    }
    for (uint32_t b = 0; b < n_slots; b++) {
        struct muse_sequence *q = &f->seqs[slots[b].seq];
        if (all_ok) {
            q->pos = pos0s[b] + slots[b].n;
            q->rewindable = f->o.rewind;
            q->last_pos = pos0s[b];
            q->last_n = slots[b].n;
        } else {
            q->ok = false;
        }
    }
    f->sq = prev_sq;
    return all_ok;
}

static bool muse_forward_prefill(struct rf_muse_forward *f, const int32_t *tokens, uint32_t n,
                                 float *logits, int32_t *argmax)
{
    if (f == nullptr || !f->sq->ok || tokens == nullptr || n == 0 || n > MUSE_PREFILL) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    if (q->pos > f->o.max_context - n) {
        return false;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= MUSE_VOCAB) {
            return false;
        }
    }
    if (!rf_muse_ensure_kv(f, q->pos + n)) {
        return false;
    }
    if (muse_dflash_active(f)) {
        rf_muse_dflash_flush(f);
        if (!q->ok) {
            return false;
        }
        for (uint32_t i = 0; i < n; i++) {
            q->tokens[q->pos + i] = tokens[i];
            rf_muse_active_note(q, tokens[i]);
        }
    }
    q->rewindable = false;
    rf_muse_forward_gather(f, tokens, n, f->s.resid);
    return run_pass(f, n, true, false, logits, argmax);
}

bool rf_muse_forward_prompt(struct rf_muse_forward *f, const int32_t *tokens, size_t n,
                            float *logits, int32_t *argmax)
{
    if (f == nullptr || tokens == nullptr || n == 0) {
        return false;
    }
    size_t off = 0;
    while (off < n) {
        const size_t rem = n - off;
        const uint32_t chunk = rem > MUSE_PREFILL ? MUSE_PREFILL : (uint32_t)rem;
        const bool is_last = off + chunk == n;
        if (!muse_forward_prefill(f, tokens + off, chunk, is_last ? logits : nullptr,
                                  is_last ? argmax : nullptr)) {
            return false;
        }
        off += chunk;
    }
    return true;
}

bool rf_muse_forward_embd(struct rf_muse_forward *f, const float *embd, size_t n, float *logits,
                          int32_t *argmax)
{
    if (f == nullptr || !f->sq->ok || embd == nullptr || n == 0) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    if (n > (size_t)(f->o.max_context - q->pos)) {
        return false;
    }
    if (!rf_muse_ensure_kv(f, q->pos + (uint32_t)n)) {
        return false;
    }
    if (muse_dflash_active(f)) {
        rf_muse_dflash_flush(f);
        if (!q->ok) {
            return false;
        }
    }
    q->rewindable = false;
    size_t off = 0;
    while (off < n) {
        const size_t rem = n - off;
        const uint32_t chunk = rem > MUSE_PREFILL ? MUSE_PREFILL : (uint32_t)rem;
        const bool is_last = off + chunk == n;
        MUSE_LAUNCH(f, hipMemcpyAsync(f->s.resid, embd + off * MUSE_HIDDEN,
                                      (size_t)chunk * MUSE_HIDDEN * sizeof(float),
                                      hipMemcpyHostToDevice, f->stream));
        if (!run_pass(f, chunk, true, false, is_last ? logits : nullptr,
                      is_last ? argmax : nullptr)) {
            return false;
        }
        off += chunk;
    }
    return true;
}

bool rf_muse_forward_rewind(struct rf_muse_forward *f, uint32_t keep)
{
    if (f == nullptr || !f->sq->ok || !f->o.rewind || !f->sq->rewindable) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    if (keep == 0 || keep > q->last_n) {
        return false;
    }
    /* Zero-copy rewind: SWA rings have capacity 2064 = 2048 + 16, Global KV is linear, and
     * DFlash-2 features are still in q->df_pending (not yet injected). */
    q->pos = q->last_pos + keep;
    q->last_n = keep;
    return true;
}

static bool muse_draft_args_ok(const struct rf_muse_forward *f, int32_t next, uint32_t n,
                               float p_min, const int32_t *drafts, const uint32_t *made)
{
    return f != nullptr && f->sq->ok && muse_dflash_active(f) && f->sq->pos > 0 && next >= 0 &&
           next < MUSE_VOCAB && n > 0 && n <= RF_MUSE_DRAFT_MAX && drafts != nullptr &&
           made != nullptr && (p_min >= 0.0f && p_min <= 1.0f);
}

bool rf_muse_forward_draft(struct rf_muse_forward *f, int32_t next, uint32_t n, float p_min,
                           int32_t *drafts, uint32_t *made)
{
    if (!muse_draft_args_ok(f, next, n, p_min, drafts, made)) {
        return false;
    }
    *made = 0;
    return rf_muse_dflash_draft(f, next, n, p_min, nullptr, nullptr, nullptr, drafts, nullptr,
                                made);
}

bool rf_muse_forward_draft_sample(struct rf_muse_forward *f, int32_t next, uint32_t n, float p_min,
                                  const struct rf_sample_params *sp, rf_uniform_fn uniform,
                                  void *rng_ctx, int32_t *drafts, struct rf_draft_dist *dists,
                                  uint32_t *made)
{
    if (!muse_draft_args_ok(f, next, n, p_min, drafts, made) || sp == nullptr ||
        uniform == nullptr || dists == nullptr) {
        return false;
    }
    *made = 0;
    return rf_muse_dflash_draft(f, next, n, p_min, sp, uniform, rng_ctx, drafts, dists, made);
}

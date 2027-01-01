/*
 * The forward pass's setup and states (rf_qwen4_forward.h): its device memory carved into a
 * sequence's state, the snapshots and the scratch; creating and freeing it; switching, saving,
 * restoring and cloning sequences. The pass itself is rf_qwen4_forward.c.
 */
#include "rf_qwen4_forward.h"
#include "rf_qwen4_forward_internal.h"

#include "rf_carver.h"

#include "rf_dflash_ops.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_kvcache.h"
#include "rf_ops.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash.h"
#include "rf_qwen4_ops.h"
#include "rf_screen.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FLOATS(c, n) ((float *)rf_carve((c), (size_t)(n) * sizeof(float)))

enum {
    KV_INIT_CAP = 4096 /* initial per-sequence KV rows; doubles up to max_context on demand */
};

static uint32_t initial_kv_cap(uint32_t max_context)
{
    return max_context < KV_INIT_CAP ? max_context : KV_INIT_CAP;
}

static void carve_state(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (!f->m->layers[il].attention) {
            f->sq->conv_history[il] = FLOATS(c, (size_t)CONV_STATE * f->slots);
            f->sq->ssm_state[il] = FLOATS(c, (size_t)SSM_STATE * f->slots);
        }
    }
    f->sq->ple_history = FLOATS(c, (size_t)WIDTH * RF_QWEN4_PLE_HISTORY * f->slots);
    if (mtp_drafts(f)) {
        f->sq->h_rows = FLOATS(c, (size_t)WIDTH * (PREFILL + 1));
    }
}

static void carve_kv_slab(const struct rf_qwen4_forward *f, struct qwen4_kv_slab *slab,
                          uint32_t cap, struct rf_carver *c)
{
    const bool q4 = qwen4_kv_q4(f);
    const size_t kv_bytes = (size_t)cap * qwen4_kv_row_bytes(f);
    const size_t pools = (size_t)cap / RF_QWEN4_KPOOL + 1;
    const size_t pool_elem = q4 ? sizeof(int8_t) : sizeof(uint16_t);
    const int layers = mtp_drafts(f) ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (f->m->layers[il].attention) {
            slab->k_cache[il] = rf_carve(c, kv_bytes);
            slab->v_cache[il] = rf_carve(c, kv_bytes);
            slab->idx_raw[il] = rf_carve(c, (size_t)cap * IDX_DIM * sizeof(uint16_t));
            slab->idx_pooled[il] = rf_carve(c, pools * IDX_DIM * pool_elem);
            slab->idx_pooled_scale[il] = q4 ? FLOATS(c, pools) : nullptr;
        }
    }
    if (dflash_drafts(f)) {
        const size_t rows = (size_t)cap + RF_QWEN4_DFLASH_BLOCK;
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            slab->df_k[il] = rf_carve(c, rows * RF_QWEN4_DFLASH_KV * sizeof(uint16_t));
            slab->df_v[il] = rf_carve(c, rows * RF_QWEN4_DFLASH_KV * sizeof(uint16_t));
        }
    }
}

static struct qwen4_kv_slab *slab_alloc(const struct rf_qwen4_forward *f, uint32_t cap)
{
    struct qwen4_kv_slab *slab = calloc(1, sizeof *slab);
    if (slab == nullptr) {
        return nullptr;
    }
    struct rf_carver count = {0};
    carve_kv_slab(f, slab, cap, &count);
    void *block = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&block, count.used))) {
        free(slab);
        return nullptr;
    }
    struct rf_carver c = {.base = block};
    carve_kv_slab(f, slab, cap, &c);
    slab->block = block;
    slab->cap = cap;
    slab->refcount = 1;
    return slab;
}

static void slab_release(struct qwen4_kv_slab *slab)
{
    if (slab == nullptr) {
        return;
    }
    if (--slab->refcount == 0) {
        if (slab->block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(slab->block));
        }
        free(slab);
    }
}

/* Copies KV/indexer/DFlash2 rows [src_off .. src_off + rows) into dst at dst_off.
 * src_off and dst_off must be multiples of RF_QWEN4_KPOOL when pooled rows are copied. */
static void copy_slab_range(struct rf_qwen4_forward *f, struct qwen4_kv_slab *dst, uint32_t dst_off,
                            const struct qwen4_kv_slab *src, uint32_t src_off, uint32_t n_main,
                            uint32_t n_mtp)
{
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    const bool q4 = qwen4_kv_q4(f);
    const size_t rb = qwen4_kv_row_bytes(f);
    const size_t pool_row = (size_t)IDX_DIM * (q4 ? sizeof(int8_t) : sizeof(uint16_t));
    const uint32_t dst_poff = dst_off / RF_QWEN4_KPOOL;
    const uint32_t src_poff = src_off / RF_QWEN4_KPOOL;
    const int layers = mtp_drafts(f) ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (!f->m->layers[il].attention) {
            continue;
        }
        const uint32_t rows = il == MTP ? n_mtp : n_main;
        if (rows == 0) {
            continue;
        }
        const size_t kv_bytes = (size_t)rows * rb;
        LAUNCH(f, hipMemcpyAsync((uint8_t *)dst->k_cache[il] + (size_t)dst_off * rb,
                                 (const uint8_t *)src->k_cache[il] + (size_t)src_off * rb, kv_bytes,
                                 kind, f->stream));
        LAUNCH(f, hipMemcpyAsync((uint8_t *)dst->v_cache[il] + (size_t)dst_off * rb,
                                 (const uint8_t *)src->v_cache[il] + (size_t)src_off * rb, kv_bytes,
                                 kind, f->stream));
        LAUNCH(f, hipMemcpyAsync(dst->idx_raw[il] + (size_t)dst_off * IDX_DIM,
                                 src->idx_raw[il] + (size_t)src_off * IDX_DIM,
                                 (size_t)rows * IDX_DIM * sizeof(uint16_t), kind, f->stream));
        const uint32_t pools = rows / RF_QWEN4_KPOOL;
        if (pools > 0) {
            LAUNCH(f, hipMemcpyAsync((uint8_t *)dst->idx_pooled[il] + (size_t)dst_poff * pool_row,
                                     (const uint8_t *)src->idx_pooled[il] +
                                         (size_t)src_poff * pool_row,
                                     (size_t)pools * pool_row, kind, f->stream));
            if (q4) {
                LAUNCH(f, hipMemcpyAsync(dst->idx_pooled_scale[il] + dst_poff,
                                         src->idx_pooled_scale[il] + src_poff,
                                         (size_t)pools * sizeof(float), kind, f->stream));
            }
        }
    }
    if (dflash_drafts(f) && n_main > 0) {
        const size_t df_bytes = (size_t)n_main * RF_QWEN4_DFLASH_KV * sizeof(uint16_t);
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            LAUNCH(f, hipMemcpyAsync(dst->df_k[il] + (size_t)dst_off * RF_QWEN4_DFLASH_KV,
                                     src->df_k[il] + (size_t)src_off * RF_QWEN4_DFLASH_KV, df_bytes,
                                     kind, f->stream));
            LAUNCH(f, hipMemcpyAsync(dst->df_v[il] + (size_t)dst_off * RF_QWEN4_DFLASH_KV,
                                     src->df_v[il] + (size_t)src_off * RF_QWEN4_DFLASH_KV, df_bytes,
                                     kind, f->stream));
        }
    }
}

bool rf_qwen4_ensure_kv(struct rf_qwen4_forward *f, uint32_t need)
{
    struct sequence *q = f->sq;
    if (!q->ok) {
        return false;
    }
    if (need > f->o.max_context) {
        return false;
    }
    const uint32_t tail_need = need > q->prefix_len ? need - q->prefix_len : 0U;
    const uint32_t min_cap = tail_need > 0 ? tail_need : 1U;
    if (q->kv != nullptr && min_cap <= q->kv->cap) {
        return true;
    }
    const uint32_t max_tail = f->o.max_context - q->prefix_len;
    uint32_t cap = q->kv != nullptr ? q->kv->cap : initial_kv_cap(f->o.max_context);
    if (cap > max_tail && max_tail > 0) {
        cap = max_tail;
    }
    while (cap < min_cap) {
        cap = cap <= max_tail / 2 ? cap * 2 : max_tail;
    }
    struct qwen4_kv_slab *next = slab_alloc(f, cap);
    if (next == nullptr) {
        q->ok = false;
        return false;
    }
    const uint32_t tail_main = q->pos > q->prefix_len ? q->pos - q->prefix_len : 0U;
    const uint32_t tail_mtp =
        mtp_drafts(f) && q->mpos > q->prefix_len ? q->mpos - q->prefix_len : 0U;
    if (q->kv != nullptr && (tail_main > 0 || tail_mtp > 0)) {
        copy_slab_range(f, next, 0, q->kv, 0, tail_main, tail_mtp);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
    if (!q->ok) {
        slab_release(next);
        return false;
    }
    slab_release(q->kv);
    q->kv = next;
    return true;
}

static void carve_snapshots(struct rf_qwen4_forward *f, struct rf_carver *c)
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
        if (mtp_drafts(f)) {
            sn->rows = FLOATS(c, (size_t)WIDTH * (RF_QWEN4_CATCH_UP + 1));
        }
    }
}

/* A DeltaNet block's own buffers (deltanet). */
static void carve_deltanet(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    struct scratch *s = &f->s;
    s->qkvz = FLOATS(c, SSM_QKVZ * PREFILL);
    s->conv = FLOATS(c, RF_QWEN4_SSM_QKV * PREFILL);
    /* q's rows and then k's (traced), or a token's q and k together (delta_rule) */
    s->q_l2 = FLOATS(c, 2 * SSM_HALF * PREFILL);
    s->k_l2 = s->q_l2 + (size_t)SSM_HALF * PREFILL;
    s->ba = FLOATS(c, 2 * RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->beta = FLOATS(c, RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->g = FLOATS(c, RF_QWEN4_SSM_V_HEADS * PREFILL);
    s->delta = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->normed = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->gated = FLOATS(c, RF_QWEN4_SSM_INNER * PREFILL);
    s->delta_wy = rf_carve(c, rf_qwen4_delta_wy_scratch_bytes(RF_QWEN4_SSM_V_HEADS));
}

/* An attention block's own (attention; the drafter's input borrows q_full). */
static void carve_attention(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    struct scratch *s = &f->s;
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
    s->idx_qk = f->m->is_exl3 ? FLOATS(c, (IDX_Q + IDX_DIM) * PREFILL) : nullptr;
    s->pooled = FLOATS(c, IDX_DIM * PREFILL);
    s->idx_score = FLOATS(c, f->pools * PREFILL);
    s->pick = rf_carve(c, f->pools * PREFILL);
    s->visible = (uint32_t *)rf_carve(c, (size_t)VISIBLE * BATCH * sizeof(uint32_t));
}

/* The experts' own (moe). */
static void carve_moe(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    struct scratch *s = &f->s;
    s->logits = FLOATS(c, RF_QWEN4_EXPERTS * PREFILL);
    s->probs = FLOATS(c, RF_QWEN4_EXPERTS * PREFILL);
    s->weights = FLOATS(c, USED * PREFILL);
    s->ids = (int32_t *)rf_carve(c, (size_t)USED * PREFILL * sizeof(int32_t));
    s->e_gate = FLOATS(c, USED * FF * PREFILL);
    s->e_up = FLOATS(c, USED * FF * PREFILL);
    s->e_act = FLOATS(c, USED * FF * PREFILL);
    s->groups = f->m->is_exl3 ? rf_carve(c, sizeof(struct rf_moe_groups)) : nullptr;
    s->sorted = rf_carve(c, sizeof(struct rf_moe_sorted));
    s->e_act16 = rf_carve(c, (size_t)USED * FF * PREFILL * sizeof(uint16_t));
    s->exl3_moe_xh_g =
        f->m->is_exl3 ? rf_carve(c, (size_t)USED * HIDDEN * PREFILL * sizeof(uint16_t)) : nullptr;
    s->exl3_moe_xh_u =
        f->m->is_exl3 ? rf_carve(c, (size_t)USED * HIDDEN * PREFILL * sizeof(uint16_t)) : nullptr;
    s->e_down = FLOATS(c, USED * HIDDEN * PREFILL);
    s->moe = FLOATS(c, HIDDEN * PREFILL);
    s->s_gate = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_up = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_act = FLOATS(c, RF_QWEN4_SHARED_FF * PREFILL);
    s->s_down = FLOATS(c, HIDDEN * PREFILL);
    s->s_router = FLOATS(c, PREFILL);
}

/* The PLE's own (ple). */
static void carve_ple(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    struct scratch *s = &f->s;
    s->ple_emb = FLOATS(c, HIDDEN * PREFILL);
    s->ple_key = FLOATS(c, WIDTH * PREFILL);
    s->ple_value = FLOATS(c, HIDDEN * PREFILL);
    s->key_n = FLOATS(c, WIDTH * PREFILL);
    s->query_n = FLOATS(c, WIDTH * PREFILL);
    s->ple_gate = FLOATS(c, HC * PREFILL);
    s->ple_gated = FLOATS(c, WIDTH * PREFILL);
    s->ple_normed = FLOATS(c, WIDTH * PREFILL);
    s->ple_conv = FLOATS(c, WIDTH * PREFILL);
}

/* The DFlash2 drafter's (rf_qwen4_forward_dflash.c). */
static void carve_dflash(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    enum {
        BLOCK = RF_QWEN4_DFLASH_BLOCK,
        AFTER = RF_QWEN4_DFLASH_BLOCK - 1, /* the positions the selector picks for */
    };
    struct dflash_scratch *s = &f->s.df;
    s->features = FLOATS(c, (size_t)RF_QWEN4_DFLASH_FEATURES * PREFILL);
    s->g = FLOATS(c, HIDDEN * PREFILL);
    s->k = FLOATS(c, RF_QWEN4_DFLASH_KV * PREFILL);
    s->v = FLOATS(c, RF_QWEN4_DFLASH_KV * PREFILL);
    s->x = FLOATS(c, HIDDEN * BLOCK);
    s->xn = FLOATS(c, HIDDEN * BLOCK);
    s->coef = FLOATS(c, RF_QWEN4_DFLASH_COEF * BLOCK);
    s->conv = FLOATS(c, HIDDEN * BLOCK);
    s->q_full = FLOATS(c, RF_QWEN4_DFLASH_Q * BLOCK);
    s->q = FLOATS(c, RF_QWEN4_DFLASH_Q * BLOCK);
    s->attn = FLOATS(c, RF_QWEN4_DFLASH_Q * BLOCK);
    s->out = FLOATS(c, HIDDEN * BLOCK);
    s->ffn_inp = FLOATS(c, HIDDEN * BLOCK);
    s->gate = FLOATS(c, RF_QWEN4_DFLASH_FF * BLOCK);
    s->up = FLOATS(c, RF_QWEN4_DFLASH_FF * BLOCK);
    s->act = FLOATS(c, RF_QWEN4_DFLASH_FF * BLOCK);
    s->spans =
        FLOATS(c, rf_qwen4_attention_partial_floats(RF_QWEN4_DFLASH_HEADS, RF_QWEN4_DFLASH_HEAD_DIM,
                                                    BLOCK, RF_QWEN4_DFLASH_WINDOW));
    s->visible = (uint32_t *)rf_carve(c, (size_t)DFLASH_VISIBLE * BLOCK * sizeof(uint32_t));
    s->ids = (int32_t *)rf_carve(c, (size_t)RF_QWEN4_DFLASH_TOP_K * AFTER * sizeof(int32_t));
    s->unary = FLOATS(c, RF_QWEN4_DFLASH_TOP_K * AFTER);
    s->sel_gate = FLOATS(c, RF_QWEN4_DFLASH_RANK * AFTER);
    s->top = FLOATS(c, RF_TOP_K_SCRATCH * AFTER);
}

static void carve_scratch(struct rf_qwen4_forward *f, struct rf_carver *c)
{
    struct scratch *s = &f->s;
    s->rounded = FLOATS(c, ROUNDED_MAX);
    s->x16 = rf_carve(c, (size_t)ROUNDED_MAX * sizeof(uint16_t));
    s->hc_scale = FLOATS(c, HC * PREFILL);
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
    /*
     * What a block computes for itself is written and read within its function, and the
     * pass runs them one after another: the four kinds share one region, as large as the
     * largest (the PLE's). Apart they were 1.1 GiB of a pass's scratch at 2048 tokens.
     */
    static void (*const kinds[])(struct rf_qwen4_forward *, struct rf_carver *) = {
        carve_deltanet, carve_attention, carve_moe, carve_ple};
    const size_t shared = c->used;
    size_t end = shared;
    for (size_t i = 0; i < sizeof kinds / sizeof kinds[0]; i++) {
        c->used = shared;
        kinds[i](f, c);
        end = c->used > end ? c->used : end;
    }
    c->used = end;
    s->out_logits = FLOATS(c, (size_t)RF_QWEN4_VOCAB * BATCH);
    s->screen_scratch =
        f->m->has_screen ? rf_carve(c, rf_lm_screen_scratch_bytes(RF_QWEN4_VOCAB)) : nullptr;
    s->argmax = (int32_t *)rf_carve(c, BATCH * sizeof(int32_t));
    s->top_p = FLOATS(c, 1);
    s->top_parts = FLOATS(c, RF_TOP_PROB_SCRATCH);
    s->mpos = rf_carve(c, PREFILL * sizeof *s->mpos);
    s->pool_mpos = rf_carve(c, (PREFILL / RF_QWEN4_KPOOL + 2) * sizeof *s->pool_mpos);
    if (mtp_drafts(f)) {
        f->h_draft = FLOATS(c, WIDTH);
        s->mtp_top = FLOATS(c, RF_TOP_K_SCRATCH);
        s->mtp_ids = (int32_t *)rf_carve(c, RF_TOP_K_MAX * sizeof(int32_t));
        s->mtp_vals = FLOATS(c, RF_TOP_K_MAX);
    }
    if (dflash_drafts(f)) {
        carve_dflash(f, c);
    }
}

bool rf_qwen4_forward_reset(struct rf_qwen4_forward *f)
{
    /* a sequence a call failed on starts again here: nothing of it is kept */
    slab_release(f->sq->prefix_kv);
    f->sq->prefix_kv = nullptr;
    f->sq->prefix_len = 0;
    f->sq->ok = RF_HIP_CHECK(hipMemsetAsync(f->sq->state_block, 0, f->state_bytes, f->stream)) &&
                RF_HIP_CHECK(hipStreamSynchronize(f->stream));
    f->sq->pos = 0;
    f->sq->rope_pos = 0;
    f->sq->has_mrope = false;
    f->sq->mpos = 0;
    f->sq->slot = 0;
    f->sq->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) {
        f->sq->snaps[k].pos = UINT32_MAX;
    }
    return f->sq->ok;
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
    if (mtp_drafts(f)) { /* its rows from mpos - 1 to the position */
        const size_t rows = (size_t)(sn->pos - sn->mpos) + 1;
        LAUNCH(f, hipMemcpyAsync(to_snapshot ? sn->rows : q->h_rows,
                                 to_snapshot ? q->h_rows : sn->rows, rows * WIDTH * sizeof(float),
                                 kind, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
}

bool rf_qwen4_forward_save(struct rf_qwen4_forward *f, uint32_t snapshot)
{
    if (!f->sq->ok || !f->o.snapshot || snapshot >= RF_QWEN4_SNAPSHOTS) {
        return false;
    }
    struct snapshot *sn = &f->sq->snaps[snapshot];
    /* just after a draft the drafter holds the next position too, with a token that may not
     * be the one that comes: it goes on from the position, whose row 0 it still has */
    sn->pos = f->sq->pos;
    sn->rope_pos = f->sq->rope_pos;
    sn->has_mrope = f->sq->has_mrope;
    sn->mpos = f->sq->mpos > f->sq->pos ? f->sq->pos : f->sq->mpos;
    if (!mtp_drafts(f)) { /* no rows to keep: the DFlash2 drafter's state is its caches */
        sn->mpos = sn->pos;
    }
    if (sn->pos - sn->mpos > RF_QWEN4_CATCH_UP) { /* (never: a pass leaves no more waiting) */
        sn->pos = UINT32_MAX;
        return false;
    }
    copy_snapshot(f, sn, true);
    if (!f->sq->ok) {
        sn->pos = UINT32_MAX;
    }
    /* the snapshot is of the whole pass: a rewind after it would leave it holding tokens the
     * sequence no longer has */
    f->sq->rewindable = false;
    return f->sq->ok;
}

static bool trim_prefix_kv(struct rf_qwen4_forward *f, struct sequence *q, uint32_t pos,
                           uint32_t mpos)
{
    const uint32_t min_pos = mtp_drafts(f) && mpos < pos ? mpos : pos;
    if (min_pos >= q->prefix_len) {
        return true;
    }
    const uint32_t align = RF_QWEN4_PREFIX_ALIGN;
    const uint32_t new_pfx = (min_pos / align) * align;
    const uint32_t rem_main = pos - new_pfx;
    const uint32_t rem_mtp = mtp_drafts(f) ? mpos - new_pfx : 0U;
    const uint32_t rem_max = rem_main > rem_mtp ? rem_main : rem_mtp;
    if (rem_max > 0) {
        if (q->kv == nullptr || q->kv->cap < rem_max) {
            uint32_t cap = initial_kv_cap(f->o.max_context);
            if (cap < rem_max) {
                cap = rem_max;
            }
            struct qwen4_kv_slab *tail = slab_alloc(f, cap);
            if (tail == nullptr) {
                q->ok = false;
                return false;
            }
            slab_release(q->kv);
            q->kv = tail;
        }
        copy_slab_range(f, q->kv, 0, q->prefix_kv, new_pfx, rem_main, rem_mtp);
    }
    q->prefix_len = new_pfx;
    if (new_pfx == 0) {
        slab_release(q->prefix_kv);
        q->prefix_kv = nullptr;
    }
    return true;
}

bool rf_qwen4_forward_restore(struct rf_qwen4_forward *f, uint32_t snapshot)
{
    if (!f->sq->ok || snapshot >= RF_QWEN4_SNAPSHOTS) {
        return false;
    }
    struct sequence *q = f->sq;
    const struct snapshot *sn = &q->snaps[snapshot];
    if (sn->pos == UINT32_MAX || sn->pos > q->pos) {
        return false;
    }
    if (!trim_prefix_kv(f, q, sn->pos, sn->mpos)) {
        return false;
    }
    copy_snapshot(f, sn, false);
    q->pos = sn->pos;
    q->rope_pos = sn->rope_pos;
    q->has_mrope = sn->has_mrope;
    q->mpos = sn->mpos;
    q->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) { /* those after it are of what went */
        if (q->snaps[k].pos != UINT32_MAX && q->snaps[k].pos > q->pos) {
            q->snaps[k].pos = UINT32_MAX;
        }
    }
    return f->sq->ok;
}

uint32_t rf_qwen4_forward_saved(const struct rf_qwen4_forward *f, uint32_t snapshot)
{
    return snapshot < RF_QWEN4_SNAPSHOTS ? f->sq->snaps[snapshot].pos : UINT32_MAX;
}

static bool promote_src_prefix(struct rf_qwen4_forward *f, struct sequence *dst,
                               struct sequence *src, uint32_t src_mtp)
{
    const uint32_t align = RF_QWEN4_PREFIX_ALIGN;
    const uint32_t min_pos = mtp_drafts(f) && src_mtp < src->pos ? src_mtp : src->pos;
    if (src->prefix_len != 0 || min_pos < align) {
        return true;
    }
    const uint32_t shared = (min_pos / align) * align;
    const uint32_t rem_main = src->pos - shared;
    const uint32_t rem_mtp = mtp_drafts(f) && src_mtp > shared ? src_mtp - shared : 0U;
    const uint32_t rem_max = rem_main > rem_mtp ? rem_main : rem_mtp;
    uint32_t tail_cap = initial_kv_cap(f->o.max_context);
    if (tail_cap < rem_max) {
        tail_cap = rem_max;
    }
    struct qwen4_kv_slab *src_tail = slab_alloc(f, tail_cap);
    if (src_tail == nullptr) {
        dst->ok = false;
        return false;
    }
    if (rem_main > 0 || rem_mtp > 0) {
        copy_slab_range(f, src_tail, 0, src->kv, shared, rem_main, rem_mtp);
    }
    src->prefix_kv = src->kv;
    src->prefix_len = shared;
    src->kv = src_tail;
    return true;
}

/* Shares src's KV/QSA/DFlash2 prefix [0 .. shared) via refcounted qwen4_kv_slab (0-copy for
 * shared prefixes aligned to RF_QWEN4_PREFIX_ALIGN = 32) and copies only the short private tail
 * into dst->kv. */
static bool clone_kv_shared(struct rf_qwen4_forward *f, struct sequence *dst, struct sequence *src)
{
    slab_release(dst->prefix_kv);
    dst->prefix_kv = nullptr;
    dst->prefix_len = 0;

    const uint32_t src_mtp = mtp_drafts(f) ? src->mpos : 0U;
    if (src->pos == 0 && src_mtp == 0) {
        return true;
    }
    if (!promote_src_prefix(f, dst, src, src_mtp)) {
        return false;
    }
    if (src->prefix_len > 0) {
        dst->prefix_kv = src->prefix_kv;
        dst->prefix_kv->refcount++;
        dst->prefix_len = src->prefix_len;
    }
    const uint32_t tail_main = src->pos > dst->prefix_len ? src->pos - dst->prefix_len : 0U;
    const uint32_t tail_mtp = src_mtp > dst->prefix_len ? src_mtp - dst->prefix_len : 0U;
    const uint32_t need = src->pos > src_mtp ? src->pos : src_mtp;
    if (tail_main > 0 || tail_mtp > 0) {
        if (!rf_qwen4_ensure_kv(f, need)) {
            return false;
        }
        copy_slab_range(f, dst->kv, 0, src->kv, 0, tail_main, tail_mtp);
    }
    return true;
}

bool rf_qwen4_forward_clone(struct rf_qwen4_forward *f, uint32_t from)
{
    if (from >= f->n_seqs || !f->seqs[from].ok) {
        return false;
    }
    struct sequence *src = &f->seqs[from];
    struct sequence *dst = f->sq;
    if (src == dst) {
        return true;
    }
    if (mtp_drafts(f) && src->mpos < src->pos) {
        f->sq = src;
        rf_qwen4_mtp_catch_up(f);
        f->sq = dst;
        if (!src->ok) {
            return false;
        }
    }
    dst->ok = true; /* whatever a failed call left in it is written over */
    dst->pos = 0;
    dst->mpos = 0;
    if (!clone_kv_shared(f, dst, src)) {
        return false;
    }
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    LAUNCH(f, hipMemcpyAsync(dst->state_block, src->state_block, f->state_bytes, kind, f->stream));
    if (f->snap_bytes > 0) {
        LAUNCH(f, hipMemcpyAsync(dst->snap_block, src->snap_block, f->snap_bytes, kind, f->stream));
    }
    LAUNCH(f, hipStreamSynchronize(f->stream));
    memcpy(dst->tokens, src->tokens, (size_t)src->pos * sizeof *dst->tokens);
    memcpy(dst->slot_mpos, src->slot_mpos, (size_t)src->pos * sizeof *dst->slot_mpos);
    dst->pos = src->pos;
    dst->rope_pos = src->rope_pos;
    dst->has_mrope = src->has_mrope;
    dst->slot = src->slot;
    dst->mpos = src->mpos;
    dst->rewindable = false;
    for (int k = 0; k < RF_QWEN4_SNAPSHOTS; k++) {
        dst->snaps[k].pos = src->snaps[k].pos;
        dst->snaps[k].mpos = src->snaps[k].mpos;
        dst->snaps[k].rope_pos = src->snaps[k].rope_pos;
        dst->snaps[k].has_mrope = src->snaps[k].has_mrope;
    }
    return f->sq->ok;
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
    q->slot_mpos = calloc(f->o.max_context, sizeof *q->slot_mpos);
    if (q->tokens == nullptr || q->slot_mpos == nullptr ||
        !RF_HIP_CHECK(hipMalloc(&q->state_block, f->state_bytes))) {
        return false;
    }
    struct rf_carver state = {.base = q->state_block};
    carve_state(f, &state);
    q->ok = true;
    if (!rf_qwen4_ensure_kv(f, initial_kv_cap(f->o.max_context))) {
        return false;
    }
    if (f->o.snapshot) {
        if (!RF_HIP_CHECK(hipMalloc(&q->snap_block, f->snap_bytes))) {
            return false;
        }
        struct rf_carver snap = {.base = q->snap_block};
        carve_snapshots(f, &snap);
    }
    return rf_qwen4_forward_reset(f);
}

bool rf_qwen4_forward_create(const struct rf_qwen4_model *model,
                             const struct rf_qwen4_forward_options *options,
                             struct rf_qwen4_forward **out)
{
    if (options->max_context == 0 ||
        (options->drafter && model->mtp == nullptr && model->dflash == nullptr)) {
        return false;
    }
    struct rf_qwen4_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->screen_margin = NAN;
    f->pools = options->max_context / RF_QWEN4_KPOOL + 1;
    f->slots = options->rewind ? BATCH + 1 : 1;
    f->n_seqs = options->sequences > 0 ? options->sequences : 1;
    f->seqs = calloc(f->n_seqs, sizeof *f->seqs);
    if (f->seqs == nullptr) {
        free(f);
        return false;
    }
    f->sq = &f->seqs[0];
    struct rf_carver state = {0};
    carve_state(f, &state);
    f->state_bytes = state.used;
    if (options->snapshot) {
        struct rf_carver snap = {0};
        carve_snapshots(f, &snap);
        f->snap_bytes = snap.used;
    }
    struct rf_carver scratch = {0};
    carve_scratch(f, &scratch);
    bool ok = RF_HIP_CHECK(hipStreamCreate(&f->stream));
    f->stream_made = ok;
    ok = ok && RF_HIP_CHECK(hipMalloc(&f->scratch_block, scratch.used));
    if (ok) {
        scratch = (struct rf_carver){.base = f->scratch_block};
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
        slab_release(q->prefix_kv);
        slab_release(q->kv);
        if (q->snap_block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(q->snap_block));
        }
        free(q->tokens);
        free(q->slot_mpos);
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

struct qwen4_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t rope_pos;
    uint32_t has_mrope;
    uint32_t drafter_kind; /* 0: none, 1: MTP, 2: DFlash2 */
    uint32_t kv_q4;
};

static constexpr uint32_t qwen4_state_magic = 0x51344B56u; /* "Q4KV" */

static uint32_t qwen4_drafter_kind(const struct rf_qwen4_forward *f)
{
    if (mtp_drafts(f)) {
        return 1u;
    }
    if (dflash_drafts(f)) {
        return 2u;
    }
    return 0u;
}

static bool qwen4_io_device(struct rf_kvcache_io *io, void *ptr, size_t bytes, hipStream_t stream,
                            bool save)
{
    return save ? rf_gpu_save_device(io, ptr, bytes, stream)
                : rf_gpu_load_device(io, ptr, bytes, stream);
}

static bool qwen4_io_recurrent(struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                               struct sequence *q, uint32_t slot, bool save)
{
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (f->m->layers[il].attention) {
            continue;
        }
        float *conv = q->conv_history[il] + (size_t)slot * CONV_STATE;
        float *ssm = q->ssm_state[il] + (size_t)slot * SSM_STATE;
        if (!qwen4_io_device(io, conv, CONV_STATE * sizeof(float), f->stream, save) ||
            !qwen4_io_device(io, ssm, SSM_STATE * sizeof(float), f->stream, save)) {
            return false;
        }
    }
    const size_t ple_floats = (size_t)WIDTH * RF_QWEN4_PLE_HISTORY;
    float *ple = q->ple_history + (size_t)slot * ple_floats;
    return qwen4_io_device(io, ple, ple_floats * sizeof(float), f->stream, save);
}

static bool qwen4_save_split(struct rf_kvcache_io *io, const void *pfx_ptr, size_t pfx_bytes,
                             const void *tail_ptr, size_t tail_bytes, hipStream_t stream)
{
    if (pfx_bytes > 0 && !rf_gpu_save_device(io, pfx_ptr, pfx_bytes, stream)) {
        return false;
    }
    if (tail_bytes > 0 && !rf_gpu_save_device(io, tail_ptr, tail_bytes, stream)) {
        return false;
    }
    return true;
}

static bool qwen4_io_attn_layer(struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                                struct sequence *q, int il, uint32_t pos, bool save)
{
    const bool q4 = qwen4_kv_q4(f);
    const size_t rb = qwen4_kv_row_bytes(f);
    const size_t raw_rb = IDX_DIM * sizeof(uint16_t);
    const size_t pool_rb = (size_t)IDX_DIM * (q4 ? sizeof(int8_t) : sizeof(uint16_t));
    const uint32_t total_pools = pos / RF_QWEN4_KPOOL;
    if (!save) {
        bool ok =
            rf_gpu_load_device(io, q->kv->k_cache[il], (size_t)pos * rb, f->stream) &&
            rf_gpu_load_device(io, q->kv->v_cache[il], (size_t)pos * rb, f->stream) &&
            rf_gpu_load_device(io, q->kv->idx_raw[il], (size_t)pos * raw_rb, f->stream) &&
            rf_gpu_load_device(io, q->kv->idx_pooled[il], (size_t)total_pools * pool_rb, f->stream);
        if (ok && q4) {
            ok = rf_gpu_load_device(io, q->kv->idx_pooled_scale[il],
                                    (size_t)total_pools * sizeof(float), f->stream);
        }
        return ok;
    }
    const uint32_t pfx = q->prefix_len;
    const uint32_t rem = pos - pfx;
    const uint32_t pfx_pools = pfx / RF_QWEN4_KPOOL;
    const uint32_t rem_pools = total_pools - pfx_pools;
    const struct qwen4_kv_slab *p = q->prefix_kv;
    bool ok = qwen4_save_split(io, p != nullptr ? p->k_cache[il] : nullptr, (size_t)pfx * rb,
                               q->kv->k_cache[il], (size_t)rem * rb, f->stream) &&
              qwen4_save_split(io, p != nullptr ? p->v_cache[il] : nullptr, (size_t)pfx * rb,
                               q->kv->v_cache[il], (size_t)rem * rb, f->stream) &&
              qwen4_save_split(io, p != nullptr ? p->idx_raw[il] : nullptr, (size_t)pfx * raw_rb,
                               q->kv->idx_raw[il], (size_t)rem * raw_rb, f->stream) &&
              qwen4_save_split(io, p != nullptr ? p->idx_pooled[il] : nullptr,
                               (size_t)pfx_pools * pool_rb, q->kv->idx_pooled[il],
                               (size_t)rem_pools * pool_rb, f->stream);
    if (ok && q4) {
        ok = qwen4_save_split(io, p != nullptr ? p->idx_pooled_scale[il] : nullptr,
                              (size_t)pfx_pools * sizeof(float), q->kv->idx_pooled_scale[il],
                              (size_t)rem_pools * sizeof(float), f->stream);
    }
    return ok;
}

static bool qwen4_io_dflash(const struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                            const struct sequence *q, uint32_t pos, bool save)
{
    const size_t df_rb = (size_t)RF_QWEN4_DFLASH_KV * sizeof(uint16_t);
    const uint32_t pfx = save ? q->prefix_len : 0U;
    const uint32_t rem = pos - pfx;
    const struct qwen4_kv_slab *p = q->prefix_kv;
    for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
        const bool ok =
            save ? (qwen4_save_split(io, p != nullptr ? p->df_k[il] : nullptr, (size_t)pfx * df_rb,
                                     q->kv->df_k[il], (size_t)rem * df_rb, f->stream) &&
                    qwen4_save_split(io, p != nullptr ? p->df_v[il] : nullptr, (size_t)pfx * df_rb,
                                     q->kv->df_v[il], (size_t)rem * df_rb, f->stream))
                 : (rf_gpu_load_device(io, q->kv->df_k[il], (size_t)pos * df_rb, f->stream) &&
                    rf_gpu_load_device(io, q->kv->df_v[il], (size_t)pos * df_rb, f->stream));
        if (!ok) {
            return false;
        }
    }
    return true;
}

static bool qwen4_io_body(struct rf_qwen4_forward *f, struct rf_kvcache_io *io, struct sequence *q,
                          uint32_t pos, uint32_t slot, bool save)
{
    const size_t tok_bytes = (size_t)pos * sizeof *q->tokens;
    const size_t mpos_bytes = (size_t)pos * sizeof *q->slot_mpos;
    if (pos > 0) {
        const bool host_ok = save ? (rf_kvcache_write(io, q->tokens, tok_bytes) &&
                                     rf_kvcache_write(io, q->slot_mpos, mpos_bytes))
                                  : (rf_kvcache_read(io, q->tokens, tok_bytes) &&
                                     rf_kvcache_read(io, q->slot_mpos, mpos_bytes));
        if (!host_ok) {
            return false;
        }
    }
    if (!qwen4_io_recurrent(f, io, q, slot, save)) {
        return false;
    }
    for (int il = 0; il < RF_QWEN4_LAYERS; il++) {
        if (f->m->layers[il].attention && !qwen4_io_attn_layer(f, io, q, il, pos, save)) {
            return false;
        }
    }
    if (mtp_drafts(f)) {
        return qwen4_io_device(io, q->h_rows, WIDTH * sizeof(float), f->stream, save) &&
               qwen4_io_attn_layer(f, io, q, MTP, pos, save);
    }
    if (dflash_drafts(f)) {
        return qwen4_io_dflash(f, io, q, pos, save);
    }
    return true;
}

bool rf_qwen4_forward_save_state(struct rf_qwen4_forward *f, struct rf_kvcache_io *io)
{
    struct sequence *q = f->sq;
    if (!q->ok || io == nullptr) {
        return false;
    }
    if (mtp_drafts(f)) {
        rf_qwen4_mtp_catch_up(f);
        if (!q->ok) {
            return false;
        }
    }
    const struct qwen4_state_hdr hdr = {
        .magic = qwen4_state_magic,
        .version = 2u,
        .pos = q->pos,
        .rope_pos = q->rope_pos,
        .has_mrope = q->has_mrope ? 1u : 0u,
        .drafter_kind = qwen4_drafter_kind(f),
        .kv_q4 = qwen4_kv_q4(f) ? 1u : 0u,
    };
    return rf_kvcache_write(io, &hdr, sizeof hdr) && qwen4_io_body(f, io, q, q->pos, q->slot, true);
}

bool rf_qwen4_forward_load_state(struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                                 uint32_t *pos_out)
{
    if (io == nullptr || pos_out == nullptr) {
        return false;
    }
    struct qwen4_state_hdr hdr = {0};
    if (!rf_kvcache_read(io, &hdr, sizeof hdr) || hdr.magic != qwen4_state_magic ||
        hdr.version != 2u || hdr.pos > f->o.max_context ||
        hdr.drafter_kind != qwen4_drafter_kind(f) || hdr.kv_q4 != (qwen4_kv_q4(f) ? 1u : 0u)) {
        return false;
    }
    struct sequence *q = f->sq;
    if (!rf_qwen4_forward_reset(f) || (hdr.pos > 0 && !rf_qwen4_ensure_kv(f, hdr.pos))) {
        return false;
    }
    if (!qwen4_io_body(f, io, q, hdr.pos, 0u, false)) {
        (void)rf_qwen4_forward_reset(f);
        return false;
    }
    q->pos = hdr.pos;
    q->rope_pos = hdr.rope_pos;
    q->has_mrope = hdr.has_mrope != 0u;
    q->mpos = mtp_drafts(f) ? hdr.pos : 0u;
    q->slot = 0u;
    q->rewindable = false;
    *pos_out = hdr.pos;
    return true;
}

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

static void carve_kv(const struct rf_qwen4_forward *f, struct sequence *q, uint32_t cap,
                     struct rf_carver *c)
{
    const size_t kv = (size_t)cap * KV_WIDTH;
    const size_t pools = (size_t)cap / RF_QWEN4_KPOOL + 1;
    const int layers = mtp_drafts(f) ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (f->m->layers[il].attention) {
            q->k_cache[il] = rf_carve(c, kv * sizeof(uint16_t));
            q->v_cache[il] = rf_carve(c, kv * sizeof(uint16_t));
            q->idx_raw[il] = rf_carve(c, (size_t)cap * IDX_DIM * sizeof(uint16_t));
            q->idx_pooled[il] = rf_carve(c, pools * IDX_DIM * sizeof(uint16_t));
        }
    }
    if (dflash_drafts(f)) {
        const size_t rows = (size_t)cap + RF_QWEN4_DFLASH_BLOCK;
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            q->df_k[il] = rf_carve(c, rows * RF_QWEN4_DFLASH_KV * sizeof(uint16_t));
            q->df_v[il] = rf_carve(c, rows * RF_QWEN4_DFLASH_KV * sizeof(uint16_t));
        }
    }
}

/* Copies live KV/indexer/DFlash2 rows [0..n_main) (and [0..n_mtp) for MTP) from src to dst. */
static void copy_kv_rows(struct rf_qwen4_forward *f, struct sequence *dst,
                         const struct sequence *src, uint32_t n_main, uint32_t n_mtp)
{
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    const int layers = mtp_drafts(f) ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (!f->m->layers[il].attention) {
            continue;
        }
        const uint32_t rows = il == MTP ? n_mtp : n_main;
        if (rows == 0) {
            continue;
        }
        const size_t kv_bytes = (size_t)rows * KV_WIDTH * sizeof(uint16_t);
        LAUNCH(f, hipMemcpyAsync(dst->k_cache[il], src->k_cache[il], kv_bytes, kind, f->stream));
        LAUNCH(f, hipMemcpyAsync(dst->v_cache[il], src->v_cache[il], kv_bytes, kind, f->stream));
        LAUNCH(f, hipMemcpyAsync(dst->idx_raw[il], src->idx_raw[il],
                                 (size_t)rows * IDX_DIM * sizeof(uint16_t), kind, f->stream));
        const uint32_t pools = rows / RF_QWEN4_KPOOL;
        if (pools > 0) {
            LAUNCH(f, hipMemcpyAsync(dst->idx_pooled[il], src->idx_pooled[il],
                                     (size_t)pools * IDX_DIM * sizeof(uint16_t), kind, f->stream));
        }
    }
    if (dflash_drafts(f) && n_main > 0) {
        const size_t df_bytes = (size_t)n_main * RF_QWEN4_DFLASH_KV * sizeof(uint16_t);
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            LAUNCH(f, hipMemcpyAsync(dst->df_k[il], src->df_k[il], df_bytes, kind, f->stream));
            LAUNCH(f, hipMemcpyAsync(dst->df_v[il], src->df_v[il], df_bytes, kind, f->stream));
        }
    }
}

bool rf_qwen4_ensure_kv(struct rf_qwen4_forward *f, uint32_t need)
{
    struct sequence *q = f->sq;
    if (!q->ok) {
        return false;
    }
    if (need <= q->kv_cap) {
        return true;
    }
    if (need > f->o.max_context) {
        return false;
    }
    uint32_t cap = q->kv_cap > 0 ? q->kv_cap : initial_kv_cap(f->o.max_context);
    while (cap < need) {
        cap = cap <= f->o.max_context / 2 ? cap * 2 : f->o.max_context;
    }
    struct sequence next = {0};
    struct rf_carver count = {0};
    carve_kv(f, &next, cap, &count);
    void *block = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&block, count.used))) {
        q->ok = false;
        return false;
    }
    struct rf_carver c = {.base = block};
    carve_kv(f, &next, cap, &c);
    const uint32_t n_mtp = mtp_drafts(f) ? q->mpos : 0;
    if (q->kv_block != nullptr && (q->pos > 0 || n_mtp > 0)) {
        copy_kv_rows(f, &next, q, q->pos, n_mtp);
        LAUNCH(f, hipStreamSynchronize(f->stream));
    }
    if (!q->ok) {
        (void)RF_HIP_CHECK(hipFree(block));
        return false;
    }
    if (q->kv_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(q->kv_block));
    }
    q->kv_block = block;
    q->kv_cap = cap;
    const int layers = mtp_drafts(f) ? RF_QWEN4_LAYERS + 1 : RF_QWEN4_LAYERS;
    for (int il = 0; il < layers; il++) {
        if (f->m->layers[il].attention) {
            q->k_cache[il] = next.k_cache[il];
            q->v_cache[il] = next.v_cache[il];
            q->idx_raw[il] = next.idx_raw[il];
            q->idx_pooled[il] = next.idx_pooled[il];
        }
    }
    if (dflash_drafts(f)) {
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            q->df_k[il] = next.df_k[il];
            q->df_v[il] = next.df_v[il];
        }
    }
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
    dst->ok = true; /* whatever a failed call left in it is written over */
    dst->pos = 0;
    dst->mpos = 0;
    const uint32_t src_mtp = mtp_drafts(f) ? src->mpos : 0;
    const uint32_t need = src->pos > src_mtp ? src->pos : src_mtp;
    if (need > 0 && !rf_qwen4_ensure_kv(f, need)) {
        return false;
    }
    const hipMemcpyKind kind = hipMemcpyDeviceToDevice;
    LAUNCH(f, hipMemcpyAsync(dst->state_block, src->state_block, f->state_bytes, kind, f->stream));
    copy_kv_rows(f, dst, src, src->pos, src_mtp);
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
        if (q->kv_block != nullptr) {
            (void)RF_HIP_CHECK(hipFree(q->kv_block));
        }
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

static bool qwen4_io_attn_layer(struct rf_qwen4_forward *f, struct rf_kvcache_io *io,
                                struct sequence *q, int il, uint32_t pos, bool save)
{
    const size_t kv_bytes = (size_t)pos * KV_WIDTH * sizeof(uint16_t);
    const size_t idx_bytes = (size_t)pos * IDX_DIM * sizeof(uint16_t);
    const size_t pool_bytes = (size_t)(pos / RF_QWEN4_KPOOL) * IDX_DIM * sizeof(uint16_t);
    return qwen4_io_device(io, q->k_cache[il], kv_bytes, f->stream, save) &&
           qwen4_io_device(io, q->v_cache[il], kv_bytes, f->stream, save) &&
           qwen4_io_device(io, q->idx_raw[il], idx_bytes, f->stream, save) &&
           qwen4_io_device(io, q->idx_pooled[il], pool_bytes, f->stream, save);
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
        if (!qwen4_io_device(io, q->h_rows, WIDTH * sizeof(float), f->stream, save) ||
            !qwen4_io_attn_layer(f, io, q, MTP, pos, save)) {
            return false;
        }
    } else if (dflash_drafts(f)) {
        const size_t df_bytes = (size_t)pos * RF_QWEN4_DFLASH_KV * sizeof(uint16_t);
        for (int il = 0; il < RF_QWEN4_DFLASH_LAYERS; il++) {
            if (!qwen4_io_device(io, q->df_k[il], df_bytes, f->stream, save) ||
                !qwen4_io_device(io, q->df_v[il], df_bytes, f->stream, save)) {
                return false;
            }
        }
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
        .version = 1u,
        .pos = q->pos,
        .rope_pos = q->rope_pos,
        .has_mrope = q->has_mrope ? 1u : 0u,
        .drafter_kind = qwen4_drafter_kind(f),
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
        hdr.version != 1u || hdr.pos > f->o.max_context ||
        hdr.drafter_kind != qwen4_drafter_kind(f)) {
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

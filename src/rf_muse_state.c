/*
 * Muse Glimmer forward pass setup, memory carving, grow-on-demand Global KV, fixed SWA rings,
 * snapshots, cloning, and active-token tracking for the pruned draft head.
 */
#include "rf_muse_forward.h"
#include "rf_muse_forward_internal.h"

#include "rf_carver.h"
#include "rf_dflash_ops.h"
#include "rf_gpu.h"
#include "rf_kvcache.h"
#include "rf_muse.h"
#include "rf_muse_dflash.h"
#include "rf_muse_ops.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FLOATS(c, n) ((float *)rf_carve((c), (size_t)(n) * sizeof(float)))
#define U16S(c, n) ((uint16_t *)rf_carve((c), (size_t)(n) * sizeof(uint16_t)))

enum {
    KV_INIT_CAP = 4096,
    SEEN_BYTES = (MUSE_VOCAB - MUSE_PRUNED_BASE + 7) / 8,
};

static uint32_t initial_kv_cap(uint32_t max_context)
{
    return max_context < KV_INIT_CAP ? max_context : KV_INIT_CAP;
}

static uint32_t pick_global_kps(uint32_t max_context)
{
    uint32_t kps = 128;
    while (kps < 4096 && (max_context + kps - 1) / kps > 64) {
        kps *= 2;
    }
    return kps;
}

static void rf_muse_active_reset(struct muse_sequence *q)
{
    if (q->active_seen == nullptr) {
        return;
    }
    memset(q->active_seen, 0, SEEN_BYTES);
    for (uint32_t i = 0; i < MUSE_PRUNED_BASE; i++) {
        q->active_ids[i] = i;
    }
    q->n_active_ids = MUSE_PRUNED_BASE;
    q->active_scanned = 0;
    q->active_dirty = true;
    /* Always keep key Muse special tokens in the pruned head. */
    static const int32_t specials[] = {200000, 200001, 200007, 200008, 200022, 200023};
    for (size_t i = 0; i < sizeof specials / sizeof specials[0]; i++) {
        rf_muse_active_note(q, specials[i]);
    }
}

void rf_muse_active_note(struct muse_sequence *q, int32_t tok)
{
    if (q->active_seen == nullptr || tok < MUSE_PRUNED_BASE || tok >= MUSE_VOCAB ||
        q->n_active_ids >= MUSE_PRUNED_MAX) {
        return;
    }
    const uint32_t off = (uint32_t)(tok - MUSE_PRUNED_BASE);
    const uint8_t mask = (uint8_t)(1U << (off & 7U));
    if ((q->active_seen[off >> 3U] & mask) != 0) {
        return;
    }
    q->active_seen[off >> 3U] |= mask;
    q->active_ids[q->n_active_ids++] = (uint32_t)tok;
    q->active_dirty = true;
}

static void carve_state(const struct rf_muse_forward *f, struct muse_sequence *q,
                        struct rf_carver *c)
{
    const size_t swa_elems = (size_t)MUSE_SWA_RING * MUSE_KV;
    for (uint32_t i = 0; i < RF_MUSE_SWA_LAYERS; i++) {
        q->swa_k[i] = U16S(c, swa_elems);
        q->swa_v[i] = U16S(c, swa_elems);
    }
    if (muse_dflash_active(f)) {
        const size_t df_elems = (size_t)MUSE_DFLASH_RING * RF_MUSE_DFLASH_KV;
        for (uint32_t i = 0; i < RF_MUSE_DFLASH_LAYERS; i++) {
            q->df_k[i] = U16S(c, df_elems);
            q->df_v[i] = U16S(c, df_elems);
        }
        q->df_pending = FLOATS(c, (size_t)MUSE_BATCH * RF_MUSE_DFLASH_FEATURES);
    }
}

static size_t global_kv_row_bytes(const struct rf_muse_forward *f)
{
    return muse_global_q4(f) ? (size_t)RF_MUSE_OP_KV_Q4_ROW_BYTES
                             : (size_t)MUSE_KV * sizeof(uint16_t);
}

static void carve_kv_slab(const struct rf_muse_forward *f, struct muse_kv_slab *slab, uint32_t cap,
                          struct rf_carver *c)
{
    const bool q4 = muse_global_q4(f);
    const size_t bytes = (size_t)cap * global_kv_row_bytes(f);
    for (uint32_t i = 0; i < RF_MUSE_GLOBAL_LAYERS; i++) {
        if (q4) {
            slab->glob_k_q4[i] = (uint8_t *)rf_carve(c, bytes);
            slab->glob_v_q4[i] = (uint8_t *)rf_carve(c, bytes);
            slab->glob_k[i] = nullptr;
            slab->glob_v[i] = nullptr;
        } else {
            slab->glob_k[i] = (uint16_t *)rf_carve(c, bytes);
            slab->glob_v[i] = (uint16_t *)rf_carve(c, bytes);
            slab->glob_k_q4[i] = nullptr;
            slab->glob_v_q4[i] = nullptr;
        }
    }
}

static struct muse_kv_slab *slab_alloc(const struct rf_muse_forward *f, uint32_t cap)
{
    struct muse_kv_slab *slab = calloc(1, sizeof *slab);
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

static void slab_release(struct muse_kv_slab *slab)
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

static void carve_snapshots(const struct rf_muse_forward *f, struct muse_sequence *q,
                            struct rf_carver *c)
{
    const size_t swa_elems = (size_t)MUSE_SWA_RING * MUSE_KV;
    const size_t df_elems = (size_t)MUSE_DFLASH_RING * RF_MUSE_DFLASH_KV;
    for (uint32_t k = 0; k < RF_MUSE_SNAPSHOTS; k++) {
        struct muse_snapshot *sn = &q->snaps[k];
        for (uint32_t i = 0; i < RF_MUSE_SWA_LAYERS; i++) {
            sn->swa_k[i] = U16S(c, swa_elems);
            sn->swa_v[i] = U16S(c, swa_elems);
        }
        if (muse_dflash_active(f)) {
            for (uint32_t i = 0; i < RF_MUSE_DFLASH_LAYERS; i++) {
                sn->df_k[i] = U16S(c, df_elems);
                sn->df_v[i] = U16S(c, df_elems);
            }
        }
    }
}

static void carve_dflash_scratch(struct rf_muse_forward *f, struct rf_carver *c)
{
    enum {
        BLOCK = RF_MUSE_DFLASH_BLOCK,
        AFTER = RF_MUSE_DFLASH_BLOCK - 1
    };
    struct muse_dflash_scratch *s = &f->s.df;
    s->features = FLOATS(c, (size_t)MUSE_PREFILL * RF_MUSE_DFLASH_FEATURES);
    s->g = FLOATS(c, (size_t)MUSE_DFLASH_CHUNK * MUSE_HIDDEN);
    const size_t x16_fc = (size_t)MUSE_DFLASH_CHUNK * RF_MUSE_DFLASH_FEATURES;
    const size_t x16_ff = (size_t)BLOCK * RF_MUSE_DFLASH_FF;
    s->x16 = U16S(c, x16_fc > x16_ff ? x16_fc : x16_ff);
    s->k = FLOATS(c, (size_t)MUSE_DFLASH_CHUNK * RF_MUSE_DFLASH_KV);
    s->v = FLOATS(c, (size_t)MUSE_DFLASH_CHUNK * RF_MUSE_DFLASH_KV);
    s->x = FLOATS(c, (size_t)BLOCK * MUSE_HIDDEN);
    s->xn = FLOATS(c, (size_t)BLOCK * MUSE_HIDDEN);
    s->coef = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_COEF);
    s->conv = FLOATS(c, (size_t)BLOCK * MUSE_HIDDEN);
    s->q = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_Q);
    s->attn = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_Q);
    s->out = FLOATS(c, (size_t)BLOCK * MUSE_HIDDEN);
    s->ffn_inp = FLOATS(c, (size_t)BLOCK * MUSE_HIDDEN);
    s->gate = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_FF);
    s->up = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_FF);
    s->act = FLOATS(c, (size_t)BLOCK * RF_MUSE_DFLASH_FF);
    s->act16 = U16S(c, (size_t)BLOCK * RF_MUSE_DFLASH_FF);
    s->ids = (int32_t *)rf_carve(c, (size_t)AFTER * RF_MUSE_DFLASH_TOP_K * sizeof(int32_t));
    s->unary = FLOATS(c, (size_t)AFTER * RF_MUSE_DFLASH_TOP_K);
    s->sel_gate = FLOATS(c, (size_t)AFTER * RF_MUSE_DFLASH_RANK);
    s->top = FLOATS(c, (size_t)AFTER * RF_TOP_K_SCRATCH);
    s->row_ids = (uint32_t *)rf_carve(c, (size_t)MUSE_PRUNED_MAX * sizeof(uint32_t));
    if (f->m->output.is_exl3) {
        const size_t n_pad = f->m->output.exl3.n_pad;
        s->exl3_block_ids = (uint32_t *)rf_carve(c, (n_pad / 128U) * sizeof(uint32_t));
        s->exl3_pos_map = (uint32_t *)rf_carve(c, (size_t)MUSE_PRUNED_MAX * sizeof(uint32_t));
        s->exl3_block_y = FLOATS(c, (size_t)AFTER * n_pad);
    }
}

static void carve_scratch(struct rf_muse_forward *f, struct rf_carver *c)
{
    struct muse_scratch *s = &f->s;
    s->resid = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_HIDDEN);
    s->xn = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_HIDDEN);
    s->xn16 = U16S(c, (size_t)MUSE_PREFILL * MUSE_HIDDEN);
    s->exl3_xh = f->m->is_exl3 ? U16S(c, (size_t)MUSE_PREFILL * 4U * MUSE_HIDDEN) : nullptr;
    s->post = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_HIDDEN);
    s->rounded =
        f->o.llama_rounding ? FLOATS(c, (size_t)MUSE_BATCH * RF_MUSE_DFLASH_FEATURES) : nullptr;
    s->sub_out = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_HIDDEN);

    /* Attention buffers and FFN buffers never overlap in lifetime -> share one region. */
    const size_t shared = c->used;

    s->q = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->k = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_KV);
    s->v = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_KV);
    s->gate = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->q16 = U16S(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->attn = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->gated = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->gated16 = U16S(c, (size_t)MUSE_PREFILL * MUSE_Q);
    s->part_o = FLOATS(c, (size_t)MUSE_BATCH * RF_MUSE_HEADS * f->max_splits * RF_MUSE_HEAD_DIM);
    s->part_m = FLOATS(c, (size_t)MUSE_BATCH * RF_MUSE_HEADS * f->max_splits);
    s->part_l = FLOATS(c, (size_t)MUSE_BATCH * RF_MUSE_HEADS * f->max_splits);
    const size_t attn_end = c->used;

    c->used = shared;
    s->ff_gate = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_FF);
    s->ff_up = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_FF);
    s->ff_act = FLOATS(c, (size_t)MUSE_PREFILL * MUSE_FF);
    s->ff_act16 = U16S(c, (size_t)MUSE_PREFILL * MUSE_FF);
    const size_t ffn_end = c->used;

    c->used = attn_end > ffn_end ? attn_end : ffn_end;

    s->out_logits = FLOATS(c, (size_t)MUSE_BATCH * MUSE_VOCAB);
    s->argmax = (int32_t *)rf_carve(c, (size_t)MUSE_BATCH * sizeof(int32_t));
    if (muse_dflash_active(f)) {
        carve_dflash_scratch(f, c);
    }
}

static void copy_slab_range(struct rf_muse_forward *f, struct muse_kv_slab *dst,
                            uint32_t dst_off_rows, const struct muse_kv_slab *src,
                            uint32_t src_off_rows, uint32_t rows)
{
    if (rows == 0) {
        return;
    }
    const bool q4 = muse_global_q4(f);
    const size_t rb = global_kv_row_bytes(f);
    const size_t d_off = (size_t)dst_off_rows * rb;
    const size_t s_off = (size_t)src_off_rows * rb;
    const size_t bytes = (size_t)rows * rb;
    for (uint32_t i = 0; i < RF_MUSE_GLOBAL_LAYERS; i++) {
        uint8_t *dk = (q4 ? dst->glob_k_q4[i] : (uint8_t *)dst->glob_k[i]) + d_off;
        const uint8_t *sk = (q4 ? src->glob_k_q4[i] : (const uint8_t *)src->glob_k[i]) + s_off;
        uint8_t *dv = (q4 ? dst->glob_v_q4[i] : (uint8_t *)dst->glob_v[i]) + d_off;
        const uint8_t *sv = (q4 ? src->glob_v_q4[i] : (const uint8_t *)src->glob_v[i]) + s_off;
        MUSE_LAUNCH(f, hipMemcpyAsync(dk, sk, bytes, hipMemcpyDeviceToDevice, f->stream));
        MUSE_LAUNCH(f, hipMemcpyAsync(dv, sv, bytes, hipMemcpyDeviceToDevice, f->stream));
    }
}

bool rf_muse_ensure_kv(struct rf_muse_forward *f, uint32_t need)
{
    struct muse_sequence *q = f->sq;
    if (!q->ok) {
        return false;
    }
    if (need > f->o.max_context) {
        return false;
    }
    const uint32_t tail_need = need > q->prefix_len ? need - q->prefix_len : 0;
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
    struct muse_kv_slab *next = slab_alloc(f, cap);
    if (next == nullptr) {
        q->ok = false;
        return false;
    }
    const uint32_t tail_pos = q->pos > q->prefix_len ? q->pos - q->prefix_len : 0;
    if (q->kv != nullptr && tail_pos > 0) {
        copy_slab_range(f, next, 0, q->kv, 0, tail_pos);
        MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    }
    if (!q->ok) {
        slab_release(next);
        return false;
    }
    slab_release(q->kv);
    q->kv = next;
    return true;
}

bool rf_muse_forward_reset(struct rf_muse_forward *f)
{
    struct muse_sequence *q = f->sq;
    slab_release(q->prefix_kv);
    q->prefix_kv = nullptr;
    q->prefix_len = 0;
    q->ok = true;
    q->pos = 0;
    q->rewindable = false;
    q->last_pos = 0;
    q->last_n = 0;
    q->df_injected = 0;
    for (uint32_t k = 0; k < RF_MUSE_SNAPSHOTS; k++) {
        q->snaps[k].pos = UINT32_MAX;
    }
    rf_muse_active_reset(q);
    return true;
}

uint32_t rf_muse_forward_position(const struct rf_muse_forward *f)
{
    return f->sq->pos;
}

bool rf_muse_forward_speculates(const struct rf_muse_forward *f)
{
    return f->o.drafter && f->o.rewind && f->m->dflash != nullptr;
}

static void copy_kv_arrays(struct rf_muse_forward *f, uint16_t *const *dst_k,
                           uint16_t *const *dst_v, uint16_t *const *src_k, uint16_t *const *src_v,
                           uint32_t n_layers, size_t bytes)
{
    if (bytes == 0) {
        return;
    }
    for (uint32_t i = 0; i < n_layers; i++) {
        MUSE_LAUNCH(f,
                    hipMemcpyAsync(dst_k[i], src_k[i], bytes, hipMemcpyDeviceToDevice, f->stream));
        MUSE_LAUNCH(f,
                    hipMemcpyAsync(dst_v[i], src_v[i], bytes, hipMemcpyDeviceToDevice, f->stream));
    }
}

static void copy_snapshot(struct rf_muse_forward *f, const struct muse_snapshot *sn,
                          bool to_snapshot)
{
    const struct muse_sequence *q = f->sq;
    const uint32_t swa_rows = sn->pos < MUSE_SWA_RING ? sn->pos : MUSE_SWA_RING;
    const size_t swa_bytes = (size_t)swa_rows * MUSE_KV * sizeof(uint16_t);
    if (to_snapshot) {
        copy_kv_arrays(f, sn->swa_k, sn->swa_v, q->swa_k, q->swa_v, RF_MUSE_SWA_LAYERS, swa_bytes);
    } else {
        copy_kv_arrays(f, q->swa_k, q->swa_v, sn->swa_k, sn->swa_v, RF_MUSE_SWA_LAYERS, swa_bytes);
    }
    if (muse_dflash_active(f)) {
        const uint32_t df_rows = sn->pos < MUSE_DFLASH_RING ? sn->pos : MUSE_DFLASH_RING;
        const size_t df_bytes = (size_t)df_rows * RF_MUSE_DFLASH_KV * sizeof(uint16_t);
        if (to_snapshot) {
            copy_kv_arrays(f, sn->df_k, sn->df_v, q->df_k, q->df_v, RF_MUSE_DFLASH_LAYERS,
                           df_bytes);
        } else {
            copy_kv_arrays(f, q->df_k, q->df_v, sn->df_k, sn->df_v, RF_MUSE_DFLASH_LAYERS,
                           df_bytes);
        }
    }
    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
}

bool rf_muse_forward_save(struct rf_muse_forward *f, uint32_t snapshot)
{
    if (!f->sq->ok || !f->o.snapshot || snapshot >= RF_MUSE_SNAPSHOTS) {
        return false;
    }
    if (muse_dflash_active(f)) {
        rf_muse_dflash_flush(f);
        if (!f->sq->ok) {
            return false;
        }
    }
    struct muse_snapshot *sn = &f->sq->snaps[snapshot];
    sn->pos = f->sq->pos;
    copy_snapshot(f, sn, true);
    if (!f->sq->ok) {
        sn->pos = UINT32_MAX;
    }
    f->sq->rewindable = false;
    return f->sq->ok;
}

bool rf_muse_forward_restore(struct rf_muse_forward *f, uint32_t snapshot)
{
    if (!f->sq->ok || !f->o.snapshot || snapshot >= RF_MUSE_SNAPSHOTS) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    const struct muse_snapshot *sn = &q->snaps[snapshot];
    if (sn->pos == UINT32_MAX || sn->pos > q->pos) {
        return false;
    }
    if (sn->pos < q->prefix_len) {
        const uint32_t new_pfx = (sn->pos / 16U) * 16U;
        const uint32_t rem = sn->pos - new_pfx;
        if (rem > 0) {
            if (q->kv == nullptr || q->kv->cap < rem) {
                struct muse_kv_slab *tail = slab_alloc(f, initial_kv_cap(f->o.max_context));
                if (tail == nullptr) {
                    q->ok = false;
                    return false;
                }
                slab_release(q->kv);
                q->kv = tail;
            }
            copy_slab_range(f, q->kv, 0, q->prefix_kv, new_pfx, rem);
        }
        q->prefix_len = new_pfx;
        if (new_pfx == 0) {
            slab_release(q->prefix_kv);
            q->prefix_kv = nullptr;
        }
    }
    copy_snapshot(f, sn, false);
    if (!q->ok) {
        return false;
    }
    q->pos = sn->pos;
    q->df_injected = sn->pos;
    q->rewindable = false;
    for (uint32_t k = 0; k < RF_MUSE_SNAPSHOTS; k++) {
        if (q->snaps[k].pos != UINT32_MAX && q->snaps[k].pos > q->pos) {
            q->snaps[k].pos = UINT32_MAX;
        }
    }
    return true;
}

uint32_t rf_muse_forward_saved(const struct rf_muse_forward *f, uint32_t snapshot)
{
    return snapshot < RF_MUSE_SNAPSHOTS ? f->sq->snaps[snapshot].pos : UINT32_MAX;
}

/* Copies only valid snapshots (proportional to min(snap.pos, ring_cap)) instead of the full
 * 618 MiB snap_block. */
static void copy_valid_snapshots(struct rf_muse_forward *f, struct muse_sequence *dst,
                                 const struct muse_sequence *src)
{
    if (f->snap_bytes == 0) {
        return;
    }
    for (uint32_t k = 0; k < RF_MUSE_SNAPSHOTS; k++) {
        const struct muse_snapshot *ss = &src->snaps[k];
        const struct muse_snapshot *ds = &dst->snaps[k];
        if (ss->pos == UINT32_MAX) {
            continue;
        }
        const uint32_t swa_rows = ss->pos < MUSE_SWA_RING ? ss->pos : MUSE_SWA_RING;
        copy_kv_arrays(f, ds->swa_k, ds->swa_v, ss->swa_k, ss->swa_v, RF_MUSE_SWA_LAYERS,
                       (size_t)swa_rows * MUSE_KV * sizeof(uint16_t));
        if (muse_dflash_active(f)) {
            const uint32_t df_rows = ss->pos < MUSE_DFLASH_RING ? ss->pos : MUSE_DFLASH_RING;
            copy_kv_arrays(f, ds->df_k, ds->df_v, ss->df_k, ss->df_v, RF_MUSE_DFLASH_LAYERS,
                           (size_t)df_rows * RF_MUSE_DFLASH_KV * sizeof(uint16_t));
        }
    }
}

/* Shares src's Global KV prefix [0 .. shared) via refcounted muse_kv_slab (0-copy for shared
 * prefixes) and copies only the short private tail into dst->kv. */
static bool clone_global_kv_shared(struct rf_muse_forward *f, struct muse_sequence *dst,
                                   struct muse_sequence *src)
{
    slab_release(dst->prefix_kv);
    dst->prefix_kv = nullptr;
    dst->prefix_len = 0;

    if (src->pos == 0) {
        return true;
    }
    /* Promote src->kv to an immutable shared prefix_kv when src has >= 16 tokens and no prefix
     * yet, leaving both src and dst sharing [0 .. shared) with tiny private tail slabs. */
    if (src->prefix_len == 0 && src->pos >= 16U) {
        const uint32_t shared = (src->pos / 16U) * 16U;
        const uint32_t rem = src->pos - shared;
        struct muse_kv_slab *src_tail = slab_alloc(f, initial_kv_cap(f->o.max_context));
        if (src_tail == nullptr) {
            dst->ok = false;
            return false;
        }
        if (rem > 0) {
            copy_slab_range(f, src_tail, 0, src->kv, shared, rem);
        }
        src->prefix_kv = src->kv;
        src->prefix_len = shared;
        src->kv = src_tail;
    }
    if (src->prefix_len > 0) {
        dst->prefix_kv = src->prefix_kv;
        dst->prefix_kv->refcount++;
        dst->prefix_len = src->prefix_len;
    }
    const uint32_t tail_rows = src->pos - dst->prefix_len;
    if (tail_rows > 0) {
        if (!rf_muse_ensure_kv(f, src->pos)) {
            return false;
        }
        copy_slab_range(f, dst->kv, 0, src->kv, 0, tail_rows);
    }
    return true;
}

bool rf_muse_forward_clone(struct rf_muse_forward *f, uint32_t from)
{
    if (from >= f->n_seqs || !f->seqs[from].ok) {
        return false;
    }
    struct muse_sequence *src = &f->seqs[from];
    struct muse_sequence *dst = f->sq;
    if (src == dst) {
        return true;
    }
    /* Flush any pending DFlash features on src so df_k/df_v is complete. */
    if (muse_dflash_active(f) && src->df_injected < src->pos) {
        f->sq = src;
        rf_muse_dflash_flush(f);
        f->sq = dst;
        if (!src->ok) {
            return false;
        }
    }
    dst->ok = true;
    dst->pos = 0;
    if (!clone_global_kv_shared(f, dst, src)) {
        return false;
    }
    /* Copy SWA rings (proportional to min(pos, ring_cap)), DFlash rings, and valid snapshots. */
    const uint32_t swa_rows = src->pos < MUSE_SWA_RING ? src->pos : MUSE_SWA_RING;
    copy_kv_arrays(f, dst->swa_k, dst->swa_v, src->swa_k, src->swa_v, RF_MUSE_SWA_LAYERS,
                   (size_t)swa_rows * MUSE_KV * sizeof(uint16_t));
    if (muse_dflash_active(f)) {
        const uint32_t df_rows = src->pos < MUSE_DFLASH_RING ? src->pos : MUSE_DFLASH_RING;
        copy_kv_arrays(f, dst->df_k, dst->df_v, src->df_k, src->df_v, RF_MUSE_DFLASH_LAYERS,
                       (size_t)df_rows * RF_MUSE_DFLASH_KV * sizeof(uint16_t));
    }
    copy_valid_snapshots(f, dst, src);
    MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
    if (!dst->ok) {
        return false;
    }
    dst->pos = src->pos;
    dst->df_injected = src->df_injected;
    dst->rewindable = false;
    for (uint32_t k = 0; k < RF_MUSE_SNAPSHOTS; k++) {
        dst->snaps[k].pos = src->snaps[k].pos;
    }
    if (dst->tokens != nullptr && src->tokens != nullptr && src->pos > 0) {
        memcpy(dst->tokens, src->tokens, (size_t)src->pos * sizeof *dst->tokens);
    }
    if (dst->active_seen != nullptr && src->active_seen != nullptr) {
        memcpy(dst->active_seen, src->active_seen, SEEN_BYTES);
        memcpy(dst->active_ids, src->active_ids, src->n_active_ids * sizeof *dst->active_ids);
        dst->n_active_ids = src->n_active_ids;
        dst->active_scanned = src->active_scanned;
        dst->active_dirty = true;
    }
    return true;
}

static bool make_sequence(struct rf_muse_forward *f)
{
    struct muse_sequence *q = f->sq;
    if (muse_dflash_active(f)) {
        q->tokens = calloc(f->o.max_context, sizeof *q->tokens);
        q->active_seen = calloc(SEEN_BYTES, 1);
        if (q->tokens == nullptr || q->active_seen == nullptr) {
            return false;
        }
    }
    if (!RF_HIP_CHECK(hipMalloc(&q->state_block, f->state_bytes))) {
        return false;
    }
    struct rf_carver state = {.base = q->state_block};
    carve_state(f, q, &state);
    q->ok = true;
    if (!rf_muse_ensure_kv(f, initial_kv_cap(f->o.max_context))) {
        return false;
    }
    if (f->o.snapshot) {
        if (!RF_HIP_CHECK(hipMalloc(&q->snap_block, f->snap_bytes))) {
            return false;
        }
        struct rf_carver snap = {.base = q->snap_block};
        carve_snapshots(f, q, &snap);
    }
    return rf_muse_forward_reset(f);
}

bool rf_muse_forward_create(const struct rf_muse_model *model,
                            const struct rf_muse_forward_options *options,
                            struct rf_muse_forward **out)
{
    *out = nullptr;
    if (model == nullptr || options == nullptr || options->max_context == 0 ||
        (options->drafter && model->dflash == nullptr)) {
        return false;
    }
    struct rf_muse_forward *f = calloc(1, sizeof *f);
    if (f == nullptr) {
        return false;
    }
    f->m = model;
    f->o = *options;
    f->global_kps = pick_global_kps(options->max_context);
    const uint32_t swa_splits =
        (RF_MUSE_SWA_WINDOW - 1 + RF_MUSE_BATCH_MAX - 1 + MUSE_SWA_KPS - 1) / MUSE_SWA_KPS + 1;
    const uint32_t glob_splits = (options->max_context - 1) / f->global_kps + 1;
    f->max_splits = swa_splits > glob_splits ? swa_splits : glob_splits;

    f->n_seqs = options->sequences > 0 ? options->sequences : 1;
    f->seqs = calloc(f->n_seqs, sizeof *f->seqs);
    f->host_embd = calloc((size_t)MUSE_PREFILL * MUSE_HIDDEN, sizeof(float));
    if (muse_dflash_active(f) && f->m->output.is_exl3) {
        const size_t max_blks = (size_t)f->m->output.exl3.n_pad / 128U;
        f->s.df.exl3_block_ids_host = calloc(max_blks, sizeof(uint32_t));
        f->s.df.exl3_pos_map_host = calloc(MUSE_PRUNED_MAX, sizeof(uint32_t));
        if (f->s.df.exl3_block_ids_host == nullptr || f->s.df.exl3_pos_map_host == nullptr) {
            rf_muse_forward_free(f);
            return false;
        }
    }
    if (f->seqs == nullptr || f->host_embd == nullptr) {
        rf_muse_forward_free(f);
        return false;
    }
    f->sq = &f->seqs[0];

    struct rf_carver state = {0};
    carve_state(f, f->sq, &state);
    f->state_bytes = state.used;
    if (options->snapshot) {
        struct rf_carver snap = {0};
        carve_snapshots(f, f->sq, &snap);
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
        rf_muse_forward_free(f);
        return false;
    }
    *out = f;
    return true;
}

void rf_muse_forward_free(struct rf_muse_forward *f)
{
    if (f == nullptr) {
        return;
    }
    if (f->seqs != nullptr) {
        for (uint32_t i = 0; i < f->n_seqs; i++) {
            struct muse_sequence *q = &f->seqs[i];
            if (q->state_block != nullptr) {
                (void)RF_HIP_CHECK(hipFree(q->state_block));
            }
            slab_release(q->prefix_kv);
            slab_release(q->kv);
            if (q->snap_block != nullptr) {
                (void)RF_HIP_CHECK(hipFree(q->snap_block));
            }
            free(q->tokens);
            free(q->active_seen);
        }
    }
    if (f->scratch_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(f->scratch_block));
    }
    if (f->stream_made) {
        (void)RF_HIP_CHECK(hipStreamDestroy(f->stream));
    }
    free(f->s.df.exl3_block_ids_host);
    free(f->s.df.exl3_pos_map_host);
    free(f->host_embd);
    free(f->seqs);
    free(f);
}

bool rf_muse_forward_use(struct rf_muse_forward *f, uint32_t sequence)
{
    if (sequence >= f->n_seqs) {
        return false;
    }
    f->sq = &f->seqs[sequence];
    return true;
}

uint32_t rf_muse_forward_sequences(const struct rf_muse_forward *f)
{
    return f->n_seqs;
}

struct muse_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
    uint32_t has_dflash;
    uint32_t global_q4;
};

static constexpr uint32_t muse_state_magic = 0x4D554B56u; /* "MUKV" */

static bool muse_io_kv_arrays(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                              uint16_t *const *k_arr, uint16_t *const *v_arr, uint32_t n_layers,
                              size_t bytes, bool save)
{
    for (uint32_t i = 0; i < n_layers; i++) {
        const bool ok = save ? (rf_gpu_save_device(io, k_arr[i], bytes, f->stream) &&
                                rf_gpu_save_device(io, v_arr[i], bytes, f->stream))
                             : (rf_gpu_load_device(io, k_arr[i], bytes, f->stream) &&
                                rf_gpu_load_device(io, v_arr[i], bytes, f->stream));
        if (!ok) {
            return false;
        }
    }
    return true;
}

static void *slab_layer_ptr(const struct muse_kv_slab *slab, uint32_t layer, bool is_v, bool q4)
{
    if (slab == nullptr) {
        return nullptr;
    }
    if (q4) {
        return is_v ? (void *)slab->glob_v_q4[layer] : (void *)slab->glob_k_q4[layer];
    }
    return is_v ? (void *)slab->glob_v[layer] : (void *)slab->glob_k[layer];
}

static bool save_split_tensor(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                              const void *pfx_ptr, size_t pfx_bytes, const void *tail_ptr,
                              size_t tail_bytes)
{
    if (pfx_bytes > 0 && !rf_gpu_save_device(io, pfx_ptr, pfx_bytes, f->stream)) {
        return false;
    }
    if (tail_bytes > 0 && !rf_gpu_save_device(io, tail_ptr, tail_bytes, f->stream)) {
        return false;
    }
    return true;
}

static bool muse_io_global_kv(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                              const struct muse_sequence *q, uint32_t pos, bool save)
{
    const bool q4 = muse_global_q4(f);
    const size_t rb = global_kv_row_bytes(f);
    const uint32_t pfx = save ? q->prefix_len : 0;
    const size_t pfx_bytes = (size_t)pfx * rb;
    const size_t tail_bytes = (size_t)(pos - pfx) * rb;
    for (uint32_t i = 0; i < RF_MUSE_GLOBAL_LAYERS; i++) {
        void *tk = slab_layer_ptr(q->kv, i, false, q4);
        void *tv = slab_layer_ptr(q->kv, i, true, q4);
        if (save) {
            const void *pk = slab_layer_ptr(q->prefix_kv, i, false, q4);
            const void *pv = slab_layer_ptr(q->prefix_kv, i, true, q4);
            if (!save_split_tensor(f, io, pk, pfx_bytes, tk, tail_bytes) ||
                !save_split_tensor(f, io, pv, pfx_bytes, tv, tail_bytes)) {
                return false;
            }
        } else if (!rf_gpu_load_device(io, tk, tail_bytes, f->stream) ||
                   !rf_gpu_load_device(io, tv, tail_bytes, f->stream)) {
            return false;
        }
    }
    return true;
}

static bool muse_io_body(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                         struct muse_sequence *q, uint32_t pos, bool save)
{
    const uint32_t swa_rows = pos < MUSE_SWA_RING ? pos : MUSE_SWA_RING;
    const size_t swa_bytes = (size_t)swa_rows * MUSE_KV * sizeof(uint16_t);
    if (!muse_io_kv_arrays(f, io, q->swa_k, q->swa_v, RF_MUSE_SWA_LAYERS, swa_bytes, save) ||
        !muse_io_global_kv(f, io, q, pos, save)) {
        return false;
    }
    if (!muse_dflash_active(f)) {
        return true;
    }
    const uint32_t df_rows = pos < MUSE_DFLASH_RING ? pos : MUSE_DFLASH_RING;
    const size_t df_bytes = (size_t)df_rows * RF_MUSE_DFLASH_KV * sizeof(uint16_t);
    const size_t tok_bytes = (size_t)pos * sizeof *q->tokens;
    const bool tok_ok = pos == 0 || (save ? rf_kvcache_write(io, q->tokens, tok_bytes)
                                          : rf_kvcache_read(io, q->tokens, tok_bytes));
    return muse_io_kv_arrays(f, io, q->df_k, q->df_v, RF_MUSE_DFLASH_LAYERS, df_bytes, save) &&
           tok_ok;
}

bool rf_muse_forward_save_state(struct rf_muse_forward *f, struct rf_kvcache_io *io)
{
    struct muse_sequence *q = f->sq;
    if (!q->ok || io == nullptr) {
        return false;
    }
    if (muse_dflash_active(f)) {
        rf_muse_dflash_flush(f);
        MUSE_LAUNCH(f, hipStreamSynchronize(f->stream));
        if (!q->ok) {
            return false;
        }
    }
    const struct muse_state_hdr hdr = {
        .magic = muse_state_magic,
        .version = 2u,
        .pos = q->pos,
        .has_dflash = muse_dflash_active(f) ? 1u : 0u,
        .global_q4 = muse_global_q4(f) ? 1u : 0u,
    };
    return rf_kvcache_write(io, &hdr, sizeof hdr) && muse_io_body(f, io, q, q->pos, true);
}

bool rf_muse_forward_load_state(struct rf_muse_forward *f, struct rf_kvcache_io *io,
                                uint32_t *pos_out)
{
    if (io == nullptr || pos_out == nullptr) {
        return false;
    }
    struct muse_state_hdr hdr = {0};
    if (!rf_kvcache_read(io, &hdr, sizeof hdr) || hdr.magic != muse_state_magic ||
        hdr.version != 2u || hdr.pos > f->o.max_context ||
        hdr.has_dflash != (muse_dflash_active(f) ? 1u : 0u) ||
        hdr.global_q4 != (muse_global_q4(f) ? 1u : 0u)) {
        return false;
    }
    struct muse_sequence *q = f->sq;
    (void)rf_muse_forward_reset(f);
    if (hdr.pos > 0 && !rf_muse_ensure_kv(f, hdr.pos)) {
        return false;
    }
    if (!muse_io_body(f, io, q, hdr.pos, false)) {
        (void)rf_muse_forward_reset(f);
        return false;
    }
    q->pos = hdr.pos;
    q->df_injected = hdr.pos;
    q->rewindable = false;
    if (muse_dflash_active(f) && q->tokens != nullptr) {
        for (uint32_t i = 0; i < hdr.pos; i++) {
            rf_muse_active_note(q, q->tokens[i]);
        }
        q->active_scanned = hdr.pos;
    }
    *pos_out = hdr.pos;
    return true;
}

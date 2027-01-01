#include "rf_inkling_draft.h"

#include "rf_carver.h"

#include "rf_dflash_ops.h"
#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_inkling_draft_ops.h"
#include "rf_inkling_forward.h"
#include "rf_inkling_model.h"
#include "rf_kvcache.h"
#include "rf_loader.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- the model --------------------------------------------------------------------------- */

struct draft_layer {
    bool swa;
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm;
    const float *ctx_norm, *k_ctx_norm;
    float ctx_mix[RF_INKLING_FEATURES]; /* host */
    struct rf_weight q, k, v, out, k_ctx, v_ctx, gate, up, down;
};

struct rf_inkling_draft_model {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;

    float rms_eps;
    float rope_base;

    const float *token_embd_norm;
    const float *output_norm;
    const float *mask_embd; /* RF_INKLING_DRAFT_BLOCK - 1 rows */
    const float *markov_ctx_norm;
    float markov_ctx_mix[RF_INKLING_FEATURES]; /* host */
    const uint16_t *markov_w1;                 /* BF16, RF_INKLING_VOCAB x RF_INKLING_DRAFT_RANK */
    int8_t *markov_w2_q;   /* rf_inkling_markov_w2_quantize of markov_w2 (device) */
    uint16_t *markov_w2_d; /* and its scales */
    const float *markov_w2_bias;
    const uint16_t *joint; /* BF16, 3 rank x (2 rank + 2 hidden) */
    const float *joint_bias;
    struct draft_layer layers[RF_INKLING_DRAFT_LAYERS];
};

static const uint16_t *bf16(struct rf_loader *l, const char *name, uint64_t ne0, uint64_t ne1)
{
    return rf_loader_tensor(l, name, RF_BF16, ne0, ne1, false);
}

static bool is_q8_0(enum rf_qtype type)
{
    return type == RF_Q8_0;
}

static struct rf_weight q8(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows)
{
    return rf_loader_matrix(l, name, k, rows, 1, is_q8_0);
}

/* An F32 vector of RF_INKLING_FEATURES read on the host, from the mapping. */
static void host_mix(struct rf_loader *l, const char *name, float *out)
{
    const uint64_t ne[1] = {RF_INKLING_FEATURES};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, 1, ne, false);
    if (t != nullptr && t->type != RF_F32) {
        rf_loader_fail(l, "tensor %s is not f32", name);
    } else if (t != nullptr) {
        memcpy(out, t->data, RF_INKLING_FEATURES * sizeof(float));
    }
}

/* key holds the given array of n integers (I32) or booleans. */
static void expect_array(struct rf_loader *l, const char *key, enum rf_gguf_value_type type,
                         const int32_t *want, uint64_t n)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, key);
    bool ok = kv != nullptr && kv->type == RF_GGUF_ARRAY && kv->value.array.type == type &&
              kv->value.array.count == n;
    for (uint64_t i = 0; ok && i < n; i++) {
        int32_t v = 0;
        if (type == RF_GGUF_BOOL) {
            v = kv->value.array.data[i] != 0;
        } else {
            memcpy(&v, kv->value.array.data + 4 * i, 4);
        }
        ok = v == want[i];
    }
    if (!ok) {
        rf_loader_fail(l, "key %s is not what rifosh expects", key);
    }
}

static void check_header(struct rf_loader *l, struct rf_inkling_draft_model *m)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t want;
    } uints[] = {
        {"block_count", RF_INKLING_DRAFT_LAYERS},
        {"embedding_length", RF_INKLING_HIDDEN},
        {"feed_forward_length", RF_INKLING_DRAFT_FF},
        {"attention.head_count", RF_INKLING_HEADS},
        {"attention.head_count_kv", RF_INKLING_HEADS_KV},
        {"attention.key_length", RF_INKLING_DRAFT_HEAD},
        {"attention.value_length", RF_INKLING_DRAFT_HEAD},
        {"rope.dimension_count", RF_INKLING_DRAFT_HEAD},
        {"attention.sliding_window", RF_INKLING_DRAFT_WINDOW},
        {"block_size", RF_INKLING_DRAFT_BLOCK},
    };
    for (size_t i = 0; i < sizeof uints / sizeof uints[0]; i++) {
        rf_loader_expect_uint(l, uints[i].key, uints[i].want);
    }
    static const int32_t layers[RF_INKLING_FEATURES] = {5, 23, 41, 48};
    expect_array(l, "dflash.target_layers", RF_GGUF_I32, layers, RF_INKLING_FEATURES);
    static const int32_t pattern[RF_INKLING_DRAFT_LAYERS] = {1, 0, 1};
    expect_array(l, "dflash.attention.sliding_window_pattern", RF_GGUF_BOOL, pattern,
                 RF_INKLING_DRAFT_LAYERS);
    /* the variant rifosh implements: anchor first, Markov head with context, no confidence */
    static const struct {
        const char *key;
        uint64_t want;
    } flags[] = {{"dflash.sample_from_anchor", 0},
                 {"dflash.has_confidence_head", 0},
                 {"dflash.has_markov_context", 1}};
    for (size_t i = 0; i < sizeof flags / sizeof flags[0]; i++) {
        const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, flags[i].key);
        if (kv == nullptr || kv->type != RF_GGUF_BOOL || kv->value.u != flags[i].want) {
            rf_loader_fail(l, "key %s is not %s", flags[i].key,
                           flags[i].want != 0 ? "true" : "false");
        }
    }
    m->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    m->rope_base = rf_loader_float(l, "rope.freq_base");
}

static void load_tensors(struct rf_loader *l, struct rf_inkling_draft_model *m)
{
    const uint64_t joint_width =
        2 * (uint64_t)RF_INKLING_DRAFT_RANK + 2 * (uint64_t)RF_INKLING_HIDDEN;
    m->token_embd_norm = rf_loader_vector(l, "token_embd_norm.weight", RF_INKLING_HIDDEN, 1, false);
    m->output_norm = rf_loader_vector(l, "output_norm.weight", RF_INKLING_HIDDEN, 1, false);
    m->mask_embd = rf_loader_vector(l, "mask_embd.weight", RF_INKLING_HIDDEN,
                                    RF_INKLING_DRAFT_BLOCK - 1, false);
    m->markov_ctx_norm = rf_loader_vector(l, "markov_ctx_norm.weight", RF_INKLING_HIDDEN, 1, false);
    host_mix(l, "markov_ctx_mix.weight", m->markov_ctx_mix);
    m->markov_w1 = bf16(l, "markov_w1.weight", RF_INKLING_DRAFT_RANK, RF_INKLING_VOCAB);
    /* w2 is read once, by quantize_w2: it stays in the file */
    const uint64_t w2_ne[2] = {RF_INKLING_DRAFT_RANK, RF_INKLING_VOCAB};
    const struct rf_gguf_tensor *w2 = rf_loader_find(l, "markov_w2.weight", 2, w2_ne, false);
    if (w2 != nullptr && w2->type != RF_BF16) {
        rf_loader_fail(l, "tensor markov_w2.weight is not bf16");
    }
    l->host[0] = w2;
    m->markov_w2_bias = rf_loader_vector(l, "markov_w2.bias", RF_INKLING_VOCAB, 1, false);
    m->joint = bf16(l, "joint_proj.weight", joint_width, 3 * (uint64_t)RF_INKLING_DRAFT_RANK);
    m->joint_bias =
        rf_loader_vector(l, "joint_proj.bias", 3 * (uint64_t)RF_INKLING_DRAFT_RANK, 1, false);
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS && l->ok; i++) {
        struct draft_layer *y = &m->layers[i];
        char name[96];
#define NAME(what) ((void)snprintf(name, sizeof name, "blk.%d.%s", i, what), name)
        y->swa = i != 1;
        y->attn_norm = rf_loader_vector(l, NAME("attn_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        y->q_norm =
            rf_loader_vector(l, NAME("attn_q_norm.weight"), RF_INKLING_DRAFT_HEAD, 1, false);
        y->k_norm =
            rf_loader_vector(l, NAME("attn_k_norm.weight"), RF_INKLING_DRAFT_HEAD, 1, false);
        y->k_ctx_norm =
            rf_loader_vector(l, NAME("attn_k_ctx_norm.weight"), RF_INKLING_DRAFT_HEAD, 1, false);
        y->ctx_norm = rf_loader_vector(l, NAME("ctx_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        host_mix(l, NAME("ctx_mix.weight"), y->ctx_mix);
        y->q = q8(l, NAME("attn_q.weight"), RF_INKLING_HIDDEN, RF_INKLING_Q_WIDTH);
        y->k = q8(l, NAME("attn_k.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
        y->v = q8(l, NAME("attn_v.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
        y->k_ctx = q8(l, NAME("attn_k_ctx.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
        y->v_ctx = q8(l, NAME("attn_v_ctx.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
        y->out = q8(l, NAME("attn_output.weight"), RF_INKLING_Q_WIDTH, RF_INKLING_HIDDEN);
        y->gate = q8(l, NAME("ffn_gate.weight"), RF_INKLING_HIDDEN, RF_INKLING_DRAFT_FF);
        y->up = q8(l, NAME("ffn_up.weight"), RF_INKLING_HIDDEN, RF_INKLING_DRAFT_FF);
        y->down = q8(l, NAME("ffn_down.weight"), RF_INKLING_DRAFT_FF, RF_INKLING_HIDDEN);
#undef NAME
    }
}

/* The Markov head's w2 as Q8_0 (rf_inkling_markov_w2_quantize), which rf_inkling_markov_pick reads
 * in half the bytes (notes/2026-12-04-batch-segments.md). The file's BF16 (the loader's host
 * tensor) is on the device only for this. */
static void quantize_w2(struct rf_loader *l, struct rf_inkling_draft_model *m)
{
    void *q = nullptr;
    void *d = nullptr;
    void *w2 = nullptr;
    const size_t values = (size_t)RF_INKLING_VOCAB * RF_INKLING_DRAFT_RANK;
    if (!RF_HIP_CHECK(hipMalloc(&q, values)) ||
        !RF_HIP_CHECK(hipMalloc(&d, values / 32 * sizeof(uint16_t))) ||
        !RF_HIP_CHECK(hipMalloc(&w2, values * sizeof(uint16_t)))) {
        (void)RF_HIP_CHECK(hipFree(q));
        (void)RF_HIP_CHECK(hipFree(d));
        rf_loader_fail(l, "cannot allocate the quantized Markov head");
        return;
    }
    m->markov_w2_q = q;
    m->markov_w2_d = d;
    /* (not hipMemcpy from the mapping, which the runtime would pin: rf_loader_upload) */
    if (rf_loader_upload(l, l->host[0], w2) &&
        (!RF_HIP_CHECK(rf_inkling_markov_w2_quantize(w2, RF_INKLING_VOCAB, m->markov_w2_q,
                                                     m->markov_w2_d, nullptr)) ||
         !RF_HIP_CHECK(hipDeviceSynchronize()))) {
        rf_loader_fail(l, "quantizing the Markov head failed");
    }
    (void)RF_HIP_CHECK(hipFree(w2));
}

bool rf_inkling_draft_model_load(const char *path, struct rf_inkling_draft_model **out, char *error,
                                 size_t error_size)
{
    struct rf_inkling_draft_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct rf_loader l = {
        .g = &m->gguf, .arch = "dflash", .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    check_header(&l, m);
    if (l.ok) {
        load_tensors(&l, m); /* checks shapes before the copy */
    }
    const bool copied = l.ok && rf_loader_copy(&l, &m->device_size);
    m->device = l.device;
    if (copied) {
        load_tensors(&l, m);
    }
    if (l.ok) {
        quantize_w2(&l, m);
    }
    if (!l.ok) {
        rf_inkling_draft_model_free(m);
        return false;
    }
    *out = m;
    return true;
}

void rf_inkling_draft_model_free(struct rf_inkling_draft_model *model)
{
    if (model == nullptr) {
        return;
    }
    if (model->markov_w2_q != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->markov_w2_q));
    }
    if (model->markov_w2_d != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->markov_w2_d));
    }
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    rf_gguf_free(&model->gguf);
    free(model);
}

/* --- the state --------------------------------------------------------------------------- */

enum : size_t {
    T = RF_INKLING_DRAFT_BLOCK,
    DRAFT_KV_INIT_CAP = 4096
};

struct rf_inkling_draft {
    const struct rf_inkling_draft_model *m;
    const struct rf_inkling_model *target;
    hipStream_t stream;
    void *block;    /* fixed scratch + snapshots (rf_carver) */
    void *kv_block; /* growable KV caches: (kv_cap + T) rows per layer */
    uint32_t max_context;
    uint32_t kv_cap; /* allocated context capacity (<= max_context) */
    uint32_t pos;    /* injected positions */
    bool ok;

    uint16_t *k_cache[RF_INKLING_DRAFT_LAYERS]; /* (kv_cap + T) x RF_INKLING_KV_WIDTH f16 */
    uint16_t *v_cache[RF_INKLING_DRAFT_LAYERS];
    float *f_rnn; /* of the last injected position */
    float *saved_f_rnn[RF_INKLING_DRAFT_SNAPSHOTS];
    uint32_t saved[RF_INKLING_DRAFT_SNAPSHOTS]; /* positions, UINT32_MAX: none */

    /* scratch, T tokens each */
    float *x, *h, *q, *k, *v, *attn, *gate, *up, *base, *partials, *p;
    float *attn_partials; /* rf_inkling_draft_attention's, for max_context + T keys */
    size_t attn_partial_floats;
    float *state[2];
    float *markov;
    int32_t *prev; /* T + 1: the anchor, then each draft, then the stop step (0: none) */
    float *top_scratch;
    float *top_vals;
    int32_t *top_ids;
    uint16_t *exl3_xh;
    float embd[RF_INKLING_HIDDEN];
};

#define LAUNCH(d, expr) rf_hip_latch(&(d)->ok, (d)->ok ? (expr) : hipSuccess, #expr)

/* Fixed scratch and snapshot buffers, from c (rf_carver). */
static void carve_buffers(struct rf_inkling_draft *d, struct rf_carver *c)
{
    d->f_rnn = rf_carve(c, RF_INKLING_HIDDEN * sizeof(float));
    for (int i = 0; i < RF_INKLING_DRAFT_SNAPSHOTS; i++) {
        d->saved_f_rnn[i] = rf_carve(c, RF_INKLING_HIDDEN * sizeof(float));
    }
    d->x = rf_carve(c, T * RF_INKLING_HIDDEN * sizeof(float));
    d->h = rf_carve(c, T * RF_INKLING_HIDDEN * sizeof(float));
    d->q = rf_carve(c, T * RF_INKLING_Q_WIDTH * sizeof(float));
    d->k = rf_carve(c, T * RF_INKLING_KV_WIDTH * sizeof(float));
    d->v = rf_carve(c, T * RF_INKLING_KV_WIDTH * sizeof(float));
    d->attn = rf_carve(c, T * RF_INKLING_Q_WIDTH * sizeof(float));
    d->gate = rf_carve(c, T * RF_INKLING_DRAFT_FF * sizeof(float));
    d->up = rf_carve(c, T * RF_INKLING_DRAFT_FF * sizeof(float));
    d->base = rf_carve(c, (T - 1) * (size_t)RF_INKLING_VOCAB_PADDED * sizeof(float));
    d->partials = rf_carve(c, rf_inkling_markov_pick_partials(RF_INKLING_VOCAB) * sizeof(float));
    d->p = rf_carve(c, T * sizeof(float));
    d->attn_partials = rf_carve(c, d->attn_partial_floats * sizeof(float));
    d->state[0] = rf_carve(c, RF_INKLING_DRAFT_RANK * sizeof(float));
    d->state[1] = rf_carve(c, RF_INKLING_DRAFT_RANK * sizeof(float));
    d->markov = rf_carve(c, RF_INKLING_DRAFT_RANK * sizeof(float));
    d->prev = rf_carve(c, (T + 1) * sizeof(int32_t));
    d->top_scratch = rf_carve(c, RF_TOP_K_SCRATCH * sizeof(float));
    d->top_vals = rf_carve(c, RF_TOP_K_MAX * sizeof(float));
    d->top_ids = rf_carve(c, RF_TOP_K_MAX * sizeof(int32_t));
    d->exl3_xh = rf_carve(c, (T - 1) * RF_INKLING_HIDDEN * sizeof(uint16_t));
}

static void carve_kv(uint32_t cap, struct rf_carver *c, uint16_t **k_out, uint16_t **v_out)
{
    const size_t bytes = ((size_t)cap + T) * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        k_out[i] = rf_carve(c, bytes);
        v_out[i] = rf_carve(c, bytes);
    }
}

static bool alloc_kv(struct rf_inkling_draft *d, uint32_t cap)
{
    uint16_t *k_tmp[RF_INKLING_DRAFT_LAYERS];
    uint16_t *v_tmp[RF_INKLING_DRAFT_LAYERS];
    struct rf_carver count = {0};
    carve_kv(cap, &count, k_tmp, v_tmp);
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, count.used)) ||
        !RF_HIP_CHECK(hipMemset(buf, 0, count.used))) {
        if (buf != nullptr) {
            (void)RF_HIP_CHECK(hipFree(buf));
        }
        return false;
    }
    struct rf_carver c = {.base = buf};
    carve_kv(cap, &c, d->k_cache, d->v_cache);
    d->kv_block = buf;
    d->kv_cap = cap;
    return true;
}

static bool ensure_kv_cap(struct rf_inkling_draft *d, uint32_t need)
{
    if (need <= d->kv_cap) {
        return true;
    }
    if (need > d->max_context) {
        return false;
    }
    uint32_t cap = d->kv_cap > 0 ? d->kv_cap : 1;
    while (cap < need) {
        cap = cap <= d->max_context / 2 ? cap * 2 : d->max_context;
    }
    uint16_t *new_k[RF_INKLING_DRAFT_LAYERS];
    uint16_t *new_v[RF_INKLING_DRAFT_LAYERS];
    struct rf_carver count = {0};
    carve_kv(cap, &count, new_k, new_v);
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, count.used))) {
        return false;
    }
    struct rf_carver c = {.base = buf};
    carve_kv(cap, &c, new_k, new_v);
    const size_t copy = (size_t)d->pos * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    bool ok = true;
    for (int i = 0; ok && copy > 0 && i < RF_INKLING_DRAFT_LAYERS; i++) {
        ok = RF_HIP_CHECK(hipMemcpy(new_k[i], d->k_cache[i], copy, hipMemcpyDeviceToDevice)) &&
             RF_HIP_CHECK(hipMemcpy(new_v[i], d->v_cache[i], copy, hipMemcpyDeviceToDevice));
    }
    if (!ok) {
        (void)RF_HIP_CHECK(hipFree(buf));
        return false;
    }
    if (d->kv_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->kv_block));
    }
    d->kv_block = buf;
    d->kv_cap = cap;
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        d->k_cache[i] = new_k[i];
        d->v_cache[i] = new_v[i];
    }
    return true;
}

bool rf_inkling_draft_create(const struct rf_inkling_draft_model *model,
                             const struct rf_inkling_model *target, uint32_t max_context,
                             struct rf_inkling_draft **out)
{
    /* rf_inkling_draft_block reads the target's output head (Q6_K or EXL3) */
    if (model == nullptr || target == nullptr ||
        (!target->is_exl3 && target->output.type != RF_Q6_K) || max_context == 0 ||
        max_context > RF_INKLING_DRAFT_MAX_KEYS - T) {
        return false;
    }
    struct rf_inkling_draft *d = calloc(1, sizeof *d);
    if (d == nullptr) {
        return false;
    }
    d->m = model;
    d->target = target;
    d->max_context = max_context;
    d->ok = RF_HIP_CHECK(hipStreamCreateWithFlags(&d->stream, hipStreamNonBlocking));
    d->attn_partial_floats =
        rf_inkling_draft_attention_partials(RF_INKLING_HEADS, T, max_context + T);
    struct rf_carver count = {0};
    carve_buffers(d, &count);
    void *block = nullptr;
    d->ok = d->ok && RF_HIP_CHECK(hipMalloc(&block, count.used)) &&
            RF_HIP_CHECK(hipMemset(block, 0, count.used));
    d->block = block;
    if (d->ok) {
        struct rf_carver c = {.base = block};
        carve_buffers(d, &c);
    }
    const uint32_t init_cap = max_context < DRAFT_KV_INIT_CAP ? max_context : DRAFT_KV_INIT_CAP;
    d->ok = d->ok && alloc_kv(d, init_cap);
    if (!d->ok) {
        rf_inkling_draft_free(d);
        return false;
    }
    rf_inkling_draft_reset(d);
    *out = d;
    return true;
}

void rf_inkling_draft_free(struct rf_inkling_draft *d)
{
    if (d == nullptr) {
        return;
    }
    if (d->kv_block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->kv_block));
    }
    if (d->block != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->block));
    }
    if (d->stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(d->stream));
    }
    free(d);
}

void rf_inkling_draft_reset(struct rf_inkling_draft *d)
{
    d->pos = 0;
    for (int i = 0; i < RF_INKLING_DRAFT_SNAPSHOTS; i++) {
        d->saved[i] = UINT32_MAX;
    }
}

bool rf_inkling_draft_save(struct rf_inkling_draft *d, uint32_t snapshot)
{
    if (snapshot >= RF_INKLING_DRAFT_SNAPSHOTS) {
        return false;
    }
    d->saved[snapshot] = UINT32_MAX;
    if (!RF_HIP_CHECK(hipMemcpy(d->saved_f_rnn[snapshot], d->f_rnn,
                                RF_INKLING_HIDDEN * sizeof(float), hipMemcpyDeviceToDevice))) {
        return false;
    }
    d->saved[snapshot] = d->pos;
    return true;
}

bool rf_inkling_draft_restore(struct rf_inkling_draft *d, uint32_t snapshot)
{
    if (snapshot >= RF_INKLING_DRAFT_SNAPSHOTS || d->saved[snapshot] == UINT32_MAX ||
        d->saved[snapshot] > d->pos ||
        !RF_HIP_CHECK(hipMemcpy(d->f_rnn, d->saved_f_rnn[snapshot],
                                RF_INKLING_HIDDEN * sizeof(float), hipMemcpyDeviceToDevice))) {
        return false;
    }
    d->pos = d->saved[snapshot];
    for (int i = 0; i < RF_INKLING_DRAFT_SNAPSHOTS; i++) {
        if (d->saved[i] != UINT32_MAX && d->saved[i] > d->pos) {
            d->saved[i] = UINT32_MAX;
        }
    }
    return true;
}

bool rf_inkling_draft_copy(struct rf_inkling_draft *d, const struct rf_inkling_draft *from)
{
    if (from->m != d->m || from->max_context != d->max_context || !ensure_kv_cap(d, from->pos)) {
        return false;
    }
    const size_t cache = (size_t)from->pos * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    bool ok = true;
    for (int i = 0; ok && cache > 0 && i < RF_INKLING_DRAFT_LAYERS; i++) {
        ok = RF_HIP_CHECK(
                 hipMemcpy(d->k_cache[i], from->k_cache[i], cache, hipMemcpyDeviceToDevice)) &&
             RF_HIP_CHECK(
                 hipMemcpy(d->v_cache[i], from->v_cache[i], cache, hipMemcpyDeviceToDevice));
    }
    ok = ok && RF_HIP_CHECK(hipMemcpy(d->f_rnn, from->f_rnn, RF_INKLING_HIDDEN * sizeof(float),
                                      hipMemcpyDeviceToDevice));
    for (int i = 0; ok && i < RF_INKLING_DRAFT_SNAPSHOTS; i++) {
        ok = RF_HIP_CHECK(hipMemcpy(d->saved_f_rnn[i], from->saved_f_rnn[i],
                                    RF_INKLING_HIDDEN * sizeof(float), hipMemcpyDeviceToDevice));
    }
    if (!ok) {
        return false;
    }
    d->pos = from->pos;
    for (int i = 0; i < RF_INKLING_DRAFT_SNAPSHOTS; i++) {
        d->saved[i] = from->saved[i];
    }
    return true;
}

bool rf_inkling_draft_seek(struct rf_inkling_draft *d, uint32_t pos)
{
    if (pos > d->max_context || !ensure_kv_cap(d, pos)) {
        return false;
    }
    rf_inkling_draft_reset(d);
    d->pos = pos;
    return true;
}

uint32_t rf_inkling_draft_position(const struct rf_inkling_draft *d)
{
    return d->pos;
}

struct inkling_draft_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t pos;
};

static constexpr uint32_t inkling_draft_magic = 0x49444B56u; /* "IDKV" */

bool rf_inkling_draft_save_state(struct rf_inkling_draft *d, struct rf_kvcache_io *io)
{
    if (d == nullptr || io == nullptr) {
        return false;
    }
    const struct inkling_draft_state_hdr hdr = {
        .magic = inkling_draft_magic, .version = 1u, .pos = d->pos};
    if (!rf_kvcache_write(io, &hdr, sizeof hdr) ||
        !rf_gpu_save_device(io, d->f_rnn, RF_INKLING_HIDDEN * sizeof(float), d->stream)) {
        return false;
    }
    const size_t bytes = (size_t)d->pos * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        if (!rf_gpu_save_device(io, d->k_cache[i], bytes, d->stream) ||
            !rf_gpu_save_device(io, d->v_cache[i], bytes, d->stream)) {
            return false;
        }
    }
    return true;
}

bool rf_inkling_draft_load_state(struct rf_inkling_draft *d, struct rf_kvcache_io *io,
                                 uint32_t *pos_out)
{
    if (d == nullptr || io == nullptr || pos_out == nullptr) {
        return false;
    }
    struct inkling_draft_state_hdr hdr = {0};
    if (!rf_kvcache_read(io, &hdr, sizeof hdr) || hdr.magic != inkling_draft_magic ||
        hdr.version != 1u || hdr.pos > d->max_context) {
        return false;
    }
    rf_inkling_draft_reset(d);
    if ((hdr.pos > 0 && !ensure_kv_cap(d, hdr.pos)) ||
        !rf_gpu_load_device(io, d->f_rnn, RF_INKLING_HIDDEN * sizeof(float), d->stream)) {
        rf_inkling_draft_reset(d);
        return false;
    }
    const size_t bytes = (size_t)hdr.pos * RF_INKLING_KV_WIDTH * sizeof(uint16_t);
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        if (!rf_gpu_load_device(io, d->k_cache[i], bytes, d->stream) ||
            !rf_gpu_load_device(io, d->v_cache[i], bytes, d->stream)) {
            rf_inkling_draft_reset(d);
            return false;
        }
    }
    d->pos = hdr.pos;
    *pos_out = hdr.pos;
    return true;
}

/* y (tokens x w->rows, dense) = w x (tokens x w->k, dense). */
static void q8_matvec(struct rf_inkling_draft *d, const struct rf_weight *w, const float *x,
                      float *y, uint32_t tokens)
{
    LAUNCH(d,
           rf_matvec_q8_0_tokens(w->data, w->rows, w->k, x, w->k, y, w->rows, tokens, d->stream));
}

/* K (normed, rotated) and V of n tokens to layer i's cache at positions pos .. pos + n - 1. */
static void store_kv(struct rf_inkling_draft *d, int i, const float *k_norm, uint32_t pos,
                     uint32_t n)
{
    const struct rf_inkling_draft_heads_args k = {.x = d->k,
                                                  .x_stride = RF_INKLING_KV_WIDTH,
                                                  .heads = RF_INKLING_HEADS_KV,
                                                  .tokens = n,
                                                  .weight = k_norm,
                                                  .eps = d->m->rms_eps,
                                                  .rope_base = d->m->rope_base,
                                                  .pos0 = pos,
                                                  .cache = d->k_cache[i],
                                                  .cache_pos0 = pos};
    LAUNCH(d, rf_inkling_draft_heads(&k, d->stream));
    const struct rf_inkling_draft_heads_args v = {.x = d->v,
                                                  .x_stride = RF_INKLING_KV_WIDTH,
                                                  .heads = RF_INKLING_HEADS_KV,
                                                  .tokens = n,
                                                  .cache = d->v_cache[i],
                                                  .cache_pos0 = pos};
    LAUNCH(d, rf_inkling_draft_heads(&v, d->stream));
}

/* Up to T tokens' K and V into every layer's cache from position pos. */
static void inject_kv(struct rf_inkling_draft *d, const float *features, uint32_t pos, uint32_t n)
{
    const struct rf_inkling_draft_model *m = d->m;
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        const struct draft_layer *y = &m->layers[i];
        LAUNCH(d, rf_inkling_feature_mix(features, RF_INKLING_FEATURES, y->ctx_mix,
                                         RF_INKLING_HIDDEN, n, d->h, d->stream));
        LAUNCH(d,
               rf_rms_norm(d->h, y->ctx_norm, n, RF_INKLING_HIDDEN, m->rms_eps, d->h, d->stream));
        q8_matvec(d, &y->k_ctx, d->h, d->k, n);
        q8_matvec(d, &y->v_ctx, d->h, d->v, n);
        store_kv(d, i, y->k_ctx_norm, pos, n);
    }
}

bool rf_inkling_draft_inject(struct rf_inkling_draft *d, const float *features, uint32_t n)
{
    if (features == nullptr || n == 0 || n > d->max_context - d->pos ||
        !ensure_kv_cap(d, d->pos + n)) {
        return false;
    }
    d->ok = true;
    const struct rf_inkling_draft_model *m = d->m;
    /* T tokens a launch, as the kernels take them; one wait for all (a prefill's pass waited
     * 256 times for 2048 tokens) */
    for (uint32_t t0 = 0; t0 < n; t0 += T) {
        inject_kv(d, features + (size_t)t0 * RF_INKLING_FEATURES * RF_INKLING_HIDDEN, d->pos + t0,
                  n - t0 < T ? n - t0 : T);
    }
    /* f_rnn of the last token only: a block reads that of the position before its anchor */
    const float *last = features + (size_t)(n - 1) * RF_INKLING_FEATURES * RF_INKLING_HIDDEN;
    LAUNCH(d, rf_inkling_feature_mix(last, RF_INKLING_FEATURES, m->markov_ctx_mix,
                                     RF_INKLING_HIDDEN, 1, d->f_rnn, d->stream));
    LAUNCH(d, rf_rms_norm(d->f_rnn, m->markov_ctx_norm, 1, RF_INKLING_HIDDEN, m->rms_eps, d->f_rnn,
                          d->stream));
    LAUNCH(d, hipStreamSynchronize(d->stream));
    if (d->ok) {
        d->pos += n;
    }
    return d->ok;
}

/* The block's input rows: the anchor's normed embedding, then the mask rows. */
static void block_input(struct rf_inkling_draft *d, int32_t anchor, uint32_t tokens)
{
    if (d->target->is_exl3) {
        const size_t row_u16 =
            (size_t)((RF_INKLING_HIDDEN + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP) *
            (1U + 16U * d->target->exl3_embd_bits);
        if (!rf_exl3_dequant_embed_row(d->target->exl3_embd + (size_t)anchor * row_u16,
                                       RF_INKLING_HIDDEN, d->target->exl3_embd_bits,
                                       d->target->exl3_embd_signs, d->embd)) {
            d->ok = false;
            return;
        }
    } else if (!rf_dequantize_row(RF_Q4_K, d->target->token_embd, (size_t)anchor, RF_INKLING_HIDDEN,
                                  d->embd)) {
        d->ok = false;
        return;
    }
    LAUNCH(d, hipMemcpyAsync(d->x, d->embd, sizeof d->embd, hipMemcpyHostToDevice, d->stream));
    LAUNCH(d, rf_rms_norm(d->x, d->m->token_embd_norm, 1, RF_INKLING_HIDDEN, d->m->rms_eps, d->x,
                          d->stream));
    if (tokens > 1) {
        LAUNCH(d, hipMemcpyAsync(d->x + RF_INKLING_HIDDEN, d->m->mask_embd,
                                 (size_t)(tokens - 1) * RF_INKLING_HIDDEN * sizeof(float),
                                 hipMemcpyDeviceToDevice, d->stream));
    }
    LAUNCH(d, hipMemcpyAsync(d->prev, &anchor, sizeof anchor, hipMemcpyHostToDevice, d->stream));
    /* both copies are from pageable host memory: done once the calls return */
}

static void block_layer(struct rf_inkling_draft *d, int i, uint32_t pos0, uint32_t tokens)
{
    const struct draft_layer *y = &d->m->layers[i];
    const float eps = d->m->rms_eps;
    LAUNCH(d, rf_rms_norm(d->x, y->attn_norm, tokens, RF_INKLING_HIDDEN, eps, d->h, d->stream));
    q8_matvec(d, &y->q, d->h, d->q, tokens);
    q8_matvec(d, &y->k, d->h, d->k, tokens);
    q8_matvec(d, &y->v, d->h, d->v, tokens);
    const struct rf_inkling_draft_heads_args q = {.x = d->q,
                                                  .x_stride = RF_INKLING_Q_WIDTH,
                                                  .heads = RF_INKLING_HEADS,
                                                  .tokens = tokens,
                                                  .weight = y->q_norm,
                                                  .eps = eps,
                                                  .rope_base = d->m->rope_base,
                                                  .pos0 = pos0,
                                                  .out = d->q,
                                                  .out_stride = RF_INKLING_Q_WIDTH};
    LAUNCH(d, rf_inkling_draft_heads(&q, d->stream));
    store_kv(d, i, y->k_norm, pos0, tokens);
    /* every block token sees the anchor's keys: the window is the anchor's */
    const uint32_t lo =
        y->swa && pos0 >= RF_INKLING_DRAFT_WINDOW ? pos0 - (RF_INKLING_DRAFT_WINDOW - 1) : 0;
    const struct rf_inkling_draft_attention_args a = {.q = d->q,
                                                      .q_stride = RF_INKLING_Q_WIDTH,
                                                      .k_cache = d->k_cache[i],
                                                      .v_cache = d->v_cache[i],
                                                      .key_lo = lo,
                                                      .key_hi = pos0 + tokens,
                                                      .heads = RF_INKLING_HEADS,
                                                      .heads_kv = RF_INKLING_HEADS_KV,
                                                      .scale = 1.0f /
                                                               sqrtf((float)RF_INKLING_DRAFT_HEAD),
                                                      .out = d->attn,
                                                      .out_stride = RF_INKLING_Q_WIDTH,
                                                      .tokens = tokens,
                                                      .partials = d->attn_partials,
                                                      .partial_floats = d->attn_partial_floats};
    LAUNCH(d, rf_inkling_draft_attention(&a, d->stream));
    q8_matvec(d, &y->out, d->attn, d->h, tokens);
    LAUNCH(d, rf_add(d->h, d->x, tokens * RF_INKLING_HIDDEN, d->x, d->stream));
    LAUNCH(d, rf_rms_norm(d->x, y->ffn_norm, tokens, RF_INKLING_HIDDEN, eps, d->h, d->stream));
    q8_matvec(d, &y->gate, d->h, d->gate, tokens);
    q8_matvec(d, &y->up, d->h, d->up, tokens);
    LAUNCH(d, rf_silu_mul(d->gate, d->up, tokens * RF_INKLING_DRAFT_FF, d->gate, d->stream));
    q8_matvec(d, &y->down, d->gate, d->h, tokens);
    LAUNCH(d, rf_add(d->h, d->x, tokens * RF_INKLING_HIDDEN, d->x, d->stream));
}

static bool draft_block_base(struct rf_inkling_draft *d, int32_t anchor, uint32_t n, float p_min)
{
    const uint32_t tokens = n + 1;
    if (n == 0 || tokens > T || anchor < 0 || anchor >= RF_INKLING_VOCAB ||
        !(p_min >= 0.0f && p_min <= 1.0f) || d->pos == 0 || d->pos + tokens > d->max_context + T ||
        !ensure_kv_cap(d, d->pos)) {
        return false;
    }
    d->ok = true;
    const struct rf_inkling_draft_model *m = d->m;
    const uint32_t pos0 = d->pos;
    block_input(d, anchor, tokens);
    for (int i = 0; i < RF_INKLING_DRAFT_LAYERS; i++) {
        block_layer(d, i, pos0, tokens);
    }
    /* the hidden states, and the base logits at the mask positions */
    LAUNCH(d, rf_rms_norm(d->x, m->output_norm, tokens, RF_INKLING_HIDDEN, m->rms_eps, d->h,
                          d->stream));
    if (d->target->is_exl3) {
        LAUNCH(d, rf_exl3_had128_in(d->h + RF_INKLING_HIDDEN, nullptr, RF_INKLING_HIDDEN,
                                    d->target->exl3_output.suh, RF_INKLING_HIDDEN, n, d->exl3_xh,
                                    d->stream));
        LAUNCH(d, rf_exl3_linear(&d->target->exl3_output, d->exl3_xh, n, d->base,
                                 RF_INKLING_VOCAB_PADDED, nullptr, 0, true, d->stream));
    } else {
        const struct rf_weight *out = &d->target->output;
        LAUNCH(d, rf_matvec_q6_k_tokens(out->data, RF_INKLING_VOCAB, out->k,
                                        d->h + RF_INKLING_HIDDEN, RF_INKLING_HIDDEN, d->base,
                                        RF_INKLING_VOCAB_PADDED, n, d->stream));
    }
    LAUNCH(d, hipMemsetAsync(d->state[0], 0, RF_INKLING_DRAFT_RANK * sizeof(float), d->stream));
    return true;
}

bool rf_inkling_draft_block(struct rf_inkling_draft *d, int32_t anchor, uint32_t n, float p_min,
                            int32_t *drafts, uint32_t *made)
{
    if (drafts == nullptr || made == nullptr || !draft_block_base(d, anchor, n, p_min)) {
        return false;
    }
    const struct rf_inkling_draft_model *m = d->m;
    /* the Markov chain: one position after another, greedy, until a draft is less likely
     * than p_min (that draft is dropped, and the steps after it do nothing) */
    LAUNCH(d, hipMemsetAsync(d->prev + T, 0, sizeof(int32_t), d->stream));
    int32_t *stop = p_min > 0.0f ? d->prev + T : nullptr;
    for (uint32_t i = 1; i <= n; i++) {
        const struct rf_inkling_markov_step_args s = {.w1 = m->markov_w1,
                                                      .vocab = RF_INKLING_VOCAB,
                                                      .prev = d->prev + (i - 1),
                                                      .state_in = d->state[(i - 1) % 2],
                                                      .hidden =
                                                          d->h + (size_t)i * RF_INKLING_HIDDEN,
                                                      .f_rnn = d->f_rnn,
                                                      .n = RF_INKLING_HIDDEN,
                                                      .joint = m->joint,
                                                      .joint_bias = m->joint_bias,
                                                      .state_out = d->state[i % 2],
                                                      .markov = d->markov,
                                                      .stop = stop};
        LAUNCH(d, rf_inkling_markov_step(&s, d->stream));
        const struct rf_inkling_markov_pick_args p = {.w2_q = m->markov_w2_q,
                                                      .w2_d = m->markov_w2_d,
                                                      .bias = m->markov_w2_bias,
                                                      .markov = d->markov,
                                                      .base = d->base + (size_t)(i - 1) *
                                                                            RF_INKLING_VOCAB_PADDED,
                                                      .rows = RF_INKLING_VOCAB,
                                                      .softcap = d->target->logit_softcap,
                                                      .partials = d->partials,
                                                      .pick = d->prev + i,
                                                      .p = d->p + i,
                                                      .stop = stop,
                                                      .step = (int32_t)i,
                                                      .p_min = p_min};
        LAUNCH(d, rf_inkling_markov_pick(&p, d->stream));
    }
    int32_t picked[T + 1];
    LAUNCH(d, hipMemcpyAsync(picked, d->prev, sizeof picked, hipMemcpyDeviceToHost, d->stream));
    LAUNCH(d, hipStreamSynchronize(d->stream));
    if (!d->ok) {
        return false;
    }
    /* picked[T] is the step whose draft fell under p_min */
    *made = picked[T] > 0 ? (uint32_t)picked[T] - 1 : n;
    for (uint32_t i = 0; i < *made; i++) {
        drafts[i] = picked[i + 1];
    }
    return true;
}

bool rf_inkling_draft_block_sample(struct rf_inkling_draft *d, int32_t anchor, uint32_t n,
                                   float p_min, const struct rf_sample_params *sp,
                                   rf_uniform_fn uniform, void *rng_ctx, int32_t *drafts,
                                   struct rf_draft_dist *dists, uint32_t *made)
{
    if (drafts == nullptr || dists == nullptr || made == nullptr || sp == nullptr ||
        uniform == nullptr) {
        return false;
    }
    *made = 0;
    if (sp->temperature <= 0.0f) {
        if (!rf_inkling_draft_block(d, anchor, n, p_min, drafts, made)) {
            return false;
        }
        for (uint32_t i = 0; i < *made; i++) {
            dists[i] = (struct rf_draft_dist){.ids = {drafts[i]}, .probs = {1.0f}, .count = 1};
        }
        return true;
    }
    if (!draft_block_base(d, anchor, n, p_min)) {
        return false;
    }
    const struct rf_inkling_draft_model *m = d->m;
    for (uint32_t i = 1; i <= n && d->ok; i++) {
        float *row_logits = d->base + (size_t)(i - 1) * RF_INKLING_VOCAB_PADDED;
        const struct rf_inkling_markov_step_args s = {.w1 = m->markov_w1,
                                                      .vocab = RF_INKLING_VOCAB,
                                                      .prev = d->prev + (i - 1),
                                                      .state_in = d->state[(i - 1) % 2],
                                                      .hidden =
                                                          d->h + (size_t)i * RF_INKLING_HIDDEN,
                                                      .f_rnn = d->f_rnn,
                                                      .n = RF_INKLING_HIDDEN,
                                                      .joint = m->joint,
                                                      .joint_bias = m->joint_bias,
                                                      .state_out = d->state[i % 2],
                                                      .markov = d->markov};
        LAUNCH(d, rf_inkling_markov_step(&s, d->stream));
        const struct rf_inkling_markov_pick_args p = {.w2_q = m->markov_w2_q,
                                                      .w2_d = m->markov_w2_d,
                                                      .bias = m->markov_w2_bias,
                                                      .markov = d->markov,
                                                      .base = row_logits,
                                                      .rows = RF_INKLING_VOCAB,
                                                      .softcap = d->target->logit_softcap,
                                                      .partials = d->partials,
                                                      .pick = d->prev + i,
                                                      .p = d->p + i,
                                                      .step = (int32_t)i,
                                                      .logits_out = row_logits};
        LAUNCH(d, rf_inkling_markov_pick(&p, d->stream));
        LAUNCH(d, rf_top_k(row_logits, RF_INKLING_VOCAB, 1, RF_INKLING_VOCAB_PADDED, RF_TOP_K_MAX,
                           d->top_scratch, d->top_ids, d->top_vals, d->stream));
        int32_t ids[RF_TOP_K_MAX] = {0};
        float vals[RF_TOP_K_MAX] = {0};
        LAUNCH(d, hipMemcpyAsync(ids, d->top_ids, sizeof ids, hipMemcpyDeviceToHost, d->stream));
        LAUNCH(d, hipMemcpyAsync(vals, d->top_vals, sizeof vals, hipMemcpyDeviceToHost, d->stream));
        LAUNCH(d, hipStreamSynchronize(d->stream));
        if (!d->ok) {
            return false;
        }
        int32_t pick = -1;
        if (!rf_sample_topk_draft(ids, vals, RF_TOP_K_MAX, p_min, sp, uniform, rng_ctx, &pick,
                                  &dists[i - 1]) ||
            pick < 0 || pick >= RF_INKLING_VOCAB) {
            break;
        }
        drafts[i - 1] = pick;
        (*made)++;
        if (i < n) {
            LAUNCH(d, hipMemcpyAsync(d->prev + i, &pick, sizeof pick, hipMemcpyHostToDevice,
                                     d->stream));
        }
    }
    return d->ok;
}

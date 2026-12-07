#include "rf_draft.h"

#include "rf_draft_ops.h"
#include "rf_forward.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_model.h"
#include "rf_ops.h"
#include "rf_quant.h"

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
    float ctx_mix[RF_FEATURES]; /* host */
    struct rf_weight q, k, v, out, k_ctx, v_ctx, gate, up, down;
};

struct rf_draft_model {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;

    float rms_eps;
    float rope_base;

    const float *token_embd_norm;
    const float *output_norm;
    const float *mask_embd; /* RF_DRAFT_BLOCK - 1 rows */
    const float *markov_ctx_norm;
    float markov_ctx_mix[RF_FEATURES]; /* host */
    const uint16_t *markov_w1;         /* BF16, RF_VOCAB x RF_DRAFT_RANK */
    const uint16_t *markov_w2;
    int8_t *markov_w2_q;   /* rf_markov_w2_quantize of markov_w2 (device) */
    uint16_t *markov_w2_d; /* and its scales */
    const float *markov_w2_bias;
    const uint16_t *joint; /* BF16, 3 rank x (2 rank + 2 hidden) */
    const float *joint_bias;
    struct draft_layer layers[RF_DRAFT_LAYERS];
};

struct loader {
    struct rf_draft_model *m;
    char *error;
    size_t error_size;
    bool ok;
};

[[gnu::format(printf, 2, 3)]] static void fail(struct loader *l, const char *format, ...)
{
    if (!l->ok) {
        return;
    }
    l->ok = false;
    if (l->error != nullptr && l->error_size > 0) {
        va_list args;
        va_start(args, format);
        (void)vsnprintf(l->error, l->error_size, format, args);
        va_end(args);
    }
}

/* The named tensor of type `type` and dimensions ne[0], ne[1] (ne1 1: a vector). */
static const struct rf_gguf_tensor *tensor(struct loader *l, const char *name, enum rf_qtype type,
                                           uint64_t ne0, uint64_t ne1)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&l->m->gguf, name);
    if (t == nullptr) {
        fail(l, "tensor %s is missing", name);
        return nullptr;
    }
    if (t->type != type || t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
        fail(l, "tensor %s is not %s [%llu, %llu]", name, rf_qtype_name(type),
             (unsigned long long)ne0, (unsigned long long)ne1);
        return nullptr;
    }
    return t;
}

static const void *device_of(const struct loader *l, const struct rf_gguf_tensor *t)
{
    return t != nullptr && l->m->device != nullptr ? l->m->device + t->offset : nullptr;
}

static const float *vec(struct loader *l, const char *name, uint64_t ne0, uint64_t ne1)
{
    return device_of(l, tensor(l, name, RF_F32, ne0, ne1));
}

static const uint16_t *bf16(struct loader *l, const char *name, uint64_t ne0, uint64_t ne1)
{
    return device_of(l, tensor(l, name, RF_BF16, ne0, ne1));
}

static struct rf_weight q8(struct loader *l, const char *name, uint64_t k, uint64_t rows)
{
    const struct rf_gguf_tensor *t = tensor(l, name, RF_Q8_0, k, rows);
    return (struct rf_weight){
        .data = device_of(l, t), .type = RF_Q8_0, .rows = (uint32_t)rows, .k = (uint32_t)k};
}

/* An F32 vector of RF_FEATURES read on the host, from the mapping. */
static void host_mix(struct loader *l, const char *name, float *out)
{
    const struct rf_gguf_tensor *t = tensor(l, name, RF_F32, RF_FEATURES, 1);
    if (t != nullptr) {
        memcpy(out, t->data, RF_FEATURES * sizeof(float));
    }
}

static uint64_t key_uint(struct loader *l, const char *key)
{
    uint64_t v = 0;
    if (!rf_gguf_get_uint(&l->m->gguf, key, &v)) {
        fail(l, "key %s is missing", key);
    }
    return v;
}

static float key_float(struct loader *l, const char *key)
{
    double v = 0.0;
    if (!rf_gguf_get_float(&l->m->gguf, key, &v)) {
        fail(l, "key %s is missing", key);
    }
    return (float)v;
}

/* key holds the given array of n integers (I32) or booleans. */
static void expect_array(struct loader *l, const char *key, enum rf_gguf_value_type type,
                         const int32_t *want, uint64_t n)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(&l->m->gguf, key);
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
        fail(l, "key %s is not what rifosh expects", key);
    }
}

static void check_header(struct loader *l)
{
    struct rf_gguf_string arch = {0};
    if (!rf_gguf_get_string(&l->m->gguf, "general.architecture", &arch) ||
        !rf_gguf_string_eq(arch, "dflash")) {
        fail(l, "not a dflash model");
        return;
    }
    static const struct {
        const char *key;
        uint64_t want;
    } uints[] = {
        {"dflash.block_count", RF_DRAFT_LAYERS},
        {"dflash.embedding_length", RF_HIDDEN},
        {"dflash.feed_forward_length", RF_DRAFT_FF},
        {"dflash.attention.head_count", RF_HEADS},
        {"dflash.attention.head_count_kv", RF_HEADS_KV},
        {"dflash.attention.key_length", RF_DRAFT_HEAD},
        {"dflash.attention.value_length", RF_DRAFT_HEAD},
        {"dflash.rope.dimension_count", RF_DRAFT_HEAD},
        {"dflash.attention.sliding_window", RF_DRAFT_WINDOW},
        {"dflash.block_size", RF_DRAFT_BLOCK},
    };
    for (size_t i = 0; i < sizeof uints / sizeof uints[0]; i++) {
        if (key_uint(l, uints[i].key) != uints[i].want) {
            fail(l, "key %s is not %llu", uints[i].key, (unsigned long long)uints[i].want);
        }
    }
    static const int32_t layers[RF_FEATURES] = {5, 23, 41, 48};
    expect_array(l, "dflash.target_layers", RF_GGUF_I32, layers, RF_FEATURES);
    static const int32_t pattern[RF_DRAFT_LAYERS] = {1, 0, 1};
    expect_array(l, "dflash.attention.sliding_window_pattern", RF_GGUF_BOOL, pattern,
                 RF_DRAFT_LAYERS);
    /* the variant rifosh implements: anchor first, Markov head with context, no confidence */
    static const struct {
        const char *key;
        uint64_t want;
    } flags[] = {{"dflash.sample_from_anchor", 0},
                 {"dflash.has_confidence_head", 0},
                 {"dflash.has_markov_context", 1}};
    for (size_t i = 0; i < sizeof flags / sizeof flags[0]; i++) {
        const struct rf_gguf_kv *kv = rf_gguf_find_kv(&l->m->gguf, flags[i].key);
        if (kv == nullptr || kv->type != RF_GGUF_BOOL || kv->value.u != flags[i].want) {
            fail(l, "key %s is not %s", flags[i].key, flags[i].want != 0 ? "true" : "false");
        }
    }
    l->m->rms_eps = key_float(l, "dflash.attention.layer_norm_rms_epsilon");
    l->m->rope_base = key_float(l, "dflash.rope.freq_base");
}

static void load_tensors(struct loader *l)
{
    struct rf_draft_model *m = l->m;
    const uint64_t joint_width = 2 * (uint64_t)RF_DRAFT_RANK + 2 * (uint64_t)RF_HIDDEN;
    m->token_embd_norm = vec(l, "token_embd_norm.weight", RF_HIDDEN, 1);
    m->output_norm = vec(l, "output_norm.weight", RF_HIDDEN, 1);
    m->mask_embd = vec(l, "mask_embd.weight", RF_HIDDEN, RF_DRAFT_BLOCK - 1);
    m->markov_ctx_norm = vec(l, "markov_ctx_norm.weight", RF_HIDDEN, 1);
    host_mix(l, "markov_ctx_mix.weight", m->markov_ctx_mix);
    m->markov_w1 = bf16(l, "markov_w1.weight", RF_DRAFT_RANK, RF_VOCAB);
    m->markov_w2 = bf16(l, "markov_w2.weight", RF_DRAFT_RANK, RF_VOCAB);
    m->markov_w2_bias = vec(l, "markov_w2.bias", RF_VOCAB, 1);
    m->joint = bf16(l, "joint_proj.weight", joint_width, 3 * (uint64_t)RF_DRAFT_RANK);
    m->joint_bias = vec(l, "joint_proj.bias", 3 * (uint64_t)RF_DRAFT_RANK, 1);
    for (int i = 0; i < RF_DRAFT_LAYERS && l->ok; i++) {
        struct draft_layer *y = &m->layers[i];
        char name[96];
#define NAME(what) ((void)snprintf(name, sizeof name, "blk.%d.%s", i, what), name)
        y->swa = i != 1;
        y->attn_norm = vec(l, NAME("attn_norm.weight"), RF_HIDDEN, 1);
        y->q_norm = vec(l, NAME("attn_q_norm.weight"), RF_DRAFT_HEAD, 1);
        y->k_norm = vec(l, NAME("attn_k_norm.weight"), RF_DRAFT_HEAD, 1);
        y->k_ctx_norm = vec(l, NAME("attn_k_ctx_norm.weight"), RF_DRAFT_HEAD, 1);
        y->ctx_norm = vec(l, NAME("ctx_norm.weight"), RF_HIDDEN, 1);
        y->ffn_norm = vec(l, NAME("ffn_norm.weight"), RF_HIDDEN, 1);
        host_mix(l, NAME("ctx_mix.weight"), y->ctx_mix);
        y->q = q8(l, NAME("attn_q.weight"), RF_HIDDEN, RF_Q_WIDTH);
        y->k = q8(l, NAME("attn_k.weight"), RF_HIDDEN, RF_KV_WIDTH);
        y->v = q8(l, NAME("attn_v.weight"), RF_HIDDEN, RF_KV_WIDTH);
        y->k_ctx = q8(l, NAME("attn_k_ctx.weight"), RF_HIDDEN, RF_KV_WIDTH);
        y->v_ctx = q8(l, NAME("attn_v_ctx.weight"), RF_HIDDEN, RF_KV_WIDTH);
        y->out = q8(l, NAME("attn_output.weight"), RF_Q_WIDTH, RF_HIDDEN);
        y->gate = q8(l, NAME("ffn_gate.weight"), RF_HIDDEN, RF_DRAFT_FF);
        y->up = q8(l, NAME("ffn_up.weight"), RF_HIDDEN, RF_DRAFT_FF);
        y->down = q8(l, NAME("ffn_down.weight"), RF_DRAFT_FF, RF_HIDDEN);
#undef NAME
    }
}

static bool upload(struct loader *l)
{
    struct rf_draft_model *m = l->m;
    m->device_size = m->gguf.file_size - (size_t)(m->gguf.data - m->gguf.file);
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, m->device_size))) {
        fail(l, "cannot allocate %zu bytes of device memory", m->device_size);
        return false;
    }
    m->device = device;
    if (!rf_loader_upload(&m->gguf, m->gguf.data, m->device_size, m->device)) {
        fail(l, "copying the drafter to the device failed");
        return false;
    }
    return true;
}

/* The Markov head's w2 as Q8_0 (rf_markov_w2_quantize), which rf_markov_pick reads in half
 * the bytes (notes/2026-12-04-batch-segments.md). */
static void quantize_w2(struct loader *l)
{
    struct rf_draft_model *m = l->m;
    void *q = nullptr;
    void *d = nullptr;
    const size_t values = (size_t)RF_VOCAB * RF_DRAFT_RANK;
    if (!RF_HIP_CHECK(hipMalloc(&q, values)) ||
        !RF_HIP_CHECK(hipMalloc(&d, values / 32 * sizeof(uint16_t)))) {
        (void)RF_HIP_CHECK(hipFree(q));
        fail(l, "cannot allocate the quantized Markov head");
        return;
    }
    m->markov_w2_q = q;
    m->markov_w2_d = d;
    if (!RF_HIP_CHECK(rf_markov_w2_quantize(m->markov_w2, RF_VOCAB, m->markov_w2_q, m->markov_w2_d,
                                            nullptr)) ||
        !RF_HIP_CHECK(hipDeviceSynchronize())) {
        fail(l, "quantizing the Markov head failed");
    }
}

bool rf_draft_model_load(const char *path, struct rf_draft_model **out, char *error,
                         size_t error_size)
{
    struct rf_draft_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct loader l = {.m = m, .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    check_header(&l);
    if (l.ok) {
        load_tensors(&l); /* checks shapes before the copy */
    }
    if (l.ok && upload(&l)) {
        load_tensors(&l);
    }
    if (l.ok) {
        quantize_w2(&l);
    }
    if (!l.ok) {
        rf_draft_model_free(m);
        return false;
    }
    *out = m;
    return true;
}

void rf_draft_model_free(struct rf_draft_model *model)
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
    T = RF_DRAFT_BLOCK
};

struct rf_draft {
    const struct rf_draft_model *m;
    const struct rf_model *target;
    hipStream_t stream;
    uint32_t max_context;
    uint32_t pos; /* injected positions */
    bool ok;

    uint16_t *k_cache[RF_DRAFT_LAYERS]; /* (max_context + T) x RF_KV_WIDTH f16 */
    uint16_t *v_cache[RF_DRAFT_LAYERS];
    float *f_rnn; /* of the last injected position */

    /* scratch, T tokens each */
    float *x, *h, *q, *k, *v, *attn, *gate, *up, *base, *partials, *p;
    float *attn_partials; /* rf_draft_attention's, for max_context + T keys */
    size_t attn_partial_floats;
    float *state[2];
    float *markov;
    int32_t *prev; /* T + 1: the anchor, then each draft, then the stop step (0: none) */
    float embd[RF_HIDDEN];
};

#define LAUNCH(d, expr)                                                                            \
    do {                                                                                           \
        if ((d)->ok && !RF_HIP_CHECK(expr)) {                                                      \
            (d)->ok = false;                                                                       \
        }                                                                                          \
    } while (0)

static void *alloc(struct rf_draft *d, size_t bytes)
{
    void *p = nullptr;
    if (d->ok && (!RF_HIP_CHECK(hipMalloc(&p, bytes)) || !RF_HIP_CHECK(hipMemset(p, 0, bytes)))) {
        d->ok = false;
    }
    return p;
}

bool rf_draft_create(const struct rf_draft_model *model, const struct rf_model *target,
                     uint32_t max_context, struct rf_draft **out)
{
    if (model == nullptr || target == nullptr || max_context == 0 ||
        max_context > RF_DRAFT_MAX_KEYS - T) {
        return false;
    }
    struct rf_draft *d = calloc(1, sizeof *d);
    if (d == nullptr) {
        return false;
    }
    d->m = model;
    d->target = target;
    d->max_context = max_context;
    d->ok = RF_HIP_CHECK(hipStreamCreateWithFlags(&d->stream, hipStreamNonBlocking));
    const size_t rows = (size_t)max_context + T;
    for (int i = 0; i < RF_DRAFT_LAYERS; i++) {
        d->k_cache[i] = alloc(d, rows * RF_KV_WIDTH * sizeof(uint16_t));
        d->v_cache[i] = alloc(d, rows * RF_KV_WIDTH * sizeof(uint16_t));
    }
    d->f_rnn = alloc(d, RF_HIDDEN * sizeof(float));
    d->x = alloc(d, T * RF_HIDDEN * sizeof(float));
    d->h = alloc(d, T * RF_HIDDEN * sizeof(float));
    d->q = alloc(d, T * RF_Q_WIDTH * sizeof(float));
    d->k = alloc(d, T * RF_KV_WIDTH * sizeof(float));
    d->v = alloc(d, T * RF_KV_WIDTH * sizeof(float));
    d->attn = alloc(d, T * RF_Q_WIDTH * sizeof(float));
    d->gate = alloc(d, T * RF_DRAFT_FF * sizeof(float));
    d->up = alloc(d, T * RF_DRAFT_FF * sizeof(float));
    d->base = alloc(d, (T - 1) * (size_t)RF_VOCAB_PADDED * sizeof(float));
    d->partials = alloc(d, rf_markov_pick_partials(RF_VOCAB) * sizeof(float));
    d->p = alloc(d, T * sizeof(float));
    d->attn_partial_floats = rf_draft_attention_partials(RF_HEADS, T, max_context + T);
    d->attn_partials = alloc(d, d->attn_partial_floats * sizeof(float));
    d->state[0] = alloc(d, RF_DRAFT_RANK * sizeof(float));
    d->state[1] = alloc(d, RF_DRAFT_RANK * sizeof(float));
    d->markov = alloc(d, RF_DRAFT_RANK * sizeof(float));
    d->prev = alloc(d, (T + 1) * sizeof(int32_t));
    if (!d->ok) {
        rf_draft_free(d);
        return false;
    }
    *out = d;
    return true;
}

void rf_draft_free(struct rf_draft *d)
{
    if (d == nullptr) {
        return;
    }
    void *buffers[] = {
        d->f_rnn,        d->x,    d->h,        d->q, d->k,        d->v,        d->attn,   d->gate,
        d->up,           d->base, d->partials, d->p, d->state[0], d->state[1], d->markov, d->prev,
        d->attn_partials};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; i++) {
        if (buffers[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(buffers[i]));
        }
    }
    for (int i = 0; i < RF_DRAFT_LAYERS; i++) {
        if (d->k_cache[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(d->k_cache[i]));
        }
        if (d->v_cache[i] != nullptr) {
            (void)RF_HIP_CHECK(hipFree(d->v_cache[i]));
        }
    }
    if (d->stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(d->stream));
    }
    free(d);
}

void rf_draft_reset(struct rf_draft *d)
{
    d->pos = 0;
}

bool rf_draft_seek(struct rf_draft *d, uint32_t pos)
{
    if (pos > d->max_context) {
        return false;
    }
    d->pos = pos;
    return true;
}

uint32_t rf_draft_position(const struct rf_draft *d)
{
    return d->pos;
}

/* y (tokens x w->rows, dense) = w x (tokens x w->k, dense). */
static void q8_matvec(struct rf_draft *d, const struct rf_weight *w, const float *x, float *y,
                      uint32_t tokens)
{
    LAUNCH(d,
           rf_matvec_q8_0_tokens(w->data, w->rows, w->k, x, w->k, y, w->rows, tokens, d->stream));
}

/* K (normed, rotated) and V of n tokens to layer i's cache at positions pos .. pos + n - 1. */
static void store_kv(struct rf_draft *d, int i, const float *k_norm, uint32_t pos, uint32_t n)
{
    const struct rf_draft_heads_args k = {.x = d->k,
                                          .x_stride = RF_KV_WIDTH,
                                          .heads = RF_HEADS_KV,
                                          .tokens = n,
                                          .weight = k_norm,
                                          .eps = d->m->rms_eps,
                                          .rope_base = d->m->rope_base,
                                          .pos0 = pos,
                                          .cache = d->k_cache[i],
                                          .cache_pos0 = pos};
    LAUNCH(d, rf_draft_heads(&k, d->stream));
    const struct rf_draft_heads_args v = {.x = d->v,
                                          .x_stride = RF_KV_WIDTH,
                                          .heads = RF_HEADS_KV,
                                          .tokens = n,
                                          .cache = d->v_cache[i],
                                          .cache_pos0 = pos};
    LAUNCH(d, rf_draft_heads(&v, d->stream));
}

/* Up to T tokens' K and V into every layer's cache from position pos. */
static void inject_kv(struct rf_draft *d, const float *features, uint32_t pos, uint32_t n)
{
    const struct rf_draft_model *m = d->m;
    for (int i = 0; i < RF_DRAFT_LAYERS; i++) {
        const struct draft_layer *y = &m->layers[i];
        LAUNCH(d, rf_feature_mix(features, RF_FEATURES, y->ctx_mix, RF_HIDDEN, n, d->h, d->stream));
        LAUNCH(d, rf_rms_norm(d->h, y->ctx_norm, n, RF_HIDDEN, m->rms_eps, d->h, d->stream));
        q8_matvec(d, &y->k_ctx, d->h, d->k, n);
        q8_matvec(d, &y->v_ctx, d->h, d->v, n);
        store_kv(d, i, y->k_ctx_norm, pos, n);
    }
}

bool rf_draft_inject(struct rf_draft *d, const float *features, uint32_t n)
{
    if (features == nullptr || n == 0 || n > d->max_context - d->pos) {
        return false;
    }
    d->ok = true;
    const struct rf_draft_model *m = d->m;
    /* T tokens a launch, as the kernels take them; one wait for all (a prefill's pass waited
     * 256 times for 2048 tokens) */
    for (uint32_t t0 = 0; t0 < n; t0 += T) {
        inject_kv(d, features + (size_t)t0 * RF_FEATURES * RF_HIDDEN, d->pos + t0,
                  n - t0 < T ? n - t0 : T);
    }
    /* f_rnn of the last token only: a block reads that of the position before its anchor */
    const float *last = features + (size_t)(n - 1) * RF_FEATURES * RF_HIDDEN;
    LAUNCH(d,
           rf_feature_mix(last, RF_FEATURES, m->markov_ctx_mix, RF_HIDDEN, 1, d->f_rnn, d->stream));
    LAUNCH(d, rf_rms_norm(d->f_rnn, m->markov_ctx_norm, 1, RF_HIDDEN, m->rms_eps, d->f_rnn,
                          d->stream));
    LAUNCH(d, hipStreamSynchronize(d->stream));
    if (d->ok) {
        d->pos += n;
    }
    return d->ok;
}

/* The block's input rows: the anchor's normed embedding, then the mask rows. */
static void block_input(struct rf_draft *d, int32_t anchor, uint32_t tokens)
{
    const size_t row_bytes = rf_qtype_row_bytes(RF_Q4_K, RF_HIDDEN);
    if (!rf_dequantize(RF_Q4_K, d->target->token_embd + (size_t)anchor * row_bytes,
                       RF_HIDDEN / RF_Q4_K_BLOCK_WEIGHTS, d->embd)) {
        d->ok = false;
        return;
    }
    LAUNCH(d, hipMemcpyAsync(d->x, d->embd, sizeof d->embd, hipMemcpyHostToDevice, d->stream));
    LAUNCH(d,
           rf_rms_norm(d->x, d->m->token_embd_norm, 1, RF_HIDDEN, d->m->rms_eps, d->x, d->stream));
    if (tokens > 1) {
        LAUNCH(d, hipMemcpyAsync(d->x + RF_HIDDEN, d->m->mask_embd,
                                 (size_t)(tokens - 1) * RF_HIDDEN * sizeof(float),
                                 hipMemcpyDeviceToDevice, d->stream));
    }
    LAUNCH(d, hipMemcpyAsync(d->prev, &anchor, sizeof anchor, hipMemcpyHostToDevice, d->stream));
    /* both copies are from pageable host memory: done once the calls return */
}

static void block_layer(struct rf_draft *d, int i, uint32_t pos0, uint32_t tokens)
{
    const struct draft_layer *y = &d->m->layers[i];
    const float eps = d->m->rms_eps;
    LAUNCH(d, rf_rms_norm(d->x, y->attn_norm, tokens, RF_HIDDEN, eps, d->h, d->stream));
    q8_matvec(d, &y->q, d->h, d->q, tokens);
    q8_matvec(d, &y->k, d->h, d->k, tokens);
    q8_matvec(d, &y->v, d->h, d->v, tokens);
    const struct rf_draft_heads_args q = {.x = d->q,
                                          .x_stride = RF_Q_WIDTH,
                                          .heads = RF_HEADS,
                                          .tokens = tokens,
                                          .weight = y->q_norm,
                                          .eps = eps,
                                          .rope_base = d->m->rope_base,
                                          .pos0 = pos0,
                                          .out = d->q,
                                          .out_stride = RF_Q_WIDTH};
    LAUNCH(d, rf_draft_heads(&q, d->stream));
    store_kv(d, i, y->k_norm, pos0, tokens);
    /* every block token sees the anchor's keys: the window is the anchor's */
    const uint32_t lo = y->swa && pos0 >= RF_DRAFT_WINDOW ? pos0 - (RF_DRAFT_WINDOW - 1) : 0;
    const struct rf_draft_attention_args a = {.q = d->q,
                                              .q_stride = RF_Q_WIDTH,
                                              .k_cache = d->k_cache[i],
                                              .v_cache = d->v_cache[i],
                                              .key_lo = lo,
                                              .key_hi = pos0 + tokens,
                                              .heads = RF_HEADS,
                                              .heads_kv = RF_HEADS_KV,
                                              .scale = 1.0f / sqrtf((float)RF_DRAFT_HEAD),
                                              .out = d->attn,
                                              .out_stride = RF_Q_WIDTH,
                                              .tokens = tokens,
                                              .partials = d->attn_partials,
                                              .partial_floats = d->attn_partial_floats};
    LAUNCH(d, rf_draft_attention(&a, d->stream));
    q8_matvec(d, &y->out, d->attn, d->h, tokens);
    LAUNCH(d, rf_add(d->h, d->x, tokens * RF_HIDDEN, d->x, d->stream));
    LAUNCH(d, rf_rms_norm(d->x, y->ffn_norm, tokens, RF_HIDDEN, eps, d->h, d->stream));
    q8_matvec(d, &y->gate, d->h, d->gate, tokens);
    q8_matvec(d, &y->up, d->h, d->up, tokens);
    LAUNCH(d, rf_silu_mul(d->gate, d->up, tokens * RF_DRAFT_FF, d->gate, d->stream));
    q8_matvec(d, &y->down, d->gate, d->h, tokens);
    LAUNCH(d, rf_add(d->h, d->x, tokens * RF_HIDDEN, d->x, d->stream));
}

bool rf_draft_block(struct rf_draft *d, int32_t anchor, uint32_t n, float p_min, int32_t *drafts,
                    uint32_t *made)
{
    const uint32_t tokens = n + 1;
    if (n == 0 || tokens > T || anchor < 0 || anchor >= RF_VOCAB || drafts == nullptr ||
        made == nullptr || !(p_min >= 0.0f && p_min <= 1.0f) || d->pos == 0 ||
        d->pos + tokens > d->max_context + T) {
        return false;
    }
    d->ok = true;
    const struct rf_draft_model *m = d->m;
    const uint32_t pos0 = d->pos;
    block_input(d, anchor, tokens);
    for (int i = 0; i < RF_DRAFT_LAYERS; i++) {
        block_layer(d, i, pos0, tokens);
    }
    /* the hidden states, and the base logits at the mask positions */
    LAUNCH(d, rf_rms_norm(d->x, m->output_norm, tokens, RF_HIDDEN, m->rms_eps, d->h, d->stream));
    const struct rf_weight *out = &d->target->output;
    LAUNCH(d, rf_matvec_q6_k_tokens(out->data, RF_VOCAB, out->k, d->h + RF_HIDDEN, RF_HIDDEN,
                                    d->base, RF_VOCAB_PADDED, n, d->stream));
    /* the Markov chain: one position after another, greedy, until a draft is less likely
     * than p_min (that draft is dropped, and the steps after it do nothing) */
    LAUNCH(d, hipMemsetAsync(d->state[0], 0, RF_DRAFT_RANK * sizeof(float), d->stream));
    LAUNCH(d, hipMemsetAsync(d->prev + T, 0, sizeof(int32_t), d->stream));
    int32_t *stop = p_min > 0.0f ? d->prev + T : nullptr;
    for (uint32_t i = 1; i <= n; i++) {
        const struct rf_markov_step_args s = {.w1 = m->markov_w1,
                                              .vocab = RF_VOCAB,
                                              .prev = d->prev + (i - 1),
                                              .state_in = d->state[(i - 1) % 2],
                                              .hidden = d->h + (size_t)i * RF_HIDDEN,
                                              .f_rnn = d->f_rnn,
                                              .n = RF_HIDDEN,
                                              .joint = m->joint,
                                              .joint_bias = m->joint_bias,
                                              .state_out = d->state[i % 2],
                                              .markov = d->markov,
                                              .stop = stop};
        LAUNCH(d, rf_markov_step(&s, d->stream));
        const struct rf_markov_pick_args p = {.w2_q = m->markov_w2_q,
                                              .w2_d = m->markov_w2_d,
                                              .bias = m->markov_w2_bias,
                                              .markov = d->markov,
                                              .base = d->base + (size_t)(i - 1) * RF_VOCAB_PADDED,
                                              .rows = RF_VOCAB,
                                              .softcap = d->target->logit_softcap,
                                              .partials = d->partials,
                                              .pick = d->prev + i,
                                              .p = d->p + i,
                                              .stop = stop,
                                              .step = (int32_t)i,
                                              .p_min = p_min};
        LAUNCH(d, rf_markov_pick(&p, d->stream));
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

#include "rf_model.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Loading context: the model being filled and where to report the first problem. */
struct loader {
    struct rf_model *m;
    char *error;
    size_t error_size;
    bool ok;
};

[[gnu::format(printf, 2, 3)]] static void fail(struct loader *l, const char *format, ...)
{
    if (!l->ok) {
        return; /* keep the first message */
    }
    l->ok = false;
    if (l->error != nullptr && l->error_size > 0) {
        va_list args;
        va_start(args, format);
        (void)vsnprintf(l->error, l->error_size, format, args);
        va_end(args);
    }
}

/* The tensor named by the format, checked to have exactly the dimensions given (ne[0] first). */
[[gnu::format(printf, 5, 6)]] static const struct rf_gguf_tensor *
find(struct loader *l, uint32_t ndim, const uint64_t *ne, bool optional, const char *format, ...)
{
    char name[96];
    va_list args;
    va_start(args, format);
    (void)vsnprintf(name, sizeof name, format, args);
    va_end(args);
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&l->m->gguf, name);
    if (t == nullptr) {
        if (!optional) {
            fail(l, "tensor %s is missing", name);
        }
        return nullptr;
    }
    bool shape_ok = t->ndim == ndim;
    for (uint32_t i = 0; i < ndim && shape_ok; i++) {
        shape_ok = t->ne[i] == ne[i];
    }
    if (!shape_ok) {
        fail(l, "tensor %s has an unexpected shape", name);
        return nullptr;
    }
    return t;
}

/* Null until the data section is on the device (the checking pass). */
static const void *device_data(const struct loader *l, const struct rf_gguf_tensor *t)
{
    return t != nullptr && l->m->device != nullptr ? l->m->device + t->offset : nullptr;
}

/* An F32 tensor of the given shape, as a device pointer; null if missing or wrong. */
static const float *vector(struct loader *l, const char *name, uint64_t ne0, uint64_t ne1,
                           bool optional)
{
    const uint64_t ne[2] = {ne0, ne1};
    const struct rf_gguf_tensor *t = find(l, ne1 > 1 ? 2 : 1, ne, optional, "%s", name);
    if (t != nullptr && t->type != RF_F32) {
        fail(l, "tensor %s is %s, not f32", name, rf_qtype_name(t->type));
        return nullptr;
    }
    return device_data(l, t);
}

/* A matrix of `rows` rows of k (times `experts` if > 1) in one of the types rifosh supports. */
static struct rf_weight matrix(struct loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts)
{
    const uint64_t ne[3] = {k, rows, experts};
    const struct rf_gguf_tensor *t = find(l, experts > 1 ? 3 : 2, ne, false, "%s", name);
    if (t == nullptr) {
        return (struct rf_weight){0};
    }
    if (!rf_qtype_supported(t->type)) {
        fail(l, "tensor %s is %s, which rifosh does not read", name, rf_qtype_name(t->type));
        return (struct rf_weight){0};
    }
    return (struct rf_weight){
        .data = device_data(l, t), .type = t->type, .rows = (uint32_t)rows, .k = (uint32_t)k};
}

static float hparam_float(struct loader *l, const char *key)
{
    double value = 0.0;
    char full[96];
    (void)snprintf(full, sizeof full, "inkling2_loop.%s", key);
    if (!rf_gguf_get_float(&l->m->gguf, full, &value)) {
        fail(l, "key %s is missing", full);
    }
    return (float)value;
}

static void expect_uint(struct loader *l, const char *key, uint64_t want)
{
    uint64_t value = 0;
    char full[96];
    (void)snprintf(full, sizeof full, "inkling2_loop.%s", key);
    if (!rf_gguf_get_uint(&l->m->gguf, full, &value) || value != want) {
        fail(l, "key %s is not %llu", full, (unsigned long long)want);
    }
}

static void check_architecture(struct loader *l)
{
    struct rf_gguf_string arch = {0};
    if (!rf_gguf_get_string(&l->m->gguf, "general.architecture", &arch) ||
        !rf_gguf_string_eq(arch, "inkling2_loop")) {
        fail(l, "not an inkling2_loop model");
        return;
    }
    expect_uint(l, "block_count", RF_LAYERS);
    expect_uint(l, "embedding_length", RF_HIDDEN);
    expect_uint(l, "expert_count", RF_EXPERTS);
    expect_uint(l, "expert_used_count", RF_EXPERTS_USED);
    expect_uint(l, "expert_feed_forward_length", RF_EXPERT_FF);
    expect_uint(l, "attention.key_length", RF_HEAD_SIZE);
    expect_uint(l, "attention.sliding_window", RF_WINDOW);
    expect_uint(l, "attention.relative_length", RF_REL);
    expect_uint(l, "attention.relative_extent", RF_REL_EXTENT);
    expect_uint(l, "shortconv.l_cache", RF_CONV);
    expect_uint(l, "attn_res.block_size", RF_BLOCK);
    expect_uint(l, "loop.start", RF_CORE_FIRST);
    expect_uint(l, "loop.end", RF_CORE_END);
    expect_uint(l, "loop.count", RF_PASSES);
    expect_uint(l, "loop.gate_rank", RF_LOOP_RANK);
    expect_uint(l, "vocab_size", RF_VOCAB_PADDED);
    expect_uint(l, "vocab_size_unpadded", RF_VOCAB);

    struct rf_model *m = l->m;
    m->rms_eps = hparam_float(l, "attention.layer_norm_rms_epsilon");
    m->qk_clip = hparam_float(l, "attention.qk_clip");
    m->rel_clip = hparam_float(l, "attention.relative_clip");
    m->log_scale_alpha = hparam_float(l, "attention.log_scale_alpha");
    m->situ_beta = hparam_float(l, "activation.situ_beta");
    m->situ_linear_beta = hparam_float(l, "activation.situ_linear_beta");
    m->expert_weights_scale = hparam_float(l, "expert_weights_scale");
    m->logit_softcap = hparam_float(l, "final_logit_softcapping");
    uint64_t floor = 0;
    if (!rf_gguf_get_uint(&m->gguf, "inkling2_loop.attention.log_scale_floor", &floor)) {
        fail(l, "key inkling2_loop.attention.log_scale_floor is missing");
    }
    m->log_scale_floor = (float)floor;
}

static void load_loop_controls(struct loader *l, int i, struct rf_layer *layer)
{
    static const char *const names[RF_LOOP_CONTROLS] = {"q", "k", "v", "ffn"};
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%d.loop_msg_query.weight", i);
    layer->msg_query = vector(l, name, RF_HIDDEN, RF_LOOP_CONTROLS, false);
    for (int c = 0; c < RF_LOOP_CONTROLS; c++) {
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_down.weight", i, names[c]);
        layer->ctrl_down[c] = matrix(l, name, (uint64_t)2 * RF_HIDDEN, RF_LOOP_RANK, 1);
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_gain.weight", i, names[c]);
        layer->ctrl_gain[c] = matrix(l, name, RF_LOOP_RANK, RF_HIDDEN, 1);
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_forget.weight", i, names[c]);
        layer->ctrl_forget[c] = matrix(l, name, RF_LOOP_RANK, RF_HIDDEN, 1);
        /* rf_loop_controller reads them as F32, as the stock files store them */
        const struct rf_weight *w[3] = {&layer->ctrl_down[c], &layer->ctrl_gain[c],
                                        &layer->ctrl_forget[c]};
        for (size_t j = 0; j < 3; j++) {
            if (w[j]->data != nullptr && w[j]->type != RF_F32) {
                fail(l, "loop controller %d of layer %d is %s, not f32", c, i,
                     rf_qtype_name(w[j]->type));
            }
        }
    }
}

/* Name of tensor `what` of layer i, in a buffer that lives until the next call. */
static const char *blk(int i, const char *what)
{
    static char name[96];
    (void)snprintf(name, sizeof name, "blk.%d.%s", i, what);
    return name;
}

static void load_attention(struct loader *l, int i, struct rf_layer *layer)
{
    layer->global = rf_gguf_find_tensor(&l->m->gguf, blk(i, "attn_q_inp_norm.weight")) != nullptr;
    if (layer->global != (i % RF_BLOCK == RF_BLOCK - 1)) {
        fail(l, "layer %d: global attention on an unexpected layer", i);
    }
    if (i > 0) {
        layer->attn_res_columns = layer->global ? 3 : 1;
        layer->attn_res_query =
            vector(l, blk(i, "attn_res_query.weight"), RF_HIDDEN, layer->attn_res_columns, false);
    }
    if (layer->global) {
        layer->q_norm = vector(l, blk(i, "attn_q_inp_norm.weight"), RF_HIDDEN, 1, false);
        layer->k_norm = vector(l, blk(i, "attn_k_inp_norm.weight"), RF_HIDDEN, 1, false);
        layer->v_norm = vector(l, blk(i, "attn_v_inp_norm.weight"), RF_HIDDEN, 1, false);
        layer->k_conv_proj = matrix(l, blk(i, "attn_k_conv_proj.weight"), RF_HIDDEN,
                                    (uint64_t)RF_CONV * RF_HEADS_KV, 1);
        layer->v_conv_proj = matrix(l, blk(i, "attn_v_conv_proj.weight"), RF_HIDDEN,
                                    (uint64_t)RF_CONV * RF_HEADS_KV, 1);
    } else {
        layer->attn_norm = vector(l, blk(i, "attn_norm.weight"), RF_HIDDEN, 1, false);
    }
    layer->q = matrix(l, blk(i, "attn_q.weight"), RF_HIDDEN, RF_Q_WIDTH, 1);
    layer->k = matrix(l, blk(i, "attn_k.weight"), RF_HIDDEN, RF_KV_WIDTH, 1);
    layer->v = matrix(l, blk(i, "attn_v.weight"), RF_HIDDEN, RF_KV_WIDTH, 1);
    layer->out = matrix(l, blk(i, "attn_output.weight"), RF_Q_WIDTH, RF_HIDDEN, 1);
    layer->gate = matrix(l, blk(i, "attn_gate.weight"), RF_HIDDEN, RF_Q_WIDTH, 1);
    layer->rel = matrix(l, blk(i, "attn_rel.weight"), RF_HIDDEN, (uint64_t)RF_REL * RF_HEADS, 1);
    layer->sink = matrix(l, blk(i, "attn_sink_proj.weight"), RF_HIDDEN, RF_HEADS, 1);
    layer->q_clip = vector(l, blk(i, "attn_q_clip.weight"), RF_HEAD_SIZE, RF_HEADS, false);
    layer->rel_bias = vector(l, blk(i, "attn_rel_bias.weight"), RF_REL, RF_REL_EXTENT, false);
    layer->rel_clip = vector(l, blk(i, "attn_rel_clip.weight"), RF_REL, RF_HEADS, false);
    layer->k_conv = vector(l, blk(i, "attn_k_conv.weight"), RF_CONV, RF_KV_WIDTH, false);
    layer->v_conv = vector(l, blk(i, "attn_v_conv.weight"), RF_CONV, RF_KV_WIDTH, false);
    layer->attn_post_conv = vector(l, blk(i, "attn_post_conv.weight"), RF_CONV, RF_HIDDEN, false);
}

static void load_ffn(struct loader *l, int i, struct rf_layer *layer)
{
    layer->ffn_res_query = vector(l, blk(i, "ffn_res_query.weight"), RF_HIDDEN, 1, false);
    layer->ffn_norm = vector(l, blk(i, "ffn_norm.weight"), RF_HIDDEN, 1, false);
    layer->ffn_post_conv = vector(l, blk(i, "ffn_post_conv.weight"), RF_CONV, RF_HIDDEN, false);
    layer->router = matrix(l, blk(i, "ffn_gate_inp.weight"), RF_HIDDEN, RF_EXPERTS, 1);
    layer->router_bias = vector(l, blk(i, "exp_probs_b.bias"), RF_EXPERTS, 1, false);
    layer->gate_up = matrix(l, blk(i, "ffn_gate_up_exps.weight"), RF_HIDDEN,
                            (uint64_t)2 * RF_EXPERT_FF, RF_EXPERTS);
    layer->down = matrix(l, blk(i, "ffn_down_exps.weight"), RF_EXPERT_FF, RF_HIDDEN, RF_EXPERTS);
    if (!l->ok) {
        return;
    }
    if (layer->router.type != RF_F32 || layer->gate_up.type != RF_Q4_K ||
        (layer->down.type != RF_Q8_0 && layer->down.type != RF_Q5_0)) {
        fail(l, "layer %d: unexpected router or expert types", i);
        return;
    }
    layer->gate_up_stride = (size_t)2 * RF_EXPERT_FF * rf_qtype_row_bytes(RF_Q4_K, RF_HIDDEN);
    layer->down_stride = (size_t)RF_HIDDEN * rf_qtype_row_bytes(layer->down.type, RF_EXPERT_FF);
}

static void load_tensors(struct loader *l)
{
    struct rf_model *m = l->m;
    const uint64_t embd_ne[2] = {RF_HIDDEN, RF_VOCAB_PADDED};
    const struct rf_gguf_tensor *embd = find(l, 2, embd_ne, false, "token_embd.weight");
    if (embd != nullptr && embd->type != RF_Q4_K) {
        fail(l, "token_embd is not q4_K");
    }
    m->token_embd = embd != nullptr ? embd->data : nullptr;
    m->token_embd_norm = vector(l, "token_embd_norm.weight", RF_HIDDEN, 1, false);
    m->output_res_query = vector(l, "output_res_query.weight", RF_HIDDEN, 1, false);
    m->output_norm = vector(l, "output_norm.weight", RF_HIDDEN, 1, false);
    m->output = matrix(l, "output.weight", RF_HIDDEN, RF_VOCAB_PADDED, 1);
    for (int i = 0; i < RF_LAYERS && l->ok; i++) {
        struct rf_layer *layer = &m->layers[i];
        load_attention(l, i, layer);
        load_ffn(l, i, layer);
        if (i >= RF_CORE_FIRST && i < RF_CORE_END) {
            load_loop_controls(l, i, layer);
        }
    }
}

/* Copies the data section to the device in pieces, from the mapping. */
static bool upload(struct loader *l)
{
    struct rf_model *m = l->m;
    m->device_size = m->gguf.file_size - (size_t)(m->gguf.data - m->gguf.file);
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, m->device_size))) {
        fail(l, "cannot allocate %zu bytes of device memory", m->device_size);
        return false;
    }
    m->device = device;
    const size_t piece = (size_t)256 << 20;
    for (size_t done = 0; done < m->device_size; done += piece) {
        const size_t n = m->device_size - done < piece ? m->device_size - done : piece;
        if (!RF_HIP_CHECK(
                hipMemcpy(m->device + done, m->gguf.data + done, n, hipMemcpyHostToDevice))) {
            fail(l, "copying the weights to the device failed");
            return false;
        }
    }
    return true;
}

/* The F32 tensor of n weights as BF16 into out, if it is all BF16 values. */
static bool narrowed(const struct loader *l, const char *name, size_t n, uint16_t *out)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&l->m->gguf, name);
    return t != nullptr && t->type == RF_F32 && t->size == n * sizeof(float) &&
           rf_f32_as_bf16(t->data, n, out);
}

/* Layer i's controller `name` (q, k or v) as BF16 into to (RF_CTRL_WEIGHTS), if it is all
 * BF16 values. */
static bool narrowed_controller(const struct loader *l, int i, const char *which, uint16_t *to)
{
    static const char *const parts[3] = {"down", "gain", "forget"};
    static const size_t at[4] = {0, RF_CTRL_GAIN_AT, RF_CTRL_FORGET_AT, RF_CTRL_WEIGHTS};
    for (size_t p = 0; p < 3; p++) {
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_%s.weight", i, which, parts[p]);
        if (!narrowed(l, name, at[p + 1] - at[p], to + at[p])) {
            return false;
        }
    }
    return true;
}

/*
 * The loop controllers of q, k and v as BF16 on the device too (rf_layer.ctrl_bf16): a decoded
 * token reads them whole at every visit of a core layer, and the files' F32 are BF16 values.
 * A layer with a weight that is not keeps only its F32.
 */
static void narrow_controls(struct loader *l)
{
    static const char *const names[RF_CTRL_NARROW] = {"q", "k", "v"};
    struct rf_model *m = l->m;
    const size_t layer_weights = (size_t)RF_CTRL_NARROW * RF_CTRL_WEIGHTS;
    uint16_t *host = malloc((size_t)RF_LAYERS * layer_weights * sizeof *host);
    if (host == nullptr) {
        fail(l, "out of memory");
        return;
    }
    struct rf_layer *made[RF_LAYERS];
    size_t count = 0;
    for (int i = 0; i < RF_LAYERS; i++) {
        bool exact = m->layers[i].msg_query != nullptr; /* a core layer */
        for (size_t c = 0; c < RF_CTRL_NARROW && exact; c++) {
            exact = narrowed_controller(l, i, names[c],
                                        host + count * layer_weights + c * RF_CTRL_WEIGHTS);
        }
        if (exact) {
            made[count++] = &m->layers[i];
        }
    }
    const size_t bytes = count * layer_weights * sizeof *host;
    void *device = nullptr;
    if (count > 0 && (!RF_HIP_CHECK(hipMalloc(&device, bytes)) ||
                      !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice)))) {
        fail(l, "cannot copy the loop controllers to the device");
    }
    m->narrow = device; /* (the model's, to free, also when the copy failed) */
    for (size_t k = 0; k < count && l->ok; k++) {
        for (size_t c = 0; c < RF_CTRL_NARROW; c++) {
            made[k]->ctrl_bf16[c] = m->narrow + k * layer_weights + c * RF_CTRL_WEIGHTS;
        }
    }
    free(host);
}

bool rf_model_load(const char *path, struct rf_model **out, char *error, size_t error_size)
{
    struct rf_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct loader l = {.m = m, .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    check_architecture(&l);
    /* Look every tensor up twice: before the 16 GiB copy, so that a wrong file fails fast,
     * and after it, when the device pointers exist. */
    if (l.ok) {
        load_tensors(&l);
    }
    if (l.ok && upload(&l)) {
        load_tensors(&l);
        if (l.ok) {
            narrow_controls(&l);
        }
    }
    if (!l.ok) {
        rf_model_free(m);
        return false;
    }
    *out = m;
    return true;
}

void rf_model_free(struct rf_model *model)
{
    if (model == nullptr) {
        return;
    }
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    if (model->narrow != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->narrow));
    }
    rf_gguf_free(&model->gguf);
    free(model);
}

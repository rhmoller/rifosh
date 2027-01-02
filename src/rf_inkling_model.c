#include "rf_inkling_model.h"

#include "rf_exl3.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_json.h"
#include "rf_loader.h"
#include "rf_quant.h"
#include "rf_safetensors.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A matrix of a type rifosh reads. */
static struct rf_weight matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts)
{
    return rf_loader_matrix(l, name, k, rows, experts, rf_qtype_supported);
}

static void check_architecture(struct rf_loader *l, struct rf_inkling_model *m)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    rf_loader_expect_uint(l, "block_count", RF_INKLING_LAYERS);
    rf_loader_expect_uint(l, "embedding_length", RF_INKLING_HIDDEN);
    rf_loader_expect_uint(l, "expert_count", RF_INKLING_EXPERTS);
    rf_loader_expect_uint(l, "expert_used_count", RF_INKLING_EXPERTS_USED);
    rf_loader_expect_uint(l, "expert_feed_forward_length", RF_INKLING_EXPERT_FF);
    rf_loader_expect_uint(l, "attention.key_length", RF_INKLING_HEAD_SIZE);
    rf_loader_expect_uint(l, "attention.sliding_window", RF_INKLING_WINDOW);
    rf_loader_expect_uint(l, "attention.relative_length", RF_INKLING_REL);
    rf_loader_expect_uint(l, "attention.relative_extent", RF_INKLING_REL_EXTENT);
    rf_loader_expect_uint(l, "shortconv.l_cache", RF_INKLING_CONV);
    rf_loader_expect_uint(l, "attn_res.block_size", RF_INKLING_BLOCK);
    rf_loader_expect_uint(l, "loop.start", RF_INKLING_CORE_FIRST);
    rf_loader_expect_uint(l, "loop.end", RF_INKLING_CORE_END);
    rf_loader_expect_uint(l, "loop.count", RF_INKLING_PASSES);
    rf_loader_expect_uint(l, "loop.gate_rank", RF_INKLING_LOOP_RANK);
    rf_loader_expect_uint(l, "vocab_size", RF_INKLING_VOCAB_PADDED);
    rf_loader_expect_uint(l, "vocab_size_unpadded", RF_INKLING_VOCAB);

    m->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    m->qk_clip = rf_loader_float(l, "attention.qk_clip");
    m->rel_clip = rf_loader_float(l, "attention.relative_clip");
    m->log_scale_alpha = rf_loader_float(l, "attention.log_scale_alpha");
    m->situ_beta = rf_loader_float(l, "activation.situ_beta");
    m->situ_linear_beta = rf_loader_float(l, "activation.situ_linear_beta");
    m->expert_weights_scale = rf_loader_float(l, "expert_weights_scale");
    m->logit_softcap = rf_loader_float(l, "final_logit_softcapping");
    const uint64_t floor = rf_loader_uint(l, "attention.log_scale_floor");
    m->log_scale_floor = (float)floor;
}

static void load_loop_controls(struct rf_loader *l, int i, struct rf_inkling_layer *layer)
{
    static const char *const names[RF_INKLING_LOOP_CONTROLS] = {"q", "k", "v", "ffn"};
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%d.loop_msg_query.weight", i);
    layer->msg_query =
        rf_loader_vector(l, name, RF_INKLING_HIDDEN, RF_INKLING_LOOP_CONTROLS, false);
    for (int c = 0; c < RF_INKLING_LOOP_CONTROLS; c++) {
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_down.weight", i, names[c]);
        layer->ctrl_down[c] =
            matrix(l, name, (uint64_t)2 * RF_INKLING_HIDDEN, RF_INKLING_LOOP_RANK, 1);
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_gain.weight", i, names[c]);
        layer->ctrl_gain[c] = matrix(l, name, RF_INKLING_LOOP_RANK, RF_INKLING_HIDDEN, 1);
        (void)snprintf(name, sizeof name, "blk.%d.loop_%s_ctrl_forget.weight", i, names[c]);
        layer->ctrl_forget[c] = matrix(l, name, RF_INKLING_LOOP_RANK, RF_INKLING_HIDDEN, 1);
        /* rf_inkling_loop_controller reads them as F32, as the stock files store them (checked in
         * the checking pass too, where nothing is on the device yet) */
        const struct rf_weight *w[3] = {&layer->ctrl_down[c], &layer->ctrl_gain[c],
                                        &layer->ctrl_forget[c]};
        for (size_t j = 0; j < 3; j++) {
            if (w[j]->type != RF_F32) {
                rf_loader_fail(l, "loop controller %d of layer %d is %s, not f32", c, i,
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

static void load_attention(struct rf_loader *l, int i, struct rf_inkling_layer *layer)
{
    layer->global = rf_gguf_find_tensor(l->g, blk(i, "attn_q_inp_norm.weight")) != nullptr;
    if (layer->global != (i % RF_INKLING_BLOCK == RF_INKLING_BLOCK - 1)) {
        rf_loader_fail(l, "layer %d: global attention on an unexpected layer", i);
    }
    if (i > 0) {
        layer->attn_res_columns = layer->global ? 3 : 1;
        layer->attn_res_query = rf_loader_vector(l, blk(i, "attn_res_query.weight"),
                                                 RF_INKLING_HIDDEN, layer->attn_res_columns, false);
    }
    if (layer->global) {
        layer->q_norm =
            rf_loader_vector(l, blk(i, "attn_q_inp_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        layer->k_norm =
            rf_loader_vector(l, blk(i, "attn_k_inp_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        layer->v_norm =
            rf_loader_vector(l, blk(i, "attn_v_inp_norm.weight"), RF_INKLING_HIDDEN, 1, false);
        layer->k_conv_proj = matrix(l, blk(i, "attn_k_conv_proj.weight"), RF_INKLING_HIDDEN,
                                    (uint64_t)RF_INKLING_CONV * RF_INKLING_HEADS_KV, 1);
        layer->v_conv_proj = matrix(l, blk(i, "attn_v_conv_proj.weight"), RF_INKLING_HIDDEN,
                                    (uint64_t)RF_INKLING_CONV * RF_INKLING_HEADS_KV, 1);
    } else {
        layer->attn_norm =
            rf_loader_vector(l, blk(i, "attn_norm.weight"), RF_INKLING_HIDDEN, 1, false);
    }
    layer->q = matrix(l, blk(i, "attn_q.weight"), RF_INKLING_HIDDEN, RF_INKLING_Q_WIDTH, 1);
    layer->k = matrix(l, blk(i, "attn_k.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH, 1);
    layer->v = matrix(l, blk(i, "attn_v.weight"), RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH, 1);
    layer->out = matrix(l, blk(i, "attn_output.weight"), RF_INKLING_Q_WIDTH, RF_INKLING_HIDDEN, 1);
    layer->gate = matrix(l, blk(i, "attn_gate.weight"), RF_INKLING_HIDDEN, RF_INKLING_Q_WIDTH, 1);
    layer->rel = matrix(l, blk(i, "attn_rel.weight"), RF_INKLING_HIDDEN,
                        (uint64_t)RF_INKLING_REL * RF_INKLING_HEADS, 1);
    layer->sink =
        matrix(l, blk(i, "attn_sink_proj.weight"), RF_INKLING_HIDDEN, RF_INKLING_HEADS, 1);
    layer->q_clip = rf_loader_vector(l, blk(i, "attn_q_clip.weight"), RF_INKLING_HEAD_SIZE,
                                     RF_INKLING_HEADS, false);
    layer->rel_bias = rf_loader_vector(l, blk(i, "attn_rel_bias.weight"), RF_INKLING_REL,
                                       RF_INKLING_REL_EXTENT, false);
    layer->rel_clip = rf_loader_vector(l, blk(i, "attn_rel_clip.weight"), RF_INKLING_REL,
                                       RF_INKLING_HEADS, false);
    layer->k_conv = rf_loader_vector(l, blk(i, "attn_k_conv.weight"), RF_INKLING_CONV,
                                     RF_INKLING_KV_WIDTH, false);
    layer->v_conv = rf_loader_vector(l, blk(i, "attn_v_conv.weight"), RF_INKLING_CONV,
                                     RF_INKLING_KV_WIDTH, false);
    layer->attn_post_conv = rf_loader_vector(l, blk(i, "attn_post_conv.weight"), RF_INKLING_CONV,
                                             RF_INKLING_HIDDEN, false);
}

static void load_ffn(struct rf_loader *l, int i, struct rf_inkling_layer *layer)
{
    layer->ffn_res_query =
        rf_loader_vector(l, blk(i, "ffn_res_query.weight"), RF_INKLING_HIDDEN, 1, false);
    layer->ffn_norm = rf_loader_vector(l, blk(i, "ffn_norm.weight"), RF_INKLING_HIDDEN, 1, false);
    layer->ffn_post_conv = rf_loader_vector(l, blk(i, "ffn_post_conv.weight"), RF_INKLING_CONV,
                                            RF_INKLING_HIDDEN, false);
    layer->router =
        matrix(l, blk(i, "ffn_gate_inp.weight"), RF_INKLING_HIDDEN, RF_INKLING_EXPERTS, 1);
    layer->router_bias =
        rf_loader_vector(l, blk(i, "exp_probs_b.bias"), RF_INKLING_EXPERTS, 1, false);
    layer->gate_up = matrix(l, blk(i, "ffn_gate_up_exps.weight"), RF_INKLING_HIDDEN,
                            (uint64_t)2 * RF_INKLING_EXPERT_FF, RF_INKLING_EXPERTS);
    layer->down = matrix(l, blk(i, "ffn_down_exps.weight"), RF_INKLING_EXPERT_FF, RF_INKLING_HIDDEN,
                         RF_INKLING_EXPERTS);
    if (!l->ok) {
        return;
    }
    if (layer->router.type != RF_F32 || layer->gate_up.type != RF_Q4_K ||
        (layer->down.type != RF_Q8_0 && layer->down.type != RF_Q5_0)) {
        rf_loader_fail(
            l, "layer %d: unexpected router or expert types (Inkling GGUF expects Q4_K_M)", i);
        return;
    }
    layer->gate_up_stride =
        (size_t)2 * RF_INKLING_EXPERT_FF * rf_qtype_row_bytes(RF_Q4_K, RF_INKLING_HIDDEN);
    layer->down_stride =
        (size_t)RF_INKLING_HIDDEN * rf_qtype_row_bytes(layer->down.type, RF_INKLING_EXPERT_FF);
}

static void load_tensors(struct rf_loader *l, struct rf_inkling_model *m)
{
    const uint64_t embd_ne[2] = {RF_INKLING_HIDDEN, RF_INKLING_VOCAB_PADDED};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    if (embd != nullptr && embd->type != RF_Q4_K) {
        rf_loader_fail(l,
                       "token_embd.weight is %s, not q4_K (Inkling GGUF expects Q4_K_M; EXL3 uses "
                       "a safetensors directory)",
                       rf_qtype_name(embd->type));
    }
    l->host[0] = embd; /* read a row a token on the host: left out of the copy */
    m->token_embd = embd != nullptr ? embd->data : nullptr;
    m->token_embd_norm = rf_loader_vector(l, "token_embd_norm.weight", RF_INKLING_HIDDEN, 1, false);
    m->output_res_query =
        rf_loader_vector(l, "output_res_query.weight", RF_INKLING_HIDDEN, 1, false);
    m->output_norm = rf_loader_vector(l, "output_norm.weight", RF_INKLING_HIDDEN, 1, false);
    m->output = matrix(l, "output.weight", RF_INKLING_HIDDEN, RF_INKLING_VOCAB_PADDED, 1);
    for (int i = 0; i < RF_INKLING_LAYERS && l->ok; i++) {
        struct rf_inkling_layer *layer = &m->layers[i];
        load_attention(l, i, layer);
        load_ffn(l, i, layer);
        if (i >= RF_INKLING_CORE_FIRST && i < RF_INKLING_CORE_END) {
            load_loop_controls(l, i, layer);
        }
    }
}

/* The F32 tensor of n weights as BF16 into out, if it is all BF16 values. */
static bool narrowed(const struct rf_loader *l, const char *name, size_t n, uint16_t *out)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, name);
    return t != nullptr && t->type == RF_F32 && t->size == n * sizeof(float) &&
           rf_f32_as_bf16(t->data, n, out);
}

/* Layer i's controller `name` (q, k or v) as BF16 into to (RF_INKLING_CTRL_WEIGHTS), if it is all
 * BF16 values. */
static bool narrowed_controller(const struct rf_loader *l, int i, const char *which, uint16_t *to)
{
    static const char *const parts[3] = {"down", "gain", "forget"};
    static const size_t at[4] = {0, RF_INKLING_CTRL_GAIN_AT, RF_INKLING_CTRL_FORGET_AT,
                                 RF_INKLING_CTRL_WEIGHTS};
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
 * The loop controllers of q, k and v as BF16 on the device too (rf_inkling_layer.ctrl_bf16): a
 * decoded token reads them whole at every visit of a core layer, and the files' F32 are BF16
 * values. A layer with a weight that is not keeps only its F32.
 */
static void narrow_controls(struct rf_loader *l, struct rf_inkling_model *m)
{
    static const char *const names[RF_INKLING_CTRL_NARROW] = {"q", "k", "v"};
    const size_t layer_weights = (size_t)RF_INKLING_CTRL_NARROW * RF_INKLING_CTRL_WEIGHTS;
    uint16_t *host = malloc((size_t)RF_INKLING_LAYERS * layer_weights * sizeof *host);
    if (host == nullptr) {
        rf_loader_fail(l, "out of memory");
        return;
    }
    struct rf_inkling_layer *made[RF_INKLING_LAYERS];
    size_t count = 0;
    for (int i = 0; i < RF_INKLING_LAYERS; i++) {
        bool exact = m->layers[i].msg_query != nullptr; /* a core layer */
        for (size_t c = 0; c < RF_INKLING_CTRL_NARROW && exact; c++) {
            exact = narrowed_controller(l, i, names[c],
                                        host + count * layer_weights + c * RF_INKLING_CTRL_WEIGHTS);
        }
        if (exact) {
            made[count++] = &m->layers[i];
        }
    }
    const size_t bytes = count * layer_weights * sizeof *host;
    /* (the model's, to free, also when the copy failed) */
    m->narrow = rf_loader_device_copy(l, host, bytes, "the loop controllers");
    for (size_t k = 0; k < count && l->ok; k++) {
        for (size_t c = 0; c < RF_INKLING_CTRL_NARROW; c++) {
            made[k]->ctrl_bf16[c] = m->narrow + k * layer_weights + c * RF_INKLING_CTRL_WEIGHTS;
        }
    }
    free(host);
}

/* --------------------------------------------------------- HuggingFace EXL3 loader */

static size_t align256(size_t n)
{
    return (n + 255U) & ~(size_t)255U;
}

static float f16_bits_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1FU;
    const uint32_t mant = (uint32_t)h & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t e = 127U - 14U;
            uint32_t m = mant;
            while ((m & 0x400U) == 0U) {
                m <<= 1;
                e--;
            }
            m &= 0x3FFU;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static float bf16_bits_to_f32(uint16_t b)
{
    const uint32_t u = (uint32_t)b << 16;
    float out = 0.0f;
    memcpy(&out, &u, sizeof out);
    return out;
}

struct exl3_loader {
    const struct rf_safetensors *st;
    uint8_t *device;
    uint8_t *stage;
    size_t stage_cap;
    size_t offset;
    char *error;
    size_t error_size;
    bool ok;
};

[[gnu::format(printf, 2, 3)]] static void exl3_fail(struct exl3_loader *el, const char *fmt, ...)
{
    if (!el->ok) {
        return;
    }
    el->ok = false;
    if (el->error != nullptr && el->error_size > 0) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(el->error, el->error_size, fmt, ap);
        va_end(ap);
    }
}

static bool exl3_upload_raw(struct exl3_loader *el, const void *src, size_t bytes, void **dst_out)
{
    el->offset = align256(el->offset);
    if (el->device == nullptr) {
        el->offset += bytes;
        *dst_out = nullptr;
        return true;
    }
    uint8_t *dst = el->device + el->offset;
    el->offset += bytes;
    const uint8_t *sp = src;
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = bytes - done < el->stage_cap ? bytes - done : el->stage_cap;
        memcpy(el->stage, sp + done, chunk);
        if (hipMemcpy(dst + done, el->stage, chunk, hipMemcpyHostToDevice) != hipSuccess) {
            exl3_fail(el, "cannot copy EXL3 weights to device");
            return false;
        }
        done += chunk;
    }
    *dst_out = dst;
    return true;
}

static void convert_to_f32(const struct rf_st_tensor *t, size_t count, float *out)
{
    if (t->dtype == RF_ST_F32) {
        memcpy(out, t->data, count * sizeof(float));
    } else if (t->dtype == RF_ST_BF16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t b = 0;
            memcpy(&b, t->data + i * 2U, sizeof b);
            out[i] = bf16_bits_to_f32(b);
        }
    } else {
        for (size_t i = 0; i < count; i++) {
            uint16_t h = 0;
            memcpy(&h, t->data + i * 2U, sizeof h);
            out[i] = f16_bits_to_f32(h);
        }
    }
}

static const struct rf_st_tensor *exl3_find_float(struct exl3_loader *el, const char *name,
                                                  size_t expected_elems)
{
    if (!el->ok) {
        return nullptr;
    }
    const struct rf_st_tensor *t = rf_st_find(el->st, name);
    if (t == nullptr) {
        exl3_fail(el, "%s: missing tensor", name);
        return nullptr;
    }
    if (t->dtype != RF_ST_F32 && t->dtype != RF_ST_F16 && t->dtype != RF_ST_BF16) {
        exl3_fail(el, "%s: expected F32/F16/BF16", name);
        return nullptr;
    }
    size_t elems = 1U;
    for (uint32_t d = 0; d < t->ndim; d++) {
        elems *= (size_t)t->shape[d];
    }
    if (elems != expected_elems) {
        exl3_fail(el, "%s: expected %zu elements, got %zu", name, expected_elems, elems);
        return nullptr;
    }
    return t;
}

/* Uploads a flat F32/F16/BF16 tensor converted to F32 on device. */
static const float *exl3_f32_flat(struct exl3_loader *el, const char *name, size_t elems)
{
    const struct rf_st_tensor *t = exl3_find_float(el, name, elems);
    if (t == nullptr) {
        return nullptr;
    }
    const size_t bytes = elems * sizeof(float);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    if (t->dtype == RF_ST_F32) {
        void *dst = nullptr;
        (void)exl3_upload_raw(el, t->data, bytes, &dst);
        return dst;
    }
    float *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_f32(t, elems, tmp);
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

/* Uploads a [src_rows, src_cols] F16/BF16/F32 tensor transposed to [src_cols, src_rows] F32,
 * optionally reversing the src_rows axis before transposing (for global static_w [4, 1024]). */
static const float *exl3_f32_transpose(struct exl3_loader *el, const char *name, uint32_t src_rows,
                                       uint32_t src_cols, bool flip_rows)
{
    const size_t elems = (size_t)src_rows * src_cols;
    const struct rf_st_tensor *t = exl3_find_float(el, name, elems);
    if (t == nullptr) {
        return nullptr;
    }
    if (t->ndim != 2U || t->shape[0] != src_rows || t->shape[1] != src_cols) {
        exl3_fail(el, "%s: expected shape [%u, %u]", name, src_rows, src_cols);
        return nullptr;
    }
    const size_t bytes = elems * sizeof(float);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    float *src = malloc(bytes);
    float *tr = malloc(bytes);
    if (src == nullptr || tr == nullptr) {
        free(src);
        free(tr);
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_f32(t, elems, src);
    for (uint32_t r = 0; r < src_rows; r++) {
        const uint32_t sr = flip_rows ? (src_rows - 1U - r) : r;
        for (uint32_t c = 0; c < src_cols; c++) {
            tr[(size_t)c * src_rows + r] = src[(size_t)sr * src_cols + c];
        }
    }
    free(src);
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tr, bytes, &dst);
    free(tr);
    return dst;
}

static struct rf_weight exl3_f32_matrix(struct exl3_loader *el, const char *name, uint32_t k,
                                        uint32_t rows)
{
    const float *d = exl3_f32_flat(el, name, (size_t)rows * k);
    return (struct rf_weight){
        .data = (const uint8_t *)(const void *)d, .type = RF_F32, .rows = rows, .k = k};
}

static bool exl3_parse_tensor_triplet(struct exl3_loader *el, const char *prefix, uint32_t k,
                                      uint32_t rows, const struct rf_st_tensor **tr_out,
                                      const struct rf_st_tensor **suh_out,
                                      const struct rf_st_tensor **svh_out, uint32_t *n_pad_out,
                                      uint8_t *bits_out, bool *half_bit_out,
                                      enum rf_exl3_cb *cb_out)
{
    char name[224];
    (void)snprintf(name, sizeof name, "%s.trellis", prefix);
    const struct rf_st_tensor *tr = rf_st_find(el->st, name);
    (void)snprintf(name, sizeof name, "%s.suh", prefix);
    const struct rf_st_tensor *suh = rf_st_find(el->st, name);
    (void)snprintf(name, sizeof name, "%s.svh", prefix);
    const struct rf_st_tensor *svh = rf_st_find(el->st, name);
    if (tr == nullptr || suh == nullptr || svh == nullptr) {
        exl3_fail(el, "%s: missing EXL3 trellis/suh/svh", prefix);
        return false;
    }
    (void)snprintf(name, sizeof name, "%s.mul1", prefix);
    const bool is_mul1 = rf_st_find(el->st, name) != nullptr;
    (void)snprintf(name, sizeof name, "%s.mcg", prefix);
    const bool is_mcg = rf_st_find(el->st, name) != nullptr;
    if (is_mul1 && is_mcg) {
        exl3_fail(el, "%s: both mul1 and mcg markers set", prefix);
        return false;
    }
    enum rf_exl3_cb cb = RF_EXL3_3INST;
    if (is_mul1) {
        cb = RF_EXL3_MUL1;
    } else if (is_mcg) {
        cb = RF_EXL3_MCG;
    }
    const uint32_t n_pad = (rows + 127U) & ~127U;
    if (tr->dtype != RF_ST_I16 || tr->ndim != 3U || tr->shape[0] != k / 16U ||
        tr->shape[1] != n_pad / 16U) {
        exl3_fail(el, "%s.trellis: unexpected dtype/shape", prefix);
        return false;
    }
    uint8_t bits = 0;
    bool half_bit = false;
    if (!rf_exl3_rate_from_tile_u16(tr->shape[2], cb, &bits, &half_bit)) {
        exl3_fail(el, "%s.trellis: unsupported tile width %llu", prefix,
                  (unsigned long long)tr->shape[2]);
        return false;
    }
    if (suh->dtype != RF_ST_F16 || suh->ndim != 1U || suh->shape[0] != k ||
        svh->dtype != RF_ST_F16 || svh->ndim != 1U || svh->shape[0] != n_pad) {
        exl3_fail(el, "%s: unexpected suh/svh dtype/shape", prefix);
        return false;
    }
    *tr_out = tr;
    *suh_out = suh;
    *svh_out = svh;
    *n_pad_out = n_pad;
    *bits_out = bits;
    *half_bit_out = half_bit;
    *cb_out = cb;
    return true;
}

static struct rf_exl3_weight exl3_matrix(struct exl3_loader *el, const char *prefix, uint32_t k,
                                         uint32_t rows)
{
    struct rf_exl3_weight out = {0};
    if (!el->ok) {
        return out;
    }
    const struct rf_st_tensor *tr = nullptr;
    const struct rf_st_tensor *suh = nullptr;
    const struct rf_st_tensor *svh = nullptr;
    uint32_t n_pad = 0;
    uint8_t bits = 0;
    bool half_bit = false;
    enum rf_exl3_cb cb = RF_EXL3_3INST;
    if (!exl3_parse_tensor_triplet(el, prefix, k, rows, &tr, &suh, &svh, &n_pad, &bits, &half_bit,
                                   &cb)) {
        return out;
    }
    void *d_tr = nullptr;
    void *d_suh = nullptr;
    void *d_svh = nullptr;
    if (!exl3_upload_raw(el, tr->data, tr->size, &d_tr) ||
        !exl3_upload_raw(el, suh->data, suh->size, &d_suh) ||
        !exl3_upload_raw(el, svh->data, svh->size, &d_svh)) {
        return out;
    }
    out = (struct rf_exl3_weight){
        .trellis = d_tr,
        .suh = d_suh,
        .svh = d_svh,
        .k = k,
        .n_pad = n_pad,
        .rows = rows,
        .bits = bits,
        .half_bit = half_bit,
        .cb = cb,
    };
    return out;
}

static uint8_t *exl3_upload_moe_trellis(struct exl3_loader *el,
                                        const struct rf_st_tensor *const *trs, uint32_t n_experts,
                                        size_t tr_bytes)
{
    el->offset = align256(el->offset);
    uint8_t *d_tr = el->device + el->offset;
    el->offset += tr_bytes * n_experts;
    for (uint32_t e = 0; e < n_experts; e++) {
        const uint8_t *sp = trs[e]->data;
        size_t done = 0;
        while (done < tr_bytes) {
            const size_t chunk = tr_bytes - done < el->stage_cap ? tr_bytes - done : el->stage_cap;
            memcpy(el->stage, sp + done, chunk);
            if (hipMemcpy(d_tr + (size_t)e * tr_bytes + done, el->stage, chunk,
                          hipMemcpyHostToDevice) != hipSuccess) {
                exl3_fail(el, "cannot copy MoE trellis to device");
                return nullptr;
            }
            done += chunk;
        }
    }
    return d_tr;
}

static struct rf_exl3_moe_weights exl3_moe_stack(struct exl3_loader *el, int layer_idx,
                                                 const char *proj, uint32_t n_experts, uint32_t k,
                                                 uint32_t rows)
{
    struct rf_exl3_moe_weights out = {0};
    if (!el->ok) {
        return out;
    }
    const struct rf_st_tensor *trs[RF_INKLING_EXPERTS] = {0};
    const struct rf_st_tensor *suhs[RF_INKLING_EXPERTS] = {0};
    const struct rf_st_tensor *svhs[RF_INKLING_EXPERTS] = {0};
    uint32_t n_pad = 0;
    uint8_t bits = 0;
    bool half_bit = false;
    enum rf_exl3_cb cb = RF_EXL3_3INST;
    if (n_experts == 0U || n_experts > RF_INKLING_EXPERTS) {
        exl3_fail(el, "invalid expert count %u", n_experts);
        return out;
    }

    for (uint32_t e = 0; e < n_experts; e++) {
        char prefix[160];
        (void)snprintf(prefix, sizeof prefix, "model.llm.layers.%d.mlp.experts.%u.%s", layer_idx, e,
                       proj);
        uint32_t epad = 0;
        uint8_t ebits = 0;
        bool ehalf = false;
        enum rf_exl3_cb ecb = RF_EXL3_3INST;
        if (!exl3_parse_tensor_triplet(el, prefix, k, rows, &trs[e], &suhs[e], &svhs[e], &epad,
                                       &ebits, &ehalf, &ecb)) {
            return out;
        }
        if (e == 0U) {
            n_pad = epad;
            bits = ebits;
            half_bit = ehalf;
            cb = ecb;
        } else if (epad != n_pad || ebits != bits || ehalf != half_bit || ecb != cb) {
            exl3_fail(el, "%s: non-uniform expert bitrate in layer %d", prefix, layer_idx);
            return out;
        }
    }

    if (trs[0] == nullptr || suhs[0] == nullptr || svhs[0] == nullptr) {
        return out;
    }
    const size_t tr_bytes = trs[0]->size;
    const size_t suh_bytes = suhs[0]->size;
    const size_t svh_bytes = svhs[0]->size;
    const size_t total_tr = tr_bytes * n_experts;
    const size_t total_suh = suh_bytes * n_experts;
    const size_t total_svh = svh_bytes * n_experts;

    if (el->device == nullptr) {
        el->offset = align256(el->offset) + total_tr;
        el->offset = align256(el->offset) + total_suh;
        el->offset = align256(el->offset) + total_svh;
        return out;
    }

    const uint8_t *d_tr = exl3_upload_moe_trellis(el, trs, n_experts, tr_bytes);
    if (d_tr == nullptr) {
        return out;
    }

    uint8_t *h_suh = malloc(total_suh);
    uint8_t *h_svh = malloc(total_svh);
    if (h_suh == nullptr || h_svh == nullptr) {
        free(h_suh);
        free(h_svh);
        exl3_fail(el, "out of memory");
        return out;
    }
    for (uint32_t e = 0; e < n_experts; e++) {
        memcpy(h_suh + (size_t)e * suh_bytes, suhs[e]->data, suh_bytes);
        memcpy(h_svh + (size_t)e * svh_bytes, svhs[e]->data, svh_bytes);
    }
    void *d_suh = nullptr;
    void *d_svh = nullptr;
    const bool ok = exl3_upload_raw(el, h_suh, total_suh, &d_suh) &&
                    exl3_upload_raw(el, h_svh, total_svh, &d_svh);
    free(h_suh);
    free(h_svh);
    if (!ok) {
        return out;
    }

    out = (struct rf_exl3_moe_weights){
        .trellis = (const uint16_t *)(const void *)d_tr,
        .suh = d_suh,
        .svh = d_svh,
        .trellis_stride_u16 = tr_bytes / sizeof(uint16_t),
        .n_experts = n_experts,
        .k = k,
        .n_pad = n_pad,
        .rows = rows,
        .bits = bits,
        .half_bit = half_bit,
        .cb = cb,
    };
    return out;
}

static bool json_expect_uint(const struct rf_json *obj, const char *key, uint64_t want, char *error,
                             size_t error_size)
{
    const struct rf_json *v = rf_json_get(obj, key);
    if (v == nullptr || v->type != RF_JSON_NUMBER || !v->integer || (uint64_t)v->number != want) {
        (void)snprintf(error, error_size, "config.json: expected %s = %llu", key,
                       (unsigned long long)want);
        return false;
    }
    return true;
}

static float json_float(const struct rf_json *obj, const char *key, float fallback)
{
    const struct rf_json *v = rf_json_get(obj, key);
    return (v != nullptr && v->type == RF_JSON_NUMBER) ? (float)v->number : fallback;
}

static bool parse_inkling_config(const char *dir, struct rf_inkling_model *m, char *error,
                                 size_t error_size)
{
    char cfg_path[4096];
    const int n = snprintf(cfg_path, sizeof cfg_path, "%s/config.json", dir);
    if (n <= 0 || (size_t)n >= sizeof cfg_path) {
        (void)snprintf(error, error_size, "path too long for config.json");
        return false;
    }
    uint8_t *buf = nullptr;
    size_t len = 0;
    if (!rf_read_file(cfg_path, &buf, &len)) {
        (void)snprintf(error, error_size, "cannot read %s", cfg_path);
        return false;
    }
    struct rf_json_doc doc = {0};
    const bool parsed = rf_json_parse((const char *)buf, len, &doc, error, error_size);
    free(buf);
    if (!parsed) {
        return false;
    }

    const struct rf_json *tc = rf_json_get(doc.root, "text_config");
    if (tc == nullptr || tc->type != RF_JSON_OBJECT) {
        tc = doc.root;
    }
    const struct rf_json *lc = rf_json_get(tc, "loop_config");
    if (lc == nullptr || lc->type != RF_JSON_OBJECT) {
        (void)snprintf(error, error_size, "config.json: missing loop_config");
        rf_json_free(&doc);
        return false;
    }

    const bool ok =
        json_expect_uint(tc, "num_hidden_layers", RF_INKLING_LAYERS, error, error_size) &&
        json_expect_uint(tc, "hidden_size", RF_INKLING_HIDDEN, error, error_size) &&
        json_expect_uint(tc, "n_routed_experts", RF_INKLING_EXPERTS, error, error_size) &&
        json_expect_uint(tc, "num_experts_per_tok", RF_INKLING_EXPERTS_USED, error, error_size) &&
        json_expect_uint(tc, "intermediate_size", RF_INKLING_EXPERT_FF, error, error_size) &&
        json_expect_uint(tc, "num_attention_heads", RF_INKLING_HEADS, error, error_size) &&
        json_expect_uint(tc, "num_key_value_heads", RF_INKLING_HEADS_KV, error, error_size) &&
        json_expect_uint(tc, "head_dim", RF_INKLING_HEAD_SIZE, error, error_size) &&
        json_expect_uint(tc, "sliding_window_size", RF_INKLING_WINDOW, error, error_size) &&
        json_expect_uint(tc, "d_rel", RF_INKLING_REL, error, error_size) &&
        json_expect_uint(tc, "rel_extent", RF_INKLING_REL_EXTENT, error, error_size) &&
        json_expect_uint(tc, "sconv_kernel_size", RF_INKLING_CONV, error, error_size) &&
        json_expect_uint(tc, "n_layers_per_attn_res_block", RF_INKLING_BLOCK, error, error_size) &&
        json_expect_uint(tc, "vocab_size", RF_INKLING_VOCAB_PADDED, error, error_size) &&
        json_expect_uint(tc, "unpadded_vocab_size", RF_INKLING_VOCAB, error, error_size) &&
        json_expect_uint(lc, "core_start", RF_INKLING_CORE_FIRST, error, error_size) &&
        json_expect_uint(lc, "core_end", RF_INKLING_CORE_END, error, error_size) &&
        json_expect_uint(lc, "num_passes", RF_INKLING_PASSES, error, error_size) &&
        json_expect_uint(lc, "gate_rank", RF_INKLING_LOOP_RANK, error, error_size);
    if (!ok) {
        rf_json_free(&doc);
        return false;
    }

    m->rms_eps = json_float(tc, "rms_norm_eps", 1e-6f);
    m->qk_clip = json_float(tc, "qk_l2_clip_threshold", 22.627416997969522f);
    m->rel_clip = json_float(tc, "rel_l2_clip_threshold", 8.0f);
    m->log_scale_floor = json_float(tc, "log_scaling_n_floor", 8192.0f);
    m->log_scale_alpha = json_float(tc, "log_scaling_alpha", 0.1f);
    m->situ_beta = json_float(tc, "mlp_gate_softcap", 4.0f);
    m->situ_linear_beta = json_float(tc, "mlp_up_softcap", 25.0f);
    m->expert_weights_scale = json_float(tc, "route_scale", 8.0f);
    m->logit_softcap = json_float(tc, "final_logit_softcapping", 30.0f);

    rf_json_free(&doc);
    return true;
}

static bool bind_exl3_embed(struct exl3_loader *el, struct rf_inkling_model *m)
{
    const struct rf_st_tensor *tr = rf_st_find(el->st, "model.llm.embed.trellis");
    const struct rf_st_tensor *sg = rf_st_find(el->st, "model.llm.embed.signs");
    const uint32_t groups =
        (RF_INKLING_HIDDEN + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP; /* 9 */
    if (tr == nullptr || sg == nullptr) {
        exl3_fail(el, "missing model.llm.embed.{trellis,signs}");
        return false;
    }
    if (tr->dtype != RF_ST_I16 || tr->ndim != 2U || tr->shape[0] != RF_INKLING_VOCAB_PADDED ||
        tr->shape[1] == 0U || tr->shape[1] % groups != 0U) {
        exl3_fail(el, "model.llm.embed.trellis: unexpected dtype/shape");
        return false;
    }
    const uint64_t per_group = tr->shape[1] / groups;
    if (per_group < 17U || (per_group - 1U) % 16U != 0U) {
        exl3_fail(el, "model.llm.embed.trellis: unexpected ring words %llu",
                  (unsigned long long)per_group);
        return false;
    }
    const uint64_t bits = (per_group - 1U) / 16U;
    if (bits < 1U || bits > 8U) {
        exl3_fail(el, "model.llm.embed.trellis: unsupported bitrate %llu",
                  (unsigned long long)bits);
        return false;
    }
    if ((sg->dtype != RF_ST_F16 && sg->dtype != RF_ST_BF16 && sg->dtype != RF_ST_F32) ||
        sg->ndim != 2U || sg->shape[0] != groups || sg->shape[1] != RF_EXL3_EMBED_GROUP) {
        exl3_fail(el, "model.llm.embed.signs: unexpected dtype/shape");
        return false;
    }
    const size_t sign_elems = (size_t)groups * RF_EXL3_EMBED_GROUP;
    float *signs = malloc(sign_elems * sizeof(float));
    if (signs == nullptr) {
        exl3_fail(el, "out of memory");
        return false;
    }
    convert_to_f32(sg, sign_elems, signs);
    m->exl3_embd = (const uint16_t *)(const void *)tr->data;
    m->exl3_embd_signs = signs;
    m->exl3_embd_bits = (uint8_t)bits;
    return true;
}

static void bind_exl3_core_layer(struct exl3_loader *el, int i, struct rf_inkling_layer *layer,
                                 const float *cp_q_f32, const float *cp_kv_f32)
{
    const size_t msg_bytes = (size_t)RF_INKLING_LOOP_CONTROLS * RF_INKLING_HIDDEN * sizeof(float);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + msg_bytes;
    } else if (cp_q_f32 != nullptr && cp_kv_f32 != nullptr) {
        const size_t j = (size_t)(i - RF_INKLING_CORE_FIRST);
        float msg[RF_INKLING_LOOP_CONTROLS * RF_INKLING_HIDDEN];
        memcpy(msg + (size_t)0 * RF_INKLING_HIDDEN, cp_q_f32 + (2U * j) * RF_INKLING_HIDDEN,
               RF_INKLING_HIDDEN * sizeof(float));
        memcpy(msg + (size_t)1 * RF_INKLING_HIDDEN, cp_kv_f32 + (2U * j) * RF_INKLING_HIDDEN,
               RF_INKLING_HIDDEN * sizeof(float));
        memcpy(msg + (size_t)2 * RF_INKLING_HIDDEN, cp_kv_f32 + (2U * j + 1U) * RF_INKLING_HIDDEN,
               RF_INKLING_HIDDEN * sizeof(float));
        memcpy(msg + (size_t)3 * RF_INKLING_HIDDEN, cp_q_f32 + (2U * j + 1U) * RF_INKLING_HIDDEN,
               RF_INKLING_HIDDEN * sizeof(float));
        void *dst = nullptr;
        (void)exl3_upload_raw(el, msg, msg_bytes, &dst);
        layer->msg_query = dst;
    }

    char name[192];
    static const char *const ctrl_names[RF_INKLING_LOOP_CONTROLS] = {"attn", "k", "v", "mlp"};
    for (int c = 0; c < RF_INKLING_LOOP_CONTROLS && el->ok; c++) {
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.controllers.%s.down_weight", i,
                       ctrl_names[c]);
        layer->ctrl_down[c] =
            exl3_f32_matrix(el, name, 2U * RF_INKLING_HIDDEN, RF_INKLING_LOOP_RANK);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.controllers.%s.gain_weight", i,
                       ctrl_names[c]);
        layer->ctrl_gain[c] = exl3_f32_matrix(el, name, RF_INKLING_LOOP_RANK, RF_INKLING_HIDDEN);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.controllers.%s.forget_weight", i,
                       ctrl_names[c]);
        layer->ctrl_forget[c] = exl3_f32_matrix(el, name, RF_INKLING_LOOP_RANK, RF_INKLING_HIDDEN);
    }

    /* Pack BF16 loop controllers for q, k, v (same exact bits at half the decode bandwidth). */
    for (int c = 0; c < RF_INKLING_CTRL_NARROW && el->ok; c++) {
        static const char *const parts[3] = {"down_weight", "gain_weight", "forget_weight"};
        static const size_t at[4] = {0, RF_INKLING_CTRL_GAIN_AT, RF_INKLING_CTRL_FORGET_AT,
                                     RF_INKLING_CTRL_WEIGHTS};
        const struct rf_st_tensor *ts[3] = {nullptr, nullptr, nullptr};
        bool exact_bf16 = true;
        for (size_t p = 0; p < 3 && exact_bf16; p++) {
            (void)snprintf(name, sizeof name, "model.llm.layers.%d.controllers.%s.%s", i,
                           ctrl_names[c], parts[p]);
            const struct rf_st_tensor *t = rf_st_find(el->st, name);
            const size_t elems = at[p + 1] - at[p];
            if (t == nullptr || t->dtype != RF_ST_BF16 || t->size != elems * sizeof(uint16_t)) {
                exact_bf16 = false;
            }
            ts[p] = t;
        }
        if (!exact_bf16) {
            continue;
        }
        const size_t bytes = (size_t)RF_INKLING_CTRL_WEIGHTS * sizeof(uint16_t);
        if (el->device == nullptr) {
            el->offset = align256(el->offset) + bytes;
        } else {
            uint16_t *tmp = malloc(bytes);
            if (tmp == nullptr) {
                exl3_fail(el, "out of memory");
                return;
            }
            for (size_t p = 0; p < 3; p++) {
                memcpy(tmp + at[p], ts[p]->data, (at[p + 1] - at[p]) * sizeof(uint16_t));
            }
            void *dst = nullptr;
            (void)exl3_upload_raw(el, tmp, bytes, &dst);
            free(tmp);
            layer->ctrl_bf16[c] = dst;
        }
    }
}

static void bind_exl3_layer(struct exl3_loader *el, int i, struct rf_inkling_layer *layer,
                            const float *cp_q_f32, const float *cp_kv_f32)
{
    char name[192];
    layer->global = (i % RF_INKLING_BLOCK == RF_INKLING_BLOCK - 1);

    if (i > 0) {
        layer->attn_res_columns = layer->global ? 3U : 1U;
        (void)snprintf(name, sizeof name, "model.llm.attn_res.attn_queries.%d", i - 1);
        layer->attn_res_query =
            exl3_f32_flat(el, name, (size_t)layer->attn_res_columns * RF_INKLING_HIDDEN);
    }
    if (layer->global) {
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.q_input_norm.weight", i);
        layer->q_norm = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.k_input_norm.weight", i);
        layer->k_norm = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.v_input_norm.weight", i);
        layer->v_norm = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.k_sconv.weight_proj", i);
        layer->k_conv_proj =
            exl3_f32_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_CONV * RF_INKLING_HEADS_KV);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.v_sconv.weight_proj", i);
        layer->v_conv_proj =
            exl3_f32_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_CONV * RF_INKLING_HEADS_KV);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.k_sconv.static_w", i);
        layer->k_conv = exl3_f32_transpose(el, name, RF_INKLING_CONV, RF_INKLING_KV_WIDTH, true);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.v_sconv.static_w", i);
        layer->v_conv = exl3_f32_transpose(el, name, RF_INKLING_CONV, RF_INKLING_KV_WIDTH, true);
    } else {
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn_norm.weight", i);
        layer->attn_norm = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.k_sconv.weight", i);
        layer->k_conv = exl3_f32_flat(el, name, (size_t)RF_INKLING_KV_WIDTH * RF_INKLING_CONV);
        (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.v_sconv.weight", i);
        layer->v_conv = exl3_f32_flat(el, name, (size_t)RF_INKLING_KV_WIDTH * RF_INKLING_CONV);
    }

    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.wq_du", i);
    layer->exl3_q = exl3_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_Q_WIDTH);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.wk_dv", i);
    layer->exl3_k = exl3_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.wv_dv", i);
    layer->exl3_v = exl3_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_KV_WIDTH);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.wo_ud", i);
    layer->exl3_out = exl3_matrix(el, name, RF_INKLING_Q_WIDTH, RF_INKLING_HIDDEN);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.gate_attn", i);
    layer->exl3_gate = exl3_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_Q_WIDTH);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.wr_du", i);
    layer->exl3_rel = exl3_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_REL * RF_INKLING_HEADS);

    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.attn_sink_proj.weight", i);
    layer->sink = exl3_f32_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_HEADS);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.q_l2_clip.scale", i);
    layer->q_clip = exl3_f32_flat(el, name, (size_t)RF_INKLING_HEADS * RF_INKLING_HEAD_SIZE);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.rel_logits_proj.proj", i);
    layer->rel_bias = exl3_f32_transpose(el, name, RF_INKLING_REL, RF_INKLING_REL_EXTENT, false);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn.rel_l2_clip.scale", i);
    layer->rel_clip = exl3_f32_flat(el, name, (size_t)RF_INKLING_HEADS * RF_INKLING_REL);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.attn_sconv.weight", i);
    layer->attn_post_conv = exl3_f32_flat(el, name, (size_t)RF_INKLING_HIDDEN * RF_INKLING_CONV);

    (void)snprintf(name, sizeof name, "model.llm.attn_res.mlp_queries.%d", i);
    layer->ffn_res_query = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.mlp_norm.weight", i);
    layer->ffn_norm = exl3_f32_flat(el, name, RF_INKLING_HIDDEN);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.mlp_sconv.weight", i);
    layer->ffn_post_conv = exl3_f32_flat(el, name, (size_t)RF_INKLING_HIDDEN * RF_INKLING_CONV);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.mlp.gate.weight", i);
    layer->router = exl3_f32_matrix(el, name, RF_INKLING_HIDDEN, RF_INKLING_EXPERTS);
    (void)snprintf(name, sizeof name, "model.llm.layers.%d.mlp.gate.bias", i);
    layer->router_bias = exl3_f32_flat(el, name, RF_INKLING_EXPERTS);

    layer->exl3_moe_gate = exl3_moe_stack(el, i, "gate_proj", RF_INKLING_EXPERTS, RF_INKLING_HIDDEN,
                                          RF_INKLING_EXPERT_FF);
    layer->exl3_moe_up = exl3_moe_stack(el, i, "up_proj", RF_INKLING_EXPERTS, RF_INKLING_HIDDEN,
                                        RF_INKLING_EXPERT_FF);
    layer->exl3_moe_down = exl3_moe_stack(el, i, "down_proj", RF_INKLING_EXPERTS,
                                          RF_INKLING_EXPERT_FF, RF_INKLING_HIDDEN);

    if (i >= RF_INKLING_CORE_FIRST && i < RF_INKLING_CORE_END && el->ok) {
        bind_exl3_core_layer(el, i, layer, cp_q_f32, cp_kv_f32);
    }
}

static void bind_exl3_tensors(struct exl3_loader *el, struct rf_inkling_model *m)
{
    m->token_embd_norm = exl3_f32_flat(el, "model.llm.embed_norm.weight", RF_INKLING_HIDDEN);
    m->output_res_query = exl3_f32_flat(el, "model.llm.attn_res.output_query", RF_INKLING_HIDDEN);
    m->output_norm = exl3_f32_flat(el, "model.llm.norm.weight", RF_INKLING_HIDDEN);
    m->exl3_output =
        exl3_matrix(el, "model.llm.unembed", RF_INKLING_HIDDEN, RF_INKLING_VOCAB_PADDED);
    m->output = (struct rf_weight){
        .data = nullptr, .type = RF_F16, .rows = RF_INKLING_VOCAB_PADDED, .k = RF_INKLING_HIDDEN};

    const size_t cp_elems =
        (size_t)2 * (RF_INKLING_CORE_END - RF_INKLING_CORE_FIRST) * RF_INKLING_HIDDEN;
    const struct rf_st_tensor *cp_q =
        exl3_find_float(el, "model.llm.middle_cycle_cross_pass_queries", cp_elems);
    const struct rf_st_tensor *cp_kv =
        exl3_find_float(el, "model.llm.middle_cycle_cross_pass_kv_queries", cp_elems);
    float *cp_q_f32 = nullptr;
    float *cp_kv_f32 = nullptr;
    if (el->ok && el->device != nullptr && cp_q != nullptr && cp_kv != nullptr) {
        cp_q_f32 = malloc(cp_elems * sizeof(float));
        cp_kv_f32 = malloc(cp_elems * sizeof(float));
        if (cp_q_f32 == nullptr || cp_kv_f32 == nullptr) {
            free(cp_q_f32);
            free(cp_kv_f32);
            exl3_fail(el, "out of memory");
            return;
        }
        convert_to_f32(cp_q, cp_elems, cp_q_f32);
        convert_to_f32(cp_kv, cp_elems, cp_kv_f32);
    }

    for (int i = 0; i < RF_INKLING_LAYERS && el->ok; i++) {
        bind_exl3_layer(el, i, &m->layers[i], cp_q_f32, cp_kv_f32);
    }

    free(cp_q_f32);
    free(cp_kv_f32);
}

static bool load_exl3(const char *path, struct rf_inkling_model *m, char *error, size_t error_size)
{
    m->is_exl3 = true;
    if (!parse_inkling_config(path, m, error, error_size) ||
        !rf_st_open(path, &m->st, error, error_size)) {
        return false;
    }

    struct exl3_loader el = {
        .st = &m->st,
        .error = error,
        .error_size = error_size,
        .ok = true,
    };
    if (!bind_exl3_embed(&el, m)) {
        return false;
    }
    bind_exl3_tensors(&el, m);
    if (!el.ok) {
        return false;
    }

    const size_t total = align256(el.offset);
    void *dev = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&dev, total))) {
        rf_gpu_alloc_error(total, error, error_size);
        return false;
    }
    m->device = dev;
    m->device_size = total;

    const size_t stage_cap = (size_t)16U * 1024U * 1024U;
    uint8_t *stage = malloc(stage_cap);
    if (stage == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    el.device = dev;
    el.stage = stage;
    el.stage_cap = stage_cap;
    el.offset = 0;
    bind_exl3_tensors(&el, m);
    free(stage);
    if (el.ok) {
        rf_st_drop_pages(&m->st);
    }
    return el.ok;
}

static void build_screen(const struct rf_loader *l, struct rf_inkling_model *m)
{
    if (!l->ok || m->is_exl3 ||
        (m->output.type != RF_Q6_K && m->output.type != RF_Q4_K && m->output.type != RF_Q8_0)) {
        return;
    }
    const size_t bytes = rf_lm_screen_bytes(RF_INKLING_VOCAB, RF_INKLING_HIDDEN);
    size_t free_mem = 0;
    size_t total_mem = 0;
    const size_t headroom = (size_t)2u << 30;
    if (!RF_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem)) || free_mem < bytes + headroom) {
        return;
    }
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, bytes))) {
        return;
    }
    if (!RF_HIP_CHECK(rf_lm_screen_build(m->output.type, m->output.data, RF_INKLING_VOCAB,
                                         RF_INKLING_HIDDEN, buf, &m->screen, nullptr))) {
        (void)RF_HIP_CHECK(hipFree(buf));
        m->screen = (struct rf_lm_screen){0};
        return;
    }
    m->screen_device = buf;
    m->has_screen = true;
}

bool rf_inkling_model_load(const char *path, struct rf_inkling_model **out, char *error,
                           size_t error_size)
{
    struct rf_loader l = {
        .arch = "inkling2_loop", .error = error, .error_size = error_size, .ok = true};
    struct rf_inkling_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        rf_loader_fail(&l, "out of memory");
        return false;
    }
    if (rf_st_is_model_dir(path)) {
        if (!load_exl3(path, m, error, error_size)) {
            rf_inkling_model_free(m);
            return false;
        }
        *out = m;
        return true;
    }
    l.g = &m->gguf;
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    check_architecture(&l, m);
    if (l.ok) {
        load_tensors(&l, m); /* the checking pass, which also names the host tensor */
    }
    const bool copied = l.ok && rf_loader_copy(&l, &m->device_size);
    m->device = l.device;
    if (copied) {
        load_tensors(&l, m);
        if (l.ok) {
            narrow_controls(&l, m);
            build_screen(&l, m);
        }
    }
    if (!l.ok) {
        rf_inkling_model_free(m);
        return false;
    }
    *out = m;
    return true;
}

void rf_inkling_model_free(struct rf_inkling_model *model)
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
    if (model->screen_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->screen_device));
    }
    free(model->exl3_embd_signs);
    rf_st_free(&model->st);
    rf_gguf_free(&model->gguf);
    free(model);
}

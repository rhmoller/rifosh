#include "rf_inkling_model.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_quant.h"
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
        /* rf_loop_controller reads them as F32, as the stock files store them (checked in the
         * checking pass too, where nothing is on the device yet) */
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
        rf_loader_fail(l, "layer %d: unexpected router or expert types", i);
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
        rf_loader_fail(l, "token_embd is not q4_K");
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
    void *device = nullptr;
    if (count > 0 && (!RF_HIP_CHECK(hipMalloc(&device, bytes)) ||
                      !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice)))) {
        rf_loader_fail(l, "cannot copy the loop controllers to the device");
    }
    m->narrow = device; /* (the model's, to free, also when the copy failed) */
    for (size_t k = 0; k < count && l->ok; k++) {
        for (size_t c = 0; c < RF_INKLING_CTRL_NARROW; c++) {
            made[k]->ctrl_bf16[c] = m->narrow + k * layer_weights + c * RF_INKLING_CTRL_WEIGHTS;
        }
    }
    free(host);
}

bool rf_inkling_model_load(const char *path, struct rf_inkling_model **out, char *error,
                           size_t error_size)
{
    struct rf_inkling_model *m = calloc(1, sizeof *m);
    struct rf_loader l = {.g = m != nullptr ? &m->gguf : nullptr,
                          .arch = "inkling2_loop",
                          .error = error,
                          .error_size = error_size,
                          .ok = true};
    if (m == nullptr) {
        rf_loader_fail(&l, "out of memory");
        return false;
    }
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
    rf_gguf_free(&model->gguf);
    free(model);
}

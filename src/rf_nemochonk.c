#include "rf_nemochonk.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_nemochonk_dflash.h"
#include "rf_nemochonk_ops.h"
#include "rf_quant.h"
#include "rf_safetensors.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The types the forward pass multiplies by: dense matrices are Q8_0, Q4_K or Q6_K (k a multiple
 * of 256 for Q4_K/Q6_K), the router F32 and the experts MXFP4. */
static bool multiplies(enum rf_qtype type)
{
    return type == RF_F32 || type == RF_Q8_0 || type == RF_Q4_K || type == RF_Q6_K ||
           type == RF_MXFP4;
}

static bool is_dense_type(enum rf_qtype type)
{
    return type == RF_Q8_0 || type == RF_Q4_K || type == RF_Q6_K;
}

static struct rf_weight matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts, enum rf_qtype type)
{
    const struct rf_weight w = rf_loader_matrix(l, name, k, rows, experts, multiplies);
    if (l->ok && w.type != type) {
        rf_loader_fail(
            l, "%s is %s, not %s (NemoChonk expects MXFP4_MOE or Hybrid MXFP4_MOE-Q4K GGUF)", name,
            rf_qtype_name(w.type), rf_qtype_name(type));
    }
    return w;
}

static struct rf_weight dense_matrix(struct rf_loader *l, const char *name, uint64_t k,
                                     uint64_t rows)
{
    const struct rf_weight w = rf_loader_matrix(l, name, k, rows, 1, multiplies);
    if (l->ok && !is_dense_type(w.type)) {
        rf_loader_fail(l,
                       "%s is %s, not q8_0, q4_K or q6_K (NemoChonk expects MXFP4_MOE or Hybrid "
                       "MXFP4_MOE-Q4K GGUF)",
                       name, rf_qtype_name(w.type));
    }
    if (l->ok && (w.type == RF_Q4_K || w.type == RF_Q6_K) && k % 256 != 0) {
        rf_loader_fail(l, "%s has k not a multiple of 256 for %s", name, rf_qtype_name(w.type));
    }
    return w;
}

/* The key <arch>.<key>, a bool that must be there. */
static bool key_bool(struct rf_loader *l, const char *key)
{
    char full[96];
    (void)snprintf(full, sizeof full, "%s.%s", l->arch, key);
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, full);
    if (kv == nullptr || kv->type != RF_GGUF_BOOL) {
        rf_loader_fail(l, "key %s is missing or not a bool", full);
        return false;
    }
    return kv->value.u != 0;
}

/* The layout: each block's mixer by its KV heads, its FFN by the two widths. */
static void check_layout(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    uint64_t kv_heads[RF_NEMOCHONK_LAYERS] = {0};
    uint64_t ff[RF_NEMOCHONK_LAYERS] = {0};
    uint64_t expert_ff[RF_NEMOCHONK_LAYERS] = {0};
    rf_loader_uint_array(l, "attention.head_count_kv", RF_NEMOCHONK_LAYERS, kv_heads);
    rf_loader_uint_array(l, "feed_forward_length", RF_NEMOCHONK_LAYERS, ff);
    rf_loader_uint_array(l, "expert_feed_forward_length", RF_NEMOCHONK_LAYERS, expert_ff);
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS && l->ok; i++) {
        struct rf_nemochonk_layer *y = &m->layers[i];
        if (kv_heads[i] > 1) {
            rf_loader_fail(l, "layer %u has %llu KV heads, not 0 or 1", i,
                           (unsigned long long)kv_heads[i]);
        }
        y->attention = kv_heads[i] == 1;
        if (ff[i] != 0 && expert_ff[i] != 0) {
            rf_loader_fail(l, "layer %u has both a dense FFN and experts", i);
        } else if (ff[i] != 0 && ff[i] != RF_NEMOCHONK_DENSE_FF) {
            rf_loader_fail(l, "layer %u's FFN is not %d wide", i, RF_NEMOCHONK_DENSE_FF);
        } else if (expert_ff[i] != 0 && expert_ff[i] != RF_NEMOCHONK_EXPERT_FF) {
            rf_loader_fail(l, "layer %u's experts are not %d wide", i, RF_NEMOCHONK_EXPERT_FF);
        }
        y->ffn = RF_NEMOCHONK_FFN_NONE;
        if (ff[i] != 0) {
            y->ffn = RF_NEMOCHONK_FFN_DENSE;
        } else if (expert_ff[i] != 0) {
            y->ffn = RF_NEMOCHONK_FFN_MOE;
        }
    }
}

/* The keys the model and its drafter share. */
static void check_shared_keys(struct rf_loader *l)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"embedding_length", RF_NEMOCHONK_HIDDEN},
        {"vocab_size", RF_NEMOCHONK_VOCAB},
        {"attention.head_count", RF_NEMOCHONK_HEADS},
        {"attention.key_length", RF_NEMOCHONK_HEAD_DIM},
        {"attention.value_length", RF_NEMOCHONK_HEAD_DIM},
        {"attention.indexer.head_count", RF_NEMOCHONK_INDEXER_HEADS},
        {"attention.indexer.key_length", RF_NEMOCHONK_INDEXER_DIM},
        {"attention.indexer.top_k", RF_NEMOCHONK_INDEXER_TOP_K},
        {"expert_count", RF_NEMOCHONK_EXPERTS},
        {"expert_used_count", RF_NEMOCHONK_EXPERTS_USED},
        {"expert_shared_count", 1},
        {"expert_gating_func", 2}, /* sigmoid */
        {"moe_latent_size", RF_NEMOCHONK_LATENT},
        {"ssm.conv_kernel", RF_NEMOCHONK_SSM_CONV},
        {"ssm.group_count", RF_NEMOCHONK_SSM_HEADS},
        {"ssm.time_step_rank", RF_NEMOCHONK_SSM_HEADS},
        {"ssm.state_size", RF_NEMOCHONK_SSM_DIM},
        {"ssm.inner_size", RF_NEMOCHONK_SSM_INNER},
        {"hyper_connection.count", RF_NEMOCHONK_STREAMS},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }
}

/* Whether the router's bias is added to the logits (key router_bias_space: "logit"), not the
 * scores ("score"). */
static bool bias_on_logits(struct rf_loader *l)
{
    char full[96];
    struct rf_gguf_string bias = {0};
    (void)snprintf(full, sizeof full, "%s.router_bias_space", l->arch);
    if (l->ok && !rf_gguf_get_string(l->g, full, &bias)) {
        rf_loader_fail(l, "key %s is missing", full);
    } else if (l->ok && !rf_gguf_string_eq(bias, "score") && !rf_gguf_string_eq(bias, "logit")) {
        rf_loader_fail(l, "key %s is neither score nor logit", full);
    }
    return l->ok && rf_gguf_string_eq(bias, "logit");
}

static void check_architecture(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    check_shared_keys(l);
    rf_loader_expect_uint(l, "block_count", RF_NEMOCHONK_LAYERS);
    if (!l->ok) {
        return;
    }
    m->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    m->norm_eps = rf_loader_float(l, "attention.layer_norm_epsilon");
    m->expert_scale = rf_loader_float(l, "expert_weights_scale");
    if (l->ok && !key_bool(l, "expert_weights_norm")) {
        rf_loader_fail(l, "the experts' weights are not normalized");
    }
    /* llama.cpp's clamp on the GDP decay, absent from the published file: none is applied */
    char full[96];
    (void)snprintf(full, sizeof full, "%s.ssm.decay_min", l->arch);
    if (l->ok && rf_gguf_find_kv(l->g, full) != nullptr) {
        rf_loader_fail(l, "key %s is not supported", full);
    }
    m->bias_on_logits = bias_on_logits(l);

    check_layout(l, m);
}

static void load_hc(struct rf_loader *l, uint32_t i, const char *which, struct rf_nemochonk_hc *hc)
{
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%u.hc_%s_read.weight", i, which);
    hc->read = rf_loader_vector(l, name, RF_NEMOCHONK_STREAMS, 1, false);
    (void)snprintf(name, sizeof name, "blk.%u.hc_%s_write.weight", i, which);
    hc->write = rf_loader_vector(l, name, RF_NEMOCHONK_STREAMS, 1, false);
    (void)snprintf(name, sizeof name, "blk.%u.hc_%s_mix.weight", i, which);
    hc->mix = rf_loader_tensor(l, name, RF_F16, RF_NEMOCHONK_STREAMS, RF_NEMOCHONK_STREAMS, false);
}

#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)

static void load_gdp(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    y->q = dense_matrix(l, NAME("attn_q.weight"), h, RF_NEMOCHONK_SSM_Q);
    y->k = dense_matrix(l, NAME("attn_k.weight"), h, RF_NEMOCHONK_SSM_K);
    y->v = dense_matrix(l, NAME("attn_v.weight"), h, RF_NEMOCHONK_SSM_V);
    y->o = dense_matrix(l, NAME("attn_output.weight"), RF_NEMOCHONK_SSM_INNER, h);
    y->gate = dense_matrix(l, NAME("attn_gate.weight"), h, RF_NEMOCHONK_SSM_INNER);
    y->alpha = dense_matrix(l, NAME("ssm_alpha.weight"), h, RF_NEMOCHONK_SSM_HEADS);
    y->beta = dense_matrix(l, NAME("ssm_beta.weight"), h,
                           (uint64_t)RF_NEMOCHONK_SSM_STEPS * RF_NEMOCHONK_SSM_HEADS);
    y->ssm_conv = rf_loader_vector(l, NAME("ssm_conv1d.weight"), RF_NEMOCHONK_SSM_CONV,
                                   RF_NEMOCHONK_SSM_CHANNELS, false);
    y->ssm_a = rf_loader_vector(l, NAME("ssm_a.weight"), RF_NEMOCHONK_SSM_HEADS, 1, false);
    y->ssm_dt = rf_loader_vector(l, NAME("ssm_dt.bias"), RF_NEMOCHONK_SSM_HEADS, 1, false);
    y->ssm_norm = rf_loader_vector(l, NAME("ssm_norm.weight"), RF_NEMOCHONK_SSM_INNER, 1, false);
}

/* index_proj: dense on trunk (Q8_0/Q4_K/Q6_K) or F32 on the drafter. */
static void load_attention(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y,
                           bool index_proj_f32)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    const uint64_t heads = (uint64_t)RF_NEMOCHONK_HEADS * RF_NEMOCHONK_HEAD_DIM;
    y->q = dense_matrix(l, NAME("attn_q.weight"), h, heads);
    y->k = dense_matrix(l, NAME("attn_k.weight"), h, RF_NEMOCHONK_HEAD_DIM);
    y->v = dense_matrix(l, NAME("attn_v.weight"), h, RF_NEMOCHONK_HEAD_DIM);
    y->o = dense_matrix(l, NAME("attn_output.weight"), heads, h);
    const uint64_t index_q = (uint64_t)RF_NEMOCHONK_INDEXER_HEADS * RF_NEMOCHONK_INDEXER_DIM;
    y->index_q = dense_matrix(l, NAME("indexer.attn_q_b.weight"), h, index_q);
    y->index_k = dense_matrix(l, NAME("indexer.attn_k.weight"), h, RF_NEMOCHONK_INDEXER_DIM);
    y->index_proj =
        index_proj_f32
            ? matrix(l, NAME("indexer.proj.weight"), h, RF_NEMOCHONK_INDEXER_HEADS, 1, RF_F32)
            : dense_matrix(l, NAME("indexer.proj.weight"), h, RF_NEMOCHONK_INDEXER_HEADS);
    y->index_q_norm = rf_loader_vector(l, NAME("indexer.q_norm.weight"), h, 1, false);
    y->index_q_bias = rf_loader_vector(l, NAME("indexer.q_norm.bias"), h, 1, false);
    y->index_k_norm =
        rf_loader_vector(l, NAME("indexer.k_norm.weight"), RF_NEMOCHONK_INDEXER_DIM, 1, false);
    y->index_k_bias =
        rf_loader_vector(l, NAME("indexer.k_norm.bias"), RF_NEMOCHONK_INDEXER_DIM, 1, false);
}

/* The latent MoE's tensors but the stream read. */
static void load_moe(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    const uint64_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint64_t latent = RF_NEMOCHONK_LATENT;
    y->up = dense_matrix(l, NAME("ffn_up_shexp.weight"), h, ff);
    y->down = dense_matrix(l, NAME("ffn_down_shexp.weight"), ff, h);
    y->pre_exp_norm = rf_loader_vector(l, NAME("ffn_pre_exp_norm.weight"), h, 1, false);
    y->router = matrix(l, NAME("ffn_gate_inp.weight"), h, RF_NEMOCHONK_EXPERTS, 1, RF_F32);
    y->router_bias = rf_loader_vector(l, NAME("exp_probs_b.bias"), RF_NEMOCHONK_EXPERTS, 1, false);
    y->latent_down = dense_matrix(l, NAME("ffn_latent_down.weight"), h, latent);
    y->latent_up = dense_matrix(l, NAME("ffn_latent_up.weight"), latent, h);
    y->routed_norm = rf_loader_vector(l, NAME("ffn_routed_norm.weight"), latent, 1, false);
    y->up_exps = matrix(l, NAME("ffn_up_exps.weight"), latent, ff, RF_NEMOCHONK_EXPERTS, RF_MXFP4);
    y->down_exps =
        matrix(l, NAME("ffn_down_exps.weight"), ff, latent, RF_NEMOCHONK_EXPERTS, RF_MXFP4);
}

static void load_ffn(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), h, 1, false);
    load_hc(l, i, "ffn", &y->hc_ffn);
    if (y->ffn == RF_NEMOCHONK_FFN_DENSE) {
        y->up = dense_matrix(l, NAME("ffn_up.weight"), h, RF_NEMOCHONK_DENSE_FF);
        y->down = dense_matrix(l, NAME("ffn_down.weight"), RF_NEMOCHONK_DENSE_FF, h);
        return;
    }
    y->hc_moe_read =
        rf_loader_vector(l, NAME("hc_moe_read.weight"), RF_NEMOCHONK_STREAMS, 1, false);
    load_moe(l, i, y);
}

#undef NAME

static void load_tensors(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    const uint64_t embd_ne[2] = {RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    if (embd != nullptr && !is_dense_type(embd->type)) {
        rf_loader_fail(l,
                       "token_embd.weight is %s, not q8_0, q4_K or q6_K (NemoChonk expects "
                       "MXFP4_MOE or Hybrid MXFP4_MOE-Q4K GGUF)",
                       rf_qtype_name(embd->type));
    }
    if (!l->ok || embd == nullptr) {
        return;
    }
    l->host[0] = embd;
    m->token_embd = embd->data;
    m->token_embd_type = embd->type;
    m->hc_head_read = rf_loader_vector(l, "hc_head_read.weight", RF_NEMOCHONK_STREAMS, 1, false);
    m->output_norm = rf_loader_vector(l, "output_norm.weight", RF_NEMOCHONK_HIDDEN, 1, false);
    m->output = dense_matrix(l, "output.weight", RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_VOCAB);
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS && l->ok; i++) {
        struct rf_nemochonk_layer *y = &m->layers[i];
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%u.attn_norm.weight", i);
        y->attn_norm = rf_loader_vector(l, name, RF_NEMOCHONK_HIDDEN, 1, false);
        load_hc(l, i, "attn", &y->hc_attn);
        if (y->attention) {
            load_attention(l, i, y, false);
        } else {
            load_gdp(l, i, y);
        }
        if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
            load_ffn(l, i, y);
        }
    }
    if (l->ok && rf_gguf_find_tensor(l->g, "blk.40.attn_norm.weight") != nullptr) {
        rf_loader_fail(l, "the file has an MTP block: rifosh loads the drafter from a file of "
                          "its own");
    }
}

/* ------------------------------------------------------------------- the drafter */

enum {
    MTP_LAYER = RF_NEMOCHONK_LAYERS /* the drafter's block, after the model's */
};

/* Whether two floats have the same bits. */
static bool same_float(float a, float b)
{
    uint32_t x = 0;
    uint32_t y = 0;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

static void check_mtp_architecture(struct rf_loader *l, const struct rf_nemochonk_model *m)
{
    check_shared_keys(l);
    rf_loader_expect_uint(l, "block_count", MTP_LAYER + 1);
    rf_loader_expect_uint(l, "nextn_predict_layers", 1);
    uint64_t kv_heads[MTP_LAYER + 1] = {0};
    uint64_t ff[MTP_LAYER + 1] = {0};
    uint64_t expert_ff[MTP_LAYER + 1] = {0};
    rf_loader_uint_array(l, "attention.head_count_kv", MTP_LAYER + 1, kv_heads);
    rf_loader_uint_array(l, "feed_forward_length", MTP_LAYER + 1, ff);
    rf_loader_uint_array(l, "expert_feed_forward_length", MTP_LAYER + 1, expert_ff);
    if (l->ok && (kv_heads[MTP_LAYER] != 1 || ff[MTP_LAYER] != 0 ||
                  expert_ff[MTP_LAYER] != RF_NEMOCHONK_EXPERT_FF)) {
        rf_loader_fail(l, "the drafter's block is not MQA and the latent MoE as rifosh expects");
    }
    const float eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    const float scale = rf_loader_float(l, "expert_weights_scale");
    if (l->ok && (!same_float(eps, m->rms_eps) || !same_float(scale, m->expert_scale) ||
                  bias_on_logits(l) != m->bias_on_logits)) {
        rf_loader_fail(l, "the drafter's norm epsilon, experts' scale or router bias is not the "
                          "model's");
    }
}

static void load_mtp_tensors(struct rf_loader *l, const struct rf_nemochonk_model *m,
                             struct rf_nemochonk_mtp *d)
{
    const uint64_t embd_ne[2] = {RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    const struct rf_gguf_tensor *out = rf_loader_find(l, "output.weight", 2, embd_ne, false);
    if (!l->ok || embd == nullptr || out == nullptr) {
        return;
    }
    if (!is_dense_type(embd->type) || !is_dense_type(out->type)) {
        rf_loader_fail(
            l, "the drafter's token_embd.weight or output.weight is not q8_0, q4_K or q6_K");
        return;
    }
    l->host[0] = embd; /* the model's are used: these stay in the file */
    l->host[1] = out;
    (void)m;
    const uint32_t i = MTP_LAYER;
    struct rf_nemochonk_layer *y = &d->layer;
    *y = (struct rf_nemochonk_layer){.attention = true, .ffn = RF_NEMOCHONK_FFN_MOE};
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->attn_norm = rf_loader_vector(l, NAME("attn_norm.weight"), h, 1, false);
    load_attention(l, i, y, true);
    y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), h, 1, false);
    load_moe(l, i, y);
    d->enorm = rf_loader_vector(l, NAME("nextn.enorm.weight"), h, 1, false);
    d->hnorm = rf_loader_vector(l, NAME("nextn.hnorm.weight"), h, 1, false);
    d->head_norm = rf_loader_vector(l, NAME("nextn.shared_head_norm.weight"), h, 1, false);
    d->eh_proj = dense_matrix(l, NAME("nextn.eh_proj.weight"), 2 * h, h);
#undef NAME
}

/* Narrow F32 router weights to BF16 when every weight is an exact BF16 value (bit-identical,
 * halving router memory traffic on decode/batch and enabling WMMA BF16 GEMM on prefill). */
static void narrow_routers(struct rf_loader *l, struct rf_nemochonk_layer *layers, uint32_t first,
                           uint32_t count, uint16_t **device)
{
    const size_t weights = (size_t)RF_NEMOCHONK_EXPERTS * RF_NEMOCHONK_HIDDEN;
    const size_t layer_bytes = weights * sizeof(uint16_t);
    uint32_t moe_count = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (layers[i].ffn == RF_NEMOCHONK_FFN_MOE) {
            moe_count++;
        }
    }
    if (moe_count == 0) {
        return;
    }
    uint16_t *host = malloc((size_t)moe_count * layer_bytes);
    if (host == nullptr) {
        rf_loader_fail(l, "out of memory");
        return;
    }
    uint32_t narrow = 0;
    bool is_narrow[RF_NEMOCHONK_LAYERS + 1] = {false};
    for (uint32_t i = 0; i < count; i++) {
        if (layers[i].ffn != RF_NEMOCHONK_FFN_MOE) {
            continue;
        }
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%u.ffn_gate_inp.weight", first + i);
        const struct rf_gguf_tensor *router = rf_gguf_find_tensor(l->g, name);
        uint16_t *to = host + (size_t)narrow * weights;
        is_narrow[i] = router != nullptr && rf_f32_as_bf16(router->data, weights, to);
        narrow += is_narrow[i] ? 1 : 0;
    }
    *device = rf_loader_device_copy(l, host, (size_t)narrow * layer_bytes, "the routers");
    for (uint32_t i = 0, at = 0; i < count && l->ok; i++) {
        if (is_narrow[i]) {
            layers[i].router_bf16 = *device + (size_t)at * weights;
            at++;
        }
    }
    free(host);
}

static void build_screen(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    if (!l->ok || (m->output.type != RF_Q6_K && m->output.type != RF_Q8_0) ||
        m->output.k != RF_NEMOCHONK_HIDDEN || m->output.rows % 256u != 0) {
        return;
    }
    const size_t bytes = rf_nemochonk_screen_bytes(m->output.rows);
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, bytes))) {
        rf_loader_fail(l, "out of GPU memory for the output head screen");
        return;
    }
    if (!RF_HIP_CHECK(rf_nemochonk_screen_build(m->output.type, m->output.data, m->output.rows,
                                                m->output.k, buf, &m->screen, nullptr))) {
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    m->screen_device = buf;
    m->has_screen = true;
}

static bool down_col_q8_eligible(const struct rf_nemochonk_layer *y)
{
    return y->ffn != RF_NEMOCHONK_FFN_NONE && y->down.type == RF_Q8_0 && y->down.rows % 4u == 0 &&
           y->down.k % 512u == 0;
}

static bool down_col_q4k_eligible(const struct rf_nemochonk_layer *y)
{
    return y->ffn != RF_NEMOCHONK_FFN_NONE && y->down.type == RF_Q4_K && y->down.rows % 4u == 0 &&
           y->down.k % 256u == 0;
}

static void repack_down_exps(struct rf_loader *l, struct rf_nemochonk_layer *layers, uint32_t count)
{
    if (!l->ok) {
        return;
    }
    const size_t expert_stride =
        (size_t)RF_NEMOCHONK_LATENT * rf_qtype_row_bytes(RF_MXFP4, RF_NEMOCHONK_EXPERT_FF);
    const size_t layer_bytes = (size_t)RF_NEMOCHONK_EXPERTS * expert_stride;
    uint32_t eligible = 0;
    for (uint32_t i = 0; i < count; i++) {
        const struct rf_nemochonk_layer *y = &layers[i];
        if (y->ffn == RF_NEMOCHONK_FFN_MOE && y->down_exps.type == RF_MXFP4 &&
            y->down_exps.rows == RF_NEMOCHONK_LATENT && y->down_exps.k == RF_NEMOCHONK_EXPERT_FF &&
            (uintptr_t)y->down_exps.data % 16u == 0u) {
            eligible++;
        }
    }
    if (eligible == 0) {
        return;
    }
    uint8_t *tmp = nullptr;
    if (!RF_HIP_CHECK(hipMalloc((void **)&tmp, layer_bytes))) {
        return; /* non-fatal: fall back to raw MXFP4 down_exps */
    }
    bool ok = true;
    for (uint32_t i = 0; i < count && ok; i++) {
        struct rf_nemochonk_layer *y = &layers[i];
        if (y->ffn != RF_NEMOCHONK_FFN_MOE || y->down_exps.type != RF_MXFP4 ||
            y->down_exps.rows != RF_NEMOCHONK_LATENT || y->down_exps.k != RF_NEMOCHONK_EXPERT_FF ||
            (uintptr_t)y->down_exps.data % 16u != 0u) {
            continue;
        }
        const ptrdiff_t offset = y->down_exps.data - l->device;
        uint8_t *dst = l->device + offset;
        ok = RF_HIP_CHECK(rf_nemochonk_mxfp4_pair_repack(y->down_exps.data, tmp,
                                                         RF_NEMOCHONK_EXPERTS, RF_NEMOCHONK_LATENT,
                                                         RF_NEMOCHONK_EXPERT_FF, nullptr)) &&
             RF_HIP_CHECK(hipMemcpyAsync(dst, tmp, layer_bytes, hipMemcpyDeviceToDevice, nullptr));
        if (ok) {
            y->down_exps_paired = true;
        }
    }
    ok = ok && RF_HIP_CHECK(hipDeviceSynchronize());
    (void)RF_HIP_CHECK(hipFree(tmp));
    if (!ok) {
        rf_loader_fail(l, "failed to repack MXFP4 down experts");
    }
}

static void build_col_down(struct rf_loader *l, struct rf_nemochonk_layer *layers, uint32_t count,
                           void **device)
{
    if (!l->ok) {
        return;
    }
    size_t total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (down_col_q8_eligible(&layers[i])) {
            const size_t bytes = rf_nemochonk_col_q8_bytes(layers[i].down.rows, layers[i].down.k);
            total = ((total + 255u) & ~(size_t)255u) + bytes;
        } else if (down_col_q4k_eligible(&layers[i])) {
            const size_t bytes = rf_nemochonk_col_q4k_bytes(layers[i].down.rows, layers[i].down.k);
            total = ((total + 255u) & ~(size_t)255u) + bytes;
        }
    }
    if (total == 0) {
        return;
    }
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, total))) {
        rf_loader_fail(l, "out of GPU memory for column-major FFN down weights");
        return;
    }
    size_t off = 0;
    bool ok = true;
    for (uint32_t i = 0; i < count && ok; i++) {
        struct rf_nemochonk_layer *y = &layers[i];
        if (down_col_q8_eligible(y)) {
            off = (off + 255u) & ~(size_t)255u;
            const size_t bytes = rf_nemochonk_col_q8_bytes(y->down.rows, y->down.k);
            ok = RF_HIP_CHECK(rf_nemochonk_col_q8_build(y->down.type, y->down.data, y->down.rows,
                                                        y->down.k, (uint8_t *)buf + off,
                                                        &y->down_col, nullptr));
            off += bytes;
        } else if (down_col_q4k_eligible(y)) {
            off = (off + 255u) & ~(size_t)255u;
            const size_t bytes = rf_nemochonk_col_q4k_bytes(y->down.rows, y->down.k);
            ok = RF_HIP_CHECK(rf_nemochonk_col_q4k_build(y->down.data, y->down.rows, y->down.k,
                                                         (uint8_t *)buf + off, &y->down_col4k,
                                                         nullptr));
            off += bytes;
        }
    }
    ok = ok && RF_HIP_CHECK(hipDeviceSynchronize());
    if (!ok) {
        for (uint32_t i = 0; i < count; i++) {
            layers[i].down_col = (struct rf_nemochonk_col_q8){0};
            layers[i].down_col4k = (struct rf_nemochonk_col_q4k){0};
        }
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    *device = buf;
}

static bool up_screen_eligible(const struct rf_nemochonk_layer *y)
{
    return y->ffn == RF_NEMOCHONK_FFN_MOE && y->up_exps.type == RF_MXFP4 &&
           y->up_exps.rows == RF_NEMOCHONK_EXPERT_FF && y->up_exps.k == RF_NEMOCHONK_LATENT;
}

static void build_up_screen(const struct rf_loader *l, struct rf_nemochonk_model *m)
{
    if (!l->ok) {
        return;
    }
    const size_t layer_bytes =
        rf_nemochonk_up_screen_bytes(RF_NEMOCHONK_EXPERTS, RF_NEMOCHONK_EXPERT_FF);
    const size_t aligned = (layer_bytes + 255u) & ~(size_t)255u;
    size_t total = 0;
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        if (up_screen_eligible(&m->layers[i])) {
            total += aligned;
        }
    }
    if (total == 0) {
        return;
    }
    size_t free_mem = 0;
    size_t total_mem = 0;
    /* Keep >= 8 GiB headroom for KV cache, scratch, and drafter before allocating ~10.9 GiB. */
    const size_t headroom = (size_t)8u << 30;
    if (!RF_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem)) || free_mem < total + headroom) {
        return;
    }
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, total))) {
        return;
    }
    const size_t expert_stride =
        (size_t)RF_NEMOCHONK_EXPERT_FF * rf_qtype_row_bytes(RF_MXFP4, RF_NEMOCHONK_LATENT);
    size_t off = 0;
    bool ok = true;
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS && ok; i++) {
        struct rf_nemochonk_layer *y = &m->layers[i];
        if (!up_screen_eligible(y)) {
            continue;
        }
        ok = RF_HIP_CHECK(rf_nemochonk_up_screen_build(
            y->up_exps.data, expert_stride, RF_NEMOCHONK_EXPERTS, RF_NEMOCHONK_EXPERT_FF,
            RF_NEMOCHONK_LATENT, (uint8_t *)buf + off, &y->up_screen, nullptr));
        off += aligned;
    }
    ok = ok && RF_HIP_CHECK(hipDeviceSynchronize());
    if (!ok) {
        for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
            m->layers[i].up_screen = (struct rf_nemochonk_up_screen){0};
        }
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    m->up_screen_device = buf;
    m->has_up_screen = true;
}

static bool gdp_q3_eligible(const struct rf_nemochonk_layer *y)
{
    if (y->attention) {
        return false;
    }
    const struct rf_weight *ws[4] = {&y->q, &y->k, &y->v, &y->gate};
    for (unsigned i = 0; i < 4; i++) {
        if ((ws[i]->type != RF_Q4_K && ws[i]->type != RF_Q8_0) || ws[i]->k != RF_NEMOCHONK_HIDDEN ||
            ws[i]->rows == 0) {
            return false;
        }
    }
    return true;
}

static void build_gdp_q3(const struct rf_loader *l, struct rf_nemochonk_model *m)
{
    if (!l->ok) {
        return;
    }
    const size_t align_mask = 255u;
    const size_t q_bytes =
        (rf_nemochonk_q3a_bytes(RF_NEMOCHONK_SSM_Q, RF_NEMOCHONK_HIDDEN) + align_mask) &
        ~align_mask;
    const size_t k_bytes =
        (rf_nemochonk_q3a_bytes(RF_NEMOCHONK_SSM_K, RF_NEMOCHONK_HIDDEN) + align_mask) &
        ~align_mask;
    const size_t v_bytes =
        (rf_nemochonk_q3a_bytes(RF_NEMOCHONK_SSM_V, RF_NEMOCHONK_HIDDEN) + align_mask) &
        ~align_mask;
    const size_t g_bytes =
        (rf_nemochonk_q3a_bytes(RF_NEMOCHONK_SSM_INNER, RF_NEMOCHONK_HIDDEN) + align_mask) &
        ~align_mask;
    const size_t layer_bytes = q_bytes + k_bytes + v_bytes + g_bytes;

    size_t total = 0;
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
        if (gdp_q3_eligible(&m->layers[i])) {
            total += layer_bytes;
        }
    }
    if (total == 0) {
        return;
    }
    size_t free_mem = 0;
    size_t total_mem = 0;
    const size_t headroom = (size_t)4u << 30;
    if (!RF_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem)) || free_mem < total + headroom) {
        return;
    }
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, total))) {
        return;
    }
    size_t off = 0;
    bool ok = true;
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS && ok; i++) {
        struct rf_nemochonk_layer *y = &m->layers[i];
        if (!gdp_q3_eligible(y)) {
            continue;
        }
        uint8_t *base = (uint8_t *)buf + off;
        uint8_t *dq = base;
        uint8_t *dk = dq + q_bytes;
        uint8_t *dv = dk + k_bytes;
        uint8_t *dg = dv + v_bytes;
        ok = RF_HIP_CHECK(
                 rf_nemochonk_q3a_build(y->q.type, y->q.data, y->q.rows, y->q.k, dq, nullptr)) &&
             RF_HIP_CHECK(
                 rf_nemochonk_q3a_build(y->k.type, y->k.data, y->k.rows, y->k.k, dk, nullptr)) &&
             RF_HIP_CHECK(
                 rf_nemochonk_q3a_build(y->v.type, y->v.data, y->v.rows, y->v.k, dv, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_q3a_build(y->gate.type, y->gate.data, y->gate.rows,
                                                 y->gate.k, dg, nullptr));
        if (ok) {
            y->q3_q = dq;
            y->q3_k = dk;
            y->q3_v = dv;
            y->q3_gate = dg;
        }
        off += layer_bytes;
    }
    ok = ok && RF_HIP_CHECK(hipDeviceSynchronize());
    if (!ok) {
        for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS; i++) {
            m->layers[i].q3_q = nullptr;
            m->layers[i].q3_k = nullptr;
            m->layers[i].q3_v = nullptr;
            m->layers[i].q3_gate = nullptr;
        }
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    m->gdp_q3_device = buf;
    m->has_gdp_q3 = true;
}

static void build_mtp_up_screen(const struct rf_loader *l, struct rf_nemochonk_mtp *d)
{
    if (!l->ok || !up_screen_eligible(&d->layer)) {
        return;
    }
    const size_t bytes = rf_nemochonk_up_screen_bytes(RF_NEMOCHONK_EXPERTS, RF_NEMOCHONK_EXPERT_FF);
    size_t free_mem = 0;
    size_t total_mem = 0;
    const size_t headroom = (size_t)4u << 30;
    if (!RF_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem)) || free_mem < bytes + headroom) {
        return;
    }
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, bytes))) {
        return;
    }
    const size_t expert_stride =
        (size_t)RF_NEMOCHONK_EXPERT_FF * rf_qtype_row_bytes(RF_MXFP4, RF_NEMOCHONK_LATENT);
    const bool ok =
        RF_HIP_CHECK(rf_nemochonk_up_screen_build(
            d->layer.up_exps.data, expert_stride, RF_NEMOCHONK_EXPERTS, RF_NEMOCHONK_EXPERT_FF,
            RF_NEMOCHONK_LATENT, buf, &d->layer.up_screen, nullptr)) &&
        RF_HIP_CHECK(hipDeviceSynchronize());
    if (!ok) {
        d->layer.up_screen = (struct rf_nemochonk_up_screen){0};
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    d->up_screen_device = buf;
}

static void build_draft_sign_head(struct rf_nemochonk_model *m)
{
    if (m->has_sign_head || (m->output.type != RF_Q6_K && m->output.type != RF_Q8_0) ||
        m->output.k != RF_NEMOCHONK_HIDDEN || m->output.rows % 2u != 0) {
        return;
    }
    const size_t bytes = rf_nemochonk_sign_head_bytes(m->output.rows);
    void *buf = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&buf, bytes))) {
        return; /* non-fatal: fall back to row-major draft head */
    }
    if (!RF_HIP_CHECK(rf_nemochonk_sign_head_build(m->output.type, m->output.data, m->output.rows,
                                                   m->output.k, buf, &m->sign_head, nullptr))) {
        (void)RF_HIP_CHECK(hipFree(buf));
        return;
    }
    m->sign_device = buf;
    m->has_sign_head = true;
}

static void free_mtp(struct rf_nemochonk_model *m)
{
    if (m->mtp == nullptr) {
        return;
    }
    if (m->mtp->up_screen_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->up_screen_device));
    }
    if (m->mtp->col_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->col_device));
    }
    if (m->mtp->routers_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->routers_bf16));
    }
    if (m->mtp->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->device));
    }
    rf_gguf_free(&m->mtp->gguf);
    free(m->mtp);
    m->mtp = nullptr;
}

bool rf_nemochonk_load_drafter(struct rf_nemochonk_model *model, const char *path, char *error,
                               size_t error_size)
{
    free_mtp(model);
    rf_nemochonk_dflash_free(model->dflash);
    model->dflash = nullptr;
    if (rf_st_is_model_dir(path)) {
        if (!rf_nemochonk_dflash_load(path, &model->dflash, error, error_size)) {
            return false;
        }
        build_draft_sign_head(model);
        return true;
    }
    struct rf_nemochonk_mtp *d = calloc(1, sizeof *d);
    struct rf_loader l = {.g = d != nullptr ? &d->gguf : nullptr,
                          .arch = "nemochonk",
                          .error = error,
                          .error_size = error_size,
                          .ok = true};
    if (d == nullptr) {
        rf_loader_fail(&l, "out of memory");
        return false;
    }
    if (!rf_gguf_open(path, &d->gguf, error, error_size)) {
        free(d);
        return false;
    }
    model->mtp = d;
    check_mtp_architecture(&l, model);
    if (l.ok) {
        load_mtp_tensors(&l, model, d); /* the checking pass, which names the host tensors */
    }
    if (l.ok && rf_loader_copy(&l, &d->device_size)) {
        load_mtp_tensors(&l, model, d);
        narrow_routers(&l, &d->layer, MTP_LAYER, 1, &d->routers_bf16);
        build_col_down(&l, &d->layer, 1, &d->col_device);
        repack_down_exps(&l, &d->layer, 1);
        build_mtp_up_screen(&l, d);
        if (l.ok) {
            build_draft_sign_head(model);
        }
    }
    d->device = l.device;
    if (!l.ok) {
        free_mtp(model);
        return false;
    }
    return true;
}

bool rf_nemochonk_load(const char *path, struct rf_nemochonk_model **out, char *error,
                       size_t error_size)
{
    struct rf_nemochonk_model *m = calloc(1, sizeof *m);
    struct rf_loader l = {.g = m != nullptr ? &m->gguf : nullptr,
                          .arch = "nemochonk",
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
    uint64_t splits = 0;
    if (rf_gguf_get_uint(&m->gguf, "split.count", &splits) && splits > 1) {
        rf_loader_fail(&l, "the file is one of %llu splits: merge them with llama-gguf-split",
                       (unsigned long long)splits);
    }
    check_architecture(&l, m);
    if (l.ok) {
        load_tensors(&l, m); /* the checking pass, which also names the host tensor */
    }
    if (l.ok && rf_loader_copy(&l, &m->device_size)) {
        load_tensors(&l, m);
        narrow_routers(&l, m->layers, 0, RF_NEMOCHONK_LAYERS, &m->routers_bf16);
        build_screen(&l, m);
        build_col_down(&l, m->layers, RF_NEMOCHONK_LAYERS, &m->col_device);
        repack_down_exps(&l, m->layers, RF_NEMOCHONK_LAYERS);
        build_up_screen(&l, m);
        build_gdp_q3(&l, m);
    }
    m->device = l.device;
    if (!l.ok) {
        rf_nemochonk_free(m);
        return false;
    }
    *out = m;
    return true;
}

void rf_nemochonk_free(struct rf_nemochonk_model *model)
{
    if (model == nullptr) {
        return;
    }
    free_mtp(model);
    rf_nemochonk_dflash_free(model->dflash);
    model->dflash = nullptr;
    if (model->gdp_q3_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->gdp_q3_device));
    }
    if (model->up_screen_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->up_screen_device));
    }
    if (model->col_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->col_device));
    }
    if (model->sign_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->sign_device));
    }
    if (model->screen_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->screen_device));
    }
    if (model->routers_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->routers_bf16));
    }
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    rf_gguf_free(&model->gguf);
    free(model);
}

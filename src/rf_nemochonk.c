#include "rf_nemochonk.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_quant.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* The types the forward pass multiplies by: the file's matrices are Q8_0, the router F32 and
 * the experts MXFP4. */
static bool multiplies(enum rf_qtype type)
{
    return type == RF_F32 || type == RF_Q8_0 || type == RF_MXFP4;
}

static struct rf_weight matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts, enum rf_qtype type)
{
    const struct rf_weight w = rf_loader_matrix(l, name, k, rows, experts, multiplies);
    if (l->ok && w.type != type) {
        rf_loader_fail(l, "%s is not of the type rifosh multiplies it as", name);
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

static void check_architecture(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"block_count", RF_NEMOCHONK_LAYERS},
        {"embedding_length", RF_NEMOCHONK_HIDDEN},
        {"vocab_size", RF_NEMOCHONK_VOCAB},
        {"attention.head_count", RF_NEMOCHONK_HEADS},
        {"attention.key_length", RF_NEMOCHONK_HEAD_DIM},
        {"attention.value_length", RF_NEMOCHONK_HEAD_DIM},
        {"attention.indexer.head_count", RF_NEMOCHONK_INDEXER_HEADS},
        {"attention.indexer.key_length", RF_NEMOCHONK_INDEXER_DIM},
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
    (void)rf_loader_uint(l, "attention.indexer.top_k"); /* dense attention: used from DSA on */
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
    struct rf_gguf_string bias = {0};
    (void)snprintf(full, sizeof full, "%s.router_bias_space", l->arch);
    if (l->ok && !rf_gguf_get_string(l->g, full, &bias)) {
        rf_loader_fail(l, "key %s is missing", full);
    } else if (l->ok && !rf_gguf_string_eq(bias, "score") && !rf_gguf_string_eq(bias, "logit")) {
        rf_loader_fail(l, "key %s is neither score nor logit", full);
    }
    m->bias_on_logits = l->ok && rf_gguf_string_eq(bias, "logit");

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
    y->q = matrix(l, NAME("attn_q.weight"), h, RF_NEMOCHONK_SSM_Q, 1, RF_Q8_0);
    y->k = matrix(l, NAME("attn_k.weight"), h, RF_NEMOCHONK_SSM_K, 1, RF_Q8_0);
    y->v = matrix(l, NAME("attn_v.weight"), h, RF_NEMOCHONK_SSM_V, 1, RF_Q8_0);
    y->o = matrix(l, NAME("attn_output.weight"), RF_NEMOCHONK_SSM_INNER, h, 1, RF_Q8_0);
    y->gate = matrix(l, NAME("attn_gate.weight"), h, RF_NEMOCHONK_SSM_INNER, 1, RF_Q8_0);
    y->alpha = matrix(l, NAME("ssm_alpha.weight"), h, RF_NEMOCHONK_SSM_HEADS, 1, RF_Q8_0);
    y->beta = matrix(l, NAME("ssm_beta.weight"), h,
                     (uint64_t)RF_NEMOCHONK_SSM_STEPS * RF_NEMOCHONK_SSM_HEADS, 1, RF_Q8_0);
    y->ssm_conv = rf_loader_vector(l, NAME("ssm_conv1d.weight"), RF_NEMOCHONK_SSM_CONV,
                                   RF_NEMOCHONK_SSM_CHANNELS, false);
    y->ssm_a = rf_loader_vector(l, NAME("ssm_a.weight"), RF_NEMOCHONK_SSM_HEADS, 1, false);
    y->ssm_dt = rf_loader_vector(l, NAME("ssm_dt.bias"), RF_NEMOCHONK_SSM_HEADS, 1, false);
    y->ssm_norm = rf_loader_vector(l, NAME("ssm_norm.weight"), RF_NEMOCHONK_SSM_INNER, 1, false);
}

static void load_attention(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    const uint64_t heads = (uint64_t)RF_NEMOCHONK_HEADS * RF_NEMOCHONK_HEAD_DIM;
    y->q = matrix(l, NAME("attn_q.weight"), h, heads, 1, RF_Q8_0);
    y->k = matrix(l, NAME("attn_k.weight"), h, RF_NEMOCHONK_HEAD_DIM, 1, RF_Q8_0);
    y->v = matrix(l, NAME("attn_v.weight"), h, RF_NEMOCHONK_HEAD_DIM, 1, RF_Q8_0);
    y->o = matrix(l, NAME("attn_output.weight"), heads, h, 1, RF_Q8_0);
    const uint64_t index_q = (uint64_t)RF_NEMOCHONK_INDEXER_HEADS * RF_NEMOCHONK_INDEXER_DIM;
    y->index_q = matrix(l, NAME("indexer.attn_q_b.weight"), h, index_q, 1, RF_Q8_0);
    y->index_k = matrix(l, NAME("indexer.attn_k.weight"), h, RF_NEMOCHONK_INDEXER_DIM, 1, RF_Q8_0);
    y->index_proj =
        matrix(l, NAME("indexer.proj.weight"), h, RF_NEMOCHONK_INDEXER_HEADS, 1, RF_Q8_0);
    y->index_q_norm = rf_loader_vector(l, NAME("indexer.q_norm.weight"), h, 1, false);
    y->index_q_bias = rf_loader_vector(l, NAME("indexer.q_norm.bias"), h, 1, false);
    y->index_k_norm =
        rf_loader_vector(l, NAME("indexer.k_norm.weight"), RF_NEMOCHONK_INDEXER_DIM, 1, false);
    y->index_k_bias =
        rf_loader_vector(l, NAME("indexer.k_norm.bias"), RF_NEMOCHONK_INDEXER_DIM, 1, false);
}

static void load_ffn(struct rf_loader *l, uint32_t i, struct rf_nemochonk_layer *y)
{
    char name[96];
    const uint64_t h = RF_NEMOCHONK_HIDDEN;
    y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), h, 1, false);
    load_hc(l, i, "ffn", &y->hc_ffn);
    if (y->ffn == RF_NEMOCHONK_FFN_DENSE) {
        y->up = matrix(l, NAME("ffn_up.weight"), h, RF_NEMOCHONK_DENSE_FF, 1, RF_Q8_0);
        y->down = matrix(l, NAME("ffn_down.weight"), RF_NEMOCHONK_DENSE_FF, h, 1, RF_Q8_0);
        return;
    }
    const uint64_t ff = RF_NEMOCHONK_EXPERT_FF;
    const uint64_t latent = RF_NEMOCHONK_LATENT;
    y->up = matrix(l, NAME("ffn_up_shexp.weight"), h, ff, 1, RF_Q8_0);
    y->down = matrix(l, NAME("ffn_down_shexp.weight"), ff, h, 1, RF_Q8_0);
    y->hc_moe_read =
        rf_loader_vector(l, NAME("hc_moe_read.weight"), RF_NEMOCHONK_STREAMS, 1, false);
    y->pre_exp_norm = rf_loader_vector(l, NAME("ffn_pre_exp_norm.weight"), h, 1, false);
    y->router = matrix(l, NAME("ffn_gate_inp.weight"), h, RF_NEMOCHONK_EXPERTS, 1, RF_F32);
    y->router_bias = rf_loader_vector(l, NAME("exp_probs_b.bias"), RF_NEMOCHONK_EXPERTS, 1, false);
    y->latent_down = matrix(l, NAME("ffn_latent_down.weight"), h, latent, 1, RF_Q8_0);
    y->latent_up = matrix(l, NAME("ffn_latent_up.weight"), latent, h, 1, RF_Q8_0);
    y->routed_norm = rf_loader_vector(l, NAME("ffn_routed_norm.weight"), latent, 1, false);
    y->up_exps = matrix(l, NAME("ffn_up_exps.weight"), latent, ff, RF_NEMOCHONK_EXPERTS, RF_MXFP4);
    y->down_exps =
        matrix(l, NAME("ffn_down_exps.weight"), ff, latent, RF_NEMOCHONK_EXPERTS, RF_MXFP4);
}

#undef NAME

static void load_tensors(struct rf_loader *l, struct rf_nemochonk_model *m)
{
    const uint64_t embd_ne[2] = {RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    if (embd != nullptr && embd->type != RF_Q8_0) {
        rf_loader_fail(l, "token_embd.weight is not q8_0");
    }
    if (!l->ok || embd == nullptr) {
        return;
    }
    l->host[0] = embd;
    m->token_embd = embd->data;
    m->hc_head_read = rf_loader_vector(l, "hc_head_read.weight", RF_NEMOCHONK_STREAMS, 1, false);
    m->output_norm = rf_loader_vector(l, "output_norm.weight", RF_NEMOCHONK_HIDDEN, 1, false);
    m->output = matrix(l, "output.weight", RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_VOCAB, 1, RF_Q8_0);
    for (uint32_t i = 0; i < RF_NEMOCHONK_LAYERS && l->ok; i++) {
        struct rf_nemochonk_layer *y = &m->layers[i];
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%u.attn_norm.weight", i);
        y->attn_norm = rf_loader_vector(l, name, RF_NEMOCHONK_HIDDEN, 1, false);
        load_hc(l, i, "attn", &y->hc_attn);
        if (y->attention) {
            load_attention(l, i, y);
        } else {
            load_gdp(l, i, y);
        }
        if (y->ffn != RF_NEMOCHONK_FFN_NONE) {
            load_ffn(l, i, y);
        }
    }
    if (l->ok && rf_gguf_find_tensor(l->g, "blk.40.attn_norm.weight") != nullptr) {
        rf_loader_fail(l, "the file has an MTP block, which rifosh does not run yet");
    }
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
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    rf_gguf_free(&model->gguf);
    free(model);
}

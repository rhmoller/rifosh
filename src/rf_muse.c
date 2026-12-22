#include "rf_muse.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_muse_dflash.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool multiplies(enum rf_qtype type)
{
    return type == RF_NVFP4 || type == RF_Q4_K || type == RF_Q6_K || type == RF_Q8_0 ||
           type == RF_BF16;
}

static float read_optional_scale(struct rf_loader *l, const char *weight_name)
{
    char scale_name[128];
    const size_t len = strlen(weight_name);
    if (len < 7 || strcmp(weight_name + len - 7, ".weight") != 0 ||
        len - 7 + 6 >= sizeof scale_name) {
        return 1.0f;
    }
    memcpy(scale_name, weight_name, len - 7);
    memcpy(scale_name + len - 7, ".scale", 7);
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, scale_name);
    if (t == nullptr) {
        return 1.0f;
    }
    if (t->type != RF_F32 || t->size < sizeof(float)) {
        rf_loader_fail(l, "%s: expected F32 scalar", scale_name);
        return 1.0f;
    }
    float s = 1.0f;
    memcpy(&s, t->data, sizeof s);
    if (!isfinite(s) || s <= 0.0f) {
        rf_loader_fail(l, "%s: invalid scale %g", scale_name, (double)s);
        return 1.0f;
    }
    return s;
}

static struct rf_muse_weight matrix(struct rf_loader *l, const char *name, uint64_t k,
                                    uint64_t rows)
{
    struct rf_muse_weight out = {
        .w = rf_loader_matrix(l, name, k, rows, 1, multiplies),
        .scale = read_optional_scale(l, name),
    };
    return out;
}

static struct rf_muse_weight layer_matrix(struct rf_loader *l, uint32_t il, const char *part,
                                          uint64_t k, uint64_t rows)
{
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%u.%s", il, part);
    return matrix(l, name, k, rows);
}

static const float *layer_vector(struct rf_loader *l, uint32_t il, const char *part, uint64_t ne0)
{
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%u.%s", il, part);
    return rf_loader_vector(l, name, ne0, 1, false);
}

static float optional_float_kv(const struct rf_gguf *g, const char *key, float fallback)
{
    double v = 0.0;
    return rf_gguf_get_float(g, key, &v) ? (float)v : fallback;
}

static void check_metadata(struct rf_loader *l, struct rf_muse_model *m)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"block_count", RF_MUSE_LAYERS},
        {"embedding_length", RF_MUSE_HIDDEN},
        {"feed_forward_length", RF_MUSE_FF},
        {"attention.head_count", RF_MUSE_HEADS},
        {"attention.head_count_kv", RF_MUSE_KV_HEADS},
        {"attention.key_length", RF_MUSE_HEAD_DIM},
        {"attention.value_length", RF_MUSE_HEAD_DIM},
        {"attention.sliding_window", RF_MUSE_SWA_WINDOW},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }

    uint64_t pattern[RF_MUSE_LAYERS] = {0};
    rf_loader_uint_array(l, "attention.sliding_window_pattern", RF_MUSE_LAYERS, pattern);
    if (!l->ok) {
        return;
    }
    uint32_t swa_i = 0;
    uint32_t glob_i = 0;
    for (uint32_t il = 0; il < RF_MUSE_LAYERS; il++) {
        const bool want_swa = (il % RF_MUSE_SWA_EVERY) != (RF_MUSE_SWA_EVERY - 1);
        if ((pattern[il] != 0) != want_swa) {
            rf_loader_fail(l, "sliding_window_pattern[%u]: expected %s", il,
                           want_swa ? "true" : "false");
            return;
        }
        m->layers[il].is_swa = want_swa;
        m->layers[il].kv_idx = want_swa ? swa_i++ : glob_i++;
    }

    m->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    m->post_norm_eps = 1e-8f;
    m->rope_base = rf_loader_float(l, "rope.freq_base");
    m->swa_window = RF_MUSE_SWA_WINDOW;
    m->logit_scale = optional_float_kv(l->g, "muse-glimmer.logit_scale", 1.0f);
    m->final_logit_softcap = optional_float_kv(l->g, "muse-glimmer.final_logit_softcapping", 0.0f);
}

static void bind_tensors(struct rf_loader *l, struct rf_muse_model *m)
{
    const uint64_t embd_ne[2] = {RF_MUSE_HIDDEN, RF_MUSE_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    if (embd != nullptr) {
        if (!rf_qtype_supported(embd->type)) {
            rf_loader_fail(l, "token_embd.weight: unsupported type %s", rf_qtype_name(embd->type));
        }
        l->host[0] = embd;
        m->token_embd = embd->data;
        m->token_embd_type = embd->type;
    }

    m->output_norm = rf_loader_vector(l, "output_norm.weight", RF_MUSE_HIDDEN, 1, false);
    m->output = matrix(l, "output.weight", RF_MUSE_HIDDEN, RF_MUSE_VOCAB);

    for (uint32_t il = 0; il < RF_MUSE_LAYERS && l->ok; il++) {
        struct rf_muse_layer *ly = &m->layers[il];
        ly->attn_norm = layer_vector(l, il, "attn_norm.weight", RF_MUSE_HIDDEN);
        ly->attn_q_norm = layer_vector(l, il, "attn_q_norm.weight", RF_MUSE_HEAD_DIM);
        ly->attn_k_norm = layer_vector(l, il, "attn_k_norm.weight", RF_MUSE_HEAD_DIM);
        ly->attn_post_norm = layer_vector(l, il, "post_attention_norm.weight", RF_MUSE_HIDDEN);
        ly->ffn_norm = layer_vector(l, il, "ffn_norm.weight", RF_MUSE_HIDDEN);
        ly->ffn_post_norm = layer_vector(l, il, "post_ffw_norm.weight", RF_MUSE_HIDDEN);

        ly->wq = layer_matrix(l, il, "attn_q.weight", RF_MUSE_HIDDEN, RF_MUSE_Q);
        ly->wk = layer_matrix(l, il, "attn_k.weight", RF_MUSE_HIDDEN, RF_MUSE_KV);
        ly->wv = layer_matrix(l, il, "attn_v.weight", RF_MUSE_HIDDEN, RF_MUSE_KV);
        ly->wgate = layer_matrix(l, il, "attn_gate.weight", RF_MUSE_HIDDEN, RF_MUSE_Q);
        ly->wo = layer_matrix(l, il, "attn_output.weight", RF_MUSE_Q, RF_MUSE_HIDDEN);
        ly->ffn_gate = layer_matrix(l, il, "ffn_gate.weight", RF_MUSE_HIDDEN, RF_MUSE_FF);
        ly->ffn_up = layer_matrix(l, il, "ffn_up.weight", RF_MUSE_HIDDEN, RF_MUSE_FF);
        ly->ffn_down = layer_matrix(l, il, "ffn_down.weight", RF_MUSE_FF, RF_MUSE_HIDDEN);
    }
}

bool rf_muse_load(const char *path, struct rf_muse_model **out, char *error, size_t error_size)
{
    *out = nullptr;
    if (!rf_gpu_available()) {
        (void)snprintf(error, error_size, "no GPU");
        return false;
    }
    struct rf_muse_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    struct rf_loader l = {
        .g = &m->gguf,
        .arch = "muse-glimmer",
        .error = error,
        .error_size = error_size,
        .ok = true,
    };
    check_metadata(&l, m);
    if (l.ok) {
        bind_tensors(&l, m);
    }
    if (!l.ok || !rf_loader_copy(&l, &m->device_size)) {
        m->device = l.device;
        rf_muse_free(m);
        return false;
    }
    m->device = l.device;
    bind_tensors(&l, m);
    if (!l.ok) {
        rf_muse_free(m);
        return false;
    }
    *out = m;
    return true;
}

bool rf_muse_load_dflash(struct rf_muse_model *m, const char *path, char *error, size_t error_size)
{
    if (m == nullptr || m->dflash != nullptr) {
        (void)snprintf(error, error_size, "a drafter is already loaded");
        return false;
    }
    return rf_muse_dflash_load(path, &m->dflash, error, error_size);
}

void rf_muse_free(struct rf_muse_model *m)
{
    if (m == nullptr) {
        return;
    }
    rf_muse_dflash_free(m->dflash);
    if (m->device != nullptr) {
        (void)hipFree(m->device);
    }
    rf_gguf_free(&m->gguf);
    free(m);
}

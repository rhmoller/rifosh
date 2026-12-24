#include "rf_muse.h"

#include "rf_exl3.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_json.h"
#include "rf_loader.h"
#include "rf_muse_dflash.h"
#include "rf_quant.h"
#include "rf_safetensors.h"

#include <hip/hip_runtime_api.h>

#include <limits.h>
#include <math.h>
#include <stdarg.h>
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

/* --------------------------------------------------------- HuggingFace EXL3 loader */

static size_t align256(size_t n)
{
    return (n + 255U) & ~(size_t)255U;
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

static const float *exl3_norm(struct exl3_loader *el, const char *name, uint32_t n, float bias)
{
    if (!el->ok) {
        return nullptr;
    }
    const struct rf_st_tensor *t = rf_st_find(el->st, name);
    if (t == nullptr) {
        exl3_fail(el, "%s: missing tensor", name);
        return nullptr;
    }
    if (t->ndim != 1U || t->shape[0] != n || (t->dtype != RF_ST_BF16 && t->dtype != RF_ST_F32)) {
        exl3_fail(el, "%s: expected BF16/F32[%u]", name, n);
        return nullptr;
    }
    const size_t bytes = (size_t)n * sizeof(float);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    float *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    if (t->dtype == RF_ST_BF16) {
        for (uint32_t i = 0; i < n; i++) {
            uint16_t b = 0;
            memcpy(&b, t->data + (size_t)i * 2U, sizeof b);
            const uint32_t u = (uint32_t)b << 16;
            float v = 0.0f;
            memcpy(&v, &u, sizeof v);
            tmp[i] = v + bias;
        }
    } else {
        for (uint32_t i = 0; i < n; i++) {
            float v = 0.0f;
            memcpy(&v, t->data + (size_t)i * 4U, sizeof v);
            tmp[i] = v + bias;
        }
    }
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

static const float *exl3_const_vec(struct exl3_loader *el, uint32_t n, float val)
{
    if (!el->ok) {
        return nullptr;
    }
    const size_t bytes = (size_t)n * sizeof(float);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    float *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    for (uint32_t i = 0; i < n; i++) {
        tmp[i] = val;
    }
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

static struct rf_muse_weight exl3_matrix(struct exl3_loader *el, const char *prefix, uint32_t k,
                                         uint32_t rows)
{
    struct rf_muse_weight out = {.scale = 1.0f};
    if (!el->ok) {
        return out;
    }
    char name[160];
    (void)snprintf(name, sizeof name, "%s.trellis", prefix);
    const struct rf_st_tensor *tr = rf_st_find(el->st, name);
    (void)snprintf(name, sizeof name, "%s.suh", prefix);
    const struct rf_st_tensor *suh = rf_st_find(el->st, name);
    (void)snprintf(name, sizeof name, "%s.svh", prefix);
    const struct rf_st_tensor *svh = rf_st_find(el->st, name);
    if (tr == nullptr || suh == nullptr || svh == nullptr) {
        exl3_fail(el, "%s: missing EXL3 trellis/suh/svh", prefix);
        return out;
    }
    (void)snprintf(name, sizeof name, "%s.mul1", prefix);
    const bool is_mul1 = rf_st_find(el->st, name) != nullptr;
    (void)snprintf(name, sizeof name, "%s.mcg", prefix);
    const bool is_mcg = rf_st_find(el->st, name) != nullptr;
    if (is_mul1 && is_mcg) {
        exl3_fail(el, "%s: both mul1 and mcg markers set", prefix);
        return out;
    }
    const enum rf_exl3_cb cb = is_mul1 ? RF_EXL3_MUL1 : (is_mcg ? RF_EXL3_MCG : RF_EXL3_3INST);

    const uint32_t n_pad = (rows + 127U) & ~127U;
    if (tr->dtype != RF_ST_I16 || tr->ndim != 3U || tr->shape[0] != k / 16U ||
        tr->shape[1] != n_pad / 16U) {
        exl3_fail(el, "%s.trellis: unexpected dtype/shape", prefix);
        return out;
    }
    uint8_t bits = 0;
    bool half_bit = false;
    if (!rf_exl3_rate_from_tile_u16(tr->shape[2], cb, &bits, &half_bit)) {
        exl3_fail(el, "%s.trellis: unsupported tile width %llu", prefix,
                  (unsigned long long)tr->shape[2]);
        return out;
    }
    if (suh->dtype != RF_ST_F16 || suh->ndim != 1U || suh->shape[0] != k ||
        svh->dtype != RF_ST_F16 || svh->ndim != 1U || svh->shape[0] != n_pad) {
        exl3_fail(el, "%s: unexpected suh/svh dtype/shape", prefix);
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

    out.w = (struct rf_weight){.data = nullptr, .type = RF_F16, .rows = rows, .k = k};
    out.is_exl3 = true;
    out.exl3 = (struct rf_exl3_weight){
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

static bool json_expect_uint(const struct rf_json *obj, const char *key, uint64_t want,
                             char *error, size_t error_size)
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

static bool parse_muse_config(const char *dir, struct rf_muse_model *m, float *qk_scale_out,
                              char *error, size_t error_size)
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
        rf_json_free(&doc);
        (void)snprintf(error, error_size, "config.json: missing text_config");
        return false;
    }
    const bool ok = json_expect_uint(tc, "num_hidden_layers", RF_MUSE_LAYERS, error, error_size) &&
                    json_expect_uint(tc, "hidden_size", RF_MUSE_HIDDEN, error, error_size) &&
                    json_expect_uint(tc, "intermediate_size", RF_MUSE_FF, error, error_size) &&
                    json_expect_uint(tc, "num_attention_heads", RF_MUSE_HEADS, error, error_size) &&
                    json_expect_uint(tc, "num_key_value_heads", RF_MUSE_KV_HEADS, error,
                                     error_size) &&
                    json_expect_uint(tc, "head_dim", RF_MUSE_HEAD_DIM, error, error_size) &&
                    json_expect_uint(tc, "sliding_window", RF_MUSE_SWA_WINDOW, error, error_size) &&
                    json_expect_uint(tc, "vocab_size", RF_MUSE_VOCAB, error, error_size);
    if (!ok) {
        rf_json_free(&doc);
        return false;
    }

    const struct rf_json *lt = rf_json_get(tc, "layer_types");
    if (lt == nullptr || lt->type != RF_JSON_ARRAY || lt->count != RF_MUSE_LAYERS) {
        rf_json_free(&doc);
        (void)snprintf(error, error_size, "config.json: bad layer_types");
        return false;
    }
    uint32_t swa_i = 0;
    uint32_t glob_i = 0;
    uint32_t il = 0;
    for (const struct rf_json *it = lt->first; it != nullptr; it = it->next, il++) {
        const struct rf_json *s = rf_json_string(it);
        const bool is_swa = s != nullptr && strcmp(s->text, "sliding_attention") == 0;
        const bool want_swa = (il % RF_MUSE_SWA_EVERY) != (RF_MUSE_SWA_EVERY - 1);
        if (is_swa != want_swa) {
            rf_json_free(&doc);
            (void)snprintf(error, error_size, "config.json: unexpected layer_types[%u]", il);
            return false;
        }
        m->layers[il].is_swa = is_swa;
        m->layers[il].kv_idx = is_swa ? swa_i++ : glob_i++;
    }

    m->rms_eps = json_float(tc, "rms_norm_eps", 1e-5f);
    m->post_norm_eps = json_float(tc, "post_norm_eps", 1e-8f);
    m->logit_scale = json_float(tc, "output_multiplier", 1.0f);
    m->final_logit_softcap = json_float(tc, "final_logit_softcapping", 0.0f);
    m->swa_window = RF_MUSE_SWA_WINDOW;
    *qk_scale_out = json_float(tc, "qk_scale_factor", 1.0f);

    const struct rf_json *rp = rf_json_get(tc, "rope_parameters");
    m->rope_base = rp != nullptr ? json_float(rp, "rope_theta", 500000.0f) : 500000.0f;

    const struct rf_json *eos = rf_json_get(tc, "eos_token_id");
    m->eos_token_id =
        (eos != nullptr && eos->type == RF_JSON_NUMBER && eos->integer) ? (int32_t)eos->number : -1;

    rf_json_free(&doc);
    return true;
}

static void bind_exl3_tensors(struct exl3_loader *el, struct rf_muse_model *m, float qk_scale)
{
    const struct rf_st_tensor *embd =
        rf_st_find(el->st, "model.language_model.embed_tokens.weight");
    if (embd == nullptr || embd->dtype != RF_ST_BF16 || embd->ndim != 2U ||
        embd->shape[0] != RF_MUSE_VOCAB || embd->shape[1] != RF_MUSE_HIDDEN) {
        exl3_fail(el, "embed_tokens.weight: expected BF16[%u, %u]", RF_MUSE_VOCAB, RF_MUSE_HIDDEN);
        return;
    }
    m->token_embd = embd->data;
    m->token_embd_type = RF_BF16;

    const float *q_norm = exl3_const_vec(el, RF_MUSE_HEAD_DIM, qk_scale);
    const float *k_norm = exl3_const_vec(el, RF_MUSE_HEAD_DIM, 1.0f);
    /* Final norm in Muse Glimmer HF checkpoint has NO +1.0 constant bias (muse_glimmer.py). */
    m->output_norm = exl3_norm(el, "model.language_model.norm.weight", RF_MUSE_HIDDEN, 0.0f);
    m->output = exl3_matrix(el, "lm_head", RF_MUSE_HIDDEN, RF_MUSE_VOCAB);

    char name[160];
    for (uint32_t il = 0; il < RF_MUSE_LAYERS && el->ok; il++) {
        struct rf_muse_layer *ly = &m->layers[il];
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.input_layernorm.weight",
                       il);
        ly->attn_norm = exl3_norm(el, name, RF_MUSE_HIDDEN, 1.0f);
        ly->attn_q_norm = q_norm;
        ly->attn_k_norm = k_norm;
        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.post_attention_layernorm.weight", il);
        ly->attn_post_norm = exl3_norm(el, name, RF_MUSE_HIDDEN, 1.0f);
        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.pre_feedforward_layernorm.weight", il);
        ly->ffn_norm = exl3_norm(el, name, RF_MUSE_HIDDEN, 1.0f);
        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.post_feedforward_layernorm.weight", il);
        ly->ffn_post_norm = exl3_norm(el, name, RF_MUSE_HIDDEN, 1.0f);

        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.q_proj", il);
        ly->wq = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_Q);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.k_proj", il);
        ly->wk = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_KV);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.v_proj", il);
        ly->wv = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_KV);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.gate_proj", il);
        ly->wgate = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_Q);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.o_proj", il);
        ly->wo = exl3_matrix(el, name, RF_MUSE_Q, RF_MUSE_HIDDEN);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.mlp.gate_proj", il);
        ly->ffn_gate = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_FF);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.mlp.up_proj", il);
        ly->ffn_up = exl3_matrix(el, name, RF_MUSE_HIDDEN, RF_MUSE_FF);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.mlp.down_proj", il);
        ly->ffn_down = exl3_matrix(el, name, RF_MUSE_FF, RF_MUSE_HIDDEN);
    }
}

static bool load_exl3(const char *path, struct rf_muse_model *m, char *error, size_t error_size)
{
    float qk_scale = 1.0f;
    if (!parse_muse_config(path, m, &qk_scale, error, error_size) ||
        !rf_st_open(path, &m->st, error, error_size)) {
        return false;
    }
    struct exl3_loader el = {
        .st = &m->st,
        .error = error,
        .error_size = error_size,
        .ok = true,
    };
    bind_exl3_tensors(&el, m, qk_scale);
    if (!el.ok) {
        return false;
    }
    const size_t total = align256(el.offset);
    if (hipMalloc((void **)&m->device, total) != hipSuccess) {
        (void)snprintf(error, error_size, "cannot allocate %.2f GiB on GPU",
                       (double)total / (1024.0 * 1024.0 * 1024.0));
        return false;
    }
    m->device_size = total;
    constexpr size_t stage_bytes = 16ULL * 1024U * 1024U;
    if (hipHostMalloc((void **)&el.stage, stage_bytes, hipHostMallocDefault) != hipSuccess) {
        (void)snprintf(error, error_size, "cannot allocate pinned staging buffer");
        return false;
    }
    el.stage_cap = stage_bytes;
    el.device = m->device;
    el.offset = 0;
    bind_exl3_tensors(&el, m, qk_scale);
    (void)hipHostFree(el.stage);
    if (!el.ok) {
        return false;
    }
    m->is_exl3 = true;
    m->neox_rope = true;
    return true;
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
    if (rf_st_is_model_dir(path)) {
        if (!load_exl3(path, m, error, error_size)) {
            rf_muse_free(m);
            return false;
        }
        *out = m;
        return true;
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
    rf_st_free(&m->st);
    rf_gguf_free(&m->gguf);
    free(m);
}

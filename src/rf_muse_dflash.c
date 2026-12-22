#include "rf_muse_dflash.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_muse.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(RF_MUSE_DFLASH_COEF == 1664);

static bool multiplies(enum rf_qtype type)
{
    return type == RF_NVFP4 || type == RF_Q4_K || type == RF_Q6_K || type == RF_Q8_0 ||
           type == RF_BF16;
}

static bool flag_is_set(const struct rf_gguf *g, const char *key)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(g, key);
    return kv != nullptr && kv->type == RF_GGUF_BOOL && kv->value.u == 1;
}

static float optional_float_kv(const struct rf_gguf *g, const char *key, float fallback)
{
    double v = 0.0;
    return rf_gguf_get_float(g, key, &v) ? (float)v : fallback;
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

static void check_keys(struct rf_loader *l, struct rf_muse_dflash *d)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"block_count", RF_MUSE_DFLASH_LAYERS},
        {"embedding_length", RF_MUSE_HIDDEN},
        {"feed_forward_length", RF_MUSE_DFLASH_FF},
        {"attention.head_count", RF_MUSE_DFLASH_HEADS},
        {"attention.head_count_kv", RF_MUSE_DFLASH_KV_HEADS},
        {"attention.key_length", RF_MUSE_DFLASH_HEAD_DIM},
        {"attention.value_length", RF_MUSE_DFLASH_HEAD_DIM},
        {"attention.sliding_window", RF_MUSE_DFLASH_WINDOW},
        {"block_size", RF_MUSE_DFLASH_BLOCK},
        {"conv_kernel_size", RF_MUSE_DFLASH_TAPS},
        {"conv_group_size", RF_MUSE_DFLASH_GROUP},
        {"selector_rank", RF_MUSE_DFLASH_RANK},
        {"selector_top_k", RF_MUSE_DFLASH_TOP_K},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }

    uint64_t rope_dim = 0;
    if (rf_gguf_get_uint(l->g, "dflash.rope.dimension_count", &rope_dim) &&
        rope_dim != RF_MUSE_DFLASH_HEAD_DIM) {
        rf_loader_fail(l, "dflash.rope.dimension_count: expected %u",
                       (unsigned)RF_MUSE_DFLASH_HEAD_DIM);
    }

    d->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    d->rope_base = rf_loader_float(l, "rope.freq_base");
    d->logit_scale = optional_float_kv(l->g, "dflash.logit_scale", 0.0f);
    d->final_logit_softcap = optional_float_kv(l->g, "dflash.final_logit_softcapping", 0.0f);
    d->softcap_post = flag_is_set(l->g, "dflash.selector_softcap_after_correction");

    if (l->ok && flag_is_set(l->g, "dflash.attention.causal")) {
        rf_loader_fail(l, "Muse Glimmer DFlash-2 expects non-causal block attention");
    }

    uint64_t windowed[RF_MUSE_DFLASH_LAYERS] = {0};
    uint64_t targets[RF_MUSE_DFLASH_TARGETS] = {0};
    rf_loader_uint_array(l, "attention.sliding_window_pattern", RF_MUSE_DFLASH_LAYERS, windowed);
    rf_loader_uint_array(l, "target_layers", RF_MUSE_DFLASH_TARGETS, targets);
    for (size_t i = 0; i < RF_MUSE_DFLASH_LAYERS && l->ok; i++) {
        if (windowed[i] != 1) {
            rf_loader_fail(l, "dflash layer %zu has no sliding window", i);
        }
    }
    for (size_t i = 0; i < RF_MUSE_DFLASH_TARGETS && l->ok; i++) {
        if (targets[i] >= RF_MUSE_LAYERS || (i > 0 && targets[i] <= targets[i - 1])) {
            rf_loader_fail(l, "dflash target_layers must be valid Muse layers, ascending");
        }
        d->targets[i] = (uint32_t)targets[i];
    }

    uint64_t mask = 0;
    if (l->ok &&
        (!rf_gguf_get_uint(l->g, "tokenizer.ggml.mask_token_id", &mask) || mask >= RF_MUSE_VOCAB)) {
        rf_loader_fail(l, "dflash missing valid tokenizer.ggml.mask_token_id");
    }
    d->mask_token = (int32_t)mask;
}

static const uint8_t *table(struct rf_loader *l, struct rf_muse_dflash *d, const char *name,
                            size_t slot)
{
    const uint64_t ne[2] = {RF_MUSE_DFLASH_RANK, RF_MUSE_VOCAB};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, 2, ne, false);
    if (t == nullptr) {
        return nullptr;
    }
    if (!rf_qtype_supported(t->type) || rf_qtype_row_bytes(t->type, RF_MUSE_DFLASH_RANK) == 0 ||
        (slot > 0 && t->type != d->sel_type)) {
        rf_loader_fail(l, "tensor %s has unsupported type %s", name, rf_qtype_name(t->type));
        return nullptr;
    }
    d->sel_type = t->type;
    l->host[slot] = t;
    return t->data;
}

static const float *bases(struct rf_loader *l, const char *name)
{
    const uint64_t ne[3] = {RF_MUSE_HIDDEN, RF_MUSE_DFLASH_TAPS, 2};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, 3, ne, false);
    if (t != nullptr && t->type != RF_F32) {
        rf_loader_fail(l, "tensor %s is %s, not f32", name, rf_qtype_name(t->type));
        return nullptr;
    }
    return rf_loader_device(l, t);
}

static void load_layer(struct rf_loader *l, uint32_t i, struct rf_muse_dflash_layer *y)
{
    enum {
        H = RF_MUSE_HIDDEN,
        DIM = RF_MUSE_DFLASH_HEAD_DIM,
        Q = RF_MUSE_DFLASH_Q,
        KV = RF_MUSE_DFLASH_KV,
        FF = RF_MUSE_DFLASH_FF,
        COEF = RF_MUSE_DFLASH_COEF
    };
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->attn_norm = rf_loader_vector(l, NAME("attn_norm.weight"), H, 1, false);
    y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), H, 1, false);
    y->q_norm = rf_loader_vector(l, NAME("attn_q_norm.weight"), DIM, 1, false);
    y->k_norm = rf_loader_vector(l, NAME("attn_k_norm.weight"), DIM, 1, false);
    y->q = matrix(l, NAME("attn_q.weight"), H, Q);
    y->k = matrix(l, NAME("attn_k.weight"), H, KV);
    y->v = matrix(l, NAME("attn_v.weight"), H, KV);
    y->o = matrix(l, NAME("attn_output.weight"), Q, H);
    y->gate = matrix(l, NAME("ffn_gate.weight"), H, FF);
    y->up = matrix(l, NAME("ffn_up.weight"), H, FF);
    y->down = matrix(l, NAME("ffn_down.weight"), FF, H);
    y->attn_conv = matrix(l, NAME("attn_conv_proj.weight"), H, COEF);
    y->ffn_conv = matrix(l, NAME("ffn_conv_proj.weight"), H, COEF);
    y->attn_conv_base = bases(l, NAME("attn_conv_base"));
    y->ffn_conv_base = bases(l, NAME("ffn_conv_base"));
#undef NAME
}

static void load_tensors(struct rf_loader *l, struct rf_muse_dflash *d)
{
    d->sel_prev = table(l, d, "selector_predecessor.weight", 0);
    d->sel_next = table(l, d, "selector_successor.weight", 1);
    d->fc = matrix(l, "fc.weight", RF_MUSE_DFLASH_FEATURES, RF_MUSE_HIDDEN);
    d->enc_norm = rf_loader_vector(l, "enc.output_norm.weight", RF_MUSE_HIDDEN, 1, false);
    d->out_norm = rf_loader_vector(l, "output_norm.weight", RF_MUSE_HIDDEN, 1, false);
    d->sel_hidden = matrix(l, "selector_hidden.weight", RF_MUSE_HIDDEN, RF_MUSE_DFLASH_RANK);
    for (uint32_t i = 0; i < RF_MUSE_DFLASH_LAYERS && l->ok; i++) {
        load_layer(l, i, &d->layers[i]);
    }
}

void rf_muse_dflash_free(struct rf_muse_dflash *d)
{
    if (d == nullptr) {
        return;
    }
    if (d->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->device));
    }
    rf_gguf_free(&d->gguf);
    free(d);
}

bool rf_muse_dflash_load(const char *path, struct rf_muse_dflash **out, char *error,
                         size_t error_size)
{
    *out = nullptr;
    if (!rf_gpu_available()) {
        (void)snprintf(error, error_size, "no GPU");
        return false;
    }
    struct rf_muse_dflash *d = calloc(1, sizeof *d);
    if (d == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    if (!rf_gguf_open(path, &d->gguf, error, error_size)) {
        free(d);
        return false;
    }
    struct rf_loader l = {
        .g = &d->gguf,
        .arch = "dflash",
        .error = error,
        .error_size = error_size,
        .ok = true,
    };
    check_keys(&l, d);
    if (l.ok) {
        load_tensors(&l, d);
    }
    if (!l.ok || !rf_loader_copy(&l, &d->device_size)) {
        d->device = l.device;
        rf_muse_dflash_free(d);
        return false;
    }
    d->device = l.device;
    load_tensors(&l, d);
    if (!l.ok) {
        rf_muse_dflash_free(d);
        return false;
    }
    *out = d;
    return true;
}

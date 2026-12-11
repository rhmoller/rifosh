#include "rf_qwen4_dflash.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_qwen4_dflash_walk.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static_assert(RF_QWEN4_DFLASH_COEF == 512);

/* ------------------------------------------------------------------- the file */

/* The types the drafter's pass multiplies by (rf_qwen4_forward's products). */
static bool multiplies(enum rf_qtype type)
{
    return type == RF_F32 || type == RF_BF16 || type == RF_Q4_K || type == RF_Q6_K;
}

static bool flag_is_set(const struct rf_gguf *g, const char *key)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(g, key);
    return kv != nullptr && kv->type == RF_GGUF_BOOL && kv->value.u == 1;
}

/* The keys that say what the pass computes: a file with others is another drafter. */
static void check_keys(struct rf_loader *l, struct rf_qwen4_dflash *d)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"block_count", RF_QWEN4_DFLASH_LAYERS},
        {"embedding_length", RF_QWEN4_HIDDEN},
        {"feed_forward_length", RF_QWEN4_DFLASH_FF},
        {"attention.head_count", RF_QWEN4_DFLASH_HEADS},
        {"attention.head_count_kv", RF_QWEN4_DFLASH_KV_HEADS},
        {"attention.key_length", RF_QWEN4_DFLASH_HEAD_DIM},
        {"attention.value_length", RF_QWEN4_DFLASH_HEAD_DIM},
        {"rope.dimension_count", RF_QWEN4_DFLASH_HEAD_DIM},
        {"attention.sliding_window", RF_QWEN4_DFLASH_WINDOW},
        {"block_size", RF_QWEN4_DFLASH_BLOCK},
        {"conv_kernel_size", RF_QWEN4_DFLASH_TAPS},
        {"conv_group_size", RF_QWEN4_DFLASH_GROUP},
        {"selector_rank", RF_QWEN4_DFLASH_RANK},
        {"selector_top_k", RF_QWEN4_DFLASH_TOP_K},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }
    d->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    d->rope_base = rf_loader_float(l, "rope.freq_base");
    uint64_t windowed[RF_QWEN4_DFLASH_LAYERS] = {0};
    uint64_t targets[RF_QWEN4_DFLASH_TARGETS] = {0};
    rf_loader_uint_array(l, "attention.sliding_window_pattern", RF_QWEN4_DFLASH_LAYERS, windowed);
    rf_loader_uint_array(l, "target_layers", RF_QWEN4_DFLASH_TARGETS, targets);
    for (size_t i = 0; i < RF_QWEN4_DFLASH_LAYERS && l->ok; i++) {
        if (windowed[i] != 1) {
            rf_loader_fail(l, "the drafter's layer %zu has no attention window", i);
        }
    }
    for (size_t i = 0; i < RF_QWEN4_DFLASH_TARGETS && l->ok; i++) {
        if (targets[i] >= RF_QWEN4_LAYERS || (i > 0 && targets[i] <= targets[i - 1])) {
            rf_loader_fail(l, "the drafter's target layers are not layers of the model, ascending");
        }
        d->targets[i] = (uint32_t)targets[i];
    }
    struct rf_gguf_string feature = {0};
    if (l->ok && (!rf_gguf_get_string(l->g, "dflash.target_feature", &feature) ||
                  !rf_gguf_string_eq(feature, "hc_mixed"))) {
        rf_loader_fail(l, "the drafter does not read the model's hc_mixed");
    }
    if (l->ok && !flag_is_set(l->g, "dflash.attention.causal")) {
        rf_loader_fail(l, "the drafter's attention is not causal");
    }
    uint64_t mask = 0;
    if (l->ok && (!rf_gguf_get_uint(l->g, "tokenizer.ggml.mask_token_id", &mask) ||
                  mask >= RF_QWEN4_VOCAB)) {
        rf_loader_fail(l, "the drafter names no mask token of the model's");
    }
    d->mask_token = (int32_t)mask;
}

/* A selector table: host, in the mapping, a row of RF_QWEN4_DFLASH_RANK a token. */
static const uint8_t *table(struct rf_loader *l, struct rf_qwen4_dflash *d, const char *name,
                            size_t slot)
{
    const uint64_t ne[2] = {RF_QWEN4_DFLASH_RANK, RF_QWEN4_VOCAB};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, 2, ne, false);
    if (t == nullptr) {
        return nullptr;
    }
    if (!rf_qtype_supported(t->type) || rf_qtype_row_bytes(t->type, RF_QWEN4_DFLASH_RANK) == 0 ||
        (slot > 0 && t->type != d->sel_type)) {
        rf_loader_fail(l, "tensor %s is %s, which rifosh does not read there", name,
                       rf_qtype_name(t->type));
        return nullptr;
    }
    d->sel_type = t->type;
    l->host[slot] = t;
    return t->data;
}

/* A convolution's bases: F32, [side][tap][channel]. */
static const float *bases(struct rf_loader *l, const char *name)
{
    const uint64_t ne[3] = {RF_QWEN4_HIDDEN, RF_QWEN4_DFLASH_TAPS, 2};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, 3, ne, false);
    if (t != nullptr && t->type != RF_F32) {
        rf_loader_fail(l, "tensor %s is %s, not f32", name, rf_qtype_name(t->type));
        return nullptr;
    }
    return rf_loader_device(l, t);
}

static void load_layer(struct rf_loader *l, uint32_t i, struct rf_qwen4_dflash_layer *y)
{
    enum {
        H = RF_QWEN4_HIDDEN,
        DIM = RF_QWEN4_DFLASH_HEAD_DIM,
        KV = RF_QWEN4_DFLASH_KV,
        FF = RF_QWEN4_DFLASH_FF,
        COEF = RF_QWEN4_DFLASH_COEF
    };
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->attn_norm = rf_loader_vector(l, NAME("attn_norm.weight"), H, 1, false);
    y->ffn_norm = rf_loader_vector(l, NAME("ffn_norm.weight"), H, 1, false);
    y->q_norm = rf_loader_vector(l, NAME("attn_q_norm.weight"), DIM, 1, false);
    y->k_norm = rf_loader_vector(l, NAME("attn_k_norm.weight"), DIM, 1, false);
    y->q = rf_loader_matrix(l, NAME("attn_q.weight"), H, RF_QWEN4_DFLASH_Q, 1, multiplies);
    y->k = rf_loader_matrix(l, NAME("attn_k.weight"), H, KV, 1, multiplies);
    y->v = rf_loader_matrix(l, NAME("attn_v.weight"), H, KV, 1, multiplies);
    y->o = rf_loader_matrix(l, NAME("attn_output.weight"), RF_QWEN4_DFLASH_Q, H, 1, multiplies);
    y->gate = rf_loader_matrix(l, NAME("ffn_gate.weight"), H, FF, 1, multiplies);
    y->up = rf_loader_matrix(l, NAME("ffn_up.weight"), H, FF, 1, multiplies);
    y->down = rf_loader_matrix(l, NAME("ffn_down.weight"), FF, H, 1, multiplies);
    y->attn_conv = rf_loader_matrix(l, NAME("attn_conv_proj.weight"), H, COEF, 1, multiplies);
    y->ffn_conv = rf_loader_matrix(l, NAME("ffn_conv_proj.weight"), H, COEF, 1, multiplies);
    y->attn_conv_base = bases(l, NAME("attn_conv_base"));
    y->ffn_conv_base = bases(l, NAME("ffn_conv_base"));
#undef NAME
}

enum {
    OWN_TENSORS = 6,    /* outside the layers */
    LAYER_TENSORS = 15, /* a layer's */
};

static void load_tensors(struct rf_loader *l, struct rf_qwen4_dflash *d)
{
    /* a tensor more is a step of the graph (a norm, a scale) that the pass would leave out */
    if (l->g->tensor_count != OWN_TENSORS + (size_t)LAYER_TENSORS * RF_QWEN4_DFLASH_LAYERS) {
        rf_loader_fail(l, "the drafter's file has tensors rifosh does not know");
        return;
    }
    d->sel_prev = table(l, d, "selector_predecessor.weight", 0);
    d->sel_next = table(l, d, "selector_successor.weight", 1);
    d->fc =
        rf_loader_matrix(l, "fc.weight", RF_QWEN4_DFLASH_FEATURES, RF_QWEN4_HIDDEN, 1, multiplies);
    d->enc_norm = rf_loader_vector(l, "enc.output_norm.weight", RF_QWEN4_HIDDEN, 1, false);
    d->out_norm = rf_loader_vector(l, "output_norm.weight", RF_QWEN4_HIDDEN, 1, false);
    d->sel_hidden = rf_loader_matrix(l, "selector_hidden.weight", RF_QWEN4_HIDDEN,
                                     RF_QWEN4_DFLASH_RANK, 1, multiplies);
    for (uint32_t i = 0; i < RF_QWEN4_DFLASH_LAYERS && l->ok; i++) {
        load_layer(l, i, &d->layers[i]);
    }
}

void rf_qwen4_dflash_free(struct rf_qwen4_model *m)
{
    struct rf_qwen4_dflash *d = m->dflash;
    if (d == nullptr) {
        return;
    }
    if (d->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->device));
    }
    rf_gguf_free(&d->gguf);
    free(d);
    m->dflash = nullptr;
}

bool rf_qwen4_dflash_load(struct rf_qwen4_model *m, const char *path, char *error,
                          size_t error_size)
{
    if (m->dflash != nullptr || m->mtp != nullptr) {
        (void)snprintf(error, error_size, "a drafter is loaded already");
        return false;
    }
    struct rf_qwen4_dflash *d = calloc(1, sizeof *d);
    if (d == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct rf_loader l = {
        .g = &d->gguf, .arch = "dflash", .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &d->gguf, error, error_size)) {
        free(d);
        return false;
    }
    m->dflash = d;
    check_keys(&l, d);
    if (l.ok) {
        load_tensors(&l, d); /* the checking pass, which also names the host tensors */
    }
    if (l.ok && rf_loader_copy(&l, &d->device_size)) {
        load_tensors(&l, d);
    }
    d->device = l.device;
    if (!l.ok) {
        rf_qwen4_dflash_free(m);
        return false;
    }
    return true;
}

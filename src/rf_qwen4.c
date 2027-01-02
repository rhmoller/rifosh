#include "rf_qwen4.h"

#include "rf_exl3.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_json.h"
#include "rf_loader.h"
#include "rf_quant.h"
#include "rf_qwen4_dflash.h"
#include "rf_safetensors.h"
#include "rf_screen.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * The tensors the device copy leaves out (rf_loader.host): in the model's file the ones that
 * stay in the mapping, gathered a few rows a token on the host (token_embd.weight and
 * per_layer_token_embd.weight); in the drafter's, its copies of the model's token_embd.weight
 * and output.weight.
 */

static bool multiplies(enum rf_qtype type)
{
    return type == RF_F32 || type == RF_BF16 || type == RF_Q4_K || type == RF_Q6_K;
}

/* A matrix of one of the types the forward pass multiplies by: F32, BF16, Q4_K, Q6_K. */
static struct rf_weight matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts)
{
    return rf_loader_matrix(l, name, k, rows, experts, multiplies);
}

/* The architecture and the keys the model and its drafter share. */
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
        {"embedding_length", RF_QWEN4_HIDDEN},
        {"attention.head_count", RF_QWEN4_HEADS},
        {"attention.head_count_kv", RF_QWEN4_KV_HEADS},
        {"attention.key_length", RF_QWEN4_HEAD_DIM},
        {"attention.value_length", RF_QWEN4_HEAD_DIM},
        {"rope.dimension_count", RF_QWEN4_ROPE_DIMS},
        {"full_attention_interval", RF_QWEN4_ATTENTION_EVERY},
        {"expert_count", RF_QWEN4_EXPERTS},
        {"expert_used_count", RF_QWEN4_EXPERTS_USED},
        {"expert_feed_forward_length", RF_QWEN4_EXPERT_FF},
        {"expert_shared_feed_forward_length", RF_QWEN4_SHARED_FF},
        {"hyper_connection.count", RF_QWEN4_HC},
        {"hyper_connection.low_rank", RF_QWEN4_HC_RANK},
        {"attention.indexer.head_count", RF_QWEN4_INDEXER_HEADS},
        {"attention.indexer.key_length", RF_QWEN4_INDEXER_DIM},
        {"attention.indexer.top_k", RF_QWEN4_INDEXER_TOP_K},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }
}

static void check_architecture(struct rf_loader *l, struct rf_qwen4_model *m)
{
    check_shared_keys(l);
    if (!l->ok) {
        return;
    }
    static const struct {
        const char *key;
        uint64_t value;
    } fixed[] = {
        {"block_count", RF_QWEN4_LAYERS},
        {"ssm.conv_kernel", RF_QWEN4_SSM_CONV},
        {"ssm.state_size", RF_QWEN4_SSM_DIM},
        {"ssm.group_count", RF_QWEN4_SSM_K_HEADS},
        {"ssm.time_step_rank", RF_QWEN4_SSM_V_HEADS},
        {"ssm.inner_size", RF_QWEN4_SSM_INNER},
        {"ple.ngram_size", RF_QWEN4_PLE_NGRAM},
        {"ple.heads_per_ngram", RF_QWEN4_PLE_HEADS / (RF_QWEN4_PLE_NGRAM - 1)},
        {"ple.conv_kernel", RF_QWEN4_PLE_CONV},
        {"embedding_length_per_layer_input", RF_QWEN4_PLE_DIM},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].value);
    }
    m->rms_eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    m->rope_base = rf_loader_float(l, "rope.freq_base");

    uint64_t recurrent[RF_QWEN4_LAYERS] = {0};
    uint64_t compress[RF_QWEN4_LAYERS] = {0};
    rf_loader_uint_array(l, "attention.recurrent_layers", RF_QWEN4_LAYERS, recurrent);
    rf_loader_uint_array(l, "attention.compress_ratios", RF_QWEN4_LAYERS, compress);
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS && l->ok; i++) {
        const bool attention = i % RF_QWEN4_ATTENTION_EVERY == RF_QWEN4_ATTENTION_EVERY - 1;
        if (recurrent[i] != (attention ? 0U : 1U) ||
            compress[i] != (attention ? RF_QWEN4_COMPRESS : 0U)) {
            rf_loader_fail(l, "layer %u is not laid out as rifosh expects", i);
        }
        m->layers[i].attention = attention;
    }
    /* imrope sections: [t, y, x, 0], covering the first RF_QWEN4_ROPE_DIMS dims */
    uint64_t sections[4] = {0};
    rf_loader_uint_array(l, "rope.dimension_sections", 4, sections);
    if (l->ok && (sections[0] + sections[1] + sections[2] + sections[3] != RF_QWEN4_ROPE_DIMS / 2 ||
                  sections[3] != 0)) {
        rf_loader_fail(l, "rope sections do not cover the rotated dims");
    }
    m->mrope_sections[0] = (uint32_t)sections[0];
    m->mrope_sections[1] = (uint32_t)sections[1];
    m->mrope_sections[2] = (uint32_t)sections[2];

    uint64_t ple_layers[1] = {0};
    rf_loader_uint_array(l, "ple.layers", 1, ple_layers);
    if (l->ok && ple_layers[0] != RF_QWEN4_PLE_LAYER) {
        rf_loader_fail(l, "the PLE is not at layer %d", RF_QWEN4_PLE_LAYER);
    }
    rf_loader_uint_array(l, "ple.layer_multipliers", RF_QWEN4_PLE_NGRAM, m->ple_multipliers);
    rf_loader_uint_array(l, "ple.head_offsets", RF_QWEN4_PLE_HEADS, m->ple_offsets);
    rf_loader_uint_array(l, "ple.head_vocab_sizes", RF_QWEN4_PLE_HEADS, m->ple_vocab);
    const uint64_t eos = rf_loader_uint(l, "ple.eos_token_id");
    if (eos >= RF_QWEN4_VOCAB) {
        rf_loader_fail(l, "key ple.eos_token_id is out of range");
    }
    m->ple_eos = (int32_t)eos;
    m->ple_image_token = m->ple_eos;
    uint64_t img_tok = 0;
    if (rf_gguf_get_uint(l->g, "qwen4exp.ple.image_token_id", &img_tok) && img_tok != 0) {
        if (img_tok >= RF_QWEN4_VOCAB) {
            rf_loader_fail(l, "key ple.image_token_id is out of range");
        } else {
            m->ple_image_token = (int32_t)img_tok;
        }
    }
}

static void load_hc(struct rf_loader *l, const char *prefix, bool inject, struct rf_qwen4_hc *hc)
{
    char name[96];
    (void)snprintf(name, sizeof name, "%s_norm.weight", prefix);
    hc->norm = rf_loader_vector(l, name, RF_QWEN4_HC_WIDTH, 1, false);
    (void)snprintf(name, sizeof name, inject ? "%s_down_inject.weight" : "%s_down.weight", prefix);
    hc->down = matrix(l, name, RF_QWEN4_HC_WIDTH, RF_QWEN4_HC_RANK + (inject ? RF_QWEN4_HC : 0), 1);
    (void)snprintf(name, sizeof name, "%s_up.weight", prefix);
    hc->up = matrix(l, name, RF_QWEN4_HC_RANK, RF_QWEN4_HC_WIDTH, 1);
}

static void load_deltanet(struct rf_loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->qkv_gate = matrix(l, NAME("attn_qkv_gate.weight"), RF_QWEN4_HIDDEN,
                         RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER, 1);
    y->beta_alpha = matrix(l, NAME("ssm_beta_alpha.weight"), RF_QWEN4_HIDDEN,
                           (uint64_t)2 * RF_QWEN4_SSM_V_HEADS, 1);
    y->ssm_a = rf_loader_vector(l, NAME("ssm_a"), RF_QWEN4_SSM_V_HEADS, 1, false);
    y->ssm_dt = rf_loader_vector(l, NAME("ssm_dt.bias"), RF_QWEN4_SSM_V_HEADS, 1, false);
    y->ssm_conv =
        rf_loader_vector(l, NAME("ssm_conv1d.weight"), RF_QWEN4_SSM_CONV, RF_QWEN4_SSM_QKV, false);
    y->ssm_norm = rf_loader_vector(l, NAME("ssm_norm.weight"), RF_QWEN4_SSM_DIM, 1, false);
    y->ssm_out = matrix(l, NAME("ssm_out.weight"), RF_QWEN4_SSM_INNER, RF_QWEN4_HIDDEN, 1);
#undef NAME
}

static void load_attention(struct rf_loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    const uint64_t kv = (uint64_t)RF_QWEN4_KV_HEADS * RF_QWEN4_HEAD_DIM;
    y->q = matrix(l, NAME("attn_q.weight"), RF_QWEN4_HIDDEN,
                  (uint64_t)2 * RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM, 1);
    y->k = matrix(l, NAME("attn_k.weight"), RF_QWEN4_HIDDEN, kv, 1);
    y->v = matrix(l, NAME("attn_v.weight"), RF_QWEN4_HIDDEN, kv, 1);
    y->o = matrix(l, NAME("attn_output.weight"), (uint64_t)RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM,
                  RF_QWEN4_HIDDEN, 1);
    y->q_norm = rf_loader_vector(l, NAME("attn_q_norm.weight"), RF_QWEN4_HEAD_DIM, 1, false);
    y->k_norm = rf_loader_vector(l, NAME("attn_k_norm.weight"), RF_QWEN4_HEAD_DIM, 1, false);
    y->index_q = matrix(l, NAME("indexer.q_proj.weight"), RF_QWEN4_HIDDEN,
                        (uint64_t)RF_QWEN4_INDEXER_HEADS * RF_QWEN4_INDEXER_DIM, 1);
    y->index_k = matrix(l, NAME("indexer.k_proj.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_INDEXER_DIM, 1);
    y->index_q_norm =
        rf_loader_vector(l, NAME("indexer.q_norm.weight"), RF_QWEN4_INDEXER_DIM, 1, false);
    y->index_k_norm =
        rf_loader_vector(l, NAME("indexer.k_norm.weight"), RF_QWEN4_INDEXER_DIM, 1, false);
#undef NAME
}

static void load_ffn(struct rf_loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->router = matrix(l, NAME("ffn_gate_inp.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_EXPERTS, 1);
    if (l->ok && y->router.type != RF_F32) {
        rf_loader_fail(l, "%s is not f32", name);
    }
    y->gate_exps = matrix(l, NAME("ffn_gate_exps.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_EXPERT_FF,
                          RF_QWEN4_EXPERTS);
    y->up_exps = matrix(l, NAME("ffn_up_exps.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_EXPERT_FF,
                        RF_QWEN4_EXPERTS);
    y->down_exps = matrix(l, NAME("ffn_down_exps.weight"), RF_QWEN4_EXPERT_FF, RF_QWEN4_HIDDEN,
                          RF_QWEN4_EXPERTS);
    y->shared_gate =
        matrix(l, NAME("ffn_gate_shexp.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_SHARED_FF, 1);
    y->shared_up = matrix(l, NAME("ffn_up_shexp.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_SHARED_FF, 1);
    y->shared_down =
        matrix(l, NAME("ffn_down_shexp.weight"), RF_QWEN4_SHARED_FF, RF_QWEN4_HIDDEN, 1);
    y->shared_router =
        rf_loader_vector(l, NAME("ffn_gate_inp_shexp.weight"), RF_QWEN4_HIDDEN, 1, false);
    if (l->ok && (y->gate_exps.type == RF_F32 || y->gate_exps.type == RF_BF16 ||
                  y->up_exps.type != y->gate_exps.type || y->down_exps.type == RF_F32 ||
                  y->down_exps.type == RF_BF16)) {
        rf_loader_fail(
            l, "layer %u's experts are not quantized as rifosh expects (Qwen4 GGUF expects Q4_K_M)",
            i);
    }
#undef NAME
}

static void load_ple(struct rf_loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->ple_key = matrix(l, NAME("ple_key.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_HC_WIDTH, 1);
    y->ple_value = matrix(l, NAME("ple_value.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_HIDDEN, 1);
    y->ple_norm_key = rf_loader_vector(l, NAME("ple_norm_key.weight"), RF_QWEN4_HC_WIDTH, 1, false);
    y->ple_norm_query =
        rf_loader_vector(l, NAME("ple_norm_query.weight"), RF_QWEN4_HC_WIDTH, 1, false);
    y->ple_norm_conv =
        rf_loader_vector(l, NAME("ple_norm_conv.weight"), RF_QWEN4_HC_WIDTH, 1, false);
    /* [4, 8192], or [4, 1, 8192] as the converter may write it */
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, NAME("ple_conv1d.weight"));
    if (t == nullptr || t->type != RF_BF16 || t->ne[0] != RF_QWEN4_PLE_CONV ||
        t->ne[1] * t->ne[2] * t->ne[3] != RF_QWEN4_HC_WIDTH ||
        (t->ne[1] != 1 && t->ne[1] != RF_QWEN4_HC_WIDTH)) {
        rf_loader_fail(l, "tensor %s is missing or not bf16 [4, 8192]", name);
        return;
    }
    y->ple_conv = rf_loader_device(l, t);
#undef NAME
}

static void load_tensors(struct rf_loader *l, struct rf_qwen4_model *m)
{
    const uint64_t embd_ne[2] = {RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    if (embd != nullptr && embd->type != RF_Q4_K) {
        rf_loader_fail(l,
                       "token_embd.weight is %s, not q4_K (Qwen4 GGUF expects Q4_K_M; EXL3 uses a "
                       "safetensors directory)",
                       rf_qtype_name(embd->type));
    }
    const struct rf_gguf_tensor *ple = rf_gguf_find_tensor(l->g, "per_layer_token_embd.weight");
    if (ple == nullptr || ple->ndim != 2 || ple->ne[0] != RF_QWEN4_PLE_DIM ||
        ple->type != RF_Q5_0) {
        rf_loader_fail(l, "per_layer_token_embd.weight is missing or not q5_0 rows of %d",
                       RF_QWEN4_PLE_DIM);
    }
    if (!l->ok || embd == nullptr || ple == nullptr) {
        return;
    }
    l->host[0] = embd;
    l->host[1] = ple;
    m->token_embd = embd->data;
    m->ple_table = ple->data;
    m->ple_rows = ple->ne[1];
    if (m->ple_rows > UINT32_MAX) { /* rf_qwen4_ple_rows gives rows as uint32_t */
        rf_loader_fail(l, "per_layer_token_embd.weight has more rows than rifosh addresses");
    }
    for (uint32_t h = 0; h < RF_QWEN4_PLE_HEADS; h++) {
        /* (the file's numbers: their sum may not fit) */
        if (m->ple_vocab[h] == 0 || m->ple_vocab[h] > m->ple_rows ||
            m->ple_offsets[h] > m->ple_rows - m->ple_vocab[h]) {
            rf_loader_fail(l, "PLE head %u reaches past the table", h);
        }
    }

    load_hc(l, "output_hc", false, &m->hc_head);
    m->output = matrix(l, "output.weight", RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB, 1);
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS && l->ok; i++) {
        struct rf_qwen4_layer *y = &m->layers[i];
        char prefix[32];
        (void)snprintf(prefix, sizeof prefix, "blk.%u.hc_attn", i);
        load_hc(l, prefix, true, &y->hc_attn);
        (void)snprintf(prefix, sizeof prefix, "blk.%u.hc_ffn", i);
        load_hc(l, prefix, true, &y->hc_ffn);
        if (y->attention) {
            load_attention(l, i, y);
        } else {
            load_deltanet(l, i, y);
        }
        load_ffn(l, i, y);
        if (i == RF_QWEN4_PLE_LAYER) {
            load_ple(l, i, y);
        }
    }
}

enum {
    ROUTER_ROWS = RF_QWEN4_EXPERTS + 1, /* and the shared expert's gate row */
    ROUTER_WEIGHTS = ROUTER_ROWS * RF_QWEN4_HIDDEN
};

/*
 * The routers of `count` layers from `first`, and their shared experts' gate rows, as BF16 on
 * the device (rf_qwen4_layer.router_bf16): a decoded token reads them in every layer, and the
 * files' F32 are BF16 values. A layer with a weight that is not keeps its F32. *device is the
 * allocation, null when no layer has one.
 */
static void narrow_routers(struct rf_loader *l, struct rf_qwen4_model *m, uint32_t first,
                           uint32_t count, uint16_t **device)
{
    const size_t layer_bytes = (size_t)ROUTER_WEIGHTS * sizeof(uint16_t);
    uint16_t *host = malloc(count * layer_bytes);
    if (host == nullptr) {
        rf_loader_fail(l, "out of memory");
        return;
    }
    uint32_t narrow = 0;
    bool is_narrow[RF_QWEN4_LAYERS + 1] = {false};
    for (uint32_t i = 0; i < count; i++) {
        char name[96];
        (void)snprintf(name, sizeof name, "blk.%u.ffn_gate_inp.weight", first + i);
        const struct rf_gguf_tensor *router = rf_gguf_find_tensor(l->g, name);
        (void)snprintf(name, sizeof name, "blk.%u.ffn_gate_inp_shexp.weight", first + i);
        const struct rf_gguf_tensor *shared = rf_gguf_find_tensor(l->g, name);
        uint16_t *to = host + (size_t)narrow * ROUTER_WEIGHTS;
        const size_t router_weights = (size_t)RF_QWEN4_EXPERTS * RF_QWEN4_HIDDEN;
        /* (found, F32 and of these sizes: load_ffn checked) */
        is_narrow[i] = router != nullptr && shared != nullptr && router->type == RF_F32 &&
                       shared->type == RF_F32 && rf_f32_as_bf16(router->data, router_weights, to) &&
                       rf_f32_as_bf16(shared->data, RF_QWEN4_HIDDEN, to + router_weights);
        narrow += is_narrow[i] ? 1 : 0;
    }
    /* (the model's, to free, also when the copy failed) */
    *device = rf_loader_device_copy(l, host, narrow * layer_bytes, "the routers");
    for (uint32_t i = 0, at = 0; i < count && l->ok; i++) {
        if (is_narrow[i]) {
            m->layers[first + i].router_bf16 = *device + (size_t)at * ROUTER_WEIGHTS;
            at++;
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

static uint16_t f32_to_bf16_bits(float v)
{
    uint32_t u = 0;
    memcpy(&u, &v, sizeof u);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16) | 0x0040U);
    }
    const uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t)((u + rounding) >> 16);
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

static void convert_to_f32(const struct rf_st_tensor *t, size_t count, float bias, float *out)
{
    if (t->dtype == RF_ST_F32) {
        for (size_t i = 0; i < count; i++) {
            float v = 0.0f;
            memcpy(&v, t->data + i * 4U, sizeof v);
            out[i] = v + bias;
        }
    } else if (t->dtype == RF_ST_BF16) {
        for (size_t i = 0; i < count; i++) {
            uint16_t b = 0;
            memcpy(&b, t->data + i * 2U, sizeof b);
            out[i] = bf16_bits_to_f32(b) + bias;
        }
    } else {
        for (size_t i = 0; i < count; i++) {
            uint16_t h = 0;
            memcpy(&h, t->data + i * 2U, sizeof h);
            out[i] = f16_bits_to_f32(h) + bias;
        }
    }
}

static void convert_to_bf16(const struct rf_st_tensor *t, size_t count, uint16_t *out)
{
    if (t->dtype == RF_ST_BF16) {
        memcpy(out, t->data, count * sizeof(uint16_t));
    } else if (t->dtype == RF_ST_F32) {
        for (size_t i = 0; i < count; i++) {
            float v = 0.0f;
            memcpy(&v, t->data + i * 4U, sizeof v);
            out[i] = f32_to_bf16_bits(v);
        }
    } else {
        for (size_t i = 0; i < count; i++) {
            uint16_t h = 0;
            memcpy(&h, t->data + i * 2U, sizeof h);
            out[i] = f32_to_bf16_bits(f16_bits_to_f32(h));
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

static const float *exl3_f32_flat(struct exl3_loader *el, const char *name, size_t elems,
                                  float bias)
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
    if (t->dtype == RF_ST_F32 && bias == 0.0f) {
        void *dst = nullptr;
        (void)exl3_upload_raw(el, t->data, bytes, &dst);
        return dst;
    }
    float *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_f32(t, elems, bias, tmp);
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

static const float *exl3_neg_exp(struct exl3_loader *el, const char *name, size_t elems)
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
    float *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_f32(t, elems, 0.0f, tmp);
    for (size_t i = 0; i < elems; i++) {
        tmp[i] = -expf(tmp[i]);
    }
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

static const uint16_t *exl3_bf16_flat(struct exl3_loader *el, const char *name, size_t elems)
{
    const struct rf_st_tensor *t = exl3_find_float(el, name, elems);
    if (t == nullptr) {
        return nullptr;
    }
    const size_t bytes = elems * sizeof(uint16_t);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    if (t->dtype == RF_ST_BF16) {
        void *dst = nullptr;
        (void)exl3_upload_raw(el, t->data, bytes, &dst);
        return dst;
    }
    uint16_t *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_bf16(t, elems, tmp);
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

/* Concatenates two float tensors (a_elems followed by b_elems) into one BF16 buffer on device. */
static const uint16_t *exl3_bf16_concat(struct exl3_loader *el, const char *name_a, size_t a_elems,
                                        const char *name_b, size_t b_elems)
{
    const struct rf_st_tensor *ta = exl3_find_float(el, name_a, a_elems);
    const struct rf_st_tensor *tb = exl3_find_float(el, name_b, b_elems);
    if (ta == nullptr || tb == nullptr) {
        return nullptr;
    }
    const size_t total = a_elems + b_elems;
    const size_t bytes = total * sizeof(uint16_t);
    if (el->device == nullptr) {
        el->offset = align256(el->offset) + bytes;
        return nullptr;
    }
    uint16_t *tmp = malloc(bytes);
    if (tmp == nullptr) {
        exl3_fail(el, "out of memory");
        return nullptr;
    }
    convert_to_bf16(ta, a_elems, tmp);
    convert_to_bf16(tb, b_elems, tmp + a_elems);
    void *dst = nullptr;
    (void)exl3_upload_raw(el, tmp, bytes, &dst);
    free(tmp);
    return dst;
}

static struct rf_weight exl3_bf16_matrix(struct exl3_loader *el, const char *name, uint32_t k,
                                         uint32_t rows)
{
    const uint16_t *d = exl3_bf16_flat(el, name, (size_t)rows * k);
    return (struct rf_weight){
        .data = (const uint8_t *)(const void *)d, .type = RF_BF16, .rows = rows, .k = k};
}

static struct rf_weight exl3_f32_matrix(struct exl3_loader *el, const char *name, uint32_t k,
                                        uint32_t rows)
{
    const float *d = exl3_f32_flat(el, name, (size_t)rows * k, 0.0f);
    return (struct rf_weight){
        .data = (const uint8_t *)(const void *)d, .type = RF_F32, .rows = rows, .k = k};
}

static bool exl3_parse_triplet(struct exl3_loader *el, const char *prefix, uint32_t k,
                               uint32_t rows, const struct rf_st_tensor **tr_out,
                               const struct rf_st_tensor **suh_out,
                               const struct rf_st_tensor **svh_out, uint32_t *n_pad_out,
                               uint8_t *bits_out, bool *half_bit_out, enum rf_exl3_cb *cb_out)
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
    if (!exl3_parse_triplet(el, prefix, k, rows, &tr, &suh, &svh, &n_pad, &bits, &half_bit, &cb)) {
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
    return (struct rf_exl3_weight){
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

static struct rf_exl3_moe_weights exl3_moe_stack(struct exl3_loader *el, uint32_t layer_idx,
                                                 const char *proj, uint32_t n_experts, uint32_t k,
                                                 uint32_t rows)
{
    struct rf_exl3_moe_weights out = {0};
    if (!el->ok) {
        return out;
    }
    const struct rf_st_tensor *trs[RF_QWEN4_EXPERTS] = {0};
    const struct rf_st_tensor *suhs[RF_QWEN4_EXPERTS] = {0};
    const struct rf_st_tensor *svhs[RF_QWEN4_EXPERTS] = {0};
    uint32_t n_pad = 0;
    uint8_t bits = 0;
    bool half_bit = false;
    enum rf_exl3_cb cb = RF_EXL3_3INST;
    if (n_experts == 0U || n_experts > RF_QWEN4_EXPERTS) {
        exl3_fail(el, "invalid expert count %u", n_experts);
        return out;
    }

    for (uint32_t e = 0; e < n_experts; e++) {
        char prefix[160];
        (void)snprintf(prefix, sizeof prefix, "model.language_model.layers.%u.mlp.experts.%u.%s",
                       layer_idx, e, proj);
        uint32_t epad = 0;
        uint8_t ebits = 0;
        bool ehalf = false;
        enum rf_exl3_cb ecb = RF_EXL3_3INST;
        if (!exl3_parse_triplet(el, prefix, k, rows, &trs[e], &suhs[e], &svhs[e], &epad, &ebits,
                                &ehalf, &ecb)) {
            return out;
        }
        if (e == 0U) {
            n_pad = epad;
            bits = ebits;
            half_bit = ehalf;
            cb = ecb;
        } else if (epad != n_pad || ebits != bits || ehalf != half_bit || ecb != cb) {
            exl3_fail(el, "%s: non-uniform expert bitrate in layer %u", prefix, layer_idx);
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

    return (struct rf_exl3_moe_weights){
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
}

static void exl3_load_hc(struct exl3_loader *el, const char *prefix, bool inject,
                         struct rf_qwen4_hc *hc)
{
    char n0[192];
    char n1[192];
    (void)snprintf(n0, sizeof n0, "%s.hc_norm.weight", prefix);
    hc->norm = exl3_f32_flat(el, n0, RF_QWEN4_HC_WIDTH, 1.0f);
    (void)snprintf(n0, sizeof n0, "%s.input_mix_weight_down.weight", prefix);
    if (inject) {
        (void)snprintf(n1, sizeof n1, "%s.block_inject_weight.weight", prefix);
        const uint16_t *d = exl3_bf16_concat(el, n0, (size_t)RF_QWEN4_HC_RANK * RF_QWEN4_HC_WIDTH,
                                             n1, (size_t)RF_QWEN4_HC * RF_QWEN4_HC_WIDTH);
        hc->down = (struct rf_weight){.data = (const uint8_t *)(const void *)d,
                                      .type = RF_BF16,
                                      .rows = RF_QWEN4_HC_RANK + RF_QWEN4_HC,
                                      .k = RF_QWEN4_HC_WIDTH};
    } else {
        hc->down = exl3_bf16_matrix(el, n0, RF_QWEN4_HC_WIDTH, RF_QWEN4_HC_RANK);
    }
    (void)snprintf(n0, sizeof n0, "%s.input_mix_weight_up.weight", prefix);
    hc->up = exl3_bf16_matrix(el, n0, RF_QWEN4_HC_RANK, RF_QWEN4_HC_WIDTH);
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

static bool parse_qwen4_rope_and_ple(const struct rf_json *root, const struct rf_json *tc,
                                     struct rf_qwen4_model *m, char *error, size_t error_size)
{
    m->rms_eps = json_float(tc, "rms_norm_eps", 1e-6f);
    m->rope_base = 10000000.0f;
    m->mrope_sections[0] = 11U;
    m->mrope_sections[1] = 11U;
    m->mrope_sections[2] = 10U;
    const struct rf_json *rp = rf_json_get(tc, "rope_parameters");
    if (rp != nullptr && rp->type == RF_JSON_OBJECT) {
        m->rope_base = json_float(rp, "rope_theta", m->rope_base);
        const struct rf_json *sec = rf_json_get(rp, "mrope_section");
        if (sec != nullptr && sec->type == RF_JSON_ARRAY && sec->count == 3U) {
            uint32_t si = 0;
            uint32_t sum = 0;
            for (const struct rf_json *it = sec->first; it != nullptr; it = it->next, si++) {
                if (it->type != RF_JSON_NUMBER || !it->integer) {
                    (void)snprintf(error, error_size, "config.json: bad mrope_section");
                    return false;
                }
                m->mrope_sections[si] = (uint32_t)it->number;
                sum += m->mrope_sections[si];
            }
            if (sum != RF_QWEN4_ROPE_DIMS / 2U) {
                (void)snprintf(error, error_size, "config.json: mrope_section sum != %u",
                               RF_QWEN4_ROPE_DIMS / 2U);
                return false;
            }
        }
    }

    const struct rf_json *ple_ids = rf_json_get(tc, "ple_layer_ids");
    if (ple_ids == nullptr || ple_ids->type != RF_JSON_ARRAY || ple_ids->count != 1U ||
        ple_ids->first == nullptr || ple_ids->first->type != RF_JSON_NUMBER ||
        !ple_ids->first->integer ||
        (uint64_t)ple_ids->first->number != (uint64_t)RF_QWEN4_PLE_LAYER + 1U) {
        (void)snprintf(error, error_size, "config.json: expected ple_layer_ids = [%d]",
                       RF_QWEN4_PLE_LAYER + 1);
        return false;
    }

    const struct rf_json *eos_v = rf_json_get(tc, "eos_token_id");
    if (eos_v == nullptr || eos_v->type != RF_JSON_NUMBER || !eos_v->integer ||
        eos_v->number < 0.0 || (uint64_t)eos_v->number >= RF_QWEN4_VOCAB) {
        (void)snprintf(error, error_size, "config.json: bad eos_token_id");
        return false;
    }
    m->ple_eos = (int32_t)eos_v->number;
    m->ple_image_token = m->ple_eos;
    const struct rf_json *img_v = rf_json_get(root, "image_token_id");
    if (img_v != nullptr && img_v->type == RF_JSON_NUMBER && img_v->integer &&
        img_v->number > 0.0 && (uint64_t)img_v->number < RF_QWEN4_VOCAB) {
        m->ple_image_token = (int32_t)img_v->number;
    }
    return true;
}

static bool parse_qwen4_config(const char *dir, struct rf_qwen4_model *m, char *error,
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
    const bool ok =
        json_expect_uint(tc, "num_hidden_layers", RF_QWEN4_LAYERS, error, error_size) &&
        json_expect_uint(tc, "hidden_size", RF_QWEN4_HIDDEN, error, error_size) &&
        json_expect_uint(tc, "vocab_size", RF_QWEN4_VOCAB, error, error_size) &&
        json_expect_uint(tc, "num_attention_heads", RF_QWEN4_HEADS, error, error_size) &&
        json_expect_uint(tc, "num_key_value_heads", RF_QWEN4_KV_HEADS, error, error_size) &&
        json_expect_uint(tc, "head_dim", RF_QWEN4_HEAD_DIM, error, error_size) &&
        json_expect_uint(tc, "full_attention_interval", RF_QWEN4_ATTENTION_EVERY, error,
                         error_size) &&
        json_expect_uint(tc, "num_experts", RF_QWEN4_EXPERTS, error, error_size) &&
        json_expect_uint(tc, "num_experts_per_tok", RF_QWEN4_EXPERTS_USED, error, error_size) &&
        json_expect_uint(tc, "moe_intermediate_size", RF_QWEN4_EXPERT_FF, error, error_size) &&
        json_expect_uint(tc, "shared_expert_intermediate_size", RF_QWEN4_SHARED_FF, error,
                         error_size) &&
        json_expect_uint(tc, "hc_count", RF_QWEN4_HC, error, error_size) &&
        json_expect_uint(tc, "hc_lowrank", RF_QWEN4_HC_RANK, error, error_size) &&
        json_expect_uint(tc, "indexer_n_heads", RF_QWEN4_INDEXER_HEADS, error, error_size) &&
        json_expect_uint(tc, "indexer_head_dim", RF_QWEN4_INDEXER_DIM, error, error_size) &&
        json_expect_uint(tc, "indexer_budget", RF_QWEN4_INDEXER_TOP_K, error, error_size) &&
        json_expect_uint(tc, "indexer_compress_ratio", RF_QWEN4_COMPRESS, error, error_size) &&
        json_expect_uint(tc, "linear_conv_kernel_dim", RF_QWEN4_SSM_CONV, error, error_size) &&
        json_expect_uint(tc, "linear_key_head_dim", RF_QWEN4_SSM_DIM, error, error_size) &&
        json_expect_uint(tc, "linear_value_head_dim", RF_QWEN4_SSM_DIM, error, error_size) &&
        json_expect_uint(tc, "linear_num_key_heads", RF_QWEN4_SSM_K_HEADS, error, error_size) &&
        json_expect_uint(tc, "linear_num_value_heads", RF_QWEN4_SSM_V_HEADS, error, error_size) &&
        json_expect_uint(tc, "ngram_size", RF_QWEN4_PLE_NGRAM, error, error_size) &&
        json_expect_uint(tc, "heads_per_ngram", RF_QWEN4_PLE_HEADS / (RF_QWEN4_PLE_NGRAM - 1),
                         error, error_size) &&
        json_expect_uint(tc, "ple_conv_kernel_size", RF_QWEN4_PLE_CONV, error, error_size) &&
        json_expect_uint(tc, "ple_embed_dim", RF_QWEN4_HIDDEN, error, error_size);
    if (!ok) {
        rf_json_free(&doc);
        return false;
    }

    const struct rf_json *lt = rf_json_get(tc, "layer_types");
    if (lt == nullptr || lt->type != RF_JSON_ARRAY || lt->count != RF_QWEN4_LAYERS) {
        rf_json_free(&doc);
        (void)snprintf(error, error_size, "config.json: bad layer_types");
        return false;
    }
    uint32_t il = 0;
    for (const struct rf_json *it = lt->first; it != nullptr; it = it->next, il++) {
        const struct rf_json *s = rf_json_string(it);
        const bool is_attn = s != nullptr && strcmp(s->text, "full_attention") == 0;
        const bool want_attn = il % RF_QWEN4_ATTENTION_EVERY == RF_QWEN4_ATTENTION_EVERY - 1;
        if (is_attn != want_attn) {
            rf_json_free(&doc);
            (void)snprintf(error, error_size, "config.json: unexpected layer_types[%u]", il);
            return false;
        }
        m->layers[il].attention = is_attn;
    }

    const bool extra_ok = parse_qwen4_rope_and_ple(doc.root, tc, m, error, error_size);
    rf_json_free(&doc);
    return extra_ok;
}

static const struct rf_st_tensor *find_ngram_tensor(const struct rf_qwen4_model *m,
                                                    const char *name)
{
    const struct rf_st_tensor *t = rf_st_find(&m->st_ngram, name);
    return t != nullptr ? t : rf_st_find(&m->st, name);
}

static bool bind_exl3_embed(struct exl3_loader *el, struct rf_qwen4_model *m)
{
    /* Token embeddings: model.language_model.embed_tokens.{trellis, signs} */
    const struct rf_st_tensor *tr = rf_st_find(&m->st, "model.language_model.embed_tokens.trellis");
    const struct rf_st_tensor *sg = rf_st_find(&m->st, "model.language_model.embed_tokens.signs");
    const uint32_t groups =
        (RF_QWEN4_HIDDEN + RF_EXL3_EMBED_GROUP - 1U) / RF_EXL3_EMBED_GROUP; /* 8 */
    if (tr == nullptr || sg == nullptr) {
        exl3_fail(el, "missing model.language_model.embed_tokens.{trellis,signs}");
        return false;
    }
    if (tr->dtype != RF_ST_I16 || tr->ndim != 2U || tr->shape[0] != RF_QWEN4_VOCAB ||
        tr->shape[1] == 0U || tr->shape[1] % groups != 0U) {
        exl3_fail(el, "embed_tokens.trellis: unexpected dtype/shape");
        return false;
    }
    const uint64_t per_group = tr->shape[1] / groups;
    if (per_group < 17U || (per_group - 1U) % 16U != 0U) {
        exl3_fail(el, "embed_tokens.trellis: unexpected ring words %llu",
                  (unsigned long long)per_group);
        return false;
    }
    const uint64_t bits = (per_group - 1U) / 16U;
    if (bits < 1U || bits > 8U) {
        exl3_fail(el, "embed_tokens.trellis: unsupported bitrate %llu", (unsigned long long)bits);
        return false;
    }
    if ((sg->dtype != RF_ST_F16 && sg->dtype != RF_ST_BF16 && sg->dtype != RF_ST_F32) ||
        sg->ndim != 2U || sg->shape[0] != groups || sg->shape[1] != RF_EXL3_EMBED_GROUP) {
        exl3_fail(el, "embed_tokens.signs: unexpected dtype/shape");
        return false;
    }
    const size_t sign_elems = (size_t)groups * RF_EXL3_EMBED_GROUP;
    float *signs = malloc(sign_elems * sizeof(float));
    if (signs == nullptr) {
        exl3_fail(el, "out of memory");
        return false;
    }
    convert_to_f32(sg, sign_elems, 0.0f, signs);
    m->exl3_embd = (const uint16_t *)(const void *)tr->data;
    m->exl3_embd_signs = signs;
    m->exl3_embd_bits = (uint8_t)bits;
    return true;
}

static bool bind_exl3_ple_meta(struct exl3_loader *el, struct rf_qwen4_model *m, const char *pfx)
{
    char name[224];
    (void)snprintf(name, sizeof name, "%s.layer_multipliers", pfx);
    const struct rf_st_tensor *lm = find_ngram_tensor(m, name);
    (void)snprintf(name, sizeof name, "%s.head_offsets", pfx);
    const struct rf_st_tensor *ho = find_ngram_tensor(m, name);
    (void)snprintf(name, sizeof name, "%s.head_vocab_sizes", pfx);
    const struct rf_st_tensor *hv = find_ngram_tensor(m, name);
    if (lm == nullptr || ho == nullptr || hv == nullptr || lm->dtype != RF_ST_I64 ||
        ho->dtype != RF_ST_I64 || hv->dtype != RF_ST_I64 || lm->ndim != 1U ||
        lm->shape[0] != RF_QWEN4_PLE_NGRAM || ho->ndim != 1U ||
        ho->shape[0] != RF_QWEN4_PLE_HEADS || hv->ndim != 1U ||
        hv->shape[0] != RF_QWEN4_PLE_HEADS) {
        exl3_fail(el, "missing or invalid PLE ngram metadata tensors");
        return false;
    }
    for (uint32_t i = 0; i < RF_QWEN4_PLE_NGRAM; i++) {
        int64_t v = 0;
        memcpy(&v, lm->data + (size_t)i * 8U, sizeof v);
        m->ple_multipliers[i] = (uint64_t)v;
    }
    for (uint32_t h = 0; h < RF_QWEN4_PLE_HEADS; h++) {
        int64_t o = 0;
        int64_t sz = 0;
        memcpy(&o, ho->data + (size_t)h * 8U, sizeof o);
        memcpy(&sz, hv->data + (size_t)h * 8U, sizeof sz);
        m->ple_offsets[h] = (uint64_t)o;
        m->ple_vocab[h] = (uint64_t)sz;
    }

    (void)snprintf(name, sizeof name, "%s.head_bias", pfx);
    const struct rf_st_tensor *hb = find_ngram_tensor(m, name);
    if (hb == nullptr) {
        return true;
    }
    if ((hb->dtype != RF_ST_F16 && hb->dtype != RF_ST_BF16 && hb->dtype != RF_ST_F32) ||
        hb->ndim != 2U || hb->shape[0] != RF_QWEN4_PLE_HEADS || hb->shape[1] != RF_QWEN4_PLE_DIM) {
        exl3_fail(el, "PLE head_bias: unexpected dtype/shape");
        return false;
    }
    const size_t bias_elems = (size_t)RF_QWEN4_PLE_HEADS * RF_QWEN4_PLE_DIM;
    m->exl3_ple_bias = malloc(bias_elems * sizeof(float));
    if (m->exl3_ple_bias == nullptr) {
        exl3_fail(el, "out of memory");
        return false;
    }
    convert_to_f32(hb, bias_elems, 0.0f, m->exl3_ple_bias);
    return true;
}

static uint32_t count_ple_shards(const struct rf_qwen4_model *m, const char *pfx, bool *single_out)
{
    char name[224];
    uint32_t n_shards = 0;
    for (;;) {
        (void)snprintf(name, sizeof name, "%s.shard_%u.trellis", pfx, n_shards);
        if (find_ngram_tensor(m, name) == nullptr) {
            break;
        }
        n_shards++;
    }
    *single_out = false;
    if (n_shards == 0U) {
        (void)snprintf(name, sizeof name, "%s.trellis", pfx);
        if (find_ngram_tensor(m, name) != nullptr) {
            n_shards = 1U;
            *single_out = true;
        }
    }
    return n_shards;
}

static bool validate_ple_bounds(struct exl3_loader *el, const struct rf_qwen4_model *m)
{
    if (m->ple_rows > UINT32_MAX) {
        exl3_fail(el, "PLE table has more rows than rifosh addresses");
        return false;
    }
    for (uint32_t h = 0; h < RF_QWEN4_PLE_HEADS; h++) {
        if (m->ple_vocab[h] == 0U || m->ple_vocab[h] > m->ple_rows ||
            m->ple_offsets[h] > m->ple_rows - m->ple_vocab[h]) {
            exl3_fail(el, "PLE head %u reaches past the table", h);
            return false;
        }
    }
    return true;
}

static bool bind_exl3_ple_shards(struct exl3_loader *el, struct rf_qwen4_model *m, const char *pfx)
{
    bool single_tensor = false;
    const uint32_t n_shards = count_ple_shards(m, pfx, &single_tensor);
    if (n_shards == 0U) {
        exl3_fail(el, "missing PLE ngram trellis shards (expected ngram_embedding.safetensors)");
        return false;
    }

    m->exl3_ple_shards = (const uint16_t **)calloc(n_shards, sizeof *m->exl3_ple_shards);
    if (m->exl3_ple_shards == nullptr) {
        exl3_fail(el, "out of memory");
        return false;
    }
    m->exl3_ple_n_shards = n_shards;

    char name[224];
    uint64_t total_rows = 0;
    uint64_t row_u16 = 0;
    uint64_t shard_rows = 0;
    for (uint32_t s = 0; s < n_shards; s++) {
        if (single_tensor) {
            (void)snprintf(name, sizeof name, "%s.trellis", pfx);
        } else {
            (void)snprintf(name, sizeof name, "%s.shard_%u.trellis", pfx, s);
        }
        const struct rf_st_tensor *st_sh = find_ngram_tensor(m, name);
        if (st_sh == nullptr || st_sh->dtype != RF_ST_I16 || st_sh->ndim != 2U ||
            st_sh->shape[0] == 0U) {
            exl3_fail(el, "%s: unexpected dtype/shape", name);
            return false;
        }
        if (s == 0U) {
            shard_rows = st_sh->shape[0];
            row_u16 = st_sh->shape[1];
            const uint64_t step = RF_QWEN4_PLE_DIM / 16U; /* 8 */
            if (row_u16 < 1U + step || (row_u16 - 1U) % step != 0U) {
                exl3_fail(el, "%s: unexpected ring width %llu", name, (unsigned long long)row_u16);
                return false;
            }
            const uint64_t pbits = (row_u16 - 1U) / step;
            if (pbits < 1U || pbits > 8U) {
                exl3_fail(el, "%s: unsupported PLE bitrate %llu", name, (unsigned long long)pbits);
                return false;
            }
            m->exl3_ple_bits = (uint8_t)pbits;
            m->exl3_ple_row_u16 = (uint32_t)row_u16;
            m->exl3_ple_shard_rows = shard_rows;
        } else if (st_sh->shape[1] != row_u16 ||
                   (s + 1U < n_shards && st_sh->shape[0] != shard_rows) ||
                   st_sh->shape[0] > shard_rows) {
            exl3_fail(el, "%s: inconsistent PLE shard shape", name);
            return false;
        }
        m->exl3_ple_shards[s] = (const uint16_t *)(const void *)st_sh->data;
        total_rows += st_sh->shape[0];
    }

    m->ple_rows = total_rows;
    return validate_ple_bounds(el, m);
}

static bool bind_exl3_embed_and_ple(struct exl3_loader *el, struct rf_qwen4_model *m)
{
    char pfx[160];
    (void)snprintf(pfx, sizeof pfx,
                   "model.language_model.layers.%d.ple.ple_embedding.ngram_embedding",
                   RF_QWEN4_PLE_LAYER);
    return bind_exl3_embed(el, m) && bind_exl3_ple_meta(el, m, pfx) &&
           bind_exl3_ple_shards(el, m, pfx);
}

static void bind_exl3_tensors(struct exl3_loader *el, struct rf_qwen4_model *m)
{
    exl3_load_hc(el, "model.language_model.hyper_connection_mixer", false, &m->hc_head);
    m->exl3_output = exl3_matrix(el, "lm_head", RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB);
    m->output = (struct rf_weight){
        .data = nullptr, .type = RF_F16, .rows = RF_QWEN4_VOCAB, .k = RF_QWEN4_HIDDEN};

    char name[192];
    char name2[192];
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS && el->ok; i++) {
        struct rf_qwen4_layer *y = &m->layers[i];
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.attn_hyper_connection",
                       i);
        exl3_load_hc(el, name, true, &y->hc_attn);
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.mlp_hyper_connection", i);
        exl3_load_hc(el, name, true, &y->hc_ffn);

        if (y->attention) {
            const uint32_t kv = RF_QWEN4_KV_HEADS * RF_QWEN4_HEAD_DIM;
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.q_proj", i);
            y->exl3_q =
                exl3_matrix(el, name, RF_QWEN4_HIDDEN, 2U * RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.k_proj", i);
            y->exl3_k = exl3_matrix(el, name, RF_QWEN4_HIDDEN, kv);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.v_proj", i);
            y->exl3_v = exl3_matrix(el, name, RF_QWEN4_HIDDEN, kv);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.self_attn.o_proj", i);
            y->exl3_o = exl3_matrix(el, name, RF_QWEN4_HEADS * RF_QWEN4_HEAD_DIM, RF_QWEN4_HIDDEN);

            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.self_attn.q_norm.weight", i);
            y->q_norm = exl3_f32_flat(el, name, RF_QWEN4_HEAD_DIM, 1.0f);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.self_attn.k_norm.weight", i);
            y->k_norm = exl3_f32_flat(el, name, RF_QWEN4_HEAD_DIM, 1.0f);

            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.self_attn.indexer.index_qk_proj", i);
            y->exl3_index_qk = exl3_matrix(el, name, RF_QWEN4_HIDDEN,
                                           (RF_QWEN4_INDEXER_HEADS + 1U) * RF_QWEN4_INDEXER_DIM);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.self_attn.indexer.q_layernorm.weight",
                           i);
            y->index_q_norm = exl3_f32_flat(el, name, RF_QWEN4_INDEXER_DIM, 1.0f);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.self_attn.indexer.k_layernorm.weight",
                           i);
            y->index_k_norm = exl3_f32_flat(el, name, RF_QWEN4_INDEXER_DIM, 1.0f);
        } else {
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.linear_attn.in_proj_qkv", i);
            y->exl3_qkv = exl3_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_SSM_QKV);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.linear_attn.in_proj_z", i);
            y->exl3_z = exl3_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_SSM_INNER);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.linear_attn.in_proj_b.weight", i);
            (void)snprintf(name2, sizeof name2,
                           "model.language_model.layers.%u.linear_attn.in_proj_a.weight", i);
            const uint16_t *ba =
                exl3_bf16_concat(el, name, (size_t)RF_QWEN4_SSM_V_HEADS * RF_QWEN4_HIDDEN, name2,
                                 (size_t)RF_QWEN4_SSM_V_HEADS * RF_QWEN4_HIDDEN);
            y->beta_alpha = (struct rf_weight){.data = (const uint8_t *)(const void *)ba,
                                               .type = RF_BF16,
                                               .rows = 2U * RF_QWEN4_SSM_V_HEADS,
                                               .k = RF_QWEN4_HIDDEN};
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.linear_attn.A_log",
                           i);
            y->ssm_a = exl3_neg_exp(el, name, RF_QWEN4_SSM_V_HEADS);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.linear_attn.dt_bias",
                           i);
            y->ssm_dt = exl3_f32_flat(el, name, RF_QWEN4_SSM_V_HEADS, 0.0f);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.linear_attn.conv1d.weight", i);
            y->ssm_conv =
                exl3_f32_flat(el, name, (size_t)RF_QWEN4_SSM_QKV * RF_QWEN4_SSM_CONV, 0.0f);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.linear_attn.norm.weight", i);
            y->ssm_norm = exl3_f32_flat(el, name, RF_QWEN4_SSM_DIM, 0.0f);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.linear_attn.out_proj",
                           i);
            y->exl3_ssm_out = exl3_matrix(el, name, RF_QWEN4_SSM_INNER, RF_QWEN4_HIDDEN);
        }

        /* MoE */
        (void)snprintf(name, sizeof name, "model.language_model.layers.%u.mlp.gate.weight", i);
        y->router = exl3_f32_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_EXPERTS);
        (void)snprintf(name2, sizeof name2,
                       "model.language_model.layers.%u.mlp.shared_expert_gate.weight", i);
        y->shared_router = exl3_f32_flat(el, name2, RF_QWEN4_HIDDEN, 0.0f);
        const struct rf_st_tensor *rt = rf_st_find(el->st, name);
        const struct rf_st_tensor *st = rf_st_find(el->st, name2);
        if (rt != nullptr && st != nullptr && rt->dtype == RF_ST_BF16 && st->dtype == RF_ST_BF16) {
            y->router_bf16 = exl3_bf16_concat(el, name, (size_t)RF_QWEN4_EXPERTS * RF_QWEN4_HIDDEN,
                                              name2, RF_QWEN4_HIDDEN);
        }

        y->exl3_moe_gate = exl3_moe_stack(el, i, "gate_proj", RF_QWEN4_EXPERTS, RF_QWEN4_HIDDEN,
                                          RF_QWEN4_EXPERT_FF);
        y->exl3_moe_up =
            exl3_moe_stack(el, i, "up_proj", RF_QWEN4_EXPERTS, RF_QWEN4_HIDDEN, RF_QWEN4_EXPERT_FF);
        y->exl3_moe_down = exl3_moe_stack(el, i, "down_proj", RF_QWEN4_EXPERTS, RF_QWEN4_EXPERT_FF,
                                          RF_QWEN4_HIDDEN);

        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.mlp.shared_expert.gate_proj", i);
        y->exl3_shared_gate = exl3_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_SHARED_FF);
        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.mlp.shared_expert.up_proj", i);
        y->exl3_shared_up = exl3_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_SHARED_FF);
        (void)snprintf(name, sizeof name,
                       "model.language_model.layers.%u.mlp.shared_expert.down_proj", i);
        y->exl3_shared_down = exl3_matrix(el, name, RF_QWEN4_SHARED_FF, RF_QWEN4_HIDDEN);

        if (i == RF_QWEN4_PLE_LAYER) {
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.ple.key_proj.weight",
                           i);
            y->ple_key = exl3_bf16_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_HC_WIDTH);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.ple.value_proj.weight", i);
            y->ple_value = exl3_bf16_matrix(el, name, RF_QWEN4_HIDDEN, RF_QWEN4_HIDDEN);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.ple.norm_key.weight",
                           i);
            y->ple_norm_key = exl3_f32_flat(el, name, RF_QWEN4_HC_WIDTH, 1.0f);
            (void)snprintf(name, sizeof name,
                           "model.language_model.layers.%u.ple.norm_query.weight", i);
            y->ple_norm_query = exl3_f32_flat(el, name, RF_QWEN4_HC_WIDTH, 1.0f);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.ple.norm_conv.weight",
                           i);
            y->ple_norm_conv = exl3_f32_flat(el, name, RF_QWEN4_HC_WIDTH, 1.0f);
            (void)snprintf(name, sizeof name, "model.language_model.layers.%u.ple.conv1d.weight",
                           i);
            y->ple_conv = exl3_bf16_flat(el, name, (size_t)RF_QWEN4_HC_WIDTH * RF_QWEN4_PLE_CONV);
        }
    }
}

static bool load_exl3(const char *path, struct rf_qwen4_model *m, char *error, size_t error_size)
{
    m->is_exl3 = true;
    if (!parse_qwen4_config(path, m, error, error_size) ||
        !rf_st_open(path, &m->st, error, error_size)) {
        return false;
    }

    char ngram_path[4096];
    const int n = snprintf(ngram_path, sizeof ngram_path, "%s/ngram_embedding.safetensors", path);
    if (n > 0 && (size_t)n < sizeof ngram_path) {
        char ng_err[256] = "";
        (void)rf_st_open(ngram_path, &m->st_ngram, ng_err, sizeof ng_err);
    }

    struct exl3_loader el = {
        .st = &m->st,
        .error = error,
        .error_size = error_size,
        .ok = true,
    };
    if (!bind_exl3_embed_and_ple(&el, m)) {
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

static void build_screen(const struct rf_loader *l, struct rf_qwen4_model *m)
{
    if (!l->ok || m->is_exl3 ||
        (m->output.type != RF_Q6_K && m->output.type != RF_Q4_K && m->output.type != RF_Q8_0)) {
        return;
    }
    const size_t bytes = rf_lm_screen_bytes(RF_QWEN4_VOCAB, RF_QWEN4_HIDDEN);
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
    if (!RF_HIP_CHECK(rf_lm_screen_build(m->output.type, m->output.data, RF_QWEN4_VOCAB,
                                         RF_QWEN4_HIDDEN, buf, &m->screen, nullptr))) {
        (void)RF_HIP_CHECK(hipFree(buf));
        m->screen = (struct rf_lm_screen){0};
        return;
    }
    m->screen_device = buf;
    m->has_screen = true;
}

bool rf_qwen4_load(const char *path, struct rf_qwen4_model **out, char *error, size_t error_size)
{
    struct rf_loader l = {.arch = "qwen4exp", .error = error, .error_size = error_size, .ok = true};
    struct rf_qwen4_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        rf_loader_fail(&l, "out of memory");
        return false;
    }
    if (rf_st_is_model_dir(path)) {
        if (!load_exl3(path, m, error, error_size)) {
            rf_qwen4_free(m);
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
        load_tensors(&l, m); /* the checking pass, which also names the host tensors */
    }
    if (l.ok && rf_loader_copy(&l, &m->device_size)) {
        load_tensors(&l, m);
    }
    m->device = l.device;
    if (l.ok) {
        narrow_routers(&l, m, 0, RF_QWEN4_LAYERS, &m->routers_bf16);
        build_screen(&l, m);
    }
    if (!l.ok) {
        rf_qwen4_free(m);
        return false;
    }
    *out = m;
    return true;
}

/* ------------------------------------------------------------------- the drafter */

/* Whether two floats have the same bits. */
static bool same_float(float a, float b)
{
    uint32_t x = 0;
    uint32_t y = 0;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

static void check_mtp_architecture(struct rf_loader *l, const struct rf_qwen4_model *m)
{
    check_shared_keys(l);
    rf_loader_expect_uint(l, "block_count", RF_QWEN4_LAYERS + 1);
    rf_loader_expect_uint(l, "nextn_predict_layers", 1);
    uint64_t recurrent[RF_QWEN4_LAYERS + 1] = {0};
    uint64_t compress[RF_QWEN4_LAYERS + 1] = {0};
    rf_loader_uint_array(l, "attention.recurrent_layers", RF_QWEN4_LAYERS + 1, recurrent);
    rf_loader_uint_array(l, "attention.compress_ratios", RF_QWEN4_LAYERS + 1, compress);
    if (l->ok &&
        (recurrent[RF_QWEN4_MTP_LAYER] != 0 || compress[RF_QWEN4_MTP_LAYER] != RF_QWEN4_COMPRESS)) {
        rf_loader_fail(l, "the drafter's layer is not attention as rifosh expects");
    }
    const float eps = rf_loader_float(l, "attention.layer_norm_rms_epsilon");
    const float base = rf_loader_float(l, "rope.freq_base");
    if (l->ok && (!same_float(eps, m->rms_eps) || !same_float(base, m->rope_base))) {
        rf_loader_fail(l, "the drafter's norm epsilon or rope base is not the model's");
    }
}

static void load_mtp_tensors(struct rf_loader *l, struct rf_qwen4_model *m)
{
    const uint64_t embd_ne[2] = {RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB};
    const struct rf_gguf_tensor *embd = rf_loader_find(l, "token_embd.weight", 2, embd_ne, false);
    const struct rf_gguf_tensor *out = rf_loader_find(l, "output.weight", 2, embd_ne, false);
    if (!l->ok || embd == nullptr || out == nullptr) {
        return;
    }
    l->host[0] = embd;
    l->host[1] = out;
    const uint32_t i = RF_QWEN4_MTP_LAYER;
    struct rf_qwen4_layer *y = &m->layers[i];
    y->attention = true;
    char prefix[32];
    (void)snprintf(prefix, sizeof prefix, "blk.%u.hc_attn", i);
    load_hc(l, prefix, true, &y->hc_attn);
    (void)snprintf(prefix, sizeof prefix, "blk.%u.hc_ffn", i);
    load_hc(l, prefix, true, &y->hc_ffn);
    load_attention(l, i, y);
    load_ffn(l, i, y);
    struct rf_qwen4_mtp *d = m->mtp;
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u.nextn." suffix, i), name)
    d->enorm = rf_loader_vector(l, NAME("enorm.weight"), RF_QWEN4_HIDDEN, 1, false);
    d->hnorm = rf_loader_vector(l, NAME("hnorm.weight"), RF_QWEN4_HC_WIDTH, 1, false);
    d->eh_proj =
        matrix(l, NAME("eh_proj.weight"), (uint64_t)2 * RF_QWEN4_HIDDEN, RF_QWEN4_HIDDEN, 1);
    load_hc(l, NAME("hc_head"), false, &d->hc_head);
#undef NAME
}

static void free_mtp(struct rf_qwen4_model *m)
{
    if (m->mtp == nullptr) {
        return;
    }
    if (m->mtp->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->device));
    }
    if (m->mtp->router_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(m->mtp->router_bf16));
    }
    rf_gguf_free(&m->mtp->gguf);
    free(m->mtp);
    m->mtp = nullptr;
    m->layers[RF_QWEN4_MTP_LAYER] = (struct rf_qwen4_layer){0};
}

static bool mtp_layer_is_fast(const struct rf_qwen4_model *m)
{
    const struct rf_qwen4_layer *y = &m->layers[RF_QWEN4_MTP_LAYER];
    const struct rf_qwen4_mtp *d = m->mtp;
    const bool hc_ok = y->hc_attn.down.type == RF_BF16 && y->hc_attn.up.type == RF_BF16 &&
                       y->hc_ffn.down.type == RF_BF16 && y->hc_ffn.up.type == RF_BF16 &&
                       d->hc_head.down.type == RF_BF16 && d->hc_head.up.type == RF_BF16;
    const bool attn_ok = (y->q.type == RF_Q4_K || y->q.type == RF_Q6_K) &&
                         (y->k.type == RF_Q4_K || y->k.type == RF_Q6_K) &&
                         (y->v.type == RF_Q4_K || y->v.type == RF_Q6_K) &&
                         (y->o.type == RF_Q4_K || y->o.type == RF_Q6_K) &&
                         (d->eh_proj.type == RF_Q4_K || d->eh_proj.type == RF_Q6_K);
    const bool moe_ok = y->gate_exps.type == RF_Q4_K && y->up_exps.type == RF_Q4_K &&
                        y->shared_gate.type == RF_Q4_K && y->shared_up.type == RF_Q4_K &&
                        (y->down_exps.type == RF_Q4_K || y->down_exps.type == RF_Q6_K) &&
                        y->shared_down.type == y->down_exps.type;
    return hc_ok && attn_ok && moe_ok;
}

static bool string_contains(struct rf_gguf_string s, const char *sub)
{
    const size_t n = strlen(sub);
    if (n == 0 || s.size < n) {
        return false;
    }
    for (size_t i = 0; i <= s.size - n; i++) {
        if (memcmp(s.data + i, sub, n) == 0) {
            return true;
        }
    }
    return false;
}

/* Target device format for an official ggml-org MTP sidecar's blk.40 tensor (matches Q4_K_M). */
static enum rf_qtype mtp_target_type(const struct rf_gguf_tensor *t)
{
    if (t->ndim == 1 || rf_gguf_string_eq(t->name, "blk.40.ffn_gate_inp.weight") ||
        rf_gguf_string_eq(t->name, "blk.40.ffn_gate_inp_shexp.weight")) {
        return RF_F32;
    }
    if (string_contains(t->name, ".hc_") ||
        (t->name.size > 15 && memcmp(t->name.data, "blk.40.indexer.", 15) == 0)) {
        return RF_BF16;
    }
    if (rf_gguf_string_eq(t->name, "blk.40.attn_v.weight") ||
        rf_gguf_string_eq(t->name, "blk.40.ffn_down_exps.weight") ||
        rf_gguf_string_eq(t->name, "blk.40.ffn_down_shexp.weight")) {
        return t->type == RF_Q4_K ? RF_Q4_K : RF_Q6_K;
    }
    return t->type == RF_Q6_K ? RF_Q6_K : RF_Q4_K;
}

static bool dequantize_mtp_row(enum rf_qtype src_type, const uint8_t *src, size_t k, float *out)
{
    if (src_type == RF_F16) {
        for (size_t i = 0; i < k; i++) {
            const uint16_t h = (uint16_t)((unsigned)src[2 * i] | ((unsigned)src[2 * i + 1] << 8));
            out[i] = f16_bits_to_f32(h);
        }
        return true;
    }
    const size_t bw = rf_qtype_block_weights(src_type);
    return bw > 0 && k % bw == 0 && rf_dequantize(src_type, src, k / bw, out);
}

static void encode_mtp_row(enum rf_qtype dst_type, const float *src, size_t k, uint8_t *dst)
{
    if (dst_type == RF_F32) {
        memcpy(dst, src, k * sizeof(float));
        return;
    }
    if (dst_type == RF_BF16) {
        for (size_t i = 0; i < k; i++) {
            const uint16_t b = rf_float_to_bf16(src[i]);
            dst[2 * i] = (uint8_t)b;
            dst[2 * i + 1] = (uint8_t)(b >> 8);
        }
        return;
    }
    if (dst_type == RF_Q6_K) {
        rf_quantize_q6_k(src, k / RF_Q6_K_BLOCK_WEIGHTS, dst);
        return;
    }
    rf_quantize_q4_k(src, k / RF_Q4_K_BLOCK_WEIGHTS, dst);
}

struct mtp_convert_job {
    enum rf_qtype src_type;
    enum rf_qtype dst_type;
    const uint8_t *src;
    uint8_t *dst;
    size_t k;
    size_t rows;
    size_t src_row_bytes;
    size_t dst_row_bytes;
    _Atomic size_t next_row;
};

static void *mtp_convert_worker(void *arg)
{
    struct mtp_convert_job *job = arg;
    float row[RF_QWEN4_HC_WIDTH];
    enum {
        CHUNK = 64
    };
    for (;;) {
        const size_t first = atomic_fetch_add_explicit(&job->next_row, CHUNK, memory_order_relaxed);
        if (first >= job->rows) {
            break;
        }
        const size_t end = first + CHUNK < job->rows ? first + CHUNK : job->rows;
        for (size_t r = first; r < end; r++) {
            (void)dequantize_mtp_row(job->src_type, job->src + r * job->src_row_bytes, job->k, row);
            encode_mtp_row(job->dst_type, row, job->k, job->dst + r * job->dst_row_bytes);
        }
    }
    return nullptr;
}

static uint32_t mtp_worker_count(size_t rows)
{
    enum {
        MAX_WORKERS = 16
    };
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t n = online > 1 ? (uint32_t)online : 1U;
    if (n > MAX_WORKERS) {
        n = MAX_WORKERS;
    }
    const size_t chunks = (rows + 63U) / 64U;
    if ((size_t)n > chunks) {
        n = chunks > 0 ? (uint32_t)chunks : 1U;
    }
    return n;
}

static void convert_mtp_tensor(const struct rf_gguf_tensor *src, const struct rf_gguf_tensor *dst_t,
                               uint8_t *dst)
{
    if (src->type == dst_t->type) {
        memcpy(dst, src->data, dst_t->size);
        return;
    }
    const size_t k = (size_t)src->ne[0];
    const size_t rows = (size_t)(src->ne[1] * src->ne[2] * src->ne[3]);
    struct mtp_convert_job job = {
        .src_type = src->type,
        .dst_type = dst_t->type,
        .src = src->data,
        .dst = dst,
        .k = k,
        .rows = rows,
        .src_row_bytes = rf_qtype_row_bytes(src->type, k),
        .dst_row_bytes = rf_qtype_row_bytes(dst_t->type, k),
        .next_row = 0,
    };
    const uint32_t n_workers = mtp_worker_count(rows);
    pthread_t threads[16];
    uint32_t spawned = 0;
    for (uint32_t i = 1; i < n_workers; i++) {
        if (pthread_create(&threads[spawned], nullptr, mtp_convert_worker, &job) == 0) {
            spawned++;
        }
    }
    (void)mtp_convert_worker(&job);
    for (uint32_t i = 0; i < spawned; i++) {
        (void)pthread_join(threads[i], nullptr);
    }
}

static void release_gguf_pages(const struct rf_gguf *g)
{
    if (g->shard_count == 0) {
        rf_gguf_release(g, 0, g->file_size);
        return;
    }
    for (size_t s = 0; s < g->shard_count; s++) {
        const struct rf_gguf view = {
            .file = g->shards[s].file,
            .file_size = g->shards[s].file_size,
            .mapping = g->shards[s].mapping,
        };
        rf_gguf_release(&view, 0, view.file_size);
    }
}

static bool plan_mtp_conversion(struct rf_loader *l, const struct rf_gguf *src,
                                struct rf_gguf_tensor *vt, size_t *total_bytes)
{
    size_t pos = 0;
    const size_t align = src->alignment;
    for (size_t i = 0; i < src->tensor_count; i++) {
        const struct rf_gguf_tensor *t = &src->tensors[i];
        vt[i] = *t;
        const bool is_mtp_blk = t->name.size > 7 && memcmp(t->name.data, "blk.40.", 7) == 0;
        if (!is_mtp_blk) {
            vt[i].size = 0;
            continue;
        }
        const enum rf_qtype dst_type = mtp_target_type(t);
        const size_t dst_row = rf_qtype_row_bytes(dst_type, t->ne[0]);
        const bool can_read =
            t->type == dst_type || t->type == RF_F16 || rf_qtype_supported(t->type);
        if (!can_read || dst_row == 0 || (t->type != dst_type && t->ne[0] > RF_QWEN4_HC_WIDTH)) {
            rf_loader_fail(l, "tensor %.*s is %s, which rifosh cannot convert for the MTP drafter",
                           (int)t->name.size, t->name.data, rf_qtype_name(t->type));
            return false;
        }
        const size_t rows = (size_t)(t->ne[1] * t->ne[2] * t->ne[3]);
        const size_t dst_size = rows * dst_row;
        vt[i].type = dst_type;
        vt[i].offset = pos;
        vt[i].size = dst_size;
        pos += dst_size + (align - dst_size % align) % align;
    }
    for (size_t i = 0; i < src->tensor_count; i++) {
        if (vt[i].size == 0) {
            vt[i].offset = pos;
        }
    }
    *total_bytes = pos;
    return true;
}

static bool convert_and_load_mtp(struct rf_loader *l, struct rf_qwen4_model *m)
{
    const struct rf_gguf *src = &m->mtp->gguf;
    struct rf_gguf_tensor *vt = calloc(src->tensor_count > 0 ? src->tensor_count : 1, sizeof *vt);
    if (vt == nullptr) {
        rf_loader_fail(l, "out of memory");
        return false;
    }
    size_t dev_bytes = 0;
    if (!plan_mtp_conversion(l, src, vt, &dev_bytes)) {
        free(vt);
        return false;
    }
    struct rf_gguf view = *src;
    view.tensors = vt;
    view.shard_count = 0;
    view.file = nullptr;
    view.data = nullptr;
    view.file_size = dev_bytes;
    view.total_data_size = dev_bytes;

    struct rf_loader vl = {
        .g = &view,
        .arch = "qwen4exp",
        .error = l->error,
        .error_size = l->error_size,
        .ok = true,
    };
    load_mtp_tensors(&vl, m);
    if (!vl.ok) {
        l->ok = false;
        free(vt);
        return false;
    }

    uint8_t *host_buf = calloc(1, dev_bytes > 0 ? dev_bytes : 1);
    if (host_buf == nullptr) {
        rf_loader_fail(l, "out of memory");
        free(vt);
        return false;
    }
    for (size_t i = 0; i < src->tensor_count; i++) {
        if (vt[i].size > 0) {
            convert_mtp_tensor(&src->tensors[i], &vt[i], host_buf + vt[i].offset);
        }
    }
    void *dev = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&dev, dev_bytes))) {
        char detail[224];
        rf_gpu_alloc_error(dev_bytes, detail, sizeof detail);
        rf_loader_fail(l, "%s", detail);
        free(host_buf);
        free(vt);
        return false;
    }
    m->mtp->device = dev;
    m->mtp->device_size = dev_bytes;
    const bool copied = RF_HIP_CHECK(hipMemcpy(dev, host_buf, dev_bytes, hipMemcpyHostToDevice));
    free(host_buf);
    if (!copied) {
        rf_loader_fail(l, "copying the converted MTP weights to the device failed");
        free(vt);
        return false;
    }
    vl.device = dev;
    load_mtp_tensors(&vl, m);
    free(vt);
    if (!vl.ok) {
        l->ok = false;
        return false;
    }
    narrow_routers(l, m, RF_QWEN4_MTP_LAYER, 1, &m->mtp->router_bf16);
    release_gguf_pages(src);
    return l->ok;
}

static bool load_mtp(struct rf_qwen4_model *m, const char *path, char *error, size_t error_size)
{
    if (m->mtp != nullptr || m->dflash != nullptr) {
        (void)snprintf(error, error_size, "a drafter is loaded already");
        return false;
    }
    m->mtp = calloc(1, sizeof *m->mtp);
    if (m->mtp == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct rf_loader l = {.g = &m->mtp->gguf,
                          .arch = "qwen4exp",
                          .error = error,
                          .error_size = error_size,
                          .ok = true};
    if (!rf_gguf_open(path, &m->mtp->gguf, error, error_size)) {
        free(m->mtp);
        m->mtp = nullptr;
        return false;
    }
    check_mtp_architecture(&l, m);
    if (l.ok) {
        struct rf_loader probe = {.g = &m->mtp->gguf, .arch = "qwen4exp", .ok = true};
        load_mtp_tensors(&probe, m);
        if (probe.ok && mtp_layer_is_fast(m)) {
            load_mtp_tensors(&l, m);
            if (l.ok && rf_loader_copy(&l, &m->mtp->device_size)) {
                load_mtp_tensors(&l, m);
            }
            m->mtp->device = l.device;
            if (l.ok) {
                narrow_routers(&l, m, RF_QWEN4_MTP_LAYER, 1, &m->mtp->router_bf16);
            }
        } else {
            m->layers[RF_QWEN4_MTP_LAYER] = (struct rf_qwen4_layer){0};
            (void)convert_and_load_mtp(&l, m);
        }
    }
    if (!l.ok) {
        free_mtp(m);
        return false;
    }
    return true;
}

bool rf_qwen4_load_drafter(struct rf_qwen4_model *m, const char *path, char *error,
                           size_t error_size)
{
    struct rf_gguf g;
    if (!rf_gguf_open(path, &g, error, error_size)) {
        return false;
    }
    struct rf_gguf_string arch = {0};
    const bool dflash =
        rf_gguf_get_string(&g, "general.architecture", &arch) && rf_gguf_string_eq(arch, "dflash");
    rf_gguf_free(&g);
    return dflash ? rf_qwen4_dflash_load(m, path, error, error_size)
                  : load_mtp(m, path, error, error_size);
}

void rf_qwen4_free(struct rf_qwen4_model *model)
{
    if (model == nullptr) {
        return;
    }
    free_mtp(model);
    rf_qwen4_dflash_free(model);
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    if (model->routers_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->routers_bf16));
    }
    if (model->screen_device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->screen_device));
    }
    free(model->exl3_embd_signs);
    free(model->exl3_ple_bias);
    free((void *)model->exl3_ple_shards);
    rf_st_free(&model->st_ngram);
    rf_st_free(&model->st);
    rf_gguf_free(&model->gguf);
    free(model);
}

void rf_qwen4_ple_rows(const struct rf_qwen4_model *m, const int32_t *tokens, uint32_t pos,
                       uint32_t rows[RF_QWEN4_PLE_HEADS])
{
    int64_t window[RF_QWEN4_PLE_NGRAM];
    window[0] = tokens[pos];
    bool cut = false;
    for (uint32_t s = 1; s < RF_QWEN4_PLE_NGRAM; s++) {
        const int64_t t = cut || s > pos ? -1 : tokens[pos - s];
        cut = cut || t < 0 || t == m->ple_eos;
        window[s] = cut ? m->ple_eos : t;
    }
    const uint32_t per_gram = RF_QWEN4_PLE_HEADS / (RF_QWEN4_PLE_NGRAM - 1);
    for (uint32_t n = 2; n <= RF_QWEN4_PLE_NGRAM; n++) {
        uint64_t mixed = (uint64_t)window[0] * m->ple_multipliers[0];
        for (uint32_t j = 1; j < n; j++) {
            mixed ^= (uint64_t)window[j] * m->ple_multipliers[j];
        }
        for (uint32_t g = 0; g < per_gram; g++) {
            const uint32_t h = (n - 2) * per_gram + g;
            rows[h] = (uint32_t)(mixed % m->ple_vocab[h] + m->ple_offsets[h]);
        }
    }
}

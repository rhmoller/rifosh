#include "rf_qwen4.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_model.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The tensors the device copy leaves out: in the model's file the ones that stay in the
 * mapping, gathered a few rows a token on the host (token_embd.weight and
 * per_layer_token_embd.weight); in the drafter's, its copies of the model's token_embd.weight
 * and output.weight. */
enum {
    HOST_TENSORS = 2
};

/* Loading context: the model being filled, the file being read and where to report the first
 * problem. */
struct loader {
    struct rf_qwen4_model *m;
    const struct rf_gguf *g;
    uint8_t *device; /* the file's device copy; null in the checking pass */
    const struct rf_gguf_tensor *host[HOST_TENSORS];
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

/* The tensor, checked to have exactly the dimensions given (ne[0] first). */
static const struct rf_gguf_tensor *find(struct loader *l, const char *name, uint32_t ndim,
                                         const uint64_t *ne)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, name);
    if (t == nullptr) {
        fail(l, "tensor %s is missing", name);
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

/* The bytes of the file's data section. */
static size_t data_size(const struct rf_gguf *g)
{
    return g->file_size - (size_t)(g->data - g->file);
}

/*
 * What host tensor i takes of the data section: its bytes and the padding after them, up to
 * the alignment the next tensor starts at (or the end of the file). The device copy leaves all
 * of it out, so that every other tensor keeps the file's alignment there whatever the host
 * tensor's size: the kernels read 16-byte-aligned weights.
 */
static size_t host_extent(const struct loader *l, size_t i)
{
    const size_t alignment = l->g->alignment;
    const size_t left = data_size(l->g) - l->host[i]->offset;
    const size_t size = l->host[i]->size;
    const size_t padded = size + (alignment - size % alignment) % alignment;
    return padded < left ? padded : left;
}

/* The device copy skips the host tensors: a tensor's device offset is its file offset less
 * what the host tensors before it take. Null until the copy exists (the checking pass). */
static const void *device_data(const struct loader *l, const struct rf_gguf_tensor *t)
{
    if (t == nullptr || l->device == nullptr) {
        return nullptr;
    }
    uint64_t offset = t->offset;
    for (size_t i = 0; i < HOST_TENSORS; i++) {
        if (l->host[i]->offset < t->offset) {
            offset -= host_extent(l, i);
        }
    }
    return l->device + offset;
}

/* An F32 vector of n values (or a matrix of n x ne1), on the device. */
static const float *vector(struct loader *l, const char *name, uint64_t n, uint64_t ne1)
{
    const uint64_t ne[2] = {n, ne1};
    const struct rf_gguf_tensor *t = find(l, name, ne1 > 1 ? 2 : 1, ne);
    if (t != nullptr && t->type != RF_F32) {
        fail(l, "tensor %s is %s, not f32", name, rf_qtype_name(t->type));
        return nullptr;
    }
    return device_data(l, t);
}

/* A matrix of `rows` rows of k (times `experts` if > 1) of one of the types the forward pass
 * multiplies by: F32, BF16, Q4_K, Q6_K. */
static struct rf_weight matrix(struct loader *l, const char *name, uint64_t k, uint64_t rows,
                               uint64_t experts)
{
    const uint64_t ne[3] = {k, rows, experts};
    const struct rf_gguf_tensor *t = find(l, name, experts > 1 ? 3 : 2, ne);
    if (t == nullptr) {
        return (struct rf_weight){0};
    }
    if (t->type != RF_F32 && t->type != RF_BF16 && t->type != RF_Q4_K && t->type != RF_Q6_K) {
        fail(l, "tensor %s is %s, which rifosh does not multiply by", name, rf_qtype_name(t->type));
        return (struct rf_weight){0};
    }
    return (struct rf_weight){
        .data = device_data(l, t), .type = t->type, .rows = (uint32_t)rows, .k = (uint32_t)k};
}

static void expect_uint(struct loader *l, const char *key, uint64_t want)
{
    uint64_t value = 0;
    char full[96];
    (void)snprintf(full, sizeof full, "qwen4exp.%s", key);
    if (!rf_gguf_get_uint(l->g, full, &value) || value != want) {
        fail(l, "key %s is not %llu", full, (unsigned long long)want);
    }
}

static float hparam_float(struct loader *l, const char *key)
{
    double value = 0.0;
    char full[96];
    (void)snprintf(full, sizeof full, "qwen4exp.%s", key);
    if (!rf_gguf_get_float(l->g, full, &value)) {
        fail(l, "key %s is missing", full);
    }
    return (float)value;
}

/* Element i of an integer array (any width; signed values must be >= 0). */
static bool array_uint(const struct rf_gguf_array *a, uint64_t i, uint64_t *out)
{
    const uint8_t *p = a->data;
    switch (a->type) {
    case RF_GGUF_U8:
    case RF_GGUF_BOOL:
        *out = p[i];
        return true;
    case RF_GGUF_U32:
    case RF_GGUF_I32: {
        uint32_t v = 0;
        memcpy(&v, p + i * 4, 4);
        *out = v;
        return a->type == RF_GGUF_U32 || (int32_t)v >= 0;
    }
    case RF_GGUF_U64:
    case RF_GGUF_I64: {
        uint64_t v = 0;
        memcpy(&v, p + i * 8, 8);
        *out = v;
        return a->type == RF_GGUF_U64 || (int64_t)v >= 0;
    }
    default:
        return false;
    }
}

/* Reads the integer array `key` of exactly n elements into out. */
static void read_array(struct loader *l, const char *key, uint64_t n, uint64_t *out)
{
    char full[96];
    (void)snprintf(full, sizeof full, "qwen4exp.%s", key);
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, full);
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.count != n) {
        fail(l, "key %s is not an array of %llu", full, (unsigned long long)n);
        return;
    }
    for (uint64_t i = 0; i < n; i++) {
        if (!array_uint(&kv->value.array, i, &out[i])) {
            fail(l, "key %s holds something other than unsigned integers", full);
            return;
        }
    }
}

/* The architecture and the keys the model and its drafter share. */
static void check_shared_keys(struct loader *l)
{
    struct rf_gguf_string arch = {0};
    if (!rf_gguf_get_string(l->g, "general.architecture", &arch) ||
        !rf_gguf_string_eq(arch, "qwen4exp")) {
        fail(l, "not a qwen4exp model");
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
        expect_uint(l, fixed[i].key, fixed[i].value);
    }
}

static void check_architecture(struct loader *l)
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
        expect_uint(l, fixed[i].key, fixed[i].value);
    }
    struct rf_qwen4_model *m = l->m;
    m->rms_eps = hparam_float(l, "attention.layer_norm_rms_epsilon");
    m->rope_base = hparam_float(l, "rope.freq_base");

    uint64_t recurrent[RF_QWEN4_LAYERS] = {0};
    uint64_t compress[RF_QWEN4_LAYERS] = {0};
    read_array(l, "attention.recurrent_layers", RF_QWEN4_LAYERS, recurrent);
    read_array(l, "attention.compress_ratios", RF_QWEN4_LAYERS, compress);
    for (uint32_t i = 0; i < RF_QWEN4_LAYERS && l->ok; i++) {
        const bool attention = i % RF_QWEN4_ATTENTION_EVERY == RF_QWEN4_ATTENTION_EVERY - 1;
        if (recurrent[i] != (attention ? 0U : 1U) ||
            compress[i] != (attention ? RF_QWEN4_COMPRESS : 0U)) {
            fail(l, "layer %u is not laid out as rifosh expects", i);
        }
        m->layers[i].attention = attention;
    }
    /* imrope sections: for text every position component is the same, so this is NEOX rope
     * on the first RF_QWEN4_ROPE_DIMS dims; the sections only need to cover them */
    uint64_t sections[4] = {0};
    read_array(l, "rope.dimension_sections", 4, sections);
    if (l->ok && sections[0] + sections[1] + sections[2] + sections[3] != RF_QWEN4_ROPE_DIMS / 2) {
        fail(l, "rope sections do not cover the rotated dims");
    }

    uint64_t ple_layers[1] = {0};
    read_array(l, "ple.layers", 1, ple_layers);
    if (l->ok && ple_layers[0] != RF_QWEN4_PLE_LAYER) {
        fail(l, "the PLE is not at layer %d", RF_QWEN4_PLE_LAYER);
    }
    read_array(l, "ple.layer_multipliers", RF_QWEN4_PLE_NGRAM, m->ple_multipliers);
    read_array(l, "ple.head_offsets", RF_QWEN4_PLE_HEADS, m->ple_offsets);
    read_array(l, "ple.head_vocab_sizes", RF_QWEN4_PLE_HEADS, m->ple_vocab);
    uint64_t eos = 0;
    if (!rf_gguf_get_uint(l->g, "qwen4exp.ple.eos_token_id", &eos) || eos >= RF_QWEN4_VOCAB) {
        fail(l, "key qwen4exp.ple.eos_token_id is missing or out of range");
    }
    m->ple_eos = (int32_t)eos;
}

static void load_hc(struct loader *l, const char *prefix, bool inject, struct rf_qwen4_hc *hc)
{
    char name[96];
    (void)snprintf(name, sizeof name, "%s_norm.weight", prefix);
    hc->norm = vector(l, name, RF_QWEN4_HC_WIDTH, 1);
    (void)snprintf(name, sizeof name, inject ? "%s_down_inject.weight" : "%s_down.weight", prefix);
    hc->down = matrix(l, name, RF_QWEN4_HC_WIDTH, RF_QWEN4_HC_RANK + (inject ? RF_QWEN4_HC : 0), 1);
    (void)snprintf(name, sizeof name, "%s_up.weight", prefix);
    hc->up = matrix(l, name, RF_QWEN4_HC_RANK, RF_QWEN4_HC_WIDTH, 1);
}

static void load_deltanet(struct loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->qkv_gate = matrix(l, NAME("attn_qkv_gate.weight"), RF_QWEN4_HIDDEN,
                         RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER, 1);
    y->beta_alpha = matrix(l, NAME("ssm_beta_alpha.weight"), RF_QWEN4_HIDDEN,
                           (uint64_t)2 * RF_QWEN4_SSM_V_HEADS, 1);
    y->ssm_a = vector(l, NAME("ssm_a"), RF_QWEN4_SSM_V_HEADS, 1);
    y->ssm_dt = vector(l, NAME("ssm_dt.bias"), RF_QWEN4_SSM_V_HEADS, 1);
    y->ssm_conv = vector(l, NAME("ssm_conv1d.weight"), RF_QWEN4_SSM_CONV, RF_QWEN4_SSM_QKV);
    y->ssm_norm = vector(l, NAME("ssm_norm.weight"), RF_QWEN4_SSM_DIM, 1);
    y->ssm_out = matrix(l, NAME("ssm_out.weight"), RF_QWEN4_SSM_INNER, RF_QWEN4_HIDDEN, 1);
#undef NAME
}

static void load_attention(struct loader *l, uint32_t i, struct rf_qwen4_layer *y)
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
    y->q_norm = vector(l, NAME("attn_q_norm.weight"), RF_QWEN4_HEAD_DIM, 1);
    y->k_norm = vector(l, NAME("attn_k_norm.weight"), RF_QWEN4_HEAD_DIM, 1);
    y->index_q = matrix(l, NAME("indexer.q_proj.weight"), RF_QWEN4_HIDDEN,
                        (uint64_t)RF_QWEN4_INDEXER_HEADS * RF_QWEN4_INDEXER_DIM, 1);
    y->index_k = matrix(l, NAME("indexer.k_proj.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_INDEXER_DIM, 1);
    y->index_q_norm = vector(l, NAME("indexer.q_norm.weight"), RF_QWEN4_INDEXER_DIM, 1);
    y->index_k_norm = vector(l, NAME("indexer.k_norm.weight"), RF_QWEN4_INDEXER_DIM, 1);
#undef NAME
}

static void load_ffn(struct loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->router = matrix(l, NAME("ffn_gate_inp.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_EXPERTS, 1);
    if (l->ok && y->router.type != RF_F32) {
        fail(l, "%s is not f32", name);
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
    y->shared_router = vector(l, NAME("ffn_gate_inp_shexp.weight"), RF_QWEN4_HIDDEN, 1);
    if (l->ok && (y->gate_exps.type == RF_F32 || y->gate_exps.type == RF_BF16 ||
                  y->up_exps.type != y->gate_exps.type || y->down_exps.type == RF_F32 ||
                  y->down_exps.type == RF_BF16)) {
        fail(l, "layer %u's experts are not quantized as rifosh expects", i);
    }
#undef NAME
}

static void load_ple(struct loader *l, uint32_t i, struct rf_qwen4_layer *y)
{
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "blk.%u." suffix, i), name)
    y->ple_key = matrix(l, NAME("ple_key.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_HC_WIDTH, 1);
    y->ple_value = matrix(l, NAME("ple_value.weight"), RF_QWEN4_HIDDEN, RF_QWEN4_HIDDEN, 1);
    y->ple_norm_key = vector(l, NAME("ple_norm_key.weight"), RF_QWEN4_HC_WIDTH, 1);
    y->ple_norm_query = vector(l, NAME("ple_norm_query.weight"), RF_QWEN4_HC_WIDTH, 1);
    y->ple_norm_conv = vector(l, NAME("ple_norm_conv.weight"), RF_QWEN4_HC_WIDTH, 1);
    /* [4, 8192], or [4, 1, 8192] as the converter may write it */
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, NAME("ple_conv1d.weight"));
    if (t == nullptr || t->type != RF_BF16 || t->ne[0] != RF_QWEN4_PLE_CONV ||
        t->ne[1] * t->ne[2] * t->ne[3] != RF_QWEN4_HC_WIDTH ||
        (t->ne[1] != 1 && t->ne[1] != RF_QWEN4_HC_WIDTH)) {
        fail(l, "tensor %s is missing or not bf16 [4, 8192]", name);
        return;
    }
    y->ple_conv = device_data(l, t);
#undef NAME
}

static void load_tensors(struct loader *l)
{
    struct rf_qwen4_model *m = l->m;
    const uint64_t embd_ne[2] = {RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB};
    const struct rf_gguf_tensor *embd = find(l, "token_embd.weight", 2, embd_ne);
    if (embd != nullptr && embd->type != RF_Q4_K) {
        fail(l, "token_embd.weight is not q4_K");
    }
    const struct rf_gguf_tensor *ple = rf_gguf_find_tensor(l->g, "per_layer_token_embd.weight");
    if (ple == nullptr || ple->ndim != 2 || ple->ne[0] != RF_QWEN4_PLE_DIM ||
        ple->type != RF_Q5_0) {
        fail(l, "per_layer_token_embd.weight is missing or not q5_0 rows of %d", RF_QWEN4_PLE_DIM);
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
        fail(l, "per_layer_token_embd.weight has more rows than rifosh addresses");
    }
    for (uint32_t h = 0; h < RF_QWEN4_PLE_HEADS; h++) {
        /* (the file's numbers: their sum may not fit) */
        if (m->ple_vocab[h] == 0 || m->ple_vocab[h] > m->ple_rows ||
            m->ple_offsets[h] > m->ple_rows - m->ple_vocab[h]) {
            fail(l, "PLE head %u reaches past the table", h);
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

/* Copies the file's data section to the device, without the host tensors, from the mapping:
 * into l->device and *size. */
static bool upload(struct loader *l, size_t *size)
{
    const struct rf_gguf *g = l->g;
    const size_t total = data_size(g);
    *size = total;
    for (size_t i = 0; i < HOST_TENSORS; i++) {
        *size -= host_extent(l, i);
    }
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, *size))) {
        fail(l, "cannot allocate %zu bytes of device memory", *size);
        return false;
    }
    l->device = device;
    const size_t piece = (size_t)256 << 20;
    size_t to = 0;
    for (size_t from = 0; from < total;) {
        /* the next host tensor at or after `from`, if any: copy up to it, then jump over it */
        size_t end = total;
        size_t skip = 0;
        for (size_t i = 0; i < HOST_TENSORS; i++) {
            if (l->host[i]->offset >= from && l->host[i]->offset < end) {
                end = l->host[i]->offset;
                skip = host_extent(l, i);
            }
        }
        while (from < end) {
            const size_t n = end - from < piece ? end - from : piece;
            if (!RF_HIP_CHECK(
                    hipMemcpy(l->device + to, g->data + from, n, hipMemcpyHostToDevice))) {
                fail(l, "copying the weights to the device failed");
                return false;
            }
            from += n;
            to += n;
        }
        from += skip;
    }
    return true;
}

enum {
    ROUTER_ROWS = RF_QWEN4_EXPERTS + 1, /* and the shared expert's gate row */
    ROUTER_WEIGHTS = ROUTER_ROWS * RF_QWEN4_HIDDEN
};

/* n F32 weights as BF16 into out; false if one of them is not a BF16 value. */
static bool as_bf16(const uint8_t *f32, size_t n, uint16_t *out)
{
    bool exact = true;
    for (size_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, f32 + i * sizeof bits, sizeof bits);
        exact = exact && (bits & 0xFFFFU) == 0;
        out[i] = (uint16_t)(bits >> 16);
    }
    return exact;
}

/*
 * The routers of `count` layers from `first`, and their shared experts' gate rows, as BF16 on
 * the device (rf_qwen4_layer.router_bf16): a decoded token reads them in every layer, and the
 * files' F32 are BF16 values. A layer with a weight that is not keeps its F32. *device is the
 * allocation, null when no layer has one.
 */
static void narrow_routers(struct loader *l, uint32_t first, uint32_t count, uint16_t **device)
{
    const size_t layer_bytes = (size_t)ROUTER_WEIGHTS * sizeof(uint16_t);
    uint16_t *host = malloc(count * layer_bytes);
    if (host == nullptr) {
        fail(l, "out of memory");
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
        is_narrow[i] = router != nullptr && shared != nullptr &&
                       as_bf16(router->data, router_weights, to) &&
                       as_bf16(shared->data, RF_QWEN4_HIDDEN, to + router_weights);
        narrow += is_narrow[i] ? 1 : 0;
    }
    void *copy = nullptr;
    if (narrow > 0 &&
        (!RF_HIP_CHECK(hipMalloc(&copy, narrow * layer_bytes)) ||
         !RF_HIP_CHECK(hipMemcpy(copy, host, narrow * layer_bytes, hipMemcpyHostToDevice)))) {
        fail(l, "cannot copy the routers to the device");
    }
    *device = copy; /* (the model's, to free, also when the copy failed) */
    for (uint32_t i = 0, at = 0; i < count && l->ok; i++) {
        if (is_narrow[i]) {
            l->m->layers[first + i].router_bf16 = *device + (size_t)at * ROUTER_WEIGHTS;
            at++;
        }
    }
    free(host);
}

bool rf_qwen4_load(const char *path, struct rf_qwen4_model **out, char *error, size_t error_size)
{
    struct rf_qwen4_model *m = calloc(1, sizeof *m);
    if (m == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct loader l = {.m = m, .g = &m->gguf, .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &m->gguf, error, error_size)) {
        free(m);
        return false;
    }
    check_architecture(&l);
    /* Every tensor is looked up twice: before the copy, so that a wrong file fails fast, and
     * after it, when the device pointers exist. */
    if (l.ok) {
        load_tensors(&l);
    }
    if (l.ok && upload(&l, &m->device_size)) {
        load_tensors(&l);
    }
    m->device = l.device;
    if (l.ok) {
        narrow_routers(&l, 0, RF_QWEN4_LAYERS, &m->routers_bf16);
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

static void check_mtp_architecture(struct loader *l)
{
    check_shared_keys(l);
    expect_uint(l, "block_count", RF_QWEN4_LAYERS + 1);
    expect_uint(l, "nextn_predict_layers", 1);
    uint64_t recurrent[RF_QWEN4_LAYERS + 1] = {0};
    uint64_t compress[RF_QWEN4_LAYERS + 1] = {0};
    read_array(l, "attention.recurrent_layers", RF_QWEN4_LAYERS + 1, recurrent);
    read_array(l, "attention.compress_ratios", RF_QWEN4_LAYERS + 1, compress);
    if (l->ok &&
        (recurrent[RF_QWEN4_MTP_LAYER] != 0 || compress[RF_QWEN4_MTP_LAYER] != RF_QWEN4_COMPRESS)) {
        fail(l, "the drafter's layer is not attention as rifosh expects");
    }
    const float eps = hparam_float(l, "attention.layer_norm_rms_epsilon");
    const float base = hparam_float(l, "rope.freq_base");
    if (l->ok && (!same_float(eps, l->m->rms_eps) || !same_float(base, l->m->rope_base))) {
        fail(l, "the drafter's norm epsilon or rope base is not the model's");
    }
}

static void load_mtp_tensors(struct loader *l)
{
    struct rf_qwen4_model *m = l->m;
    const uint64_t embd_ne[2] = {RF_QWEN4_HIDDEN, RF_QWEN4_VOCAB};
    const struct rf_gguf_tensor *embd = find(l, "token_embd.weight", 2, embd_ne);
    const struct rf_gguf_tensor *out = find(l, "output.weight", 2, embd_ne);
    if (!l->ok || embd == nullptr || out == nullptr) {
        return;
    }
    if (embd->type != RF_Q4_K || out->type != m->output.type) {
        fail(l, "the drafter's token_embd.weight or output.weight is not the model's type");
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
    d->enorm = vector(l, NAME("enorm.weight"), RF_QWEN4_HIDDEN, 1);
    d->hnorm = vector(l, NAME("hnorm.weight"), RF_QWEN4_HC_WIDTH, 1);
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

bool rf_qwen4_load_mtp(struct rf_qwen4_model *m, const char *path, char *error, size_t error_size)
{
    if (m->mtp != nullptr) {
        (void)snprintf(error, error_size, "a drafter is loaded already");
        return false;
    }
    m->mtp = calloc(1, sizeof *m->mtp);
    if (m->mtp == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    struct loader l = {
        .m = m, .g = &m->mtp->gguf, .error = error, .error_size = error_size, .ok = true};
    if (!rf_gguf_open(path, &m->mtp->gguf, error, error_size)) {
        free(m->mtp);
        m->mtp = nullptr;
        return false;
    }
    check_mtp_architecture(&l);
    if (l.ok) {
        load_mtp_tensors(&l);
    }
    if (l.ok && upload(&l, &m->mtp->device_size)) {
        load_mtp_tensors(&l);
    }
    m->mtp->device = l.device;
    if (l.ok) {
        narrow_routers(&l, RF_QWEN4_MTP_LAYER, 1, &m->mtp->router_bf16);
    }
    if (!l.ok) {
        free_mtp(m);
        return false;
    }
    return true;
}

void rf_qwen4_free(struct rf_qwen4_model *model)
{
    if (model == nullptr) {
        return;
    }
    free_mtp(model);
    if (model->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->device));
    }
    if (model->routers_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(model->routers_bf16));
    }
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

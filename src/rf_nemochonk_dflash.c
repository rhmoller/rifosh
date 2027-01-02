#include "rf_nemochonk_dflash.h"

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_json.h"
#include "rf_nemochonk.h"
#include "rf_quant.h"
#include "rf_safetensors.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(RF_NEMOCHONK_DFLASH_COEF == 1536);

struct df_loader {
    const struct rf_safetensors *st;
    uint8_t *host_stage;
    uint8_t *device;
    size_t used;
    char *error;
    size_t error_size;
    bool ok;
};

[[gnu::format(printf, 2, 3)]] static void fail(struct df_loader *l, const char *fmt, ...)
{
    if (!l->ok) {
        return;
    }
    l->ok = false;
    if (l->error == nullptr || l->error_size == 0) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(l->error, l->error_size, fmt, args);
    va_end(args);
}

static size_t align256(size_t n)
{
    return (n + 255U) & ~(size_t)255U;
}

static float bf16_to_f32(uint16_t b)
{
    const uint32_t bits = (uint32_t)b << 16U;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static const struct rf_st_tensor *find_bf16(struct df_loader *l, const char *name, uint32_t ndim,
                                            const uint64_t *shape)
{
    if (!l->ok) {
        return nullptr;
    }
    const struct rf_st_tensor *t = rf_st_find(l->st, name);
    if (t == nullptr) {
        fail(l, "dflash2: missing tensor %s", name);
        return nullptr;
    }
    if (t->dtype != RF_ST_BF16) {
        fail(l, "dflash2: tensor %s is not BF16", name);
        return nullptr;
    }
    if (t->ndim != ndim) {
        fail(l, "dflash2: tensor %s has %u dims, expected %u", name, t->ndim, ndim);
        return nullptr;
    }
    for (uint32_t i = 0; i < ndim; i++) {
        if (t->shape[i] != shape[i]) {
            fail(l, "dflash2: tensor %s shape[%u] is %llu, expected %llu", name, i,
                 (unsigned long long)t->shape[i], (unsigned long long)shape[i]);
            return nullptr;
        }
    }
    return t;
}

static int8_t clamp_i8(float x)
{
    const float r = rintf(x);
    if (r > 127.0f) {
        return 127;
    }
    if (r < -127.0f) {
        return -127;
    }
    return (int8_t)(int)r;
}

static void quantize_bf16_to_q8_0(const uint8_t *src, uint8_t *dst, size_t blocks)
{
    for (size_t b = 0; b < blocks; b++) {
        float vals[32];
        float amax = 0.0f;
        for (size_t i = 0; i < 32; i++) {
            uint16_t raw = 0;
            memcpy(&raw, src + (b * 32U + i) * sizeof(uint16_t), sizeof raw);
            const float v = bf16_to_f32(raw);
            vals[i] = v;
            const float a = fabsf(v);
            if (a > amax) {
                amax = a;
            }
        }
        const uint16_t dh = rf_float_to_half(amax / 127.0f);
        const float ds = rf_half_to_float(dh);
        const float inv = ds > 0.0f ? 1.0f / ds : 0.0f;
        uint8_t *blk = dst + b * 34U;
        memcpy(blk, &dh, sizeof dh);
        for (size_t i = 0; i < 32; i++) {
            blk[2U + i] = (uint8_t)clamp_i8(vals[i] * inv);
        }
    }
}

static float ue4m3_half_val(uint8_t x)
{
    if (x == 0 || x == 0x7FU) {
        return 0.0f;
    }
    const uint32_t u = x & 0x7FU;
    if (u < 8U) {
        return (float)u * (1.0f / 1024.0f);
    }
    const uint32_t bits = (u << 20) + (119U << 23);
    float d = 0.0f;
    memcpy(&d, &bits, sizeof d);
    return d;
}

static uint8_t float_to_ue4m3_half(float target)
{
    if (!(target > 0.0f)) {
        return 0;
    }
    if (target >= 224.0f) {
        return 0x7EU;
    }
    uint8_t lo = 1U;
    uint8_t hi = 0x7EU;
    while (lo < hi) {
        const uint8_t mid = (uint8_t)(((unsigned)lo + (unsigned)hi) >> 1U);
        if (ue4m3_half_val(mid) < target) {
            lo = (uint8_t)(mid + 1U);
        } else {
            hi = mid;
        }
    }
    if (lo > 1U) {
        const float v_hi = ue4m3_half_val(lo);
        const float v_lo = ue4m3_half_val((uint8_t)(lo - 1U));
        if (target - v_lo < v_hi - target) {
            return (uint8_t)(lo - 1U);
        }
    }
    return lo;
}

static uint8_t quantize_e2m1_doubled(float x)
{
    const uint8_t sign = x < 0.0f ? 8U : 0U;
    const float a = fabsf(x);
    uint8_t code = 7U;
    if (a < 0.5f) {
        code = 0U;
    } else if (a < 1.5f) {
        code = 1U;
    } else if (a < 2.5f) {
        code = 2U;
    } else if (a < 3.5f) {
        code = 3U;
    } else if (a < 5.0f) {
        code = 4U;
    } else if (a < 7.0f) {
        code = 5U;
    } else if (a < 10.0f) {
        code = 6U;
    }
    return (uint8_t)(sign | code);
}

static float quantize_bf16_to_nvfp4(const uint8_t *src, uint8_t *dst, size_t n_elems)
{
    float tensor_amax = 0.0f;
    for (size_t i = 0; i < n_elems; i++) {
        uint16_t raw = 0;
        memcpy(&raw, src + i * sizeof(uint16_t), sizeof raw);
        const float a = fabsf(bf16_to_f32(raw));
        if (a > tensor_amax) {
            tensor_amax = a;
        }
    }
    /* Keep peak unscaled weight <= 192 (sub-block scale <= 16.0, well inside normal UE4M3
     * [0.0078..224] and FP16 dynamic range) while preserving full 3-bit scale mantissa. */
    const float tensor_scale = tensor_amax > 0.0f ? tensor_amax / 192.0f : 1.0f;
    const float inv_tensor = 1.0f / tensor_scale;
    const size_t blocks = n_elems / 64U;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *blk = dst + b * 36U;
        uint8_t *qs = blk + 4U;
        for (size_t s = 0; s < 4U; s++) {
            float vals[16];
            float amax = 0.0f;
            const size_t base = b * 64U + s * 16U;
            for (size_t i = 0; i < 16U; i++) {
                uint16_t raw = 0;
                memcpy(&raw, src + (base + i) * sizeof(uint16_t), sizeof raw);
                const float v = bf16_to_f32(raw) * inv_tensor;
                vals[i] = v;
                const float a = fabsf(v);
                if (a > amax) {
                    amax = a;
                }
            }
            const uint8_t sc = float_to_ue4m3_half(amax / 12.0f);
            blk[s] = sc;
            const float d = ue4m3_half_val(sc);
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t *sq = qs + s * 8U;
            for (size_t j = 0; j < 8U; j++) {
                const uint8_t lo = quantize_e2m1_doubled(vals[j] * inv);
                const uint8_t hi = quantize_e2m1_doubled(vals[8U + j] * inv);
                sq[j] = (uint8_t)(lo | (uint8_t)(hi << 4U));
            }
        }
    }
    return tensor_scale;
}

/* Quantizes a BF16 2D weight matrix [rows, k] (k % 32 == 0) to Q8_0 on load. */
static struct rf_dflash_mat stage_bf16_matrix_q8(struct df_loader *l, const char *name, uint64_t k,
                                                 uint64_t rows)
{
    const uint64_t shape[2] = {rows, k};
    const struct rf_st_tensor *t = find_bf16(l, name, 2, shape);
    if (t == nullptr) {
        return (struct rf_dflash_mat){0};
    }
    if (k % 32 != 0) {
        fail(l, "dflash2: tensor %s k=%llu not a multiple of 32", name, (unsigned long long)k);
        return (struct rf_dflash_mat){0};
    }
    const size_t blocks = ((size_t)rows * (size_t)k) / 32U;
    const size_t off = align256(l->used);
    l->used = off + blocks * 34U;
    if (l->host_stage != nullptr) {
        quantize_bf16_to_q8_0(t->data, l->host_stage + off, blocks);
    }
    return (struct rf_dflash_mat){
        .w = {.data = l->device != nullptr ? l->device + off : nullptr,
              .type = RF_Q8_0,
              .rows = (uint32_t)rows,
              .k = (uint32_t)k},
        .scale = 0.0f,
    };
}

/* Quantizes a BF16 2D weight matrix [rows, k] (k % 256 == 0) to per-tensor-scaled NVFP4
 * (4.5 bpw, cutting DFlash2's 5-layer draft traffic nearly in half vs Q8_0). */
static struct rf_dflash_mat stage_bf16_matrix(struct df_loader *l, const char *name, uint64_t k,
                                              uint64_t rows)
{
    const uint64_t shape[2] = {rows, k};
    const struct rf_st_tensor *t = find_bf16(l, name, 2, shape);
    if (t == nullptr) {
        return (struct rf_dflash_mat){0};
    }
    if (k % 256 != 0) {
        fail(l, "dflash2: tensor %s k=%llu not a multiple of 256", name, (unsigned long long)k);
        return (struct rf_dflash_mat){0};
    }
    const size_t n_elems = (size_t)rows * (size_t)k;
    const size_t blocks = n_elems / 64U;
    const size_t off = align256(l->used);
    l->used = off + blocks * 36U;
    float scale = 1.0f;
    if (l->host_stage != nullptr) {
        scale = quantize_bf16_to_nvfp4(t->data, l->host_stage + off, n_elems);
    }
    return (struct rf_dflash_mat){
        .w = {.data = l->device != nullptr ? l->device + off : nullptr,
              .type = RF_NVFP4,
              .rows = (uint32_t)rows,
              .k = (uint32_t)k},
        .scale = scale,
    };
}

/* Converts a BF16 tensor (1D norm or 3D conv base) to F32 in the device buffer. */
static const float *stage_f32_from_bf16(struct df_loader *l, const char *name, uint32_t ndim,
                                        const uint64_t *shape)
{
    const struct rf_st_tensor *t = find_bf16(l, name, ndim, shape);
    if (t == nullptr) {
        return nullptr;
    }
    size_t count = 1;
    for (uint32_t i = 0; i < ndim; i++) {
        count *= (size_t)shape[i];
    }
    const size_t off = align256(l->used);
    const size_t bytes = count * sizeof(float);
    l->used = off + bytes;
    if (l->host_stage != nullptr) {
        float *dst = (float *)(void *)(l->host_stage + off);
        for (size_t i = 0; i < count; i++) {
            uint16_t b = 0;
            memcpy(&b, t->data + i * sizeof(uint16_t), sizeof b);
            dst[i] = bf16_to_f32(b);
        }
    }
    return l->device != nullptr ? (const float *)(const void *)(l->device + off) : nullptr;
}

static const float *stage_vec(struct df_loader *l, const char *name, uint64_t n)
{
    const uint64_t shape[1] = {n};
    return stage_f32_from_bf16(l, name, 1, shape);
}

static const float *stage_conv_base(struct df_loader *l, const char *name)
{
    const uint64_t shape[3] = {2, RF_NEMOCHONK_DFLASH_TAPS, RF_NEMOCHONK_HIDDEN};
    return stage_f32_from_bf16(l, name, 3, shape);
}

static bool json_expect_int(const struct rf_json *obj, const char *key, int64_t want, char *error,
                            size_t error_size)
{
    const struct rf_json *v = rf_json_get(obj, key);
    if (v == nullptr || v->type != RF_JSON_NUMBER || (int64_t)v->number != want) {
        (void)snprintf(error, error_size, "dflash2 config.json: %s expected %lld", key,
                       (long long)want);
        return false;
    }
    return true;
}

static bool parse_root_dims(const struct rf_json *root, char *error, size_t error_size)
{
    if (root == nullptr || root->type != RF_JSON_OBJECT) {
        (void)snprintf(error, error_size, "dflash2 config.json: root is not an object");
        return false;
    }
    const struct rf_json *archs = rf_json_get(root, "architectures");
    if (archs == nullptr || archs->type != RF_JSON_ARRAY || archs->first == nullptr ||
        archs->first->type != RF_JSON_STRING ||
        strcmp(archs->first->text, "DFlash2DraftModel") != 0) {
        (void)snprintf(error, error_size,
                       "dflash2 config.json: architecture is not DFlash2DraftModel");
        return false;
    }
    static const struct {
        const char *key;
        int64_t want;
    } dims[] = {
        {"hidden_size", RF_NEMOCHONK_HIDDEN},
        {"intermediate_size", RF_NEMOCHONK_DFLASH_FF},
        {"num_hidden_layers", RF_NEMOCHONK_DFLASH_LAYERS},
        {"num_attention_heads", RF_NEMOCHONK_DFLASH_HEADS},
        {"num_key_value_heads", RF_NEMOCHONK_DFLASH_KV_HEADS},
        {"head_dim", RF_NEMOCHONK_DFLASH_HEAD_DIM},
        {"vocab_size", RF_NEMOCHONK_VOCAB},
        {"sliding_window", RF_NEMOCHONK_DFLASH_WINDOW},
    };
    for (size_t i = 0; i < sizeof dims / sizeof dims[0]; i++) {
        if (!json_expect_int(root, dims[i].key, dims[i].want, error, error_size)) {
            return false;
        }
    }
    return true;
}

static bool parse_target_layers(const struct rf_json *df, struct rf_nemochonk_dflash *d,
                                char *error, size_t error_size)
{
    const struct rf_json *tids = rf_json_get(df, "target_layer_ids");
    if (tids == nullptr || tids->type != RF_JSON_ARRAY ||
        tids->count != RF_NEMOCHONK_DFLASH_TARGETS) {
        (void)snprintf(error, error_size, "dflash2 config.json: invalid target_layer_ids");
        return false;
    }
    size_t i = 0;
    for (const struct rf_json *it = tids->first; it != nullptr; it = it->next, i++) {
        if (it->type != RF_JSON_NUMBER || it->number < 0.0 ||
            it->number >= (double)RF_NEMOCHONK_LAYERS) {
            (void)snprintf(error, error_size, "dflash2 config.json: bad target layer");
            return false;
        }
        const uint32_t lid = (uint32_t)it->number;
        if (i > 0 && lid <= d->targets[i - 1]) {
            (void)snprintf(error, error_size,
                           "dflash2 config.json: target_layer_ids must be ascending");
            return false;
        }
        d->targets[i] = lid;
    }
    return true;
}

static bool parse_dflash_cfg(const struct rf_json *root, struct rf_nemochonk_dflash *d, char *error,
                             size_t error_size)
{
    const struct rf_json *df = rf_json_get(root, "dflash_config");
    if (df == nullptr || df->type != RF_JSON_OBJECT) {
        (void)snprintf(error, error_size, "dflash2 config.json: missing dflash_config");
        return false;
    }
    static const struct {
        const char *key;
        int64_t want;
    } fields[] = {
        {"block_size", RF_NEMOCHONK_DFLASH_BLOCK},
        {"conv_kernel_size", RF_NEMOCHONK_DFLASH_TAPS},
        {"conv_group_size", RF_NEMOCHONK_DFLASH_GROUP},
        {"selector_rank", RF_NEMOCHONK_DFLASH_RANK},
        {"selector_top_k", RF_NEMOCHONK_DFLASH_TOP_K},
    };
    for (size_t i = 0; i < sizeof fields / sizeof fields[0]; i++) {
        if (!json_expect_int(df, fields[i].key, fields[i].want, error, error_size)) {
            return false;
        }
    }
    const struct rf_json *tap = rf_json_get(df, "tap_mode");
    if (tap == nullptr || tap->type != RF_JSON_STRING || strcmp(tap->text, "block_readout") != 0) {
        (void)snprintf(error, error_size, "dflash2 config.json: tap_mode must be block_readout");
        return false;
    }
    const struct rf_json *mask = rf_json_get(df, "mask_token_id");
    if (mask == nullptr || mask->type != RF_JSON_NUMBER || mask->number < 0.0 ||
        mask->number >= (double)RF_NEMOCHONK_VOCAB) {
        (void)snprintf(error, error_size, "dflash2 config.json: invalid mask_token_id");
        return false;
    }
    d->mask_token = (int32_t)mask->number;
    return parse_target_layers(df, d, error, error_size);
}

static void parse_rope_and_norm(const struct rf_json *root, struct rf_nemochonk_dflash *d)
{
    const struct rf_json *eps = rf_json_get(root, "rms_norm_eps");
    const struct rf_json *theta = rf_json_get(root, "rope_theta");
    d->rms_eps = (eps != nullptr && eps->type == RF_JSON_NUMBER) ? (float)eps->number : 1e-6f;
    d->rope_base =
        (theta != nullptr && theta->type == RF_JSON_NUMBER) ? (float)theta->number : 10000.0f;
    const struct rf_json *norope = rf_json_get(root, "no_rope_layers");
    if (norope == nullptr || norope->type != RF_JSON_ARRAY) {
        return;
    }
    for (const struct rf_json *it = norope->first; it != nullptr; it = it->next) {
        if (it->type == RF_JSON_NUMBER) {
            const int64_t idx = (int64_t)it->number;
            if (idx >= 0 && idx < RF_NEMOCHONK_DFLASH_LAYERS) {
                d->layers[idx].no_rope = true;
            }
        }
    }
}

static bool parse_config(const char *dir, struct rf_nemochonk_dflash *d, char *error,
                         size_t error_size)
{
    char path[4096];
    const int n = snprintf(path, sizeof path, "%s/config.json", dir);
    if (n <= 0 || (size_t)n >= sizeof path) {
        (void)snprintf(error, error_size, "dflash2: path too long");
        return false;
    }
    uint8_t *raw = nullptr;
    size_t len = 0;
    if (!rf_read_file(path, &raw, &len)) {
        (void)snprintf(error, error_size, "dflash2: cannot read %s", path);
        return false;
    }
    struct rf_json_doc doc = {0};
    if (!rf_json_parse((const char *)raw, len, &doc, error, error_size)) {
        free(raw);
        return false;
    }
    free(raw);
    const bool ok = parse_root_dims(doc.root, error, error_size) &&
                    parse_dflash_cfg(doc.root, d, error, error_size);
    if (ok) {
        parse_rope_and_norm(doc.root, d);
    }
    rf_json_free(&doc);
    return ok;
}

static void load_layer(struct df_loader *l, uint32_t i, struct rf_nemochonk_dflash_layer *y)
{
    enum {
        H = RF_NEMOCHONK_HIDDEN,
        DIM = RF_NEMOCHONK_DFLASH_HEAD_DIM,
        Q = RF_NEMOCHONK_DFLASH_Q,
        KV = RF_NEMOCHONK_DFLASH_KV,
        FF = RF_NEMOCHONK_DFLASH_FF,
        COEF = RF_NEMOCHONK_DFLASH_COEF
    };
    char name[96];
#define NAME(suffix) ((void)snprintf(name, sizeof name, "layers.%u." suffix, i), name)
    y->attn_norm = stage_vec(l, NAME("input_layernorm.weight"), H);
    y->ffn_norm = stage_vec(l, NAME("post_attention_layernorm.weight"), H);
    y->q_norm = stage_vec(l, NAME("self_attn.q_norm.weight"), DIM);
    y->k_norm = stage_vec(l, NAME("self_attn.k_norm.weight"), DIM);
    y->q = stage_bf16_matrix(l, NAME("self_attn.q_proj.weight"), H, Q);
    y->k = stage_bf16_matrix(l, NAME("self_attn.k_proj.weight"), H, KV);
    y->v = stage_bf16_matrix(l, NAME("self_attn.v_proj.weight"), H, KV);
    y->o = stage_bf16_matrix(l, NAME("self_attn.o_proj.weight"), Q, H);
    y->gate = stage_bf16_matrix(l, NAME("mlp.gate_proj.weight"), H, FF);
    y->up = stage_bf16_matrix(l, NAME("mlp.up_proj.weight"), H, FF);
    y->down = stage_bf16_matrix(l, NAME("mlp.down_proj.weight"), FF, H);
    y->attn_conv = stage_bf16_matrix(l, NAME("attention_conv.kernel_projection.weight"), H, COEF);
    y->ffn_conv = stage_bf16_matrix(l, NAME("mlp_conv.kernel_projection.weight"), H, COEF);
    y->attn_conv_base = stage_conv_base(l, NAME("attention_conv.base_kernel"));
    y->ffn_conv_base = stage_conv_base(l, NAME("mlp_conv.base_kernel"));
#undef NAME
}

static void load_all_tensors(struct df_loader *l, struct rf_nemochonk_dflash *d)
{
    const uint64_t cb_shape[2] = {RF_NEMOCHONK_VOCAB, RF_NEMOCHONK_DFLASH_RANK};
    const struct rf_st_tensor *prev =
        find_bf16(l, "candidate_selector.predecessor_codebook", 2, cb_shape);
    const struct rf_st_tensor *next =
        find_bf16(l, "candidate_selector.successor_codebook", 2, cb_shape);
    if (prev != nullptr && next != nullptr) {
        d->sel_prev = prev->data;
        d->sel_next = next->data;
        d->sel_type = RF_BF16;
    }
    d->fc = stage_bf16_matrix(l, "fc.weight", RF_NEMOCHONK_DFLASH_FEATURES, RF_NEMOCHONK_HIDDEN);
    d->enc_norm = stage_vec(l, "hidden_norm.weight", RF_NEMOCHONK_HIDDEN);
    d->out_norm = stage_vec(l, "norm.weight", RF_NEMOCHONK_HIDDEN);
    d->sel_hidden = stage_bf16_matrix_q8(l, "candidate_selector.hidden_projection.weight",
                                         RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_DFLASH_RANK);
    for (uint32_t i = 0; i < RF_NEMOCHONK_DFLASH_LAYERS && l->ok; i++) {
        load_layer(l, i, &d->layers[i]);
    }
}

void rf_nemochonk_dflash_free(struct rf_nemochonk_dflash *d)
{
    if (d == nullptr) {
        return;
    }
    if (d->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(d->device));
    }
    rf_st_free(&d->st);
    free(d);
}

bool rf_nemochonk_dflash_load(const char *dir, struct rf_nemochonk_dflash **out, char *error,
                              size_t error_size)
{
    *out = nullptr;
    if (!rf_gpu_available()) {
        (void)snprintf(error, error_size, "no GPU");
        return false;
    }
    struct rf_nemochonk_dflash *d = calloc(1, sizeof *d);
    if (d == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    if (!parse_config(dir, d, error, error_size) || !rf_st_open(dir, &d->st, error, error_size)) {
        rf_nemochonk_dflash_free(d);
        return false;
    }

    struct df_loader l = {.st = &d->st, .error = error, .error_size = error_size, .ok = true};
    load_all_tensors(&l, d);
    if (!l.ok) {
        rf_nemochonk_dflash_free(d);
        return false;
    }
    const size_t total = align256(l.used);
    uint8_t *host = malloc(total);
    if (host == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        rf_nemochonk_dflash_free(d);
        return false;
    }
    void *dev = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&dev, total))) {
        free(host);
        char detail[200];
        rf_gpu_alloc_error(total, detail, sizeof detail);
        (void)snprintf(error, error_size, "dflash2: %s", detail);
        rf_nemochonk_dflash_free(d);
        return false;
    }
    d->device = dev;
    d->device_size = total;

    l.used = 0;
    l.host_stage = host;
    l.device = d->device;
    load_all_tensors(&l, d);
    const bool copy_ok =
        l.ok && RF_HIP_CHECK(hipMemcpy(d->device, host, total, hipMemcpyHostToDevice));
    free(host);
    if (!copy_ok) {
        if (l.ok) {
            (void)snprintf(error, error_size, "dflash2: hipMemcpy failed");
        }
        rf_nemochonk_dflash_free(d);
        return false;
    }
    *out = d;
    return true;
}

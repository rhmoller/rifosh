/*
 * Qwen4 35B-A3B's vision encoder (rf_qwen4_vision.h): mmproj loader, 27-layer ViT with
 * two-frame temporal patch conv + bias, align-corners bilinear 48x48 learned position
 * embeddings, 2D NeoX vision M-RoPE, LayerNorm + bias, fused QKV with d_head=72 padded to 80,
 * tanh-GELU FFN, post_ln, and 4608->4608->2048 tanh-GELU MLP projector.
 */
#include "rf_qwen4_vision.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_vision_ops.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    VIT_DIM = RF_QWEN4_VIT_DIM,
    VIT_HEADS = RF_QWEN4_VIT_HEADS,
    VIT_HEAD_DIM = RF_QWEN4_VIT_HEAD_DIM,
    VIT_HEAD_PAD = RF_QWEN4_VIT_HEAD_PAD,
    VIT_ATTN_PAD = VIT_HEADS * VIT_HEAD_PAD, /* 1280 */
    VIT_FF = RF_QWEN4_VIT_FF,
    VIT_PATCH = RF_QWEN4_VIT_PATCH,
    VIT_MERGE = RF_QWEN4_VIT_MERGE,
    VIT_MERGE_DIM = RF_QWEN4_VIT_MERGE_DIM,
    VIT_PATCH_K = RF_QWEN4_VIT_PATCH_K,
    VIT_POS_SIDE = RF_QWEN4_VIT_POS_SIDE,
    VIT_POS_COUNT = VIT_POS_SIDE * VIT_POS_SIDE, /* 2304 */
    FFN_CHUNK = 16416,                           /* 342 * 48 */
};

/* -------------------------------------------------------------------- loader */

static bool bf16_only(enum rf_qtype type)
{
    return type == RF_BF16;
}

static uint16_t f32_to_bf16(float x)
{
    uint32_t u = 0;
    memcpy(&u, &x, sizeof u);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16) | 64U);
    }
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

static bool read_f32_array(struct rf_loader *l, const char *key, size_t n, float *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, key);
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.type != RF_GGUF_F32 ||
        kv->value.array.count != n) {
        rf_loader_fail(l, "key %s must be an array of %zu floats", key, n);
        return false;
    }
    memcpy(out, kv->value.array.data, n * sizeof *out);
    return true;
}

static void check_metadata(struct rf_loader *l, struct rf_qwen4_vision *v)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    struct rf_gguf_string proj = {0};
    const bool has_proj = rf_gguf_get_string(l->g, "clip.projector_type", &proj) ||
                          rf_gguf_get_string(l->g, "clip.vision.projector_type", &proj);
    if (!has_proj || !rf_gguf_string_eq(proj, "qwen3vl_merger")) {
        rf_loader_fail(l, "mmproj projector_type is not qwen3vl_merger");
        return;
    }
    const struct rf_gguf_kv *has_v = rf_gguf_find_kv(l->g, "clip.has_vision_encoder");
    if (has_v == nullptr || has_v->type != RF_GGUF_BOOL || has_v->value.u == 0) {
        rf_loader_fail(l, "mmproj has no vision encoder");
        return;
    }
    const struct rf_gguf_kv *use_gelu = rf_gguf_find_kv(l->g, "clip.use_gelu");
    if (use_gelu != nullptr && (use_gelu->type != RF_GGUF_BOOL || use_gelu->value.u == 0)) {
        rf_loader_fail(l, "mmproj clip.use_gelu must be true");
        return;
    }
    const struct rf_gguf_kv *ds = rf_gguf_find_kv(l->g, "clip.vision.is_deepstack_layers");
    if (ds != nullptr) {
        if (ds->type != RF_GGUF_ARRAY || ds->value.array.type != RF_GGUF_BOOL) {
            rf_loader_fail(l, "clip.vision.is_deepstack_layers must be a bool array");
            return;
        }
        const uint8_t *flags = ds->value.array.data;
        for (uint64_t i = 0; i < ds->value.array.count; i++) {
            if (flags[i] != 0) {
                rf_loader_fail(l, "deepstack vision layers are not supported");
                return;
            }
        }
    }
    static const struct {
        const char *key;
        uint64_t want;
    } fixed[] = {
        {"vision.projection_dim", RF_QWEN4_HIDDEN},  {"vision.patch_size", VIT_PATCH},
        {"vision.embedding_length", VIT_DIM},        {"vision.feed_forward_length", VIT_FF},
        {"vision.block_count", RF_QWEN4_VIT_LAYERS}, {"vision.attention.head_count", VIT_HEADS},
        {"vision.spatial_merge_size", VIT_MERGE},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].want);
    }
    v->eps = rf_loader_float(l, "vision.attention.layer_norm_epsilon");
    v->rope_theta = 10000.0f;
    (void)read_f32_array(l, "clip.vision.image_mean", 3, v->mean);
    (void)read_f32_array(l, "clip.vision.image_std", 3, v->std);
}

static void find_layer_tensors(struct rf_loader *l, struct rf_qwen4_vit_layer *y, uint32_t i)
{
    char name[96];
    (void)snprintf(name, sizeof name, "v.blk.%u.ln1.weight", i);
    y->ln1_w = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ln1.bias", i);
    y->ln1_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ln2.weight", i);
    y->ln2_w = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ln2.bias", i);
    y->ln2_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_qkv.weight", i);
    y->qkv = rf_loader_matrix(l, name, VIT_DIM, (uint64_t)3 * VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_qkv.bias", i);
    y->qkv_b = rf_loader_vector(l, name, (uint64_t)3 * VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_out.weight", i);
    y->o = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_out.bias", i);
    y->o_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ffn_up.weight", i);
    y->up = rf_loader_matrix(l, name, VIT_DIM, VIT_FF, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.ffn_up.bias", i);
    y->up_b = rf_loader_vector(l, name, VIT_FF, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ffn_down.weight", i);
    y->down = rf_loader_matrix(l, name, VIT_FF, VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.ffn_down.bias", i);
    y->down_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
}

struct host_tensors {
    const struct rf_gguf_tensor *patch0;
    const struct rf_gguf_tensor *patch1;
    const struct rf_gguf_tensor *pos;
};

static void find_tensors(struct rf_loader *l, struct rf_qwen4_vision *v, struct host_tensors *ht)
{
    const uint64_t patch_ne[4] = {VIT_PATCH, VIT_PATCH, 3, VIT_DIM};
    ht->patch0 = rf_loader_find(l, "v.patch_embd.weight", 4, patch_ne, false);
    if (l->ok && ht->patch0->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight must be F32");
    }
    ht->patch1 = rf_loader_find(l, "v.patch_embd.weight.1", 4, patch_ne, false);
    if (l->ok && ht->patch1->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight.1 must be F32");
    }
    const uint64_t pos_ne[2] = {VIT_DIM, VIT_POS_COUNT};
    ht->pos = rf_loader_find(l, "v.position_embd.weight", 2, pos_ne, false);
    if (l->ok && ht->pos->type != RF_F32) {
        rf_loader_fail(l, "v.position_embd.weight must be F32");
    }

    v->patch_bias = rf_loader_vector(l, "v.patch_embd.bias", VIT_DIM, 1, false);
    v->post_ln_w = rf_loader_vector(l, "v.post_ln.weight", VIT_DIM, 1, false);
    v->post_ln_b = rf_loader_vector(l, "v.post_ln.bias", VIT_DIM, 1, false);
    v->mm_0 = rf_loader_matrix(l, "mm.0.weight", VIT_MERGE_DIM, VIT_MERGE_DIM, 1, bf16_only);
    v->mm_0_b = rf_loader_vector(l, "mm.0.bias", VIT_MERGE_DIM, 1, false);
    v->mm_2 = rf_loader_matrix(l, "mm.2.weight", VIT_MERGE_DIM, RF_QWEN4_HIDDEN, 1, bf16_only);
    v->mm_2_b = rf_loader_vector(l, "mm.2.bias", RF_QWEN4_HIDDEN, 1, false);

    for (uint32_t i = 0; i < RF_QWEN4_VIT_LAYERS && l->ok; i++) {
        find_layer_tensors(l, &v->layers[i], i);
    }
}

/* Converts one F32 patch conv tensor (or the sum of two for still images) to BF16
 * [VIT_DIM x VIT_PATCH_K] on device. */
static uint8_t *upload_patch_bf16(struct rf_loader *l, const struct rf_gguf_tensor *t0,
                                  const struct rf_gguf_tensor *t1, const char *name)
{
    const size_t total = (size_t)VIT_DIM * VIT_PATCH_K;
    uint16_t *buf = malloc(total * sizeof *buf);
    if (buf == nullptr) {
        rf_loader_fail(l, "out of memory converting patch_embd");
        return nullptr;
    }
    for (size_t i = 0; i < total; i++) {
        float w0 = 0.0f;
        float w1 = 0.0f;
        memcpy(&w0, t0->data + i * sizeof w0, sizeof w0);
        if (t1 != nullptr) {
            memcpy(&w1, t1->data + i * sizeof w1, sizeof w1);
        }
        buf[i] = f32_to_bf16(w0 + w1);
    }
    uint8_t *dev = rf_loader_device_copy(l, buf, total * sizeof *buf, name);
    free(buf);
    return dev;
}

bool rf_qwen4_vision_load(const char *path, uint32_t max_tokens, struct rf_qwen4_vision **out,
                          char *error, size_t error_size)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    struct rf_qwen4_vision *v = calloc(1, sizeof *v);
    if (v == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    if (max_tokens == 0) {
        v->max_tokens = RF_QWEN4_VIT_DEFAULT_MAX_TOKENS;
    } else if (max_tokens < RF_QWEN4_VIT_MIN_TOKENS) {
        v->max_tokens = RF_QWEN4_VIT_MIN_TOKENS;
    } else if (max_tokens > RF_QWEN4_VIT_LIMIT_MAX_TOKENS) {
        v->max_tokens = RF_QWEN4_VIT_LIMIT_MAX_TOKENS;
    } else {
        v->max_tokens = max_tokens;
    }
    if (!rf_gguf_open(path, &v->gguf, error, error_size)) {
        free(v);
        return false;
    }
    struct rf_loader l = {
        .g = &v->gguf, .arch = "clip", .error = error, .error_size = error_size, .ok = true};
    check_metadata(&l, v);
    struct host_tensors ht = {0};
    if (l.ok) {
        find_tensors(&l, v, &ht);
    }
    if (l.ok) {
        l.host[0] = ht.patch0;
        l.host[1] = ht.patch1;
        l.host[2] = ht.pos;
        const size_t pos_elems = (size_t)VIT_POS_COUNT * VIT_DIM;
        v->pos_embd = malloc(pos_elems * sizeof *v->pos_embd);
        if (v->pos_embd == nullptr) {
            rf_loader_fail(&l, "out of memory copying position_embd");
        } else {
            memcpy(v->pos_embd, ht.pos->data, pos_elems * sizeof *v->pos_embd);
        }
    }
    if (l.ok && rf_loader_copy(&l, &v->device_size)) {
        v->device = l.device;
        find_tensors(&l, v, &ht);
        v->patch_bf16 = upload_patch_bf16(&l, ht.patch0, ht.patch1, "patch_embd");
        v->patch0_bf16 = upload_patch_bf16(&l, ht.patch0, nullptr, "patch_embd_0");
        v->patch1_bf16 = upload_patch_bf16(&l, ht.patch1, nullptr, "patch_embd_1");
    } else {
        v->device = l.device;
    }
    if (!l.ok) {
        rf_qwen4_vision_free(v);
        return false;
    }
    *out = v;
    return true;
}

void rf_qwen4_vision_free(struct rf_qwen4_vision *v)
{
    if (v == nullptr) {
        return;
    }
    if (v->patch1_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->patch1_bf16));
    }
    if (v->patch0_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->patch0_bf16));
    }
    if (v->patch_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->patch_bf16));
    }
    if (v->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->device));
    }
    free(v->pos_embd);
    rf_gguf_free(&v->gguf);
    free(v);
}

/* -------------------------------------------------------------------- encoder */

struct carve {
    uint8_t *base;
    size_t used;
};

static size_t align256(size_t n)
{
    return (n + 255U) & ~(size_t)255U;
}

static void *take(struct carve *c, size_t count, size_t elem)
{
    const size_t at = align256(c->used);
    c->used = at + count * elem;
    return c->base != nullptr ? c->base + at : nullptr;
}

/* Per-encode device workspace; attention QKV/padded buffers, FFN and projector share `stage`. */
struct vit_scratch {
    void *device;
    float *chw;
    float *resid; /* patches x VIT_DIM (in 2x2 spatial-block order) */
    float *work;  /* patches x VIT_DIM (pos_resized / O proj / FFN down / post_ln trace) */
    uint16_t *x16;
    void *stage;
    float *qkv;           /* inside stage: patches x 3 * VIT_DIM */
    uint16_t *q16;        /* inside stage: patches x VIT_ATTN_PAD */
    uint16_t *k16;        /* inside stage: patches x VIT_ATTN_PAD */
    uint16_t *v16;        /* inside stage: patches x VIT_ATTN_PAD */
    uint16_t *attn_pad16; /* inside stage (reuses qkv): patches x VIT_ATTN_PAD */
    float *ff_up;         /* inside stage: chunk x VIT_FF */
    uint16_t *ff16;       /* inside stage: chunk x VIT_FF */
    float *proj_f32;      /* inside stage: m_tokens x VIT_MERGE_DIM */
    int32_t *pos_y;       /* patches */
    int32_t *pos_x;       /* patches */
};

static void lay_out_scratch(struct vit_scratch *s, size_t chw_elems, uint32_t patches,
                            uint32_t m_tokens, struct carve *c)
{
    const size_t p = patches;
    const size_t chunk = p < FFN_CHUNK ? p : FFN_CHUNK;
    const size_t qkv_bytes = align256(p * 3 * VIT_DIM * sizeof(float));
    const size_t pad_bytes = align256(p * VIT_ATTN_PAD * sizeof(uint16_t));
    const size_t attn_stage = qkv_bytes + 3 * pad_bytes;
    const size_t ffn_stage =
        align256(chunk * VIT_FF * sizeof(float)) + align256(chunk * VIT_FF * sizeof(uint16_t));
    const size_t proj_stage = align256((size_t)m_tokens * VIT_MERGE_DIM * sizeof(float));
    size_t stage_bytes = attn_stage > ffn_stage ? attn_stage : ffn_stage;
    if (proj_stage > stage_bytes) {
        stage_bytes = proj_stage;
    }

    s->chw = take(c, chw_elems, sizeof(float));
    s->resid = take(c, p * VIT_DIM, sizeof(float));
    s->work = take(c, p * VIT_DIM, sizeof(float));
    s->x16 = take(c, p * VIT_DIM, sizeof(uint16_t));
    s->stage = take(c, stage_bytes, 1);
    s->pos_y = take(c, p, sizeof(int32_t));
    s->pos_x = take(c, p, sizeof(int32_t));
    if (s->stage != nullptr) {
        uint8_t *base = s->stage;
        s->qkv = (float *)(void *)base;
        s->attn_pad16 = (uint16_t *)(void *)base; /* safe: qkv is consumed before attention runs */
        s->q16 = (uint16_t *)(void *)(base + qkv_bytes);
        s->k16 = (uint16_t *)(void *)(base + qkv_bytes + pad_bytes);
        s->v16 = (uint16_t *)(void *)(base + qkv_bytes + 2 * pad_bytes);
        const size_t ff_step = align256(chunk * VIT_FF * sizeof(float));
        s->ff_up = (float *)(void *)base;
        s->ff16 = (uint16_t *)(void *)(base + ff_step);
        s->proj_f32 = (float *)(void *)base;
    }
}

static bool gemm_bf16(const uint8_t *w, const uint16_t *x16, float *y, uint16_t *y16,
                      const float *bias, uint32_t rows, uint32_t k, uint32_t tokens,
                      hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x16, .y = y, .rows = rows, .bias = bias, .y16 = y16};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

static bool gemm_bf16_in(const uint8_t *w, const uint16_t *x_bf16, float *y, const float *bias,
                         uint32_t rows, uint32_t k, uint32_t tokens, hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x_bf16, .y = y, .rows = rows, .bias = bias, .x_bf16 = true};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

static bool emit_trace(rf_qwen4_vision_trace_fn trace, void *ctx, const char *name, int layer,
                       float *dev, size_t count, hipStream_t stream)
{
    if (trace == nullptr) {
        return true;
    }
    float *host = malloc(count * sizeof *host);
    if (host == nullptr) {
        return false;
    }
    bool ok = RF_HIP_CHECK(hipStreamSynchronize(stream)) &&
              RF_HIP_CHECK(hipMemcpy(host, dev, count * sizeof *host, hipMemcpyDeviceToHost));
    if (ok && trace(ctx, name, layer, host, count)) {
        ok = RF_HIP_CHECK(hipMemcpy(dev, host, count * sizeof *host, hipMemcpyHostToDevice));
    }
    free(host);
    return ok;
}

static int32_t clamp_pos(int32_t i)
{
    if (i < 0) {
        return 0;
    }
    return i >= VIT_POS_SIDE ? VIT_POS_SIDE - 1 : i;
}

static float clamp01(float x)
{
    if (x < 0.0f) {
        return 0.0f;
    }
    return x > 1.0f ? 1.0f : x;
}

/* Matches ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS)
 * followed by qwen3vl's 2x2 spatial-block permutation. */
static void resize_pos_embd_2x2(const float *pos, uint32_t nx, uint32_t ny, float *out)
{
    const uint32_t pw = nx / 2;
    const uint32_t ph = ny / 2;
    const bool exact = nx == VIT_POS_SIDE && ny == VIT_POS_SIDE;
    const float sf0 =
        nx > 1 ? (float)(nx - 1) / (float)(VIT_POS_SIDE - 1) : (float)nx / (float)VIT_POS_SIDE;
    const float sf1 =
        ny > 1 ? (float)(ny - 1) / (float)(VIT_POS_SIDE - 1) : (float)ny / (float)VIT_POS_SIDE;
    for (uint32_t ty = 0; ty < ph; ty++) {
        for (uint32_t tx = 0; tx < pw; tx++) {
            for (uint32_t dy = 0; dy < 2; dy++) {
                const uint32_t py = ty * 2 + dy;
                const float y = (float)py / sf1;
                const float y_floor = floorf(y);
                const int32_t iy = (int32_t)y_floor;
                const int32_t y0 = clamp_pos(iy);
                const int32_t y1 = clamp_pos(iy + 1);
                const float fy = clamp01(y - (float)y0);
                const float wy0 = 1.0f - fy;
                const float wy1 = fy;
                for (uint32_t dx = 0; dx < 2; dx++) {
                    const uint32_t px = tx * 2 + dx;
                    const size_t dst_row = (((size_t)ty * pw + tx) * 2 + dy) * 2 + dx;
                    float *dst = out + dst_row * VIT_DIM;
                    if (exact) {
                        memcpy(dst, pos + ((size_t)py * VIT_POS_SIDE + px) * VIT_DIM,
                               VIT_DIM * sizeof *dst);
                        continue;
                    }
                    const float x = (float)px / sf0;
                    const float x_floor = floorf(x);
                    const int32_t ix = (int32_t)x_floor;
                    const int32_t x0 = clamp_pos(ix);
                    const int32_t x1 = clamp_pos(ix + 1);
                    const float fx = clamp01(x - (float)x0);
                    const float w00 = (1.0f - fx) * wy0;
                    const float w10 = fx * wy0;
                    const float w01 = (1.0f - fx) * wy1;
                    const float w11 = fx * wy1;
                    const float *a = pos + ((size_t)y0 * VIT_POS_SIDE + (size_t)x0) * VIT_DIM;
                    const float *b = pos + ((size_t)y0 * VIT_POS_SIDE + (size_t)x1) * VIT_DIM;
                    const float *c = pos + ((size_t)y1 * VIT_POS_SIDE + (size_t)x0) * VIT_DIM;
                    const float *d = pos + ((size_t)y1 * VIT_POS_SIDE + (size_t)x1) * VIT_DIM;
                    for (uint32_t k = 0; k < VIT_DIM; k++) {
                        dst[k] = a[k] * w00 + b[k] * w10 + c[k] * w01 + d[k] * w11;
                    }
                }
            }
        }
    }
}

static bool upload_inputs(const struct rf_qwen4_vision *v, const struct vit_scratch *s,
                          const struct rf_image_f32 *prep, uint32_t nx, uint32_t ny,
                          hipStream_t stream)
{
    const uint32_t patches = nx * ny;
    const uint32_t pw = nx / 2;
    const uint32_t ph = ny / 2;
    const size_t chw_bytes = (size_t)3 * prep->width * prep->height * sizeof(float);
    const size_t pos_bytes = (size_t)patches * VIT_DIM * sizeof(float);
    int32_t *py = malloc(patches * sizeof *py);
    int32_t *px = malloc(patches * sizeof *px);
    float *pos_resized = malloc(pos_bytes);
    if (py == nullptr || px == nullptr || pos_resized == nullptr) {
        free(pos_resized);
        free(px);
        free(py);
        return false;
    }
    uint32_t ptr = 0;
    for (uint32_t ty = 0; ty < ph; ty++) {
        for (uint32_t tx = 0; tx < pw; tx++) {
            for (uint32_t dy = 0; dy < 2; dy++) {
                for (uint32_t dx = 0; dx < 2; dx++) {
                    py[ptr] = (int32_t)(ty * 2 + dy);
                    px[ptr] = (int32_t)(tx * 2 + dx);
                    ptr++;
                }
            }
        }
    }
    resize_pos_embd_2x2(v->pos_embd, nx, ny, pos_resized);
    const bool ok = RF_HIP_CHECK(hipMemcpyAsync(s->chw, prep->data, chw_bytes,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_y, py, patches * sizeof *py,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_x, px, patches * sizeof *px,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->work, pos_resized, pos_bytes,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipStreamSynchronize(stream));
    free(pos_resized);
    free(px);
    free(py);
    return ok;
}

static bool run_patch_embed(const struct rf_qwen4_vision *v, const struct vit_scratch *s,
                            const struct rf_image_f32 *prep1, uint32_t width, uint32_t height,
                            uint32_t patches, rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                            hipStream_t stream)
{
    if (!RF_HIP_CHECK(rf_vision_im2col_2x2_f16(s->chw, width, height, VIT_PATCH, VIT_PATCH_K,
                                               s->x16, stream))) {
        return false;
    }
    if (prep1 == nullptr) {
        if (!gemm_bf16(v->patch_bf16, s->x16, s->resid, nullptr, v->patch_bias, VIT_DIM,
                       VIT_PATCH_K, patches, stream)) {
            return false;
        }
    } else {
        const size_t chw_bytes = (size_t)3 * width * height * sizeof(float);
        if (!gemm_bf16(v->patch0_bf16, s->x16, s->resid, nullptr, v->patch_bias, VIT_DIM,
                       VIT_PATCH_K, patches, stream) ||
            !RF_HIP_CHECK(
                hipMemcpyAsync(s->chw, prep1->data, chw_bytes, hipMemcpyHostToDevice, stream)) ||
            !RF_HIP_CHECK(rf_vision_im2col_2x2_f16(s->chw, width, height, VIT_PATCH, VIT_PATCH_K,
                                                   s->x16, stream)) ||
            !gemm_bf16(v->patch1_bf16, s->x16, s->qkv, nullptr, nullptr, VIT_DIM, VIT_PATCH_K,
                       patches, stream) ||
            !RF_HIP_CHECK(rf_add(s->resid, s->qkv, patches * VIT_DIM, s->resid, stream))) {
            return false;
        }
    }
    if (!emit_trace(trace, trace_ctx, "patch_bias", -1, s->resid, (size_t)patches * VIT_DIM,
                    stream) ||
        !RF_HIP_CHECK(rf_add(s->resid, s->work, patches * VIT_DIM, s->resid, stream))) {
        return false;
    }
    return emit_trace(trace, trace_ctx, "inp_pos_emb", -1, s->resid, (size_t)patches * VIT_DIM,
                      stream);
}

static bool run_layer(const struct rf_qwen4_vision *v, const struct vit_scratch *s, uint32_t il,
                      uint32_t patches, rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                      hipStream_t stream)
{
    const struct rf_qwen4_vit_layer *y = &v->layers[il];
    const float attn_scale = 1.0f / sqrtf((float)VIT_HEAD_DIM);

    /* Self-attention */
    if (!RF_HIP_CHECK(rf_layer_norm(s->resid, y->ln1_w, y->ln1_b, patches, VIT_DIM, v->eps, nullptr,
                                    s->x16, stream)) ||
        !gemm_bf16(y->qkv.data, s->x16, s->qkv, nullptr, y->qkv_b, 3 * VIT_DIM, VIT_DIM, patches,
                   stream)) {
        return false;
    }
    const struct rf_vision_qkv_rope_pad_args qr = {
        .qkv = s->qkv,
        .pos_y = s->pos_y,
        .pos_x = s->pos_x,
        .tokens = patches,
        .heads = VIT_HEADS,
        .dim = VIT_HEAD_DIM,
        .dim_pad = VIT_HEAD_PAD,
        .theta = v->rope_theta,
        .q16 = s->q16,
        .k16 = s->k16,
        .v16 = s->v16,
    };
    const struct rf_vision_attention_args attn = {
        .q16 = s->q16,
        .k16 = s->k16,
        .v16 = s->v16,
        .tokens = patches,
        .heads = VIT_HEADS,
        .dim = VIT_HEAD_PAD,
        .scale = attn_scale,
        .out16 = s->attn_pad16,
    };
    if (!RF_HIP_CHECK(rf_vision_qkv_rope_pad_f16(&qr, stream)) ||
        !RF_HIP_CHECK(rf_vision_attention(&attn, stream)) ||
        !RF_HIP_CHECK(rf_vision_unpad_f16(s->attn_pad16, patches * VIT_HEADS, VIT_HEAD_PAD,
                                          VIT_HEAD_DIM, s->x16, stream)) ||
        !gemm_bf16(y->o.data, s->x16, s->work, nullptr, y->o_b, VIT_DIM, VIT_DIM, patches,
                   stream) ||
        !RF_HIP_CHECK(rf_add(s->resid, s->work, patches * VIT_DIM, s->resid, stream))) {
        return false;
    }

    /* FFN: LayerNorm2 -> up+bias -> tanh-GELU -> down+bias -> residual add */
    if (!RF_HIP_CHECK(rf_layer_norm(s->resid, y->ln2_w, y->ln2_b, patches, VIT_DIM, v->eps, nullptr,
                                    s->x16, stream))) {
        return false;
    }
    for (uint32_t p0 = 0; p0 < patches; p0 += FFN_CHUNK) {
        const uint32_t c = patches - p0 < FFN_CHUNK ? patches - p0 : FFN_CHUNK;
        const size_t off = (size_t)p0 * VIT_DIM;
        if (!gemm_bf16(y->up.data, s->x16 + off, s->ff_up, nullptr, y->up_b, VIT_FF, VIT_DIM, c,
                       stream) ||
            !RF_HIP_CHECK(rf_gelu_tanh(s->ff_up, c * VIT_FF, nullptr, s->ff16, stream)) ||
            !gemm_bf16_in(y->down.data, s->ff16, s->work, y->down_b, VIT_DIM, VIT_FF, c, stream) ||
            !RF_HIP_CHECK(rf_add(s->resid + off, s->work, c * VIT_DIM, s->resid + off, stream))) {
            return false;
        }
    }
    return emit_trace(trace, trace_ctx, "layer_out", (int)il, s->resid, (size_t)patches * VIT_DIM,
                      stream);
}

static bool run_projector(const struct rf_qwen4_vision *v, const struct vit_scratch *s,
                          uint32_t patches, uint32_t m_tokens, rf_qwen4_vision_trace_fn trace,
                          void *trace_ctx, hipStream_t stream, float **embd_out)
{
    /* post_ln; patches are already in 2x2 block order so x16 IS [m_tokens x 4608] f16. */
    if (!RF_HIP_CHECK(rf_layer_norm(s->resid, v->post_ln_w, v->post_ln_b, patches, VIT_DIM, v->eps,
                                    trace != nullptr ? s->work : nullptr, s->x16, stream))) {
        return false;
    }
    if (trace != nullptr) {
        const size_t count = (size_t)patches * VIT_DIM;
        float *host = malloc(count * sizeof *host);
        if (host == nullptr) {
            return false;
        }
        bool ok =
            RF_HIP_CHECK(hipStreamSynchronize(stream)) &&
            RF_HIP_CHECK(hipMemcpy(host, s->work, count * sizeof *host, hipMemcpyDeviceToHost));
        if (ok && trace(trace_ctx, "norm_b", RF_QWEN4_VIT_LAYERS, host, count)) {
            ok = RF_HIP_CHECK(
                     hipMemcpy(s->work, host, count * sizeof *host, hipMemcpyHostToDevice)) &&
                 RF_HIP_CHECK(
                     rf_to_f16(s->work, VIT_DIM, patches, VIT_DIM, s->x16, VIT_DIM, stream));
        }
        free(host);
        if (!ok) {
            return false;
        }
    }

    if (!gemm_bf16(v->mm_0.data, s->x16, s->proj_f32, nullptr, v->mm_0_b, VIT_MERGE_DIM,
                   VIT_MERGE_DIM, m_tokens, stream) ||
        !RF_HIP_CHECK(
            rf_gelu_tanh(s->proj_f32, m_tokens * VIT_MERGE_DIM, nullptr, s->x16, stream)) ||
        !gemm_bf16_in(v->mm_2.data, s->x16, s->proj_f32, v->mm_2_b, RF_QWEN4_HIDDEN, VIT_MERGE_DIM,
                      m_tokens, stream)) {
        return false;
    }
    const size_t out_floats = (size_t)m_tokens * RF_QWEN4_HIDDEN;
    if (!emit_trace(trace, trace_ctx, "projected_embd", -1, s->proj_f32, out_floats, stream)) {
        return false;
    }
    float *embd = malloc(out_floats * sizeof *embd);
    if (embd == nullptr) {
        return false;
    }
    if (!RF_HIP_CHECK(hipMemcpyAsync(embd, s->proj_f32, out_floats * sizeof *embd,
                                     hipMemcpyDeviceToHost, stream)) ||
        !RF_HIP_CHECK(hipStreamSynchronize(stream))) {
        free(embd);
        return false;
    }
    *embd_out = embd;
    return true;
}

static bool run_vit_layers(const struct rf_qwen4_vision *v, const struct vit_scratch *s,
                           uint32_t patches, rf_qwen4_vision_progress_fn progress,
                           void *progress_ctx, rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                           hipStream_t stream, bool *did_cancel)
{
    for (uint32_t il = 0; il < RF_QWEN4_VIT_LAYERS; il++) {
        if (progress != nullptr && !progress(progress_ctx, il, RF_QWEN4_VIT_LAYERS)) {
            *did_cancel = true;
            return true;
        }
        if (!run_layer(v, s, il, patches, trace, trace_ctx, stream)) {
            return false;
        }
        if (progress != nullptr && !RF_HIP_CHECK(hipStreamSynchronize(stream))) {
            return false;
        }
    }
    if (progress != nullptr && !progress(progress_ctx, RF_QWEN4_VIT_LAYERS, RF_QWEN4_VIT_LAYERS)) {
        *did_cancel = true;
    }
    return true;
}

static bool encode_prepared(const struct rf_qwen4_vision *v, const struct rf_image_f32 *prep,
                            const struct rf_image_f32 *prep1, rf_qwen4_vision_progress_fn progress,
                            void *progress_ctx, rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                            float **embd_out, uint32_t *n_tokens_out, uint32_t *grid_w_out,
                            uint32_t *grid_h_out, bool *did_cancel)
{
    const uint32_t nx = prep->width / VIT_PATCH;
    const uint32_t ny = prep->height / VIT_PATCH;
    const uint32_t patches = nx * ny;
    const uint32_t grid_w = nx / VIT_MERGE;
    const uint32_t grid_h = ny / VIT_MERGE;
    const uint32_t m_tokens = grid_w * grid_h;
    const size_t chw_elems = (size_t)3 * prep->width * prep->height;

    struct vit_scratch s = {0};
    struct carve c = {0};
    lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);

    hipStream_t stream = nullptr;
    if (!RF_HIP_CHECK(hipStreamCreate(&stream))) {
        return false;
    }
    bool ok = RF_HIP_CHECK(hipMalloc(&s.device, c.used));
    if (ok) {
        c = (struct carve){.base = s.device};
        lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);
        ok = upload_inputs(v, &s, prep, nx, ny, stream) &&
             run_patch_embed(v, &s, prep1, nx * VIT_PATCH, ny * VIT_PATCH, patches, trace,
                             trace_ctx, stream) &&
             run_vit_layers(v, &s, patches, progress, progress_ctx, trace, trace_ctx, stream,
                            did_cancel);
    }
    if (ok && !*did_cancel) {
        ok = run_projector(v, &s, patches, m_tokens, trace, trace_ctx, stream, embd_out);
        if (ok) {
            *n_tokens_out = m_tokens;
            if (grid_w_out != nullptr) {
                *grid_w_out = grid_w;
            }
            if (grid_h_out != nullptr) {
                *grid_h_out = grid_h;
            }
        }
    }
    if (*did_cancel) {
        (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    }
    if (s.device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(s.device));
    }
    (void)RF_HIP_CHECK(hipStreamDestroy(stream));
    return ok;
}

bool rf_qwen4_vision_encode(const struct rf_qwen4_vision *v, const struct rf_image_rgb *img,
                            rf_qwen4_vision_progress_fn progress, void *progress_ctx,
                            rf_qwen4_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                            uint32_t *n_tokens_out, uint32_t *grid_w_out, uint32_t *grid_h_out,
                            bool *cancelled)
{
    if (embd_out != nullptr) {
        *embd_out = nullptr;
    }
    if (n_tokens_out != nullptr) {
        *n_tokens_out = 0;
    }
    if (grid_w_out != nullptr) {
        *grid_w_out = 0;
    }
    if (grid_h_out != nullptr) {
        *grid_h_out = 0;
    }
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (v == nullptr || img == nullptr || embd_out == nullptr || n_tokens_out == nullptr) {
        return false;
    }

    const struct rf_image_prep_params pp = {
        .kind = RF_IMAGE_PREP_QWEN,
        .patch_size = VIT_PATCH,
        .merge = VIT_MERGE,
        .min_tokens = RF_QWEN4_VIT_MIN_TOKENS,
        .max_tokens = v->max_tokens,
        .mean = {v->mean[0], v->mean[1], v->mean[2]},
        .std = {v->std[0], v->std[1], v->std[2]},
    };
    struct rf_image_f32 prep = {0};
    char err[128] = {0};
    if (!rf_image_prep(img, &pp, &prep, err, sizeof err)) {
        return false;
    }
    bool did_cancel = false;
    const bool ok = encode_prepared(v, &prep, nullptr, progress, progress_ctx, trace, trace_ctx,
                                    embd_out, n_tokens_out, grid_w_out, grid_h_out, &did_cancel);
    rf_image_f32_free(&prep);
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    return ok;
}

bool rf_qwen4_vision_encode_pair(const struct rf_qwen4_vision *v, const struct rf_image_rgb *frame0,
                                 const struct rf_image_rgb *frame1,
                                 rf_qwen4_vision_progress_fn progress, void *progress_ctx,
                                 rf_qwen4_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                                 uint32_t *n_tokens_out, uint32_t *grid_w_out, uint32_t *grid_h_out,
                                 bool *cancelled)
{
    if (embd_out != nullptr) {
        *embd_out = nullptr;
    }
    if (n_tokens_out != nullptr) {
        *n_tokens_out = 0;
    }
    if (grid_w_out != nullptr) {
        *grid_w_out = 0;
    }
    if (grid_h_out != nullptr) {
        *grid_h_out = 0;
    }
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (v == nullptr || frame0 == nullptr || frame1 == nullptr || embd_out == nullptr ||
        n_tokens_out == nullptr) {
        return false;
    }

    const struct rf_image_prep_params pp = {
        .kind = RF_IMAGE_PREP_QWEN_VIDEO,
        .patch_size = VIT_PATCH,
        .merge = VIT_MERGE,
        .mean = {v->mean[0], v->mean[1], v->mean[2]},
        .std = {v->std[0], v->std[1], v->std[2]},
    };
    struct rf_image_f32 prep0 = {0};
    struct rf_image_f32 prep1 = {0};
    char err[128] = {0};
    if (!rf_image_prep(frame0, &pp, &prep0, err, sizeof err) ||
        !rf_image_prep(frame1, &pp, &prep1, err, sizeof err) || prep0.width != prep1.width ||
        prep0.height != prep1.height) {
        rf_image_f32_free(&prep0);
        rf_image_f32_free(&prep1);
        return false;
    }
    bool did_cancel = false;
    const bool ok = encode_prepared(v, &prep0, &prep1, progress, progress_ctx, trace, trace_ctx,
                                    embd_out, n_tokens_out, grid_w_out, grid_h_out, &did_cancel);
    rf_image_f32_free(&prep0);
    rf_image_f32_free(&prep1);
    if (did_cancel) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    return ok;
}

/*
 * Inkling 2 Mini's vision encoder (rf_inkling_vision.h): mmproj loader, 23-layer ViT with CLS
 * token, bilinear-interpolated 32x32 learned position embeddings, 2D RoPE (w, h), LayerNorm +
 * bias, layer scale, erf-GELU FFN, 2x2 spatial merge and 4096->4096->2304 erf-GELU projector.
 */
#include "rf_inkling_vision.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_inkling_model.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_ops.h"
#include "rf_quant.h"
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
    VIT_DIM = RF_INKLING_VIT_DIM,
    VIT_HEADS = RF_INKLING_VIT_HEADS,
    VIT_HEAD_DIM = RF_INKLING_VIT_HEAD_DIM,
    VIT_FF = RF_INKLING_VIT_FF,
    VIT_PATCH = RF_INKLING_VIT_PATCH,
    VIT_MERGE = RF_INKLING_VIT_MERGE,
    VIT_MERGE_DIM = RF_INKLING_VIT_MERGE_DIM,
    VIT_PATCH_K = 3 * VIT_PATCH * VIT_PATCH, /* 1200 */
    VIT_PATCH_K_PAD = RF_INKLING_VIT_PATCH_K_PAD,
    VIT_POS_SIDE = RF_INKLING_VIT_POS_SIDE,
    VIT_POS_COUNT = VIT_POS_SIDE * VIT_POS_SIDE, /* 1024 */
    FFN_CHUNK = 16416, /* 342 * 48: 1 pass up to the 4096-token (16385-patch) model limit */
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

static void check_metadata(struct rf_loader *l, struct rf_inkling_vision *v)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    struct rf_gguf_string proj = {0};
    const bool has_proj = rf_gguf_get_string(l->g, "clip.vision.projector_type", &proj) ||
                          rf_gguf_get_string(l->g, "clip.projector_type", &proj);
    if (!has_proj || !rf_gguf_string_eq(proj, "inkling2v")) {
        rf_loader_fail(l, "mmproj projector_type is not inkling2v");
        return;
    }
    const struct rf_gguf_kv *has_v = rf_gguf_find_kv(l->g, "clip.has_vision_encoder");
    if (has_v == nullptr || has_v->type != RF_GGUF_BOOL || has_v->value.u == 0) {
        rf_loader_fail(l, "mmproj has no vision encoder");
        return;
    }
    static const struct {
        const char *key;
        uint64_t want;
    } fixed[] = {
        {"vision.projection_dim", RF_INKLING_HIDDEN},  {"vision.patch_size", VIT_PATCH},
        {"vision.embedding_length", VIT_DIM},          {"vision.feed_forward_length", VIT_FF},
        {"vision.block_count", RF_INKLING_VIT_LAYERS}, {"vision.attention.head_count", VIT_HEADS},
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

static void find_layer_tensors(struct rf_loader *l, struct rf_inkling_vit_layer *y, uint32_t i)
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
    (void)snprintf(name, sizeof name, "v.blk.%u.ls1.weight", i);
    y->ls1 = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.ls2.weight", i);
    y->ls2 = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_q.weight", i);
    y->q = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_q.bias", i);
    y->q_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_k.weight", i);
    y->k = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_k.bias", i);
    y->k_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_v.weight", i);
    y->v = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
    (void)snprintf(name, sizeof name, "v.blk.%u.attn_v.bias", i);
    y->v_b = rf_loader_vector(l, name, VIT_DIM, 1, false);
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
    const struct rf_gguf_tensor *patch;
    const struct rf_gguf_tensor *pos;
    const struct rf_gguf_tensor *cls;
    const struct rf_gguf_tensor *cls_pos;
};

static void find_tensors(struct rf_loader *l, struct rf_inkling_vision *v, struct host_tensors *ht)
{
    const uint64_t patch_ne[4] = {VIT_PATCH, VIT_PATCH, 3, VIT_DIM};
    ht->patch = rf_loader_find(l, "v.patch_embd.weight", 4, patch_ne, false);
    if (l->ok && ht->patch->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight must be F32");
    }
    const uint64_t pos_ne[2] = {VIT_DIM, VIT_POS_COUNT};
    ht->pos = rf_loader_find(l, "v.position_embd.weight", 2, pos_ne, false);
    if (l->ok && ht->pos->type != RF_F32) {
        rf_loader_fail(l, "v.position_embd.weight must be F32");
    }
    const uint64_t vec_ne[1] = {VIT_DIM};
    ht->cls = rf_loader_find(l, "v.class_embd", 1, vec_ne, false);
    if (l->ok && ht->cls->type != RF_F32) {
        rf_loader_fail(l, "v.class_embd must be F32");
    }
    ht->cls_pos = rf_loader_find(l, "v.class_position_embd.weight", 1, vec_ne, false);
    if (l->ok && ht->cls_pos->type != RF_F32) {
        rf_loader_fail(l, "v.class_position_embd.weight must be F32");
    }

    v->pre_ln_w = rf_loader_vector(l, "v.pre_ln.weight", VIT_DIM, 1, false);
    v->pre_ln_b = rf_loader_vector(l, "v.pre_ln.bias", VIT_DIM, 1, false);
    v->mm_1 = rf_loader_matrix(l, "mm.1.weight", VIT_MERGE_DIM, VIT_MERGE_DIM, 1, bf16_only);
    v->mm_2 = rf_loader_matrix(l, "mm.2.weight", VIT_MERGE_DIM, RF_INKLING_HIDDEN, 1, bf16_only);

    for (uint32_t i = 0; i < RF_INKLING_VIT_LAYERS && l->ok; i++) {
        find_layer_tensors(l, &v->layers[i], i);
    }
}

/* Converts an F32 [rows x k_src] tensor to a zero-padded BF16 [rows x k_dst] device buffer. */
static uint8_t *upload_f32_as_bf16(struct rf_loader *l, const struct rf_gguf_tensor *t,
                                   uint32_t rows, uint32_t k_src, uint32_t k_dst, const char *what)
{
    const size_t total = (size_t)rows * k_dst;
    uint16_t *buf = calloc(total, sizeof *buf);
    if (buf == nullptr) {
        rf_loader_fail(l, "out of memory converting %s", what);
        return nullptr;
    }
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < k_src; c++) {
            float val = 0.0f;
            memcpy(&val, t->data + ((size_t)r * k_src + c) * sizeof val, sizeof val);
            buf[(size_t)r * k_dst + c] = f32_to_bf16(val);
        }
    }
    uint8_t *dev = rf_loader_device_copy(l, buf, total * sizeof *buf, what);
    free(buf);
    return dev;
}

static void load_host_embeddings(struct rf_loader *l, struct rf_inkling_vision *v,
                                 const struct host_tensors *ht)
{
    const size_t pos_elems = (size_t)VIT_POS_COUNT * VIT_DIM;
    v->pos_embd = malloc(pos_elems * sizeof *v->pos_embd);
    if (v->pos_embd == nullptr) {
        rf_loader_fail(l, "out of memory copying position_embd");
        return;
    }
    memcpy(v->pos_embd, ht->pos->data, pos_elems * sizeof *v->pos_embd);
    for (uint32_t k = 0; k < VIT_DIM; k++) {
        float c = 0.0f;
        float cp = 0.0f;
        memcpy(&c, ht->cls->data + (size_t)k * sizeof c, sizeof c);
        memcpy(&cp, ht->cls_pos->data + (size_t)k * sizeof cp, sizeof cp);
        v->cls_embd[k] = c + cp;
    }
}

bool rf_inkling_vision_load(const char *path, uint32_t max_tokens, struct rf_inkling_vision **out,
                            char *error, size_t error_size)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    struct rf_inkling_vision *v = calloc(1, sizeof *v);
    if (v == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    if (max_tokens == 0) {
        v->max_tokens = RF_INKLING_VIT_DEFAULT_MAX_TOKENS;
    } else if (max_tokens > RF_INKLING_VIT_LIMIT_MAX_TOKENS) {
        v->max_tokens = RF_INKLING_VIT_LIMIT_MAX_TOKENS;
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
    /* Keep the two multi-MB host F32 tensors out of the raw device copy. */
    if (l.ok) {
        l.host[0] = ht.patch;
        l.host[1] = ht.pos;
        load_host_embeddings(&l, v, &ht);
    }
    if (l.ok && rf_loader_copy(&l, &v->device_size)) {
        v->device = l.device;
        find_tensors(&l, v, &ht);
        v->patch_bf16 =
            upload_f32_as_bf16(&l, ht.patch, VIT_DIM, VIT_PATCH_K, VIT_PATCH_K_PAD, "patch_embd");
    } else {
        v->device = l.device;
    }
    if (!l.ok) {
        rf_inkling_vision_free(v);
        return false;
    }
    *out = v;
    return true;
}

void rf_inkling_vision_free(struct rf_inkling_vision *v)
{
    if (v == nullptr) {
        return;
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

/* Per-encode device workspace; attention Q/K/V, FFN and projector share the stage buffer. */
struct vit_scratch {
    void *device;
    float *chw;
    float *resid;    /* n_pos x VIT_DIM (row 0: CLS, rows 1..patches: patches) */
    float *work;     /* n_pos x VIT_DIM (pos_resized / Q / K / O proj / FFN down) */
    uint16_t *x16;   /* max(n_pos x VIT_DIM, patches x VIT_PATCH_K_PAD) */
    void *stage;     /* max(3 x n_pos x VIT_DIM f16, chunk x VIT_FF x (4+2) B, proj scratch) */
    uint16_t *q16;   /* inside stage */
    uint16_t *k16;   /* inside stage */
    uint16_t *v16;   /* inside stage */
    float *ff_up;    /* inside stage */
    uint16_t *ff16;  /* inside stage */
    float *proj_f32; /* inside stage: m_tokens x VIT_MERGE_DIM */
    int32_t *pos_w;  /* n_pos */
    int32_t *pos_h;  /* n_pos */
};

static void lay_out_scratch(struct vit_scratch *s, size_t chw_elems, uint32_t patches,
                            uint32_t m_tokens, struct carve *c)
{
    const size_t n_pos = (size_t)patches + 1;
    const size_t chunk = n_pos < FFN_CHUNK ? n_pos : FFN_CHUNK;
    const size_t attn_stage = 3 * align256(n_pos * VIT_DIM * sizeof(uint16_t));
    const size_t ffn_stage =
        align256(chunk * VIT_FF * sizeof(float)) + align256(chunk * VIT_FF * sizeof(uint16_t));
    const size_t proj_stage = align256((size_t)m_tokens * VIT_MERGE_DIM * sizeof(float));
    size_t stage_bytes = attn_stage > ffn_stage ? attn_stage : ffn_stage;
    if (proj_stage > stage_bytes) {
        stage_bytes = proj_stage;
    }
    const size_t x16_vit = n_pos * VIT_DIM;
    const size_t x16_im2col = (size_t)patches * VIT_PATCH_K_PAD;
    const size_t x16_elems = x16_vit > x16_im2col ? x16_vit : x16_im2col;

    s->chw = take(c, chw_elems, sizeof(float));
    s->resid = take(c, n_pos * VIT_DIM, sizeof(float));
    s->work = take(c, n_pos * VIT_DIM, sizeof(float));
    s->x16 = take(c, x16_elems, sizeof(uint16_t));
    s->stage = take(c, stage_bytes, 1);
    s->pos_w = take(c, n_pos, sizeof(int32_t));
    s->pos_h = take(c, n_pos, sizeof(int32_t));
    if (s->stage != nullptr) {
        uint8_t *base = s->stage;
        const size_t qkv_step = align256(n_pos * VIT_DIM * sizeof(uint16_t));
        s->q16 = (uint16_t *)(void *)base;
        s->k16 = (uint16_t *)(void *)(base + qkv_step);
        s->v16 = (uint16_t *)(void *)(base + 2 * qkv_step);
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

static bool emit_trace(rf_inkling_vision_trace_fn trace, void *ctx, const char *name, int layer,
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

/* Matches ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR) (align_corners=false, pixel_offset=0.5).
 */
static void resize_pos_embd(const float *pos, uint32_t nx, uint32_t ny, float *out)
{
    if (nx == VIT_POS_SIDE && ny == VIT_POS_SIDE) {
        memcpy(out, pos, (size_t)VIT_POS_COUNT * VIT_DIM * sizeof *out);
        return;
    }
    const float sf0 = (float)nx / (float)VIT_POS_SIDE;
    const float sf1 = (float)ny / (float)VIT_POS_SIDE;
    for (uint32_t py = 0; py < ny; py++) {
        const float y = ((float)py + 0.5f) / sf1 - 0.5f;
        const float fy = floorf(y);
        const int32_t iy = (int32_t)fy;
        const int32_t y0 = clamp_pos(iy);
        const int32_t y1 = clamp_pos(iy + 1);
        const float dy = clamp01(y - (float)y0);
        const float wy0 = 1.0f - dy;
        const float wy1 = dy;
        for (uint32_t px = 0; px < nx; px++) {
            const float x = ((float)px + 0.5f) / sf0 - 0.5f;
            const float fx = floorf(x);
            const int32_t ix = (int32_t)fx;
            const int32_t x0 = clamp_pos(ix);
            const int32_t x1 = clamp_pos(ix + 1);
            const float dx = clamp01(x - (float)x0);
            const float w00 = (1.0f - dx) * wy0;
            const float w10 = dx * wy0;
            const float w01 = (1.0f - dx) * wy1;
            const float w11 = dx * wy1;
            const float *a = pos + ((size_t)y0 * VIT_POS_SIDE + (size_t)x0) * VIT_DIM;
            const float *b = pos + ((size_t)y0 * VIT_POS_SIDE + (size_t)x1) * VIT_DIM;
            const float *c = pos + ((size_t)y1 * VIT_POS_SIDE + (size_t)x0) * VIT_DIM;
            const float *d = pos + ((size_t)y1 * VIT_POS_SIDE + (size_t)x1) * VIT_DIM;
            float *dst = out + ((size_t)py * nx + px) * VIT_DIM;
            for (uint32_t k = 0; k < VIT_DIM; k++) {
                dst[k] = a[k] * w00 + b[k] * w10 + c[k] * w01 + d[k] * w11;
            }
        }
    }
}

static bool upload_inputs(const struct rf_inkling_vision *v, const struct vit_scratch *s,
                          const struct rf_image_f32 *prep, uint32_t nx, uint32_t ny,
                          hipStream_t stream)
{
    const uint32_t patches = nx * ny;
    const uint32_t n_pos = patches + 1;
    const size_t chw_bytes = (size_t)3 * prep->width * prep->height * sizeof(float);
    const size_t pos_bytes = (size_t)patches * VIT_DIM * sizeof(float);
    int32_t *pw = malloc(n_pos * sizeof *pw);
    int32_t *ph = malloc(n_pos * sizeof *ph);
    float *pos_resized = malloc(pos_bytes);
    if (pw == nullptr || ph == nullptr || pos_resized == nullptr) {
        free(pos_resized);
        free(ph);
        free(pw);
        return false;
    }
    /* CLS is at (0, 0); patches are 1-indexed (x + 1, y + 1). */
    pw[0] = 0;
    ph[0] = 0;
    for (uint32_t i = 0; i < patches; i++) {
        pw[i + 1] = (int32_t)(i % nx) + 1;
        ph[i + 1] = (int32_t)(i / nx) + 1;
    }
    resize_pos_embd(v->pos_embd, nx, ny, pos_resized);
    const bool ok = RF_HIP_CHECK(hipMemcpyAsync(s->chw, prep->data, chw_bytes,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_w, pw, n_pos * sizeof *pw,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_h, ph, n_pos * sizeof *ph,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->resid, v->cls_embd, sizeof v->cls_embd,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->work, pos_resized, pos_bytes,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipStreamSynchronize(stream));
    free(pos_resized);
    free(ph);
    free(pw);
    return ok;
}

static bool run_vit_layer(const struct rf_inkling_vision *v, const struct vit_scratch *s,
                          uint32_t layer, uint32_t n_pos, hipStream_t stream)
{
    const struct rf_inkling_vit_layer *y = &v->layers[layer];
    const float scale = 1.0f / sqrtf((float)VIT_HEAD_DIM);
    /* Self-attention */
    if (!RF_HIP_CHECK(rf_layer_norm(s->resid, y->ln1_w, y->ln1_b, n_pos, VIT_DIM, v->eps, nullptr,
                                    s->x16, stream)) ||
        !gemm_bf16(y->q.data, s->x16, s->work, nullptr, y->q_b, VIT_DIM, VIT_DIM, n_pos, stream) ||
        !RF_HIP_CHECK(rf_rope_2d(s->work, s->pos_w, s->pos_h, n_pos, VIT_HEADS, VIT_HEAD_DIM,
                                 v->rope_theta, false, nullptr, s->q16, stream)) ||
        !gemm_bf16(y->k.data, s->x16, s->work, nullptr, y->k_b, VIT_DIM, VIT_DIM, n_pos, stream) ||
        !RF_HIP_CHECK(rf_rope_2d(s->work, s->pos_w, s->pos_h, n_pos, VIT_HEADS, VIT_HEAD_DIM,
                                 v->rope_theta, false, nullptr, s->k16, stream)) ||
        !gemm_bf16(y->v.data, s->x16, nullptr, s->v16, y->v_b, VIT_DIM, VIT_DIM, n_pos, stream)) {
        return false;
    }
    const struct rf_vision_attention_args attn = {.q16 = s->q16,
                                                  .k16 = s->k16,
                                                  .v16 = s->v16,
                                                  .tokens = n_pos,
                                                  .heads = VIT_HEADS,
                                                  .dim = VIT_HEAD_DIM,
                                                  .scale = scale,
                                                  .out16 = s->x16};
    if (!RF_HIP_CHECK(rf_vision_attention(&attn, stream)) ||
        !gemm_bf16(y->o.data, s->x16, s->work, nullptr, y->o_b, VIT_DIM, VIT_DIM, n_pos, stream) ||
        !RF_HIP_CHECK(
            rf_layer_scale_add(s->resid, s->work, y->ls1, n_pos, VIT_DIM, s->resid, stream))) {
        return false;
    }
    /* FFN (erf-GELU with bias and layer scale) */
    if (!RF_HIP_CHECK(rf_layer_norm(s->resid, y->ln2_w, y->ln2_b, n_pos, VIT_DIM, v->eps, nullptr,
                                    s->x16, stream))) {
        return false;
    }
    for (uint32_t p0 = 0; p0 < n_pos; p0 += FFN_CHUNK) {
        const uint32_t take_p = n_pos - p0 < FFN_CHUNK ? n_pos - p0 : FFN_CHUNK;
        const uint16_t *xin = s->x16 + (size_t)p0 * VIT_DIM;
        float *res = s->resid + (size_t)p0 * VIT_DIM;
        float *out = s->work + (size_t)p0 * VIT_DIM;
        if (!gemm_bf16(y->up.data, xin, s->ff_up, nullptr, y->up_b, VIT_FF, VIT_DIM, take_p,
                       stream) ||
            !RF_HIP_CHECK(rf_gelu_erf(s->ff_up, take_p * VIT_FF, nullptr, s->ff16, stream)) ||
            !gemm_bf16_in(y->down.data, s->ff16, out, y->down_b, VIT_DIM, VIT_FF, take_p, stream) ||
            !RF_HIP_CHECK(rf_layer_scale_add(res, out, y->ls2, take_p, VIT_DIM, res, stream))) {
            return false;
        }
    }
    return true;
}

/* Runs patch embedding, pos+CLS, pre_ln, 23 ViT layers, 2x2 merge and MLP projector. */
static bool run_vit(const struct rf_inkling_vision *v, const struct vit_scratch *s,
                    const struct rf_image_f32 *prep, uint32_t nx, uint32_t ny,
                    rf_inkling_vision_progress_fn progress, void *progress_ctx,
                    rf_inkling_vision_trace_fn trace, void *trace_ctx, float *out_host,
                    hipStream_t stream, bool *cancelled)
{
    const uint32_t patches = nx * ny;
    const uint32_t n_pos = patches + 1;
    const uint32_t m_tokens = (nx / VIT_MERGE) * (ny / VIT_MERGE);
    /* Patch embedding into rows 1..patches, add resized pos_embd (staged in s->work), pre_ln. */
    if (!RF_HIP_CHECK(rf_vision_im2col_f16(s->chw, prep->width, prep->height, VIT_PATCH,
                                           VIT_PATCH_K_PAD, s->x16, stream)) ||
        !gemm_bf16(v->patch_bf16, s->x16, s->resid + VIT_DIM, nullptr, nullptr, VIT_DIM,
                   VIT_PATCH_K_PAD, patches, stream) ||
        !emit_trace(trace, trace_ctx, "patch_embd", -1, s->resid + VIT_DIM,
                    (size_t)patches * VIT_DIM, stream) ||
        !RF_HIP_CHECK(
            rf_add(s->resid + VIT_DIM, s->work, patches * VIT_DIM, s->resid + VIT_DIM, stream)) ||
        !emit_trace(trace, trace_ctx, "embeddings", -1, s->resid, (size_t)n_pos * VIT_DIM,
                    stream) ||
        !RF_HIP_CHECK(rf_layer_norm(s->resid, v->pre_ln_w, v->pre_ln_b, n_pos, VIT_DIM, v->eps,
                                    s->resid, nullptr, stream)) ||
        !emit_trace(trace, trace_ctx, "pre_ln", -1, s->resid, (size_t)n_pos * VIT_DIM, stream)) {
        return false;
    }
    /* 23 ViT layers */
    for (uint32_t l = 0; l < RF_INKLING_VIT_LAYERS; l++) {
        if (!run_vit_layer(v, s, l, n_pos, stream) ||
            !emit_trace(trace, trace_ctx, "layer_out", (int)l, s->resid, (size_t)n_pos * VIT_DIM,
                        stream)) {
            return false;
        }
        if (progress != nullptr) {
            if (!RF_HIP_CHECK(hipStreamSynchronize(stream))) {
                return false;
            }
            if (!progress(progress_ctx, l + 1, RF_INKLING_VIT_LAYERS)) {
                if (cancelled != nullptr) {
                    *cancelled = true;
                }
                return true;
            }
        }
    }
    /* Drop CLS (row 0), 2x2 spatial merge -> mm.1 -> erf-GELU -> mm.2 */
    return RF_HIP_CHECK(rf_vision_merge_2x2_f16(s->resid + VIT_DIM, nx, ny, VIT_DIM, false, s->x16,
                                                stream)) &&
           gemm_bf16(v->mm_1.data, s->x16, s->proj_f32, nullptr, nullptr, VIT_MERGE_DIM,
                     VIT_MERGE_DIM, m_tokens, stream) &&
           RF_HIP_CHECK(
               rf_gelu_erf(s->proj_f32, m_tokens * VIT_MERGE_DIM, nullptr, s->x16, stream)) &&
           gemm_bf16_in(v->mm_2.data, s->x16, s->proj_f32, nullptr, RF_INKLING_HIDDEN,
                        VIT_MERGE_DIM, m_tokens, stream) &&
           RF_HIP_CHECK(hipStreamSynchronize(stream)) &&
           RF_HIP_CHECK(hipMemcpy(out_host, s->proj_f32,
                                  (size_t)m_tokens * RF_INKLING_HIDDEN * sizeof(float),
                                  hipMemcpyDeviceToHost));
}

bool rf_inkling_vision_encode(const struct rf_inkling_vision *v, const struct rf_image_rgb *img,
                              rf_inkling_vision_progress_fn progress, void *progress_ctx,
                              rf_inkling_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                              uint32_t *n_tokens_out, bool *cancelled)
{
    if (embd_out != nullptr) {
        *embd_out = nullptr;
    }
    if (n_tokens_out != nullptr) {
        *n_tokens_out = 0;
    }
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (v == nullptr || img == nullptr || embd_out == nullptr || n_tokens_out == nullptr) {
        return false;
    }
    const struct rf_image_prep_params params = {
        .kind = RF_IMAGE_PREP_INKLING,
        .patch_size = VIT_PATCH,
        .merge = VIT_MERGE,
        .max_tokens = v->max_tokens,
        .mean = {v->mean[0], v->mean[1], v->mean[2]},
        .std = {v->std[0], v->std[1], v->std[2]},
    };
    struct rf_image_f32 prep = {0};
    if (!rf_image_prep(img, &params, &prep, nullptr, 0)) {
        return false;
    }
    const uint32_t nx = prep.width / VIT_PATCH;
    const uint32_t ny = prep.height / VIT_PATCH;
    const uint32_t patches = nx * ny;
    const uint32_t m_tokens = (nx / VIT_MERGE) * (ny / VIT_MERGE);
    const size_t chw_elems = (size_t)3 * prep.width * prep.height;

    struct vit_scratch s = {0};
    struct carve c = {0};
    lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);
    float *out = malloc((size_t)m_tokens * RF_INKLING_HIDDEN * sizeof *out);
    hipStream_t stream = nullptr;
    bool stream_ok = false;
    bool ok = out != nullptr && RF_HIP_CHECK(hipMalloc(&s.device, c.used)) &&
              RF_HIP_CHECK(hipStreamCreate(&stream));
    stream_ok = stream != nullptr;
    bool did_cancel = false;
    if (ok) {
        c = (struct carve){.base = s.device};
        lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);
        ok = upload_inputs(v, &s, &prep, nx, ny, stream) &&
             run_vit(v, &s, &prep, nx, ny, progress, progress_ctx, trace, trace_ctx, out, stream,
                     &did_cancel);
    }
    if (stream_ok) {
        (void)RF_HIP_CHECK(hipStreamDestroy(stream));
    }
    if (s.device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(s.device));
    }
    rf_image_f32_free(&prep);
    if (!ok || did_cancel) {
        free(out);
        if (did_cancel && cancelled != nullptr) {
            *cancelled = true;
        }
        return ok;
    }
    if (trace != nullptr) {
        (void)trace(trace_ctx, "projected_embd", -1, out, (size_t)m_tokens * RF_INKLING_HIDDEN);
    }
    *embd_out = out;
    *n_tokens_out = m_tokens;
    return true;
}

/*
 * NemoChonk Nano's Pixtral vision encoder (rf_nemochonk_vision.h): mmproj loader, 30-layer
 * ViT with 2D interleaved RoPE and SwiGLU FFN (chunked along patches to bound VRAM), RMSNorm +
 * 2x2 unfold + patch_merger + tanh-GELU MLP projector, and [IMG_BREAK] insertion.
 */
#include "rf_nemochonk_vision.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_nemochonk.h"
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
    VIT_DIM = RF_NEMOCHONK_VIT_DIM,
    VIT_HEADS = RF_NEMOCHONK_VIT_HEADS,
    VIT_HEAD_DIM = RF_NEMOCHONK_VIT_HEAD_DIM,
    VIT_FF = RF_NEMOCHONK_VIT_FF,
    VIT_PATCH = RF_NEMOCHONK_VIT_PATCH,
    VIT_MERGE = RF_NEMOCHONK_VIT_MERGE,
    VIT_PATCH_K = 3 * VIT_PATCH * VIT_PATCH, /* 588 */
    VIT_PATCH_K_PAD = RF_NEMOCHONK_VIT_PATCH_K_PAD,
    VIT_MERGER_K = VIT_MERGE * VIT_MERGE * VIT_DIM, /* 8192 */
    FFN_CHUNK = 8352, /* 174 * 48 (tile_tokens): 1 pass at 8320 patches (~513 MB temp scratch) */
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

static void check_metadata(struct rf_loader *l, struct rf_nemochonk_vision *v)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    struct rf_gguf_string proj = {0};
    if (!rf_gguf_get_string(l->g, "clip.projector_type", &proj) ||
        !rf_gguf_string_eq(proj, "pixtral")) {
        rf_loader_fail(l, "mmproj clip.projector_type is not pixtral");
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
        {"vision.projection_dim", RF_NEMOCHONK_HIDDEN},
        {"vision.patch_size", VIT_PATCH},
        {"vision.embedding_length", VIT_DIM},
        {"vision.feed_forward_length", VIT_FF},
        {"vision.block_count", RF_NEMOCHONK_VIT_LAYERS},
        {"vision.attention.head_count", VIT_HEADS},
        {"vision.spatial_merge_size", VIT_MERGE},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].want);
    }
    const uint64_t img_sz = rf_loader_uint(l, "vision.image_size");
    v->image_size =
        img_sz > 0 && img_sz <= RF_IMAGE_MAX_DIM ? (uint32_t)img_sz : RF_NEMOCHONK_VIT_IMAGE_SIZE;
    v->eps = rf_loader_float(l, "vision.attention.layer_norm_epsilon");
    v->rope_theta = rf_loader_float(l, "rope.freq_base");
    (void)read_f32_array(l, "clip.vision.image_mean", 3, v->mean);
    (void)read_f32_array(l, "clip.vision.image_std", 3, v->std);
}

static void find_tensors(struct rf_loader *l, struct rf_nemochonk_vision *v,
                         const struct rf_gguf_tensor **patch_t,
                         const struct rf_gguf_tensor **merger_t,
                         const struct rf_gguf_tensor **break_t)
{
    const uint64_t patch_ne[4] = {VIT_PATCH, VIT_PATCH, 3, VIT_DIM};
    *patch_t = rf_loader_find(l, "v.patch_embd.weight", 4, patch_ne, false);
    if (l->ok && (*patch_t)->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight must be F32");
    }
    const uint64_t merger_ne[2] = {VIT_MERGER_K, VIT_DIM};
    *merger_t = rf_loader_find(l, "mm.patch_merger.weight", 2, merger_ne, false);
    if (l->ok && (*merger_t)->type != RF_F32) {
        rf_loader_fail(l, "mm.patch_merger.weight must be F32");
    }
    const uint64_t break_ne[1] = {RF_NEMOCHONK_HIDDEN};
    *break_t = rf_loader_find(l, "v.token_embd.img_break", 1, break_ne, false);
    if (l->ok && (*break_t)->type != RF_F32) {
        rf_loader_fail(l, "v.token_embd.img_break must be F32");
    }

    v->pre_ln = rf_loader_vector(l, "v.pre_ln.weight", VIT_DIM, 1, false);
    v->mm_input_norm = rf_loader_vector(l, "mm.input_norm.weight", VIT_DIM, 1, false);
    v->mm_1 = rf_loader_matrix(l, "mm.1.weight", VIT_DIM, RF_NEMOCHONK_HIDDEN, 1, bf16_only);
    v->mm_2 =
        rf_loader_matrix(l, "mm.2.weight", RF_NEMOCHONK_HIDDEN, RF_NEMOCHONK_HIDDEN, 1, bf16_only);

    char name[96];
    for (uint32_t i = 0; i < RF_NEMOCHONK_VIT_LAYERS && l->ok; i++) {
        struct rf_nemochonk_vit_layer *y = &v->layers[i];
        (void)snprintf(name, sizeof name, "v.blk.%u.ln1.weight", i);
        y->ln1 = rf_loader_vector(l, name, VIT_DIM, 1, false);
        (void)snprintf(name, sizeof name, "v.blk.%u.ln2.weight", i);
        y->ln2 = rf_loader_vector(l, name, VIT_DIM, 1, false);
        (void)snprintf(name, sizeof name, "v.blk.%u.attn_q.weight", i);
        y->q = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.attn_k.weight", i);
        y->k = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.attn_v.weight", i);
        y->v = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.attn_out.weight", i);
        y->o = rf_loader_matrix(l, name, VIT_DIM, VIT_DIM, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.ffn_gate.weight", i);
        y->gate = rf_loader_matrix(l, name, VIT_DIM, VIT_FF, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.ffn_up.weight", i);
        y->up = rf_loader_matrix(l, name, VIT_DIM, VIT_FF, 1, bf16_only);
        (void)snprintf(name, sizeof name, "v.blk.%u.ffn_down.weight", i);
        y->down = rf_loader_matrix(l, name, VIT_FF, VIT_DIM, 1, bf16_only);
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

bool rf_nemochonk_vision_load(const char *path, uint32_t max_tokens,
                              struct rf_nemochonk_vision **out, char *error, size_t error_size)
{
    if (path == nullptr || out == nullptr) {
        return false;
    }
    struct rf_nemochonk_vision *v = calloc(1, sizeof *v);
    if (v == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    v->max_tokens = max_tokens > 0 ? max_tokens : RF_NEMOCHONK_VIT_DEFAULT_MAX_TOKENS;
    if (!rf_gguf_open(path, &v->gguf, error, error_size)) {
        free(v);
        return false;
    }
    struct rf_loader l = {
        .g = &v->gguf, .arch = "clip", .error = error, .error_size = error_size, .ok = true};
    check_metadata(&l, v);
    const struct rf_gguf_tensor *patch_t = nullptr;
    const struct rf_gguf_tensor *merger_t = nullptr;
    const struct rf_gguf_tensor *break_t = nullptr;
    if (l.ok) {
        find_tensors(&l, v, &patch_t, &merger_t, &break_t);
    }
    /* Leave the two large F32 matrices out of the raw device copy; they upload as BF16. */
    if (l.ok) {
        l.host[0] = patch_t;
        l.host[1] = merger_t;
        memcpy(v->img_break, break_t->data, sizeof v->img_break);
    }
    if (l.ok && rf_loader_copy(&l, &v->device_size)) {
        v->device = l.device;
        find_tensors(&l, v, &patch_t, &merger_t, &break_t);
        v->patch_bf16 =
            upload_f32_as_bf16(&l, patch_t, VIT_DIM, VIT_PATCH_K, VIT_PATCH_K_PAD, "patch_embd");
        if (l.ok) {
            v->merger_bf16 = upload_f32_as_bf16(&l, merger_t, VIT_DIM, VIT_MERGER_K, VIT_MERGER_K,
                                                "patch_merger");
        }
    } else {
        v->device = l.device;
    }
    if (!l.ok) {
        rf_nemochonk_vision_free(v);
        return false;
    }
    *out = v;
    return true;
}

void rf_nemochonk_vision_free(struct rf_nemochonk_vision *v)
{
    if (v == nullptr) {
        return;
    }
    if (v->merger_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->merger_bf16));
    }
    if (v->patch_bf16 != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->patch_bf16));
    }
    if (v->device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(v->device));
    }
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

/* Per-encode device workspace; attention Q/K/V and chunked FFN share the stage buffer. */
struct vit_scratch {
    void *device;
    float *chw;
    float *resid;    /* P x VIT_DIM */
    float *work;     /* P x VIT_DIM (Q / K / attn proj) */
    uint16_t *x16;   /* max(P x VIT_DIM, m_tokens x HIDDEN) */
    void *stage;     /* max(3 x P x VIT_DIM f16, chunk x VIT_FF x (4+4+2) B, proj scratch) */
    uint16_t *q16;   /* inside stage */
    uint16_t *k16;   /* inside stage */
    uint16_t *v16;   /* inside stage */
    float *ff_gate;  /* inside stage */
    float *ff_up;    /* inside stage */
    uint16_t *ff16;  /* inside stage */
    float *proj_f32; /* inside stage: m_tokens x HIDDEN */
    int32_t *pos_h;  /* P */
    int32_t *pos_w;  /* P */
};

static void lay_out_scratch(struct vit_scratch *s, size_t chw_elems, uint32_t patches,
                            uint32_t m_tokens, struct carve *c)
{
    const size_t p = patches;
    const size_t chunk = p < FFN_CHUNK ? p : FFN_CHUNK;
    const size_t attn_stage = 3 * align256(p * VIT_DIM * sizeof(uint16_t));
    const size_t ffn_stage =
        2 * align256(chunk * VIT_FF * sizeof(float)) + align256(chunk * VIT_FF * sizeof(uint16_t));
    const size_t proj_stage = align256((size_t)m_tokens * RF_NEMOCHONK_HIDDEN * sizeof(float));
    size_t stage_bytes = attn_stage > ffn_stage ? attn_stage : ffn_stage;
    if (proj_stage > stage_bytes) {
        stage_bytes = proj_stage;
    }
    const size_t x16_elems = p * VIT_DIM > (size_t)m_tokens * RF_NEMOCHONK_HIDDEN
                                 ? p * VIT_DIM
                                 : (size_t)m_tokens * RF_NEMOCHONK_HIDDEN;
    s->chw = take(c, chw_elems, sizeof(float));
    s->resid = take(c, p * VIT_DIM, sizeof(float));
    s->work = take(c, p * VIT_DIM, sizeof(float));
    s->x16 = take(c, x16_elems, sizeof(uint16_t));
    s->stage = take(c, stage_bytes, 1);
    s->pos_h = take(c, p, sizeof(int32_t));
    s->pos_w = take(c, p, sizeof(int32_t));
    if (s->stage != nullptr) {
        uint8_t *base = s->stage;
        const size_t qkv_step = align256(p * VIT_DIM * sizeof(uint16_t));
        s->q16 = (uint16_t *)(void *)base;
        s->k16 = (uint16_t *)(void *)(base + qkv_step);
        s->v16 = (uint16_t *)(void *)(base + 2 * qkv_step);
        const size_t ff_step = align256(chunk * VIT_FF * sizeof(float));
        s->ff_gate = (float *)(void *)base;
        s->ff_up = (float *)(void *)(base + ff_step);
        s->ff16 = (uint16_t *)(void *)(base + 2 * ff_step);
        s->proj_f32 = (float *)(void *)base;
    }
}

static bool gemm_bf16(const uint8_t *w, const uint16_t *x16, float *y, uint16_t *y16, uint32_t rows,
                      uint32_t k, uint32_t tokens, hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {.weights = w, .x16 = x16, .y = y, .rows = rows, .y16 = y16};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

static bool gemm_bf16_in(const uint8_t *w, const uint16_t *x_bf16, float *y, uint32_t rows,
                         uint32_t k, uint32_t tokens, hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x_bf16, .y = y, .rows = rows, .x_bf16 = true};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

static bool emit_trace(rf_nemochonk_vision_trace_fn trace, void *ctx, const char *name, int layer,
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

static bool run_vit_layer(const struct rf_nemochonk_vision *v, const struct vit_scratch *s,
                          uint32_t layer, uint32_t patches, hipStream_t stream)
{
    const struct rf_nemochonk_vit_layer *y = &v->layers[layer];
    const float scale = 1.0f / sqrtf((float)VIT_HEAD_DIM);
    /* Self-attention */
    if (!RF_HIP_CHECK(rf_vision_rms_norm(s->resid, y->ln1, patches, VIT_DIM, v->eps, nullptr,
                                         s->x16, stream)) ||
        !gemm_bf16(y->q.data, s->x16, s->work, nullptr, VIT_DIM, VIT_DIM, patches, stream) ||
        !RF_HIP_CHECK(rf_rope_2d(s->work, s->pos_h, s->pos_w, patches, VIT_HEADS, VIT_HEAD_DIM,
                                 v->rope_theta, true, nullptr, s->q16, stream)) ||
        !gemm_bf16(y->k.data, s->x16, s->work, nullptr, VIT_DIM, VIT_DIM, patches, stream) ||
        !RF_HIP_CHECK(rf_rope_2d(s->work, s->pos_h, s->pos_w, patches, VIT_HEADS, VIT_HEAD_DIM,
                                 v->rope_theta, true, nullptr, s->k16, stream)) ||
        !gemm_bf16(y->v.data, s->x16, nullptr, s->v16, VIT_DIM, VIT_DIM, patches, stream)) {
        return false;
    }
    const struct rf_vision_attention_args attn = {.q16 = s->q16,
                                                  .k16 = s->k16,
                                                  .v16 = s->v16,
                                                  .tokens = patches,
                                                  .heads = VIT_HEADS,
                                                  .dim = VIT_HEAD_DIM,
                                                  .scale = scale,
                                                  .out16 = s->x16};
    if (!RF_HIP_CHECK(rf_vision_attention(&attn, stream)) ||
        !gemm_bf16(y->o.data, s->x16, s->work, nullptr, VIT_DIM, VIT_DIM, patches, stream) ||
        !RF_HIP_CHECK(rf_add(s->resid, s->work, patches * VIT_DIM, s->resid, stream))) {
        return false;
    }
    /* FFN (SwiGLU, chunked across patches to bound intermediate memory) */
    if (!RF_HIP_CHECK(rf_vision_rms_norm(s->resid, y->ln2, patches, VIT_DIM, v->eps, nullptr,
                                         s->x16, stream))) {
        return false;
    }
    for (uint32_t p0 = 0; p0 < patches; p0 += FFN_CHUNK) {
        const uint32_t take_p = patches - p0 < FFN_CHUNK ? patches - p0 : FFN_CHUNK;
        const uint16_t *xin = s->x16 + (size_t)p0 * VIT_DIM;
        float *res = s->resid + (size_t)p0 * VIT_DIM;
        float *out = s->work + (size_t)p0 * VIT_DIM;
        if (!gemm_bf16(y->gate.data, xin, s->ff_gate, nullptr, VIT_FF, VIT_DIM, take_p, stream) ||
            !gemm_bf16(y->up.data, xin, s->ff_up, nullptr, VIT_FF, VIT_DIM, take_p, stream) ||
            !RF_HIP_CHECK(
                rf_swiglu(s->ff_gate, s->ff_up, take_p * VIT_FF, nullptr, s->ff16, stream)) ||
            !gemm_bf16_in(y->down.data, s->ff16, out, VIT_DIM, VIT_FF, take_p, stream) ||
            !RF_HIP_CHECK(rf_add(res, out, take_p * VIT_DIM, res, stream))) {
            return false;
        }
    }
    return true;
}

/* Runs patch embedding, 30 ViT layers, merger and projector; downloads merged rows into host. */
static bool run_vit(const struct rf_nemochonk_vision *v, const struct vit_scratch *s,
                    const struct rf_image_f32 *prep, uint32_t nx, uint32_t ny,
                    rf_nemochonk_vision_progress_fn progress, void *progress_ctx,
                    rf_nemochonk_vision_trace_fn trace, void *trace_ctx, float *merged_host,
                    hipStream_t stream, bool *cancelled)
{
    const uint32_t patches = nx * ny;
    const uint32_t m_tokens = (nx / VIT_MERGE) * (ny / VIT_MERGE);
    /* Patch embedding + pre_ln */
    if (!RF_HIP_CHECK(rf_vision_im2col_f16(s->chw, prep->width, prep->height, VIT_PATCH,
                                           VIT_PATCH_K_PAD, s->x16, stream)) ||
        !gemm_bf16(v->patch_bf16, s->x16, s->resid, nullptr, VIT_DIM, VIT_PATCH_K_PAD, patches,
                   stream) ||
        !RF_HIP_CHECK(rf_vision_rms_norm(s->resid, v->pre_ln, patches, VIT_DIM, v->eps, s->resid,
                                         nullptr, stream)) ||
        !emit_trace(trace, trace_ctx, "pre_ln", -1, s->resid, (size_t)patches * VIT_DIM, stream)) {
        return false;
    }
    /* 30 ViT layers */
    for (uint32_t l = 0; l < RF_NEMOCHONK_VIT_LAYERS; l++) {
        if (!run_vit_layer(v, s, l, patches, stream) ||
            !emit_trace(trace, trace_ctx, "layer_out", (int)l, s->resid, (size_t)patches * VIT_DIM,
                        stream)) {
            return false;
        }
        if (progress != nullptr) {
            if (!RF_HIP_CHECK(hipStreamSynchronize(stream))) {
                return false;
            }
            if (!progress(progress_ctx, l + 1, RF_NEMOCHONK_VIT_LAYERS)) {
                if (cancelled != nullptr) {
                    *cancelled = true;
                }
                return true;
            }
        }
    }
    /* Merger (RMSNorm -> 2x2 F.unfold -> patch_merger) and MLP projector (mm_1 -> tanh-GELU ->
     * mm_2)
     */
    const uint32_t h = RF_NEMOCHONK_HIDDEN;
    uint16_t *merged16 = (uint16_t *)(void *)s->work;
    return RF_HIP_CHECK(rf_vision_rms_norm(s->resid, v->mm_input_norm, patches, VIT_DIM, v->eps,
                                           s->resid, nullptr, stream)) &&
           RF_HIP_CHECK(rf_vision_merge_2x2_f16(s->resid, nx, ny, VIT_DIM, true, s->x16, stream)) &&
           gemm_bf16(v->merger_bf16, s->x16, nullptr, merged16, VIT_DIM, VIT_MERGER_K, m_tokens,
                     stream) &&
           gemm_bf16(v->mm_1.data, merged16, s->proj_f32, nullptr, h, VIT_DIM, m_tokens, stream) &&
           RF_HIP_CHECK(rf_gelu_tanh(s->proj_f32, m_tokens * h, nullptr, s->x16, stream)) &&
           gemm_bf16_in(v->mm_2.data, s->x16, s->proj_f32, h, h, m_tokens, stream) &&
           RF_HIP_CHECK(hipStreamSynchronize(stream)) &&
           RF_HIP_CHECK(hipMemcpy(merged_host, s->proj_f32, (size_t)m_tokens * h * sizeof(float),
                                  hipMemcpyDeviceToHost));
}

static bool upload_inputs(const struct vit_scratch *s, const struct rf_image_f32 *prep, uint32_t nx,
                          uint32_t ny, hipStream_t stream)
{
    const uint32_t patches = nx * ny;
    const size_t chw_bytes = (size_t)3 * prep->width * prep->height * sizeof(float);
    int32_t *ph = malloc(patches * sizeof *ph);
    int32_t *pw = malloc(patches * sizeof *pw);
    if (ph == nullptr || pw == nullptr) {
        free(pw);
        free(ph);
        return false;
    }
    for (uint32_t i = 0; i < patches; i++) {
        ph[i] = (int32_t)(i / nx);
        pw[i] = (int32_t)(i % nx);
    }
    const bool ok = RF_HIP_CHECK(hipMemcpyAsync(s->chw, prep->data, chw_bytes,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_h, ph, patches * sizeof *ph,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipMemcpyAsync(s->pos_w, pw, patches * sizeof *pw,
                                                hipMemcpyHostToDevice, stream)) &&
                    RF_HIP_CHECK(hipStreamSynchronize(stream));
    free(pw);
    free(ph);
    return ok;
}

/* Inserts v->img_break between each row of the merged grid (p_x x p_y -> p_x * p_y + p_y - 1). */
static float *insert_img_break(const struct rf_nemochonk_vision *v, const float *merged,
                               uint32_t p_x, uint32_t p_y, uint32_t *n_tokens_out)
{
    const uint32_t n_tokens = p_x * p_y + (p_y > 0 ? p_y - 1 : 0);
    const size_t row_bytes = (size_t)RF_NEMOCHONK_HIDDEN * sizeof(float);
    float *out = malloc((size_t)n_tokens * row_bytes);
    if (out == nullptr) {
        return nullptr;
    }
    uint32_t dst = 0;
    for (uint32_t my = 0; my < p_y; my++) {
        memcpy(out + (size_t)dst * RF_NEMOCHONK_HIDDEN,
               merged + (size_t)my * p_x * RF_NEMOCHONK_HIDDEN, (size_t)p_x * row_bytes);
        dst += p_x;
        if (my + 1 < p_y) {
            memcpy(out + (size_t)dst * RF_NEMOCHONK_HIDDEN, v->img_break, row_bytes);
            dst++;
        }
    }
    *n_tokens_out = n_tokens;
    return out;
}

bool rf_nemochonk_vision_encode(const struct rf_nemochonk_vision *v, const struct rf_image_rgb *img,
                                rf_nemochonk_vision_progress_fn progress, void *progress_ctx,
                                rf_nemochonk_vision_trace_fn trace, void *trace_ctx,
                                float **embd_out, uint32_t *n_tokens_out, bool *cancelled)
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
        .kind = RF_IMAGE_PREP_PIXTRAL,
        .patch_size = VIT_PATCH,
        .merge = VIT_MERGE,
        .longest_edge = v->image_size,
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
    const uint32_t p_x = nx / VIT_MERGE;
    const uint32_t p_y = ny / VIT_MERGE;
    const uint32_t m_tokens = p_x * p_y;
    const size_t chw_elems = (size_t)3 * prep.width * prep.height;

    struct vit_scratch s = {0};
    struct carve c = {0};
    lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);
    float *merged = malloc((size_t)m_tokens * RF_NEMOCHONK_HIDDEN * sizeof *merged);
    hipStream_t stream = nullptr;
    bool stream_ok = false;
    bool ok = merged != nullptr && RF_HIP_CHECK(hipMalloc(&s.device, c.used)) &&
              RF_HIP_CHECK(hipStreamCreate(&stream));
    stream_ok = stream != nullptr;
    bool did_cancel = false;
    if (ok) {
        c = (struct carve){.base = s.device};
        lay_out_scratch(&s, chw_elems, patches, m_tokens, &c);
        ok = upload_inputs(&s, &prep, nx, ny, stream) &&
             run_vit(v, &s, &prep, nx, ny, progress, progress_ctx, trace, trace_ctx, merged, stream,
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
        free(merged);
        if (did_cancel && cancelled != nullptr) {
            *cancelled = true;
        }
        return ok;
    }
    uint32_t n_tokens = 0;
    float *final_embd = insert_img_break(v, merged, p_x, p_y, &n_tokens);
    free(merged);
    if (final_embd == nullptr) {
        return false;
    }
    if (trace != nullptr) {
        (void)trace(trace_ctx, "projected_embd", -1, final_embd,
                    (size_t)n_tokens * RF_NEMOCHONK_HIDDEN);
    }
    *embd_out = final_embd;
    *n_tokens_out = n_tokens;
    return true;
}

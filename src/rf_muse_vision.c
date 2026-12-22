/*
 * Muse Glimmer 1.5 ViT-G/14 vision encoder (rf_muse_vision.h):
 * Follows llama.cpp tools/mtmd/models/muse-glimmer.cpp & mtmd-subcontext.cpp.
 */
#include "rf_muse_vision.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_image.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_muse.h"
#include "rf_muse_ops.h"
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
    V_LAYERS = RF_MUSE_VIT_LAYERS,
    V_DIM = RF_MUSE_VIT_DIM,
    V_HEADS = RF_MUSE_VIT_HEADS,
    V_HDIM = RF_MUSE_VIT_HEAD_DIM,
    V_FF = RF_MUSE_VIT_FF,
    V_PATCH = RF_MUSE_VIT_PATCH,
    V_MERGE = RF_MUSE_VIT_MERGE,
    V_PATCH_K = 3 * V_PATCH * V_PATCH, /* 588 */
    V_PATCH_KPAD = RF_MUSE_VIT_PATCH_K_PAD,
    V_POS_SIDE = RF_MUSE_VIT_POS_SIDE,
    V_POS_COUNT = RF_MUSE_VIT_POS_COUNT,
    V_MERGE_DIM = RF_MUSE_VIT_MERGE_DIM,
    V_MLP_DIM = RF_MUSE_VIT_MLP_DIM,
    V_SPARSE_FACTOR = 4,
    V_FFN_CHUNK = 4096,
};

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

static void check_metadata(struct rf_loader *l, struct rf_muse_vision *v)
{
    rf_loader_check_architecture(l);
    if (!l->ok) {
        return;
    }
    struct rf_gguf_string proj = {0};
    const bool has_proj = rf_gguf_get_string(l->g, "clip.vision.projector_type", &proj) ||
                          rf_gguf_get_string(l->g, "clip.projector_type", &proj);
    if (!has_proj || (!rf_gguf_string_eq(proj, "muse-glimmer-1.5") &&
                      !rf_gguf_string_eq(proj, "muse-glimmer"))) {
        rf_loader_fail(l, "mmproj projector_type is not muse-glimmer / muse-glimmer-1.5");
        return;
    }
    v->swap_pos_wh = rf_gguf_string_eq(proj, "muse-glimmer");
    const bool is_1_5 = !v->swap_pos_wh;
    v->video_pool_factor = is_1_5 ? 2u : 1u;
    v->video_max_frame_tokens = is_1_5 ? 256u : 144u;

    const struct rf_gguf_kv *has_v = rf_gguf_find_kv(l->g, "clip.has_vision_encoder");
    if (has_v == nullptr || has_v->type != RF_GGUF_BOOL || has_v->value.u == 0) {
        rf_loader_fail(l, "mmproj has no vision encoder");
        return;
    }
    static const struct {
        const char *key;
        uint64_t want;
    } fixed[] = {
        {"vision.projection_dim", RF_MUSE_HIDDEN}, {"vision.patch_size", V_PATCH},
        {"vision.embedding_length", V_DIM},        {"vision.feed_forward_length", V_FF},
        {"vision.block_count", V_LAYERS},          {"vision.attention.head_count", V_HEADS},
        {"vision.spatial_merge_size", V_MERGE},
    };
    for (size_t i = 0; i < sizeof fixed / sizeof fixed[0]; i++) {
        rf_loader_expect_uint(l, fixed[i].key, fixed[i].want);
    }
    v->eps = rf_loader_float(l, "vision.attention.layer_norm_epsilon");
    v->rope_theta = 10000.0f;
    (void)read_f32_array(l, "clip.vision.image_mean", 3, v->mean);
    (void)read_f32_array(l, "clip.vision.image_std", 3, v->std);
}

struct host_tensors {
    const struct rf_gguf_tensor *patch0;
    const struct rf_gguf_tensor *patch1;
    const struct rf_gguf_tensor *pos;
};

static void find_tensors(struct rf_loader *l, struct rf_muse_vision *v, struct host_tensors *ht)
{
    const uint64_t patch_ne[4] = {V_PATCH, V_PATCH, 3, V_DIM};
    ht->patch0 = rf_loader_find(l, "v.patch_embd.weight", 4, patch_ne, false);
    ht->patch1 = rf_loader_find(l, "v.patch_embd.weight.1", 4, patch_ne, true);
    if (l->ok && ht->patch0->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight must be F32");
    }
    if (l->ok && ht->patch1 != nullptr && ht->patch1->type != RF_F32) {
        rf_loader_fail(l, "v.patch_embd.weight.1 must be F32");
    }
    const uint64_t pos_ne[2] = {V_DIM, V_POS_COUNT};
    ht->pos = rf_loader_find(l, "v.position_embd.weight", 2, pos_ne, false);
    if (l->ok && ht->pos->type != RF_F32) {
        rf_loader_fail(l, "v.position_embd.weight must be F32");
    }

    v->pre_ln_w = rf_loader_vector(l, "v.pre_ln.weight", V_DIM, 1, false);
    v->pre_ln_b = rf_loader_vector(l, "v.pre_ln.bias", V_DIM, 1, false);
    v->post_ln_w = rf_loader_vector(l, "v.post_ln.weight", V_DIM, 1, false);
    v->post_ln_b = rf_loader_vector(l, "v.post_ln.bias", V_DIM, 1, false);

    v->mm_0 = rf_loader_matrix(l, "mm.0.weight", V_MERGE_DIM, V_MLP_DIM, 1, bf16_only);
    v->mm_1 = rf_loader_matrix(l, "mm.1.weight", V_MLP_DIM, V_MLP_DIM, 1, bf16_only);
    v->mm_2 = rf_loader_matrix(l, "mm.2.weight", V_MLP_DIM, RF_MUSE_HIDDEN, 1, bf16_only);

    char name[96];
    for (uint32_t i = 0; i < V_LAYERS && l->ok; i++) {
        struct rf_muse_vit_layer *y = &v->layers[i];
#define VNAME(s) ((void)snprintf(name, sizeof name, "v.blk.%u." s, i), name)
        y->ln1_w = rf_loader_vector(l, VNAME("ln1.weight"), V_DIM, 1, false);
        y->ln1_b = rf_loader_vector(l, VNAME("ln1.bias"), V_DIM, 1, false);
        y->ln2_w = rf_loader_vector(l, VNAME("ln2.weight"), V_DIM, 1, false);
        y->ln2_b = rf_loader_vector(l, VNAME("ln2.bias"), V_DIM, 1, false);
        y->q = rf_loader_matrix(l, VNAME("attn_q.weight"), V_DIM, V_DIM, 1, bf16_only);
        y->q_b = rf_loader_vector(l, VNAME("attn_q.bias"), V_DIM, 1, false);
        y->k = rf_loader_matrix(l, VNAME("attn_k.weight"), V_DIM, V_DIM, 1, bf16_only);
        y->k_b = rf_loader_vector(l, VNAME("attn_k.bias"), V_DIM, 1, false);
        y->v = rf_loader_matrix(l, VNAME("attn_v.weight"), V_DIM, V_DIM, 1, bf16_only);
        y->v_b = rf_loader_vector(l, VNAME("attn_v.bias"), V_DIM, 1, false);
        y->o = rf_loader_matrix(l, VNAME("attn_out.weight"), V_DIM, V_DIM, 1, bf16_only);
        y->o_b = rf_loader_vector(l, VNAME("attn_out.bias"), V_DIM, 1, false);
        y->up = rf_loader_matrix(l, VNAME("ffn_up.weight"), V_DIM, V_FF, 1, bf16_only);
        y->up_b = rf_loader_vector(l, VNAME("ffn_up.bias"), V_FF, 1, false);
        y->down = rf_loader_matrix(l, VNAME("ffn_down.weight"), V_FF, V_DIM, 1, bf16_only);
        y->down_b = rf_loader_vector(l, VNAME("ffn_down.bias"), V_DIM, 1, false);
#undef VNAME
    }
}

static uint16_t *upload_patch_bf16(struct rf_loader *l, const struct rf_gguf_tensor *p0,
                                   const struct rf_gguf_tensor *p1, const char *name)
{
    const size_t elems = (size_t)V_DIM * V_PATCH_KPAD;
    uint16_t *host = calloc(elems, sizeof *host);
    if (host == nullptr) {
        rf_loader_fail(l, "out of memory packing patch_embd");
        return nullptr;
    }
    const float *w0 = (const float *)(const void *)p0->data;
    const float *w1 = p1 != nullptr ? (const float *)(const void *)p1->data : nullptr;
    for (uint32_t r = 0; r < V_DIM; r++) {
        for (uint32_t c = 0; c < V_PATCH_K; c++) {
            const size_t src = (size_t)r * V_PATCH_K + c;
            const float val = w0[src] + (w1 != nullptr ? w1[src] : 0.0f);
            host[(size_t)r * V_PATCH_KPAD + c] = f32_to_bf16(val);
        }
    }
    uint16_t *dev = rf_loader_device_copy(l, host, elems * sizeof *host, name);
    free(host);
    return dev;
}

bool rf_muse_vision_load(const char *path, uint32_t max_tokens, struct rf_muse_vision **out,
                         char *error, size_t error_size)
{
    *out = nullptr;
    if (!rf_gpu_available()) {
        (void)snprintf(error, error_size, "no GPU");
        return false;
    }
    struct rf_muse_vision *v = calloc(1, sizeof *v);
    if (v == nullptr) {
        (void)snprintf(error, error_size, "out of memory");
        return false;
    }
    v->max_tokens = max_tokens > 0 ? max_tokens : RF_MUSE_VIT_DEFAULT_MAX_TOKENS;
    if (!rf_gguf_open(path, &v->gguf, error, error_size)) {
        free(v);
        return false;
    }
    struct rf_loader l = {
        .g = &v->gguf, .arch = "clip", .error = error, .error_size = error_size, .ok = true};
    struct host_tensors ht = {0};
    check_metadata(&l, v);
    if (l.ok) {
        find_tensors(&l, v, &ht);
    }
    if (l.ok) {
        l.host[0] = ht.patch0;
        l.host[1] = ht.patch1;
        l.host[2] = ht.pos;
        const size_t pos_elems = (size_t)V_POS_COUNT * V_DIM;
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
        if (ht.patch1 != nullptr) {
            v->patch1_bf16 = upload_patch_bf16(&l, ht.patch1, nullptr, "patch_embd_1");
        }
    } else {
        v->device = l.device;
    }
    if (!l.ok) {
        rf_muse_vision_free(v);
        return false;
    }
    *out = v;
    return true;
}

void rf_muse_vision_free(struct rf_muse_vision *v)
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

static int32_t clamp_pos(int32_t i)
{
    if (i < 0) {
        return 0;
    }
    if (i >= V_POS_SIDE) {
        return V_POS_SIDE - 1;
    }
    return i;
}

static float clamp01(float x)
{
    if (x < 0.0f) {
        return 0.0f;
    }
    if (x > 1.0f) {
        return 1.0f;
    }
    return x;
}

/* Matches ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR) (align_corners = false, pixel_offset =
 * 0.5f). Output is [grid_h * grid_w, V_DIM] in raster order. */
static void resize_pos_embd(const float *pos, uint32_t grid_w, uint32_t grid_h, bool swap_wh,
                            float *out)
{
    const uint32_t out_w = swap_wh ? grid_h : grid_w;
    const uint32_t out_h = swap_wh ? grid_w : grid_h;
    const float sf0 = (float)out_w / (float)V_POS_SIDE;
    const float sf1 = (float)out_h / (float)V_POS_SIDE;
    for (uint32_t iy = 0; iy < out_h; iy++) {
        const float y = ((float)iy + 0.5f) / sf1 - 0.5f;
        const float yf = floorf(y);
        const int32_t iy0 = (int32_t)yf;
        const int32_t y0 = clamp_pos(iy0);
        const int32_t y1 = clamp_pos(iy0 + 1);
        const float dy = clamp01(y - (float)y0);
        const float wy0 = 1.0f - dy;
        const float wy1 = dy;
        for (uint32_t ix = 0; ix < out_w; ix++) {
            const float x = ((float)ix + 0.5f) / sf0 - 0.5f;
            const float xf = floorf(x);
            const int32_t ix0 = (int32_t)xf;
            const int32_t x0 = clamp_pos(ix0);
            const int32_t x1 = clamp_pos(ix0 + 1);
            const float dx = clamp01(x - (float)x0);
            const float w00 = (1.0f - dx) * wy0;
            const float w10 = dx * wy0;
            const float w01 = (1.0f - dx) * wy1;
            const float w11 = dx * wy1;
            const float *a = pos + ((size_t)y0 * V_POS_SIDE + (size_t)x0) * V_DIM;
            const float *b = pos + ((size_t)y0 * V_POS_SIDE + (size_t)x1) * V_DIM;
            const float *c = pos + ((size_t)y1 * V_POS_SIDE + (size_t)x0) * V_DIM;
            const float *d = pos + ((size_t)y1 * V_POS_SIDE + (size_t)x1) * V_DIM;
            float *dst = out + ((size_t)iy * out_w + ix) * V_DIM;
            for (uint32_t k = 0; k < V_DIM; k++) {
                dst[k] = a[k] * w00 + b[k] * w10 + c[k] * w01 + d[k] * w11;
            }
        }
    }
}

struct vit_scratch {
    void *device;
    float *chw;
    float *resid;
    float *work;
    uint16_t *x16;
    int32_t *sp_perm;
    int32_t *inv_perm;
    int32_t *pos_w;
    int32_t *pos_h;
    void *stage;
    float *q_f32, *k_f32;
    uint16_t *q16, *k16, *v16, *attn16;
    float *ff_up;
    uint16_t *ff16;
    uint16_t *merge16;
    float *mlp_a, *mlp_b;
    uint16_t *mlp16;
    float *proj_out;
};

static void lay_out_scratch(struct vit_scratch *s, size_t chw_elems, uint32_t patches,
                            uint32_t m_tokens, struct carve *c)
{
    const size_t p = patches;
    const size_t chunk = p < V_FFN_CHUNK ? p : V_FFN_CHUNK;
    const size_t patch_x16 = p * V_PATCH_KPAD;
    const size_t dim_x16 = p * V_DIM;
    const size_t x16_elems = patch_x16 > dim_x16 ? patch_x16 : dim_x16;

    const size_t qf_bytes = align256(p * V_DIM * sizeof(float));
    const size_t q16_bytes = align256(p * V_DIM * sizeof(uint16_t));
    const size_t attn_stage = 2 * qf_bytes + 4 * q16_bytes;
    const size_t ffn_stage =
        align256(chunk * V_FF * sizeof(float)) + align256(chunk * V_FF * sizeof(uint16_t));
    const size_t proj_stage = align256((size_t)m_tokens * V_MERGE_DIM * sizeof(uint16_t)) +
                              align256((size_t)m_tokens * V_MLP_DIM * sizeof(float)) +
                              align256((size_t)m_tokens * V_MLP_DIM * sizeof(uint16_t)) +
                              align256((size_t)m_tokens * RF_MUSE_HIDDEN * sizeof(float));
    size_t stage_bytes = attn_stage > ffn_stage ? attn_stage : ffn_stage;
    if (proj_stage > stage_bytes) {
        stage_bytes = proj_stage;
    }

    s->chw = take(c, chw_elems, sizeof(float));
    s->resid = take(c, p * V_DIM, sizeof(float));
    s->work = take(c, p * V_DIM, sizeof(float));
    s->x16 = take(c, x16_elems, sizeof(uint16_t));
    s->sp_perm = take(c, p, sizeof(int32_t));
    s->inv_perm = take(c, p, sizeof(int32_t));
    s->pos_w = take(c, p, sizeof(int32_t));
    s->pos_h = take(c, p, sizeof(int32_t));
    s->stage = take(c, stage_bytes, 1);

    if (s->stage != nullptr) {
        uint8_t *base = s->stage;
        s->q_f32 = (float *)(void *)base;
        s->k_f32 = (float *)(void *)(base + qf_bytes);
        s->q16 = (uint16_t *)(void *)(base + 2 * qf_bytes);
        s->k16 = (uint16_t *)(void *)(base + 2 * qf_bytes + q16_bytes);
        s->v16 = (uint16_t *)(void *)(base + 2 * qf_bytes + 2 * q16_bytes);
        s->attn16 = (uint16_t *)(void *)(base + 2 * qf_bytes + 3 * q16_bytes);

        const size_t ff_step = align256(chunk * V_FF * sizeof(float));
        s->ff_up = (float *)(void *)base;
        s->ff16 = (uint16_t *)(void *)(base + ff_step);

        size_t off = 0;
        s->merge16 = (uint16_t *)(void *)(base + off);
        off += align256((size_t)m_tokens * V_MERGE_DIM * sizeof(uint16_t));
        s->mlp_a = (float *)(void *)(base + off);
        s->mlp_b = s->mlp_a;
        off += align256((size_t)m_tokens * V_MLP_DIM * sizeof(float));
        s->mlp16 = (uint16_t *)(void *)(base + off);
        off += align256((size_t)m_tokens * V_MLP_DIM * sizeof(uint16_t));
        s->proj_out = (float *)(void *)(base + off);
    }
}

static bool gemm_bf16(const uint8_t *w, const uint16_t *x16, float *y, uint16_t *y16,
                      const float *bias, uint32_t rows, uint32_t k, uint32_t tokens, bool x_bf16,
                      hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x16, .y = y, .bias = bias, .y16 = y16, .rows = rows, .x_bf16 = x_bf16};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

static bool emit_trace(rf_muse_vision_trace_fn trace, void *ctx, const char *name, int layer,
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

struct vit_host_layout {
    int32_t *sp_perm;
    int32_t *inv_perm;
    int32_t *pos_w;
    int32_t *pos_h;
    uint32_t *win_lens;
    float *pos_embd;
    uint32_t n_wins;
};

static void vit_host_layout_free(struct vit_host_layout *l)
{
    free(l->sp_perm);
    free(l->inv_perm);
    free(l->pos_w);
    free(l->pos_h);
    free(l->win_lens);
    free(l->pos_embd);
    *l = (struct vit_host_layout){0};
}

static bool vit_build_host_layout(const struct rf_muse_vision *v, uint32_t grid_w, uint32_t grid_h,
                                  uint32_t n_tok, struct vit_host_layout *l)
{
    const uint32_t nwin_h = (grid_h + V_POS_SIDE - 1) / V_POS_SIDE;
    const uint32_t nwin_w = (grid_w + V_POS_SIDE - 1) / V_POS_SIDE;
    const uint32_t max_wins = nwin_h * nwin_w;

    l->sp_perm = calloc(n_tok, sizeof *l->sp_perm);
    l->inv_perm = calloc(n_tok, sizeof *l->inv_perm);
    l->pos_w = calloc(n_tok, sizeof *l->pos_w);
    l->pos_h = calloc(n_tok, sizeof *l->pos_h);
    l->win_lens = calloc(max_wins, sizeof *l->win_lens);
    l->pos_embd = calloc((size_t)n_tok * V_DIM, sizeof *l->pos_embd);
    if (l->sp_perm == nullptr || l->inv_perm == nullptr || l->pos_w == nullptr ||
        l->pos_h == nullptr || l->win_lens == nullptr || l->pos_embd == nullptr) {
        vit_host_layout_free(l);
        return false;
    }

    uint32_t p_idx = 0;
    for (uint32_t wy = 0; wy < nwin_h; wy++) {
        for (uint32_t wx = 0; wx < nwin_w; wx++) {
            uint32_t cnt = 0;
            for (uint32_t hh = 0; hh < V_POS_SIDE; hh++) {
                const uint32_t gy = wy * V_POS_SIDE + hh;
                if (gy >= grid_h) {
                    continue;
                }
                for (uint32_t ww = 0; ww < V_POS_SIDE; ww++) {
                    const uint32_t gx = wx * V_POS_SIDE + ww;
                    if (gx < grid_w) {
                        l->sp_perm[p_idx++] = (int32_t)(gy * grid_w + gx);
                        cnt++;
                    }
                }
            }
            if (cnt > 0) {
                l->win_lens[l->n_wins++] = cnt;
            }
        }
    }
    for (uint32_t i = 0; i < n_tok; i++) {
        const uint32_t orig = (uint32_t)l->sp_perm[i];
        l->pos_w[i] = (int32_t)(orig % grid_w) + 1; /* 1-indexed */
        l->pos_h[i] = (int32_t)(orig / grid_w) + 1;
        l->inv_perm[orig] = (int32_t)i;
    }
    resize_pos_embd(v->pos_embd, grid_w, grid_h, v->swap_pos_wh, l->pos_embd);
    return true;
}

static bool vit_run_attention(const struct vit_scratch *s, uint32_t il, uint32_t n_tok,
                              const uint32_t *win_lens, uint32_t n_wins, float attn_scale,
                              hipStream_t stream)
{
    const bool is_global = (il == V_LAYERS - 1) || ((il + 1) % V_SPARSE_FACTOR == 0);
    if (is_global || n_wins == 1) {
        const struct rf_vision_attention_args aa = {
            .q16 = s->q16,
            .k16 = s->k16,
            .v16 = s->v16,
            .tokens = n_tok,
            .heads = V_HEADS,
            .dim = V_HDIM,
            .scale = attn_scale,
            .out16 = s->attn16,
        };
        return RF_HIP_CHECK(rf_vision_attention(&aa, stream));
    }
    uint32_t off = 0;
    for (uint32_t wi = 0; wi < n_wins; wi++) {
        const uint32_t wlen = win_lens[wi];
        const size_t el = (size_t)off * V_DIM;
        const struct rf_vision_attention_args aa = {
            .q16 = s->q16 + el,
            .k16 = s->k16 + el,
            .v16 = s->v16 + el,
            .tokens = wlen,
            .heads = V_HEADS,
            .dim = V_HDIM,
            .scale = attn_scale,
            .out16 = s->attn16 + el,
        };
        if (!RF_HIP_CHECK(rf_vision_attention(&aa, stream))) {
            return false;
        }
        off += wlen;
    }
    return true;
}

static bool vit_run_layer(const struct rf_muse_vision *v, const struct vit_scratch *s, uint32_t il,
                          uint32_t n_tok, const uint32_t *win_lens, uint32_t n_wins,
                          float attn_scale, rf_muse_vision_trace_fn trace, void *trace_ctx,
                          hipStream_t stream)
{
    const struct rf_muse_vit_layer *ly = &v->layers[il];
    bool ok = RF_HIP_CHECK(rf_layer_norm(s->resid, ly->ln1_w, ly->ln1_b, n_tok, V_DIM, v->eps,
                                         nullptr, s->x16, stream));
    ok = ok && gemm_bf16(ly->q.data, s->x16, s->q_f32, nullptr, ly->q_b, V_DIM, V_DIM, n_tok, false,
                         stream);
    ok = ok && gemm_bf16(ly->k.data, s->x16, s->k_f32, nullptr, ly->k_b, V_DIM, V_DIM, n_tok, false,
                         stream);
    ok = ok && gemm_bf16(ly->v.data, s->x16, nullptr, s->v16, ly->v_b, V_DIM, V_DIM, n_tok, false,
                         stream);
    ok = ok && RF_HIP_CHECK(rf_rope_2d(s->q_f32, s->pos_w, s->pos_h, n_tok, V_HEADS, V_HDIM,
                                       v->rope_theta, false, nullptr, s->q16, stream));
    ok = ok && RF_HIP_CHECK(rf_rope_2d(s->k_f32, s->pos_w, s->pos_h, n_tok, V_HEADS, V_HDIM,
                                       v->rope_theta, false, nullptr, s->k16, stream));
    ok = ok && vit_run_attention(s, il, n_tok, win_lens, n_wins, attn_scale, stream);
    ok = ok && gemm_bf16(ly->o.data, s->attn16, s->work, nullptr, ly->o_b, V_DIM, V_DIM, n_tok,
                         false, stream);
    ok = ok && RF_HIP_CHECK(rf_add(s->resid, s->work, n_tok * V_DIM, s->resid, stream));
    ok = ok && RF_HIP_CHECK(rf_layer_norm(s->resid, ly->ln2_w, ly->ln2_b, n_tok, V_DIM, v->eps,
                                          nullptr, s->x16, stream));
    for (uint32_t t0 = 0; t0 < n_tok && ok; t0 += V_FFN_CHUNK) {
        const uint32_t tn = n_tok - t0 < V_FFN_CHUNK ? n_tok - t0 : V_FFN_CHUNK;
        ok = gemm_bf16(ly->up.data, s->x16 + (size_t)t0 * V_DIM, s->ff_up, nullptr, ly->up_b, V_FF,
                       V_DIM, tn, false, stream) &&
             RF_HIP_CHECK(rf_gelu_erf(s->ff_up, tn * V_FF, nullptr, s->ff16, stream)) &&
             gemm_bf16(ly->down.data, s->ff16, s->work + (size_t)t0 * V_DIM, nullptr, ly->down_b,
                       V_DIM, V_FF, tn, true, stream);
    }
    ok = ok && RF_HIP_CHECK(rf_add(s->resid, s->work, n_tok * V_DIM, s->resid, stream));
    return ok && emit_trace(trace, trace_ctx, "layer_out", (int)il, s->resid, (size_t)n_tok * V_DIM,
                            stream);
}

static bool vit_patch_embed(const struct rf_muse_vision *v, const struct vit_scratch *s,
                            const struct rf_image_f32 *fimg, const struct rf_image_f32 *fimg1,
                            uint32_t n_tok, hipStream_t stream)
{
    if (!RF_HIP_CHECK(rf_vision_im2col_f16(s->chw, fimg->width, fimg->height, V_PATCH, V_PATCH_KPAD,
                                           s->x16, stream))) {
        return false;
    }
    if (fimg1 == nullptr) {
        return gemm_bf16((const uint8_t *)v->patch_bf16, s->x16, s->resid, nullptr, nullptr, V_DIM,
                         V_PATCH_KPAD, n_tok, false, stream);
    }
    const size_t chw_bytes = (size_t)3 * fimg->width * fimg->height * sizeof(float);
    const uint16_t *w1 = v->patch1_bf16 != nullptr ? v->patch1_bf16 : v->patch0_bf16;
    bool ok = gemm_bf16((const uint8_t *)v->patch0_bf16, s->x16, s->resid, nullptr, nullptr, V_DIM,
                        V_PATCH_KPAD, n_tok, false, stream) &&
              RF_HIP_CHECK(
                  hipMemcpyAsync(s->chw, fimg1->data, chw_bytes, hipMemcpyHostToDevice, stream)) &&
              RF_HIP_CHECK(rf_vision_im2col_f16(s->chw, fimg->width, fimg->height, V_PATCH,
                                                V_PATCH_KPAD, s->x16, stream)) &&
              gemm_bf16((const uint8_t *)w1, s->x16, s->q_f32, nullptr, nullptr, V_DIM,
                        V_PATCH_KPAD, n_tok, false, stream) &&
              RF_HIP_CHECK(rf_add(s->resid, s->q_f32, n_tok * V_DIM, s->resid, stream));
    if (ok && v->patch1_bf16 == nullptr) {
        ok = RF_HIP_CHECK(rf_scale(s->resid, n_tok * V_DIM, 0.5f, s->resid, stream));
    }
    return ok;
}

static bool vit_upload_and_stem(const struct rf_muse_vision *v, const struct vit_scratch *s,
                                const struct rf_image_f32 *fimg, const struct rf_image_f32 *fimg1,
                                const struct vit_host_layout *l, uint32_t n_tok,
                                rf_muse_vision_trace_fn trace, void *trace_ctx, hipStream_t stream)
{
    const size_t chw_elems = (size_t)3 * fimg->width * fimg->height;
    bool ok = RF_HIP_CHECK(hipMemcpyAsync(s->chw, fimg->data, chw_elems * sizeof(float),
                                          hipMemcpyHostToDevice, stream));
    ok = ok && emit_trace(trace, trace_ctx, "inp_raw", -1, s->chw, chw_elems, stream);
    ok = ok &&
         RF_HIP_CHECK(hipMemcpyAsync(s->work, l->pos_embd, (size_t)n_tok * V_DIM * sizeof(float),
                                     hipMemcpyHostToDevice, stream));
    ok = ok && RF_HIP_CHECK(hipMemcpyAsync(s->sp_perm, l->sp_perm, n_tok * sizeof(int32_t),
                                           hipMemcpyHostToDevice, stream));
    ok = ok && RF_HIP_CHECK(hipMemcpyAsync(s->inv_perm, l->inv_perm, n_tok * sizeof(int32_t),
                                           hipMemcpyHostToDevice, stream));
    ok = ok && RF_HIP_CHECK(hipMemcpyAsync(s->pos_w, l->pos_w, n_tok * sizeof(int32_t),
                                           hipMemcpyHostToDevice, stream));
    ok = ok && RF_HIP_CHECK(hipMemcpyAsync(s->pos_h, l->pos_h, n_tok * sizeof(int32_t),
                                           hipMemcpyHostToDevice, stream));
    ok = ok && vit_patch_embed(v, s, fimg, fimg1, n_tok, stream);
    ok = ok && RF_HIP_CHECK(rf_add(s->resid, s->work, n_tok * V_DIM, s->resid, stream));
    ok = ok &&
         emit_trace(trace, trace_ctx, "after_posemb", -1, s->resid, (size_t)n_tok * V_DIM, stream);
    ok = ok && RF_HIP_CHECK(rf_muse_gather_rows(s->resid, nullptr, s->sp_perm, n_tok, V_DIM,
                                                s->work, stream));
    ok = ok && RF_HIP_CHECK(hipMemcpyAsync(s->resid, s->work, (size_t)n_tok * V_DIM * sizeof(float),
                                           hipMemcpyDeviceToDevice, stream));
    ok = ok &&
         emit_trace(trace, trace_ctx, "after_sp_perm", -1, s->resid, (size_t)n_tok * V_DIM, stream);
    ok = ok && RF_HIP_CHECK(rf_layer_norm(s->resid, v->pre_ln_w, v->pre_ln_b, n_tok, V_DIM, v->eps,
                                          s->resid, nullptr, stream));
    return ok &&
           emit_trace(trace, trace_ctx, "pre_ln", -1, s->resid, (size_t)n_tok * V_DIM, stream);
}

static bool vit_run_projector(const struct rf_muse_vision *v, const struct vit_scratch *s,
                              uint32_t grid_w, uint32_t grid_h, uint32_t pool_factor,
                              uint32_t n_tok, uint32_t m_tokens, rf_muse_vision_trace_fn trace,
                              void *trace_ctx, hipStream_t stream, float **embd_out)
{
    bool ok = RF_HIP_CHECK(rf_layer_norm(s->resid, v->post_ln_w, v->post_ln_b, n_tok, V_DIM, v->eps,
                                         s->resid, nullptr, stream));
    ok = ok && RF_HIP_CHECK(rf_muse_gather_rows(s->resid, nullptr, s->inv_perm, n_tok, V_DIM,
                                                s->work, stream));
    ok = ok &&
         emit_trace(trace, trace_ctx, "after_inv_perm", -1, s->work, (size_t)n_tok * V_DIM, stream);
    const float *merge_src = s->work;
    uint32_t merge_w = grid_w;
    uint32_t merge_h = grid_h;
    if (pool_factor == 2u) {
        ok = ok && RF_HIP_CHECK(rf_muse_pool_2x2(s->work, grid_w, grid_h, V_DIM, s->resid, stream));
        merge_w = grid_w / 2u;
        merge_h = grid_h / 2u;
        merge_src = s->resid;
        ok = ok && emit_trace(trace, trace_ctx, "after_video_pool", -1, s->resid,
                              (size_t)merge_w * merge_h * V_DIM, stream);
    }
    ok = ok && RF_HIP_CHECK(rf_vision_merge_2x2_f16(merge_src, merge_w, merge_h, V_DIM, true,
                                                    s->merge16, stream));
    ok = ok && gemm_bf16(v->mm_0.data, s->merge16, s->mlp_a, nullptr, nullptr, V_MLP_DIM,
                         V_MERGE_DIM, m_tokens, false, stream);
    ok = ok && RF_HIP_CHECK(rf_gelu_erf(s->mlp_a, m_tokens * V_MLP_DIM, nullptr, s->mlp16, stream));
    ok = ok && gemm_bf16(v->mm_1.data, s->mlp16, s->mlp_b, nullptr, nullptr, V_MLP_DIM, V_MLP_DIM,
                         m_tokens, true, stream);
    ok = ok && RF_HIP_CHECK(rf_gelu_erf(s->mlp_b, m_tokens * V_MLP_DIM, nullptr, s->mlp16, stream));
    ok = ok && gemm_bf16(v->mm_2.data, s->mlp16, s->proj_out, nullptr, nullptr, RF_MUSE_HIDDEN,
                         V_MLP_DIM, m_tokens, true, stream);
    ok = ok && emit_trace(trace, trace_ctx, "projected", -1, s->proj_out,
                          (size_t)m_tokens * RF_MUSE_HIDDEN, stream);
    if (!ok) {
        return false;
    }
    const size_t out_bytes = (size_t)m_tokens * RF_MUSE_HIDDEN * sizeof(float);
    float *embd = malloc(out_bytes);
    if (embd == nullptr) {
        return false;
    }
    ok =
        RF_HIP_CHECK(hipMemcpyAsync(embd, s->proj_out, out_bytes, hipMemcpyDeviceToHost, stream)) &&
        RF_HIP_CHECK(hipStreamSynchronize(stream));
    if (!ok) {
        free(embd);
        return false;
    }
    *embd_out = embd;
    return true;
}

static bool encode_prepared(const struct rf_muse_vision *v, const struct rf_image_f32 *fimg,
                            const struct rf_image_f32 *fimg1, uint32_t pool_factor,
                            rf_muse_vision_progress_fn progress, void *progress_ctx,
                            rf_muse_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                            uint32_t *n_tokens_out, bool *cancelled)
{
    const uint32_t grid_w = fimg->width / V_PATCH;
    const uint32_t grid_h = fimg->height / V_PATCH;
    const uint32_t n_tok = grid_w * grid_h;
    const uint32_t eff_ds = V_MERGE * pool_factor;
    const uint32_t m_tokens = (grid_w / eff_ds) * (grid_h / eff_ds);
    const size_t chw_elems = (size_t)3 * fimg->width * fimg->height;

    struct vit_host_layout layout = {0};
    if (!vit_build_host_layout(v, grid_w, grid_h, n_tok, &layout)) {
        return false;
    }

    struct vit_scratch s = {0};
    struct carve count = {0};
    lay_out_scratch(&s, chw_elems, n_tok, m_tokens, &count);

    hipStream_t stream = nullptr;
    bool ok =
        RF_HIP_CHECK(hipStreamCreate(&stream)) && RF_HIP_CHECK(hipMalloc(&s.device, count.used));
    if (ok) {
        struct carve c = {.base = s.device};
        lay_out_scratch(&s, chw_elems, n_tok, m_tokens, &c);
        ok = vit_upload_and_stem(v, &s, fimg, fimg1, &layout, n_tok, trace, trace_ctx, stream);
    }

    const float attn_scale = 1.0f / sqrtf((float)V_HDIM);
    bool did_cancel = false;
    for (uint32_t il = 0; il < V_LAYERS && ok; il++) {
        if (progress != nullptr) {
            ok = RF_HIP_CHECK(hipStreamSynchronize(stream));
            if (ok && !progress(progress_ctx, il, V_LAYERS)) {
                did_cancel = true;
                break;
            }
        }
        if (ok) {
            ok = vit_run_layer(v, &s, il, n_tok, layout.win_lens, layout.n_wins, attn_scale, trace,
                               trace_ctx, stream);
        }
    }

    float *embd = nullptr;
    if (ok && !did_cancel) {
        ok = vit_run_projector(v, &s, grid_w, grid_h, pool_factor, n_tok, m_tokens, trace,
                               trace_ctx, stream, &embd);
    }

    if (s.device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(s.device));
    }
    if (stream != nullptr) {
        (void)RF_HIP_CHECK(hipStreamDestroy(stream));
    }
    vit_host_layout_free(&layout);

    if (!ok) {
        free(embd);
        return false;
    }
    if (did_cancel) {
        free(embd);
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return true;
    }
    *embd_out = embd;
    *n_tokens_out = m_tokens;
    return true;
}

bool rf_muse_vision_encode(const struct rf_muse_vision *v, const struct rf_image_rgb *img,
                           rf_muse_vision_progress_fn progress, void *progress_ctx,
                           rf_muse_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                           uint32_t *n_tokens_out, bool *cancelled)
{
    *embd_out = nullptr;
    *n_tokens_out = 0;
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (v == nullptr || img == nullptr) {
        return false;
    }
    const struct rf_image_prep_params pp = {
        .kind = RF_IMAGE_PREP_MUSE,
        .patch_size = V_PATCH,
        .merge = V_MERGE,
        .pool_factor = 1u,
        .max_tokens = v->max_tokens,
        .mean = {v->mean[0], v->mean[1], v->mean[2]},
        .std = {v->std[0], v->std[1], v->std[2]},
    };
    struct rf_image_f32 fimg = {0};
    char err[128] = "";
    if (!rf_image_prep(img, &pp, &fimg, err, sizeof err)) {
        return false;
    }
    const bool ok = encode_prepared(v, &fimg, nullptr, 1u, progress, progress_ctx, trace, trace_ctx,
                                    embd_out, n_tokens_out, cancelled);
    rf_image_f32_free(&fimg);
    return ok;
}

bool rf_muse_vision_encode_pair(const struct rf_muse_vision *v, const struct rf_image_rgb *frame0,
                                const struct rf_image_rgb *frame1,
                                rf_muse_vision_progress_fn progress, void *progress_ctx,
                                rf_muse_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                                uint32_t *n_tokens_out, bool *cancelled)
{
    *embd_out = nullptr;
    *n_tokens_out = 0;
    if (cancelled != nullptr) {
        *cancelled = false;
    }
    if (v == nullptr || frame0 == nullptr || frame1 == nullptr) {
        return false;
    }
    const struct rf_image_prep_params pp = {
        .kind = RF_IMAGE_PREP_MUSE,
        .patch_size = V_PATCH,
        .merge = V_MERGE,
        .pool_factor = v->video_pool_factor,
        .max_tokens = v->video_max_frame_tokens,
        .mean = {v->mean[0], v->mean[1], v->mean[2]},
        .std = {v->std[0], v->std[1], v->std[2]},
    };
    struct rf_image_f32 fimg0 = {0};
    struct rf_image_f32 fimg1 = {0};
    char err[128] = "";
    if (!rf_image_prep(frame0, &pp, &fimg0, err, sizeof err) ||
        !rf_image_prep(frame1, &pp, &fimg1, err, sizeof err) || fimg0.width != fimg1.width ||
        fimg0.height != fimg1.height) {
        rf_image_f32_free(&fimg0);
        rf_image_f32_free(&fimg1);
        return false;
    }
    const bool ok = encode_prepared(v, &fimg0, &fimg1, v->video_pool_factor, progress, progress_ctx,
                                    trace, trace_ctx, embd_out, n_tokens_out, cancelled);
    rf_image_f32_free(&fimg0);
    rf_image_f32_free(&fimg1);
    return ok;
}

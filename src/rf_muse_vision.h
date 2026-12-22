#ifndef RF_MUSE_VISION_H
#define RF_MUSE_VISION_H

/*
 * Muse Glimmer 1.5 ViT-G/14 vision encoder (mmproj-Muse-Glimmer-1.5-30B-BF16.gguf):
 * 50-layer ViT (dim 1536, 16 heads x d=96, FFN 8960, exact erf GELU, LayerNorm eps 1e-5,
 * 2D RoPE theta=10000, 3:1 sparse 32x32 window / global + last global attention), 2x2
 * channel-outer pixel-shuffle downsample (6144), and 3-layer MLP projector (6144 -> 4096 ->
 * 4096 -> 6656).
 */

#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_muse.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_MUSE_VIT_LAYERS = 50,
    RF_MUSE_VIT_DIM = 1536,
    RF_MUSE_VIT_HEADS = 16,
    RF_MUSE_VIT_HEAD_DIM = 96,
    RF_MUSE_VIT_FF = 8960,
    RF_MUSE_VIT_PATCH = 14,
    RF_MUSE_VIT_MERGE = 2,
    RF_MUSE_VIT_PATCH_K_PAD = 592, /* 3 * 14 * 14 = 588 rounded up to multiple of 16 */
    RF_MUSE_VIT_POS_SIDE = 32,     /* 32 x 32 = 1024 learned position embeddings */
    RF_MUSE_VIT_POS_COUNT = RF_MUSE_VIT_POS_SIDE * RF_MUSE_VIT_POS_SIDE,
    RF_MUSE_VIT_MERGE_DIM = 4 * RF_MUSE_VIT_DIM, /* 6144 */
    RF_MUSE_VIT_MLP_DIM = 4096,
    RF_MUSE_VIT_DEFAULT_MAX_TOKENS = 1024, /* 32 x 32 merged tokens */
};

typedef bool (*rf_muse_vision_trace_fn)(void *ctx, const char *name, int layer, float *data,
                                        size_t count);

typedef bool (*rf_muse_vision_progress_fn)(void *ctx, uint32_t done, uint32_t total);

struct rf_muse_vit_layer {
    const float *ln1_w, *ln1_b;
    const float *ln2_w, *ln2_b;
    struct rf_weight q, k, v, o;
    const float *q_b, *k_b, *v_b, *o_b;
    struct rf_weight up, down;
    const float *up_b, *down_b;
};

struct rf_muse_vision {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;

    bool swap_pos_wh;                /* true for muse-glimmer 1.0, false for muse-glimmer-1.5 */
    uint32_t video_pool_factor;      /* 2 for 1.5, 1 for 1.0 */
    uint32_t video_max_frame_tokens; /* 256 for 1.5, 144 for 1.0 */
    uint32_t max_tokens;
    float eps;
    float rope_theta;
    float mean[3];
    float std[3];

    /* Summed temporal patch_embd (still) and separate temporal slices (video) [1536, 592] BF16. */
    uint16_t *patch_bf16;
    uint16_t *patch0_bf16;
    uint16_t *patch1_bf16; /* null if legacy mmproj has no v.patch_embd.weight.1 */
    /* Host copy of v.position_embd.weight: [1024, 1536] F32. */
    float *pos_embd;

    const float *pre_ln_w, *pre_ln_b;
    const float *post_ln_w, *post_ln_b;
    struct rf_weight mm_0; /* 6144 -> 4096 */
    struct rf_weight mm_1; /* 4096 -> 4096 */
    struct rf_weight mm_2; /* 4096 -> 6656 */

    struct rf_muse_vit_layer layers[RF_MUSE_VIT_LAYERS];
};

[[nodiscard]] bool rf_muse_vision_load(const char *path, uint32_t max_tokens,
                                       struct rf_muse_vision **out, char *error, size_t error_size);

void rf_muse_vision_free(struct rf_muse_vision *v);

[[nodiscard]] bool rf_muse_vision_encode(const struct rf_muse_vision *v,
                                         const struct rf_image_rgb *img,
                                         rf_muse_vision_progress_fn progress, void *progress_ctx,
                                         rf_muse_vision_trace_fn trace, void *trace_ctx,
                                         float **embd_out, uint32_t *n_tokens_out, bool *cancelled);

/*
 * Encodes a temporal pair of video frames (frame0, frame1) via Conv3d(pt=2) using patch0 and
 * patch1 separately, plus Muse Glimmer 1.5's 2x2 post-ViT spatial average pool before
 * pixel-shuffle downsample.
 */
[[nodiscard]] bool
rf_muse_vision_encode_pair(const struct rf_muse_vision *v, const struct rf_image_rgb *frame0,
                           const struct rf_image_rgb *frame1, rf_muse_vision_progress_fn progress,
                           void *progress_ctx, rf_muse_vision_trace_fn trace, void *trace_ctx,
                           float **embd_out, uint32_t *n_tokens_out, bool *cancelled);

#endif

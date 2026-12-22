#ifndef RF_QWEN4_VISION_H
#define RF_QWEN4_VISION_H

/*
 * Qwen4 35B-A3B's vision encoder (clip.projector_type = "qwen3vl_merger"):
 * loads the BF16 mmproj GGUF onto the GPU and encodes RGB images into RF_QWEN4_HIDDEN-wide
 * embedding rows (27-layer ViT with two-frame temporal patch conv + bias, align-corners
 * bilinear-interpolated 48x48 learned position embeddings, 2D NeoX vision M-RoPE, LayerNorm +
 * bias, fused QKV with d_head=72 padded to 80, tanh-GELU FFN, post_ln, and 4608->4608->2048
 * tanh-GELU MLP projector).
 */

#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_qwen4.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_QWEN4_VIT_LAYERS = 27,
    RF_QWEN4_VIT_DIM = 1152,
    RF_QWEN4_VIT_HEADS = 16,
    RF_QWEN4_VIT_HEAD_DIM = 72,
    RF_QWEN4_VIT_HEAD_PAD = 80, /* 72 padded to 80 for 16x16x16 WMMA attention */
    RF_QWEN4_VIT_FF = 4304,
    RF_QWEN4_VIT_PATCH = 16,
    RF_QWEN4_VIT_MERGE = 2,
    RF_QWEN4_VIT_MERGE_DIM = 4608, /* 2 * 2 * 1152 */
    RF_QWEN4_VIT_PATCH_K = 768,    /* 3 * 16 * 16 (multiple of 256) */
    RF_QWEN4_VIT_POS_SIDE = 48,    /* 48 x 48 learned position grid */
    RF_QWEN4_VIT_MIN_TOKENS = 8,
    RF_QWEN4_VIT_DEFAULT_MAX_TOKENS = 2116, /* 46 * 46 */
    RF_QWEN4_VIT_LIMIT_MAX_TOKENS = 16384,
};

struct rf_qwen4_vit_layer {
    const float *ln1_w;
    const float *ln1_b;
    const float *ln2_w;
    const float *ln2_b;
    struct rf_weight qkv;
    const float *qkv_b;
    struct rf_weight o;
    const float *o_b;
    struct rf_weight up;
    const float *up_b;
    struct rf_weight down;
    const float *down_b;
};

struct rf_qwen4_vision {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;
    uint8_t *patch_bf16;  /* device: VIT_DIM x VIT_PATCH_K BF16 (patch0 + patch1, still) */
    uint8_t *patch0_bf16; /* device: VIT_DIM x VIT_PATCH_K BF16 (temporal frame 0) */
    uint8_t *patch1_bf16; /* device: VIT_DIM x VIT_PATCH_K BF16 (temporal frame 1) */

    uint32_t max_tokens; /* merged token cap (0 -> RF_QWEN4_VIT_DEFAULT_MAX_TOKENS) */
    float eps;
    float rope_theta;
    float mean[3];
    float std[3];

    float *pos_embd; /* host: 48 x 48 x VIT_DIM F32 */

    const float *patch_bias;
    const float *post_ln_w;
    const float *post_ln_b;
    struct rf_weight mm_0; /* VIT_MERGE_DIM -> VIT_MERGE_DIM */
    const float *mm_0_b;
    struct rf_weight mm_2; /* VIT_MERGE_DIM -> RF_QWEN4_HIDDEN */
    const float *mm_2_b;
    struct rf_qwen4_vit_layer layers[RF_QWEN4_VIT_LAYERS];
};

/*
 * Optional per-stage trace callback (names match llama.cpp's mtmd dump: "patch_bias",
 * "inp_pos_emb", "layer_out" with layer 0..26, "norm_b" with layer 27, "projected_embd" with
 * layer -1). `host` holds `count` floats; returning true copies `host` back to the device so
 * the next stage runs on it (teacher forcing).
 */
typedef bool (*rf_qwen4_vision_trace_fn)(void *ctx, const char *name, int layer, float *host,
                                         size_t count);

/* Progress callback between ViT layers (done of total). Return false to cancel. */
typedef bool (*rf_qwen4_vision_progress_fn)(void *ctx, uint32_t done, uint32_t total);

/*
 * Loads the qwen3vl_merger mmproj GGUF file onto the GPU. max_tokens sets the merged-token cap
 * (0 uses RF_QWEN4_VIT_DEFAULT_MAX_TOKENS; values are clamped to [RF_QWEN4_VIT_MIN_TOKENS,
 * RF_QWEN4_VIT_LIMIT_MAX_TOKENS]). On failure returns false with a message in error (if
 * non-null) and leaves *out untouched.
 */
[[nodiscard]] bool rf_qwen4_vision_load(const char *path, uint32_t max_tokens,
                                        struct rf_qwen4_vision **out, char *error,
                                        size_t error_size);

void rf_qwen4_vision_free(struct rf_qwen4_vision *v);

/*
 * Encodes an RGB image into *embd_out (*n_tokens_out rows of RF_QWEN4_HIDDEN floats, caller
 * frees with free()) and writes the merged grid dimensions to *grid_w_out and *grid_h_out (if
 * non-null; n_tokens = grid_w * grid_h). Calls progress between ViT layers if non-null; if
 * progress returns false, sets *cancelled = true (if non-null), frees scratch, leaves
 * *embd_out null and returns true. Returns false on error.
 */
[[nodiscard]] bool rf_qwen4_vision_encode(const struct rf_qwen4_vision *v,
                                          const struct rf_image_rgb *img,
                                          rf_qwen4_vision_progress_fn progress, void *progress_ctx,
                                          rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                                          float **embd_out, uint32_t *n_tokens_out,
                                          uint32_t *grid_w_out, uint32_t *grid_h_out,
                                          bool *cancelled);

/*
 * Encodes a temporal pair of video frames (frame0, frame1) via Conv3d(pt=2) using patch0 and
 * patch1 separately (matching llama.cpp's qwen3vl build_inp_temporal_merge for n_batch == 2).
 * Both frames must have the same dimensions (already sized by rf_video_decode_*).
 */
[[nodiscard]] bool
rf_qwen4_vision_encode_pair(const struct rf_qwen4_vision *v, const struct rf_image_rgb *frame0,
                            const struct rf_image_rgb *frame1, rf_qwen4_vision_progress_fn progress,
                            void *progress_ctx, rf_qwen4_vision_trace_fn trace, void *trace_ctx,
                            float **embd_out, uint32_t *n_tokens_out, uint32_t *grid_w_out,
                            uint32_t *grid_h_out, bool *cancelled);

#endif

#ifndef RF_INKLING_VISION_H
#define RF_INKLING_VISION_H

/*
 * Inkling 2 Mini's vision encoder (clip.vision.projector_type = "inkling2v"):
 * loads the BF16 mmproj GGUF onto the GPU and encodes RGB images into RF_INKLING_HIDDEN-wide
 * embedding rows (23-layer ViT with CLS token, bilinear-interpolated 32x32 learned position
 * embeddings, 2D RoPE w/h, LayerNorm + bias, layer scale, erf-GELU, 2x2 spatial merge and
 * 4096->4096->2304 erf-GELU MLP projector).
 */

#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_inkling_model.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_INKLING_VIT_LAYERS = 23,
    RF_INKLING_VIT_DIM = 1024,
    RF_INKLING_VIT_HEADS = 16,
    RF_INKLING_VIT_HEAD_DIM = 64,
    RF_INKLING_VIT_FF = 4096,
    RF_INKLING_VIT_PATCH = 20,
    RF_INKLING_VIT_MERGE = 2,
    RF_INKLING_VIT_MERGE_DIM = 4096,   /* 2 * 2 * 1024 */
    RF_INKLING_VIT_PATCH_K_PAD = 1280, /* 3 * 20 * 20 = 1200 padded to 256 */
    RF_INKLING_VIT_POS_SIDE = 32,      /* 32 x 32 learned position grid */
    RF_INKLING_VIT_DEFAULT_MAX_TOKENS = 1024,
    RF_INKLING_VIT_LIMIT_MAX_TOKENS = 4096,
};

struct rf_inkling_vit_layer {
    const float *ln1_w;
    const float *ln1_b;
    const float *ln2_w;
    const float *ln2_b;
    const float *ls1;
    const float *ls2;
    struct rf_weight q;
    const float *q_b;
    struct rf_weight k;
    const float *k_b;
    struct rf_weight v;
    const float *v_b;
    struct rf_weight o;
    const float *o_b;
    struct rf_weight up;
    const float *up_b;
    struct rf_weight down;
    const float *down_b;
};

struct rf_inkling_vision {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;
    uint8_t *patch_bf16; /* device: VIT_DIM x VIT_PATCH_K_PAD BF16 (padded from F32) */

    uint32_t max_tokens; /* merged token cap (0 -> RF_INKLING_VIT_DEFAULT_MAX_TOKENS) */
    float eps;
    float rope_theta;
    float mean[3];
    float std[3];

    float *pos_embd;                    /* host: 32 x 32 x VIT_DIM F32 */
    float cls_embd[RF_INKLING_VIT_DIM]; /* host: class_embd + class_position_embd */

    const float *pre_ln_w;
    const float *pre_ln_b;
    struct rf_weight mm_1; /* VIT_MERGE_DIM -> VIT_MERGE_DIM */
    struct rf_weight mm_2; /* VIT_MERGE_DIM -> RF_INKLING_HIDDEN */
    struct rf_inkling_vit_layer layers[RF_INKLING_VIT_LAYERS];
};

/*
 * Optional per-stage trace callback (names match llama.cpp's mtmd dump: "patch_embd",
 * "embeddings", "pre_ln", "layer_out" with layer 0..22, "projected_embd" with layer -1).
 * `host` holds `count` floats; returning true copies `host` back to the device so the next
 * stage runs on it (teacher forcing).
 */
typedef bool (*rf_inkling_vision_trace_fn)(void *ctx, const char *name, int layer, float *host,
                                           size_t count);

/* Progress callback between ViT layers (done of total). Return false to cancel. */
typedef bool (*rf_inkling_vision_progress_fn)(void *ctx, uint32_t done, uint32_t total);

/*
 * Loads the inkling2v mmproj GGUF file onto the GPU. max_tokens sets the merged-token cap
 * (0 uses RF_INKLING_VIT_DEFAULT_MAX_TOKENS; values above RF_INKLING_VIT_LIMIT_MAX_TOKENS
 * are clamped to the model limit). On failure returns false with a message in error (if
 * non-null) and leaves *out untouched.
 */
[[nodiscard]] bool rf_inkling_vision_load(const char *path, uint32_t max_tokens,
                                          struct rf_inkling_vision **out, char *error,
                                          size_t error_size);

void rf_inkling_vision_free(struct rf_inkling_vision *v);

/*
 * Encodes an RGB image into *embd_out (*n_tokens_out rows of RF_INKLING_HIDDEN floats,
 * caller frees with free()). Calls progress between ViT layers if non-null; if progress
 * returns false, sets *cancelled = true (if non-null), frees scratch, leaves *embd_out null
 * and returns true. Returns false on error.
 */
[[nodiscard]] bool rf_inkling_vision_encode(const struct rf_inkling_vision *v,
                                            const struct rf_image_rgb *img,
                                            rf_inkling_vision_progress_fn progress,
                                            void *progress_ctx, rf_inkling_vision_trace_fn trace,
                                            void *trace_ctx, float **embd_out,
                                            uint32_t *n_tokens_out, bool *cancelled);

#endif

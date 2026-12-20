#ifndef RF_NEMOCHONK_VISION_H
#define RF_NEMOCHONK_VISION_H

/*
 * NemoChonk Nano's Pixtral vision encoder (clip.projector_type = "pixtral"):
 * loads the BF16 mmproj GGUF onto the GPU and encodes RGB images into RF_NEMOCHONK_HIDDEN-wide
 * embedding rows (including [IMG_BREAK] rows between merged grid lines).
 */

#include "rf_gguf.h"
#include "rf_image.h"
#include "rf_nemochonk.h"
#include "rf_weight.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_NEMOCHONK_VIT_LAYERS = 30,
    RF_NEMOCHONK_VIT_DIM = 2048,
    RF_NEMOCHONK_VIT_HEADS = 16,
    RF_NEMOCHONK_VIT_HEAD_DIM = 128,
    RF_NEMOCHONK_VIT_FF = 6144,
    RF_NEMOCHONK_VIT_PATCH = 14,
    RF_NEMOCHONK_VIT_MERGE = 2,
    RF_NEMOCHONK_VIT_PATCH_K_PAD = 768, /* 3 * 14 * 14 = 588 padded to 256 */
    RF_NEMOCHONK_VIT_DEFAULT_MAX_TOKENS = 2116,
    RF_NEMOCHONK_VIT_IMAGE_SIZE = 1540,
};

struct rf_nemochonk_vit_layer {
    const float *ln1;
    const float *ln2;
    struct rf_weight q;
    struct rf_weight k;
    struct rf_weight v;
    struct rf_weight o;
    struct rf_weight gate;
    struct rf_weight up;
    struct rf_weight down;
};

struct rf_nemochonk_vision {
    struct rf_gguf gguf;
    uint8_t *device;
    size_t device_size;
    uint8_t *patch_bf16;  /* device: VIT_DIM x VIT_PATCH_K_PAD BF16 (padded from F32) */
    uint8_t *merger_bf16; /* device: VIT_DIM x (4 * VIT_DIM) BF16 (converted from F32) */

    uint32_t max_tokens; /* merged token cap (0 -> RF_NEMOCHONK_VIT_DEFAULT_MAX_TOKENS) */
    uint32_t image_size; /* longest edge cap (1540) */
    float eps;
    float rope_theta;
    float mean[3];
    float std[3];

    const float *pre_ln;
    const float *mm_input_norm;
    struct rf_weight mm_1; /* VIT_DIM -> HIDDEN */
    struct rf_weight mm_2; /* HIDDEN -> HIDDEN */
    float img_break[RF_NEMOCHONK_HIDDEN];
    struct rf_nemochonk_vit_layer layers[RF_NEMOCHONK_VIT_LAYERS];
};

/*
 * Optional per-stage trace callback (names match llama.cpp's mtmd dump: "pre_ln",
 * "layer_out" with layer 0..29, "projected_embd" with layer -1). `host` holds `count` floats;
 * returning true copies `host` back to the device so the next stage runs on it (teacher forcing).
 */
typedef bool (*rf_nemochonk_vision_trace_fn)(void *ctx, const char *name, int layer, float *host,
                                             size_t count);

/* Progress callback between ViT layers (done of total). Return false to cancel. */
typedef bool (*rf_nemochonk_vision_progress_fn)(void *ctx, uint32_t done, uint32_t total);

/*
 * Loads the Pixtral mmproj GGUF file onto the GPU. max_tokens sets the merged-token cap
 * (0 uses RF_NEMOCHONK_VIT_DEFAULT_MAX_TOKENS). On failure returns false with a message in
 * error (if non-null) and leaves *out untouched.
 */
[[nodiscard]] bool rf_nemochonk_vision_load(const char *path, uint32_t max_tokens,
                                            struct rf_nemochonk_vision **out, char *error,
                                            size_t error_size);

void rf_nemochonk_vision_free(struct rf_nemochonk_vision *v);

/*
 * Encodes an RGB image into *embd_out (*n_tokens_out rows of RF_NEMOCHONK_HIDDEN floats,
 * caller frees with free()). Calls progress between ViT layers if non-null; if progress
 * returns false, sets *cancelled = true (if non-null), frees scratch, leaves *embd_out null
 * and returns true. Returns false on error.
 */
[[nodiscard]] bool
rf_nemochonk_vision_encode(const struct rf_nemochonk_vision *v, const struct rf_image_rgb *img,
                           rf_nemochonk_vision_progress_fn progress, void *progress_ctx,
                           rf_nemochonk_vision_trace_fn trace, void *trace_ctx, float **embd_out,
                           uint32_t *n_tokens_out, bool *cancelled);

#endif

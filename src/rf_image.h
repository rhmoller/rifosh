#ifndef RF_IMAGE_H
#define RF_IMAGE_H

/*
 * Still-image decoding (via vendored Wuffs) and model-specific resizing and normalization,
 * matching llama.cpp's mtmd image preprocessors.
 */

#include <stddef.h>
#include <stdint.h>

enum {
    RF_IMAGE_MAX_DIM = 16384,
    RF_IMAGE_MAX_PIXELS = 64u * 1024u * 1024u /* 64 MP cap checked before decoding */
};

/* Decoded 8-bit RGB image, interleaved RGBRGB... (width * height * 3 bytes). */
struct rf_image_rgb {
    uint32_t width;
    uint32_t height;
    uint8_t *pixels;
};

/* Preprocessed float32 image, planar CHW (3 * width * height floats: R, G, B planes). */
struct rf_image_f32 {
    uint32_t width;
    uint32_t height;
    float *data;
};

enum rf_image_prep_kind {
    RF_IMAGE_PREP_PIXTRAL,
    RF_IMAGE_PREP_INKLING,
    RF_IMAGE_PREP_QWEN,
    RF_IMAGE_PREP_QWEN_VIDEO,
    RF_IMAGE_PREP_MUSE
};

struct rf_image_prep_params {
    enum rf_image_prep_kind kind;
    uint32_t patch_size;   /* pixels per patch side (14, 20 or 16) */
    uint32_t merge;        /* spatial merge factor (2) */
    uint32_t pool_factor;  /* Muse 1.5 video spatial pool factor (0 or 1: none, 2: 2x2 pool) */
    uint32_t longest_edge; /* Pixtral: longest edge cap (1540); 0 otherwise */
    uint32_t min_tokens;   /* merged token lower bound (0: disabled) */
    uint32_t max_tokens;   /* merged token upper bound (0: disabled) */
    float mean[3];
    float std[3];
};

/*
 * Decodes an image (JPEG, PNG, GIF, BMP, TGA, PNM; WebP refused) from memory into *out.
 * Checks dimensions from the header against RF_IMAGE_MAX_DIM and RF_IMAGE_MAX_PIXELS before
 * allocating. Alpha is dropped without premultiplication; EXIF orientation is not applied.
 * On failure *out is zeroed and error (if non-null) holds a short reason.
 */
[[nodiscard]] bool rf_image_decode(const uint8_t *bytes, size_t len, struct rf_image_rgb *out,
                                   char *error, size_t error_size);

void rf_image_rgb_free(struct rf_image_rgb *img);

/*
 * Resizes and normalizes `src` according to `params`, writing a planar CHW float32 image to
 * *out. On failure *out is zeroed and error (if non-null) holds a short reason.
 */
[[nodiscard]] bool rf_image_prep(const struct rf_image_rgb *src,
                                 const struct rf_image_prep_params *params,
                                 struct rf_image_f32 *out, char *error, size_t error_size);

void rf_image_f32_free(struct rf_image_f32 *img);

#endif

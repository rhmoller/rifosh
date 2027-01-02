#include "rf_file.h"
#include "rf_image.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Builds a tiny valid binary PPM (P6) image in memory. */
static size_t make_ppm(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t *buf,
                       size_t cap)
{
    const int hdr = snprintf((char *)buf, cap, "P6\n%u %u\n255\n", w, h);
    if (hdr <= 0 || (size_t)hdr + (size_t)w * h * 3 > cap) {
        return 0;
    }
    size_t pos = (size_t)hdr;
    for (size_t i = 0; i < (size_t)w * h; i++) {
        buf[pos++] = r;
        buf[pos++] = g;
        buf[pos++] = b;
    }
    return pos;
}

RF_TEST(decode_ppm_and_reject_invalid)
{
    uint8_t ppm[512];
    const size_t n = make_ppm(4, 3, 10, 20, 30, ppm, sizeof ppm);
    RF_REQUIRE(n > 0);

    struct rf_image_rgb img = {0};
    char err[128] = "";
    RF_REQUIRE(rf_image_decode(ppm, n, &img, err, sizeof err));
    RF_CHECK_UINT_EQ(img.width, 4);
    RF_CHECK_UINT_EQ(img.height, 3);
    RF_CHECK_UINT_EQ(img.pixels[0], 10);
    RF_CHECK_UINT_EQ(img.pixels[1], 20);
    RF_CHECK_UINT_EQ(img.pixels[2], 30);
    rf_image_rgb_free(&img);

    /* Valid 4x3 lossless WebP (10, 20, 30) decoded via libwebp; malformed WebP refused. */
    static const uint8_t valid_webp[] = {
        0x52, 0x49, 0x46, 0x46, 0x1e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56,
        0x50, 0x38, 0x4c, 0x11, 0x00, 0x00, 0x00, 0x2f, 0x03, 0x80, 0x00, 0x00, 0x07,
        0x50, 0x8a, 0x2a, 0xd4, 0xa3, 0xff, 0x81, 0x88, 0xe8, 0x7f, 0x00, 0x00,
    };
#ifdef RIFOSH_HAVE_WEBP
    RF_REQUIRE(rf_image_decode(valid_webp, sizeof valid_webp, &img, err, sizeof err));
    RF_CHECK_UINT_EQ(img.width, 4);
    RF_CHECK_UINT_EQ(img.height, 3);
    RF_CHECK_UINT_EQ(img.pixels[0], 10);
    RF_CHECK_UINT_EQ(img.pixels[1], 20);
    RF_CHECK_UINT_EQ(img.pixels[2], 30);
    rf_image_rgb_free(&img);
#else
    RF_CHECK(!rf_image_decode(valid_webp, sizeof valid_webp, &img, err, sizeof err));
    RF_CHECK(strstr(err, "libwebp") != nullptr);
#endif

    const uint8_t bad_webp[] = "RIFF\x10\x00\x00\x00WEBPVP8 ";
    RF_CHECK(!rf_image_decode(bad_webp, sizeof bad_webp - 1, &img, err, sizeof err));

    /* Empty / garbage refused. */
    RF_CHECK(!rf_image_decode(nullptr, 0, &img, err, sizeof err));
    const uint8_t junk[] = "not an image";
    RF_CHECK(!rf_image_decode(junk, sizeof junk - 1, &img, err, sizeof err));

    /* Oversized header (exceeds RF_IMAGE_MAX_DIM and RF_IMAGE_MAX_PIXELS) refused before decode. */
    const char huge_ppm[] = "P6\n20000 20000\n255\n\x00\x00\x00";
    RF_CHECK(
        !rf_image_decode((const uint8_t *)huge_ppm, sizeof huge_ppm - 1, &img, err, sizeof err));
    RF_CHECK(strstr(err, "limit") != nullptr);
}

RF_PROPERTY(prep_invariants_all_three_models, 200)
{
    const uint32_t w = 1 + (uint32_t)rf_gen_below(gen, 120);
    const uint32_t h = 1 + (uint32_t)rf_gen_below(gen, 120);
    const uint32_t kind_idx = (uint32_t)rf_gen_below(gen, 3);
    const uint8_t r = (uint8_t)rf_gen_below(gen, 256);
    const uint8_t g = (uint8_t)rf_gen_below(gen, 256);
    const uint8_t b = (uint8_t)rf_gen_below(gen, 256);

    const size_t n_pix = (size_t)w * h;
    static uint8_t pixels[120 * 120 * 3];
    for (size_t i = 0; i < n_pix; i++) {
        pixels[3 * i + 0] = r;
        pixels[3 * i + 1] = g;
        pixels[3 * i + 2] = b;
    }
    const struct rf_image_rgb src = {.width = w, .height = h, .pixels = pixels};

    struct rf_image_prep_params p = {0};
    if (kind_idx == 0) {
        p = (struct rf_image_prep_params){.kind = RF_IMAGE_PREP_PIXTRAL,
                                          .patch_size = 14,
                                          .merge = 2,
                                          .longest_edge = 1540,
                                          .max_tokens = 16,
                                          .mean = {0.48145466f, 0.4578275f, 0.40821073f},
                                          .std = {0.26862954f, 0.26130258f, 0.27577711f}};
    } else if (kind_idx == 1) {
        p = (struct rf_image_prep_params){.kind = RF_IMAGE_PREP_INKLING,
                                          .patch_size = 20,
                                          .merge = 2,
                                          .max_tokens = 16,
                                          .mean = {0.5f, 0.5f, 0.5f},
                                          .std = {0.5f, 0.5f, 0.5f}};
    } else {
        p = (struct rf_image_prep_params){.kind = RF_IMAGE_PREP_QWEN,
                                          .patch_size = 16,
                                          .merge = 2,
                                          .min_tokens = 4,
                                          .max_tokens = 16,
                                          .mean = {0.5f, 0.5f, 0.5f},
                                          .std = {0.5f, 0.5f, 0.5f}};
    }

    struct rf_image_f32 dst = {0};
    char err[128] = "";
    RF_REQUIRE(rf_image_prep(&src, &p, &dst, err, sizeof err));

    const uint32_t align = p.patch_size * p.merge;
    RF_CHECK(dst.width > 0 && dst.width % align == 0);
    RF_CHECK(dst.height > 0 && dst.height % align == 0);
    const uint32_t tokens = (dst.width / align) * (dst.height / align);
    RF_CHECK(tokens >= 1 && tokens <= p.max_tokens);

    /* Constant input color stays constant (within float tolerance) in all non-padded pixels. */
    const float want[3] = {((float)r / 255.0f - p.mean[0]) / p.std[0],
                           ((float)g / 255.0f - p.mean[1]) / p.std[1],
                           ((float)b / 255.0f - p.mean[2]) / p.std[2]};
    const float pad_v[3] = {(-1.0f - p.mean[0] * 255.0f) / (p.std[0] * 255.0f),
                            (-1.0f - p.mean[1] * 255.0f) / (p.std[1] * 255.0f),
                            (-1.0f - p.mean[2] * 255.0f) / (p.std[2] * 255.0f)};
    const size_t dst_pix = (size_t)dst.width * dst.height;
    for (size_t c = 0; c < 3; c++) {
        for (size_t i = 0; i < dst_pix; i++) {
            const float v = dst.data[c * dst_pix + i];
            RF_CHECK(isfinite(v));
            const float d_want = fabsf(v - want[c]);
            const float d_pad = fabsf(v - pad_v[c]);
            if (p.kind == RF_IMAGE_PREP_INKLING) {
                RF_CHECK(d_want < 1e-4f || d_pad < 1e-4f);
            } else {
                RF_CHECK(d_want < 1e-4f);
            }
        }
    }

    rf_image_f32_free(&dst);
}

static void check_golden_pixtral(const char *img_path, const char *golden_dir, uint32_t max_tokens)
{
    uint8_t *raw = nullptr;
    size_t raw_len = 0;
    if (!rf_read_file(img_path, &raw, &raw_len)) {
        return; /* golden files not present on this machine */
    }
    char path[512];
    (void)snprintf(path, sizeof path, "%s/rgb.bin", golden_dir);
    uint8_t *golden_rgb = nullptr;
    size_t golden_rgb_len = 0;
    if (!rf_read_file(path, &golden_rgb, &golden_rgb_len)) {
        free(raw);
        return;
    }

    struct rf_image_rgb rgb = {0};
    char err[128] = "";
    RF_REQUIRE(rf_image_decode(raw, raw_len, &rgb, err, sizeof err));
    RF_CHECK_UINT_EQ((size_t)rgb.width * rgb.height * 3, golden_rgb_len);
    RF_CHECK_MEM_EQ(rgb.pixels, golden_rgb, golden_rgb_len);

    (void)snprintf(path, sizeof path, "%s/step-000/00000-inp_raw.rft", golden_dir);
    struct rf_tensor ref = {0};
    RF_REQUIRE(rf_tensor_load(path, &ref, err, sizeof err));
    RF_CHECK_UINT_EQ(ref.dtype, RF_DTYPE_F32);

    const struct rf_image_prep_params p = {.kind = RF_IMAGE_PREP_PIXTRAL,
                                           .patch_size = 14,
                                           .merge = 2,
                                           .longest_edge = 1540,
                                           .max_tokens = max_tokens,
                                           .mean = {0.48145466f, 0.4578275f, 0.40821073f},
                                           .std = {0.26862954f, 0.26130258f, 0.27577711f}};
    struct rf_image_f32 got = {0};
    RF_REQUIRE(rf_image_prep(&rgb, &p, &got, err, sizeof err));
    RF_CHECK_UINT_EQ(got.width, (uint32_t)ref.ne[0]);
    RF_CHECK_UINT_EQ(got.height, (uint32_t)ref.ne[1]);
    RF_CHECK_UINT_EQ(ref.ne[2], 3);
    RF_CHECK_UINT_EQ((size_t)got.width * got.height * 3, ref.count);

    const float *ref_data = ref.data;
    RF_CHECK_F32_ARRAY_NEAR(got.data, ref_data, ref.count, 1e-6, 0.0);

    rf_image_f32_free(&got);
    rf_tensor_free(&ref);
    rf_image_rgb_free(&rgb);
    free(golden_rgb);
    free(raw);
}

RF_TEST(matches_nemochonk_golden_pixels)
{
    const char *exact = getenv("RIFOSH_NEMOCHONK_VISION_EXACT_DIR");
    const char *resize = getenv("RIFOSH_NEMOCHONK_VISION_RESIZE_DIR");
    const char *home = getenv("HOME");
    char img_exact[512] = "";
    char dir_exact[512] = "";
    char img_resize[512] = "";
    char dir_resize[512] = "";
    if (home != nullptr) {
        (void)snprintf(img_exact, sizeof img_exact, "%s/models/nemochonk/golden/test-112x84.jpg",
                       home);
        (void)snprintf(dir_exact, sizeof dir_exact, "%s/models/nemochonk/golden/cpu-vision-exact",
                       home);
        (void)snprintf(img_resize, sizeof img_resize, "%s/models/nemochonk/golden/test-640x488.jpg",
                       home);
        (void)snprintf(dir_resize, sizeof dir_resize,
                       "%s/models/nemochonk/golden/cpu-vision-resize", home);
    }
    check_golden_pixtral(img_exact, exact != nullptr ? exact : dir_exact, 64);
    check_golden_pixtral(img_resize, resize != nullptr ? resize : dir_resize, 64);
}

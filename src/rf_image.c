#include "rf_image.h"

#include "wuffs-image.h"

#ifdef RIFOSH_HAVE_WEBP
#include <webp/decode.h>
#ifdef __has_feature
#if __has_feature(memory_sanitizer)
#include <sanitizer/msan_interface.h>
#define RF_MSAN_UNPOISON(ptr, sz) __msan_unpoison((ptr), (sz))
#endif
#endif
#ifndef RF_MSAN_UNPOISON
#define RF_MSAN_UNPOISON(ptr, sz) ((void)(ptr), (void)(sz))
#endif
#endif

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static bool fail(char *error, size_t error_size, const char *msg)
{
    if (error != nullptr && error_size > 0) {
        const size_t n = strlen(msg) < error_size - 1 ? strlen(msg) : error_size - 1;
        memcpy(error, msg, n);
        error[n] = '\0';
    }
    return false;
}

static bool is_webp(const uint8_t *bytes, size_t len)
{
    return len >= 12 && memcmp(bytes, "RIFF", 4) == 0 && memcmp(bytes + 8, "WEBP", 4) == 0;
}

static bool decode_webp(const uint8_t *bytes, size_t len, struct rf_image_rgb *out, char *error,
                        size_t error_size)
{
#ifdef RIFOSH_HAVE_WEBP
    int w = 0;
    int h = 0;
    if (!WebPGetInfo(bytes, len, &w, &h)) {
        return fail(error, error_size, "unsupported or malformed WebP image");
    }
    RF_MSAN_UNPOISON(&w, sizeof w);
    RF_MSAN_UNPOISON(&h, sizeof h);
    if (w <= 0 || h <= 0) {
        return fail(error, error_size, "invalid image dimensions");
    }
    if ((uint64_t)w > RF_IMAGE_MAX_DIM || (uint64_t)h > RF_IMAGE_MAX_DIM ||
        (uint64_t)w * (uint64_t)h > RF_IMAGE_MAX_PIXELS) {
        return fail(error, error_size, "image dimensions exceed limit");
    }
    const size_t stride = (size_t)w * 3u;
    const size_t rgb_bytes = stride * (size_t)h;
    uint8_t *rgb = malloc(rgb_bytes);
    if (rgb == nullptr) {
        return fail(error, error_size, "out of memory decoding WebP image");
    }
    if (WebPDecodeRGBInto(bytes, len, rgb, rgb_bytes, (int)stride) == nullptr) {
        free(rgb);
        return fail(error, error_size, "failed to decode WebP image");
    }
    RF_MSAN_UNPOISON(rgb, rgb_bytes);
    out->width = (uint32_t)w;
    out->height = (uint32_t)h;
    out->pixels = rgb;
    return true;
#else
    (void)bytes;
    (void)len;
    (void)out;
    return fail(error, error_size, "WebP images are not supported (built without libwebp)");
#endif
}

bool rf_image_decode(const uint8_t *bytes, size_t len, struct rf_image_rgb *out, char *error,
                     size_t error_size)
{
    *out = (struct rf_image_rgb){0};
    if (bytes == nullptr || len == 0) {
        return fail(error, error_size, "image data is empty");
    }
    if (len > (size_t)INT_MAX) {
        return fail(error, error_size, "image data is too large");
    }
    if (is_webp(bytes, len)) {
        return decode_webp(bytes, len, out, error, error_size);
    }

    int w = 0;
    int h = 0;
    if (!wuffs_image_info_from_memory(bytes, len, &w, &h)) {
        return fail(error, error_size, "unsupported or malformed image");
    }
    if (w <= 0 || h <= 0) {
        return fail(error, error_size, "invalid image dimensions");
    }
    if ((uint64_t)w > RF_IMAGE_MAX_DIM || (uint64_t)h > RF_IMAGE_MAX_DIM ||
        (uint64_t)w * (uint64_t)h > RF_IMAGE_MAX_PIXELS) {
        return fail(error, error_size, "image dimensions exceed limit");
    }

    int dw = 0;
    int dh = 0;
    unsigned char *rgb = wuffs_image_load_rgb_from_memory(bytes, len, &dw, &dh);
    if (rgb == nullptr) {
        return fail(error, error_size, "failed to decode image");
    }
    if (dw != w || dh != h) {
        wuffs_image_free(rgb);
        return fail(error, error_size, "decoded image dimensions do not match header");
    }
    out->width = (uint32_t)dw;
    out->height = (uint32_t)dh;
    out->pixels = rgb;
    return true;
}

void rf_image_rgb_free(struct rf_image_rgb *img)
{
    if (img->pixels != nullptr) {
        wuffs_image_free(img->pixels);
    }
    *img = (struct rf_image_rgb){0};
}

void rf_image_f32_free(struct rf_image_f32 *img)
{
    free(img->data);
    *img = (struct rf_image_f32){0};
}

/* ---------------------------------------------------------------- target sizing */

struct size_2d {
    int width;
    int height;
};

struct size_opts {
    int align;
    int min_pixels;
    int max_pixels;
    int longest_edge;
    bool round_half_even;
};

static int align_up(int v, int align)
{
    return ((v + align - 1) / align) * align;
}

static int round_by_factor(float x, int factor, bool half_even)
{
    const float q = x / (float)factor;
    const float r = half_even ? nearbyintf(q) : roundf(q);
    return (int)r * factor;
}

static int ceil_by_factor(float x, int factor)
{
    const float c = ceilf(x / (float)factor);
    return (int)c * factor;
}

static int floor_by_factor(float x, int factor)
{
    const float f = floorf(x / (float)factor);
    return (int)f * factor;
}

static int imax(int a, int b)
{
    return a > b ? a : b;
}

static int imin(int a, int b)
{
    return a < b ? a : b;
}

static struct size_2d limit_long_edge(struct size_2d s, int align, int max_pixels)
{
    if ((int64_t)s.width * s.height > max_pixels) {
        if (s.width > s.height) {
            s.width = imax(align, (max_pixels / s.height / align) * align);
        } else {
            s.height = imax(align, (max_pixels / s.width / align) * align);
        }
    }
    return s;
}

/* Matches llama.cpp img_tool::calc_size_preserved_ratio. */
static struct size_2d calc_size_preserved_ratio(struct size_2d inp, struct size_opts opts)
{
    const int width = inp.width;
    const int height = inp.height;
    if (width <= 0 || height <= 0) {
        return (struct size_2d){0, 0};
    }

    int w_bar = 0;
    int h_bar = 0;
    if (opts.longest_edge > 0) {
        const float sw = (float)opts.longest_edge / (float)width;
        const float sh = (float)opts.longest_edge / (float)height;
        const float scale = sw < sh ? sw : sh;
        w_bar = ceil_by_factor((float)width * scale, opts.align);
        h_bar = ceil_by_factor((float)height * scale, opts.align);
    } else {
        w_bar = imax(opts.align, round_by_factor((float)width, opts.align, opts.round_half_even));
        h_bar = imax(opts.align, round_by_factor((float)height, opts.align, opts.round_half_even));
    }

    if (opts.max_pixels > 0 && (int64_t)h_bar * w_bar > opts.max_pixels) {
        const float beta = sqrtf((float)height * (float)width / (float)opts.max_pixels);
        h_bar = imax(opts.align, floor_by_factor((float)height / beta, opts.align));
        w_bar = imax(opts.align, floor_by_factor((float)width / beta, opts.align));
    } else if (opts.min_pixels > 0 && (int64_t)h_bar * w_bar < opts.min_pixels) {
        const float beta = sqrtf((float)opts.min_pixels / ((float)height * (float)width));
        h_bar = ceil_by_factor((float)height * beta, opts.align);
        w_bar = ceil_by_factor((float)width * beta, opts.align);
    }

    struct size_2d res = {.width = w_bar, .height = h_bar};
    if (opts.max_pixels > 0) {
        res = limit_long_edge(res, opts.align, opts.max_pixels);
    }
    return res;
}

/* ---------------------------------------------------------------- OpenCV float bicubic */

struct cv_filter {
    int idx[4];
    float w[4];
};

static struct cv_filter *build_cv_filters(int in, int out)
{
    struct cv_filter *res = malloc((size_t)out * sizeof *res);
    if (res == nullptr) {
        return nullptr;
    }
    const double scale = (double)in / (double)out;
    const float a = -0.75f;
    for (int i = 0; i < out; i++) {
        const float pos = (float)(((double)i + 0.5) * scale - 0.5);
        const float fl = floorf(pos);
        const int base = (int)fl;
        const float x = pos - (float)base;
        const float y = 1.0f - x;
        struct cv_filter *f = &res[i];
        for (int j = 0; j < 4; j++) {
            f->idx[j] = imax(0, imin(base + j - 1, in - 1));
        }
        const float ax = (a + 2.0f) * x;
        const float ay = (a + 2.0f) * y;
        const float t0 = a * x * y * y;
        const float t1 = (ax - (a + 3.0f)) * x * x;
        const float t2 = (ay - (a + 3.0f)) * y * y;
        f->w[0] = t0;
        f->w[1] = t1 + 1.0f;
        f->w[2] = t2 + 1.0f;
        f->w[3] = 1.0f - f->w[0] - f->w[1] - f->w[2];
    }
    return res;
}

/* Matches llama.cpp mtmd_image_f32::resize_bicubic_opencv followed by normalize into planar CHW. */
static bool resize_opencv_chw(const struct rf_image_rgb *src, int dst_w, int dst_h,
                              const float mean[3], const float std[3], struct rf_image_f32 *out,
                              char *error, size_t error_size)
{
    const size_t n_pix = (size_t)dst_w * (size_t)dst_h;
    float *chw = malloc(n_pix * 3 * sizeof *chw);
    if (chw == nullptr) {
        return fail(error, error_size, "out of memory");
    }

    const int src_w = (int)src->width;
    const int src_h = (int)src->height;
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t p = 0; p < n_pix; p++) {
            const uint8_t *px = src->pixels + p * 3;
            chw[p] = ((float)px[0] / 255.0f - mean[0]) / std[0];
            chw[n_pix + p] = ((float)px[1] / 255.0f - mean[1]) / std[1];
            chw[2 * n_pix + p] = ((float)px[2] / 255.0f - mean[2]) / std[2];
        }
        out->width = (uint32_t)dst_w;
        out->height = (uint32_t)dst_h;
        out->data = chw;
        return true;
    }

    struct cv_filter *cols = build_cv_filters(src_w, dst_w);
    struct cv_filter *rows = build_cv_filters(src_h, dst_h);
    if (cols == nullptr || rows == nullptr) {
        free(cols);
        free(rows);
        free(chw);
        return fail(error, error_size, "out of memory");
    }

    for (int ry = 0; ry < dst_h; ry++) {
        const struct cv_filter *row = &rows[ry];
        for (int cx = 0; cx < dst_w; cx++) {
            const struct cv_filter *col = &cols[cx];
            float rgb[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; j++) {
                const uint8_t *srow = src->pixels + (size_t)row->idx[j] * (size_t)src_w * 3;
                for (int i = 0; i < 4; i++) {
                    const uint8_t *px = srow + (size_t)col->idx[i] * 3;
                    const float w = col->w[i] * row->w[j];
                    const float p0 = (float)px[0] * w;
                    const float p1 = (float)px[1] * w;
                    const float p2 = (float)px[2] * w;
                    rgb[0] += p0;
                    rgb[1] += p1;
                    rgb[2] += p2;
                }
            }
            const size_t p = (size_t)ry * (size_t)dst_w + (size_t)cx;
            chw[p] = (rgb[0] / 255.0f - mean[0]) / std[0];
            chw[n_pix + p] = (rgb[1] / 255.0f - mean[1]) / std[1];
            chw[2 * n_pix + p] = (rgb[2] / 255.0f - mean[2]) / std[2];
        }
    }

    free(cols);
    free(rows);
    out->width = (uint32_t)dst_w;
    out->height = (uint32_t)dst_h;
    out->data = chw;
    return true;
}

/* ---------------------------------------------------------------- Pillow 8-bit bicubic */

static constexpr unsigned pillow_prec_bits = 22u;

static uint8_t clip8_fixed(int32_t val)
{
    if (val <= 0) {
        return 0;
    }
    const uint32_t shifted = (uint32_t)val >> pillow_prec_bits;
    return shifted > 255u ? 255u : (uint8_t)shifted;
}

static double pillow_bicubic_filter(double x)
{
    if (x < 0.0) {
        x = -x;
    }
    const double a = -0.5;
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    }
    if (x < 2.0) {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    }
    return 0.0;
}

static double pillow_sinc(double x)
{
    static constexpr double pi = 3.14159265358979323846;
    if (x == 0.0) {
        return 1.0;
    }
    x *= pi;
    return sin(x) / x;
}

static double pillow_lanczos_filter(double x)
{
    if (x < 0.0) {
        x = -x;
    }
    if (x < 3.0) {
        return pillow_sinc(x) * pillow_sinc(x / 3.0);
    }
    return 0.0;
}

static bool pillow_weights(int in_size, int out_size, bool lanczos, int *ksize_out,
                           int **bounds_out, int32_t **weights_out)
{
    const double scale = (double)in_size / (double)out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = (lanczos ? 3.0 : 2.0) * filterscale;
    const double sup_ceil = ceil(support);
    const int ksize = (int)sup_ceil * 2 + 1;

    double *pre = calloc((size_t)out_size * (size_t)ksize, sizeof *pre);
    int *bounds = malloc((size_t)out_size * 2 * sizeof *bounds);
    int32_t *weights = malloc((size_t)out_size * (size_t)ksize * sizeof *weights);
    if (pre == nullptr || bounds == nullptr || weights == nullptr) {
        free(pre);
        free(bounds);
        free(weights);
        return false;
    }

    const double ss = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; xx++) {
        const double center = ((double)xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) {
            xmax = in_size;
        }
        xmax -= xmin;

        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double arg = ((double)(x + xmin) - center + 0.5) * ss;
            const double w = lanczos ? pillow_lanczos_filter(arg) : pillow_bicubic_filter(arg);
            pre[(size_t)xx * (size_t)ksize + (size_t)x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xmax; x++) {
                pre[(size_t)xx * (size_t)ksize + (size_t)x] /= ww;
            }
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }

    const double fxp = ldexp(1.0, (int)pillow_prec_bits);
    const size_t total = (size_t)out_size * (size_t)ksize;
    for (size_t i = 0; i < total; i++) {
        const double v = pre[i];
        weights[i] = (int32_t)(v * fxp + (v < 0.0 ? -0.5 : 0.5));
    }

    free(pre);
    *ksize_out = ksize;
    *bounds_out = bounds;
    *weights_out = weights;
    return true;
}

static uint8_t *pillow_horiz(const uint8_t *src, int in_w, int in_h, int out_w, int ksize,
                             const int *bounds, const int32_t *weights)
{
    uint8_t *out = malloc((size_t)out_w * (size_t)in_h * 3);
    if (out == nullptr) {
        return nullptr;
    }
    const int32_t bias = (int32_t)(1u << (pillow_prec_bits - 1u));
    for (int yy = 0; yy < in_h; yy++) {
        const uint8_t *srow = src + (size_t)yy * (size_t)in_w * 3;
        uint8_t *drow = out + (size_t)yy * (size_t)out_w * 3;
        for (int xx = 0; xx < out_w; xx++) {
            const int xmin = bounds[xx * 2 + 0];
            const int xcnt = bounds[xx * 2 + 1];
            const int32_t *k = weights + (size_t)xx * (size_t)ksize;
            const uint8_t *p = srow + (size_t)xmin * 3;
            int32_t s0 = bias;
            int32_t s1 = bias;
            int32_t s2 = bias;
            for (int x = 0; x < xcnt; x++) {
                s0 += (int32_t)p[0] * k[x];
                s1 += (int32_t)p[1] * k[x];
                s2 += (int32_t)p[2] * k[x];
                p += 3;
            }
            drow[xx * 3 + 0] = clip8_fixed(s0);
            drow[xx * 3 + 1] = clip8_fixed(s1);
            drow[xx * 3 + 2] = clip8_fixed(s2);
        }
    }
    return out;
}

static uint8_t *pillow_vert(const uint8_t *src, int in_w, int out_h, int ksize, const int *bounds,
                            const int32_t *weights)
{
    const size_t row_elems = (size_t)in_w * 3;
    uint8_t *out = malloc(row_elems * (size_t)out_h);
    int32_t *acc = malloc(row_elems * sizeof *acc);
    if (out == nullptr || acc == nullptr) {
        free(out);
        free(acc);
        return nullptr;
    }
    const int32_t bias = (int32_t)(1u << (pillow_prec_bits - 1u));
    for (int yy = 0; yy < out_h; yy++) {
        const int ymin = bounds[yy * 2 + 0];
        const int ycnt = bounds[yy * 2 + 1];
        const int32_t *k = weights + (size_t)yy * (size_t)ksize;
        for (size_t i = 0; i < row_elems; i++) {
            acc[i] = bias;
        }
        for (int y = 0; y < ycnt; y++) {
            const uint8_t *srow = src + (size_t)(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; i++) {
                acc[i] += (int32_t)srow[i] * w;
            }
        }
        uint8_t *drow = out + (size_t)yy * row_elems;
        for (size_t i = 0; i < row_elems; i++) {
            drow[i] = clip8_fixed(acc[i]);
        }
    }
    free(acc);
    return out;
}

/* Matches llama.cpp img_tool::resize_pillow (RESIZE_ALGO_BICUBIC or RESIZE_ALGO_LANCZOS). */
static uint8_t *resize_pillow(const struct rf_image_rgb *src, int dst_w, int dst_h, bool lanczos)
{
    const int src_w = (int)src->width;
    const int src_h = (int)src->height;
    const bool need_h = dst_w != src_w;
    const bool need_v = dst_h != src_h;
    if (!need_h && !need_v) {
        const size_t bytes = (size_t)src_w * (size_t)src_h * 3;
        uint8_t *copy = malloc(bytes);
        if (copy != nullptr) {
            memcpy(copy, src->pixels, bytes);
        }
        return copy;
    }

    int kh = 0;
    int kv = 0;
    int *bh = nullptr;
    int *bv = nullptr;
    int32_t *wh = nullptr;
    int32_t *wv = nullptr;
    bool ok = true;
    if (need_h) {
        ok = pillow_weights(src_w, dst_w, lanczos, &kh, &bh, &wh);
    }
    if (ok && need_v) {
        ok = pillow_weights(src_h, dst_h, lanczos, &kv, &bv, &wv);
    }

    uint8_t *result = nullptr;
    if (ok) {
        if (need_h && need_v) {
            uint8_t *tmp = pillow_horiz(src->pixels, src_w, src_h, dst_w, kh, bh, wh);
            if (tmp != nullptr) {
                result = pillow_vert(tmp, dst_w, dst_h, kv, bv, wv);
                free(tmp);
            }
        } else if (need_h) {
            result = pillow_horiz(src->pixels, src_w, src_h, dst_w, kh, bh, wh);
        } else {
            result = pillow_vert(src->pixels, src_w, dst_h, kv, bv, wv);
        }
    }
    free(bh);
    free(wh);
    free(bv);
    free(wv);
    return result;
}

static uint8_t *resize_pillow_bicubic(const struct rf_image_rgb *src, int dst_w, int dst_h)
{
    return resize_pillow(src, dst_w, dst_h, false);
}

/* ---------------------------------------------------------------- model preprocessors */

static int pixels_from_tokens(uint32_t tokens, int align)
{
    if (tokens == 0) {
        return 0;
    }
    const uint64_t px = (uint64_t)tokens * (uint64_t)align * (uint64_t)align;
    return px > (uint64_t)INT_MAX ? INT_MAX : (int)px;
}

static bool prep_pixtral(const struct rf_image_rgb *src, const struct rf_image_prep_params *p,
                         struct rf_image_f32 *out, char *error, size_t error_size)
{
    const int align = (int)(p->patch_size * (p->merge > 0 ? p->merge : 1));
    struct size_2d size = {.width = (int)src->width, .height = (int)src->height};
    const int max_edge = (int)p->longest_edge;
    if (max_edge > 0) {
        const int longest = imax(size.width, size.height);
        const double ratio = (double)longest / (double)max_edge;
        if (ratio > 1.0) {
            const double rw = nearbyint((double)size.width / ratio);
            const double rh = nearbyint((double)size.height / ratio);
            size.width = imax(1, (int)rw);
            size.height = imax(1, (int)rh);
        }
    }
    const struct size_opts opts = {
        .align = align,
        .min_pixels = pixels_from_tokens(p->min_tokens, align),
        .max_pixels = pixels_from_tokens(p->max_tokens, align),
        .longest_edge = max_edge > 0 ? imin(max_edge, imax(size.width, size.height)) : 0,
        .round_half_even = false,
    };
    const struct size_2d target = calc_size_preserved_ratio(size, opts);
    if (target.width <= 0 || target.height <= 0) {
        return fail(error, error_size, "invalid target image dimensions");
    }
    return resize_opencv_chw(src, target.width, target.height, p->mean, p->std, out, error,
                             error_size);
}

static bool prep_inkling(const struct rf_image_rgb *src, const struct rf_image_prep_params *p,
                         struct rf_image_f32 *out, char *error, size_t error_size)
{
    const int align = (int)(p->patch_size * p->merge);
    const int max_px = pixels_from_tokens(p->max_tokens, align);
    struct size_2d size = {.width = (int)src->width, .height = (int)src->height};
    uint8_t *resized = nullptr;
    const uint8_t *pixels = src->pixels;
    const bool too_large =
        max_px > 0 && (int64_t)align_up(size.width, align) * align_up(size.height, align) > max_px;
    if (too_large) {
        const struct size_opts opts = {.align = align, .max_pixels = max_px};
        size = calc_size_preserved_ratio(size, opts);
        resized = resize_pillow_bicubic(src, size.width, size.height);
        if (resized == nullptr) {
            return fail(error, error_size, "out of memory");
        }
        pixels = resized;
    }

    const int pad_w = align_up(size.width, align);
    const int pad_h = align_up(size.height, align);
    const size_t n_pix = (size_t)pad_w * (size_t)pad_h;
    float *chw = malloc(n_pix * 3 * sizeof *chw);
    if (chw == nullptr) {
        free(resized);
        return fail(error, error_size, "out of memory");
    }

    const float mean[3] = {p->mean[0] * 255.0f, p->mean[1] * 255.0f, p->mean[2] * 255.0f};
    const float std[3] = {p->std[0] * 255.0f, p->std[1] * 255.0f, p->std[2] * 255.0f};
    const float pad_val[3] = {(-1.0f - mean[0]) / std[0], (-1.0f - mean[1]) / std[1],
                              (-1.0f - mean[2]) / std[2]};

    for (int y = 0; y < pad_h; y++) {
        for (int x = 0; x < pad_w; x++) {
            const size_t dst = (size_t)y * (size_t)pad_w + (size_t)x;
            if (y < size.height && x < size.width) {
                const uint8_t *px = pixels + ((size_t)y * (size_t)size.width + (size_t)x) * 3;
                chw[dst] = ((float)px[0] - mean[0]) / std[0];
                chw[n_pix + dst] = ((float)px[1] - mean[1]) / std[1];
                chw[2 * n_pix + dst] = ((float)px[2] - mean[2]) / std[2];
            } else {
                chw[dst] = pad_val[0];
                chw[n_pix + dst] = pad_val[1];
                chw[2 * n_pix + dst] = pad_val[2];
            }
        }
    }

    free(resized);
    out->width = (uint32_t)pad_w;
    out->height = (uint32_t)pad_h;
    out->data = chw;
    return true;
}

static bool prep_qwen(const struct rf_image_rgb *src, const struct rf_image_prep_params *p,
                      struct rf_image_f32 *out, char *error, size_t error_size)
{
    const int align = (int)(p->patch_size * p->merge);
    const struct size_opts opts = {
        .align = align,
        .min_pixels = pixels_from_tokens(p->min_tokens, align),
        .max_pixels = pixels_from_tokens(p->max_tokens, align),
        .longest_edge = 0,
        .round_half_even = true,
    };
    const struct size_2d target =
        calc_size_preserved_ratio((struct size_2d){(int)src->width, (int)src->height}, opts);
    if (target.width <= 0 || target.height <= 0) {
        return fail(error, error_size, "invalid target image dimensions");
    }
    uint8_t *resized = resize_pillow_bicubic(src, target.width, target.height);
    if (resized == nullptr) {
        return fail(error, error_size, "out of memory");
    }

    const size_t n_pix = (size_t)target.width * (size_t)target.height;
    float *chw = malloc(n_pix * 3 * sizeof *chw);
    if (chw == nullptr) {
        free(resized);
        return fail(error, error_size, "out of memory");
    }
    for (size_t i = 0; i < n_pix; i++) {
        const uint8_t *px = resized + i * 3;
        chw[i] = ((float)px[0] / 255.0f - p->mean[0]) / p->std[0];
        chw[n_pix + i] = ((float)px[1] / 255.0f - p->mean[1]) / p->std[1];
        chw[2 * n_pix + i] = ((float)px[2] / 255.0f - p->mean[2]) / p->std[2];
    }

    free(resized);
    out->width = (uint32_t)target.width;
    out->height = (uint32_t)target.height;
    out->data = chw;
    return true;
}

/* Matches llama.cpp mtmd_image_preprocessor_qwen3vl::preprocess_video_frame: snaps each edge to
 * the nearest multiple of patch_size * merge (usually a no-op when ffmpeg already scaled). */
static bool prep_qwen_video(const struct rf_image_rgb *src, const struct rf_image_prep_params *p,
                            struct rf_image_f32 *out, char *error, size_t error_size)
{
    const int f = (int)(p->patch_size * p->merge);
    const double rw = nearbyint((double)src->width / (double)f);
    const double rh = nearbyint((double)src->height / (double)f);
    const int tw = imax(f, (int)rw * f);
    const int th = imax(f, (int)rh * f);
    if (tw <= 0 || th <= 0 || tw > RF_IMAGE_MAX_DIM || th > RF_IMAGE_MAX_DIM) {
        return fail(error, error_size, "invalid target image dimensions");
    }
    uint8_t *resized = resize_pillow_bicubic(src, tw, th);
    if (resized == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    const size_t n_pix = (size_t)tw * (size_t)th;
    float *chw = malloc(n_pix * 3 * sizeof *chw);
    if (chw == nullptr) {
        free(resized);
        return fail(error, error_size, "out of memory");
    }
    for (size_t i = 0; i < n_pix; i++) {
        const uint8_t *px = resized + i * 3;
        chw[i] = ((float)px[0] / 255.0f - p->mean[0]) / p->std[0];
        chw[n_pix + i] = ((float)px[1] / 255.0f - p->mean[1]) / p->std[1];
        chw[2 * n_pix + i] = ((float)px[2] / 255.0f - p->mean[2]) / p->std[2];
    }
    free(resized);
    out->width = (uint32_t)tw;
    out->height = (uint32_t)th;
    out->data = chw;
    return true;
}

/* Matches llama.cpp muse_glimmer_grid_size + RESIZE_ALGO_LANCZOS + normalize. */
static struct size_2d muse_grid_size(int img_w, int img_h, int patch_hw, int max_tokens)
{
    double i_nph = (double)img_h / (double)patch_hw;
    double i_npw = (double)img_w / (double)patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (max_tokens > 0 && i_nph * i_npw > (double)max_tokens) {
        i_nph = sqrt((double)max_tokens / ratio);
        i_npw = i_nph * ratio;
    }
    const double fh = floor(i_nph);
    const double ch = ceil(i_nph);
    const double fw = floor(i_npw);
    const double cw = ceil(i_npw);
    const int hs[2] = {(int)fh, (int)ch};
    const int ws[2] = {(int)fw, (int)cw};
    const double target_ar = (double)img_h / (double)img_w;
    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || (max_tokens > 0 && nph * npw > max_tokens)) {
                continue;
            }
            const double d = fabs((double)nph / (double)npw - target_ar);
            const int n_tok = nph * npw;
            const int best_tok = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tok > best_tok)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = imax(1, (int)lround(i_nph));
        best_npw = imax(1, (int)lround(i_npw));
    }
    return (struct size_2d){.width = best_npw * patch_hw, .height = best_nph * patch_hw};
}

static bool prep_muse(const struct rf_image_rgb *src, const struct rf_image_prep_params *p,
                      struct rf_image_f32 *out, char *error, size_t error_size)
{
    const uint32_t pf = p->pool_factor > 0 ? p->pool_factor : 1;
    const int patch_hw = (int)(p->patch_size * p->merge * pf);
    const int max_tokens = p->max_tokens > 0 ? (int)p->max_tokens : 1024;
    const struct size_2d target =
        muse_grid_size((int)src->width, (int)src->height, patch_hw, max_tokens);
    if (target.width <= 0 || target.height <= 0) {
        return fail(error, error_size, "invalid target image dimensions");
    }
    uint8_t *resized = resize_pillow(src, target.width, target.height, true);
    if (resized == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    const size_t n_pix = (size_t)target.width * (size_t)target.height;
    float *chw = malloc(n_pix * 3 * sizeof *chw);
    if (chw == nullptr) {
        free(resized);
        return fail(error, error_size, "out of memory");
    }
    for (size_t i = 0; i < n_pix; i++) {
        const uint8_t *px = resized + i * 3;
        chw[i] = ((float)px[0] / 255.0f - p->mean[0]) / p->std[0];
        chw[n_pix + i] = ((float)px[1] / 255.0f - p->mean[1]) / p->std[1];
        chw[2 * n_pix + i] = ((float)px[2] / 255.0f - p->mean[2]) / p->std[2];
    }
    free(resized);
    out->width = (uint32_t)target.width;
    out->height = (uint32_t)target.height;
    out->data = chw;
    return true;
}

bool rf_image_prep(const struct rf_image_rgb *src, const struct rf_image_prep_params *params,
                   struct rf_image_f32 *out, char *error, size_t error_size)
{
    *out = (struct rf_image_f32){0};
    if (src == nullptr || src->pixels == nullptr || src->width == 0 || src->height == 0 ||
        src->width > RF_IMAGE_MAX_DIM || src->height > RF_IMAGE_MAX_DIM) {
        return fail(error, error_size, "invalid source image");
    }
    if (params == nullptr || params->patch_size == 0 || params->merge == 0 ||
        params->patch_size > 256 || params->merge > 16) {
        return fail(error, error_size, "invalid preprocessing parameters");
    }
    for (int c = 0; c < 3; c++) {
        if (!(params->std[c] > 0.0f)) {
            return fail(error, error_size, "invalid normalization std");
        }
    }
    switch (params->kind) {
    case RF_IMAGE_PREP_PIXTRAL:
        return prep_pixtral(src, params, out, error, error_size);
    case RF_IMAGE_PREP_INKLING:
        return prep_inkling(src, params, out, error, error_size);
    case RF_IMAGE_PREP_QWEN:
        return prep_qwen(src, params, out, error, error_size);
    case RF_IMAGE_PREP_QWEN_VIDEO:
        return prep_qwen_video(src, params, out, error, error_size);
    case RF_IMAGE_PREP_MUSE:
        return prep_muse(src, params, out, error, error_size);
    }
    return fail(error, error_size, "unknown image preprocessor");
}

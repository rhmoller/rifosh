/*
 * GPU tier: every shared vision encoder kernel in rf_vision_ops.h against CPU references on
 * awkward sizes, plus bad-argument checks.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_test.h"
#include "rf_vision_ops.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static float uniform(uint64_t *state, float scale)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        abort();
    }
    return p;
}

static float *random_f32(size_t n, uint64_t seed, float scale)
{
    float *x = zalloc(n * sizeof *x);
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        x[i] = uniform(&state, scale);
    }
    return x;
}

static void *to_device(const void *host, size_t bytes)
{
    void *d = nullptr;
    const size_t n = bytes > 0 ? bytes : 1;
    if (!RF_HIP_CHECK(hipMalloc(&d, n)) ||
        (host != nullptr && bytes > 0 &&
         !RF_HIP_CHECK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice))) ||
        ((host == nullptr || bytes == 0) && !RF_HIP_CHECK(hipMemset(d, 0, n)))) {
        abort();
    }
    return d;
}

static void from_device(void *host, const void *device, size_t bytes)
{
    if (!RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) ||
        (bytes > 0 &&
         !RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost))))) {
        memset(host, 0, bytes);
    }
}

static void release(void *device)
{
    if (device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(device));
    }
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

static void expect_refused(hipError_t err)
{
    RF_CHECK_INT_EQ(err, hipErrorInvalidValue);
}

static void check_close(const char *what, const float *got, const double *want, size_t n,
                        double tol)
{
    size_t bad = 0;
    size_t worst = 0;
    double worst_err = -1.0;
    for (size_t i = 0; i < n; i++) {
        const double err = fabs((double)got[i] - want[i]);
        if (!(err <= tol)) {
            bad++;
        }
        if (!(err <= worst_err)) {
            worst_err = err;
            worst = i;
        }
    }
    if (bad > 0) {
        rf_test_fail(__FILE__, __LINE__,
                     "%s: %zu/%zu off; worst [%zu] = %.9g, want %.9g (tol %.3g)", what, bad, n,
                     worst, (double)got[worst], want[worst], tol);
    }
}

static void check_half_bits(const char *what, const uint16_t *got16, const float *ref_f32, size_t n)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (got16[i] != rf_float_to_half(ref_f32[i])) {
            bad++;
        }
    }
    if (bad > 0) {
        rf_test_fail(__FILE__, __LINE__, "%s: %zu/%zu f16 bits differ", what, bad, n);
    }
}

static uint16_t float_to_bf16_bits(float v)
{
    uint32_t u = 0;
    memcpy(&u, &v, sizeof u);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16) | 64U);
    }
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

static void check_bf16_bits(const char *what, const uint16_t *got16, const float *ref_f32, size_t n)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (got16[i] != float_to_bf16_bits(ref_f32[i])) {
            bad++;
        }
    }
    if (bad > 0) {
        rf_test_fail(__FILE__, __LINE__, "%s: %zu/%zu bf16 bits differ", what, bad, n);
    }
}

/* --- Non-causal flash attention ------------------------------------------------------------ */

static void attention_ref(const float *q, const float *k, const float *v, uint32_t tokens,
                          uint32_t heads, uint32_t dim, float scale, double *out)
{
    if (tokens == 0) {
        return;
    }
    double *scores = zalloc((size_t)tokens * sizeof *scores);
    for (uint32_t h = 0; h < heads; h++) {
        for (uint32_t qt = 0; qt < tokens; qt++) {
            const float *qr = q + ((size_t)qt * heads + h) * dim;
            double max_l = -(double)INFINITY;
            for (uint32_t kt = 0; kt < tokens; kt++) {
                const float *kr = k + ((size_t)kt * heads + h) * dim;
                double dot = 0.0;
                for (uint32_t d = 0; d < dim; d++) {
                    dot += (double)qr[d] * (double)kr[d];
                }
                scores[kt] = dot * (double)scale;
                if (scores[kt] > max_l) {
                    max_l = scores[kt];
                }
            }
            double sum = 0.0;
            for (uint32_t kt = 0; kt < tokens; kt++) {
                scores[kt] = exp(scores[kt] - max_l);
                sum += scores[kt];
            }
            double *orow = out + ((size_t)qt * heads + h) * dim;
            for (uint32_t d = 0; d < dim; d++) {
                double acc = 0.0;
                for (uint32_t kt = 0; kt < tokens; kt++) {
                    const float *vr = v + ((size_t)kt * heads + h) * dim;
                    acc += scores[kt] * (double)vr[d];
                }
                orow[d] = acc / sum;
            }
        }
    }
    free(scores);
}

static void check_attention(uint32_t tokens, uint32_t heads, uint32_t dim, uint64_t seed)
{
    const size_t n = (size_t)tokens * heads * dim;
    float *q = random_f32(n, seed, 1.0f);
    float *k = random_f32(n, seed + 1, 1.0f);
    float *v = random_f32(n, seed + 2, 1.0f);
    uint16_t *q16 = zalloc(n * sizeof *q16);
    uint16_t *k16 = zalloc(n * sizeof *k16);
    uint16_t *v16 = zalloc(n * sizeof *v16);
    for (size_t i = 0; i < n; i++) {
        q16[i] = rf_float_to_half(q[i]);
        k16[i] = rf_float_to_half(k[i]);
        v16[i] = rf_float_to_half(v[i]);
        q[i] = rf_half_to_float(q16[i]);
        k[i] = rf_half_to_float(k16[i]);
        v[i] = rf_half_to_float(v16[i]);
    }
    const float scale = 1.0f / sqrtf((float)dim);
    double *want = zalloc(n * sizeof *want);
    attention_ref(q, k, v, tokens, heads, dim, scale, want);

    uint16_t *dq = to_device(q16, n * sizeof *q16);
    uint16_t *dk = to_device(k16, n * sizeof *k16);
    uint16_t *dv = to_device(v16, n * sizeof *v16);
    float *dout = to_device(nullptr, n * sizeof(float));
    uint16_t *dout16 = to_device(nullptr, n * sizeof(uint16_t));

    /* Both f32 and f16 outputs together */
    const struct rf_vision_attention_args args = {.q16 = dq,
                                                  .k16 = dk,
                                                  .v16 = dv,
                                                  .tokens = tokens,
                                                  .heads = heads,
                                                  .dim = dim,
                                                  .scale = scale,
                                                  .out = dout,
                                                  .out16 = dout16};
    RF_CHECK(RF_HIP_CHECK(rf_vision_attention(&args, nullptr)));
    float *got = zalloc(n * sizeof *got);
    uint16_t *got16 = zalloc(n * sizeof *got16);
    from_device(got, dout, n * sizeof *got);
    from_device(got16, dout16, n * sizeof *got16);
    check_close("vision_attention", got, want, n, 2e-3);
    check_half_bits("vision_attention out16", got16, got, n);

    /* f16 output alone must produce identical bits */
    RF_CHECK(RF_HIP_CHECK(hipMemset(dout16, 0, n * sizeof(uint16_t))));
    struct rf_vision_attention_args only16 = args;
    only16.out = nullptr;
    RF_CHECK(RF_HIP_CHECK(rf_vision_attention(&only16, nullptr)));
    uint16_t *got16_only = zalloc(n * sizeof *got16_only);
    from_device(got16_only, dout16, n * sizeof *got16_only);
    RF_CHECK_INT_EQ(memcmp(got16, got16_only, n * sizeof *got16), 0);

    free(got16_only);
    free(got16);
    free(got);
    release(dout16);
    release(dout);
    release(dv);
    release(dk);
    release(dq);
    free(want);
    free(v16);
    free(k16);
    free(q16);
    free(v);
    free(k);
    free(q);
}

RF_TEST(vision_attention_matches_reference)
{
    require_gpu();
    check_attention(1, 1, 64, 10);
    check_attention(7, 3, 64, 11);
    check_attention(65, 4, 64, 12);
    check_attention(131, 2, 64, 13);
    check_attention(17, 3, 80, 20);
    check_attention(129, 2, 80, 21);
    check_attention(17, 4, 96, 25);
    check_attention(131, 2, 96, 26);
    check_attention(1, 2, 128, 30);
    check_attention(63, 3, 128, 31);
    check_attention(64, 2, 128, 32);
    check_attention(260, 2, 128, 33);
}

RF_TEST(vision_attention_refuses_bad_arguments)
{
    require_gpu();
    uint16_t *buf = to_device(nullptr, 256 * sizeof(uint16_t));
    float *out = to_device(nullptr, 256 * sizeof(float));
    const struct rf_vision_attention_args ok = {.q16 = buf,
                                                .k16 = buf,
                                                .v16 = buf,
                                                .tokens = 4,
                                                .heads = 1,
                                                .dim = 64,
                                                .scale = 0.125f,
                                                .out = out};
    expect_refused(rf_vision_attention(nullptr, nullptr));
    struct rf_vision_attention_args a = ok;
    a.tokens = 0;
    expect_refused(rf_vision_attention(&a, nullptr));
    a = ok;
    a.heads = 0;
    expect_refused(rf_vision_attention(&a, nullptr));
    a = ok;
    a.dim = 72; /* must be padded to 80 */
    expect_refused(rf_vision_attention(&a, nullptr));
    a = ok;
    a.out = nullptr;
    expect_refused(rf_vision_attention(&a, nullptr));
    a = ok;
    a.q16 = buf + 1; /* misaligned */
    expect_refused(rf_vision_attention(&a, nullptr));
    release(out);
    release(buf);
}

/* --- Padded patch im2col ------------------------------------------------------------------- */

static void check_im2col(uint32_t width, uint32_t height, uint32_t patch, uint32_t k_padded)
{
    const size_t img_n = (size_t)3 * width * height;
    const uint32_t nx = width / patch;
    const uint32_t ny = height / patch;
    const size_t n_patches = (size_t)nx * ny;
    const size_t out_n = n_patches * k_padded;
    float *chw = random_f32(img_n, 100 + width + patch, 2.0f);
    float *d_chw = to_device(chw, img_n * sizeof *chw);
    uint16_t *d_out = to_device(nullptr, out_n * sizeof(uint16_t));
    RF_CHECK(
        RF_HIP_CHECK(rf_vision_im2col_f16(d_chw, width, height, patch, k_padded, d_out, nullptr)));
    uint16_t *got = zalloc(out_n * sizeof *got);
    from_device(got, d_out, out_n * sizeof *got);

    const size_t k_real = (size_t)3 * patch * patch;
    size_t bad = 0;
    for (uint32_t py = 0; py < ny; py++) {
        for (uint32_t px = 0; px < nx; px++) {
            const size_t row = ((size_t)py * nx + px) * k_padded;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t dy = 0; dy < patch; dy++) {
                    for (uint32_t dx = 0; dx < patch; dx++) {
                        const size_t col = ((size_t)c * patch + dy) * patch + dx;
                        const size_t src = ((size_t)c * height + (size_t)py * patch + dy) * width +
                                           (size_t)px * patch + dx;
                        bad += got[row + col] != rf_float_to_half(chw[src]);
                    }
                }
            }
            for (size_t col = k_real; col < k_padded; col++) {
                bad += got[row + col] != 0;
            }
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    free(got);
    release(d_out);
    release(d_chw);
    free(chw);
}

RF_TEST(vision_im2col_matches_reference)
{
    require_gpu();
    check_im2col(9, 6, 3, 32);
    check_im2col(28, 42, 14, 768);
    check_im2col(40, 20, 20, 1280);
    float *d_chw = to_device(nullptr, 64 * sizeof(float));
    uint16_t *d_out = to_device(nullptr, 64 * sizeof(uint16_t));
    expect_refused(
        rf_vision_im2col_f16(d_chw, 15, 14, 14, 768, d_out, nullptr)); /* width % patch */
    expect_refused(rf_vision_im2col_f16(d_chw, 14, 14, 14, 584, d_out, nullptr)); /* k_padded < k */
    expect_refused(rf_vision_im2col_f16(d_chw, 14, 14, 14, 590, d_out, nullptr)); /* k_padded % 4 */
    expect_refused(rf_vision_im2col_f16(d_chw, 14, 14, 0, 256, d_out, nullptr));
    release(d_out);
    release(d_chw);
}

static void check_merge_2x2(uint32_t nx, uint32_t ny, uint32_t dim, bool channel_first)
{
    const size_t n = (size_t)nx * ny * dim;
    float *x = random_f32(n, 150 + nx + dim + (channel_first ? 1U : 0U), 2.0f);
    float *dx = to_device(x, n * sizeof *x);
    uint16_t *dout = to_device(nullptr, n * sizeof(uint16_t));
    RF_CHECK(RF_HIP_CHECK(rf_vision_merge_2x2_f16(dx, nx, ny, dim, channel_first, dout, nullptr)));
    uint16_t *got = zalloc(n * sizeof *got);
    from_device(got, dout, n * sizeof *got);
    const uint32_t mx_n = nx / 2;
    const uint32_t my_n = ny / 2;
    const size_t out_cols = (size_t)4 * dim;
    size_t bad = 0;
    for (uint32_t my = 0; my < my_n; my++) {
        for (uint32_t mx = 0; mx < mx_n; mx++) {
            const size_t row = ((size_t)my * mx_n + mx) * out_cols;
            for (uint32_t dy = 0; dy < 2; dy++) {
                for (uint32_t dx_i = 0; dx_i < 2; dx_i++) {
                    const size_t src = (((size_t)my * 2 + dy) * nx + ((size_t)mx * 2 + dx_i)) * dim;
                    for (uint32_t c = 0; c < dim; c++) {
                        const size_t col = channel_first ? ((size_t)c * 2 + dy) * 2 + dx_i
                                                         : ((size_t)dy * 2 + dx_i) * dim + c;
                        bad += got[row + col] != rf_float_to_half(x[src + c]);
                    }
                }
            }
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    free(got);
    release(dout);
    release(dx);
    free(x);
}

RF_TEST(vision_merge_2x2_matches_reference)
{
    require_gpu();
    check_merge_2x2(8, 6, 37, true);   /* Pixtral F.unfold */
    check_merge_2x2(4, 2, 128, false); /* Inkling / Qwen4 spatial merge */
    float *dx = to_device(nullptr, 64 * sizeof(float));
    uint16_t *dout = to_device(nullptr, 64 * sizeof(uint16_t));
    expect_refused(rf_vision_merge_2x2_f16(dx, 3, 2, 16, true, dout, nullptr)); /* odd nx */
    expect_refused(rf_vision_merge_2x2_f16(dx, 2, 3, 16, true, dout, nullptr)); /* odd ny */
    expect_refused(rf_vision_merge_2x2_f16(dx, 2, 2, 0, true, dout, nullptr));
    release(dout);
    release(dx);
}

/* --- RMSNorm and LayerNorm ----------------------------------------------------------------- */

static void check_rms_norm_vision(uint32_t rows, uint32_t n, bool weighted)
{
    const size_t total = (size_t)rows * n;
    float *x = random_f32(total, 200 + n, 2.0f);
    float *w = random_f32(n, 201 + n, 1.5f);
    for (uint32_t r = 0; r < rows; r++) {
        x[(size_t)r * n + (r * 13) % n] = 300.0f; /* outlier for pair_sum */
    }
    double *want = zalloc(total * sizeof *want);
    const float eps = 1e-5f;
    for (uint32_t r = 0; r < rows; r++) {
        double sq = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            const float v = x[(size_t)r * n + i];
            sq += (double)(v * v);
        }
        const float scale = 1.0f / sqrtf((float)(sq / (double)n) + eps);
        for (uint32_t i = 0; i < n; i++) {
            const float s = x[(size_t)r * n + i] * scale;
            want[(size_t)r * n + i] = weighted ? (double)(s * w[i]) : (double)s;
        }
    }
    float *dx = to_device(x, total * sizeof *x);
    float *dw = weighted ? to_device(w, n * sizeof *w) : nullptr;
    float *dy = to_device(nullptr, total * sizeof(float));
    uint16_t *dy16 = to_device(nullptr, total * sizeof(uint16_t));
    RF_CHECK(RF_HIP_CHECK(rf_vision_rms_norm(dx, dw, rows, n, eps, dy, dy16, nullptr)));
    float *got = zalloc(total * sizeof *got);
    uint16_t *got16 = zalloc(total * sizeof *got16);
    from_device(got, dy, total * sizeof *got);
    from_device(got16, dy16, total * sizeof *got16);
    check_close("vision_rms_norm", got, want, total, 1e-6);
    check_half_bits("vision_rms_norm y16", got16, got, total);

    /* y16 alone (y == nullptr) */
    RF_CHECK(RF_HIP_CHECK(hipMemset(dy16, 0, total * sizeof(uint16_t))));
    RF_CHECK(RF_HIP_CHECK(rf_vision_rms_norm(dx, dw, rows, n, eps, nullptr, dy16, nullptr)));
    uint16_t *only16 = zalloc(total * sizeof *only16);
    from_device(only16, dy16, total * sizeof *only16);
    RF_CHECK_INT_EQ(memcmp(got16, only16, total * sizeof *got16), 0);

    free(only16);
    free(got16);
    free(got);
    release(dy16);
    release(dy);
    release(dw);
    release(dx);
    free(want);
    free(w);
    free(x);
}

static void check_layer_norm(uint32_t rows, uint32_t n, bool weighted, bool biased)
{
    const size_t total = (size_t)rows * n;
    float *x = random_f32(total, 300 + n, 2.0f);
    for (size_t i = 0; i < total; i++) {
        x[i] += 1000.0f; /* large mean offset tests centered variance */
    }
    float *w = random_f32(n, 301 + n, 1.5f);
    float *b = random_f32(n, 302 + n, 0.5f);
    double *want = zalloc(total * sizeof *want);
    const float eps = 1e-5f;
    for (uint32_t r = 0; r < rows; r++) {
        double sum = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            sum += (double)x[(size_t)r * n + i];
        }
        const float mean = (float)(sum / (double)n);
        double sq = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            const float d = x[(size_t)r * n + i] - mean;
            sq += (double)(d * d);
        }
        const float scale = 1.0f / sqrtf((float)(sq / (double)n) + eps);
        for (uint32_t i = 0; i < n; i++) {
            float v = (x[(size_t)r * n + i] - mean) * scale;
            if (weighted) {
                v *= w[i];
            }
            if (biased) {
                v += b[i];
            }
            want[(size_t)r * n + i] = (double)v;
        }
    }
    float *dx = to_device(x, total * sizeof *x);
    float *dw = weighted ? to_device(w, n * sizeof *w) : nullptr;
    float *db = biased ? to_device(b, n * sizeof *b) : nullptr;
    uint16_t *dy16 = to_device(nullptr, total * sizeof(uint16_t));
    /* In-place y == x plus y16 */
    RF_CHECK(RF_HIP_CHECK(rf_layer_norm(dx, dw, db, rows, n, eps, dx, dy16, nullptr)));
    float *got = zalloc(total * sizeof *got);
    uint16_t *got16 = zalloc(total * sizeof *got16);
    from_device(got, dx, total * sizeof *got);
    from_device(got16, dy16, total * sizeof *got16);
    check_close("layer_norm", got, want, total, 1e-5);
    check_half_bits("layer_norm y16", got16, got, total);

    free(got16);
    free(got);
    release(dy16);
    release(db);
    release(dw);
    release(dx);
    free(want);
    free(b);
    free(w);
    free(x);
}

RF_TEST(vision_norms_match_reference)
{
    require_gpu();
    check_rms_norm_vision(3, 17, true);
    check_rms_norm_vision(5, 2048, true);
    check_rms_norm_vision(2, 4608, false); /* wide path > RF_NORM_MAX_N */

    check_layer_norm(3, 17, true, true);
    check_layer_norm(5, 1024, true, true);
    check_layer_norm(2, 1152, true, false);
    check_layer_norm(2, 4608, true, true); /* wide path > RF_NORM_MAX_N */

    float *d = to_device(nullptr, 16 * sizeof(float));
    expect_refused(rf_vision_rms_norm(d, nullptr, 1, 0, 1e-5f, d, nullptr, nullptr));
    expect_refused(rf_vision_rms_norm(d, nullptr, 1, 16, 1e-5f, nullptr, nullptr, nullptr));
    expect_refused(rf_layer_norm(d, nullptr, nullptr, 1, 0, 1e-5f, d, nullptr, nullptr));
    expect_refused(rf_layer_norm(d, nullptr, nullptr, 1, 16, 1e-5f, nullptr, nullptr, nullptr));
    RF_CHECK(RF_HIP_CHECK(rf_layer_norm(d, nullptr, nullptr, 0, 16, 1e-5f, d, nullptr, nullptr)));
    release(d);
}

/* --- Activations and layer scale ----------------------------------------------------------- */

RF_TEST(vision_activations_and_layer_scale_match_reference)
{
    require_gpu();
    const uint32_t sizes[] = {1, 7, 255, 257, 4099};
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        const uint32_t n = sizes[s];
        float *x = random_f32(n, 400 + n, 8.0f);
        float *up = random_f32(n, 500 + n, 3.0f);
        double *want_tanh = zalloc(n * sizeof *want_tanh);
        double *want_erf = zalloc(n * sizeof *want_erf);
        double *want_swiglu = zalloc(n * sizeof *want_swiglu);
        for (uint32_t i = 0; i < n; i++) {
            const double v = (double)x[i];
            want_tanh[i] =
                0.5 * v * (1.0 + tanh(0.79788456080286535588 * (v + 0.044715 * v * v * v)));
            want_erf[i] = 0.5 * v * (1.0 + erf(v * 0.70710678118654752440));
            want_swiglu[i] = (v / (1.0 + exp(-v))) * (double)up[i];
        }
        float *dx = to_device(x, n * sizeof *x);
        float *dup = to_device(up, n * sizeof *up);
        float *dy = to_device(nullptr, n * sizeof(float));
        uint16_t *dy16 = to_device(nullptr, n * sizeof(uint16_t));
        float *got = zalloc(n * sizeof *got);
        uint16_t *got16 = zalloc(n * sizeof *got16);

        RF_CHECK(RF_HIP_CHECK(rf_gelu_tanh(dx, n, dy, dy16, nullptr)));
        from_device(got, dy, n * sizeof *got);
        from_device(got16, dy16, n * sizeof *got16);
        check_close("gelu_tanh", got, want_tanh, n, 1e-5);
        check_bf16_bits("gelu_tanh y16", got16, got, n);

        RF_CHECK(RF_HIP_CHECK(rf_gelu_erf(dx, n, dy, dy16, nullptr)));
        from_device(got, dy, n * sizeof *got);
        from_device(got16, dy16, n * sizeof *got16);
        check_close("gelu_erf", got, want_erf, n, 1e-5);
        check_bf16_bits("gelu_erf y16", got16, got, n);

        RF_CHECK(RF_HIP_CHECK(rf_swiglu(dx, dup, n, dy, dy16, nullptr)));
        from_device(got, dy, n * sizeof *got);
        from_device(got16, dy16, n * sizeof *got16);
        check_close("swiglu", got, want_swiglu, n, 1e-5);
        check_bf16_bits("swiglu y16", got16, got, n);

        free(got16);
        free(got);
        release(dy16);
        release(dy);
        release(dup);
        release(dx);
        free(want_swiglu);
        free(want_erf);
        free(want_tanh);
        free(up);
        free(x);
    }

    /* Layer scale with and without residual */
    const uint32_t rows = 17;
    const uint32_t cols = 37;
    const size_t total = (size_t)rows * cols;
    float *resid = random_f32(total, 600, 2.0f);
    float *x = random_f32(total, 601, 2.0f);
    float *scale = random_f32(cols, 602, 0.5f);
    double *want_add = zalloc(total * sizeof *want_add);
    double *want_mul = zalloc(total * sizeof *want_mul);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            const size_t i = (size_t)r * cols + c;
            want_mul[i] = (double)x[i] * (double)scale[c];
            want_add[i] = (double)resid[i] + want_mul[i];
        }
    }
    float *d_resid = to_device(resid, total * sizeof *resid);
    float *d_x = to_device(x, total * sizeof *x);
    float *d_scale = to_device(scale, cols * sizeof *scale);
    float *d_out = to_device(nullptr, total * sizeof(float));
    float *got = zalloc(total * sizeof *got);

    RF_CHECK(RF_HIP_CHECK(rf_layer_scale_add(nullptr, d_x, d_scale, rows, cols, d_out, nullptr)));
    from_device(got, d_out, total * sizeof *got);
    check_close("layer_scale", got, want_mul, total, 1e-6);

    RF_CHECK(RF_HIP_CHECK(rf_layer_scale_add(d_resid, d_x, d_scale, rows, cols, d_resid, nullptr)));
    from_device(got, d_resid, total * sizeof *got);
    check_close("layer_scale_add", got, want_add, total, 1e-6);

    expect_refused(rf_gelu_tanh(d_x, 4, nullptr, nullptr, nullptr));
    expect_refused(rf_gelu_erf(d_x, 4, nullptr, nullptr, nullptr));
    expect_refused(rf_swiglu(d_x, d_x, 4, nullptr, nullptr, nullptr));
    expect_refused(rf_layer_scale_add(d_resid, d_x, d_scale, rows, 0, d_out, nullptr));

    /* Large activations past f16's 65504 ceiling stay finite in BF16 (Pixtral layer 29). */
    const float big_g[4] = {400.0f, -400.0f, 500.0f, 1.5e5f};
    const float big_u[4] = {400.0f, 400.0f, -600.0f, 2.0f};
    float *d_bg = to_device(big_g, sizeof big_g);
    float *d_bu = to_device(big_u, sizeof big_u);
    float *d_by = to_device(nullptr, sizeof big_g);
    uint16_t *d_by16 = to_device(nullptr, 4 * sizeof(uint16_t));
    float got_big[4] = {0};
    uint16_t got_big16[4] = {0};
    RF_CHECK(RF_HIP_CHECK(rf_swiglu(d_bg, d_bu, 4, d_by, d_by16, nullptr)));
    from_device(got_big, d_by, sizeof got_big);
    from_device(got_big16, d_by16, sizeof got_big16);
    check_bf16_bits("swiglu big bf16", got_big16, got_big, 4);
    for (int i = 0; i < 4; i++) {
        const uint32_t u = (uint32_t)got_big16[i] << 16;
        float bf = 0.0f;
        memcpy(&bf, &u, sizeof bf);
        RF_CHECK(isfinite(bf));
    }
    RF_CHECK(RF_HIP_CHECK(rf_gelu_tanh(d_bg, 4, d_by, d_by16, nullptr)));
    from_device(got_big, d_by, sizeof got_big);
    from_device(got_big16, d_by16, sizeof got_big16);
    check_bf16_bits("gelu_tanh big bf16", got_big16, got_big, 4);
    RF_CHECK(RF_HIP_CHECK(rf_gelu_erf(d_bg, 4, d_by, d_by16, nullptr)));
    from_device(got_big, d_by, sizeof got_big);
    from_device(got_big16, d_by16, sizeof got_big16);
    check_bf16_bits("gelu_erf big bf16", got_big16, got_big, 4);
    release(d_by16);
    release(d_by);
    release(d_bu);
    release(d_bg);

    free(got);
    release(d_out);
    release(d_scale);
    release(d_x);
    release(d_resid);
    free(want_mul);
    free(want_add);
    free(scale);
    free(x);
    free(resid);
}

/* --- 2D RoPE ------------------------------------------------------------------------------- */

static void check_rope_2d(uint32_t tokens, uint32_t heads, uint32_t dim, float theta,
                          bool interleaved)
{
    const size_t total = (size_t)tokens * heads * dim;
    float *x = random_f32(total, 700 + tokens + dim + (interleaved ? 1U : 0U), 2.0f);
    int32_t *pos_a = zalloc(tokens * sizeof *pos_a);
    int32_t *pos_b = zalloc(tokens * sizeof *pos_b);
    for (uint32_t t = 0; t < tokens; t++) {
        pos_a[t] = (int32_t)(t / 7);
        pos_b[t] = (int32_t)(t % 7);
    }
    double *want = zalloc(total * sizeof *want);
    const uint32_t quarter = dim / 4;
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t h = 0; h < heads; h++) {
            const size_t row = ((size_t)t * heads + h) * dim;
            for (uint32_t p = 0; p < quarter; p++) {
                const double inv_a = pow((double)theta, -4.0 * (double)p / (double)dim);
                const double ang_a = (double)pos_a[t] * inv_a;
                const double ca = cos(ang_a);
                const double sa = sin(ang_a);
                const size_t i0 = row + (size_t)2 * p;
                want[i0] = (double)x[i0] * ca - (double)x[i0 + 1] * sa;
                want[i0 + 1] = (double)x[i0] * sa + (double)x[i0 + 1] * ca;

                const double inv_b =
                    interleaved ? pow((double)theta, -2.0 * (double)(2 * p + 1) / (double)dim)
                                : inv_a;
                const double ang_b = (double)pos_b[t] * inv_b;
                const double cb = cos(ang_b);
                const double sb = sin(ang_b);
                const size_t j0 = row + dim / 2 + (size_t)2 * p;
                want[j0] = (double)x[j0] * cb - (double)x[j0 + 1] * sb;
                want[j0 + 1] = (double)x[j0] * sb + (double)x[j0 + 1] * cb;
            }
        }
    }
    float *dx = to_device(x, total * sizeof *x);
    int32_t *da = to_device(pos_a, tokens * sizeof *pos_a);
    int32_t *db = to_device(pos_b, tokens * sizeof *pos_b);
    uint16_t *dy16 = to_device(nullptr, total * sizeof(uint16_t));
    /* In-place y == x plus y16 */
    RF_CHECK(RF_HIP_CHECK(
        rf_rope_2d(dx, da, db, tokens, heads, dim, theta, interleaved, dx, dy16, nullptr)));
    float *got = zalloc(total * sizeof *got);
    uint16_t *got16 = zalloc(total * sizeof *got16);
    from_device(got, dx, total * sizeof *got);
    from_device(got16, dy16, total * sizeof *got16);
    check_close("rope_2d", got, want, total, 1e-5);
    check_half_bits("rope_2d y16", got16, got, total);

    free(got16);
    free(got);
    release(dy16);
    release(db);
    release(da);
    release(dx);
    free(want);
    free(pos_b);
    free(pos_a);
    free(x);
}

RF_TEST(vision_rope_2d_matches_reference)
{
    require_gpu();
    check_rope_2d(1, 1, 4, 10000.0f, true);
    check_rope_2d(37, 16, 128, 10000.0f, true); /* Pixtral / NemoChonk */
    check_rope_2d(29, 16, 64, 10000.0f, false); /* Inkling */
    check_rope_2d(13, 3, 12, 10000.0f, false);

    float *dx = to_device(nullptr, 64 * sizeof(float));
    int32_t *dp = to_device(nullptr, 4 * sizeof(int32_t));
    expect_refused(rf_rope_2d(dx, dp, dp, 4, 1, 6, 10000.0f, true, dx, nullptr, nullptr));
    expect_refused(rf_rope_2d(dx, dp, dp, 4, 1, 16, 0.0f, true, dx, nullptr, nullptr));
    expect_refused(rf_rope_2d(dx, dp, dp, 4, 1, 16, 10000.0f, true, nullptr, nullptr, nullptr));
    RF_CHECK(RF_HIP_CHECK(rf_rope_2d(dx, dp, dp, 0, 1, 16, 10000.0f, true, dx, nullptr, nullptr)));
    release(dp);
    release(dx);
}

static size_t check_im2col_2x2_row(const float *chw, const uint16_t *got, uint32_t width,
                                   uint32_t height, uint32_t patch, uint32_t k_pad, uint32_t row,
                                   uint32_t py, uint32_t px)
{
    const uint32_t k_real = 3 * patch * patch;
    const size_t plane = (size_t)width * height;
    size_t bad = 0;
    for (uint32_t i = 0; i < k_pad; i++) {
        float want = 0.0f;
        if (i < k_real) {
            const uint32_t c = i / (patch * patch);
            const uint32_t rem = i % (patch * patch);
            const size_t y = (size_t)py * patch + rem / patch;
            const size_t x = (size_t)px * patch + rem % patch;
            want = chw[c * plane + y * width + x];
        }
        bad += got[(size_t)row * k_pad + i] != rf_float_to_half(want);
    }
    return bad;
}

RF_TEST(vision_im2col_2x2_matches_reference)
{
    require_gpu();
    const uint32_t patch = 16;
    const uint32_t nx = 6;
    const uint32_t ny = 4;
    const uint32_t width = nx * patch;
    const uint32_t height = ny * patch;
    const uint32_t k_pad = 784;
    const size_t chw_n = (size_t)3 * width * height;
    const uint32_t n_patches = nx * ny;
    float *chw = random_f32(chw_n, 811, 2.0f);
    float *d_chw = to_device(chw, chw_n * sizeof *chw);
    uint16_t *d_out = to_device(nullptr, (size_t)n_patches * k_pad * sizeof(uint16_t));
    RF_CHECK(
        RF_HIP_CHECK(rf_vision_im2col_2x2_f16(d_chw, width, height, patch, k_pad, d_out, nullptr)));
    uint16_t *got = zalloc((size_t)n_patches * k_pad * sizeof *got);
    from_device(got, d_out, (size_t)n_patches * k_pad * sizeof *got);
    size_t bad = 0;
    const uint32_t pw = nx / 2;
    const uint32_t ph = ny / 2;
    for (uint32_t ty = 0; ty < ph; ty++) {
        for (uint32_t tx = 0; tx < pw; tx++) {
            for (uint32_t dy = 0; dy < 2; dy++) {
                for (uint32_t dx = 0; dx < 2; dx++) {
                    const uint32_t row = ((ty * pw + tx) * 2 + dy) * 2 + dx;
                    bad += check_im2col_2x2_row(chw, got, width, height, patch, k_pad, row,
                                                ty * 2 + dy, tx * 2 + dx);
                }
            }
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    expect_refused(rf_vision_im2col_2x2_f16(d_chw, patch, height, patch, k_pad, d_out, nullptr));
    free(got);
    release(d_out);
    release(d_chw);
    free(chw);
}

static size_t check_qkv_rope_head(const float *src, size_t embd, int32_t py, int32_t px,
                                  uint32_t dim, uint32_t dim_pad, double theta_scale,
                                  const uint16_t *gq, const uint16_t *gk, const uint16_t *gv,
                                  const uint16_t *gu)
{
    const uint32_t half = dim / 2;
    const uint32_t quarter = half / 2;
    size_t bad = 0;
    for (uint32_t d = 0; d < dim_pad; d++) {
        if (d >= dim) {
            bad += gq[d] != 0 || gk[d] != 0 || gv[d] != 0;
            continue;
        }
        const uint16_t wv = rf_float_to_half(src[2 * embd + d]);
        bad += gv[d] != wv || gu[d] != wv;
        const bool upper = d >= half;
        const uint32_t ic = upper ? d - half : d;
        const bool use_x = ic >= quarter;
        const uint32_t p = use_x ? ic - quarter : ic;
        const double ang = (double)(use_x ? px : py) * pow(theta_scale, (double)p);
        const double c = cos(ang);
        const double s = sin(ang);
        const double wq = upper ? (double)src[ic] * s + (double)src[ic + half] * c
                                : (double)src[ic] * c - (double)src[ic + half] * s;
        const double wk = upper ? (double)src[embd + ic] * s + (double)src[embd + ic + half] * c
                                : (double)src[embd + ic] * c - (double)src[embd + ic + half] * s;
        bad += fabs((double)rf_half_to_float(gq[d]) - wq) > 2e-3;
        bad += fabs((double)rf_half_to_float(gk[d]) - wk) > 2e-3;
    }
    return bad;
}

RF_TEST(vision_qkv_rope_pad_and_unpad_match_reference)
{
    require_gpu();
    const uint32_t tokens = 24;
    const uint32_t heads = 16;
    const uint32_t dim = 72;
    const uint32_t dim_pad = 80;
    const float theta = 10000.0f;
    const size_t embd = (size_t)heads * dim;
    const size_t qkv_n = (size_t)tokens * 3 * embd;
    const size_t pad_n = (size_t)tokens * heads * dim_pad;
    float *qkv = random_f32(qkv_n, 821, 2.0f);
    int32_t *pos_y = zalloc(tokens * sizeof *pos_y);
    int32_t *pos_x = zalloc(tokens * sizeof *pos_x);
    for (uint32_t t = 0; t < tokens; t++) {
        pos_y[t] = (int32_t)(t / 6);
        pos_x[t] = (int32_t)(t % 6);
    }
    float *d_qkv = to_device(qkv, qkv_n * sizeof *qkv);
    int32_t *d_py = to_device(pos_y, tokens * sizeof *pos_y);
    int32_t *d_px = to_device(pos_x, tokens * sizeof *pos_x);
    uint16_t *d_q16 = to_device(nullptr, pad_n * sizeof(uint16_t));
    uint16_t *d_k16 = to_device(nullptr, pad_n * sizeof(uint16_t));
    uint16_t *d_v16 = to_device(nullptr, pad_n * sizeof(uint16_t));
    uint16_t *d_unpad = to_device(nullptr, (size_t)tokens * embd * sizeof(uint16_t));
    const struct rf_vision_qkv_rope_pad_args args = {
        .qkv = d_qkv,
        .pos_y = d_py,
        .pos_x = d_px,
        .tokens = tokens,
        .heads = heads,
        .dim = dim,
        .dim_pad = dim_pad,
        .theta = theta,
        .q16 = d_q16,
        .k16 = d_k16,
        .v16 = d_v16,
    };
    RF_CHECK(RF_HIP_CHECK(rf_vision_qkv_rope_pad_f16(&args, nullptr)));
    RF_CHECK(
        RF_HIP_CHECK(rf_vision_unpad_f16(d_v16, tokens * heads, dim_pad, dim, d_unpad, nullptr)));
    uint16_t *got_q = zalloc(pad_n * sizeof *got_q);
    uint16_t *got_k = zalloc(pad_n * sizeof *got_k);
    uint16_t *got_v = zalloc(pad_n * sizeof *got_v);
    uint16_t *got_u = zalloc((size_t)tokens * embd * sizeof *got_u);
    from_device(got_q, d_q16, pad_n * sizeof *got_q);
    from_device(got_k, d_k16, pad_n * sizeof *got_k);
    from_device(got_v, d_v16, pad_n * sizeof *got_v);
    from_device(got_u, d_unpad, (size_t)tokens * embd * sizeof *got_u);

    const double theta_scale = pow((double)theta, -4.0 / (double)dim);
    size_t bad = 0;
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t h = 0; h < heads; h++) {
            const float *src = qkv + (size_t)t * 3 * embd + (size_t)h * dim;
            const size_t dst = ((size_t)t * heads + h) * dim_pad;
            const size_t udst = ((size_t)t * heads + h) * dim;
            bad += check_qkv_rope_head(src, embd, pos_y[t], pos_x[t], dim, dim_pad, theta_scale,
                                       got_q + dst, got_k + dst, got_v + dst, got_u + udst);
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    expect_refused(rf_vision_unpad_f16(d_v16, tokens * heads, 64, 72, d_unpad, nullptr));
    struct rf_vision_qkv_rope_pad_args bad_args = args;
    bad_args.dim = 70;
    expect_refused(rf_vision_qkv_rope_pad_f16(&bad_args, nullptr));

    free(got_u);
    free(got_v);
    free(got_k);
    free(got_q);
    release(d_unpad);
    release(d_v16);
    release(d_k16);
    release(d_q16);
    release(d_px);
    release(d_py);
    release(d_qkv);
    free(pos_x);
    free(pos_y);
    free(qkv);
}

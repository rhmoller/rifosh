/*
 * GPU tier: the layer-visit kernels of rf_ops.h against CPU references written here from
 * their documented formulas, including the cases the golden dump's 7 tokens never reach: more
 * keys than the 1024-token window and the relative-bias extent, tau != 1, router ties.
 */

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_tier.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"
#include "rf_screen.h"
#include "rf_test.h"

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

/* Uniform in [-scale, scale). */
static float random_float(uint64_t *state, float scale)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

static void fill(float *x, size_t n, uint64_t seed, float scale)
{
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        x[i] = random_float(&state, scale);
    }
}

/* Zeroed host memory; a test cannot go on without it, so failure aborts. */
static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes);
    if (p == nullptr) {
        (void)fputs("test_ops: out of memory\n", stderr);
        abort();
    }
    return p;
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* A device copy of host bytes. Failure aborts, like zalloc. */
static void *upload(const void *host, size_t bytes)
{
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, bytes > 0 ? bytes : 1)) ||
        (bytes > 0 && !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice)))) {
        (void)fputs("test_ops: cannot upload to the GPU\n", stderr);
        abort();
    }
    return device;
}

static bool download(void *host, const void *device, size_t bytes)
{
    return RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) &&
           RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost)));
}

static void release(void *device)
{
    if (device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(device));
    }
}

/* Checks got against want element by element: |got - want| <= tol. Reports the worst. */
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
                     "%s: %zu of %zu off; worst [%zu] = %.9g, want %.9g (tol %.3g)", what, bad, n,
                     worst, (double)got[worst], want[worst], tol);
    }
}

/* rf_inkling_short_conv for one token, in the arguments it used to take. */
static hipError_t short_conv(const float *x, const float *weight, const float *taps, uint32_t heads,
                             float *history, uint32_t channels, float inv_scale, float *y)
{
    const struct rf_inkling_conv_args args = {.x = x,
                                              .weight = weight,
                                              .taps = taps,
                                              .heads = heads,
                                              .history = history,
                                              .channels = channels,
                                              .inv_scale = inv_scale,
                                              .y = y};
    return rf_inkling_short_conv(&args, nullptr);
}

/* --- rms norm ------------------------------------------------------------------------------ */

static void rms_norm_ref(const float *x, const float *w, size_t rows, size_t n, float eps,
                         double *y)
{
    for (size_t r = 0; r < rows; r++) {
        const float *row = x + r * n;
        double sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            sum += (double)(row[i] * row[i]);
        }
        const float scale = 1.0f / sqrtf((float)(sum / (double)n) + eps);
        for (size_t i = 0; i < n; i++) {
            const float v = row[i] * scale;
            y[r * n + i] = w != nullptr ? (double)(v * w[i]) : (double)v;
        }
    }
}

/*
 * rf_rms_norm against rms_norm_ref, bit for bit: ggml sums the float squares in double, and
 * the kernel's sum must round to the same float mean. `outlier` puts one value 300 times the
 * others in each row: the small squares then fall below the ulp of the large partial sums,
 * where a plain float sum loses them.
 */
static void check_rms_norm(size_t rows, size_t n, bool weighted, float magnitude, bool outlier)
{
    float *x = zalloc(rows * n * sizeof *x);
    float *w = zalloc(n * sizeof *w);
    float *got = zalloc(rows * n * sizeof *got);
    double *want = zalloc(rows * n * sizeof *want);
    fill(x, rows * n, 11 + n + (size_t)(magnitude * 1e3f), magnitude);
    fill(w, n, 12 + n, 2.0f);
    for (size_t r = 0; outlier && r < rows; r++) {
        x[r * n + (r * 37) % n] = 300.0f * magnitude;
    }
    rms_norm_ref(x, weighted ? w : nullptr, rows, n, 1e-6f, want);
    float *d_x = upload(x, rows * n * sizeof *x);
    float *d_w = upload(w, n * sizeof *w);
    if (RF_CHECK(RF_HIP_CHECK(rf_rms_norm(d_x, weighted ? d_w : nullptr, (uint32_t)rows,
                                          (uint32_t)n, 1e-6f, d_x, nullptr))) &&
        download(got, d_x, rows * n * sizeof *got)) {
        size_t wrong = 0;
        for (size_t i = 0; i < rows * n; i++) {
            if (!((double)got[i] == want[i]) && wrong++ == 0) {
                printf("    %zu x %zu, magnitude %g%s: [%zu] = %.9g, want %.9g\n", rows, n,
                       (double)magnitude, outlier ? ", outlier" : "", i, (double)got[i], want[i]);
            }
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    release(d_w);
    release(d_x);
    free(want);
    free(got);
    free(w);
    free(x);
}

RF_TEST(rms_norm_matches_ggml_bit_for_bit)
{
    require_gpu();
    for (int e = -6; e <= 6; e += 3) {
        const float magnitude = ldexpf(3.0f, 2 * e); /* 3/4096 .. 12288 */
        for (int outlier = 0; outlier <= 1; outlier++) {
            check_rms_norm(3, 2304, true, magnitude, outlier); /* in place, weighted */
            check_rms_norm(8, 128, false, magnitude, outlier); /* the per-head V norm */
            check_rms_norm(1, 100, true, magnitude, outlier);  /* fewer values than threads */
            check_rms_norm(2, 3000, false, magnitude, outlier);
            check_rms_norm(2, RF_NORM_MAX_N + 1, true, magnitude, outlier); /* wide path */
            check_rms_norm(2, 6656, false, magnitude, outlier);             /* wide unweighted */
            check_rms_norm(2, 6656, true, magnitude, outlier);              /* wide weighted */
        }
    }
}

/* --- dense matvecs ------------------------------------------------------------------------- */

typedef hipError_t (*dense_launcher)(const void *weights, uint32_t rows, uint32_t k, const float *x,
                                     float *y, hipStream_t stream);

static hipError_t launch_f32(const void *w, uint32_t rows, uint32_t k, const float *x, float *y,
                             hipStream_t s)
{
    return rf_matvec_f32(w, rows, k, x, y, s);
}

static hipError_t launch_q6_k(const void *w, uint32_t rows, uint32_t k, const float *x, float *y,
                              hipStream_t s)
{
    return rf_matvec_q6_k_tokens(w, rows, k, x, k, y, rows, 1, s);
}

static void check_dense(enum rf_qtype type, const uint8_t *weights, size_t rows, size_t k)
{
    const size_t bytes = rows * rf_qtype_row_bytes(type, k);
    float *x = zalloc(k * sizeof *x);
    float *got = zalloc(rows * sizeof *got);
    float *want = zalloc(rows * sizeof *want);
    double *mag = zalloc(rows * sizeof *mag);
    double *want_d = zalloc(rows * sizeof *want_d);
    fill(x, k, 21 + k, 2.0f);
    RF_CHECK(rf_matvec_ref(type, weights, rows, k, x, want, mag));
    void *d_w = upload(weights, bytes);
    float *d_x = upload(x, k * sizeof *x);
    float *d_y = upload(got, rows * sizeof *got);
    const dense_launcher launch = type == RF_F32 ? launch_f32 : launch_q6_k;
    if (d_w != nullptr && d_x != nullptr && d_y != nullptr &&
        RF_CHECK(RF_HIP_CHECK(launch(d_w, (uint32_t)rows, (uint32_t)k, d_x, d_y, nullptr))) &&
        download(got, d_y, rows * sizeof *got)) {
        for (size_t r = 0; r < rows; r++) {
            if (!(fabs((double)got[r] - (double)want[r]) <= 1e-5 * mag[r] + 1e-30)) {
                rf_test_fail(__FILE__, __LINE__, "%s row %zu: %.9g, want %.9g (sum|wx| %.3g)",
                             rf_qtype_name(type), r, (double)got[r], (double)want[r], mag[r]);
                break;
            }
        }
    }
    release(d_y);
    release(d_x);
    release(d_w);
    free(want_d);
    free(mag);
    free(want);
    free(got);
    free(x);
}

RF_TEST(matvec_f32_matches_reference)
{
    require_gpu();
    const size_t cases[][2] = {{37, 2304}, {2304, 64}, {5, 4608}};
    for (size_t c = 0; c < 3; c++) {
        const size_t rows = cases[c][0];
        const size_t k = cases[c][1];
        float *w = zalloc(rows * k * sizeof *w);
        fill(w, rows * k, 31 + c, 0.1f);
        check_dense(RF_F32, (const uint8_t *)w, rows, k);
        free(w);
    }
}

RF_TEST(matvec_q6_k_matches_reference)
{
    require_gpu();
    char path[512];
    (void)snprintf(path, sizeof path, "%s/q6_k_blocks.bin", RIFOSH_TEST_DATA_DIR);
    uint8_t *blocks = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(path, &blocks, &size));
    if (!RF_CHECK_UINT_EQ(size, (size_t)64 * 210)) {
        free(blocks);
        return;
    }
    /* The fixture's real rows (three of 2304), then all 64 blocks as rows of one block,
     * then rows of 2 blocks (an odd row count, 13 of 32 lanes' worth of rows in a group). */
    check_dense(RF_Q6_K, blocks, 3, 2304);
    check_dense(RF_Q6_K, blocks, 64, 256);
    check_dense(RF_Q6_K, blocks, 13, 512);
    free(blocks);
}

/* --- input rounding ------------------------------------------------------------------------ */

RF_TEST(round_input_matches_cpu_bit_for_bit)
{
    require_gpu();
    enum {
        K = 9216
    };
    static float x[K];
    static float got[K];
    static float want[K];
    fill(x, K, 41, 5.0f);
    for (size_t i = 256; i < 512; i++) {
        x[i] = 0.0f; /* an all-zero Q8_K block and eight Q8_0 ones */
    }
    for (size_t i = 512; i < 544; i++) {
        x[i] = (float)(i % 4) * 0.5f - 0.75f; /* halves: ties to even */
    }
    /* subnormals (squares of tiny values) and zeros: 127 / amax is inf, the scale 0 */
    for (size_t i = 768; i < 1024; i++) {
        x[i] = i % 3 == 0 ? 0.0f : 1e-42f * (float)(i % 7) * (i % 2 == 0 ? 1.0f : -1.0f);
    }
    const enum rf_qtype types[] = {RF_Q4_K, RF_Q6_K, RF_Q8_0, RF_Q5_0};
    float *d_x = upload(x, sizeof x);
    float *d_out = upload(got, sizeof got);
    for (size_t t = 0; t < 4 && d_x != nullptr && d_out != nullptr; t++) {
        RF_CHECK(rf_ggml_round_input(types[t], x, K, want));
        if (RF_CHECK(RF_HIP_CHECK(rf_round_input(types[t], d_x, K, d_out, nullptr))) &&
            download(got, d_out, sizeof got)) {
            size_t wrong = 0;
            size_t nonzero = 0;
            for (size_t i = 0; i < K; i++) {
                wrong += !rf_test_same_float(got[i], want[i]);
                nonzero += i >= 768 && i < 1024 && want[i] != 0.0f;
            }
            RF_CHECK_UINT_EQ(wrong, 0);
            RF_CHECK_UINT_EQ(nonzero, 0);
        }
    }
    release(d_out);
    release(d_x);
}

/* --- depth mix ----------------------------------------------------------------------------- */

RF_TEST(mix_matches_reference)
{
    require_gpu();
    enum : size_t {
        N = 2304,
        STATES = 5,
        QUERIES = 4
    };
    static float states[STATES][N];
    static float query[QUERIES * N];
    static float got[QUERIES * N];
    static double want[QUERIES * N];
    for (size_t s = 0; s < STATES; s++) {
        fill(states[s], N, 51 + s, 1.0f + (float)s);
    }
    fill(query, QUERIES * N, 57, 0.5f);
    const float scale = 1.0f / sqrtf((float)N);

    /* reference in double from the float normalized states */
    static double normed[STATES][N];
    for (size_t s = 0; s < STATES; s++) {
        rms_norm_ref(states[s], nullptr, 1, N, 1e-6f, normed[s]);
    }
    for (size_t q = 0; q < QUERIES; q++) {
        double score[STATES];
        double m = -(double)INFINITY;
        for (size_t s = 0; s < STATES; s++) {
            double dot = 0.0;
            for (size_t i = 0; i < N; i++) {
                dot += normed[s][i] * (double)query[q * N + i];
            }
            score[s] = dot * (double)scale;
            m = fmax(m, score[s]);
        }
        double sum = 0.0;
        for (size_t s = 0; s < STATES; s++) {
            score[s] = exp(score[s] - m);
            sum += score[s];
        }
        for (size_t i = 0; i < N; i++) {
            double acc = 0.0;
            for (size_t s = 0; s < STATES; s++) {
                acc += normed[s][i] * score[s] / sum;
            }
            want[q * N + i] = acc;
        }
    }

    struct rf_inkling_mix_states st = {.count = STATES};
    float *d_states[STATES] = {nullptr};
    bool ok = true;
    for (size_t s = 0; s < STATES; s++) {
        d_states[s] = upload(states[s], sizeof states[s]);
        st.state[s] = d_states[s];
        ok = ok && d_states[s] != nullptr;
    }
    float *d_query = upload(query, sizeof query);
    float *d_out = upload(got, sizeof got);
    if (ok && d_query != nullptr && d_out != nullptr &&
        RF_CHECK(
            RF_HIP_CHECK(rf_inkling_mix(st, d_query, QUERIES, N, 1e-6f, scale, d_out, nullptr))) &&
        download(got, d_out, sizeof got)) {
        /* normalized values are O(1); float scores and products: a few 1e-6 */
        check_close("mix", got, want, QUERIES * N, 2e-5);
    }
    release(d_out);
    release(d_query);
    for (size_t s = 0; s < STATES; s++) {
        release(d_states[s]);
    }
}

/* --- depth mix rounding: shared by the next two tests --- */

enum : size_t {
    MIX_N = 2304
};

/* ggml's rms_norm scale: float squares summed in double, in order. */
static float ggml_rms_scale(const float *x, size_t n)
{
    double squares = 0.0;
    for (size_t j = 0; j < n; j++) {
        squares += (double)(x[j] * x[j]);
    }
    return 1.0f / sqrtf((float)(squares / (double)n) + 1e-6f);
}

/* Host states and query of one trial; element j belongs to state j % count alone. */
struct mix_trial {
    float states[RF_INKLING_MIX_MAX_STATES][MIX_N];
    float query[MIX_N];
    float got[MIX_N];
    uint32_t count;
};

static void mix_trial_fill(struct mix_trial *t, uint32_t count, float magnitude, uint64_t *rng)
{
    memset(t->states, 0, sizeof t->states);
    memset(t->query, 0, sizeof t->query);
    t->count = count;
    for (size_t j = 0; j < MIX_N; j++) {
        t->states[j % count][j] = random_float(rng, magnitude);
    }
}

/* Runs rf_inkling_mix on the trial with one query column, through device buffers of the same
 * layout. */
static bool mix_trial_run(struct mix_trial *t, struct mix_trial *device)
{
    struct rf_inkling_mix_states st = {.count = t->count};
    for (size_t k = 0; k < t->count; k++) {
        st.state[k] = device->states[k];
    }
    const float scale = 1.0f / sqrtf((float)MIX_N);
    return RF_CHECK(RF_HIP_CHECK(
               hipMemcpy(device, t, offsetof(struct mix_trial, got), hipMemcpyHostToDevice))) &&
           RF_CHECK(RF_HIP_CHECK(
               rf_inkling_mix(st, device->query, 1, MIX_N, 1e-6f, scale, device->got, nullptr))) &&
           download(t->got, device->got, sizeof t->got);
}

/*
 * A mix whose result is exactly known, to pin its rounding to ggml's. Element j belongs to
 * state j % count alone, and the query is zero but at one element of state d, so the score of
 * d is one product, exact on the CPU, and the others are 0. That score, scaled, is 110-140:
 * every other state's weight, e^-110 or less, is 0 in float, and d's is exp(0) = 1 if, as
 * ggml does, the scaled score is rounded before the max is subtracted. Then the output is
 * rms_norm(state d) on d's elements and 0 elsewhere, bit for bit. A fused scale-and-subtract
 * would make d's weight exp(±an ulp) != 1 (the other weights are 0 either way: see the next
 * test for them). A norm summed less exactly than ggml's double moves rms_norm by an ulp:
 * half the trials put one large value in each state, where a float sum loses the small ones.
 */
RF_TEST(mix_rounds_as_ggml)
{
    require_gpu();
    static struct mix_trial t;
    struct mix_trial *device = upload(&t, sizeof t);
    uint64_t rng = 121;
    size_t wrong = 0;
    for (uint32_t trial = 0; trial < 64; trial++) {
        const uint32_t count = 1 + trial % RF_INKLING_MIX_MAX_STATES;
        const uint32_t d = (trial / RF_INKLING_MIX_MAX_STATES) % count;
        const float magnitude = 0.01f * (float)(1U << (trial % 12)); /* 0.01 .. 20 */
        mix_trial_fill(&t, count, magnitude, &rng);
        for (size_t k = 0; trial % 2 == 1 && k < count; k++) {
            /* One large value per state: the small squares then fall below the ulp of the
             * large partial sums, and a float sum, unlike ggml's double one, loses them. */
            t.states[k][k + (size_t)count * (trial % 7)] = 300.0f * magnitude;
        }
        const float norm = ggml_rms_scale(t.states[d], MIX_N);
        size_t at = d;
        while (t.states[d][at] == 0.0f) {
            at += count;
        }
        const float scale = 1.0f / sqrtf((float)MIX_N);
        t.query[at] = (125.0f + random_float(&rng, 15.0f)) / ((t.states[d][at] * norm) * scale);
        if (!mix_trial_run(&t, device)) {
            break;
        }
        for (size_t j = 0; j < MIX_N; j++) {
            const float want = j % count == d ? t.states[d][j] * norm : 0.0f;
            if (!(t.got[j] == want) && wrong++ == 0) {
                printf("    trial %u (%u states): [%zu] = %.9g, want %.9g\n", trial, count, j,
                       (double)t.got[j], (double)want);
            }
        }
    }
    RF_CHECK_UINT_EQ(wrong, 0);
    release(device);
}

/*
 * The softmax weights of a mix, against ggml's rounding to within float exp's error. As in
 * mix_rounds_as_ggml every element belongs to one state, but the query takes one element of
 * each, so every score is one exact product: the max scaled to 110-140, the others 4-12
 * below it. Output element j is then exactly state j's rms_norm times its weight, computed
 * here as ggml does: scale (rounded), subtract the max, exp, sum in double, multiply by the
 * float inverse. GPU and CPU expf may differ by an ulp or two (~2e-7); fusing the scale into
 * the subtraction moves the exponent by up to half an ulp of the scaled score (~4e-6).
 */

/* Sets the query of a trial and returns, in weight[], ggml's softmax weight of each state. */
static void mix_trial_weights(struct mix_trial *t, size_t place, const float *norm, float *weight,
                              uint64_t *rng)
{
    const float scale = 1.0f / sqrtf((float)MIX_N);
    const float top = 125.0f + random_float(rng, 15.0f);
    float m = -INFINITY;
    for (size_t k = 0; k < t->count; k++) {
        const size_t at = k + t->count * place;
        const float x = t->states[k][at] * norm[k];
        const float target = k == 0 ? top : top - 8.0f + random_float(rng, 4.0f);
        t->query[at] = target / (x * scale);
        weight[k] = (x * t->query[at]) * scale; /* ggml: the product, then the rounded scale */
        m = fmaxf(m, weight[k]);
    }
    double sum = 0.0;
    for (size_t k = 0; k < t->count; k++) {
        weight[k] = expf(weight[k] - m);
        sum += (double)weight[k];
    }
    const float inv = (float)(1.0 / sum);
    for (size_t k = 0; k < t->count; k++) {
        weight[k] *= inv;
    }
}

RF_TEST(mix_weights_round_as_ggml)
{
    require_gpu();
    static struct mix_trial t;
    struct mix_trial *device = upload(&t, sizeof t);
    uint64_t rng = 131;
    double worst = 0.0;
    for (uint32_t trial = 0; trial < 64; trial++) {
        mix_trial_fill(&t, 2 + trial % (RF_INKLING_MIX_MAX_STATES - 1), 2.0f, &rng);
        float norm[RF_INKLING_MIX_MAX_STATES] = {0};
        float weight[RF_INKLING_MIX_MAX_STATES] = {0};
        for (size_t k = 0; k < t.count; k++) {
            norm[k] = ggml_rms_scale(t.states[k], MIX_N);
        }
        mix_trial_weights(&t, 1 + trial % 5, norm, weight, &rng);
        if (!mix_trial_run(&t, device)) {
            break;
        }
        for (size_t j = 0; j < MIX_N; j++) {
            const size_t k = j % t.count;
            const double want = (double)((t.states[k][j] * norm[k]) * weight[k]);
            if (want != 0.0) {
                worst = fmax(worst, fabs((double)t.got[j] - want) / fabs(want));
            }
        }
    }
    printf("    worst relative error %.3g\n", worst);
    RF_CHECK(worst < 4e-7);
    release(device);
}

/* --- elementwise --------------------------------------------------------------------------- */

RF_TEST(elementwise_ops_match_reference)
{
    require_gpu();
    enum {
        N = 3000
    };
    static float a[N];
    static float b[N];
    static float c[N];
    static float d[N];
    static float got[N];
    static double want[N];
    fill(a, N, 61, 4.0f);
    fill(b, N, 62, 4.0f);
    fill(c, N, 63, 2.0f);
    fill(d, N, 64, 2.0f);
    float *da = upload(a, sizeof a);
    float *db = upload(b, sizeof b);
    float *dc = upload(c, sizeof c);
    float *dd = upload(d, sizeof d);
    float *dout = upload(got, sizeof got);

    for (size_t i = 0; i < N; i++) {
        want[i] = (double)a[i] + (double)b[i];
    }
    if (RF_CHECK(RF_HIP_CHECK(rf_add(da, db, N, dout, nullptr))) &&
        download(got, dout, sizeof got)) {
        check_close("add", got, want, N, 1e-6);
    }
    for (size_t i = 0; i < N; i++) {
        want[i] = (double)a[i] / (1.0 + exp(-(double)b[i]));
    }
    if (RF_CHECK(RF_HIP_CHECK(rf_mul_sigmoid(da, db, N, dout, nullptr))) &&
        download(got, dout, sizeof got)) {
        check_close("mul_sigmoid", got, want, N, 4e-6);
    }
    for (size_t i = 0; i < N; i++) {
        want[i] = (double)a[i] * 8.0;
    }
    if (RF_CHECK(RF_HIP_CHECK(rf_scale(da, N, 8.0f, dout, nullptr))) &&
        download(got, dout, sizeof got)) {
        check_close("scale", got, want, N, 0.0);
    }
    static float big[N];
    for (size_t i = 0; i < N; i++) {
        big[i] = a[i] * 20.0f;
        want[i] = tanh((double)big[i] / 30.0) * 30.0;
    }
    if (RF_CHECK(RF_HIP_CHECK(hipMemcpy(dout, big, sizeof big, hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(rf_softcap(dout, N, 30.0f, nullptr))) &&
        download(got, dout, sizeof got)) {
        check_close("softcap", got, want, N, 1e-5);
    }
    release(dout);
    release(dd);
    release(dc);
    release(db);
    release(da);
}

/* --- loop controller ---------------------------------------------------------------------- */

/*
 * rf_inkling_loop_controller against a CPU reference in ggml's order: both norms as rms_norm rounds
 * them (bit-exact, tested above), the three matvecs in double, then the update with every op
 * rounded to float. The matvecs' float sums run in another order, so the output is checked
 * to a tolerance: |got - want| <= 2e-6 * (|cur| + |message|), the size of a few roundings of
 * the update's terms.
 */
enum : size_t {
    RANK = 64 /* the loop controllers' rank */
};

/* graph::control for one token in double from the float-rounded normalized inputs: low (RANK)
 * and out (n). */
static void controller_reference(const float *cur, const float *msg, const float *down,
                                 const float *gain, const float *forget, size_t n, float *low,
                                 float *out)
{
    double *normed = zalloc(2 * n * sizeof *normed);
    rms_norm_ref(cur, nullptr, 1, n, 1e-6f, normed);
    rms_norm_ref(msg, nullptr, 1, n, 1e-6f, normed + n);
    float *gate = zalloc(2 * n * sizeof *gate);
    for (size_t i = 0; i < 2 * n; i++) {
        gate[i] = (float)normed[i]; /* exact: rms_norm_ref rounds to float */
    }
    for (size_t r = 0; r < RANK; r++) {
        double dot = 0.0;
        for (size_t i = 0; i < 2 * n; i++) {
            dot += (double)down[r * 2 * n + i] * (double)gate[i];
        }
        low[r] = (float)dot;
    }
    free(gate);
    for (size_t i = 0; i < n; i++) {
        double g = 0.0;
        double f = 0.0;
        for (size_t r = 0; r < RANK; r++) {
            g += (double)gain[i * RANK + r] * (double)low[r];
            f += (double)forget[i * RANK + r] * (double)low[r];
        }
        const float kept = cur[i] - tanhf((float)f) * cur[i];
        out[i] = kept + tanhf((float)g) * msg[i];
    }
    free(normed);
}

/* Bad values of one token's low and out against controller_reference, at most 3 printed; out
 * within out_tol * (|cur| + |msg|). */
static size_t controller_errors(const float *cur, const float *msg, size_t n, const float *low,
                                const float *out, const float *got_low, const float *got,
                                float out_tol, const char *what)
{
    size_t bad = 0;
    for (size_t r = 0; r < RANK; r++) {
        if (!(fabsf(got_low[r] - low[r]) <= 1e-5f * (1.0f + fabsf(low[r]))) && bad++ < 3) {
            printf("    %s: low[%zu] = %.9g, want %.9g\n", what, r, (double)got_low[r],
                   (double)low[r]);
        }
    }
    for (size_t i = 0; i < n; i++) {
        const float tol = out_tol * (fabsf(cur[i]) + fabsf(msg[i]));
        if (!(fabsf(got[i] - out[i]) <= tol) && bad++ < 3) {
            printf("    %s: out[%zu] = %.9g, want %.9g\n", what, i, (double)got[i], (double)out[i]);
        }
    }
    return bad;
}

static void check_loop_controller(size_t n, uint64_t seed)
{
    float *cur = zalloc(n * sizeof *cur);
    float *msg = zalloc(n * sizeof *msg);
    float *down = zalloc(RANK * 2 * n * sizeof *down);
    float *gain = zalloc(n * RANK * sizeof *gain);
    float *forget = zalloc(n * RANK * sizeof *forget);
    float *want = zalloc(n * sizeof *want);
    float *got = zalloc(n * sizeof *got);
    fill(cur, n, seed, 4.0f);
    fill(msg, n, seed + 1, 1.0f);
    fill(down, RANK * 2 * n, seed + 2, 0.05f);
    fill(gain, n * RANK, seed + 3, 0.3f);
    fill(forget, n * RANK, seed + 4, 0.3f);
    float low[RANK] = {0};
    controller_reference(cur, msg, down, gain, forget, n, low, want);
    float *d_cur = upload(cur, n * sizeof *cur);
    float *d_msg = upload(msg, n * sizeof *msg);
    float *d_down = upload(down, RANK * 2 * n * sizeof *down);
    float *d_gain = upload(gain, n * RANK * sizeof *gain);
    float *d_forget = upload(forget, n * RANK * sizeof *forget);
    float *d_low = upload(low, sizeof low);
    float *d_out = upload(got, n * sizeof *got);
    const struct rf_inkling_loop_controller_args args = {
        .cur = d_cur,
        .message = d_msg,
        .down = d_down,
        .gain = d_gain,
        .forget = d_forget,
        .n = (uint32_t)n,
        .rank = RANK,
        .eps = 1e-6f,
        .low = d_low,
        .out = d_out,
    };
    float got_low[RANK];
    if (RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&args, nullptr))) &&
        download(got, d_out, n * sizeof *got) && download(got_low, d_low, sizeof got_low)) {
        RF_CHECK_UINT_EQ(
            controller_errors(cur, msg, n, low, want, got_low, got, 2e-6f, "one token"), 0);
    }
    void *device[] = {d_cur, d_msg, d_down, d_gain, d_forget, d_low, d_out};
    for (size_t i = 0; i < sizeof device / sizeof device[0]; i++) {
        release(device[i]);
    }
    void *host[] = {cur, msg, down, gain, forget, want, got};
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++) {
        free(host[i]);
    }
}

/* A prefill's worth of tokens, tiled (more than a batch and n a multiple of 32: the tiled
 * kernels), inputs strided, each token against the reference. */
static void check_loop_controller_prefill(size_t n, uint32_t tokens, uint64_t seed)
{
    const size_t stride = n + 4;
    float *cur = zalloc(tokens * stride * sizeof *cur);
    float *msg = zalloc(tokens * stride * sizeof *msg);
    float *down = zalloc(RANK * 2 * n * sizeof *down);
    float *gain = zalloc(n * RANK * sizeof *gain);
    float *forget = zalloc(n * RANK * sizeof *forget);
    float *got = zalloc(tokens * n * sizeof *got);
    float *got_low = zalloc((size_t)tokens * RANK * sizeof *got_low);
    float *want = zalloc(n * sizeof *want);
    fill(cur, tokens * stride, seed, 4.0f);
    fill(msg, tokens * stride, seed + 1, 1.0f);
    fill(down, RANK * 2 * n, seed + 2, 0.05f);
    fill(gain, n * RANK, seed + 3, 0.3f);
    fill(forget, n * RANK, seed + 4, 0.3f);
    float *d_cur = upload(cur, tokens * stride * sizeof *cur);
    float *d_msg = upload(msg, tokens * stride * sizeof *msg);
    float *d_down = upload(down, RANK * 2 * n * sizeof *down);
    float *d_gain = upload(gain, n * RANK * sizeof *gain);
    float *d_forget = upload(forget, n * RANK * sizeof *forget);
    float *d_low = upload(got_low, (size_t)tokens * RANK * sizeof *got_low);
    float *d_out = upload(got, tokens * n * sizeof *got);
    const struct rf_inkling_loop_controller_args args = {
        .cur = d_cur,
        .message = d_msg,
        .down = d_down,
        .gain = d_gain,
        .forget = d_forget,
        .n = (uint32_t)n,
        .rank = RANK,
        .eps = 1e-6f,
        .low = d_low,
        .out = d_out,
        .tokens = tokens,
        .cur_stride = stride,
        .message_stride = stride,
        .tiled = true,
    };
    if (RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&args, nullptr))) &&
        download(got, d_out, tokens * n * sizeof *got) &&
        download(got_low, d_low, (size_t)tokens * RANK * sizeof *got_low)) {
        size_t bad = 0;
        for (uint32_t t = 0; t < tokens && bad == 0; t++) {
            float low[RANK];
            controller_reference(cur + t * stride, msg + t * stride, down, gain, forget, n, low,
                                 want);
            char what[48];
            (void)snprintf(what, sizeof what, "n %zu, token %u of %u", n, t, tokens);
            /* the tiled sums are a little less exact: worst 2.05e-6 here against 1.18e-6 for
             * the batch kernels, one token at a time over 7 seeds */
            bad += controller_errors(cur + t * stride, msg + t * stride, n, low, want,
                                     got_low + (size_t)t * RANK, got + (size_t)t * n, 3e-6f, what);
        }
        RF_CHECK_UINT_EQ(bad, 0);
    }
    void *device[] = {d_cur, d_msg, d_down, d_gain, d_forget, d_low, d_out};
    for (size_t i = 0; i < sizeof device / sizeof device[0]; i++) {
        release(device[i]);
    }
    void *host[] = {cur, msg, down, gain, forget, got, got_low, want};
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++) {
        free(host[i]);
    }
}

RF_TEST(loop_controller_of_a_prefill_matches_reference)
{
    require_gpu();
    check_loop_controller_prefill(2304, 45, 161); /* a partial token tile */
    check_loop_controller_prefill(384, 70, 162);  /* two token tiles up, one partial */
    check_loop_controller_prefill(100, 20, 163);  /* n not a multiple of 32: the batch kernels */
}

RF_TEST(loop_controller_matches_reference)
{
    require_gpu();
    check_loop_controller(2304, 141);
    check_loop_controller(100, 142);  /* one partial workgroup up, partial rows down */
    check_loop_controller(3072, 143); /* the largest n */
}

/* With counters, up to RF_BATCH_MAX tokens take one launch: the same bits as two launches, and
 * with a norm after, as rf_rms_norm after them; twice in a row on the same counters, which
 * are left 0. Without counters a norm after is a separate launch: the same bits again. */
struct fused_buffers {
    float *low;
    float *out;
    float *normed;
};

/* One controller call into b (low and normed NaN first: a phase that read them before they
 * were written shows); out and, with a norm, normed downloaded into got. */
static bool run_controller(struct rf_inkling_loop_controller_args args,
                           const struct fused_buffers *b, size_t n, float *got, float *got_normed)
{
    const size_t bytes = args.tokens * n * sizeof(float);
    args.low = b->low;
    args.out = b->out;
    args.normed = b->normed;
    return RF_CHECK(RF_HIP_CHECK(hipMemset(b->low, 0xff, RF_BATCH_MAX * RANK * sizeof(float)))) &&
           RF_CHECK(RF_HIP_CHECK(hipMemset(b->normed, 0xff, bytes))) &&
           RF_CHECK(RF_HIP_CHECK(hipMemset(b->out, 0, bytes))) &&
           RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&args, nullptr))) &&
           download(got, b->out, bytes) &&
           (args.norm_weight == nullptr || download(got_normed, b->normed, bytes));
}

static void check_loop_controller_fused(size_t n, uint64_t seed)
{
    const size_t stride = n + 4; /* tokens' inputs apart, as in a batch's views */
    const size_t inputs = RF_BATCH_MAX * stride;
    const size_t outputs = RF_BATCH_MAX * n;
    float *cur = zalloc(inputs * sizeof *cur);
    float *msg = zalloc(inputs * sizeof *msg);
    float *down = zalloc(RANK * 2 * n * sizeof *down);
    float *gain = zalloc(n * RANK * sizeof *gain);
    float *forget = zalloc(n * RANK * sizeof *forget);
    float *weight = zalloc(n * sizeof *weight);
    float *want = zalloc(outputs * sizeof *want);
    float *want_normed = zalloc(outputs * sizeof *want);
    float *got = zalloc(outputs * sizeof *got);
    float *got_normed = zalloc(outputs * sizeof *got);
    uint32_t *counts = zalloc(RF_INKLING_CONTROL_COUNTERS * sizeof *counts);
    fill(cur, inputs, seed, 2.0f);
    fill(msg, inputs, seed + 1, 1.0f);
    fill(down, RANK * 2 * n, seed + 2, 0.05f);
    fill(gain, n * RANK, seed + 3, 0.3f);
    fill(forget, n * RANK, seed + 4, 0.3f);
    fill(weight, n, seed + 5, 1.0f);
    float *d_cur = upload(cur, inputs * sizeof *cur);
    float *d_msg = upload(msg, inputs * sizeof *msg);
    float *d_down = upload(down, RANK * 2 * n * sizeof *down);
    float *d_gain = upload(gain, n * RANK * sizeof *gain);
    float *d_forget = upload(forget, n * RANK * sizeof *forget);
    float *d_weight = upload(weight, n * sizeof *weight);
    float *d_ref = upload(want, outputs * sizeof *want);
    const struct fused_buffers b = {.low = upload(want, RF_BATCH_MAX * RANK * sizeof *want),
                                    .out = upload(want, outputs * sizeof *want),
                                    .normed = upload(want, outputs * sizeof *want)};
    uint32_t *d_counts = upload(counts, RF_INKLING_CONTROL_COUNTERS * sizeof *counts);
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        const struct rf_inkling_loop_controller_args two = {
            .cur = d_cur,
            .message = d_msg,
            .down = d_down,
            .gain = d_gain,
            .forget = d_forget,
            .n = (uint32_t)n,
            .rank = RANK,
            .eps = 1e-6f,
            .tokens = tokens,
            .cur_stride = stride,
            .message_stride = stride,
        };
        const size_t bytes = tokens * n * sizeof *got;
        if (!run_controller(two, &b, n, want, nullptr) ||
            !RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_ref, b.out, bytes, hipMemcpyDeviceToDevice))) ||
            !RF_CHECK(RF_HIP_CHECK(
                rf_rms_norm(d_ref, d_weight, tokens, (uint32_t)n, 1e-5f, d_ref, nullptr))) ||
            !download(want_normed, d_ref, bytes)) {
            break;
        }
        for (int variant = 0; variant < 5; variant++) {
            /* one launch twice, one launch with the norm twice, two launches with the norm */
            struct rf_inkling_loop_controller_args args = two;
            args.counters = variant < 4 ? d_counts : nullptr;
            const bool norm = variant >= 2;
            args.norm_weight = norm ? d_weight : nullptr;
            args.norm_eps = 1e-5f;
            const bool same = run_controller(args, &b, n, got, got_normed) &&
                              memcmp(got, want, bytes) == 0 &&
                              (!norm || memcmp(got_normed, want_normed, bytes) == 0);
            if (!RF_CHECK(same)) {
                printf("    n %zu, %u tokens, variant %d: not the bits of separate launches\n", n,
                       tokens, variant);
            }
        }
    }
    if (download(counts, d_counts, RF_INKLING_CONTROL_COUNTERS * sizeof *counts)) {
        for (size_t i = 0; i < RF_INKLING_CONTROL_COUNTERS; i++) {
            RF_CHECK_UINT_EQ(counts[i], 0);
        }
    }
    void *device[] = {d_cur, d_msg, d_down, d_gain,   d_forget, d_weight,
                      d_ref, b.low, b.out,  b.normed, d_counts};
    for (size_t i = 0; i < sizeof device / sizeof device[0]; i++) {
        release(device[i]);
    }
    void *host[] = {cur,  msg,         down, gain,       forget, weight,
                    want, want_normed, got,  got_normed, counts};
    for (size_t i = 0; i < sizeof host / sizeof host[0]; i++) {
        free(host[i]);
    }
}

RF_TEST(loop_controller_in_one_launch_gives_the_bits_of_separate_launches)
{
    require_gpu();
    check_loop_controller_fused(2304, 151);
    check_loop_controller_fused(100, 152); /* partial workgroups */
}

/* --- clip ---------------------------------------------------------------------------------- */

static void check_clip(size_t heads, size_t dim, bool scaled, float threshold, float tau)
{
    float *x = zalloc(heads * dim * sizeof *x);
    float *s = zalloc(heads * dim * sizeof *s);
    float *got = zalloc(heads * dim * sizeof *got);
    double *want = zalloc(heads * dim * sizeof *want);
    fill(x, heads * dim, 71 + dim, 4.0f);
    fill(s, heads * dim, 72 + dim, 1.5f);
    for (size_t i = 0; i < dim; i++) {
        x[i] *= 1e-3f; /* head 0 well inside the threshold: left as is */
    }
    for (size_t h = 0; h < heads; h++) {
        double norm2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            const double v = (double)x[h * dim + i] * (scaled ? (double)s[h * dim + i] : 1.0);
            norm2 += v * v;
        }
        const double factor = (double)threshold / fmax(sqrt(norm2), (double)threshold);
        for (size_t i = 0; i < dim; i++) {
            const double v = (double)x[h * dim + i] * (scaled ? (double)s[h * dim + i] : 1.0);
            want[h * dim + i] = v * factor * (double)tau;
        }
    }
    float *d_x = upload(x, heads * dim * sizeof *x);
    float *d_s = upload(s, heads * dim * sizeof *s);
    if (d_x != nullptr && d_s != nullptr &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_clip(d_x, scaled ? d_s : nullptr, (uint32_t)heads,
                                              (uint32_t)dim, threshold, tau, nullptr))) &&
        download(got, d_x, heads * dim * sizeof *got)) {
        check_close("clip", got, want, heads * dim, 1e-5 * (double)threshold * (double)tau);
    }
    release(d_s);
    release(d_x);
    free(want);
    free(got);
    free(s);
    free(x);
}

RF_TEST(clip_matches_reference)
{
    require_gpu();
    check_clip(24, 128, true, 22.627417f, 1.0f); /* Q */
    check_clip(8, 128, false, 22.627417f, 1.0f); /* K */
    check_clip(24, 16, true, 8.0f, 1.25f);       /* R on a global layer past 8191 */
}

/* --- short convolution --------------------------------------------------------------------- */

static void check_short_conv(size_t channels, size_t heads, bool with_taps)
{
    enum {
        TOKENS = 5
    };
    const size_t per_head = channels / heads;
    float *x = zalloc(TOKENS * channels * sizeof *x);
    float *w = zalloc(channels * 4 * sizeof *w);
    float *taps = zalloc(TOKENS * heads * 4 * sizeof *taps);
    float *hist = zalloc(channels * 3 * sizeof *hist);
    float *got = zalloc(channels * sizeof *got);
    double *want = zalloc(channels * sizeof *want);
    fill(x, TOKENS * channels, 81, 3.0f);
    fill(w, channels * 4, 82, 1.0f);
    fill(taps, TOKENS * heads * 4, 83, 1.0f);
    const float inv = 1.0f / sqrtf(with_taps ? 9.0f : 5.0f);
    float *d_x = upload(x, TOKENS * channels * sizeof *x);
    float *d_w = upload(w, channels * 4 * sizeof *w);
    float *d_taps = upload(taps, TOKENS * heads * 4 * sizeof *taps);
    float *d_hist = upload(hist, channels * 3 * sizeof *hist);
    float *d_y = upload(got, channels * sizeof *got);
    /* history on the host as the window: [t-3, t-2, t-1] per channel */
    for (size_t t = 0; t < TOKENS; t++) {
        const float *xt = x + t * channels;
        const float *tt = taps + t * heads * 4;
        for (size_t c = 0; c < channels; c++) {
            const double win[4] = {(double)hist[c * 3], (double)hist[c * 3 + 1],
                                   (double)hist[c * 3 + 2], (double)xt[c]};
            double s = 0.0;
            for (size_t j = 0; j < 4; j++) {
                s += win[j] * (double)w[c * 4 + j];
            }
            if (with_taps) {
                for (size_t lag = 0; lag < 4; lag++) {
                    s += win[3 - lag] * (double)tt[(c / per_head) * 4 + lag];
                }
            }
            want[c] = ((double)xt[c] + s) * (double)inv;
            hist[c * 3] = hist[c * 3 + 1];
            hist[c * 3 + 1] = hist[c * 3 + 2];
            hist[c * 3 + 2] = xt[c];
        }
        if (!RF_CHECK(RF_HIP_CHECK(
                short_conv(d_x + t * channels, d_w, with_taps ? d_taps + t * heads * 4 : nullptr,
                           (uint32_t)heads, d_hist, (uint32_t)channels, inv, d_y))) ||
            !download(got, d_y, channels * sizeof *got)) {
            break;
        }
        check_close("short_conv", got, want, channels, 1e-5);
    }
    static float hist_got[2304 * 3];
    if (download(hist_got, d_hist, channels * 3 * sizeof(float))) {
        RF_CHECK_MEM_EQ(hist_got, hist, channels * 3 * sizeof(float));
    }
    release(d_y);
    release(d_hist);
    release(d_taps);
    release(d_w);
    release(d_x);
    free(want);
    free(got);
    free(hist);
    free(taps);
    free(w);
    free(x);
}

RF_TEST(short_conv_matches_reference_and_keeps_history)
{
    require_gpu();
    check_short_conv(1024, 8, true);  /* K or V of a global layer */
    check_short_conv(2304, 1, false); /* the post-attention and post-FFN convolutions */
}

/* --- attention ----------------------------------------------------------------------------- */

/* rf_inkling_attention's scratch and counters, for up to `keys` keys and a batch. */
struct attention_scratch {
    float *floats;
    size_t n;
    uint32_t *counters;
};

static struct attention_scratch attention_scratch(uint32_t n_head, uint32_t n_head_kv,
                                                  uint32_t keys)
{
    struct attention_scratch s = {.n = rf_inkling_attention_scratch(n_head, keys, RF_BATCH_MAX)};
    void *floats = nullptr;
    void *counters = nullptr;
    const size_t n_counters = (size_t)RF_BATCH_MAX * n_head_kv;
    RF_CHECK(RF_HIP_CHECK(hipMalloc(&floats, s.n * sizeof(float))) &&
             RF_HIP_CHECK(hipMalloc(&counters, n_counters * sizeof(uint32_t))) &&
             RF_HIP_CHECK(hipMemset(counters, 0, n_counters * sizeof(uint32_t))));
    s.floats = floats;
    s.counters = counters;
    return s;
}

static void attention_scratch_free(struct attention_scratch *s)
{
    (void)RF_HIP_CHECK(hipFree(s->floats));
    (void)RF_HIP_CHECK(hipFree(s->counters));
}

struct attention_case {
    uint32_t n_keys;
    uint32_t window;
    uint32_t ring; /* 0, or the cache is a ring of this many rows */
    uint32_t top;  /* 0, or two-tier: each head takes its top keys by random scores */
    bool tail;     /* two-tier with a random tail (rf_inkling_tier_tail's output) */
};

enum {
    TIER_RECENT = 64 /* keys always taken in the two-tier cases */
};

/* Inkling 2's attention shape. */
enum : size_t {
    HEADS = 24,
    KV = 8,
    D = 128,
    REL = 16,
    EXTENT = 1024,
    WIDTH = KV * D
};

/* Whether key j (d before the query) is out of head h's window or two-tier selection. */
static bool left_out(uint32_t d, uint32_t window, const float *scores, const uint32_t *threshold,
                     size_t at, size_t h)
{
    if (window > 0 && d >= window) {
        return true;
    }
    return scores != nullptr && d >= TIER_RECENT &&
           rf_inkling_tier_order(scores[at]) < threshold[h];
}

struct tier_ref {
    const float *scores; /* null, or the two-tier selection (head h's scores at h * n_keys) */
    const uint32_t *threshold;
    const float *tail; /* null, or RF_INKLING_TIER_TAIL a head: what the left-out keys add */
};

/* The tail's max, or m if it has none. */
static double with_tail(double m, const float *tail)
{
    return tail != nullptr && tail[D + 1] > 0.0f ? fmax(m, (double)tail[D]) : m;
}

/* Head h's logit of key j (d before the query). */
static double ref_logit(const float *q, const uint16_t *k, const float *rel_bias, const float *rel,
                        const float *sink, size_t h, uint32_t j, uint32_t d)
{
    const size_t g = h / (HEADS / KV);
    double bias = 0.0;
    for (size_t r = 0; d < EXTENT && r < REL; r++) {
        bias += (double)rel_bias[(size_t)d * REL + r] * (double)rel[h * REL + r];
    }
    double dot = 0.0;
    for (size_t i = 0; i < D; i++) {
        dot += (double)rf_half_to_float(k[(size_t)j * KV * D + g * D + i]) * (double)q[h * D + i];
    }
    return dot / sqrt((double)D) + bias - (double)sink[h];
}

static void attention_ref(const float *q, const uint16_t *k, const uint16_t *v, uint32_t n_keys,
                          uint32_t window, const float *rel_bias, const float *rel,
                          const float *sink, struct tier_ref tier, double *out)
{
    double *p = zalloc(n_keys * sizeof *p);
    for (size_t h = 0; h < HEADS; h++) {
        const size_t g = h / (HEADS / KV);
        double m = 0.0;
        for (uint32_t j = 0; j < n_keys; j++) {
            const uint32_t d = n_keys - 1 - j;
            const bool out_of_it =
                left_out(d, window, tier.scores, tier.threshold, h * n_keys + j, h);
            p[j] = out_of_it ? -(double)INFINITY : ref_logit(q, k, rel_bias, rel, sink, h, j, d);
            m = fmax(m, p[j]);
        }
        const float *tail = tier.tail != nullptr ? tier.tail + h * RF_INKLING_TIER_TAIL : nullptr;
        m = with_tail(m, tail);
        double sum = exp(-m);
        for (uint32_t j = 0; j < n_keys; j++) {
            p[j] = exp(p[j] - m);
            sum += p[j];
        }
        const double tail_scale =
            tail != nullptr && tail[D + 1] > 0.0f ? exp((double)tail[D] - m) : 0.0;
        sum += tail != nullptr ? tail_scale * (double)tail[D + 1] : 0.0;
        for (size_t i = 0; i < D; i++) {
            double acc = 0.0;
            for (uint32_t j = 0; j < n_keys; j++) {
                acc += p[j] * (double)rf_half_to_float(v[(size_t)j * KV * D + g * D + i]);
            }
            acc += tail != nullptr ? tail_scale * (double)tail[i] : 0.0;
            out[h * D + i] = acc / sum;
        }
    }
    free(p);
}

static int compare_desc(const void *a, const void *b)
{
    const uint32_t x = *(const uint32_t *)a;
    const uint32_t y = *(const uint32_t *)b;
    if (x == y) {
        return 0;
    }
    return x < y ? 1 : -1;
}

/* Two-tier: random scores, and each head's threshold at its top-th best old key. Null if the
 * case is not two-tier. */
static float *tier_scores(struct attention_case c, uint32_t *threshold)
{
    if (c.top == 0) {
        return nullptr;
    }
    const size_t rows = c.n_keys;
    float *scores = zalloc(HEADS * rows * sizeof *scores);
    fill(scores, HEADS * rows, 97, 10.0f);
    uint32_t *order = zalloc(rows * sizeof *order);
    const uint32_t old = c.n_keys - TIER_RECENT;
    for (size_t h = 0; h < HEADS; h++) {
        for (uint32_t j = 0; j < old; j++) {
            order[j] = rf_inkling_tier_order(scores[h * rows + j]);
        }
        qsort(order, old, sizeof *order, compare_desc);
        threshold[h] = order[c.top - 1];
    }
    free(order);
    return scores;
}

/* A tail with its max now above, now below the keys', and none for every fourth head. */
static float *random_tail(void)
{
    float *tail = zalloc(HEADS * RF_INKLING_TIER_TAIL * sizeof *tail);
    fill(tail, HEADS * RF_INKLING_TIER_TAIL, 98, 3.0f);
    for (size_t h = 0; h < HEADS; h++) {
        float *th = tail + h * RF_INKLING_TIER_TAIL;
        th[D] = h % 4 == 0 ? -INFINITY : 4.0f * th[D];
        th[D + 1] = h % 4 == 0 ? 0.0f : 50.0f + 10.0f * th[D + 1];
    }
    return tail;
}

static void check_attention(struct attention_case c)
{
    const size_t rows = c.n_keys;
    float *q = zalloc(HEADS * D * sizeof *q);
    float *kf = zalloc(rows * WIDTH * sizeof *kf);
    float *vf = zalloc(rows * WIDTH * sizeof *vf);
    uint16_t *k = zalloc(rows * WIDTH * sizeof *k);
    uint16_t *v = zalloc(rows * WIDTH * sizeof *v);
    float *rel_bias = zalloc(EXTENT * REL * sizeof *rel_bias);
    float rel[HEADS * REL];
    float sink[HEADS];
    float got[HEADS * D] = {0};
    double want[HEADS * D];
    fill(q, HEADS * D, 91, 1.5f);
    fill(kf, rows * WIDTH, 92, 1.5f);
    fill(vf, rows * WIDTH, 93, 2.0f);
    fill(rel_bias, EXTENT * REL, 94, 0.5f);
    fill(rel, HEADS * REL, 95, 2.0f);
    fill(sink, HEADS, 96, 3.0f);
    for (size_t i = 0; i < rows * WIDTH; i++) {
        k[i] = rf_float_to_half(kf[i]);
        v[i] = rf_float_to_half(vf[i]);
    }
    uint32_t threshold[HEADS] = {0};
    float *scores = tier_scores(c, threshold);
    float *tail = c.tail ? random_tail() : nullptr;
    const struct tier_ref tier = {.scores = scores, .threshold = threshold, .tail = tail};
    attention_ref(q, k, v, c.n_keys, c.window, rel_bias, rel, sink, tier, want);
    float *d_scores = scores != nullptr ? upload(scores, HEADS * rows * sizeof *scores) : nullptr;
    float *d_tail =
        tail != nullptr ? upload(tail, HEADS * RF_INKLING_TIER_TAIL * sizeof *tail) : nullptr;
    uint32_t *d_threshold = upload(threshold, sizeof threshold);

    const size_t cache_rows = c.ring > 0 ? c.ring : rows;
    float *d_q = upload(q, HEADS * D * sizeof *q);
    float *d_kf = upload(kf, rows * WIDTH * sizeof *kf);
    float *d_vf = upload(vf, rows * WIDTH * sizeof *vf);
    uint16_t *d_k =
        upload(k, cache_rows * WIDTH * sizeof *k); /* overwritten by rf_inkling_store_kv */
    uint16_t *d_v = upload(v, cache_rows * WIDTH * sizeof *v);
    struct attention_scratch scratch = attention_scratch(HEADS, KV, c.n_keys);
    float *d_rb = upload(rel_bias, EXTENT * REL * sizeof *rel_bias);
    float *d_rel = upload(rel, sizeof rel);
    float *d_sink = upload(sink, sizeof sink);
    float *d_out = upload(got, sizeof got);
    bool ok = d_q != nullptr && d_kf != nullptr && d_vf != nullptr && d_k != nullptr &&
              d_v != nullptr && d_rb != nullptr && d_rel != nullptr && d_sink != nullptr &&
              d_out != nullptr &&
              RF_CHECK(RF_HIP_CHECK(hipMemset(d_k, 0xFF, cache_rows * WIDTH * 2))) &&
              RF_CHECK(RF_HIP_CHECK(hipMemset(d_v, 0xFF, cache_rows * WIDTH * 2)));
    /* fill the caches the way the forward pass does, one row per position */
    for (uint32_t pos = 0; pos < c.n_keys && ok; pos++) {
        const uint32_t row = c.ring > 0 ? pos % c.ring : pos;
        ok = RF_CHECK(
            RF_HIP_CHECK(rf_inkling_store_kv(d_kf + (size_t)pos * WIDTH, d_vf + (size_t)pos * WIDTH,
                                             WIDTH, d_k, d_v, row, nullptr)));
    }
    if (ok && c.n_keys == 1) {
        uint16_t row[WIDTH];
        RF_CHECK(download(row, d_k, sizeof row) && memcmp(row, k, sizeof row) == 0);
    }
    const struct rf_inkling_attention_args args = {
        .q = d_q,
        .k_cache = d_k,
        .v_cache = d_v,
        .n_keys = c.n_keys,
        .n_head = HEADS,
        .n_head_kv = KV,
        .window = c.window,
        .rel_bias = d_rb,
        .rel = d_rel,
        .n_rel = REL,
        .extent = EXTENT,
        .sink = d_sink,
        .scale = 1.0f / sqrtf((float)D),
        .out = d_out,
        .ring = c.ring,
        .scratch = scratch.floats,
        .scratch_floats = scratch.n,
        .counters = scratch.counters,
        .scores = d_scores,
        .scores_stride = rows,
        .threshold = d_threshold,
        .recent = TIER_RECENT,
        .tail = d_tail,
    };
    /* twice: the counters must be back at zero after a launch */
    for (int run = 0; run < 2 && ok; run++) {
        if (RF_CHECK(RF_HIP_CHECK(rf_inkling_attention(&args, nullptr))) &&
            download(got, d_out, sizeof got)) {
            char what[128];
            (void)snprintf(what, sizeof what,
                           "attention, %u keys, window %u, ring %u, top %u%s, run %d", c.n_keys,
                           c.window, c.ring, c.top, c.tail ? " and a tail" : "", run);
            check_close(what, got, want, HEADS * D, 2e-5);
        }
    }
    attention_scratch_free(&scratch);
    if (d_scores != nullptr) {
        release(d_scores);
    }
    release(d_threshold);
    if (d_tail != nullptr) {
        release(d_tail);
    }
    free(tail);
    free(scores);
    release(d_out);
    release(d_sink);
    release(d_rel);
    release(d_rb);
    release(d_v);
    release(d_k);
    release(d_vf);
    release(d_kf);
    release(d_q);
    free(rel_bias);
    free(v);
    free(k);
    free(vf);
    free(kf);
    free(q);
}

RF_TEST(attention_matches_reference)
{
    require_gpu();
    const struct attention_case cases[] = {
        {1, 1024, 0, 0, false},        /* the first token: one key and the sink */
        {7, 1024, 0, 0, false},        /* the golden dump's length */
        {1500, 1024, 0, 0, false},     /* past the window: the oldest 476 keys are skipped */
        {1500, 0, 0, 0, false},        /* global: every key, the oldest past the bias extent */
        {3000, 0, 0, 0, false},        /* chunks: 11, the last one partly used */
        {256, 0, 0, 0, false},         /* exactly one chunk */
        {3000, 1024, 1031, 0, false},  /* a ring: the window's keys are all that is left */
        {1030, 1024, 1031, 0, false},  /* a ring not yet full */
        {20001, 0, 0, 0, false},       /* past the first version's 16384-key limit */
        {20001, 5000, 5100, 0, false}, /* a long window's ring (values loaded early), wrapping
                                          inside chunks */
        {3000, 0, 0, 200, false},      /* two-tier: 200 of the 2936 old keys, and the newest 64 */
        {20001, 0, 0, 1024, false},
        {3000, 0, 0, 200, true}, /* and what the tier gives for the keys left out */
        {20001, 0, 0, 1024, true},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        check_attention(cases[i]);
    }
}

/* --- router -------------------------------------------------------------------------------- */

static void check_router(const float *logits, const float *bias)
{
    enum {
        E = 128,
        USED = 8
    };
    float probs[E];
    float sel[E];
    for (size_t e = 0; e < E; e++) {
        probs[e] = 1.0f / (1.0f + expf(-logits[e]));
        sel[e] = probs[e] + bias[e];
    }
    int32_t want_ids[USED];
    bool taken[E] = {false};
    for (size_t i = 0; i < USED; i++) {
        size_t best = E;
        for (size_t e = 0; e < E; e++) {
            if (!taken[e] && (best == E || sel[e] > sel[best])) {
                best = e; /* strict: ties keep the lower index */
            }
        }
        if (best == E) {
            break; /* cannot happen: there are more experts than picks */
        }
        taken[best] = true;
        want_ids[i] = (int32_t)best;
    }
    double sum = 0.0;
    for (size_t i = 0; i < USED; i++) {
        sum += (double)probs[want_ids[i]];
    }
    double want_norm[USED];
    for (size_t i = 0; i < USED; i++) {
        want_norm[i] = (double)probs[want_ids[i]] / fmax(sum, 6.103515625e-5);
    }

    float *d_logits = upload(logits, E * sizeof *logits);
    float *d_bias = upload(bias, E * sizeof *bias);
    float *d_probs = upload(probs, sizeof probs);
    int32_t ids[USED] = {0};
    float norm[USED] = {0};
    int32_t *d_ids = upload(ids, sizeof ids);
    float *d_norm = upload(norm, sizeof norm);
    if (d_logits != nullptr && d_bias != nullptr && d_probs != nullptr && d_ids != nullptr &&
        d_norm != nullptr &&
        RF_CHECK(RF_HIP_CHECK(
            rf_inkling_router(d_logits, d_bias, E, USED, 1, d_probs, d_ids, d_norm, nullptr))) &&
        download(ids, d_ids, sizeof ids) && download(norm, d_norm, sizeof norm)) {
        RF_CHECK_MEM_EQ(ids, want_ids, sizeof ids);
        check_close("router norm", norm, want_norm, USED, 1e-6);
    }
    release(d_norm);
    release(d_ids);
    release(d_probs);
    release(d_bias);
    release(d_logits);
}

RF_TEST(router_picks_the_top_experts)
{
    require_gpu();
    float logits[128];
    float bias[128];
    fill(logits, 128, 101, 6.0f);
    fill(bias, 128, 102, 0.5f);
    check_router(logits, bias);
    /* ties: equal scores everywhere, so the lowest indices win, in order */
    for (size_t e = 0; e < 128; e++) {
        logits[e] = 0.5f;
        bias[e] = 0.0f;
    }
    check_router(logits, bias);
    /* the bias decides the choice, not the weights */
    for (size_t e = 0; e < 128; e++) {
        logits[e] = (float)e * 0.01f;
        bias[e] = e % 16 == 3 ? 10.0f : 0.0f;
    }
    check_router(logits, bias);
}

/* --- argument checks ----------------------------------------------------------------------- */

static void expect_invalid(hipError_t e)
{
    RF_CHECK_INT_EQ(e, hipErrorInvalidValue);
}

RF_TEST(bad_arguments_are_rejected)
{
    require_gpu();
    void *mem = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&mem, 1 << 16)));
    float *f = mem;
    expect_invalid(rf_matvec_f32(f, 4, 6, f, f, nullptr));     /* k % 4 */
    expect_invalid(rf_matvec_f32(f + 1, 4, 8, f, f, nullptr)); /* alignment */
    expect_invalid(rf_matvec_f32_tokens(f, 4, 8, f, 8, f, 4, 0, nullptr));
    expect_invalid(rf_matvec_f32_tokens(f, 4, 8, f, 8, f, 4, RF_BATCH_MAX + 1, nullptr));
    expect_invalid(rf_matvec_f32_tokens(f, 4, 8, f, 10, f, 4, 2, nullptr)); /* x_stride % 4 */
    expect_invalid(rf_matvec_q6_k_tokens(mem, 4, 100, f, 100, f, 4, 1, nullptr));
    expect_invalid(rf_round_input(RF_F32, f, 256, f, nullptr));
    expect_invalid(rf_round_input(RF_Q4_K, f, 128, f, nullptr));
    expect_invalid(rf_round_input(RF_Q8_0, f, 48, f, nullptr));
    struct rf_inkling_mix_states none = {.count = 0};
    expect_invalid(rf_inkling_mix(none, f, 1, 16, 1e-6f, 1.0f, f, nullptr));
    struct rf_inkling_loop_controller_args ctrl = {.cur = f,
                                                   .message = f,
                                                   .down = f,
                                                   .gain = f,
                                                   .forget = f,
                                                   .n = 2304,
                                                   .rank = 32,
                                                   .eps = 1e-6f,
                                                   .low = f,
                                                   .out = f};
    expect_invalid(rf_inkling_loop_controller(&ctrl, nullptr)); /* rank */
    ctrl.rank = 64;
    ctrl.low = f + 1;
    expect_invalid(rf_inkling_loop_controller(&ctrl, nullptr)); /* alignment */
    ctrl.low = f;
    ctrl.n = RF_NORM_MAX_N + 1;
    expect_invalid(rf_inkling_loop_controller(&ctrl, nullptr));
    struct rf_inkling_mix_states one = {.count = 1, .state = {f}};
    expect_invalid(rf_inkling_mix(one, f, 1, RF_INKLING_MIX_MAX_N + 1, 1e-6f, 1.0f, f, nullptr));
    struct rf_inkling_mix_states many = {.count = RF_INKLING_MIX_MAX_STATES + 1};
    expect_invalid(rf_inkling_mix(many, f, 1, 16, 1e-6f, 1.0f, f, nullptr));
    expect_invalid(rf_inkling_clip(f, nullptr, 2, 16, 0.0f, 1.0f, nullptr));
    expect_invalid(short_conv(f, f, f, 3, f, 16, 1.0f, f));
    /* a backup holds a batch; without one, up to RF_TOKENS_MAX */
    const struct rf_inkling_conv_args too_many = {.x = f,
                                                  .weight = f,
                                                  .history = f,
                                                  .backup = f,
                                                  .channels = 16,
                                                  .y = f,
                                                  .tokens = RF_BATCH_MAX + 1};
    expect_invalid(rf_inkling_short_conv(&too_many, nullptr));
    struct rf_inkling_conv_args far_too_many = too_many;
    far_too_many.backup = nullptr;
    far_too_many.tokens = RF_TOKENS_MAX + 1;
    expect_invalid(rf_inkling_short_conv(&far_too_many, nullptr));
    const struct rf_inkling_conv_args sum_with_taps = {.x = f,
                                                       .weight = f,
                                                       .taps = f,
                                                       .heads = 1,
                                                       .history = f,
                                                       .channels = 16,
                                                       .y = f,
                                                       .base = f,
                                                       .sum = f};
    expect_invalid(rf_inkling_short_conv(&sum_with_taps, nullptr));
    expect_invalid(rf_inkling_conv_rollback(f, f, 16, RF_BATCH_MAX + 1, nullptr));
    expect_invalid(rf_inkling_router(f, f, 128, 8, 0, f, mem, f, nullptr));
    expect_invalid(rf_inkling_router(f, f, 128, 8, RF_BATCH_MAX + 1, f, mem, f, nullptr));
    expect_invalid(rf_argmax_rows(f, 1, 16, 8, mem, nullptr));
    expect_invalid(rf_matvec_q6_k_tokens(nullptr, 1, 256, f, 256, f, 1, 0, nullptr));
    expect_invalid(rf_matvec_q6_k_tokens(nullptr, 1, 100, f, 256, f, 1, 1, nullptr));
    expect_invalid(rf_softcap(f, 16, 0.0f, nullptr));
    expect_invalid(rf_inkling_router(f, f, 300, 8, 1, f, mem, f, nullptr));
    expect_invalid(rf_inkling_router(f, f, 128, 33, 1, f, mem, f, nullptr));
    expect_invalid(rf_inkling_router(f, f, 4, 8, 1, f, mem, f, nullptr));
    struct attention_scratch scratch = attention_scratch(24, 8, 64);
    struct rf_inkling_attention_args a = {.q = f,
                                          .k_cache = mem,
                                          .v_cache = mem,
                                          .n_keys = 0,
                                          .n_head = 24,
                                          .n_head_kv = 8,
                                          .n_rel = 16,
                                          .rel_bias = f,
                                          .rel = f,
                                          .sink = f,
                                          .scale = 1.0f,
                                          .out = f,
                                          .scratch = scratch.floats,
                                          .scratch_floats = scratch.n,
                                          .counters = scratch.counters};
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_keys = 10000; /* more keys than the scratch has room for */
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_keys = 1;
    a.counters = nullptr;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.counters = scratch.counters;
    a.scratch = nullptr;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.scratch = scratch.floats;
    a.ring = 16; /* a ring needs a window */
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.window = 16;
    a.n_queries = 2; /* and room for it and the batch */
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.ring = 0;
    a.window = 0;
    a.n_queries = 0;
    a.n_keys = RF_INKLING_ATTENTION_MAX_KEYS + 1;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_keys = 1;
    a.n_head_kv = 7;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_head_kv = 12; /* 24 / 12: two query heads a KV head, where Inkling has 3 */
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_head_kv = 8;
    a.n_rel = 33;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    attention_scratch_free(&scratch);
    (void)RF_HIP_CHECK(hipFree(mem));
}

/* The pick and its probability, on the host in doubles: the first of the largest (NaNs
 * passed over). */
static void top_reference(const float *l, uint32_t n, int32_t *pick, double *p)
{
    int32_t best = -1;
    for (uint32_t i = 0; i < n; i++) {
        if (!isnan(l[i]) && (best < 0 || l[i] > l[best])) {
            best = (int32_t)i;
        }
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n && best >= 0; i++) {
        if (!isnan(l[i])) {
            sum += exp((double)l[i] - (double)l[best]);
        }
    }
    *pick = best;
    *p = best >= 0 ? 1.0 / sum : 0.0;
}

static void check_top(const float *l, uint32_t n)
{
    float *d_l = upload(l, (n > 0 ? n : 1) * sizeof *l);
    int32_t pick = 0;
    float p = 0.0f;
    const float parts[RF_TOP_PROB_SCRATCH] = {0};
    int32_t *d_pick = upload(&pick, sizeof pick);
    float *d_p = upload(&p, sizeof p);
    float *d_parts = upload(parts, sizeof parts);
    int32_t want_pick = 0;
    double want_p = 0.0;
    top_reference(l, n, &want_pick, &want_p);
    if (RF_CHECK(RF_HIP_CHECK(rf_top_prob(d_l, n, d_parts, d_pick, d_p, nullptr))) &&
        download(&pick, d_pick, sizeof pick) && download(&p, d_p, sizeof p)) {
        RF_CHECK_INT_EQ(pick, want_pick);
        if (!RF_CHECK(fabs((double)p - want_p) <= 1e-5 * want_p + 1e-12)) {
            printf("  n %u: p %.9g, want %.9g\n", n, (double)p, want_p);
        }
    }
    release(d_l);
    release(d_pick);
    release(d_p);
    release(d_parts);
}

RF_TEST(top_prob_is_the_first_largest_and_its_softmax)
{
    require_gpu();
    enum {
        VOCAB = 248320
    };
    uint64_t state = 91;
    float *l = zalloc(VOCAB * sizeof *l);
    for (uint32_t i = 0; i < VOCAB; i++) {
        l[i] = random_float(&state, 8.0f);
    }
    check_top(l, VOCAB);
    /* a tie between threads and a NaN above it: the lower of the two */
    l[200001] = 30.0f;
    l[70000] = 30.0f;
    l[5] = NAN;
    check_top(l, VOCAB);
    /* one clear winner: p near 1 */
    l[123] = 60.0f;
    check_top(l, VOCAB);
    /* a tie between workgroups: the lower still */
    l[123] = 30.0f;
    l[247000] = 61.0f;
    l[9] = 61.0f;
    check_top(l, VOCAB);
    /* few logits, fewer than the threads, and fewer than the workgroups */
    check_top(l + 1000, 7);
    check_top(l + 1000, 300);
    for (uint32_t i = 0; i < 9; i++) {
        l[i] = NAN;
    }
    check_top(l, 9); /* nothing to pick: -1 and 0 */
    check_top(l, 0);
    free(l);
}

/* Multi-token F32 matvec gives every token the exact bits of rf_matvec_f32 across T = 1..8. */
RF_TEST(matvec_f32_tokens_matches_single_token)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 513,
        K = 384,
        X_STRIDE = K + 4,
        Y_STRIDE = ROWS + 3
    };
    float *w = zalloc((size_t)ROWS * K * sizeof *w);
    float *x = zalloc((size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x);
    float *got = zalloc((size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *got);
    float *want = zalloc((size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *want);
    uint64_t seed = 4242;
    for (size_t i = 0; i < (size_t)ROWS * K; i++) {
        w[i] = random_float(&seed, 0.5f);
    }
    for (size_t i = 0; i < (size_t)RF_BATCH_MAX * X_STRIDE; i++) {
        x[i] = random_float(&seed, 1.0f);
    }
    float *dw = nullptr;
    float *dx = nullptr;
    float *dy = nullptr;
    float *d1 = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dw, (size_t)ROWS * K * sizeof *w)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dx, (size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dy, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *dy)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&d1, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *d1)));
    RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(dw, w, (size_t)ROWS * K * sizeof *w, hipMemcpyHostToDevice)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(dx, x, (size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x, hipMemcpyHostToDevice)));
    for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_f32(dw, ROWS, K, dx + (size_t)t * X_STRIDE,
                                              d1 + (size_t)t * Y_STRIDE, nullptr)));
    }
    RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(want, d1, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *want,
                                      hipMemcpyDeviceToHost)));
    for (uint32_t toks = 1; toks <= RF_BATCH_MAX; toks++) {
        RF_REQUIRE(RF_HIP_CHECK(
            rf_matvec_f32_tokens(dw, ROWS, K, dx, X_STRIDE, dy, Y_STRIDE, toks, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(
            hipMemcpy(got, dy, (size_t)toks * Y_STRIDE * sizeof *got, hipMemcpyDeviceToHost)));
        for (uint32_t t = 0; t < toks; t++) {
            bool exact = true;
            for (uint32_t r = 0; r < ROWS && exact; r++) {
                exact = rf_test_same_float(got[(size_t)t * Y_STRIDE + r],
                                           want[(size_t)t * Y_STRIDE + r]);
            }
            RF_CHECK(exact);
        }
    }
    (void)RF_HIP_CHECK(hipFree(d1));
    (void)RF_HIP_CHECK(hipFree(dy));
    (void)RF_HIP_CHECK(hipFree(dx));
    (void)RF_HIP_CHECK(hipFree(dw));
    free(want);
    free(got);
    free(x);
    free(w);
}

/* Multi-token BF16 matvec gives bit-identical output to rf_matvec_f32_tokens across T = 1..8
 * when weights are exact BF16 values (both <= 1024-row and > 1024-row paths), and rejects invalid
 * arguments. */
RF_TEST(matvec_bf16_tokens_matches_f32_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 1091,
        SMALL_ROWS = 513,
        K = 384,
        X_STRIDE = K + 4,
        Y_STRIDE = ROWS + 3
    };
    float *wf32 = zalloc((size_t)ROWS * K * sizeof *wf32);
    uint16_t *wbf16 = zalloc((size_t)ROWS * K * sizeof *wbf16);
    float *x = zalloc((size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x);
    float *got = zalloc((size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *got);
    float *want = zalloc((size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *want);
    uint64_t seed = 5151;
    for (size_t i = 0; i < (size_t)ROWS * K; i++) {
        const float v = random_float(&seed, 0.5f);
        uint32_t bits = 0;
        memcpy(&bits, &v, sizeof bits);
        bits &= 0xFFFF0000U; /* exact BF16 value */
        memcpy(&wf32[i], &bits, sizeof bits);
        wbf16[i] = (uint16_t)(bits >> 16);
    }
    for (size_t i = 0; i < (size_t)RF_BATCH_MAX * X_STRIDE; i++) {
        x[i] = random_float(&seed, 1.0f);
    }
    float *dw32 = nullptr;
    uint16_t *dw16 = nullptr;
    float *dx = nullptr;
    float *dy = nullptr;
    float *d1 = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dw32, (size_t)ROWS * K * sizeof *wf32)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dw16, (size_t)ROWS * K * sizeof *wbf16)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dx, (size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&dy, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *dy)));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&d1, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *d1)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(dw32, wf32, (size_t)ROWS * K * sizeof *wf32, hipMemcpyHostToDevice)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(dw16, wbf16, (size_t)ROWS * K * sizeof *wbf16, hipMemcpyHostToDevice)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(dx, x, (size_t)RF_BATCH_MAX * X_STRIDE * sizeof *x, hipMemcpyHostToDevice)));
    const uint32_t row_cases[2] = {SMALL_ROWS, ROWS};
    for (size_t ci = 0; ci < 2; ci++) {
        const uint32_t nrows = row_cases[ci];
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_f32_tokens(dw32, nrows, K, dx, X_STRIDE, d1, Y_STRIDE,
                                                     RF_BATCH_MAX, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(want, d1, (size_t)RF_BATCH_MAX * Y_STRIDE * sizeof *want,
                                          hipMemcpyDeviceToHost)));
        for (uint32_t toks = 1; toks <= RF_BATCH_MAX; toks++) {
            RF_REQUIRE(RF_HIP_CHECK(
                rf_matvec_bf16_tokens(dw16, nrows, K, dx, X_STRIDE, dy, Y_STRIDE, toks, nullptr)));
            RF_REQUIRE(RF_HIP_CHECK(
                hipMemcpy(got, dy, (size_t)toks * Y_STRIDE * sizeof *got, hipMemcpyDeviceToHost)));
            for (uint32_t t = 0; t < toks; t++) {
                bool exact = true;
                for (uint32_t r = 0; r < nrows && exact; r++) {
                    exact = rf_test_same_float(got[(size_t)t * Y_STRIDE + r],
                                               want[(size_t)t * Y_STRIDE + r]);
                }
                RF_CHECK(exact);
            }
        }
    }
    expect_invalid(rf_matvec_bf16_tokens(dw16, 4, 8, dx, 8, dy, 4, 0, nullptr));
    expect_invalid(rf_matvec_bf16_tokens(dw16, 4, 8, dx, 8, dy, 4, RF_BATCH_MAX + 1, nullptr));
    expect_invalid(rf_matvec_bf16_tokens(dw16, 4, 6, dx, 8, dy, 4, 1, nullptr));     /* k % 4 */
    expect_invalid(rf_matvec_bf16_tokens(dw16 + 1, 4, 8, dx, 8, dy, 4, 1, nullptr)); /* align8 */
    expect_invalid(rf_matvec_bf16_tokens(dw16, 4, 8, dx, 10, dy, 4, 2, nullptr)); /* x_stride % 4 */
    RF_CHECK(RF_HIP_CHECK(rf_matvec_bf16_tokens(dw16, 0, 8, dx, 8, dy, 4, 1, nullptr)));
    (void)RF_HIP_CHECK(hipFree(d1));
    (void)RF_HIP_CHECK(hipFree(dy));
    (void)RF_HIP_CHECK(hipFree(dx));
    (void)RF_HIP_CHECK(hipFree(dw16));
    (void)RF_HIP_CHECK(hipFree(dw32));
    free(want);
    free(got);
    free(x);
    free(wbf16);
    free(wf32);
}

static void fill_screen_quant(enum rf_qtype type, uint8_t *w, uint32_t rows, uint32_t k,
                              uint64_t *rng)
{
    const size_t row_bytes = rf_qtype_row_bytes(type, k);
    for (size_t i = 0; i < (size_t)rows * row_bytes; i++) {
        w[i] = (uint8_t)(splitmix64(rng) & 0xFFU);
    }
    const uint16_t sc = 0x2C00U; /* 0.0625f in f16 */
    const uint16_t sm = 0x2400U; /* 0.015625f in f16 */
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t *rp = w + (size_t)r * row_bytes;
        if (type == RF_Q6_K) {
            for (uint32_t b = 0; b < k / 256U; b++) {
                memcpy(rp + (size_t)b * 210U + 208U, &sc, sizeof sc);
            }
        } else if (type == RF_Q4_K) {
            for (uint32_t b = 0; b < k / 256U; b++) {
                memcpy(rp + (size_t)b * 144U, &sc, sizeof sc);
                memcpy(rp + (size_t)b * 144U + 2U, &sm, sizeof sm);
            }
        } else {
            for (uint32_t b = 0; b < k / 32U; b++) {
                memcpy(rp + (size_t)b * 34U, &sc, sizeof sc);
            }
        }
    }
}

static void verify_screen_token(const float *rt, const float *gt, uint32_t rows, float margin)
{
    uint32_t r_best = 0;
    uint32_t g_best = 0;
    for (uint32_t r = 1; r < rows; r++) {
        if (rt[r] > rt[r_best]) {
            r_best = r;
        }
        if (gt[r] > gt[g_best]) {
            g_best = r;
        }
    }
    RF_CHECK_UINT_EQ(g_best, r_best);
    RF_CHECK(rf_test_same_float(gt[r_best], rt[r_best]));
    if (margin < 0.0f) {
        const float cut = rt[r_best] + margin;
        for (uint32_t r = 0; r < rows; r++) {
            if (rt[r] >= cut) {
                RF_CHECK(rf_test_same_float(gt[r], rt[r]));
            }
        }
    }
}

static void verify_sparse_token(const float *rt, const struct rf_sparse_logits *sp, uint32_t rows,
                                float margin)
{
    RF_CHECK(sp->count > 0U && sp->count <= RF_SPARSE_LOGITS_MAX);
    uint32_t r_best = 0;
    for (uint32_t r = 1; r < rows; r++) {
        if (rt[r] > rt[r_best]) {
            r_best = r;
        }
    }
    bool found_best = false;
    for (uint32_t i = 0; i < sp->count; i++) {
        RF_REQUIRE(sp->ids[i] >= 0 && (uint32_t)sp->ids[i] < rows);
        RF_CHECK(rf_test_same_float(sp->vals[i], rt[sp->ids[i]]));
        if ((uint32_t)sp->ids[i] == r_best) {
            found_best = true;
        }
    }
    RF_CHECK(found_best);
    if (margin < 0.0f) {
        const float cut = rt[r_best] + margin;
        for (uint32_t r = 0; r < rows; r++) {
            if (rt[r] >= cut) {
                bool seen = false;
                for (uint32_t i = 0; i < sp->count; i++) {
                    if ((uint32_t)sp->ids[i] == r) {
                        seen = true;
                        break;
                    }
                }
                RF_CHECK(seen);
            }
        }
    }
}

static void check_lm_screen_case(enum rf_qtype type, uint32_t rows, uint32_t stride, uint32_t k,
                                 uint32_t tokens, float softcap, uint64_t seed)
{
    const size_t row_bytes = rf_qtype_row_bytes(type, k);
    uint8_t *w = zalloc((size_t)rows * row_bytes);
    float *x = zalloc((size_t)tokens * k * sizeof *x);
    uint64_t rng = seed;
    fill_screen_quant(type, w, rows, k, &rng);
    for (size_t i = 0; i < (size_t)tokens * k; i++) {
        x[i] = random_float(&rng, 0.5f);
    }
    uint8_t *d_w = upload(w, (size_t)rows * row_bytes);
    float *d_x = upload(x, (size_t)tokens * k * sizeof *x);
    void *d_table = nullptr;
    void *d_scratch = nullptr;
    float *d_ref = nullptr;
    float *d_got = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&d_table, rf_lm_screen_bytes(rows, k))));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&d_scratch, rf_lm_screen_scratch_bytes(rows))));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&d_ref, (size_t)tokens * stride * sizeof(float))));
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&d_got, (size_t)tokens * stride * sizeof(float))));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_table, 0, rf_lm_screen_bytes(rows, k))));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_scratch, 0, rf_lm_screen_scratch_bytes(rows))));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ref, 0, (size_t)tokens * stride * sizeof(float))));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_got, 0, (size_t)tokens * stride * sizeof(float))));

    struct rf_lm_screen scr = {0};
    RF_REQUIRE(RF_HIP_CHECK(rf_lm_screen_build(type, d_w, rows, k, d_table, &scr, nullptr)));
    if (type == RF_Q6_K) {
        RF_REQUIRE(RF_HIP_CHECK(
            rf_matvec_q6_k_tokens(d_w, rows, k, d_x, k, d_ref, stride, tokens, nullptr)));
    } else if (type == RF_Q4_K) {
        const struct rf_q4_k_segment seg = {
            .weights = d_w, .x = d_x, .y = d_ref, .rows = rows, .x_stride = k, .y_stride = stride};
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&seg, 1, k, tokens, nullptr)));
    } else {
        RF_REQUIRE(RF_HIP_CHECK(
            rf_matvec_q8_0_tokens(d_w, rows, k, d_x, k, d_ref, stride, tokens, nullptr)));
    }
    if (softcap > 0.0f) {
        RF_REQUIRE(RF_HIP_CHECK(rf_softcap(d_ref, tokens * stride, softcap, nullptr)));
    }

    float *ref = zalloc((size_t)tokens * stride * sizeof *ref);
    float *got = zalloc((size_t)tokens * stride * sizeof *got);
    RF_REQUIRE(download(ref, d_ref, (size_t)tokens * stride * sizeof *ref));

    struct rf_sparse_logits *sp = calloc(tokens, sizeof *sp);
    RF_REQUIRE(sp != nullptr);
    const float margins[2] = {0.0f, -4.0f};
    for (int mi = 0; mi < 2; mi++) {
        const struct rf_lm_screen_args args = {
            .type = type,
            .weights = d_w,
            .screen = &scr,
            .x = d_x,
            .tokens = tokens,
            .margin = margins[mi],
            .softcap = softcap,
            .logits_stride = stride,
            .scratch = d_scratch,
            .logits = d_got,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_lm_screen_head(&args, nullptr)));
        bool fell_back = true;
        RF_REQUIRE(RF_HIP_CHECK(
            rf_lm_screen_read_sparse(d_scratch, rows, tokens, sp, &fell_back, nullptr)));
        RF_CHECK(!fell_back);
        RF_REQUIRE(download(got, d_got, (size_t)tokens * stride * sizeof *got));
        for (uint32_t t = 0; t < tokens; t++) {
            verify_screen_token(ref + (size_t)t * stride, got + (size_t)t * stride, rows,
                                margins[mi]);
            verify_sparse_token(ref + (size_t)t * stride, &sp[t], rows, margins[mi]);
        }
    }

    free(sp);
    free(got);
    free(ref);
    release(d_got);
    release(d_ref);
    release(d_scratch);
    release(d_table);
    release(d_x);
    release(d_w);
    free(x);
    free(w);
}

RF_TEST(lm_screen_matches_exact_q6k_q4k_q8_0)
{
    require_gpu();
    check_lm_screen_case(RF_Q6_K, 1024, 1024, 2048, 1, 0.0f, 101);
    check_lm_screen_case(RF_Q6_K, 1024, 1024, 2048, 5, 0.0f, 102);
    check_lm_screen_case(RF_Q6_K, 1003, 1024, 2304, 1, 30.0f, 103);
    check_lm_screen_case(RF_Q6_K, 1003, 1024, 2304, 4, 30.0f, 104);
    check_lm_screen_case(RF_Q4_K, 1003, 1024, 2304, 4, 30.0f, 105);
    check_lm_screen_case(RF_Q8_0, 512, 512, 2048, 3, 0.0f, 106);

    struct rf_lm_screen scr = {0};
    bool fell_back = false;
    expect_invalid(rf_lm_screen_build(RF_F32, nullptr, 256, 2048, nullptr, &scr, nullptr));
    expect_invalid(rf_lm_screen_head(nullptr, nullptr));
    expect_invalid(rf_lm_screen_read_sparse(nullptr, 256, 1, nullptr, &fell_back, nullptr));
}

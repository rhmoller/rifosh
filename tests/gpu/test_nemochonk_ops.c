/*
 * GPU tier: NemoChonk kernels (rf_nemochonk_ops.h) against CPU references written here, on
 * awkward sizes: head counts and widths the model does not have, attention over more
 * positions than a workgroup has threads, ties among the router's experts, and the limits.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_nemochonk_ops.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_sample.h"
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

/* Uniform in [-scale, scale). */
static float random_float(uint64_t *state, float scale)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

static void fill(float *x, size_t n, uint64_t seed, float scale)
{
    for (size_t i = 0; i < n; i++) {
        x[i] = random_float(&seed, scale);
    }
}

/* Zeroed host memory; a test cannot go on without it, so failure aborts. */
static void *zalloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        (void)fputs("test_nemochonk_ops: out of memory\n", stderr);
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

/* A device copy of host bytes (or zeroed device memory, host null). Failure aborts. */
static void *upload(const void *host, size_t bytes)
{
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, bytes > 0 ? bytes : 1)) ||
        (host != nullptr && bytes > 0 &&
         !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice))) ||
        (host == nullptr && !RF_HIP_CHECK(hipMemset(device, 0, bytes > 0 ? bytes : 1)))) {
        (void)fputs("test_nemochonk_ops: cannot upload to the GPU\n", stderr);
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
    (void)RF_HIP_CHECK(hipFree(device));
}

/* The largest |got - want| / max(|want|, floor) over n values. */
static double worst_error(const float *got, const double *want, size_t n, double floor)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double scale = fabs(want[i]) > floor ? fabs(want[i]) : floor;
        const double e = fabs((double)got[i] - want[i]) / scale;
        worst = e > worst || isnan(e) ? e : worst;
    }
    return worst;
}

static double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

static double silu(double x)
{
    return x * sigmoid(x);
}

/* A state updated in place: a ring of one slot. */
static struct rf_ring in_place(float *state)
{
    return (struct rf_ring){.base = state, .slots = 1};
}

static void expect_invalid(hipError_t e)
{
    RF_CHECK_INT_EQ(e, hipErrorInvalidValue);
}

/* --- the wide residual ------------------------------------------------------------------- */

/*
 * Reads of the streams, normed: each value's sum in float, the second and third products
 * fused, as ggml adds them (computed here), then rf_rms_norm's bits on those sums. Widths
 * short of the norm's 3072 and at it, 3 tokens, one read and two in a launch.
 */
static void check_read_norm(uint32_t n, uint32_t count, uint64_t seed)
{
    enum : uint32_t {
        TOKENS = 3
    };
    const size_t values = (size_t)TOKENS * n;
    float *streams = zalloc(3 * values * sizeof(float));
    float *sums = zalloc(values * sizeof(float));
    float *got = zalloc(values * sizeof(float));
    float *want = zalloc(values * sizeof(float));
    float weights[RF_NEMOCHONK_READS_MAX][3];
    float *norm = zalloc((size_t)RF_NEMOCHONK_READS_MAX * n * sizeof(float));
    fill(streams, 3 * values, seed, 4.0f);
    fill(&weights[0][0], (size_t)3 * RF_NEMOCHONK_READS_MAX, seed + 1, 1.5f);
    fill(norm, (size_t)RF_NEMOCHONK_READS_MAX * n, seed + 2, 2.0f);
    float *d_streams = upload(streams, 3 * values * sizeof(float));
    float *d_sums = upload(nullptr, values * sizeof(float));
    float *d_want = upload(nullptr, values * sizeof(float));
    float *d_weights = upload(weights, sizeof weights);
    float *d_norm = upload(norm, (size_t)RF_NEMOCHONK_READS_MAX * n * sizeof(float));
    float *d_out[RF_NEMOCHONK_READS_MAX];
    struct rf_nemochonk_read reads[RF_NEMOCHONK_READS_MAX];
    for (uint32_t r = 0; r < RF_NEMOCHONK_READS_MAX; r++) {
        d_out[r] = upload(nullptr, values * sizeof(float));
        reads[r] = (struct rf_nemochonk_read){
            .weights = d_weights + (size_t)3 * r, .norm = d_norm + (size_t)r * n, .y = d_out[r]};
    }
    const float eps = 1e-5f;
    if (RF_CHECK(RF_HIP_CHECK(
            rf_nemochonk_hc_read_norm(d_streams, n, TOKENS, eps, reads, count, nullptr)))) {
        for (uint32_t r = 0; r < count; r++) {
            for (size_t i = 0; i < values; i++) {
                float sum = weights[r][0] * streams[3 * i];
                sum = fmaf(weights[r][1], streams[3 * i + 1], sum);
                sums[i] = fmaf(weights[r][2], streams[3 * i + 2], sum);
            }
            if (RF_CHECK(RF_HIP_CHECK(
                    hipMemcpy(d_sums, sums, values * sizeof(float), hipMemcpyHostToDevice))) &&
                RF_CHECK(RF_HIP_CHECK(rf_rms_norm(d_sums, d_norm + (size_t)r * n, TOKENS, n, eps,
                                                  d_want, nullptr))) &&
                download(want, d_want, values * sizeof(float)) &&
                download(got, d_out[r], values * sizeof(float))) {
                if (!RF_CHECK(memcmp(got, want, values * sizeof(float)) == 0)) {
                    printf("    read %u of %u, n %u\n", r, count, n);
                }
            }
        }
    }
    for (uint32_t r = 0; r < RF_NEMOCHONK_READS_MAX; r++) {
        release(d_out[r]);
    }
    release(d_norm);
    release(d_weights);
    release(d_want);
    release(d_sums);
    release(d_streams);
    free(norm);
    free(want);
    free(got);
    free(sums);
    free(streams);
}

RF_TEST(residual_reads_match_the_reference_bit_for_bit)
{
    require_gpu();
    check_read_norm(1000, 1, 1);
    check_read_norm(1000, 2, 11);
    check_read_norm(RF_NORM_MAX_N, 2, 21);
    float *f = upload(nullptr, 64 * sizeof(float));
    const struct rf_nemochonk_read read = {.weights = f, .norm = f, .y = f};
    expect_invalid(rf_nemochonk_hc_read_norm(f, RF_NORM_MAX_N + 1, 1, 1e-5f, &read, 1, nullptr));
    expect_invalid(rf_nemochonk_hc_read_norm(f, 8, 1, 1e-5f, &read, 0, nullptr));
    expect_invalid(
        rf_nemochonk_hc_read_norm(f, 8, 1, 1e-5f, &read, RF_NEMOCHONK_READS_MAX + 1, nullptr));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_hc_read_norm(f, 0, 1, 1e-5f, &read, 1, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_hc_read_norm(f, 8, 0, 1e-5f, &read, 1, nullptr)));
    release(f);
}

RF_TEST(residual_write_matches_the_reference_bit_for_bit)
{
    require_gpu();
    enum : size_t {
        N = 1000
    };
    float *streams = zalloc(3 * N * sizeof(float));
    float *update = zalloc(N * sizeof(float));
    float *got = zalloc(3 * N * sizeof(float));
    float *want = zalloc(3 * N * sizeof(float));
    float write[3];
    uint16_t mix[9];
    fill(streams, 3 * N, 1, 4.0f);
    fill(update, N, 2, 2.0f);
    fill(write, 3, 4, 1.5f);
    uint64_t seed = 5;
    for (size_t i = 0; i < 9; i++) {
        mix[i] = rf_float_to_half(random_float(&seed, 1.2f));
    }
    float *d_streams = upload(streams, 3 * N * sizeof(float));
    float *d_write = upload(write, sizeof write);
    uint16_t *d_mix = upload(mix, sizeof mix);
    float *d_update = upload(update, N * sizeof(float));

    /* the write: the mix added in double, then the update's product */
    for (size_t i = 0; i < N; i++) {
        for (size_t r = 0; r < 3; r++) {
            double sum = 0.0;
            for (size_t c = 0; c < 3; c++) {
                sum += (double)(rf_half_to_float(mix[3 * r + c]) * streams[3 * i + c]);
            }
            const float product = write[r] * update[i]; /* rounded: not fused into the add */
            want[3 * i + r] = (float)sum + product;
        }
    }
    if (RF_CHECK(
            RF_HIP_CHECK(rf_nemochonk_hc_write(d_streams, d_mix, d_write, d_update, N, nullptr))) &&
        download(got, d_streams, 3 * N * sizeof(float))) {
        size_t wrong = 0;
        for (size_t i = 0; i < 3 * N; i++) {
            wrong += !rf_test_same_float(got[i], want[i]);
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_hc_write(d_streams, d_mix, d_write, d_update, 0, nullptr)));
    release(d_update);
    release(d_mix);
    release(d_write);
    release(d_streams);
    free(want);
    free(got);
    free(update);
    free(streams);
}

/* --- GDP --------------------------------------------------------------------------------- */

RF_TEST(convolution_matches_the_reference_and_moves_its_history)
{
    require_gpu();
    enum : size_t {
        C = 1000
    };
    float *x = zalloc(C * sizeof(float));
    float *weight = zalloc(4 * C * sizeof(float));
    float *history = zalloc(3 * C * sizeof(float));
    float *got = zalloc(3 * C * sizeof(float));
    double *want = zalloc(C * sizeof(double));
    fill(x, C, 11, 2.0f);
    fill(weight, 4 * C, 12, 1.0f);
    fill(history, 3 * C, 13, 2.0f);
    for (size_t c = 0; c < C; c++) {
        const double w[4] = {(double)history[3 * c], (double)history[3 * c + 1],
                             (double)history[3 * c + 2], (double)x[c]};
        double sum = 0.0;
        for (size_t j = 0; j < 4; j++) {
            sum += (double)weight[4 * c + j] * w[j];
        }
        want[c] = silu(sum);
    }
    float *d_x = upload(x, C * sizeof(float));
    float *d_weight = upload(weight, 4 * C * sizeof(float));
    float *d_history = upload(history, 3 * C * sizeof(float));
    float *d_out = upload(nullptr, C * sizeof(float));
    if (RF_CHECK(RF_HIP_CHECK(
            rf_nemochonk_conv(d_x, d_weight, in_place(d_history), C, 1, d_out, nullptr))) &&
        download(got, d_out, C * sizeof(float))) {
        RF_CHECK(worst_error(got, want, C, 1e-3) < 1e-5);
    }
    if (download(got, d_history, 3 * C * sizeof(float))) {
        size_t wrong = 0;
        for (size_t c = 0; c < C; c++) {
            wrong += got[3 * c] != history[3 * c + 1] || got[3 * c + 1] != history[3 * c + 2] ||
                     got[3 * c + 2] != x[c];
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    release(d_out);
    release(d_history);
    release(d_weight);
    release(d_x);
    free(want);
    free(got);
    free(history);
    free(weight);
    free(x);
}

enum : size_t {
    D = RF_NEMOCHONK_DELTA_DIM,
    V = RF_NEMOCHONK_DELTA_VALUE,
    STEPS = RF_NEMOCHONK_DELTA_STEPS
};

/* x / ||x||, as ggml_rms_norm(eps / n) and the scale by 1 / sqrt(n) give it. */
static void l2_normalize(const float *x, double *y)
{
    double sum = 0.0;
    for (size_t i = 0; i < D; i++) {
        sum += (double)x[i] * (double)x[i];
    }
    const double n = D;
    const double scale = 1.0 / sqrt(sum / n + 1e-6 / n) / sqrt(n);
    for (size_t i = 0; i < D; i++) {
        y[i] = (double)x[i] * scale;
    }
}

/* One delta update of a head's state (D x V): each column j moves toward v[j] along k. */
static void delta_update(double *state, const double *k, const float *v, double beta)
{
    for (size_t j = 0; j < V; j++) {
        double sum = 0.0;
        for (size_t i = 0; i < D; i++) {
            sum += state[i * V + j] * k[i];
        }
        const double d = ((double)v[j] - sum) * beta;
        for (size_t i = 0; i < D; i++) {
            state[i * V + j] += k[i] * d;
        }
    }
}

/* One token of the delta rule for `heads` heads, in double: state (heads x D x V) in place. */
static void delta_reference(const float *mixed, const float *alpha, const float *beta,
                            const float *dt, const float *a, size_t heads, double *state,
                            double *out)
{
    const float *values = mixed + heads * D * (1 + STEPS);
    for (size_t h = 0; h < heads; h++) {
        double q[D];
        double k[D];
        double *head = state + h * D * V;
        const double gx = (double)alpha[h] + (double)dt[h];
        const double g = (gx > 20.0 ? gx : log1p(exp(gx))) * (double)a[h];
        for (size_t i = 0; i < D * V; i++) {
            head[i] *= exp(g); /* the decay, before the first step only */
        }
        for (size_t s = 0; s < STEPS; s++) {
            l2_normalize(mixed + heads * D * (1 + s) + h * D, k);
            delta_update(head, k, values + (s * heads + h) * V,
                         sigmoid((double)beta[s * heads + h]));
        }
        l2_normalize(mixed + h * D, q);
        for (size_t j = 0; j < V; j++) {
            double sum = 0.0;
            for (size_t i = 0; i < D; i++) {
                sum += head[i * V + j] * q[i];
            }
            out[h * V + j] = sum / sqrt((double)D);
        }
    }
}

/* Two tokens on 5 heads, the second from the state the first left. */
RF_TEST(delta_rule_matches_the_reference_over_two_tokens)
{
    require_gpu();
    enum : size_t {
        H = 5,
        MIXED = H * D * (1 + STEPS) + STEPS * H * V,
        STATE = H * D * V
    };
    float *mixed = zalloc(MIXED * sizeof(float));
    float *state = zalloc(STATE * sizeof(float));
    double *want_state = zalloc(STATE * sizeof(double));
    float *got_state = zalloc(STATE * sizeof(float));
    double want[H * V];
    float got[H * V];
    float alpha[H];
    float beta[STEPS * H];
    float dt[H];
    float a[H];
    fill(state, STATE, 21, 0.5f);
    for (size_t i = 0; i < STATE; i++) {
        want_state[i] = (double)state[i];
    }
    fill(dt, H, 22, 1.0f);
    fill(a, H, 23, 1.0f);
    for (size_t h = 0; h < H; h++) {
        a[h] = -fabsf(a[h]) - 0.1f; /* a decay */
    }
    float *d_mixed = upload(nullptr, MIXED * sizeof(float));
    float *d_alpha = upload(nullptr, sizeof alpha);
    float *d_beta = upload(nullptr, sizeof beta);
    float *d_dt = upload(dt, sizeof dt);
    float *d_a = upload(a, sizeof a);
    float *d_state = upload(state, STATE * sizeof(float));
    float *d_out = upload(nullptr, sizeof got);
    for (uint64_t token = 0; token < 2; token++) {
        fill(mixed, MIXED, 30 + token, 1.0f);
        fill(alpha, H, 40 + token, 3.0f);
        fill(beta, STEPS * H, 50 + token, 3.0f);
        if (token == 1) {
            alpha[0] = 25.0f; /* softplus past 20: x itself */
        }
        delta_reference(mixed, alpha, beta, dt, a, H, want_state, want);
        if (!RF_CHECK(RF_HIP_CHECK(
                hipMemcpy(d_mixed, mixed, MIXED * sizeof(float), hipMemcpyHostToDevice))) ||
            !RF_CHECK(
                RF_HIP_CHECK(hipMemcpy(d_alpha, alpha, sizeof alpha, hipMemcpyHostToDevice))) ||
            !RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_beta, beta, sizeof beta, hipMemcpyHostToDevice)))) {
            break;
        }
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(d_mixed, d_alpha, d_beta, 0, d_dt, d_a, H, 1,
                                                     in_place(d_state), d_out, nullptr))) &&
            download(got, d_out, sizeof got) &&
            download(got_state, d_state, STATE * sizeof(float))) {
            RF_CHECK(worst_error(got, want, H * V, 1e-2) < 1e-5);
            RF_CHECK(worst_error(got_state, want_state, STATE, 1e-2) < 1e-5);
        }
    }
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(d_mixed, d_alpha, d_beta, 0, d_dt, d_a, 0, 1,
                                             in_place(d_state), d_out, nullptr)));
    release(d_out);
    release(d_state);
    release(d_a);
    release(d_dt);
    release(d_beta);
    release(d_alpha);
    release(d_mixed);
    free(got_state);
    free(want_state);
    free(state);
    free(mixed);
}

RF_TEST(delta_prefill_wy_matches_exact_across_tiles_and_rings)
{
    require_gpu();
    enum : size_t {
        H = 6,
        GATE_TOK = H * (1 + STEPS),
        MIXED_TOK = H * D * (1 + STEPS) + STEPS * H * V,
        STATE = H * D * V,
        RING_SLOTS = 5,
        RING_FROM = 3
    };
    const uint32_t counts[] = {17, 45, 300};
    const uint32_t max_t = 300;
    float *mixed = zalloc((size_t)max_t * MIXED_TOK * sizeof(float));
    float *gates = zalloc((size_t)max_t * GATE_TOK * sizeof(float));
    float *dt = zalloc(H * sizeof(float));
    float *a = zalloc(H * sizeof(float));
    float *state0 = zalloc(STATE * sizeof(float));
    float *out_ref = zalloc((size_t)max_t * H * V * sizeof(float));
    float *out_wy = zalloc((size_t)max_t * H * V * sizeof(float));
    float *st_ref = zalloc(STATE * sizeof(float));
    float *st_wy = zalloc(STATE * sizeof(float));

    fill(mixed, (size_t)max_t * MIXED_TOK, 301, 1.0f);
    fill(gates, (size_t)max_t * GATE_TOK, 302, 2.0f);
    fill(dt, H, 303, 0.5f);
    fill(a, H, 304, 0.3f);
    for (size_t h = 0; h < H; h++) {
        dt[h] -= 1.5f;
        a[h] = -fabsf(a[h]) - 0.1f;
    }
    fill(state0, STATE, 305, 0.25f);

    float *d_mixed = upload(mixed, (size_t)max_t * MIXED_TOK * sizeof(float));
    float *d_gates = upload(gates, (size_t)max_t * GATE_TOK * sizeof(float));
    float *d_dt = upload(dt, H * sizeof(float));
    float *d_a = upload(a, H * sizeof(float));
    float *d_state_ref = upload(nullptr, RING_SLOTS * STATE * sizeof(float));
    float *d_state_wy = upload(nullptr, RING_SLOTS * STATE * sizeof(float));
    float *d_out_ref = upload(nullptr, (size_t)max_t * H * V * sizeof(float));
    float *d_out_wy = upload(nullptr, (size_t)max_t * H * V * sizeof(float));
    const size_t wy_bytes = rf_nemochonk_delta_wy_scratch_bytes(H);
    RF_CHECK(wy_bytes > 0);
    void *d_wy_scratch = upload(nullptr, wy_bytes);

    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t tok = counts[ci];
        const size_t end_slot = (RING_FROM + tok) % RING_SLOTS;
        RF_CHECK(RF_HIP_CHECK(hipMemset(d_state_ref, 0, RING_SLOTS * STATE * sizeof(float))));
        RF_CHECK(RF_HIP_CHECK(hipMemset(d_state_wy, 0, RING_SLOTS * STATE * sizeof(float))));
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_state_ref + RING_FROM * STATE, state0,
                                        STATE * sizeof(float), hipMemcpyHostToDevice)));
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_state_wy + RING_FROM * STATE, state0,
                                        STATE * sizeof(float), hipMemcpyHostToDevice)));
        const struct rf_ring ring_ref = {
            .base = d_state_ref, .stride = STATE, .slots = RING_SLOTS, .from = RING_FROM};
        const struct rf_ring ring_wy = {
            .base = d_state_wy, .stride = STATE, .slots = RING_SLOTS, .from = RING_FROM};

        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(d_mixed, d_gates, d_gates + H, GATE_TOK, d_dt,
                                                     d_a, H, tok, ring_ref, d_out_ref, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(
                rf_nemochonk_delta_prefill_wy(d_mixed, d_gates, d_gates + H, GATE_TOK, d_dt, d_a, H,
                                              tok, ring_wy, d_wy_scratch, d_out_wy, nullptr))) &&
            download(out_ref, d_out_ref, (size_t)tok * H * V * sizeof(float)) &&
            download(out_wy, d_out_wy, (size_t)tok * H * V * sizeof(float)) &&
            download(st_ref, d_state_ref + end_slot * STATE, STATE * sizeof(float)) &&
            download(st_wy, d_state_wy + end_slot * STATE, STATE * sizeof(float))) {
            double o_err2 = 0.0;
            double o_ref2 = 0.0;
            for (size_t i = 0; i < (size_t)tok * H * V; i++) {
                const double d = (double)out_wy[i] - (double)out_ref[i];
                o_err2 += d * d;
                o_ref2 += (double)out_ref[i] * (double)out_ref[i];
            }
            double s_err2 = 0.0;
            double s_ref2 = 0.0;
            for (size_t i = 0; i < STATE; i++) {
                const double d = (double)st_wy[i] - (double)st_ref[i];
                s_err2 += d * d;
                s_ref2 += (double)st_ref[i] * (double)st_ref[i];
            }
            const double o_rel = sqrt(o_err2 / (o_ref2 + 1e-12));
            const double s_rel = sqrt(s_err2 / (s_ref2 + 1e-12));
            RF_CHECK(o_rel < 2e-3);
            RF_CHECK(s_rel < 2e-3);
        }
    }

    const struct rf_ring ring_ok = {.base = d_state_wy, .stride = STATE, .slots = 1, .from = 0};
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_prefill_wy(d_mixed, d_gates, d_gates + H, GATE_TOK,
                                                        d_dt, d_a, 0, 17, ring_ok, d_wy_scratch,
                                                        d_out_wy, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_prefill_wy(d_mixed, d_gates, d_gates + H, GATE_TOK,
                                                        d_dt, d_a, H, 0, ring_ok, d_wy_scratch,
                                                        d_out_wy, nullptr)));
    expect_invalid(rf_nemochonk_delta_prefill_wy(d_mixed, d_gates, d_gates + H, GATE_TOK, d_dt, d_a,
                                                 H, 17, ring_ok, nullptr, d_out_wy, nullptr));
    expect_invalid(rf_nemochonk_delta_prefill_wy(d_mixed + 1, d_gates, d_gates + H, GATE_TOK, d_dt,
                                                 d_a, H, 17, ring_ok, d_wy_scratch, d_out_wy,
                                                 nullptr));

    release(d_wy_scratch);
    release(d_out_wy);
    release(d_out_ref);
    release(d_state_wy);
    release(d_state_ref);
    release(d_a);
    release(d_dt);
    release(d_gates);
    release(d_mixed);
    free(st_wy);
    free(st_ref);
    free(out_wy);
    free(out_ref);
    free(state0);
    free(a);
    free(dt);
    free(gates);
    free(mixed);
}

RF_TEST(gated_norm_matches_the_reference)
{
    require_gpu();
    const uint32_t dims[] = {64, 100, 1, 256};
    for (size_t t = 0; t < sizeof dims / sizeof dims[0]; t++) {
        const uint32_t heads = 7;
        const uint32_t dim = dims[t];
        const size_t n = (size_t)heads * dim;
        float *x = zalloc(n * sizeof(float));
        float *gate = zalloc(n * sizeof(float));
        float *weight = zalloc(n * sizeof(float));
        float *got = zalloc(n * sizeof(float));
        double *want = zalloc(n * sizeof(double));
        fill(x, n, 60 + t, 2.0f);
        fill(gate, n, 70 + t, 3.0f);
        fill(weight, n, 80 + t, 1.5f);
        const float eps = 1e-5f;
        for (size_t h = 0; h < heads; h++) {
            double sum = 0.0;
            for (size_t d = 0; d < dim; d++) {
                const double y = (double)x[h * dim + d] * silu((double)gate[h * dim + d]);
                want[h * dim + d] = y;
                sum += y * y;
            }
            const double scale = 1.0 / sqrt(sum / dim + (double)eps);
            for (size_t d = 0; d < dim; d++) {
                want[h * dim + d] *= scale * (double)weight[h * dim + d];
            }
        }
        float *d_x = upload(x, n * sizeof(float));
        float *d_gate = upload(gate, n * sizeof(float));
        float *d_weight = upload(weight, n * sizeof(float));
        if (RF_CHECK(RF_HIP_CHECK(
                rf_nemochonk_gate_norm(d_x, d_gate, d_weight, heads, dim, 1, eps, nullptr))) &&
            download(got, d_x, n * sizeof(float))) {
            if (!RF_CHECK(worst_error(got, want, n, 1e-2) < 1e-5)) {
                printf("    dim %u\n", dim);
            }
        }
        release(d_weight);
        release(d_gate);
        release(d_x);
        free(want);
        free(got);
        free(weight);
        free(gate);
        free(x);
    }
}

/* --- attention --------------------------------------------------------------------------- */

/* Attention with one KV head, in double, for one token that sees `positions`: scores is
 * scratch of `positions`. */
static void attention_reference(const float *q, const uint16_t *k, const uint16_t *v,
                                size_t positions, size_t heads, size_t dim, float scale,
                                double *scores, double *out)
{
    for (size_t h = 0; h < heads; h++) {
        double most = -(double)INFINITY;
        for (size_t p = 0; p < positions; p++) {
            double dot = 0.0;
            for (size_t d = 0; d < dim; d++) {
                dot += (double)q[h * dim + d] * (double)rf_half_to_float(k[p * dim + d]);
            }
            scores[p] = dot * (double)scale;
            most = scores[p] > most ? scores[p] : most;
        }
        double total = 0.0;
        for (size_t p = 0; p < positions; p++) {
            scores[p] = exp(scores[p] - most);
            total += scores[p];
        }
        for (size_t d = 0; d < dim; d++) {
            double acc = 0.0;
            for (size_t p = 0; p < positions; p++) {
                acc += scores[p] * (double)rf_half_to_float(v[p * dim + d]);
            }
            out[h * dim + d] = acc / total;
        }
    }
}

/* A KV cache of n positions of dim values, and q of heads x dim a token for `tokens` tokens. */
struct attention_case {
    uint32_t heads, dim, tokens, positions;
    float *q;
    uint16_t *k, *v;
    float *d_q, *d_out;
    uint16_t *d_k, *d_v;
    double *want, *scores;
    float *got;
};

static bool attention_case_open(struct attention_case *c, uint32_t heads, uint32_t dim,
                                uint32_t tokens, uint32_t positions, uint64_t seed)
{
    *c = (struct attention_case){
        .heads = heads, .dim = dim, .tokens = tokens, .positions = positions};
    const size_t values = (size_t)(positions + tokens) * dim;
    const size_t queries = (size_t)tokens * heads * dim;
    c->q = zalloc(queries * sizeof(float));
    c->k = zalloc(values * sizeof(uint16_t));
    c->v = zalloc(values * sizeof(uint16_t));
    c->want = zalloc(queries * sizeof(double));
    c->scores = zalloc((positions + tokens) * sizeof(double));
    c->got = zalloc(queries * sizeof(float));
    fill(c->q, queries, seed, 1.0f);
    for (size_t i = 0; i < values; i++) {
        c->k[i] = rf_float_to_half(random_float(&seed, 1.0f));
        c->v[i] = rf_float_to_half(random_float(&seed, 2.0f));
    }
    const float scale = 1.0f / sqrtf((float)dim);
    for (uint32_t t = 0; t < tokens; t++) {
        attention_reference(c->q + (size_t)t * heads * dim, c->k, c->v, positions + t, heads, dim,
                            scale, c->scores, c->want + (size_t)t * heads * dim);
    }
    c->d_q = upload(c->q, queries * sizeof(float));
    c->d_k = upload(c->k, values * sizeof(uint16_t));
    c->d_v = upload(c->v, values * sizeof(uint16_t));
    c->d_out = upload(nullptr, queries * sizeof(float));
    return c->d_q != nullptr && c->d_k != nullptr && c->d_v != nullptr && c->d_out != nullptr;
}

static void attention_case_close(struct attention_case *c)
{
    release(c->d_out);
    release(c->d_v);
    release(c->d_k);
    release(c->d_q);
    free(c->got);
    free(c->scores);
    free(c->want);
    free(c->v);
    free(c->k);
    free(c->q);
}

/* Head counts and widths the model does not have; one tile, several, and more tiles than a
 * token's runs (8192 positions is 128 tiles); a pass of 3 tokens, each token the bits it gets
 * alone. */
RF_TEST(attention_matches_the_reference)
{
    require_gpu();
    /* errors relative to the output, or to floor where it is smaller: values reach 2, so an f32
     * sum is good to ~1e-7, and the model's shape's 16 heads x 3 tokens have an output of
     * -0.008 that 1e-2 would hold to 1.1e-5 (two of the terms' units in the last place) */
    const struct {
        uint32_t heads, dim;
        double floor;
    } shapes[] = {{3, 200, 1e-2}, {16, 256, 1e-1}};
    const uint32_t counts[] = {1, 37, 300, 9001};
    for (size_t sh = 0; sh < sizeof shapes / sizeof shapes[0]; sh++) {
        const uint32_t heads = shapes[sh].heads;
        const uint32_t dim = shapes[sh].dim;
        const float scale = 1.0f / sqrtf((float)dim);
        enum : uint32_t {
            TOKENS = 3
        };
        float *d_scratch =
            upload(nullptr, rf_nemochonk_attention_scratch(heads, dim, TOKENS) * sizeof(float));
        for (size_t c = 0; c < sizeof counts / sizeof counts[0]; c++) {
            struct attention_case a;
            if (!RF_CHECK(attention_case_open(&a, heads, dim, TOKENS, counts[c], 90 + c))) {
                attention_case_close(&a);
                continue;
            }
            const size_t row = (size_t)heads * dim;
            float *alone = zalloc(row * sizeof(float));
            if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(a.d_q, a.d_k, a.d_v, counts[c], heads,
                                                             dim, TOKENS, scale, d_scratch, a.d_out,
                                                             nullptr))) &&
                download(a.got, a.d_out, row * TOKENS * sizeof(float))) {
                if (!RF_CHECK(worst_error(a.got, a.want, row * TOKENS, shapes[sh].floor) < 1e-5)) {
                    printf("    %u heads of %u, %u positions\n", heads, dim, counts[c]);
                }
            }
            for (uint32_t t = 0; t < TOKENS; t++) {
                if (RF_CHECK(RF_HIP_CHECK(
                        rf_nemochonk_attention(a.d_q + t * row, a.d_k, a.d_v, counts[c] + t, heads,
                                               dim, 1, scale, d_scratch, a.d_out, nullptr))) &&
                    download(alone, a.d_out, row * sizeof(float))) {
                    RF_CHECK(memcmp(alone, a.got + t * row, row * sizeof(float)) == 0);
                }
            }
            free(alone);
            attention_case_close(&a);
        }
        release(d_scratch);
    }
}

/* The prefill kernel on the matrix instructions: tokens short of its tiles of 16, a cache
 * before the pass or none, against the reference (f16 q and weights: ~1e-3). */
RF_TEST(attention_prefill_matches_the_reference)
{
    require_gpu();
    const struct {
        uint32_t heads, tokens, positions;
    } cases[] = {{4, 1, 1}, {8, 37, 1}, {4, 50, 300}, {16, 70, 1000}};
    const uint32_t dim = RF_NEMOCHONK_ATTENTION_PREFILL_DIM;
    const float scale = 1.0f / sqrtf((float)dim);
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        struct attention_case a;
        if (RF_CHECK(attention_case_open(&a, cases[c].heads, dim, cases[c].tokens,
                                         cases[c].positions, 190 + c)) &&
            RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill(a.d_q, a.d_k, a.d_v, a.positions,
                                                                 a.heads, dim, a.tokens, scale,
                                                                 a.d_out, nullptr))) &&
            download(a.got, a.d_out, (size_t)a.tokens * a.heads * dim * sizeof(float))) {
            const double worst = worst_error(a.got, a.want, (size_t)a.tokens * a.heads * dim, 1e-1);
            if (!RF_CHECK(worst < 5e-3)) {
                printf("    %u heads, %u tokens after %u: %.3g\n", a.heads, a.tokens, a.positions,
                       worst);
            }
        }
        attention_case_close(&a);
    }
}

/* --- the router -------------------------------------------------------------------------- */

/* The `used` largest selection values, largest first, the lower index first among equals. */
static void top_k(const float *selection, uint32_t experts, uint32_t used, int32_t *ids)
{
    bool taken[RF_NEMOCHONK_ROUTE_EXPERTS_MAX] = {0};
    for (uint32_t i = 0; i < used && i < experts; i++) {
        uint32_t best = experts;
        for (uint32_t e = 0; e < experts; e++) {
            if (!taken[e] && (best == experts || selection[e] > selection[best])) {
                best = e;
            }
        }
        taken[best] = true;
        ids[i] = (int32_t)best;
    }
}

static void check_route(uint32_t experts, uint32_t used, bool bias_on_logits, uint64_t seed)
{
    float *logits = zalloc(experts * sizeof(float));
    float *bias = zalloc(experts * sizeof(float));
    float *probs = zalloc(experts * sizeof(float));
    float *selection = zalloc(experts * sizeof(float));
    fill(logits, experts, seed, 4.0f);
    fill(bias, experts, seed + 1, 0.1f); /* small: the ties below stay on top */
    /* ties: equal values at both ends of the range, so the lower index must come first */
    logits[experts - 1] = logits[0] = 9.0f;
    bias[experts - 1] = bias[0] = 0.25f;
    logits[experts / 2] = logits[1] = 8.0f;
    bias[experts / 2] = bias[1] = 0.25f;
    for (uint32_t e = 0; e < experts; e++) {
        probs[e] = 1.0f / (1.0f + expf(-logits[e]));
    }
    float *d_logits = upload(logits, experts * sizeof(float));
    float *d_bias = upload(bias, experts * sizeof(float));
    float *d_probs = upload(nullptr, experts * sizeof(float));
    int32_t *d_ids = upload(nullptr, used * sizeof(int32_t));
    float *got = zalloc(experts * sizeof(float));
    int32_t ids[RF_NEMOCHONK_ROUTE_USED_MAX];
    if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(d_logits, d_bias, experts, used, bias_on_logits, 1,
                                                 1.0f, d_probs, d_ids, nullptr, nullptr))) &&
        download(got, d_probs, experts * sizeof(float)) &&
        download(ids, d_ids, used * sizeof(int32_t))) {
        /* the selection from the GPU's probabilities: the order must follow them exactly */
        for (uint32_t e = 0; e < experts; e++) {
            RF_CHECK(fabsf(got[e] - probs[e]) <= 1e-6f);
            selection[e] = (bias_on_logits ? logits[e] : got[e]) + bias[e];
        }
        int32_t want[RF_NEMOCHONK_ROUTE_USED_MAX];
        top_k(selection, experts, used, want);
        RF_CHECK_MEM_EQ(ids, want, used * sizeof(int32_t));
        RF_CHECK(ids[0] == 0 && ids[1] == (int32_t)experts - 1); /* the tie, lower first */
    }
    release(d_ids);
    release(d_probs);
    release(d_bias);
    release(d_logits);
    free(got);
    free(selection);
    free(probs);
    free(bias);
    free(logits);
}

RF_TEST(router_picks_the_largest_lower_index_first)
{
    require_gpu();
    check_route(300, 7, false, 100);
    check_route(300, 7, true, 110);
    check_route(RF_NEMOCHONK_ROUTE_EXPERTS_MAX, RF_NEMOCHONK_ROUTE_USED_MAX, false, 120);
    check_route(512, 10, false, 130);
}

RF_TEST(router_weights_are_normalized_and_scaled)
{
    require_gpu();
    enum : size_t {
        EXPERTS = 40,
        USED = 9
    };
    float logits[EXPERTS];
    float bias[EXPERTS];
    fill(logits, EXPERTS, 140, 4.0f);
    fill(bias, EXPERTS, 141, 0.5f);
    const float scale = 3.16f;
    float *d_logits = upload(logits, sizeof logits);
    float *d_bias = upload(bias, sizeof bias);
    float *d_probs = upload(nullptr, sizeof logits);
    int32_t *d_ids = upload(nullptr, USED * sizeof(int32_t));
    float *d_weights = upload(nullptr, USED * sizeof(float));
    float probs[EXPERTS];
    int32_t ids[USED];
    float got[USED];
    for (int tiny = 0; tiny < 2; tiny++) {
        if (tiny) { /* a sum under 2^-14 is clamped to it */
            for (size_t e = 0; e < EXPERTS; e++) {
                logits[e] = -20.0f;
            }
            RF_CHECK(
                RF_HIP_CHECK(hipMemcpy(d_logits, logits, sizeof logits, hipMemcpyHostToDevice)));
        }
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(d_logits, d_bias, EXPERTS, USED, false, 1,
                                                     scale, d_probs, d_ids, d_weights, nullptr))) &&
            download(probs, d_probs, sizeof probs) && download(ids, d_ids, sizeof ids) &&
            download(got, d_weights, sizeof got)) {
            double sum = 0.0;
            for (size_t i = 0; i < USED; i++) {
                sum += (double)probs[ids[i]];
            }
            const float total = fmaxf((float)sum, 6.103515625e-5f);
            for (size_t i = 0; i < USED; i++) {
                RF_CHECK(rf_test_same_float(got[i], probs[ids[i]] / total * scale));
            }
        }
    }
    release(d_weights);
    release(d_ids);
    release(d_probs);
    release(d_bias);
    release(d_logits);
}

/* --- the FFN activation ------------------------------------------------------------------ */

RF_TEST(clamped_relu_squared_matches_the_reference)
{
    require_gpu();
    enum : size_t {
        N = 1001
    };
    float x[N];
    float got[N];
    double want[N];
    fill(x, N, 150, 60.0f);
    x[0] = 0.0f;
    x[1] = -0.0f;
    x[2] = 1e-30f;
    const double limit = 16.0;
    for (size_t i = 0; i < N; i++) {
        const double y = tanh((double)x[i] / limit) * limit;
        want[i] = y > 0.0 ? y * y : 0.0;
    }
    float *d_x = upload(x, sizeof x);
    if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_relu2(d_x, N, (float)limit, nullptr))) &&
        download(got, d_x, sizeof got)) {
        RF_CHECK(worst_error(got, want, N, 1e-6) < 1e-5);
        RF_CHECK(got[0] == 0.0f && got[1] == 0.0f);
    }
    release(d_x);
}

/* --- limits ------------------------------------------------------------------------------ */

RF_TEST(bad_arguments_are_rejected)
{
    require_gpu();
    float *f = upload(nullptr, 4096 * sizeof(float));
    uint16_t *h = upload(nullptr, 4096 * sizeof(uint16_t));
    int32_t *ids = upload(nullptr, 64 * sizeof(int32_t));
    expect_invalid(rf_nemochonk_gate_norm(f, f, f, 1, 0, 1, 1e-5f, nullptr));
    expect_invalid(
        rf_nemochonk_gate_norm(f, f, f, 1, RF_NEMOCHONK_GATE_DIM_MAX + 1, 1, 1e-5f, nullptr));
    expect_invalid(rf_nemochonk_attention(f, h, h, 1, 1, RF_NEMOCHONK_ATTENTION_DIM_MAX + 1, 1,
                                          1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention(f, h, h, 1, 1, 0, 1, 1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention(f, h, h, 0, 1, 8, 1, 1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention(f, h, h, 1, 1, 12, 1, 1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention(f, h, h, 1, RF_NEMOCHONK_ATTENTION_HEADS_MAX + 1, 8, 1,
                                          1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention(f + 1, h, h, 1, 1, 8, 1, 1.0f, f, f, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill(f, h, h, 0, 4, 256, 1, 1.0f, f, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill(f, h, h, 1, 4, 128, 1, 1.0f, f, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill(f, h, h, 1, 6, 256, 1, 1.0f, f, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill(f, h + 1, h, 1, 4, 256, 1, 1.0f, f, nullptr));
    expect_invalid(rf_nemochonk_route(f, f, RF_NEMOCHONK_ROUTE_EXPERTS_MAX + 1, 1, false, 1, 1.0f,
                                      f, ids, f, nullptr));
    expect_invalid(rf_nemochonk_route(f, f, 64, RF_NEMOCHONK_ROUTE_USED_MAX + 1, false, 1, 1.0f, f,
                                      ids, f, nullptr));
    expect_invalid(rf_nemochonk_route(f, f, 4, 5, false, 1, 1.0f, f, ids, f, nullptr));
    /* nothing to do is no error */
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(f, h, h, 1, 0, 8, 1, 1.0f, f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(f, h, h, 1, 1, 8, 0, 1.0f, f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill(f, h, h, 1, 4, 256, 0, 1.0f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(f, f, 0, 0, false, 1, 1.0f, f, ids, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(f, f, 4, 1, false, 0, 1.0f, f, ids, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_gate_norm(f, f, f, 0, 8, 1, 1e-5f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_gate_norm(f, f, f, 1, 8, 0, 1e-5f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(f, f, in_place(f), 0, 1, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(f, f, in_place(f), 8, 0, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(f, f, f, 0, f, f, 1, 0, in_place(f), f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_relu2(f, 0, 16.0f, nullptr)));
    release(ids);
    release(h);
    release(f);
}

/* --- a pass of tokens -------------------------------------------------------------------- */

enum : size_t {
    PASS = 3 /* tokens */
};

/* Whether two device buffers hold the same bytes. */
static bool same_bytes(const void *a, const void *b, size_t bytes)
{
    void *ha = zalloc(bytes);
    void *hb = zalloc(bytes);
    const bool same =
        download(ha, a, bytes) && download(hb, b, bytes) && memcmp(ha, hb, bytes) == 0;
    free(hb);
    free(ha);
    return same;
}

/* Random floats on the device. */
static float *random_device(size_t n, uint64_t seed, float scale)
{
    float *x = zalloc(n * sizeof(float));
    fill(x, n, seed, scale);
    float *d = upload(x, n * sizeof(float));
    free(x);
    return d;
}

/* A ring of `slots` states of `floats` each, slot `from` holding a copy of `state` (on the
 * device): the others zeros. */
static float *ring_with(const float *state, size_t floats, uint32_t slots, uint32_t from)
{
    float *base = upload(nullptr, slots * floats * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        hipMemcpy(base + from * floats, state, floats * sizeof(float), hipMemcpyDeviceToDevice)));
    return base;
}

static struct rf_ring ring_of(float *base, size_t floats, uint32_t slots, uint32_t from)
{
    return (struct rf_ring){.base = base, .stride = floats, .slots = slots, .from = from};
}

/* After a pass of PASS tokens on the ring from slot `from`: token t's state in slot from + 1 + t
 * (state_after[t], each `floats`) when the ring has more slots than the pass has tokens, else
 * only the last; the other slots as they were (from's copy of first, zeros). */
static void check_ring(const float *ring, uint32_t slots, uint32_t from, const float *first,
                       float *const *state_after, size_t floats)
{
    const size_t bytes = floats * sizeof(float);
    float *zeros = upload(nullptr, bytes);
    for (uint32_t k = 0; k < slots; k++) {
        const float *want = k == from ? first : zeros;
        for (uint32_t t = 0; t < PASS; t++) {
            if ((from + 1 + t) % slots == k && (t + 1 == PASS || PASS < slots)) {
                want = state_after[t];
            }
        }
        RF_CHECK(same_bytes(ring + k * floats, want, bytes));
    }
    release(zeros);
}

static void pass_conv(void)
{
    const size_t c = 1000;
    const size_t floats = 3 * c;
    float *x = random_device(PASS * c, 200, 2.0f);
    float *weight = random_device(4 * c, 201, 1.0f);
    float *first = random_device(floats, 202, 2.0f);
    float *history[2] = {random_device(floats, 202, 2.0f), random_device(floats, 202, 2.0f)};
    float *out[3] = {upload(nullptr, PASS * c * sizeof(float)),
                     upload(nullptr, PASS * c * sizeof(float)),
                     upload(nullptr, PASS * c * sizeof(float))};
    float *after[PASS];
    RF_CHECK(
        RF_HIP_CHECK(rf_nemochonk_conv(x, weight, in_place(history[0]), c, PASS, out[0], nullptr)));
    for (size_t t = 0; t < PASS; t++) {
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(x + t * c, weight, in_place(history[1]), c, 1,
                                                out[1] + t * c, nullptr)));
        after[t] = upload(nullptr, floats * sizeof(float));
        RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(after[t], history[1], floats * sizeof(float), hipMemcpyDeviceToDevice)));
    }
    RF_CHECK(same_bytes(out[0], out[1], PASS * c * sizeof(float)));
    RF_CHECK(same_bytes(history[0], history[1], floats * sizeof(float)));
    /* on a ring, from a slot that wraps: a slot per token, then fewer slots than tokens */
    const uint32_t rings[][2] = {{PASS + 1, PASS - 1}, {2, 1}}; /* slots, from */
    for (size_t r = 0; r < sizeof rings / sizeof rings[0]; r++) {
        float *ring = ring_with(first, floats, rings[r][0], rings[r][1]);
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(
            x, weight, ring_of(ring, floats, rings[r][0], rings[r][1]), c, PASS, out[2], nullptr)));
        RF_CHECK(same_bytes(out[0], out[2], PASS * c * sizeof(float)));
        check_ring(ring, rings[r][0], rings[r][1], first, after, floats);
        release(ring);
    }
    for (size_t t = 0; t < PASS; t++) {
        release(after[t]);
    }
    for (size_t i = 0; i < 3; i++) {
        release(out[i]);
    }
    release(history[0]);
    release(history[1]);
    release(first);
    release(weight);
    release(x);
}

static void pass_delta(void)
{
    const size_t heads = 5;
    const size_t mixed_token = heads * D * (1 + STEPS) + STEPS * heads * V;
    const size_t gate_token = heads + STEPS * heads; /* alpha, then beta */
    const size_t out_token = heads * V;
    const size_t floats = heads * D * V;
    float *mixed = random_device(PASS * mixed_token, 210, 1.0f);
    float *gates = random_device(PASS * gate_token, 211, 3.0f);
    float *dt = random_device(heads, 212, 1.0f);
    float *a = random_device(heads, 213, 0.5f);
    float *first = random_device(floats, 214, 0.5f);
    float *state[2] = {random_device(floats, 214, 0.5f), random_device(floats, 214, 0.5f)};
    float *out[3] = {upload(nullptr, PASS * out_token * sizeof(float)),
                     upload(nullptr, PASS * out_token * sizeof(float)),
                     upload(nullptr, PASS * out_token * sizeof(float))};
    float *after[PASS];
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(mixed, gates, gates + heads, gate_token, dt, a,
                                             (uint32_t)heads, PASS, in_place(state[0]), out[0],
                                             nullptr)));
    for (size_t t = 0; t < PASS; t++) {
        const float *g = gates + t * gate_token;
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(mixed + t * mixed_token, g, g + heads, gate_token,
                                                 dt, a, (uint32_t)heads, 1, in_place(state[1]),
                                                 out[1] + t * out_token, nullptr)));
        after[t] = upload(nullptr, floats * sizeof(float));
        RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(after[t], state[1], floats * sizeof(float), hipMemcpyDeviceToDevice)));
    }
    RF_CHECK(same_bytes(out[0], out[1], PASS * out_token * sizeof(float)));
    RF_CHECK(same_bytes(state[0], state[1], floats * sizeof(float)));
    const uint32_t rings[][2] = {{PASS + 1, PASS - 1}, {2, 1}}; /* slots, from */
    for (size_t r = 0; r < sizeof rings / sizeof rings[0]; r++) {
        float *ring = ring_with(first, floats, rings[r][0], rings[r][1]);
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(
            mixed, gates, gates + heads, gate_token, dt, a, (uint32_t)heads, PASS,
            ring_of(ring, floats, rings[r][0], rings[r][1]), out[2], nullptr)));
        RF_CHECK(same_bytes(out[0], out[2], PASS * out_token * sizeof(float)));
        check_ring(ring, rings[r][0], rings[r][1], first, after, floats);
        release(ring);
    }
    for (size_t t = 0; t < PASS; t++) {
        release(after[t]);
    }
    for (size_t i = 0; i < 3; i++) {
        release(out[i]);
    }
    release(state[0]);
    release(state[1]);
    release(first);
    release(a);
    release(dt);
    release(gates);
    release(mixed);
}

static void pass_gate_norm(void)
{
    const size_t heads = 7;
    const size_t dim = 100;
    const size_t token = heads * dim;
    float *x[2] = {random_device(PASS * token, 220, 2.0f), random_device(PASS * token, 220, 2.0f)};
    float *gate = random_device(PASS * token, 221, 3.0f);
    float *weight = random_device(token, 222, 1.5f);
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_gate_norm(x[0], gate, weight, (uint32_t)heads, (uint32_t)dim,
                                                 PASS, 1e-5f, nullptr)));
    for (size_t t = 0; t < PASS; t++) {
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_gate_norm(x[1] + t * token, gate + t * token, weight,
                                                     (uint32_t)heads, (uint32_t)dim, 1, 1e-5f,
                                                     nullptr)));
    }
    RF_CHECK(same_bytes(x[0], x[1], PASS * token * sizeof(float)));
    release(weight);
    release(gate);
    release(x[1]);
    release(x[0]);
}

static void pass_attention(void)
{
    const size_t heads = 3;
    const size_t dim = 200;
    const uint32_t seen = 30; /* the pass's first token's positions */
    const size_t positions = seen + PASS - 1;
    const size_t token = heads * dim;
    uint16_t *kv = zalloc(2 * positions * dim * sizeof(uint16_t));
    uint64_t seed = 230;
    for (size_t i = 0; i < 2 * positions * dim; i++) {
        kv[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    uint16_t *k = upload(kv, 2 * positions * dim * sizeof(uint16_t));
    const uint16_t *v = k + positions * dim;
    float *q = random_device(PASS * token, 231, 1.0f);
    float *scores = upload(nullptr, heads * PASS * positions * sizeof(float));
    float *out[2] = {upload(nullptr, PASS * token * sizeof(float)),
                     upload(nullptr, PASS * token * sizeof(float))};
    const float scale = 1.0f / sqrtf((float)dim);
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(q, k, v, seen, (uint32_t)heads, (uint32_t)dim,
                                                 PASS, scale, scores, out[0], nullptr)));
    for (uint32_t t = 0; t < PASS; t++) {
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(q + t * token, k, v, seen + t, (uint32_t)heads,
                                                     (uint32_t)dim, 1, scale, scores,
                                                     out[1] + t * token, nullptr)));
    }
    RF_CHECK(same_bytes(out[0], out[1], PASS * token * sizeof(float)));
    release(out[1]);
    release(out[0]);
    release(scores);
    release(q);
    release(k);
    free(kv);
}

static void pass_route(void)
{
    const uint32_t experts = 300;
    const uint32_t used = 7;
    float *logits = random_device(PASS * experts, 240, 4.0f);
    float *bias = random_device(experts, 241, 0.5f);
    float *probs[2] = {upload(nullptr, PASS * experts * sizeof(float)),
                       upload(nullptr, PASS * experts * sizeof(float))};
    int32_t *ids[2] = {upload(nullptr, PASS * used * sizeof(int32_t)),
                       upload(nullptr, PASS * used * sizeof(int32_t))};
    float *weights[2] = {upload(nullptr, PASS * used * sizeof(float)),
                         upload(nullptr, PASS * used * sizeof(float))};
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(logits, bias, experts, used, false, PASS, 3.16f,
                                             probs[0], ids[0], weights[0], nullptr)));
    for (size_t t = 0; t < PASS; t++) {
        float *p = probs[1] + t * experts;
        int32_t *i = ids[1] + t * used;
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(logits + t * experts, bias, experts, used, false,
                                                 1, 3.16f, p, i, weights[1] + t * used, nullptr)));
    }
    RF_CHECK(same_bytes(probs[0], probs[1], PASS * experts * sizeof(float)));
    RF_CHECK(same_bytes(ids[0], ids[1], PASS * used * sizeof(int32_t)));
    RF_CHECK(same_bytes(weights[0], weights[1], PASS * used * sizeof(float)));
    for (size_t i = 0; i < 2; i++) {
        release(weights[i]);
        release(ids[i]);
        release(probs[i]);
    }
    release(bias);
    release(logits);
}

/* A pass of tokens gives each the bits it gets in a pass of its own, the recurrent states
 * (convolution, delta rule) carried from token to token. */
RF_TEST(a_pass_gives_each_token_the_bits_it_gets_alone)
{
    require_gpu();
    pass_conv();
    pass_delta();
    pass_gate_norm();
    pass_attention();
    pass_route();
}

/* Multi-chunk prefill (> 64 tokens) for conv and delta matches token-by-token bit-for-bit,
 * both in-place (slots = 1) and on a ring (slots = 9, wrapping across the pass). */
RF_TEST(conv_and_delta_prefill_chunks_match_single_tokens)
{
    require_gpu();
    enum : uint32_t {
        LONG = 150,
        C = 512,
        H = 3
    };
    const size_t h_floats = (size_t)3 * C;
    float *cx = random_device((size_t)LONG * C, 300, 2.0f);
    float *cw = random_device((size_t)4 * C, 301, 1.0f);
    float *ch0 = random_device(h_floats, 302, 2.0f);
    float *ch1 = random_device(h_floats, 302, 2.0f);
    float *cout0 = upload(nullptr, (size_t)LONG * C * sizeof(float));
    float *cout1 = upload(nullptr, (size_t)LONG * C * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(cx, cw, in_place(ch0), C, LONG, cout0, nullptr)));
    for (uint32_t t = 0; t < LONG; t++) {
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(cx + (size_t)t * C, cw, in_place(ch1), C, 1,
                                                cout1 + (size_t)t * C, nullptr)));
    }
    RF_CHECK(same_bytes(cout0, cout1, (size_t)LONG * C * sizeof(float)));
    RF_CHECK(same_bytes(ch0, ch1, h_floats * sizeof(float)));
    /* ring of 9 slots starting at slot 5: final state lands in (5 + 150) % 9 = 2 */
    float *cinit = random_device(h_floats, 302, 2.0f);
    float *cring = ring_with(cinit, h_floats, 9, 5);
    RF_CHECK(RF_HIP_CHECK(
        rf_nemochonk_conv(cx, cw, ring_of(cring, h_floats, 9, 5), C, LONG, cout0, nullptr)));
    RF_CHECK(same_bytes(cout0, cout1, (size_t)LONG * C * sizeof(float)));
    RF_CHECK(
        same_bytes(cring + (size_t)((5 + LONG) % 9) * h_floats, ch1, h_floats * sizeof(float)));
    release(cinit);
    release(cring);
    release(cout1);
    release(cout0);
    release(ch1);
    release(ch0);
    release(cw);
    release(cx);

    const size_t mixed_tok = H * D * (1 + STEPS) + STEPS * H * V;
    const size_t gate_tok = H + STEPS * H;
    const size_t out_tok = H * V;
    const size_t s_floats = H * D * V;
    float *dm = random_device((size_t)LONG * mixed_tok, 310, 0.5f);
    float *dg = random_device((size_t)LONG * gate_tok, 311, 1.5f);
    float *ddt = random_device(H, 312, 0.5f);
    float *da = random_device(H, 313, 0.2f);
    float *ds0 = random_device(s_floats, 314, 0.5f);
    float *ds1 = random_device(s_floats, 314, 0.5f);
    float *dout0 = upload(nullptr, (size_t)LONG * out_tok * sizeof(float));
    float *dout1 = upload(nullptr, (size_t)LONG * out_tok * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(dm, dg, dg + H, gate_tok, ddt, da, H, LONG,
                                             in_place(ds0), dout0, nullptr)));
    for (uint32_t t = 0; t < LONG; t++) {
        const float *g = dg + (size_t)t * gate_tok;
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(dm + (size_t)t * mixed_tok, g, g + H, gate_tok,
                                                 ddt, da, H, 1, in_place(ds1),
                                                 dout1 + (size_t)t * out_tok, nullptr)));
    }
    RF_CHECK(same_bytes(dout0, dout1, (size_t)LONG * out_tok * sizeof(float)));
    RF_CHECK(same_bytes(ds0, ds1, s_floats * sizeof(float)));
    release(dout1);
    release(dout0);
    release(ds1);
    release(ds0);
    release(da);
    release(ddt);
    release(dg);
    release(dm);
}

static void reference_indexer_score(const float *q, const uint16_t *keys, const float *weights,
                                    uint32_t positions, uint32_t heads, uint32_t dim,
                                    uint32_t tokens, float scale, size_t stride, double *out)
{
    for (uint32_t t = 0; t < tokens; t++) {
        const uint32_t n_vis = positions + t;
        for (size_t p = 0; p < stride; p++) {
            if (p >= n_vis) {
                out[t * stride + p] = -(double)INFINITY;
                continue;
            }
            double score = 0.0;
            for (uint32_t h = 0; h < heads; h++) {
                double dot = 0.0;
                const float *qh = q + ((size_t)t * heads + h) * dim;
                const uint16_t *kp = keys + p * dim;
                for (uint32_t d = 0; d < dim; d++) {
                    dot += (double)qh[d] * (double)rf_half_to_float(kp[d]);
                }
                if (dot > 0.0) {
                    score += dot * ((double)weights[t * heads + h] * (double)scale);
                }
            }
            out[t * stride + p] = score;
        }
    }
}

static void reference_sparse_attention(const float *q, const uint16_t *k, const uint16_t *v,
                                       const uint32_t *vis, uint32_t count, uint32_t heads,
                                       uint32_t dim, float scale, double *out)
{
    if (count == 0) {
        return;
    }
    double *scores = calloc(count, sizeof *scores);
    if (scores == nullptr) {
        abort();
    }
    for (uint32_t h = 0; h < heads; h++) {
        double most = -(double)INFINITY;
        for (uint32_t i = 0; i < count; i++) {
            const uint32_t p = vis[i];
            double dot = 0.0;
            for (uint32_t d = 0; d < dim; d++) {
                dot += (double)q[(size_t)h * dim + d] *
                       (double)rf_half_to_float(k[(size_t)p * dim + d]);
            }
            scores[i] = dot * (double)scale;
            most = scores[i] > most ? scores[i] : most;
        }
        double total = 0.0;
        for (uint32_t i = 0; i < count; i++) {
            scores[i] = exp(scores[i] - most);
            total += scores[i];
        }
        for (uint32_t d = 0; d < dim; d++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < count; i++) {
                const uint32_t p = vis[i];
                acc += scores[i] * (double)rf_half_to_float(v[(size_t)p * dim + d]);
            }
            out[(size_t)h * dim + d] = acc / total;
        }
    }
    free(scores);
}

static void check_indexer_selection(const float *sc, const uint32_t *row, uint32_t n_vis,
                                    uint32_t selected)
{
    bool *picked = zalloc(n_vis * sizeof(bool));
    float min_picked = INFINITY;
    uint32_t max_idx_at_min = 0;
    for (uint32_t i = 0; i < selected; i++) {
        const uint32_t pos = row[i];
        RF_CHECK(pos < n_vis);
        if (pos >= n_vis) {
            continue;
        }
        if (i > 0) {
            RF_CHECK(pos > row[i - 1]); /* strictly ascending */
        }
        picked[pos] = true;
        if (sc[pos] < min_picked || (sc[pos] == min_picked && pos > max_idx_at_min)) {
            min_picked = sc[pos];
            max_idx_at_min = pos;
        }
    }
    for (uint32_t p = 0; p < n_vis; p++) {
        if (!picked[p]) {
            RF_CHECK(sc[p] < min_picked || (sc[p] == min_picked && p > max_idx_at_min));
        }
    }
    free(picked);
}

/* DSA indexer score (with signed weights), radix select (with negative values, ties and
 * n_kv <= top_k), and sparse MQA attention against CPU double references and batch invariance. */
RF_TEST(dsa_indexer_and_sparse_attention_match_reference)
{
    require_gpu();
    enum : uint32_t {
        IDX_HEADS = 4,
        IDX_DIM = 128,
        HEADS = 16,
        DIM = 256,
        TOKENS = 5,
        POSITIONS = 2500,
        TOP_K = 192,
    };
    const size_t n_keys = POSITIONS + TOKENS - 1;
    const size_t stride = n_keys + 7; /* test non-exact stride + -INF tail */
    uint64_t seed = 9001;
    float *q_idx = zalloc((size_t)TOKENS * IDX_HEADS * IDX_DIM * sizeof(float));
    float *w_idx = zalloc((size_t)TOKENS * IDX_HEADS * sizeof(float));
    uint16_t *k_idx = zalloc(n_keys * IDX_DIM * sizeof(uint16_t));
    double *want_sc = zalloc((size_t)TOKENS * stride * sizeof(double));
    float *got_sc = zalloc((size_t)TOKENS * stride * sizeof(float));
    fill(q_idx, (size_t)TOKENS * IDX_HEADS * IDX_DIM, seed + 1, 1.0f);
    fill(w_idx, (size_t)TOKENS * IDX_HEADS, seed + 2, 2.0f); /* both positive and negative */
    for (size_t i = 0; i < n_keys * IDX_DIM; i++) {
        k_idx[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    const float idx_scale = 1.0f / sqrtf((float)(IDX_HEADS * IDX_DIM));
    reference_indexer_score(q_idx, k_idx, w_idx, POSITIONS, IDX_HEADS, IDX_DIM, TOKENS, idx_scale,
                            stride, want_sc);

    float *d_qi = upload(q_idx, (size_t)TOKENS * IDX_HEADS * IDX_DIM * sizeof(float));
    float *d_wi = upload(w_idx, (size_t)TOKENS * IDX_HEADS * sizeof(float));
    uint16_t *d_ki = upload(k_idx, n_keys * IDX_DIM * sizeof(uint16_t));
    float *d_sc = upload(nullptr, (size_t)TOKENS * stride * sizeof(float));
    uint32_t *d_vis = upload(nullptr, (size_t)TOKENS * TOP_K * sizeof(uint32_t));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_score(d_qi, d_ki, nullptr, d_wi, POSITIONS,
                                                       IDX_HEADS, IDX_DIM, TOKENS, idx_scale,
                                                       stride, d_sc, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(got_sc, d_sc, (size_t)TOKENS * stride * sizeof(float), hipMemcpyDeviceToHost)));
    double worst_sc = 0.0;
    for (uint32_t t = 0; t < TOKENS; t++) {
        for (size_t p = 0; p < stride; p++) {
            const double w = want_sc[t * stride + p];
            const float g = got_sc[t * stride + p];
            if (p >= POSITIONS + t) {
                RF_CHECK(isinf(g) && g < 0.0f);
            } else {
                const double e = fabs((double)g - w);
                worst_sc = e > worst_sc ? e : worst_sc;
            }
        }
    }
    RF_CHECK(worst_sc < 1e-4);

    /* Inject explicit ties + negative zeros into token 0's scores and verify select exactness. */
    got_sc[10] = -0.0f;
    got_sc[11] = 0.0f;
    got_sc[12] = 50.0f;
    got_sc[13] = 50.0f;
    got_sc[14] = -50.0f;
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(d_sc, got_sc, (size_t)TOKENS * stride * sizeof(float), hipMemcpyHostToDevice)));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_sc, POSITIONS, TOP_K, TOKENS, stride, d_vis, nullptr)));
    uint32_t *vis = zalloc((size_t)TOKENS * TOP_K * sizeof(uint32_t));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(vis, d_vis, (size_t)TOKENS * TOP_K * sizeof(uint32_t), hipMemcpyDeviceToHost)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        check_indexer_selection(got_sc + t * stride, vis + (size_t)t * TOP_K, POSITIONS + t, TOP_K);
    }

    /* Short case (n_kv <= top_k) selects 0 .. n_kv - 1. */
    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_indexer_select(d_sc, 50, TOP_K, 1, stride, d_vis, nullptr)));
    uint32_t short_vis[50] = {0};
    RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(short_vis, d_vis, sizeof short_vis, hipMemcpyDeviceToHost)));
    for (uint32_t p = 0; p < 50; p++) {
        RF_CHECK_UINT_EQ(short_vis[p], p);
    }
    /* Restore full visible list for sparse attention test. */
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(d_vis, vis, (size_t)TOKENS * TOP_K * sizeof(uint32_t), hipMemcpyHostToDevice)));

    /* Sparse MQA attention against CPU reference AND single-token bit-for-bit equality. */
    const size_t kv_n = n_keys * DIM;
    const size_t q_n = (size_t)TOKENS * HEADS * DIM;
    float *q = zalloc(q_n * sizeof(float));
    uint16_t *k = zalloc(kv_n * sizeof(uint16_t));
    uint16_t *v = zalloc(kv_n * sizeof(uint16_t));
    double *want_attn = zalloc(q_n * sizeof(double));
    float *got_attn = zalloc(q_n * sizeof(float));
    fill(q, q_n, seed + 10, 1.0f);
    for (size_t i = 0; i < kv_n; i++) {
        k[i] = rf_float_to_half(random_float(&seed, 1.0f));
        v[i] = rf_float_to_half(random_float(&seed, 2.0f));
    }
    const float attn_scale = 1.0f / sqrtf((float)DIM);
    for (uint32_t t = 0; t < TOKENS; t++) {
        reference_sparse_attention(q + (size_t)t * HEADS * DIM, k, v, vis + (size_t)t * TOP_K,
                                   TOP_K, HEADS, DIM, attn_scale,
                                   want_attn + (size_t)t * HEADS * DIM);
    }
    float *d_q = upload(q, q_n * sizeof(float));
    uint16_t *d_k = upload(k, kv_n * sizeof(uint16_t));
    uint16_t *d_v = upload(v, kv_n * sizeof(uint16_t));
    float *d_scratch = upload(
        nullptr, rf_nemochonk_attention_sparse_scratch(HEADS, DIM, TOKENS, TOP_K) * sizeof(float));
    float *d_out0 = upload(nullptr, q_n * sizeof(float));
    float *d_out1 = upload(nullptr, q_n * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_attention_sparse(d_q, d_k, d_v, d_vis, POSITIONS, TOP_K,
                                                          HEADS, DIM, TOKENS, attn_scale, d_scratch,
                                                          d_out0, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_attention_sparse(
            d_q + (size_t)t * HEADS * DIM, d_k, d_v, d_vis + (size_t)t * TOP_K, POSITIONS + t,
            TOP_K, HEADS, DIM, 1, attn_scale, d_scratch, d_out1 + (size_t)t * HEADS * DIM,
            nullptr)));
    }
    RF_CHECK(same_bytes(d_out0, d_out1, q_n * sizeof(float)));
    RF_REQUIRE(
        RF_HIP_CHECK(hipMemcpy(got_attn, d_out0, q_n * sizeof(float), hipMemcpyDeviceToHost)));
    RF_CHECK(worst_error(got_attn, want_attn, q_n, 1e-1) < 1e-5);

    /* Bad arguments rejected cleanly. */
    RF_CHECK(rf_nemochonk_indexer_score(d_qi, d_ki, nullptr, d_wi, 0, IDX_HEADS, IDX_DIM, 1,
                                        idx_scale, stride, d_sc, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_indexer_score_prefill(d_qi, d_ki, nullptr, d_wi, 0, IDX_HEADS, IDX_DIM, 1,
                                                idx_scale, stride, d_sc,
                                                nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_indexer_select(d_sc, POSITIONS, 0, 1, stride, d_vis, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_attention_sparse(d_q, d_k, d_v, d_vis, POSITIONS, 0, HEADS, DIM, 1,
                                           attn_scale, d_scratch, d_out0,
                                           nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_attention_sparse_prefill(d_q, d_k, d_v, d_vis, POSITIONS, 0, HEADS, DIM,
                                                   1, attn_scale, d_out0,
                                                   nullptr) == hipErrorInvalidValue);

    release(d_out1);
    release(d_out0);
    release(d_scratch);
    release(d_v);
    release(d_k);
    release(d_q);
    release(d_vis);
    release(d_sc);
    release(d_ki);
    release(d_wi);
    release(d_qi);
    free(got_attn);
    free(want_attn);
    free(v);
    free(k);
    free(q);
    free(vis);
    free(got_sc);
    free(want_sc);
    free(k_idx);
    free(w_idx);
    free(q_idx);
}

/* WMMA DSA prefill kernels (indexer_score_prefill, attention_sparse_prefill) and the DRAM
 * fallback path of indexer_select (> 5120 equal-bucket elements) against CPU double references. */
RF_TEST(dsa_prefill_wmma_and_select_fallback_match_reference)
{
    require_gpu();
    enum : uint32_t {
        IDX_HEADS = 4,
        IDX_DIM = 128,
        HEADS = 16,
        DIM = 256,
        TOKENS = 67,     /* > 64: exercises multiple 64-token tiles + partial tail */
        POSITIONS = 317, /* non-multiple of 32 */
        TOP_K = 211,     /* > 64: exercises 4-wave merge + partial tail */
        FALLBACK_N = 6000,
    };
    const size_t n_keys = POSITIONS + TOKENS - 1;
    const size_t stride = n_keys + 5;
    uint64_t seed = 9501;
    float *q_idx = zalloc((size_t)TOKENS * IDX_HEADS * IDX_DIM * sizeof(float));
    float *w_idx = zalloc((size_t)TOKENS * IDX_HEADS * sizeof(float));
    uint16_t *k_idx = zalloc(n_keys * IDX_DIM * sizeof(uint16_t));
    double *want_sc = zalloc((size_t)TOKENS * stride * sizeof(double));
    float *got_sc = zalloc((size_t)TOKENS * stride * sizeof(float));
    fill(q_idx, (size_t)TOKENS * IDX_HEADS * IDX_DIM, seed + 1, 1.0f);
    fill(w_idx, (size_t)TOKENS * IDX_HEADS, seed + 2, 2.0f);
    for (size_t i = 0; i < n_keys * IDX_DIM; i++) {
        k_idx[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    const float idx_scale = 1.0f / sqrtf((float)(IDX_HEADS * IDX_DIM));
    reference_indexer_score(q_idx, k_idx, w_idx, POSITIONS, IDX_HEADS, IDX_DIM, TOKENS, idx_scale,
                            stride, want_sc);

    float *d_qi = upload(q_idx, (size_t)TOKENS * IDX_HEADS * IDX_DIM * sizeof(float));
    float *d_wi = upload(w_idx, (size_t)TOKENS * IDX_HEADS * sizeof(float));
    uint16_t *d_ki = upload(k_idx, n_keys * IDX_DIM * sizeof(uint16_t));
    float *d_sc = upload(nullptr, (size_t)TOKENS * stride * sizeof(float));
    uint32_t *d_vis = upload(nullptr, (size_t)TOKENS * TOP_K * sizeof(uint32_t));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_score_prefill(d_qi, d_ki, nullptr, d_wi, POSITIONS,
                                                               IDX_HEADS, IDX_DIM, TOKENS,
                                                               idx_scale, stride, d_sc, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(got_sc, d_sc, (size_t)TOKENS * stride * sizeof(float), hipMemcpyDeviceToHost)));
    double worst_sc = 0.0;
    for (uint32_t t = 0; t < TOKENS; t++) {
        for (size_t p = 0; p < stride; p++) {
            const float g = got_sc[t * stride + p];
            if (p >= POSITIONS + t) {
                RF_CHECK(isinf(g) && g < 0.0f);
            } else {
                const double e = fabs((double)g - want_sc[t * stride + p]);
                worst_sc = e > worst_sc ? e : worst_sc;
            }
        }
    }
    RF_CHECK(worst_sc < 5e-3);

    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_sc, POSITIONS, TOP_K, TOKENS, stride, d_vis, nullptr)));
    uint32_t *vis = zalloc((size_t)TOKENS * TOP_K * sizeof(uint32_t));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(vis, d_vis, (size_t)TOKENS * TOP_K * sizeof(uint32_t), hipMemcpyDeviceToHost)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        check_indexer_selection(got_sc + t * stride, vis + (size_t)t * TOP_K, POSITIONS + t, TOP_K);
    }

    /* Sparse prefill WMMA attention: multi-wave merge (TOP_K = 211) and single-wave (top_k = 11).
     */
    const size_t kv_n = n_keys * DIM;
    const size_t q_n = (size_t)TOKENS * HEADS * DIM;
    float *q = zalloc(q_n * sizeof(float));
    uint16_t *k = zalloc(kv_n * sizeof(uint16_t));
    uint16_t *v = zalloc(kv_n * sizeof(uint16_t));
    double *want_attn = zalloc(q_n * sizeof(double));
    float *got_attn = zalloc(q_n * sizeof(float));
    fill(q, q_n, seed + 10, 1.0f);
    for (size_t i = 0; i < kv_n; i++) {
        k[i] = rf_float_to_half(random_float(&seed, 1.0f));
        v[i] = rf_float_to_half(random_float(&seed, 2.0f));
    }
    const float attn_scale = 1.0f / sqrtf((float)DIM);
    for (uint32_t t = 0; t < TOKENS; t++) {
        reference_sparse_attention(q + (size_t)t * HEADS * DIM, k, v, vis + (size_t)t * TOP_K,
                                   TOP_K, HEADS, DIM, attn_scale,
                                   want_attn + (size_t)t * HEADS * DIM);
    }
    float *d_q = upload(q, q_n * sizeof(float));
    uint16_t *d_k = upload(k, kv_n * sizeof(uint16_t));
    uint16_t *d_v = upload(v, kv_n * sizeof(uint16_t));
    float *d_out = upload(nullptr, q_n * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_attention_sparse_prefill(
        d_q, d_k, d_v, d_vis, POSITIONS, TOP_K, HEADS, DIM, TOKENS, attn_scale, d_out, nullptr)));
    RF_REQUIRE(
        RF_HIP_CHECK(hipMemcpy(got_attn, d_out, q_n * sizeof(float), hipMemcpyDeviceToHost)));
    RF_CHECK(worst_error(got_attn, want_attn, q_n, 1e-1) < 3e-3);

    /* Single-wave path (count <= 16). */
    const uint32_t tiny_k = 11;
    uint32_t tiny_vis[11] = {0, 3, 7, 11, 20, 40, 80, 100, 150, 200, 300};
    uint32_t *d_tvis = upload(tiny_vis, sizeof tiny_vis);
    reference_sparse_attention(q, k, v, tiny_vis, tiny_k, HEADS, DIM, attn_scale, want_attn);
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_attention_sparse_prefill(
        d_q, d_k, d_v, d_tvis, POSITIONS, tiny_k, HEADS, DIM, 1, attn_scale, d_out, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        hipMemcpy(got_attn, d_out, (size_t)HEADS * DIM * sizeof(float), hipMemcpyDeviceToHost)));
    RF_CHECK(worst_error(got_attn, want_attn, (size_t)HEADS * DIM, 1e-1) < 3e-3);

    /* Indexer select DRAM fallback path (> 5120 elements in the winning top-11-bit bucket). */
    float *flat_sc = zalloc(FALLBACK_N * sizeof(float));
    for (uint32_t p = 0; p < FALLBACK_N; p++) {
        flat_sc[p] = 1.0f;
    }
    flat_sc[5999] = 2.0f;
    flat_sc[4000] = 2.0f;
    float *d_flat = upload(flat_sc, FALLBACK_N * sizeof(float));
    uint32_t *d_fvis = upload(nullptr, TOP_K * sizeof(uint32_t));
    uint32_t *fvis = zalloc(TOP_K * sizeof(uint32_t));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_flat, FALLBACK_N, TOP_K, 1, FALLBACK_N, d_fvis, nullptr)));
    RF_REQUIRE(
        RF_HIP_CHECK(hipMemcpy(fvis, d_fvis, TOP_K * sizeof(uint32_t), hipMemcpyDeviceToHost)));
    check_indexer_selection(flat_sc, fvis, FALLBACK_N, TOP_K);

    release(d_fvis);
    release(d_flat);
    release(d_tvis);
    release(d_out);
    release(d_v);
    release(d_k);
    release(d_q);
    release(d_vis);
    release(d_sc);
    release(d_ki);
    release(d_wi);
    release(d_qi);
    free(fvis);
    free(flat_sc);
    free(got_attn);
    free(want_attn);
    free(v);
    free(k);
    free(q);
    free(vis);
    free(got_sc);
    free(want_sc);
    free(k_idx);
    free(w_idx);
    free(q_idx);
}

static uint8_t *random_q8_0(uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t bytes = (size_t)rows * (k / 32) * 34;
    uint8_t *host = zalloc(bytes);
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < k / 32; b++) {
            uint8_t *blk = host + (r * (k / 32) + b) * 34;
            const uint16_t d = rf_float_to_half(random_float(&seed, 0.05f));
            memcpy(blk, &d, 2);
            for (size_t i = 0; i < 32; i++) {
                blk[2 + i] = (uint8_t)(int8_t)((int)(splitmix64(&seed) % 255) - 127);
            }
        }
    }
    uint8_t *dev = upload(host, bytes);
    free(host);
    return dev;
}

/* Fused Q8_0 + clamped ReLU^2 and fused MoE tail (down + latent_up + add + optional hc_write)
 * match separate ops bit for bit across T = 1, 4, 8. */
RF_TEST(q8_0_relu2_and_moe_tail_match_separate_ops)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 307,
        DOWN_K = 256,
        LATENT_K = 96,
        STREAMS = 3,
    };
    const float limit = 16.0f;
    uint8_t *d_down_w = random_q8_0(ROWS, DOWN_K, 7001);
    uint8_t *d_lat_w = random_q8_0(ROWS, LATENT_K, 7002);
    float *d_shared_x = random_device((size_t)RF_BATCH_MAX * DOWN_K, 7003, 1.5f);
    float *d_routed_x = random_device((size_t)RF_BATCH_MAX * LATENT_K, 7004, 1.5f);
    float *d_streams_init = random_device((size_t)RF_BATCH_MAX * ROWS * STREAMS, 7005, 1.0f);
    float *d_streams_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_streams_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    uint16_t h_mix[STREAMS * STREAMS];
    uint64_t seed = 7006;
    for (size_t i = 0; i < (size_t)STREAMS * STREAMS; i++) {
        h_mix[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    uint16_t *d_mix = upload(h_mix, sizeof h_mix);
    float *d_hc_write = random_device(STREAMS, 7007, 1.0f);
    float *d_y_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_y_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_extra = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));

    const uint32_t counts[] = {1, 4, RF_BATCH_MAX};
    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t tokens = counts[ci];
        /* 1) rf_nemochonk_q8_0_relu2 vs rf_matvec_q8_0_tokens + rf_nemochonk_relu2 */
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q8_0_relu2(d_down_w, ROWS, DOWN_K, d_shared_x, DOWN_K,
                                                        limit, d_y_got, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_down_w, ROWS, DOWN_K, d_shared_x, DOWN_K,
                                                      d_y_want, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_relu2(d_y_want, ROWS * tokens, limit, nullptr)));
        RF_CHECK(same_bytes(d_y_got, d_y_want, (size_t)tokens * ROWS * sizeof(float)));

        /* 2) rf_nemochonk_moe_tail without hc_write (MTP path) */
        const struct rf_nemochonk_moe_tail_args mtp_tail = {.down_w = d_down_w,
                                                            .shared_x = d_shared_x,
                                                            .down_k = DOWN_K,
                                                            .latent_w = d_lat_w,
                                                            .routed_x = d_routed_x,
                                                            .latent_k = LATENT_K,
                                                            .rows = ROWS,
                                                            .tokens = tokens,
                                                            .out = d_y_got};
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_tail(&mtp_tail, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_down_w, ROWS, DOWN_K, d_shared_x, DOWN_K,
                                                      d_extra, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_lat_w, ROWS, LATENT_K, d_routed_x, LATENT_K,
                                                      d_y_want, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_add(d_extra, d_y_want, ROWS * tokens, d_y_want, nullptr)));
        RF_CHECK(same_bytes(d_y_got, d_y_want, (size_t)tokens * ROWS * sizeof(float)));

        /* 3) rf_nemochonk_moe_tail with hc_write directly into streams (trunk path) */
        const size_t sbytes = (size_t)tokens * ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(RF_HIP_CHECK(
            hipMemcpy(d_streams_got, d_streams_init, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(RF_HIP_CHECK(
            hipMemcpy(d_streams_want, d_streams_init, sbytes, hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_moe_tail_args trunk_tail = {.down_w = d_down_w,
                                                              .shared_x = d_shared_x,
                                                              .down_k = DOWN_K,
                                                              .latent_w = d_lat_w,
                                                              .routed_x = d_routed_x,
                                                              .latent_k = LATENT_K,
                                                              .rows = ROWS,
                                                              .tokens = tokens,
                                                              .streams = d_streams_got,
                                                              .hc_mix = d_mix,
                                                              .hc_write = d_hc_write};
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_tail(&trunk_tail, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_hc_write(d_streams_want, d_mix, d_hc_write, d_y_want,
                                                      ROWS * tokens, nullptr)));
        RF_CHECK(same_bytes(d_streams_got, d_streams_want, sbytes));
    }

    /* Bad arguments rejected. */
    RF_CHECK(rf_nemochonk_q8_0_relu2(d_down_w, ROWS, 30, d_shared_x, 30, limit, d_y_got, ROWS, 1,
                                     nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_moe_tail(nullptr, nullptr) == hipErrorInvalidValue);

    release(d_extra);
    release(d_y_want);
    release(d_y_got);
    release(d_hc_write);
    release(d_mix);
    release(d_streams_want);
    release(d_streams_got);
    release(d_streams_init);
    release(d_routed_x);
    release(d_shared_x);
    release(d_lat_w);
    release(d_down_w);
}

static uint8_t *random_q4_k(uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t blocks = k / 256;
    const size_t bytes = (size_t)rows * blocks * 144;
    uint8_t *host = zalloc(bytes);
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < blocks; b++) {
            uint8_t *blk = host + (r * blocks + b) * 144;
            const uint16_t d = rf_float_to_half(random_float(&seed, 0.02f));
            const uint16_t dmin = rf_float_to_half(random_float(&seed, 0.02f));
            memcpy(blk, &d, 2);
            memcpy(blk + 2, &dmin, 2);
            for (size_t i = 4; i < 144; i++) {
                blk[i] = (uint8_t)splitmix64(&seed);
            }
        }
    }
    uint8_t *dev = upload(host, bytes);
    free(host);
    return dev;
}

static double max_device_diff(const float *d_got, const float *d_want, size_t n)
{
    if (n == 0 || n > SIZE_MAX / sizeof(float)) {
        return 0.0;
    }
    const size_t bytes = n * sizeof(float);
    float *got = calloc(n, sizeof(float));
    float *want = calloc(n, sizeof(float));
    double worst = 1e9;
    if (got != nullptr && want != nullptr && download(got, d_got, bytes) &&
        download(want, d_want, bytes)) {
        worst = 0.0;
        for (size_t i = 0; i < n; i++) {
            const double d = fabs((double)got[i] - (double)want[i]);
            worst = d > worst || isnan(d) ? d : worst;
        }
    }
    free(want);
    free(got);
    return worst;
}

/* Fused Q4_K + clamped ReLU^2 matches separate ops bit-for-bit, and hybrid Q4_K/Q8_0 MoE tail
 * (down + latent_up + add + optional hc_write) matches separate ops across T = 1, 3, 4, 5, 8. */
RF_TEST(q4_k_relu2_and_moe_tail_q4_k_match_separate_ops)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 307,
        DOWN_K = 512,
        LATENT_K = 96,
        STREAMS = 3,
    };
    const float limit = 16.0f;
    uint8_t *d_down_w = random_q4_k(ROWS, DOWN_K, 8001);
    uint8_t *d_lat_w = random_q8_0(ROWS, LATENT_K, 8002);
    float *d_shared_x = random_device((size_t)RF_BATCH_MAX * DOWN_K, 8003, 1.5f);
    float *d_routed_x = random_device((size_t)RF_BATCH_MAX * LATENT_K, 8004, 1.5f);
    float *d_streams_init = random_device((size_t)RF_BATCH_MAX * ROWS * STREAMS, 8005, 1.0f);
    float *d_streams_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_streams_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    uint16_t h_mix[STREAMS * STREAMS];
    uint64_t seed = 8006;
    for (size_t i = 0; i < (size_t)STREAMS * STREAMS; i++) {
        h_mix[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    uint16_t *d_mix = upload(h_mix, sizeof h_mix);
    float *d_hc_write = random_device(STREAMS, 8007, 1.0f);
    float *d_y_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_y_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_extra = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));

    const uint32_t counts[] = {1, 3, 4, 5, RF_BATCH_MAX};
    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t tokens = counts[ci];
        /* 1) rf_nemochonk_q4_k_relu2 vs rf_matvec_q4_k_segments_tokens + rf_nemochonk_relu2 */
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q4_k_relu2(d_down_w, ROWS, DOWN_K, d_shared_x, DOWN_K,
                                                        limit, d_y_got, ROWS, tokens, nullptr)));
        const struct rf_q4_k_segment seg = {
            .weights = d_down_w, .x = d_shared_x, .y = d_y_want, .rows = ROWS, .y_stride = ROWS};
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&seg, 1, DOWN_K, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_relu2(d_y_want, ROWS * tokens, limit, nullptr)));
        RF_CHECK(same_bytes(d_y_got, d_y_want, (size_t)tokens * ROWS * sizeof(float)));

        /* 2) rf_nemochonk_moe_tail_q4_k without hc_write (MTP path) */
        const struct rf_nemochonk_moe_tail_args mtp_tail = {.down_w = d_down_w,
                                                            .shared_x = d_shared_x,
                                                            .down_k = DOWN_K,
                                                            .latent_w = d_lat_w,
                                                            .routed_x = d_routed_x,
                                                            .latent_k = LATENT_K,
                                                            .rows = ROWS,
                                                            .tokens = tokens,
                                                            .out = d_y_got};
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_tail_q4_k(&mtp_tail, nullptr)));
        const struct rf_q4_k_segment dseg = {
            .weights = d_down_w, .x = d_shared_x, .y = d_extra, .rows = ROWS, .y_stride = ROWS};
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&dseg, 1, DOWN_K, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_lat_w, ROWS, LATENT_K, d_routed_x, LATENT_K,
                                                      d_y_want, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_add(d_extra, d_y_want, ROWS * tokens, d_y_want, nullptr)));
        RF_CHECK(max_device_diff(d_y_got, d_y_want, (size_t)tokens * ROWS) < 1e-4);

        /* 3) rf_nemochonk_moe_tail_q4_k with hc_write directly into streams (trunk path) */
        const size_t sbytes = (size_t)tokens * ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(RF_HIP_CHECK(
            hipMemcpy(d_streams_got, d_streams_init, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(RF_HIP_CHECK(
            hipMemcpy(d_streams_want, d_streams_init, sbytes, hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_moe_tail_args trunk_tail = {.down_w = d_down_w,
                                                              .shared_x = d_shared_x,
                                                              .down_k = DOWN_K,
                                                              .latent_w = d_lat_w,
                                                              .routed_x = d_routed_x,
                                                              .latent_k = LATENT_K,
                                                              .rows = ROWS,
                                                              .tokens = tokens,
                                                              .streams = d_streams_got,
                                                              .hc_mix = d_mix,
                                                              .hc_write = d_hc_write};
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_tail_q4_k(&trunk_tail, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_hc_write(d_streams_want, d_mix, d_hc_write, d_y_want,
                                                      ROWS * tokens, nullptr)));
        RF_CHECK(max_device_diff(d_streams_got, d_streams_want, (size_t)tokens * ROWS * STREAMS) <
                 1e-4);
    }

    /* Bad arguments rejected. */
    RF_CHECK(rf_nemochonk_q4_k_relu2(d_down_w, ROWS, 128, d_shared_x, 128, limit, d_y_got, ROWS, 1,
                                     nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_moe_tail_q4_k(nullptr, nullptr) == hipErrorInvalidValue);

    release(d_extra);
    release(d_y_want);
    release(d_y_got);
    release(d_hc_write);
    release(d_mix);
    release(d_streams_want);
    release(d_streams_got);
    release(d_streams_init);
    release(d_routed_x);
    release(d_shared_x);
    release(d_lat_w);
    release(d_down_w);
}

/* --- DFlash2 QK-norm/RoPE/KV and non-causal 3:1 GQA attention ---------------------------- */

static void df_ref_qk_rope_head(const float *src, const float *nw, uint32_t pos, float eps,
                                float theta, double *out)
{
    enum : size_t {
        HD = RF_NEMOCHONK_DF_HEAD_DIM
    };
    double sq = 0.0;
    for (size_t i = 0; i < HD; i++) {
        sq += (double)src[i] * (double)src[i];
    }
    const double inv = 1.0 / sqrt(sq / (double)HD + (double)eps);
    double norm[HD];
    for (size_t i = 0; i < HD; i++) {
        norm[i] = (double)src[i] * inv * (nw != nullptr ? (double)nw[i] : 1.0);
    }
    if (theta <= 0.0f) {
        for (size_t i = 0; i < HD; i++) {
            out[i] = norm[i];
        }
        return;
    }
    for (size_t p = 0; p < HD / 2; p++) {
        const double ang = (double)pos * pow((double)theta, -2.0 * (double)p / (double)HD);
        const double c = cos(ang);
        const double s = sin(ang);
        out[p] = norm[p] * c - norm[p + HD / 2] * s;
        out[p + HD / 2] = norm[p] * s + norm[p + HD / 2] * c;
    }
}

RF_TEST(dflash_qk_rope_kv_matches_cpu_reference)
{
    require_gpu();
    enum : uint32_t {
        H = RF_NEMOCHONK_DF_HEADS,
        KVH = RF_NEMOCHONK_DF_KV_HEADS,
        HD = RF_NEMOCHONK_DF_HEAD_DIM,
        TOKS = 5,
        RING = 16,
        POS0 = 13 /* wraps around RING */
    };
    const float eps = 1e-6f;
    float *q = zalloc((size_t)TOKS * H * HD * sizeof(float));
    float *k = zalloc((size_t)TOKS * KVH * HD * sizeof(float));
    float *v = zalloc((size_t)TOKS * KVH * HD * sizeof(float));
    float *qn = zalloc(HD * sizeof(float));
    float *kn = zalloc(HD * sizeof(float));
    fill(q, (size_t)TOKS * H * HD, 9001, 2.0f);
    fill(k, (size_t)TOKS * KVH * HD, 9002, 2.0f);
    fill(v, (size_t)TOKS * KVH * HD, 9003, 2.0f);
    fill(qn, HD, 9004, 1.5f);
    fill(kn, HD, 9005, 1.5f);

    float *d_q = upload(q, (size_t)TOKS * H * HD * sizeof(float));
    float *d_k = upload(k, (size_t)TOKS * KVH * HD * sizeof(float));
    float *d_v = upload(v, (size_t)TOKS * KVH * HD * sizeof(float));
    float *d_qn = upload(qn, HD * sizeof(float));
    float *d_kn = upload(kn, HD * sizeof(float));
    float *d_qo = upload(nullptr, (size_t)TOKS * H * HD * sizeof(float));
    float *d_ko = upload(nullptr, (size_t)TOKS * KVH * HD * sizeof(float));
    uint16_t *d_kc = upload(nullptr, (size_t)RING * KVH * HD * sizeof(uint16_t));
    uint16_t *d_vc = upload(nullptr, (size_t)RING * KVH * HD * sizeof(uint16_t));

    float *got_q = zalloc((size_t)TOKS * H * HD * sizeof(float));
    float *got_k = zalloc((size_t)TOKS * KVH * HD * sizeof(float));
    uint16_t *got_kc = zalloc((size_t)RING * KVH * HD * sizeof(uint16_t));
    uint16_t *got_vc = zalloc((size_t)RING * KVH * HD * sizeof(uint16_t));
    double *want_q = zalloc((size_t)TOKS * H * HD * sizeof(double));
    double *want_k = zalloc((size_t)TOKS * KVH * HD * sizeof(double));

    const float thetas[] = {10000.0f, 0.0f}; /* NeoX RoPE and NoPE */
    for (size_t ti = 0; ti < 2; ti++) {
        const float theta = thetas[ti];
        const struct rf_nemochonk_dflash_rope_args blk = {
            .q = d_q,
            .k = d_k,
            .v = d_v,
            .q_norm = d_qn,
            .k_norm = d_kn,
            .q_out = d_qo,
            .k_out = d_ko,
            .k_cache = d_kc,
            .v_cache = d_vc,
            .tokens = TOKS,
            .pos0 = POS0,
            .ring_cap = RING,
            .eps = eps,
            .rope_theta = theta,
        };
        if (!RF_CHECK(RF_HIP_CHECK(rf_nemochonk_dflash_qk_rope_kv(&blk, nullptr))) ||
            !RF_CHECK(download(got_q, d_qo, (size_t)TOKS * H * HD * sizeof(float))) ||
            !RF_CHECK(download(got_k, d_ko, (size_t)TOKS * KVH * HD * sizeof(float))) ||
            !RF_CHECK(download(got_kc, d_kc, (size_t)RING * KVH * HD * sizeof(uint16_t))) ||
            !RF_CHECK(download(got_vc, d_vc, (size_t)RING * KVH * HD * sizeof(uint16_t)))) {
            break;
        }
        for (uint32_t t = 0; t < TOKS; t++) {
            for (uint32_t h = 0; h < H; h++) {
                df_ref_qk_rope_head(q + ((size_t)t * H + h) * HD, qn, POS0 + t, eps, theta,
                                    want_q + ((size_t)t * H + h) * HD);
            }
            for (uint32_t h = 0; h < KVH; h++) {
                df_ref_qk_rope_head(k + ((size_t)t * KVH + h) * HD, kn, POS0 + t, eps, theta,
                                    want_k + ((size_t)t * KVH + h) * HD);
            }
        }
        const double eq = worst_error(got_q, want_q, (size_t)TOKS * H * HD, 1.0);
        const double ek = worst_error(got_k, want_k, (size_t)TOKS * KVH * HD, 1.0);
        if (!RF_CHECK(eq < 1e-5) || !RF_CHECK(ek < 1e-5)) {
            printf("    theta=%.1f eq=%g ek=%g\n", (double)theta, eq, ek);
        }
        /* Verify ring-addressed f16 KV cache slots. */
        for (uint32_t t = 0; t < TOKS; t++) {
            const uint32_t slot = (POS0 + t) % RING;
            for (uint32_t h = 0; h < KVH; h++) {
                for (uint32_t d = 0; d < HD; d++) {
                    const size_t c_idx = ((size_t)slot * KVH + h) * HD + d;
                    const size_t t_idx = ((size_t)t * KVH + h) * HD + d;
                    RF_CHECK(fabs((double)rf_half_to_float(got_kc[c_idx]) - want_k[t_idx]) < 5e-3);
                    RF_CHECK(fabs((double)rf_half_to_float(got_vc[c_idx]) - (double)v[t_idx]) <
                             5e-3);
                }
            }
        }
    }

    /* Inject-only mode (q == nullptr) and invalid args. */
    const struct rf_nemochonk_dflash_rope_args inj = {.k = d_k,
                                                      .v = d_v,
                                                      .k_norm = d_kn,
                                                      .k_cache = d_kc,
                                                      .v_cache = d_vc,
                                                      .tokens = TOKS,
                                                      .pos0 = 0,
                                                      .ring_cap = RING,
                                                      .eps = eps,
                                                      .rope_theta = 10000.0f};
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_dflash_qk_rope_kv(&inj, nullptr)));
    RF_CHECK(rf_nemochonk_dflash_qk_rope_kv(nullptr, nullptr) == hipErrorInvalidValue);

    free(want_k);
    free(want_q);
    free(got_vc);
    free(got_kc);
    free(got_k);
    free(got_q);
    release(d_vc);
    release(d_kc);
    release(d_ko);
    release(d_qo);
    release(d_kn);
    release(d_qn);
    release(d_v);
    release(d_k);
    release(d_q);
    free(kn);
    free(qn);
    free(v);
    free(k);
    free(q);
}

static void df_ref_attn_head(const float *qp, const uint16_t *k_ctx, const uint16_t *v_ctx,
                             const float *k_blk, const float *v_blk, uint32_t kvh, uint32_t p_min,
                             uint32_t ctx_len, uint32_t blk, uint32_t ring, float scale,
                             double *out)
{
    enum : uint32_t {
        KVH = RF_NEMOCHONK_DF_KV_HEADS,
        HD = RF_NEMOCHONK_DF_HEAD_DIM
    };
    double m = -HUGE_VAL;
    double tot = 0.0;
    double acc[HD] = {0};
    for (uint32_t p = p_min; p < ctx_len; p++) {
        const uint32_t slot = p % ring;
        const uint16_t *kp = k_ctx + ((size_t)slot * KVH + kvh) * HD;
        const uint16_t *vp = v_ctx + ((size_t)slot * KVH + kvh) * HD;
        double dot = 0.0;
        for (uint32_t d = 0; d < HD; d++) {
            dot += (double)qp[d] * (double)scale * (double)rf_half_to_float(kp[d]);
        }
        const double nxt = dot > m ? dot : m;
        const double fac = m > -HUGE_VAL ? exp(m - nxt) : 0.0;
        const double w = exp(dot - nxt);
        m = nxt;
        tot = tot * fac + w;
        for (uint32_t d = 0; d < HD; d++) {
            acc[d] = acc[d] * fac + w * (double)rf_half_to_float(vp[d]);
        }
    }
    for (uint32_t j = 0; j < blk; j++) {
        const float *kp = k_blk + ((size_t)j * KVH + kvh) * HD;
        const float *vp = v_blk + ((size_t)j * KVH + kvh) * HD;
        double dot = 0.0;
        for (uint32_t d = 0; d < HD; d++) {
            dot += (double)qp[d] * (double)scale * (double)kp[d];
        }
        const double nxt = dot > m ? dot : m;
        const double fac = m > -HUGE_VAL ? exp(m - nxt) : 0.0;
        const double w = exp(dot - nxt);
        m = nxt;
        tot = tot * fac + w;
        for (uint32_t d = 0; d < HD; d++) {
            acc[d] = acc[d] * fac + w * (double)vp[d];
        }
    }
    for (uint32_t d = 0; d < HD; d++) {
        out[d] = acc[d] / tot;
    }
}

static void df_ref_attn(const float *q, const uint16_t *k_ctx, const uint16_t *v_ctx,
                        const float *k_blk, const float *v_blk, uint32_t ctx_len, uint32_t blk,
                        uint32_t window, uint32_t ring, float scale, double *want)
{
    enum : uint32_t {
        H = RF_NEMOCHONK_DF_HEADS,
        G = H / RF_NEMOCHONK_DF_KV_HEADS,
        HD = RF_NEMOCHONK_DF_HEAD_DIM
    };
    for (uint32_t t = 0; t < blk; t++) {
        const uint32_t q_pos = ctx_len + t;
        const uint32_t p_min = q_pos + 1 > window ? q_pos + 1 - window : 0;
        for (uint32_t h = 0; h < H; h++) {
            df_ref_attn_head(q + ((size_t)t * H + h) * HD, k_ctx, v_ctx, k_blk, v_blk, h / G, p_min,
                             ctx_len, blk, ring, scale, want + ((size_t)t * H + h) * HD);
        }
    }
}

static double max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    double best = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > best) {
            best = d;
        }
    }
    return best;
}

RF_TEST(dflash_attention_wmma_matches_f32_and_cpu_reference)
{
    require_gpu();
    enum : uint32_t {
        H = RF_NEMOCHONK_DF_HEADS,
        KVH = RF_NEMOCHONK_DF_KV_HEADS,
        HD = RF_NEMOCHONK_DF_HEAD_DIM,
        RING = 640,
        WINDOW = 512,
        MAX_BLK = 16,
        SPLITS = RF_NEMOCHONK_DF_SPLIT_MAX
    };
    const float scale = 1.0f / sqrtf((float)HD);
    float *q = zalloc((size_t)MAX_BLK * H * HD * sizeof(float));
    float *k_blk = zalloc((size_t)MAX_BLK * KVH * HD * sizeof(float));
    float *v_blk = zalloc((size_t)MAX_BLK * KVH * HD * sizeof(float));
    uint16_t *k_ctx = zalloc((size_t)RING * KVH * HD * sizeof(uint16_t));
    uint16_t *v_ctx = zalloc((size_t)RING * KVH * HD * sizeof(uint16_t));
    fill(q, (size_t)MAX_BLK * H * HD, 9101, 0.8f);
    fill(k_blk, (size_t)MAX_BLK * KVH * HD, 9102, 0.8f);
    fill(v_blk, (size_t)MAX_BLK * KVH * HD, 9103, 0.8f);
    uint64_t seed = 9104;
    for (size_t i = 0; i < (size_t)RING * KVH * HD; i++) {
        k_ctx[i] = rf_float_to_half(random_float(&seed, 0.8f));
        v_ctx[i] = rf_float_to_half(random_float(&seed, 0.8f));
    }

    float *d_q = upload(q, (size_t)MAX_BLK * H * HD * sizeof(float));
    float *d_kb = upload(k_blk, (size_t)MAX_BLK * KVH * HD * sizeof(float));
    float *d_vb = upload(v_blk, (size_t)MAX_BLK * KVH * HD * sizeof(float));
    uint16_t *d_kc = upload(k_ctx, (size_t)RING * KVH * HD * sizeof(uint16_t));
    uint16_t *d_vc = upload(v_ctx, (size_t)RING * KVH * HD * sizeof(uint16_t));
    float *d_po = upload(nullptr, (size_t)MAX_BLK * H * SPLITS * HD * sizeof(float));
    float *d_pm = upload(nullptr, (size_t)MAX_BLK * H * SPLITS * sizeof(float));
    float *d_pl = upload(nullptr, (size_t)MAX_BLK * H * SPLITS * sizeof(float));
    float *d_out_f32 = upload(nullptr, (size_t)MAX_BLK * H * HD * sizeof(float));
    float *d_out_wmma = upload(nullptr, (size_t)MAX_BLK * H * HD * sizeof(float));

    float *got_f32 = zalloc((size_t)MAX_BLK * H * HD * sizeof(float));
    float *got_wmma = zalloc((size_t)MAX_BLK * H * HD * sizeof(float));
    double *want = zalloc((size_t)MAX_BLK * H * HD * sizeof(double));

    const struct {
        uint32_t ctx_len;
        uint32_t block;
    } cases[] = {{0, 7}, {17, 16}, {505, 16}, {700, 16}};
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        const uint32_t ctx_len = cases[ci].ctx_len;
        const uint32_t blk = cases[ci].block;
        const struct rf_nemochonk_dflash_attn_args ref_a = {.q = d_q,
                                                            .k_ctx = d_kc,
                                                            .v_ctx = d_vc,
                                                            .k_blk = d_kb,
                                                            .v_blk = d_vb,
                                                            .out = d_out_f32,
                                                            .block = blk,
                                                            .ctx_len = ctx_len,
                                                            .window = WINDOW,
                                                            .ring_cap = RING,
                                                            .max_splits = 0,
                                                            .scale = scale};
        struct rf_nemochonk_dflash_attn_args wmma_a = ref_a;
        wmma_a.part_o = d_po;
        wmma_a.part_m = d_pm;
        wmma_a.part_l = d_pl;
        wmma_a.out = d_out_wmma;
        wmma_a.max_splits = SPLITS;
        if (!RF_CHECK(RF_HIP_CHECK(rf_nemochonk_dflash_attention(&ref_a, nullptr))) ||
            !RF_CHECK(RF_HIP_CHECK(rf_nemochonk_dflash_attention(&wmma_a, nullptr))) ||
            !RF_CHECK(download(got_f32, d_out_f32, (size_t)blk * H * HD * sizeof(float))) ||
            !RF_CHECK(download(got_wmma, d_out_wmma, (size_t)blk * H * HD * sizeof(float)))) {
            break;
        }
        if (ci < 2) {
            df_ref_attn(q, k_ctx, v_ctx, k_blk, v_blk, ctx_len, blk, WINDOW, RING, scale, want);
            RF_CHECK(worst_error(got_f32, want, (size_t)blk * H * HD, 1e-2) < 1e-5);
        }
        RF_CHECK(max_abs_diff_f32(got_wmma, got_f32, (size_t)blk * H * HD) < 5e-3);
    }

    RF_CHECK(rf_nemochonk_dflash_attention(nullptr, nullptr) == hipErrorInvalidValue);

    free(want);
    free(got_wmma);
    free(got_f32);
    release(d_out_wmma);
    release(d_out_f32);
    release(d_pl);
    release(d_pm);
    release(d_po);
    release(d_vc);
    release(d_kc);
    release(d_vb);
    release(d_kb);
    release(d_q);
    free(v_ctx);
    free(k_ctx);
    free(v_blk);
    free(k_blk);
    free(q);
}

/* --- Tree-MTP verification kernels ------------------------------------------------------- */

/* Tree topology: 6 nodes with two branches off root and a grandchild on each branch:
 *   0 (root) -> 1 -> 3 -> 5
 *            -> 2 -> 4
 */
static const struct rf_nemochonk_tree sample_tree6 = {
    .parent = {-1, 0, 0, 1, 2, 3},
    .first = 0,
};

RF_TEST(conv_tree_matches_single_token_paths_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        C = 512,
        N = 6,
        SLOTS = RF_BATCH_MAX + 1,
        FROM = 6 /* wraps around ring mid-tree */
    };
    const size_t slot_floats = (size_t)3 * C;
    float *x = zalloc((size_t)N * C * sizeof(float));
    float *weight = zalloc((size_t)4 * C * sizeof(float));
    float *init_hist = zalloc(slot_floats * sizeof(float));
    float *got_out = zalloc((size_t)N * C * sizeof(float));
    float *got_ring = zalloc((size_t)SLOTS * slot_floats * sizeof(float));
    float *ref_out = zalloc(C * sizeof(float));
    float *ref_hist = zalloc(slot_floats * sizeof(float));
    fill(x, (size_t)N * C, 3101, 2.0f);
    fill(weight, (size_t)4 * C, 3102, 1.0f);
    fill(init_hist, slot_floats, 3103, 1.5f);

    float *d_x = upload(x, (size_t)N * C * sizeof(float));
    float *d_w = upload(weight, (size_t)4 * C * sizeof(float));
    float *d_ring = upload(nullptr, (size_t)SLOTS * slot_floats * sizeof(float));
    float *d_out = upload(nullptr, (size_t)N * C * sizeof(float));
    float *d_ref_hist = upload(nullptr, slot_floats * sizeof(float));
    float *d_ref_out = upload(nullptr, C * sizeof(float));

    const struct rf_ring r = {.base = d_ring, .stride = slot_floats, .slots = SLOTS, .from = FROM};
    bool ok =
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_ring + (size_t)FROM * slot_floats, init_hist,
                                        slot_floats * sizeof(float), hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(
            rf_nemochonk_conv_tree(d_x, d_w, r, C, N, &sample_tree6, d_out, nullptr))) &&
        download(got_out, d_out, (size_t)N * C * sizeof(float)) &&
        download(got_ring, d_ring, (size_t)SLOTS * slot_floats * sizeof(float));

    for (uint32_t node = 0; ok && node < N; node++) {
        uint32_t path[N];
        uint32_t len = 0;
        for (int8_t cur = (int8_t)node; cur >= 0; cur = sample_tree6.parent[(uint32_t)cur]) {
            path[len++] = (uint32_t)cur;
        }
        ok = RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(d_ref_hist, init_hist, slot_floats * sizeof(float), hipMemcpyHostToDevice)));
        for (uint32_t k = len; ok && k-- > 0;) {
            ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_conv(
                d_x + (size_t)path[k] * C, d_w, in_place(d_ref_hist), C, 1, d_ref_out, nullptr)));
        }
        if (ok && download(ref_out, d_ref_out, C * sizeof(float)) &&
            download(ref_hist, d_ref_hist, slot_floats * sizeof(float))) {
            RF_CHECK_MEM_EQ(got_out + (size_t)node * C, ref_out, C * sizeof(float));
            const uint32_t slot = (FROM + 1U + node) % SLOTS;
            RF_CHECK_MEM_EQ(got_ring + (size_t)slot * slot_floats, ref_hist,
                            slot_floats * sizeof(float));
        }
    }

    struct rf_nemochonk_tree bad = sample_tree6;
    bad.first = 1;
    expect_invalid(rf_nemochonk_conv_tree(d_x, d_w, r, C, N, &bad, d_out, nullptr));
    bad = sample_tree6;
    bad.parent[2] = 2;
    expect_invalid(rf_nemochonk_conv_tree(d_x, d_w, r, C, N, &bad, d_out, nullptr));
    expect_invalid(rf_nemochonk_conv_tree(d_x, d_w, r, C, N, nullptr, d_out, nullptr));

    release(d_ref_out);
    release(d_ref_hist);
    release(d_out);
    release(d_ring);
    release(d_w);
    release(d_x);
    free(ref_hist);
    free(ref_out);
    free(got_ring);
    free(got_out);
    free(init_hist);
    free(weight);
    free(x);
}

RF_TEST(delta_tree_matches_single_token_paths_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        H = 4,
        N = 6,
        SLOTS = RF_BATCH_MAX + 1,
        FROM = 5,
        MIXED = H * D * (1 + STEPS) + STEPS * H * V,
        STATE = H * D * V,
        GATES = H + STEPS * H
    };
    float *mixed = zalloc((size_t)N * MIXED * sizeof(float));
    float *gates = zalloc((size_t)N * GATES * sizeof(float));
    float *gate = zalloc((size_t)N * H * V * sizeof(float));
    float *nw = zalloc((size_t)H * V * sizeof(float));
    float *dt = zalloc(H * sizeof(float));
    float *a = zalloc(H * sizeof(float));
    float *init_state = zalloc(STATE * sizeof(float));
    float *got_out = zalloc((size_t)N * H * V * sizeof(float));
    float *got_ring = zalloc((size_t)SLOTS * STATE * sizeof(float));
    float *ref_out = zalloc((size_t)H * V * sizeof(float));
    float *ref_state = zalloc(STATE * sizeof(float));
    fill(mixed, (size_t)N * MIXED, 3201, 1.0f);
    fill(gates, (size_t)N * GATES, 3202, 1.5f);
    fill(gate, (size_t)N * H * V, 3205, 1.2f);
    fill(nw, (size_t)H * V, 3206, 1.1f);
    fill(dt, H, 3203, 0.5f);
    for (uint32_t h = 0; h < H; h++) {
        a[h] = -0.3f - 0.1f * (float)h;
    }
    fill(init_state, STATE, 3204, 0.5f);
    const float eps = 1e-5f;

    float *d_mixed = upload(mixed, (size_t)N * MIXED * sizeof(float));
    float *d_gates = upload(gates, (size_t)N * GATES * sizeof(float));
    float *d_gate = upload(gate, (size_t)N * H * V * sizeof(float));
    float *d_nw = upload(nw, (size_t)H * V * sizeof(float));
    float *d_dt = upload(dt, H * sizeof(float));
    float *d_a = upload(a, H * sizeof(float));
    float *d_ring = upload(nullptr, (size_t)SLOTS * STATE * sizeof(float));
    float *d_out = upload(nullptr, (size_t)N * H * V * sizeof(float));
    float *d_ref_state = upload(nullptr, STATE * sizeof(float));
    float *d_ref_out = upload(nullptr, (size_t)H * V * sizeof(float));

    const struct rf_ring r = {.base = d_ring, .stride = STATE, .slots = SLOTS, .from = FROM};
    const struct rf_nemochonk_delta_gated_args dga = {
        .mixed = d_mixed,
        .alpha = d_gates,
        .beta = d_gates + H,
        .gate_token = GATES,
        .dt_bias = d_dt,
        .a = d_a,
        .gate = d_gate,
        .norm_weight = d_nw,
        .tree = &sample_tree6,
        .state = r,
        .out = d_out,
        .heads = H,
        .tokens = N,
        .write_state_mask = (1U << N) - 1U,
        .norm_eps = eps,
    };
    bool ok = RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_ring + (size_t)FROM * STATE, init_state,
                                              STATE * sizeof(float), hipMemcpyHostToDevice))) &&
              RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_gated(&dga, nullptr))) &&
              download(got_out, d_out, (size_t)N * H * V * sizeof(float)) &&
              download(got_ring, d_ring, (size_t)SLOTS * STATE * sizeof(float));

    for (uint32_t node = 0; ok && node < N; node++) {
        uint32_t path[N];
        uint32_t len = 0;
        for (int8_t cur = (int8_t)node; cur >= 0; cur = sample_tree6.parent[(uint32_t)cur]) {
            path[len++] = (uint32_t)cur;
        }
        ok = RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(d_ref_state, init_state, STATE * sizeof(float), hipMemcpyHostToDevice)));
        for (uint32_t k = len; ok && k-- > 0;) {
            const uint32_t p = path[k];
            ok = RF_CHECK(RF_HIP_CHECK(
                rf_nemochonk_delta(d_mixed + (size_t)p * MIXED, d_gates + (size_t)p * GATES,
                                   d_gates + (size_t)p * GATES + H, GATES, d_dt, d_a, H, 1,
                                   in_place(d_ref_state), d_ref_out, nullptr)));
        }
        ok = ok && RF_CHECK(RF_HIP_CHECK(rf_nemochonk_gate_norm(
                       d_ref_out, d_gate + (size_t)node * H * V, d_nw, H, V, 1, eps, nullptr)));
        if (ok && download(ref_out, d_ref_out, (size_t)H * V * sizeof(float)) &&
            download(ref_state, d_ref_state, STATE * sizeof(float))) {
            RF_CHECK_MEM_EQ(got_out + (size_t)node * H * V, ref_out, (size_t)H * V * sizeof(float));
            const uint32_t slot = (FROM + 1U + node) % SLOTS;
            RF_CHECK_MEM_EQ(got_ring + (size_t)slot * STATE, ref_state, STATE * sizeof(float));
        }
    }

    struct rf_nemochonk_tree bad = sample_tree6;
    bad.parent[0] = 0;
    struct rf_nemochonk_delta_gated_args bad_dga = dga;
    bad_dga.tree = &bad;
    expect_invalid(rf_nemochonk_delta_gated(&bad_dga, nullptr));

    release(d_ref_out);
    release(d_ref_state);
    release(d_out);
    release(d_ring);
    release(d_a);
    release(d_dt);
    release(d_nw);
    release(d_gate);
    release(d_gates);
    release(d_mixed);
    free(ref_state);
    free(ref_out);
    free(got_ring);
    free(got_out);
    free(init_state);
    free(nw);
    free(gate);
    free(a);
    free(dt);
    free(gates);
    free(mixed);
}

RF_TEST(attention_tree_matches_single_token_paths_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        H = 16,
        DIM = 256,
        CTX = 135, /* spans 3 attention tiles (64 + 64 + 7) */
        N = 6,
        TOTAL = CTX + N
    };
    const float scale = 1.0f / sqrtf((float)DIM);
    float *q = zalloc((size_t)N * H * DIM * sizeof(float));
    uint16_t *k = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *v = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *path_k = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *path_v = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    float *got_full = zalloc((size_t)N * H * DIM * sizeof(float));
    float *got_slice = zalloc((size_t)2 * H * DIM * sizeof(float));
    float *ref_out = zalloc((size_t)H * DIM * sizeof(float));
    fill(q, (size_t)N * H * DIM, 3301, 0.8f);
    uint64_t seed = 3302;
    for (size_t i = 0; i < (size_t)TOTAL * DIM; i++) {
        k[i] = rf_float_to_half(random_float(&seed, 0.8f));
        v[i] = rf_float_to_half(random_float(&seed, 0.8f));
    }

    const size_t scratch_floats = rf_nemochonk_attention_scratch(H, DIM, RF_BATCH_MAX);
    float *d_q = upload(q, (size_t)N * H * DIM * sizeof(float));
    uint16_t *d_k = upload(k, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *d_v = upload(v, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *d_pk = upload(k, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *d_pv = upload(v, (size_t)TOTAL * DIM * sizeof(uint16_t));
    float *d_scratch = upload(nullptr, scratch_floats * sizeof(float));
    float *d_out = upload(nullptr, (size_t)N * H * DIM * sizeof(float));
    float *d_slice = upload(nullptr, (size_t)2 * H * DIM * sizeof(float));
    float *d_ref = upload(nullptr, (size_t)H * DIM * sizeof(float));

    /* 1. Full tree (first == 0) and 2. MTP level slice (first == 3, nodes 3 & 4). */
    struct rf_nemochonk_tree slice_tree = sample_tree6;
    slice_tree.first = 3;
    bool ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_tree(d_q, d_k, d_v, CTX + 1U, H, DIM, N,
                                                                &sample_tree6, scale, d_scratch,
                                                                d_out, nullptr))) &&
              download(got_full, d_out, (size_t)N * H * DIM * sizeof(float)) &&
              RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_tree(
                  d_q + (size_t)3 * H * DIM, d_k, d_v, CTX + 1U, H, DIM, 2, &slice_tree, scale,
                  d_scratch, d_slice, nullptr))) &&
              download(got_slice, d_slice, (size_t)2 * H * DIM * sizeof(float));

    if (ok) {
        RF_CHECK_MEM_EQ(got_slice, got_full + (size_t)3 * H * DIM,
                        (size_t)2 * H * DIM * sizeof(float));
    }

    for (uint32_t node = 0; ok && node < N; node++) {
        uint32_t rev[N];
        uint32_t len = 0;
        for (int8_t cur = (int8_t)node; cur >= 0; cur = sample_tree6.parent[(uint32_t)cur]) {
            rev[len++] = (uint32_t)cur;
        }
        memcpy(path_k, k, (size_t)CTX * DIM * sizeof(uint16_t));
        memcpy(path_v, v, (size_t)CTX * DIM * sizeof(uint16_t));
        for (uint32_t j = 0; j < len; j++) {
            const uint32_t src = CTX + rev[len - 1U - j];
            memcpy(path_k + (size_t)(CTX + j) * DIM, k + (size_t)src * DIM, DIM * sizeof(uint16_t));
            memcpy(path_v + (size_t)(CTX + j) * DIM, v + (size_t)src * DIM, DIM * sizeof(uint16_t));
        }
        ok = RF_CHECK(
                 RF_HIP_CHECK(hipMemcpy(d_pk, path_k, (size_t)(CTX + len) * DIM * sizeof(uint16_t),
                                        hipMemcpyHostToDevice))) &&
             RF_CHECK(
                 RF_HIP_CHECK(hipMemcpy(d_pv, path_v, (size_t)(CTX + len) * DIM * sizeof(uint16_t),
                                        hipMemcpyHostToDevice))) &&
             RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(d_q + (size_t)node * H * DIM, d_pk, d_pv,
                                                          CTX + len, H, DIM, 1, scale, d_scratch,
                                                          d_ref, nullptr))) &&
             download(ref_out, d_ref, (size_t)H * DIM * sizeof(float));
        if (ok) {
            RF_CHECK_MEM_EQ(got_full + (size_t)node * H * DIM, ref_out,
                            (size_t)H * DIM * sizeof(float));
        }
    }

    expect_invalid(rf_nemochonk_attention_tree(d_q, d_k, d_v, 0, H, DIM, N, &sample_tree6, scale,
                                               d_scratch, d_out, nullptr));
    expect_invalid(rf_nemochonk_attention_tree(d_q, d_k, d_v, CTX + 1U, H, DIM, N, nullptr, scale,
                                               d_scratch, d_out, nullptr));

    release(d_ref);
    release(d_slice);
    release(d_out);
    release(d_scratch);
    release(d_pv);
    release(d_pk);
    release(d_v);
    release(d_k);
    release(d_q);
    free(ref_out);
    free(got_slice);
    free(got_full);
    free(path_v);
    free(path_k);
    free(v);
    free(k);
    free(q);
}

RF_TEST(indexer_score_tree_matches_single_token_dsa_paths_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        IH = 4,
        IDIM = 128,
        TOP_K = 2048,
        CTX = 2052, /* > TOP_K so DSA radix selection is exercised */
        N = 6,
        STRIDE = CTX + N
    };
    const float scale = 1.0f / sqrtf((float)(IH * IDIM));
    float *q = zalloc((size_t)N * IH * IDIM * sizeof(float));
    float *w = zalloc((size_t)N * IH * sizeof(float));
    uint16_t *keys = zalloc((size_t)STRIDE * IDIM * sizeof(uint16_t));
    uint16_t *path_keys = zalloc((size_t)STRIDE * IDIM * sizeof(uint16_t));
    float *got_scores = zalloc((size_t)N * STRIDE * sizeof(float));
    float *slice_scores = zalloc((size_t)2 * STRIDE * sizeof(float));
    float *ref_scores = zalloc((size_t)STRIDE * sizeof(float));
    uint32_t *got_vis = zalloc((size_t)N * TOP_K * sizeof(uint32_t));
    uint32_t *ref_vis = zalloc((size_t)TOP_K * sizeof(uint32_t));
    fill(q, (size_t)N * IH * IDIM, 3401, 0.7f);
    fill(w, (size_t)N * IH, 3402, 1.0f);
    uint64_t seed = 3403;
    for (size_t i = 0; i < (size_t)STRIDE * IDIM; i++) {
        keys[i] = rf_float_to_half(random_float(&seed, 0.7f));
    }

    float *d_q = upload(q, (size_t)N * IH * IDIM * sizeof(float));
    float *d_w = upload(w, (size_t)N * IH * sizeof(float));
    uint16_t *d_keys = upload(keys, (size_t)STRIDE * IDIM * sizeof(uint16_t));
    uint16_t *d_pkeys = upload(keys, (size_t)STRIDE * IDIM * sizeof(uint16_t));
    float *d_scores = upload(nullptr, (size_t)N * STRIDE * sizeof(float));
    float *d_slice = upload(nullptr, (size_t)2 * STRIDE * sizeof(float));
    float *d_ref_scores = upload(nullptr, (size_t)STRIDE * sizeof(float));
    uint32_t *d_vis = upload(nullptr, (size_t)N * TOP_K * sizeof(uint32_t));
    uint32_t *d_ref_vis = upload(nullptr, (size_t)TOP_K * sizeof(uint32_t));

    struct rf_nemochonk_tree slice_tree = sample_tree6;
    slice_tree.first = 3;
    bool ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_tree(
                  d_q, d_keys, nullptr, d_w, CTX + 1U, IH, IDIM, N, &sample_tree6, scale, STRIDE,
                  d_scores, nullptr))) &&
              RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_select(d_scores, CTX + 1U, TOP_K, N,
                                                                STRIDE, d_vis, nullptr))) &&
              download(got_scores, d_scores, (size_t)N * STRIDE * sizeof(float)) &&
              download(got_vis, d_vis, (size_t)N * TOP_K * sizeof(uint32_t)) &&
              RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_tree(
                  d_q + (size_t)3 * IH * IDIM, d_keys, nullptr, d_w + (size_t)3 * IH, CTX + 1U, IH,
                  IDIM, 2, &slice_tree, scale, STRIDE, d_slice, nullptr))) &&
              download(slice_scores, d_slice, (size_t)2 * STRIDE * sizeof(float));

    if (ok) {
        RF_CHECK_MEM_EQ(slice_scores, got_scores + (size_t)3 * STRIDE,
                        (size_t)2 * STRIDE * sizeof(float));
    }

    for (uint32_t node = 0; ok && node < N; node++) {
        uint32_t rev[N];
        uint32_t len = 0;
        uint32_t mask = 0;
        for (int8_t cur = (int8_t)node; cur >= 0; cur = sample_tree6.parent[(uint32_t)cur]) {
            rev[len++] = (uint32_t)cur;
            mask |= 1U << (uint32_t)cur;
        }
        memcpy(path_keys, keys, (size_t)CTX * IDIM * sizeof(uint16_t));
        for (uint32_t j = 0; j < len; j++) {
            const uint32_t src = CTX + rev[len - 1U - j];
            memcpy(path_keys + (size_t)(CTX + j) * IDIM, keys + (size_t)src * IDIM,
                   IDIM * sizeof(uint16_t));
        }
        ok = RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_pkeys, path_keys,
                                             (size_t)(CTX + len) * IDIM * sizeof(uint16_t),
                                             hipMemcpyHostToDevice))) &&
             RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 d_q + (size_t)node * IH * IDIM, d_pkeys, nullptr, d_w + (size_t)node * IH,
                 CTX + len, IH, IDIM, 1, scale, STRIDE, d_ref_scores, nullptr))) &&
             RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_select(d_ref_scores, CTX + len, TOP_K, 1,
                                                               STRIDE, d_ref_vis, nullptr))) &&
             download(ref_scores, d_ref_scores, (size_t)STRIDE * sizeof(float)) &&
             download(ref_vis, d_ref_vis, (size_t)TOP_K * sizeof(uint32_t));
        if (ok) {
            const float *row = got_scores + (size_t)node * STRIDE;
            RF_CHECK_MEM_EQ(row, ref_scores, (size_t)CTX * sizeof(float));
            for (uint32_t j = 0; j < N; j++) {
                if ((mask & (1U << j)) == 0U) {
                    RF_CHECK(isinf(row[CTX + j]) && row[CTX + j] < 0.0f);
                }
            }
            /* Remap reference top-k indices >= CTX to their tree positions: exact match! */
            for (uint32_t k = 0; k < TOP_K; k++) {
                const uint32_t want_p =
                    ref_vis[k] < CTX ? ref_vis[k] : CTX + rev[len - 1U - (ref_vis[k] - CTX)];
                RF_CHECK_UINT_EQ(got_vis[(size_t)node * TOP_K + k], want_p);
            }
        }
    }

    expect_invalid(rf_nemochonk_indexer_score_tree(d_q, d_keys, nullptr, d_w, CTX + 1U, IH, IDIM, N,
                                                   &sample_tree6, scale, CTX + N - 1U, d_scores,
                                                   nullptr));
    expect_invalid(rf_nemochonk_indexer_score_tree(d_q, d_keys, nullptr, d_w, CTX + 1U, IH, IDIM, N,
                                                   nullptr, scale, STRIDE, d_scores, nullptr));

    release(d_ref_vis);
    release(d_vis);
    release(d_ref_scores);
    release(d_slice);
    release(d_scores);
    release(d_pkeys);
    release(d_keys);
    release(d_w);
    release(d_q);
    free(ref_vis);
    free(got_vis);
    free(ref_scores);
    free(slice_scores);
    free(got_scores);
    free(path_keys);
    free(keys);
    free(w);
    free(q);
}

RF_TEST(indexer_select_fast_matches_single_wg_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        POSITIONS = 40013, /* awkward non-multiple > sel_fast_min_pos (32768) */
        TOP_K = 2048,
        TOKENS = 7, /* exercises T > 4 as well as odd split sizes */
        STRIDE = POSITIONS + TOKENS,
    };
    const size_t total = (size_t)TOKENS * STRIDE;
    float *sc = zalloc(total * sizeof(float));
    uint64_t seed = 0x5E1EC7ULL;
    fill(sc, total, seed, 5.0f);
    /* Inject explicit ties, extreme positives, negative zeros, and -INF at token 0 and 4. */
    for (uint32_t i = 0; i < 40; i++) {
        sc[1000u + (size_t)i * 37u] = 4.25f;
        sc[(size_t)4 * STRIDE + 500u + (size_t)i * 53u] = 4.25f;
    }
    sc[7] = -0.0f;
    sc[19] = 0.0f;
    sc[23] = -INFINITY;

    float *d_sc = upload(sc, total * sizeof(float));
    uint32_t *d_ref = upload(nullptr, (size_t)TOKENS * TOP_K * sizeof(uint32_t));
    uint32_t *d_got = upload(nullptr, (size_t)TOKENS * TOP_K * sizeof(uint32_t));
    const size_t sbytes = rf_nemochonk_indexer_select_scratch_bytes(TOKENS);
    RF_REQUIRE(sbytes > 0);
    void *d_scratch = upload(nullptr, sbytes);

    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_sc, POSITIONS, TOP_K, TOKENS, STRIDE, d_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(d_sc, POSITIONS, TOP_K, TOKENS, STRIDE,
                                                             d_scratch, d_got, nullptr)));
    uint32_t *ref = zalloc((size_t)TOKENS * TOP_K * sizeof(uint32_t));
    uint32_t *got = zalloc((size_t)TOKENS * TOP_K * sizeof(uint32_t));
    RF_REQUIRE(download(ref, d_ref, (size_t)TOKENS * TOP_K * sizeof(uint32_t)));
    RF_REQUIRE(download(got, d_got, (size_t)TOKENS * TOP_K * sizeof(uint32_t)));
    RF_CHECK_MEM_EQ(got, ref, (size_t)TOKENS * TOP_K * sizeof(uint32_t));

    /* T = 1 (MTP draft shape) exact match. */
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_sc, POSITIONS, TOP_K, 1, STRIDE, d_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(d_sc, POSITIONS, TOP_K, 1, STRIDE,
                                                             d_scratch, d_got, nullptr)));
    RF_REQUIRE(download(ref, d_ref, TOP_K * sizeof(uint32_t)));
    RF_REQUIRE(download(got, d_got, TOP_K * sizeof(uint32_t)));
    RF_CHECK_MEM_EQ(got, ref, TOP_K * sizeof(uint32_t));

    /* Degenerate all-equal fallback (> select_cand_cap in top bucket) matches bit-for-bit. */
    float *flat = zalloc(POSITIONS * sizeof(float));
    for (uint32_t i = 0; i < POSITIONS; i++) {
        flat[i] = 1.5f;
    }
    flat[999] = 3.0f;
    flat[12345] = 2.0f;
    float *d_flat = upload(flat, POSITIONS * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_select(d_flat, POSITIONS, TOP_K, 1, POSITIONS, d_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(d_flat, POSITIONS, TOP_K, 1, POSITIONS,
                                                             d_scratch, d_got, nullptr)));
    RF_REQUIRE(download(ref, d_ref, TOP_K * sizeof(uint32_t)));
    RF_REQUIRE(download(got, d_got, TOP_K * sizeof(uint32_t)));
    RF_CHECK_MEM_EQ(got, ref, TOP_K * sizeof(uint32_t));

    release(d_flat);
    release(d_scratch);
    release(d_got);
    release(d_ref);
    release(d_sc);
    free(flat);
    free(got);
    free(ref);
    free(sc);
}

static uint8_t *random_q6_k(uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t blocks_per_row = k / 256u;
    const size_t row_bytes = blocks_per_row * 210u;
    const size_t bytes = (size_t)rows * row_bytes;
    uint8_t *host = zalloc(bytes);
    for (uint32_t r = 0; r < rows; r++) {
        if (r == 17u) {
            continue; /* all-zero row edge case */
        }
        uint8_t *rp = host + (size_t)r * row_bytes;
        for (size_t b = 0; b < blocks_per_row; b++) {
            uint8_t *blk = rp + b * 210u;
            for (size_t i = 0; i < 192u; i++) {
                blk[i] = (uint8_t)(splitmix64(&seed) & 0xFFu);
            }
            for (size_t i = 0; i < 16u; i++) {
                blk[192u + i] = (uint8_t)(int8_t)((int)(splitmix64(&seed) % 31u) - 15);
            }
            const uint16_t d = rf_float_to_half(0.01f + fabsf(random_float(&seed, 0.03f)));
            memcpy(blk + 208u, &d, sizeof d);
        }
    }
    uint8_t *dev = upload(host, bytes);
    free(host);
    return dev;
}

static void verify_screen_row(const float *wr, const float *gr, uint32_t rows, float margin)
{
    float peak = wr[0];
    uint32_t best_w = 0;
    uint32_t best_g = 0;
    for (uint32_t r = 1; r < rows; r++) {
        if (wr[r] > peak) {
            peak = wr[r];
            best_w = r;
        }
        if (gr[r] > gr[best_g]) {
            best_g = r;
        }
    }
    RF_CHECK_UINT_EQ(best_g, best_w);
    RF_CHECK_MEM_EQ(&gr[best_g], &wr[best_w], sizeof(float));
    if (margin >= 0.0f) {
        return;
    }
    const float floor = peak + margin;
    for (uint32_t r = 0; r < rows; r++) {
        RF_CHECK(isfinite(gr[r]));
        if (wr[r] >= floor) {
            RF_CHECK_MEM_EQ(&gr[r], &wr[r], sizeof(float));
        } else {
            RF_CHECK(gr[r] < floor);
        }
    }
}

static bool same_f32_bits(float a, float b)
{
    uint32_t ua = 0;
    uint32_t ub = 0;
    memcpy(&ua, &a, sizeof ua);
    memcpy(&ub, &b, sizeof ub);
    return ua == ub;
}

static bool sparse_contains_id(const struct rf_sparse_logits *sp, int32_t target)
{
    for (uint32_t i = 0; i < sp->count; i++) {
        if (sp->ids[i] == target) {
            return true;
        }
    }
    return false;
}

static void verify_screen_sparse_row(const struct rf_sparse_logits *sp, const float *wrow,
                                     uint32_t rows, float margin)
{
    RF_CHECK(sp->count > 0);
    float smax = -INFINITY;
    for (uint32_t i = 0; i < sp->count; i++) {
        const int32_t id = sp->ids[i];
        if (id < 0 || (uint32_t)id >= rows) {
            RF_CHECK(id >= 0 && (uint32_t)id < rows);
            return;
        }
        RF_CHECK(same_f32_bits(sp->vals[i], wrow[id]));
        if (sp->vals[i] > smax) {
            smax = sp->vals[i];
        }
    }
    float wmax = -INFINITY;
    for (uint32_t r = 0; r < rows; r++) {
        if (wrow[r] > wmax) {
            wmax = wrow[r];
        }
    }
    RF_CHECK(same_f32_bits(smax, wmax));
    for (uint32_t r = 0; r < rows; r++) {
        if (wrow[r] >= wmax + margin) {
            RF_CHECK(sparse_contains_id(sp, (int32_t)r));
        }
    }
}

static void check_screen_type(enum rf_qtype type, const uint8_t *d_w, const float *d_x)
{
    enum : uint32_t {
        ROWS = 2048,
        K = 3072
    };
    void *d_table = upload(nullptr, rf_nemochonk_screen_bytes(ROWS));
    void *d_scratch = upload(nullptr, rf_nemochonk_screen_scratch_bytes(ROWS));
    float *d_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *got = zalloc((size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *want = zalloc((size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    struct rf_sparse_logits *sparse = zalloc((size_t)RF_BATCH_MAX * sizeof *sparse);

    struct rf_nemochonk_screen screen = {0};
    bool ok = RF_CHECK(
        RF_HIP_CHECK(rf_nemochonk_screen_build(type, d_w, ROWS, K, d_table, &screen, nullptr)));
    const uint32_t token_counts[] = {1, 5};
    const float margins[] = {0.0f, -4.6f};
    for (size_t ti = 0; ok && ti < sizeof token_counts / sizeof token_counts[0]; ti++) {
        const uint32_t tokens = token_counts[ti];
        const size_t bytes = (size_t)tokens * ROWS * sizeof(float);
        const hipError_t ref_err =
            type == RF_Q6_K
                ? rf_matvec_q6_k_tokens(d_w, ROWS, K, d_x, K, d_want, ROWS, tokens, nullptr)
                : rf_matvec_q8_0_tokens(d_w, ROWS, K, d_x, K, d_want, ROWS, tokens, nullptr);
        ok = RF_CHECK(RF_HIP_CHECK(ref_err)) && download(want, d_want, bytes);
        for (size_t mi = 0; ok && mi < sizeof margins / sizeof margins[0]; mi++) {
            const float margin = margins[mi];
            bool fell_back = true;
            ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_screen_head(
                     type, d_w, &screen, d_x, tokens, margin, d_scratch, d_got, nullptr))) &&
                 download(got, d_got, bytes) &&
                 RF_CHECK(RF_HIP_CHECK(rf_nemochonk_screen_read_sparse(
                     d_scratch, ROWS, tokens, sparse, &fell_back, nullptr)));
            for (uint32_t t = 0; ok && t < tokens; t++) {
                const float *wrow = want + (size_t)t * ROWS;
                verify_screen_row(wrow, got + (size_t)t * ROWS, ROWS, margin);
                if (!fell_back) {
                    verify_screen_sparse_row(&sparse[t], wrow, ROWS, margin);
                }
            }
        }
    }
    free(sparse);

    expect_invalid(rf_nemochonk_screen_build(RF_Q4_K, d_w, ROWS, K, d_table, &screen, nullptr));
    expect_invalid(rf_nemochonk_screen_build(type, d_w, ROWS, 2048, d_table, &screen, nullptr));
    expect_invalid(
        rf_nemochonk_screen_head(type, d_w, &screen, d_x, 0, 0.0f, d_scratch, d_got, nullptr));
    expect_invalid(rf_nemochonk_screen_head(type, d_w, &screen, d_x, RF_BATCH_MAX + 1u, 0.0f,
                                            d_scratch, d_got, nullptr));
    expect_invalid(
        rf_nemochonk_screen_head(type, d_w, &screen, d_x, 1, NAN, d_scratch, d_got, nullptr));

    free(want);
    free(got);
    release(d_want);
    release(d_got);
    release(d_scratch);
    release(d_table);
}

RF_TEST(screen_head_matches_exact_q6_k_and_q8_0)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 2048,
        K = 3072
    };
    float *x = zalloc((size_t)RF_BATCH_MAX * K * sizeof(float));
    fill(x, (size_t)RF_BATCH_MAX * K, 8801, 1.5f);
    float *d_x = upload(x, (size_t)RF_BATCH_MAX * K * sizeof(float));
    uint8_t *d_q6 = random_q6_k(ROWS, K, 8802);
    uint8_t *d_q8 = random_q8_0(ROWS, K, 8803);

    check_screen_type(RF_Q6_K, d_q6, d_x);
    check_screen_type(RF_Q8_0, d_q8, d_x);

    release(d_q8);
    release(d_q6);
    release(d_x);
    free(x);
}

static void fill_sparse_relu2(float *x, size_t tokens, size_t k, uint64_t seed)
{
    for (size_t i = 0; i < tokens * k; i++) {
        const float v = random_float(&seed, 1.5f);
        x[i] = v > 1.15f ? v * v : 0.0f; /* ~12% active, realistic ReLU^2 sparsity */
    }
    /* Force several entire 16-column windows to all-zero across all tokens. */
    for (size_t t = 0; t < tokens; t++) {
        memset(x + t * k + 16u, 0, 16u * sizeof(float));
        memset(x + t * k + 256u, 0, 32u * sizeof(float));
    }
}

static void check_col_close(const float *d_got, const float *d_want, size_t n_el, double tol,
                            bool scale_rms, enum rf_qtype type, uint32_t tokens)
{
    if (n_el == 0 || n_el > (size_t)RF_BATCH_MAX * 4096u) {
        return;
    }
    const size_t bytes = n_el * sizeof(float);
    float *got = zalloc(bytes);
    float *want = zalloc(bytes);
    double *want_d = zalloc(n_el * sizeof(double));
    if (download(got, d_got, bytes) && download(want, d_want, bytes)) {
        double sq = 0.0;
        for (size_t i = 0; i < n_el; i++) {
            want_d[i] = (double)want[i];
            sq += want_d[i] * want_d[i];
        }
        double scale = 1.0;
        if (scale_rms) {
            const double rms = sqrt(sq / (double)n_el);
            scale = rms > 1.0 ? rms : 1.0;
        }
        const double err = worst_error(got, want_d, n_el, scale);
        if (!RF_CHECK(err < tol)) {
            printf("    col_gemv type=%d T=%u err=%g scale=%g tol=%g\n", (int)type, tokens, err,
                   scale, tol);
        }
    }
    free(want_d);
    free(want);
    free(got);
}

static void check_col_gemv_type(enum rf_qtype type, const uint8_t *d_down_w, const uint8_t *d_lat_w,
                                const float *d_x, const float *d_routed, const float *d_streams_in,
                                const uint16_t *d_mix, const float *d_write, double tol)
{
    enum : uint32_t {
        ROWS = 308, /* non-multiple of 256, multiple of 4 */
        K = 1024,   /* multiple of 512 */
        LAT_K = 128,
        STREAMS = 3
    };
    void *d_col_buf = upload(nullptr, rf_nemochonk_col_q8_bytes(ROWS, K));
    float *d_scratch = upload(nullptr, rf_nemochonk_col_q8_scratch_bytes(ROWS));
    float *d_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_t1_ref = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_streams_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_streams_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_streams_t1 = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_extra = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));

    struct rf_nemochonk_col_q8 col = {0};
    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_col_q8_build(type, d_down_w, ROWS, K, d_col_buf, &col, nullptr)));

    /* Capture single-token outputs to prove bit-for-bit batch invariance across T=1, 4, 5, 8. */
    for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q8(&col, d_x + (size_t)t * K, 1, d_scratch,
                                                         nullptr, nullptr, nullptr,
                                                         d_t1_ref + (size_t)t * ROWS, nullptr)));
        const size_t s_one = (size_t)ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(d_streams_t1 + (size_t)t * ROWS * STREAMS,
                                          d_streams_in + (size_t)t * ROWS * STREAMS, s_one,
                                          hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_col_moe_tail_args t1_tail = {
            .down = &col,
            .shared_x = d_x + (size_t)t * K,
            .latent_w = d_lat_w,
            .routed_x = d_routed + (size_t)t * LAT_K,
            .latent_k = LAT_K,
            .tokens = 1,
            .scratch = d_scratch,
            .streams = d_streams_t1 + (size_t)t * ROWS * STREAMS,
            .hc_mix = d_mix,
            .hc_write = d_write,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_moe_tail(&t1_tail, nullptr)));
    }

    const uint32_t counts[] = {1, 4, 5, RF_BATCH_MAX};
    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t tokens = counts[ci];
        const size_t n_el = (size_t)tokens * ROWS;
        const size_t bytes = n_el * sizeof(float);
        /* 1) col_gemv_q8 plain out: bit-identical to T=1 and close to dense matvec */
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q8(&col, d_x, tokens, d_scratch, nullptr,
                                                         nullptr, nullptr, d_got, nullptr)));
        RF_CHECK(same_bytes(d_got, d_t1_ref, bytes));
        if (type == RF_Q4_K) {
            const struct rf_q4_k_segment seg = {
                .weights = d_down_w, .x = d_x, .y = d_want, .rows = ROWS, .y_stride = ROWS};
            RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&seg, 1, K, tokens, nullptr)));
        } else {
            RF_REQUIRE(RF_HIP_CHECK(
                rf_matvec_q8_0_tokens(d_down_w, ROWS, K, d_x, K, d_want, ROWS, tokens, nullptr)));
        }
        check_col_close(d_got, d_want, n_el, tol, true, type, tokens);

        /* 2) col_gemv_q8 fused hc_write matches separate col_gemv_q8 + hc_write bit for bit */
        const size_t sbytes = (size_t)tokens * ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(
            RF_HIP_CHECK(hipMemcpy(d_streams_got, d_streams_in, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(
            RF_HIP_CHECK(hipMemcpy(d_streams_want, d_streams_in, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q8(
            &col, d_x, tokens, d_scratch, d_streams_got, d_mix, d_write, nullptr, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(
            rf_nemochonk_hc_write(d_streams_want, d_mix, d_write, d_got, tokens * ROWS, nullptr)));
        RF_CHECK(same_bytes(d_streams_got, d_streams_want, sbytes));

        /* 3) col_gemv_moe_tail fused hc_write: bit-identical to T=1 & separate ops */
        RF_REQUIRE(
            RF_HIP_CHECK(hipMemcpy(d_streams_got, d_streams_in, sbytes, hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_col_moe_tail_args tail_hc = {
            .down = &col,
            .shared_x = d_x,
            .latent_w = d_lat_w,
            .routed_x = d_routed,
            .latent_k = LAT_K,
            .tokens = tokens,
            .scratch = d_scratch,
            .streams = d_streams_got,
            .hc_mix = d_mix,
            .hc_write = d_write,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_moe_tail(&tail_hc, nullptr)));
        RF_CHECK(same_bytes(d_streams_got, d_streams_t1, sbytes));

        /* 4) col_gemv_moe_tail plain out (MTP path) matches down + latent_up */
        const struct rf_nemochonk_col_moe_tail_args tail_out = {
            .down = &col,
            .shared_x = d_x,
            .latent_w = d_lat_w,
            .routed_x = d_routed,
            .latent_k = LAT_K,
            .tokens = tokens,
            .scratch = d_scratch,
            .out = d_extra,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_moe_tail(&tail_out, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_lat_w, ROWS, LAT_K, d_routed, LAT_K, d_want,
                                                      ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_add(d_got, d_want, tokens * ROWS, d_want, nullptr)));
        check_col_close(d_extra, d_want, n_el, 1e-4, false, type, tokens);
    }

    expect_invalid(rf_nemochonk_col_q8_build(RF_Q6_K, d_down_w, ROWS, K, d_col_buf, &col, nullptr));
    expect_invalid(rf_nemochonk_col_q8_build(type, d_down_w, ROWS, 256, d_col_buf, &col, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_q8(&col, d_x, 0, d_scratch, nullptr, nullptr, nullptr,
                                            d_got, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_q8(&col, d_x, 1, d_scratch, d_streams_got, d_mix, d_write,
                                            d_got, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_moe_tail(nullptr, nullptr));

    release(d_extra);
    release(d_streams_t1);
    release(d_streams_want);
    release(d_streams_got);
    release(d_t1_ref);
    release(d_want);
    release(d_got);
    release(d_scratch);
    release(d_col_buf);
}

RF_TEST(col_gemv_sparse_matches_dense_and_is_batch_invariant)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 308,
        K = 1024,
        LAT_K = 128,
        STREAMS = 3
    };
    float *x = zalloc((size_t)RF_BATCH_MAX * K * sizeof(float));
    fill_sparse_relu2(x, RF_BATCH_MAX, K, 8901);
    float *d_x = upload(x, (size_t)RF_BATCH_MAX * K * sizeof(float));
    float *d_routed = random_device((size_t)RF_BATCH_MAX * LAT_K, 8902, 1.5f);
    float *d_streams = random_device((size_t)RF_BATCH_MAX * ROWS * STREAMS, 8903, 1.0f);
    uint16_t h_mix[STREAMS * STREAMS];
    uint64_t seed = 8904;
    for (size_t i = 0; i < (size_t)STREAMS * STREAMS; i++) {
        h_mix[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    uint16_t *d_mix = upload(h_mix, sizeof h_mix);
    float *d_write = random_device(STREAMS, 8905, 1.0f);
    uint8_t *d_q8 = random_q8_0(ROWS, K, 8906);
    uint8_t *d_q4 = random_q4_k(ROWS, K, 8907);
    uint8_t *d_lat = random_q8_0(ROWS, LAT_K, 8908);

    check_col_gemv_type(RF_Q8_0, d_q8, d_lat, d_x, d_routed, d_streams, d_mix, d_write, 1e-5);
    check_col_gemv_type(RF_Q4_K, d_q4, d_lat, d_x, d_routed, d_streams, d_mix, d_write, 5e-3);

    /* Lossless native ColQ4K (exact Q4_K math, < 1e-5 vs dense Q4_K, 0-ULP batch invariant). */
    void *d_c4_buf = upload(nullptr, rf_nemochonk_col_q4k_bytes(ROWS, K));
    float *d_c4_scratch = upload(nullptr, rf_nemochonk_col_q8_scratch_bytes(ROWS));
    float *d_c4_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_c4_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_c4_t1 = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    float *d_c4_s_got = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_c4_s_want = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_c4_s_t1 = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * STREAMS * sizeof(float));
    float *d_c4_extra = upload(nullptr, (size_t)RF_BATCH_MAX * ROWS * sizeof(float));
    struct rf_nemochonk_col_q4k col4 = {0};
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_q4k_build(d_q4, ROWS, K, d_c4_buf, &col4, nullptr)));
    for (uint32_t t = 0; t < RF_BATCH_MAX; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k(&col4, d_x + (size_t)t * K, 1,
                                                          d_c4_scratch, nullptr, nullptr, nullptr,
                                                          d_c4_t1 + (size_t)t * ROWS, nullptr)));
        const size_t s_one = (size_t)ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(d_c4_s_t1 + (size_t)t * ROWS * STREAMS,
                                          d_streams + (size_t)t * ROWS * STREAMS, s_one,
                                          hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_col_q4k_moe_tail_args t1_tail = {
            .down = &col4,
            .shared_x = d_x + (size_t)t * K,
            .latent_w = d_lat,
            .routed_x = d_routed + (size_t)t * LAT_K,
            .latent_k = LAT_K,
            .tokens = 1,
            .scratch = d_c4_scratch,
            .streams = d_c4_s_t1 + (size_t)t * ROWS * STREAMS,
            .hc_mix = d_mix,
            .hc_write = d_write,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k_moe_tail(&t1_tail, nullptr)));
    }
    const uint32_t c4_counts[] = {1, 2, 3, 4, 5, RF_BATCH_MAX};
    for (size_t ci = 0; ci < sizeof c4_counts / sizeof c4_counts[0]; ci++) {
        const uint32_t tokens = c4_counts[ci];
        const size_t n_el = (size_t)tokens * ROWS;
        const size_t bytes = n_el * sizeof(float);
        const size_t sbytes = (size_t)tokens * ROWS * STREAMS * sizeof(float);
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k(&col4, d_x, tokens, d_c4_scratch, nullptr,
                                                          nullptr, nullptr, d_c4_got, nullptr)));
        RF_CHECK(same_bytes(d_c4_got, d_c4_t1, bytes));
        const struct rf_q4_k_segment seg = {
            .weights = d_q4, .x = d_x, .y = d_c4_want, .rows = ROWS, .y_stride = ROWS};
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&seg, 1, K, tokens, nullptr)));
        check_col_close(d_c4_got, d_c4_want, n_el, 1e-5, true, RF_Q4_K, tokens);

        RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(d_c4_s_got, d_streams, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(
            RF_HIP_CHECK(hipMemcpy(d_c4_s_want, d_streams, sbytes, hipMemcpyDeviceToDevice)));
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k(
            &col4, d_x, tokens, d_c4_scratch, d_c4_s_got, d_mix, d_write, nullptr, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(
            rf_nemochonk_hc_write(d_c4_s_want, d_mix, d_write, d_c4_got, tokens * ROWS, nullptr)));
        RF_CHECK(same_bytes(d_c4_s_got, d_c4_s_want, sbytes));

        RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(d_c4_s_got, d_streams, sbytes, hipMemcpyDeviceToDevice)));
        const struct rf_nemochonk_col_q4k_moe_tail_args tail_hc = {
            .down = &col4,
            .shared_x = d_x,
            .latent_w = d_lat,
            .routed_x = d_routed,
            .latent_k = LAT_K,
            .tokens = tokens,
            .scratch = d_c4_scratch,
            .streams = d_c4_s_got,
            .hc_mix = d_mix,
            .hc_write = d_write,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k_moe_tail(&tail_hc, nullptr)));
        RF_CHECK(same_bytes(d_c4_s_got, d_c4_s_t1, sbytes));

        const struct rf_nemochonk_col_q4k_moe_tail_args tail_out = {
            .down = &col4,
            .shared_x = d_x,
            .latent_w = d_lat,
            .routed_x = d_routed,
            .latent_k = LAT_K,
            .tokens = tokens,
            .scratch = d_c4_scratch,
            .out = d_c4_extra,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k_moe_tail(&tail_out, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_tokens(d_lat, ROWS, LAT_K, d_routed, LAT_K,
                                                      d_c4_want, ROWS, tokens, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(rf_add(d_c4_got, d_c4_want, tokens * ROWS, d_c4_want, nullptr)));
        check_col_close(d_c4_extra, d_c4_want, n_el, 1e-4, false, RF_Q4_K, tokens);
    }
    expect_invalid(rf_nemochonk_col_q4k_build(d_q4, ROWS, 128, d_c4_buf, &col4, nullptr));
    expect_invalid(rf_nemochonk_col_q4k_build(d_q4, 306, K, d_c4_buf, &col4, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_q4k(&col4, d_x, 0, d_c4_scratch, nullptr, nullptr, nullptr,
                                             d_c4_got, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_q4k(&col4, d_x, 1, d_c4_scratch, d_c4_s_got, d_mix,
                                             d_write, d_c4_got, nullptr));
    expect_invalid(rf_nemochonk_col_gemv_q4k_moe_tail(nullptr, nullptr));
    release(d_c4_extra);
    release(d_c4_s_t1);
    release(d_c4_s_want);
    release(d_c4_s_got);
    release(d_c4_t1);
    release(d_c4_want);
    release(d_c4_got);
    release(d_c4_scratch);
    release(d_c4_buf);

    release(d_lat);
    release(d_q4);
    release(d_q8);
    release(d_write);
    release(d_mix);
    release(d_streams);
    release(d_routed);
    release(d_x);
    free(x);
}

static uint8_t *random_mxfp4(uint32_t experts, uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t stride = (size_t)rows * (k / 32u) * 17u;
    const size_t bytes = (size_t)experts * stride;
    uint8_t *host = zalloc(bytes);
    for (size_t i = 0; i < bytes; i++) {
        host[i] = (uint8_t)splitmix64(&seed);
    }
    for (size_t b = 0; b < bytes; b += 17u) {
        host[b] = (uint8_t)(120u + (host[b] % 10u));
    }
    uint8_t *dev = upload(host, bytes);
    free(host);
    return dev;
}

RF_TEST(mxfp4_paired_sparse_down_matches_raw_and_is_batch_invariant)
{
    require_gpu();
    enum : uint32_t {
        EXPERTS = 6,
        ROWS = 256, /* multiple of 128 */
        K = 2048,   /* multiple of 128 */
        PICKS = 12  /* covers group sizes 1, 2, 3, 5 + unused expert */
    };
    const size_t stride = (size_t)ROWS * (K / 32u) * 17u;
    uint8_t *d_raw = random_mxfp4(EXPERTS, ROWS, K, 9201);
    uint8_t *d_paired = upload(nullptr, (size_t)EXPERTS * stride);
    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_mxfp4_pair_repack(d_raw, d_paired, EXPERTS, ROWS, K, nullptr)));

    float *x = zalloc((size_t)PICKS * K * sizeof(float));
    fill_sparse_relu2(x, PICKS, K, 9202);
    float *d_x = upload(x, (size_t)PICKS * K * sizeof(float));
    uint16_t *d_x16 = upload(nullptr, (size_t)PICKS * K * sizeof(uint16_t));
    RF_REQUIRE(RF_HIP_CHECK(rf_to_f16(d_x, K, PICKS, K, d_x16, K, nullptr)));

    /* Group sizes: expert 0 -> 1, expert 1 -> 2, expert 2 -> 3, expert 3 -> 5, expert 4 -> 1. */
    const int32_t h_ids[PICKS] = {0, 1, 3, 2, 3, 1, 2, 3, 4, 3, 2, 3};
    int32_t *d_ids = upload(h_ids, sizeof h_ids);
    struct rf_moe_groups *d_groups = upload(nullptr, sizeof *d_groups);
    struct rf_moe_sorted *d_sorted = upload(nullptr, sizeof *d_sorted);
    RF_REQUIRE(RF_HIP_CHECK(rf_moe_group(d_ids, PICKS, d_groups, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_moe_sort(d_ids, PICKS, EXPERTS, d_sorted, nullptr)));

    float *d_got_single = upload(nullptr, (size_t)PICKS * ROWS * sizeof(float));
    float *d_got_grouped = upload(nullptr, (size_t)PICKS * ROWS * sizeof(float));
    float *d_want_raw = upload(nullptr, (size_t)PICKS * ROWS * sizeof(float));
    float *d_gemm_paired = upload(nullptr, (size_t)PICKS * ROWS * sizeof(float));
    float *d_gemm_raw = upload(nullptr, (size_t)PICKS * ROWS * sizeof(float));

    /* 1) Decode paired vs raw MXFP4 matvec (within FP rounding < 1e-5) */
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_down_paired(d_paired, stride, ROWS, K, d_ids, PICKS,
                                                         d_x, d_got_single, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_moe_matvec_mxfp4(d_raw, stride, ROWS, K, d_ids, PICKS, d_x, K, d_want_raw, nullptr)));
    const size_t n_el = (size_t)PICKS * ROWS;
    const size_t bytes = n_el * sizeof(float);
    {
        float *got = zalloc(bytes);
        float *want = zalloc(bytes);
        double *want_d = zalloc(n_el * sizeof(double));
        if (download(got, d_got_single, bytes) && download(want, d_want_raw, bytes)) {
            double sq = 0.0;
            for (size_t i = 0; i < n_el; i++) {
                want_d[i] = (double)want[i];
                sq += want_d[i] * want_d[i];
            }
            const double rms = sqrt(sq / (double)n_el);
            const double err = worst_error(got, want_d, n_el, rms > 1.0 ? rms : 1.0);
            if (!RF_CHECK(err < 1e-5)) {
                printf("    mxfp4_paired err=%g rms=%g\n", err, rms);
            }
        }
        free(want_d);
        free(want);
        free(got);
    }

    /* 2) Grouped paired vs single paired: 0-ULP bit-exact across group sizes 1, 2, 3, 5! */
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_down_paired_grouped(
        d_paired, stride, ROWS, K, d_groups, PICKS, d_x, d_got_grouped, nullptr)));
    RF_CHECK(same_bytes(d_got_grouped, d_got_single, bytes));

    /* 3) Prefill GEMM paired vs raw rf_moe_gemm_mxfp4: 0-ULP bit-exact! */
    RF_REQUIRE(RF_HIP_CHECK(rf_moe_gemm_mxfp4_paired(d_paired, stride, ROWS, K, d_sorted, PICKS,
                                                     d_x16, d_gemm_paired, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_moe_gemm_mxfp4(d_raw, stride, ROWS, K, d_sorted, PICKS, 1, d_x16, d_gemm_raw, nullptr)));
    RF_CHECK(same_bytes(d_gemm_paired, d_gemm_raw, bytes));

    /* 3b) Fused up + clamped ReLU^2 -> f16 matches separate rf_moe_gemm_mxfp4 + relu2 + to_f16 */
    uint16_t *d_fused16 = upload(nullptr, (size_t)PICKS * ROWS * sizeof(uint16_t));
    uint16_t *d_ref16 = upload(nullptr, (size_t)PICKS * ROWS * sizeof(uint16_t));
    RF_REQUIRE(RF_HIP_CHECK(rf_moe_gemm_mxfp4_relu2_f16(d_raw, stride, ROWS, K, d_sorted, PICKS, 1,
                                                        d_x16, 16.0f, d_fused16, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_relu2(d_gemm_raw, PICKS * ROWS, 16.0f, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_to_f16(d_gemm_raw, ROWS, PICKS, ROWS, d_ref16, ROWS, nullptr)));
    RF_CHECK(same_bytes(d_fused16, d_ref16, (size_t)PICKS * ROWS * sizeof(uint16_t)));
    expect_invalid(rf_moe_gemm_mxfp4_relu2_f16(d_raw, stride, ROWS, 64, d_sorted, PICKS, 1, d_x16,
                                               16.0f, d_fused16, nullptr));
    expect_invalid(rf_moe_gemm_mxfp4_relu2_f16(d_raw, stride, ROWS, K, d_sorted, PICKS, 1, d_x16,
                                               0.0f, d_fused16, nullptr));
    release(d_ref16);
    release(d_fused16);

    /* 3c) Multi-tile rf_moe_sort (> 16384 picks) preserves exact per-expert pick order */
    enum : uint32_t {
        BIG_PICKS = 20480,
        BIG_EXPERTS = 512
    };
    int32_t *big_ids = zalloc((size_t)BIG_PICKS * sizeof(int32_t));
    uint64_t bseed = 9401;
    for (uint32_t i = 0; i < BIG_PICKS; i++) {
        big_ids[i] = (int32_t)(splitmix64(&bseed) % BIG_EXPERTS);
    }
    int32_t *d_big_ids = upload(big_ids, (size_t)BIG_PICKS * sizeof(int32_t));
    struct rf_moe_sorted *h_big = zalloc(sizeof *h_big);
    if (RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_big_ids, BIG_PICKS, BIG_EXPERTS, d_sorted, nullptr))) &&
        download(h_big, d_sorted, sizeof *h_big)) {
        uint32_t seen = 0;
        for (uint32_t ti = 0; ti < h_big->n_tiles; ti++) {
            const uint32_t ex = h_big->tile_expert[ti];
            const uint32_t st = h_big->tile_start[ti];
            const uint32_t cnt = h_big->tile_count[ti];
            RF_CHECK(ex < BIG_EXPERTS && cnt > 0 && cnt <= RF_MOE_TILE);
            for (uint32_t j = 0; j < cnt; j++) {
                const uint32_t p = h_big->pick[st + j];
                RF_CHECK(p < BIG_PICKS && big_ids[p] == (int32_t)ex);
                if (j > 0) {
                    RF_CHECK(h_big->pick[st + j - 1u] < p);
                }
            }
            seen += cnt;
        }
        RF_CHECK_UINT_EQ(seen, BIG_PICKS);
    }
    free(h_big);
    release(d_big_ids);
    free(big_ids);

    /* 4) Invalid argument checks */
    expect_invalid(rf_nemochonk_mxfp4_pair_repack(d_raw, d_raw, EXPERTS, ROWS, K, nullptr));
    expect_invalid(rf_nemochonk_mxfp4_pair_repack(d_raw, d_paired, EXPERTS, 64, K, nullptr));
    expect_invalid(rf_nemochonk_moe_down_paired(d_paired, stride, 64, K, d_ids, PICKS, d_x,
                                                d_got_single, nullptr));
    expect_invalid(rf_nemochonk_moe_down_paired_grouped(d_paired, stride, ROWS, 64, d_groups, PICKS,
                                                        d_x, d_got_grouped, nullptr));
    expect_invalid(rf_moe_gemm_mxfp4_paired(d_paired, stride, ROWS, 64, d_sorted, PICKS, d_x16,
                                            d_gemm_paired, nullptr));

    release(d_gemm_raw);
    release(d_gemm_paired);
    release(d_want_raw);
    release(d_got_grouped);
    release(d_got_single);
    release(d_sorted);
    release(d_groups);
    release(d_ids);
    release(d_x16);
    release(d_x);
    free(x);
    release(d_paired);
    release(d_raw);
}

static uint32_t argmax_row(const float *row, uint32_t rows)
{
    uint32_t best = 0;
    for (uint32_t i = 1; i < rows; i++) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return best;
}

static void verify_sign_topk(const float *want, const int32_t *got_ids, const float *got_vals,
                             uint32_t out_rows, uint32_t rows, uint32_t topk)
{
    for (uint32_t r = 0; r < out_rows; r++) {
        const float *wr = want + (size_t)r * rows;
        const uint32_t best_w = argmax_row(wr, rows);
        if (topk == 1u) {
            RF_CHECK_INT_EQ(got_ids[r], (int32_t)best_w);
            RF_CHECK(got_vals[r] > 0.0f && got_vals[r] <= 1.0f);
            continue;
        }
        const int32_t *ir = got_ids + (size_t)r * topk;
        const float *vr = got_vals + (size_t)r * topk;
        RF_CHECK_INT_EQ(ir[0], (int32_t)best_w);
        for (uint32_t j = 0; j < topk; j++) {
            RF_CHECK(ir[j] >= 0 && ir[j] < (int32_t)rows);
            RF_CHECK_MEM_EQ(&vr[j], &wr[ir[j]], sizeof(float));
            if (j > 0) {
                RF_CHECK(vr[j - 1] >= vr[j]);
            }
        }
    }
}

static void check_sign_head_type(enum rf_qtype type, const uint8_t *h_w, const uint8_t *d_w)
{
    enum : uint32_t {
        ROWS = 4096,
        K = 3072,
        TOPK = 16
    };
    /* Realistic peaked hidden states aligned with rows 77 and 3901 plus noise. */
    float *x = zalloc((size_t)2u * K * sizeof(float));
    float *row_buf = zalloc((size_t)K * sizeof(float));
    fill(x, (size_t)2u * K, 9301, 0.25f);
    const uint32_t planted[2] = {77u, 3901u};
    bool ok = true;
    for (uint32_t r = 0; ok && r < 2u; r++) {
        ok = RF_CHECK(rf_dequantize_row(type, h_w, planted[r], K, row_buf));
        for (uint32_t c = 0; ok && c < K; c++) {
            x[(size_t)r * K + c] += row_buf[c];
        }
    }
    float *d_x = upload(x, (size_t)2u * K * sizeof(float));

    void *d_table = upload(nullptr, rf_nemochonk_sign_head_bytes(ROWS));
    void *d_scratch = upload(nullptr, rf_nemochonk_sign_shortlist_scratch_bytes());
    int32_t *d_ids = upload(nullptr, (size_t)2u * TOPK * sizeof(int32_t));
    float *d_vals = upload(nullptr, (size_t)2u * TOPK * sizeof(float));
    float *d_want = upload(nullptr, (size_t)2u * ROWS * sizeof(float));
    float *want = zalloc((size_t)2u * ROWS * sizeof(float));
    int32_t got_ids[2u * TOPK] = {0};
    float got_vals[2u * TOPK] = {0};

    struct rf_nemochonk_sign_head head = {0};
    const hipError_t ref_err =
        type == RF_Q6_K ? rf_matvec_q6_k_tokens(d_w, ROWS, K, d_x, K, d_want, ROWS, 2u, nullptr)
                        : rf_matvec_q8_0_tokens(d_w, ROWS, K, d_x, K, d_want, ROWS, 2u, nullptr);
    ok = ok &&
         RF_CHECK(RF_HIP_CHECK(
             rf_nemochonk_sign_head_build(type, d_w, ROWS, K, d_table, &head, nullptr))) &&
         RF_CHECK(RF_HIP_CHECK(ref_err)) &&
         download(want, d_want, (size_t)2u * ROWS * sizeof(float));

    const uint32_t row_counts[] = {1u, 2u};
    const uint32_t topks[] = {1u, TOPK};
    for (size_t ri = 0; ok && ri < 2u; ri++) {
        const uint32_t out_rows = row_counts[ri];
        for (size_t ki = 0; ok && ki < 2u; ki++) {
            const uint32_t topk = topks[ki];
            ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_sign_shortlist_head(
                     type, d_w, &head, d_x, out_rows, topk, d_scratch, d_ids, d_vals, nullptr))) &&
                 download(got_ids, d_ids, (size_t)out_rows * topk * sizeof(int32_t)) &&
                 download(got_vals, d_vals, (size_t)out_rows * topk * sizeof(float));
            if (ok) {
                verify_sign_topk(want, got_ids, got_vals, out_rows, ROWS, topk);
            }
        }
    }

    expect_invalid(rf_nemochonk_sign_head_build(RF_Q4_K, d_w, ROWS, K, d_table, &head, nullptr));
    expect_invalid(rf_nemochonk_sign_head_build(type, d_w, ROWS, 1024, d_table, &head, nullptr));
    expect_invalid(rf_nemochonk_sign_shortlist_head(type, d_w, &head, d_x, 0, TOPK, d_scratch,
                                                    d_ids, d_vals, nullptr));
    expect_invalid(rf_nemochonk_sign_shortlist_head(type, d_w, &head, d_x, 3, TOPK, d_scratch,
                                                    d_ids, d_vals, nullptr));
    expect_invalid(rf_nemochonk_sign_shortlist_head(type, d_w, &head, d_x, 1, 0, d_scratch, d_ids,
                                                    d_vals, nullptr));

    free(want);
    release(d_want);
    release(d_vals);
    release(d_ids);
    release(d_scratch);
    release(d_table);
    release(d_x);
    free(row_buf);
    free(x);
}

RF_TEST(sign_shortlist_head_finds_exact_top_candidates_q6_k_and_q8_0)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 4096,
        K = 3072
    };
    const size_t q6_bytes = (size_t)ROWS * rf_qtype_row_bytes(RF_Q6_K, K);
    const size_t q8_bytes = (size_t)ROWS * rf_qtype_row_bytes(RF_Q8_0, K);
    uint8_t *d_q6 = random_q6_k(ROWS, K, 9302);
    uint8_t *d_q8 = random_q8_0(ROWS, K, 9303);
    uint8_t *h_q6 = zalloc(q6_bytes);
    uint8_t *h_q8 = zalloc(q8_bytes);
    if (RF_CHECK(download(h_q6, d_q6, q6_bytes)) && RF_CHECK(download(h_q8, d_q8, q8_bytes))) {
        check_sign_head_type(RF_Q6_K, h_q6, d_q6);
        check_sign_head_type(RF_Q8_0, h_q8, d_q8);
    }

    free(h_q8);
    free(h_q6);
    release(d_q8);
    release(d_q6);
}

static void check_up_screen_errors(const float *got, const float *want, size_t n_el,
                                   bool require_exact)
{
    double *want_d = calloc(n_el, sizeof *want_d);
    if (want_d == nullptr) {
        RF_CHECK(false);
        return;
    }
    double sq = 0.0;
    size_t nonzero = 0;
    size_t zeroed = 0;
    for (size_t i = 0; i < n_el; i++) {
        want_d[i] = (double)want[i];
        sq += want_d[i] * want_d[i];
        if (got[i] != 0.0f) {
            nonzero++;
        } else {
            zeroed++;
        }
    }
    const double rms = sqrt(sq / (double)n_el);
    const double scale = rms > 1.0 ? rms : 1.0;
    if (require_exact) {
        const double err = worst_error(got, want_d, n_el, scale);
        RF_CHECK(err < 1e-5);
    } else {
        double worst_nz = 0.0;
        for (size_t i = 0; i < n_el; i++) {
            if (got[i] != 0.0f) {
                const double e = fabs((double)got[i] - want_d[i]) / scale;
                worst_nz = e > worst_nz ? e : worst_nz;
            }
        }
        RF_CHECK(nonzero > 0 && zeroed > 0);
        RF_CHECK(worst_nz < 1e-5);
    }
    free(want_d);
}

RF_TEST(up_screen_matches_exact_and_is_batch_invariant)
{
    require_gpu();
    enum : uint32_t {
        EXPERTS = 6,
        ROWS = 512,
        K = 768,
        TOKENS = 5,
        N_USED = 4,
        PICKS = TOKENS * N_USED,
    };
    const size_t stride = (size_t)ROWS * (K / 32u) * 17u;
    uint8_t *d_raw = random_mxfp4(EXPERTS, ROWS, K, 9501);
    void *d_table = upload(nullptr, rf_nemochonk_up_screen_bytes(EXPERTS, ROWS));
    void *d_scratch = upload(nullptr, rf_nemochonk_up_screen_scratch_bytes(PICKS, ROWS));
    struct rf_nemochonk_up_screen screen = {0};
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_up_screen_build(d_raw, stride, EXPERTS, ROWS, K, d_table, &screen, nullptr)));

    float *x = zalloc((size_t)TOKENS * K * sizeof(float));
    fill(x, (size_t)TOKENS * K, 9502, 0.5f);
    float *d_x = upload(x, (size_t)TOKENS * K * sizeof(float));

    /* Distinct group sizes across 5 tokens x 4 picks (expert 5 unused). */
    const int32_t h_ids[PICKS] = {
        0, 1, 2, 3, /* tok 0 */
        1, 2, 3, 4, /* tok 1 */
        2, 3, 4, 0, /* tok 2 */
        3, 4, 1, 2, /* tok 3 */
        3, 0, 2, 4, /* tok 4 */
    };
    int32_t *d_ids = upload(h_ids, sizeof h_ids);
    struct rf_moe_groups *d_groups = upload(nullptr, sizeof *d_groups);
    RF_REQUIRE(RF_HIP_CHECK(rf_moe_group(d_ids, PICKS, d_groups, nullptr)));

    const size_t n_el = (size_t)PICKS * ROWS;
    const size_t out_bytes = n_el * sizeof(float);
    float *d_want = upload(nullptr, out_bytes);
    float *d_single = upload(nullptr, out_bytes);
    float *d_grouped = upload(nullptr, out_bytes);
    for (uint32_t t = 0; t < TOKENS; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_moe_matvec_mxfp4_relu2(
            d_raw, stride, ROWS, K, d_ids + (size_t)t * N_USED, N_USED, d_x + (size_t)t * K, 0,
            16.0f, d_want + (size_t)t * N_USED * ROWS, nullptr)));
    }

    /* 1) Exact mode (all rows pass): matches raw rf_moe_matvec_mxfp4_relu2 and is bit-identical. */
    struct rf_nemochonk_up_screen_args args = {
        .raw = d_raw,
        .expert_stride = stride,
        .screen = &screen,
        .x = d_x,
        .tokens = TOKENS,
        .n_used = N_USED,
        .z1 = 1e20f,
        .z2 = 1e20f,
        .tau = -1e20f,
        .relu_limit = 16.0f,
        .scratch = d_scratch,
        .y = d_grouped,
    };
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_up_screened_grouped(&args, d_groups, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        struct rf_nemochonk_up_screen_args sargs = args;
        sargs.x = d_x + (size_t)t * K;
        sargs.tokens = 1;
        sargs.y = d_single + (size_t)t * N_USED * ROWS;
        RF_REQUIRE(RF_HIP_CHECK(
            rf_nemochonk_moe_up_screened(&sargs, d_ids + (size_t)t * N_USED, nullptr)));
    }
    RF_CHECK(same_bytes(d_grouped, d_single, out_bytes));

    float *got = zalloc(out_bytes);
    float *want = zalloc(out_bytes);
    if (download(got, d_grouped, out_bytes) && download(want, d_want, out_bytes)) {
        check_up_screen_errors(got, want, n_el, true);
    }

    /* 2) Screened mode (production thresholds): 0-ULP batch invariance + exact on survivors. */
    args.z1 = 1.2f;
    args.z2 = 1.2f;
    args.tau = 0.25f;
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_up_screened_grouped(&args, d_groups, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        struct rf_nemochonk_up_screen_args sargs = args;
        sargs.x = d_x + (size_t)t * K;
        sargs.tokens = 1;
        sargs.y = d_single + (size_t)t * N_USED * ROWS;
        RF_REQUIRE(RF_HIP_CHECK(
            rf_nemochonk_moe_up_screened(&sargs, d_ids + (size_t)t * N_USED, nullptr)));
    }
    RF_CHECK(same_bytes(d_grouped, d_single, out_bytes));
    if (download(got, d_grouped, out_bytes)) {
        check_up_screen_errors(got, want, n_el, false);
    }

    /* 3) Invalid argument checks. */
    expect_invalid(
        rf_nemochonk_up_screen_build(d_raw, stride, EXPERTS, 128, K, d_table, &screen, nullptr));
    expect_invalid(
        rf_nemochonk_up_screen_build(d_raw, stride, EXPERTS, ROWS, 512, d_table, &screen, nullptr));
    struct rf_nemochonk_up_screen_args bad = args;
    bad.tokens = 2;
    expect_invalid(rf_nemochonk_moe_up_screened(&bad, d_ids, nullptr));
    bad.tokens = 0;
    expect_invalid(rf_nemochonk_moe_up_screened_grouped(&bad, d_groups, nullptr));
    bad = args;
    bad.relu_limit = 0.0f;
    expect_invalid(rf_nemochonk_moe_up_screened_grouped(&bad, d_groups, nullptr));
    bad = args;
    bad.tau = NAN;
    expect_invalid(rf_nemochonk_moe_up_screened_grouped(&bad, d_groups, nullptr));

    free(want);
    free(got);
    release(d_grouped);
    release(d_single);
    release(d_want);
    release(d_groups);
    release(d_ids);
    release(d_x);
    free(x);
    release(d_scratch);
    release(d_table);
    release(d_raw);
}

RF_TEST(wide_moe_group_up_screen_and_down_paired_are_bit_invariant_at_t16)
{
    require_gpu();
    enum : uint32_t {
        EXPERTS = 16,
        UP_ROWS = 256,
        LATENT = 768,
        DOWN_K = 256,
        TOKENS = RF_NEMOCHONK_BATCH_MAX,
        N_USED = 10,
        PICKS = TOKENS * N_USED,
    };
    static_assert(PICKS + 0 == RF_NEMOCHONK_MOE_MAX_PICKS + 0);
    const size_t up_stride = (size_t)UP_ROWS * (LATENT / 32u) * 17u;
    const size_t down_stride = (size_t)LATENT * (DOWN_K / 32u) * 17u;

    uint8_t *d_up_raw = random_mxfp4(EXPERTS, UP_ROWS, LATENT, 9601);
    uint8_t *d_down_raw = random_mxfp4(EXPERTS, LATENT, DOWN_K, 9602);
    uint8_t *d_down_paired = upload(nullptr, (size_t)EXPERTS * down_stride);
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_mxfp4_pair_repack(d_down_raw, d_down_paired, EXPERTS,
                                                           LATENT, DOWN_K, nullptr)));

    void *d_table = upload(nullptr, rf_nemochonk_up_screen_bytes(EXPERTS, UP_ROWS));
    void *d_scratch = upload(nullptr, rf_nemochonk_up_screen_scratch_bytes(PICKS, UP_ROWS));
    struct rf_nemochonk_up_screen screen = {0};
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_up_screen_build(d_up_raw, up_stride, EXPERTS, UP_ROWS,
                                                         LATENT, d_table, &screen, nullptr)));

    /* Populate 160 picks across all 3 uint64 bitmask words (0..63, 64..127, 128..159),
     * covering single-pick, 2-pick, and multi-pick experts. */
    int32_t h_ids[PICKS];
    for (uint32_t t = 0; t < TOKENS; t++) {
        for (uint32_t j = 0; j < N_USED; j++) {
            h_ids[t * N_USED + j] = (int32_t)((t * 3u + j) % EXPERTS);
        }
    }
    int32_t *d_ids = upload(h_ids, sizeof h_ids);
    struct rf_nemochonk_moe_groups *d_wide = upload(nullptr, sizeof *d_wide);
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_group(d_ids, PICKS, d_wide, nullptr)));

    float *x_up = zalloc((size_t)TOKENS * LATENT * sizeof(float));
    fill(x_up, (size_t)TOKENS * LATENT, 9603, 0.5f);
    float *d_x_up = upload(x_up, (size_t)TOKENS * LATENT * sizeof(float));

    const size_t up_bytes = (size_t)PICKS * UP_ROWS * sizeof(float);
    float *d_up_wide = upload(nullptr, up_bytes);
    float *d_up_single = upload(nullptr, up_bytes);
    const struct rf_nemochonk_up_screen_args args = {
        .raw = d_up_raw,
        .expert_stride = up_stride,
        .screen = &screen,
        .x = d_x_up,
        .tokens = TOKENS,
        .n_used = N_USED,
        .z1 = 1.2f,
        .z2 = 1.2f,
        .tau = 0.25f,
        .relu_limit = 16.0f,
        .scratch = d_scratch,
        .y = d_up_wide,
    };
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_up_screened_wide(&args, d_wide, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        struct rf_nemochonk_up_screen_args sargs = args;
        sargs.x = d_x_up + (size_t)t * LATENT;
        sargs.tokens = 1;
        sargs.y = d_up_single + (size_t)t * N_USED * UP_ROWS;
        RF_REQUIRE(RF_HIP_CHECK(
            rf_nemochonk_moe_up_screened(&sargs, d_ids + (size_t)t * N_USED, nullptr)));
    }
    RF_CHECK(same_bytes(d_up_wide, d_up_single, up_bytes));

    const size_t down_bytes = (size_t)PICKS * LATENT * sizeof(float);
    float *d_down_wide = upload(nullptr, down_bytes);
    float *d_down_single = upload(nullptr, down_bytes);
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_down_paired_wide(d_down_paired, down_stride, LATENT,
                                                              DOWN_K, d_wide, PICKS, d_up_wide,
                                                              d_down_wide, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_down_paired(
            d_down_paired, down_stride, LATENT, DOWN_K, d_ids + (size_t)t * N_USED, N_USED,
            d_up_single + (size_t)t * N_USED * DOWN_K, d_down_single + (size_t)t * N_USED * LATENT,
            nullptr)));
    }
    RF_CHECK(same_bytes(d_down_wide, d_down_single, down_bytes));

    expect_invalid(rf_nemochonk_moe_group(d_ids, RF_NEMOCHONK_MOE_MAX_PICKS + 1u, d_wide, nullptr));
    expect_invalid(rf_nemochonk_moe_down_paired_wide(d_down_paired, down_stride, LATENT, DOWN_K,
                                                     d_wide, RF_NEMOCHONK_MOE_MAX_PICKS + 1u,
                                                     d_up_wide, d_down_wide, nullptr));
    struct rf_nemochonk_up_screen_args bad = args;
    bad.tokens = RF_NEMOCHONK_BATCH_MAX + 1u;
    expect_invalid(rf_nemochonk_moe_up_screened_wide(&bad, d_wide, nullptr));

    release(d_down_single);
    release(d_down_wide);
    release(d_up_single);
    release(d_up_wide);
    release(d_x_up);
    free(x_up);
    release(d_wide);
    release(d_ids);
    release(d_scratch);
    release(d_table);
    release(d_down_paired);
    release(d_down_raw);
    release(d_up_raw);
}

static long q3a_clamp_round(float v, float scale, long hi)
{
    if (scale <= 0.0f) {
        return 0L;
    }
    const long r = lrintf(v / scale);
    if (r < 0L) {
        return 0L;
    }
    return r > hi ? hi : r;
}

static void q3a_sub_range(const float *sub, float *sc_out, float *mn_out)
{
    float lo = 0.0f;
    float hi = 0.0f;
    for (uint32_t i = 0; i < 32; i++) {
        if (sub[i] < lo) {
            lo = sub[i];
        }
        if (sub[i] > hi) {
            hi = sub[i];
        }
    }
    *sc_out = (hi - lo) * (1.0f / 7.0f);
    *mn_out = -lo;
}

static void q3a_ref_quant_256(float v[256])
{
    float sc[8];
    float mn[8];
    float max_sc = 0.0f;
    float max_mn = 0.0f;
    for (uint32_t sb = 0; sb < 8; sb++) {
        q3a_sub_range(v + (size_t)sb * 32u, &sc[sb], &mn[sb]);
        max_sc = fmaxf(max_sc, sc[sb]);
        max_mn = fmaxf(max_mn, mn[sb]);
    }
    const float d = rf_half_to_float(rf_float_to_half(max_sc * (1.0f / 63.0f)));
    const float dmin = rf_half_to_float(rf_float_to_half(max_mn * (1.0f / 63.0f)));
    for (uint32_t sb = 0; sb < 8; sb++) {
        const long qs = q3a_clamp_round(sc[sb], d, 63L);
        const long qm = q3a_clamp_round(mn[sb], dmin, 63L);
        const float eff_s = d * (float)qs;
        const float eff_m = dmin * (float)qm;
        for (uint32_t i = 0; i < 32; i++) {
            const long q = q3a_clamp_round(v[sb * 32u + i] + eff_m, eff_s, 7L);
            v[sb * 32u + i] = eff_s * (float)q - eff_m;
        }
    }
}

static void check_q3a_source(enum rf_qtype src_type, const uint8_t *d_src, const float *d_x,
                             uint32_t rows0, uint32_t rows1, uint32_t k)
{
    const uint32_t total_rows = rows0 + rows1;
    const size_t q3_bytes = rf_nemochonk_q3a_bytes(total_rows, k);
    uint8_t *d_q3 = upload(nullptr, q3_bytes);
    void *d_scratch = upload(nullptr, rf_nemochonk_q3a_scratch_bytes(RF_NEMOCHONK_BATCH_MAX, k));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_build(src_type, d_src, total_rows, k, d_q3, nullptr)));

    const size_t y_stride = total_rows;
    const size_t y_bytes = (size_t)RF_NEMOCHONK_BATCH_MAX * y_stride * sizeof(float);
    float *d_y_t1 = upload(nullptr, y_bytes);
    float *d_y_batch = upload(nullptr, y_bytes);

    const uint8_t *d_q3_1 = d_q3 + rf_nemochonk_q3a_bytes(rows0, k);
    for (uint32_t t = 0; t < RF_NEMOCHONK_BATCH_MAX; t++) {
        const struct rf_nemochonk_q3a_segment segs[2] = {
            {d_q3, d_y_t1 + (size_t)t * y_stride, y_stride, rows0},
            {d_q3_1, d_y_t1 + (size_t)t * y_stride + rows0, y_stride, rows1},
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_gdp_tokens(
            segs, 2, nullptr, 0, k, d_x + (size_t)t * k, k, 1, d_scratch, false, nullptr)));
    }

    /* Check Q3_A output matches exact CPU Q3_A quantize+dequantize with f16 x (< 1e-4). */
    const size_t src_bytes = (size_t)total_rows * rf_qtype_row_bytes(src_type, k);
    uint8_t *h_src = zalloc(src_bytes);
    float *h_x = zalloc((size_t)RF_NEMOCHONK_BATCH_MAX * k * sizeof(float));
    float *h_row = zalloc(k * sizeof(float));
    float *h_y = zalloc(y_bytes);
    const bool copied =
        RF_HIP_CHECK(hipMemcpy(h_src, d_src, src_bytes, hipMemcpyDeviceToHost)) &&
        RF_HIP_CHECK(hipMemcpy(h_x, d_x, (size_t)RF_NEMOCHONK_BATCH_MAX * k * sizeof(float),
                               hipMemcpyDeviceToHost)) &&
        RF_HIP_CHECK(hipMemcpy(h_y, d_y_t1, y_bytes, hipMemcpyDeviceToHost));
    double err2 = 0.0;
    double ref2 = 0.0;
    bool deq_ok = copied;
    for (uint32_t r = 0; r < total_rows && deq_ok; r++) {
        deq_ok = rf_dequantize_row(src_type, h_src, r, k, h_row);
        for (uint32_t b = 0; b < k / 256u; b++) {
            q3a_ref_quant_256(h_row + (size_t)b * 256u);
        }
        double dot = 0.0;
        for (uint32_t j = 0; j < k; j++) {
            const float xh = rf_half_to_float(rf_float_to_half(h_x[j]));
            dot += (double)h_row[j] * (double)xh;
        }
        const double diff = (double)h_y[r] - dot;
        err2 += diff * diff;
        ref2 += dot * dot;
    }
    free(h_y);
    free(h_row);
    free(h_x);
    free(h_src);
    RF_REQUIRE(deq_ok);
    const double rel_rms = sqrt(err2 / (ref2 + 1e-12));
    RF_CHECK(rel_rms < 1e-4);

    /* Check 0-ULP bit-invariance across T = 1..8 and wide T = 12, 16. */
    const uint32_t counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, RF_NEMOCHONK_BATCH_MAX};
    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t n = counts[ci];
        const struct rf_nemochonk_q3a_segment segs[2] = {
            {d_q3, d_y_batch, y_stride, rows0},
            {d_q3_1, d_y_batch + rows0, y_stride, rows1},
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_gdp_tokens(segs, 2, nullptr, 0, k, d_x, k, n,
                                                            d_scratch, false, nullptr)));
        RF_CHECK(same_bytes(d_y_batch, d_y_t1, (size_t)n * y_stride * sizeof(float)));
    }

    release(d_y_batch);
    release(d_y_t1);
    release(d_scratch);
    release(d_q3);
}

RF_TEST(q3a_build_and_segments_match_reference_and_are_bit_invariant)
{
    require_gpu();
    enum : uint32_t {
        ROWS0 = 73,
        ROWS1 = 61,
        TOTAL = ROWS0 + ROWS1,
        K = 768
    };
    float *d_x = random_device((size_t)RF_NEMOCHONK_BATCH_MAX * K, 9101, 1.0f);
    uint8_t *d_q4 = random_q4_k(TOTAL, K, 9102);
    uint8_t *d_q8 = random_q8_0(TOTAL, K, 9103);

    check_q3a_source(RF_Q4_K, d_q4, d_x, ROWS0, ROWS1, K);
    check_q3a_source(RF_Q8_0, d_q8, d_x, ROWS0, ROWS1, K);

    uint8_t *d_q3 = upload(nullptr, rf_nemochonk_q3a_bytes(TOTAL, K));
    void *d_scratch = upload(nullptr, rf_nemochonk_q3a_scratch_bytes(RF_NEMOCHONK_BATCH_MAX, K));
    float *d_y = upload(nullptr, (size_t)TOTAL * sizeof(float));
    const struct rf_nemochonk_q3a_segment good = {d_q3, d_y, TOTAL, TOTAL};

    expect_invalid(rf_nemochonk_q3a_build(RF_Q6_K, d_q4, TOTAL, K, d_q3, nullptr));
    expect_invalid(rf_nemochonk_q3a_build(RF_Q4_K, d_q4, TOTAL, 128, d_q3, nullptr));
    expect_invalid(rf_nemochonk_q3a_build(RF_Q4_K, nullptr, TOTAL, K, d_q3, nullptr));
    expect_invalid(
        rf_nemochonk_q3a_gdp_tokens(&good, 0, nullptr, 0, K, d_x, K, 1, d_scratch, false, nullptr));
    expect_invalid(rf_nemochonk_q3a_gdp_tokens(&good, RF_NEMOCHONK_Q3A_SEGMENTS_MAX + 1u, nullptr,
                                               0, K, d_x, K, 1, d_scratch, false, nullptr));
    expect_invalid(
        rf_nemochonk_q3a_gdp_tokens(&good, 1, nullptr, 0, K, d_x, K, 0, d_scratch, false, nullptr));
    expect_invalid(rf_nemochonk_q3a_gdp_tokens(
        &good, 1, nullptr, 0, K, d_x, K, RF_NEMOCHONK_BATCH_MAX + 1u, d_scratch, false, nullptr));
    expect_invalid(rf_nemochonk_q3a_gdp_tokens(&good, 1, nullptr, 0, 128, d_x, 128, 1, d_scratch,
                                               false, nullptr));

    release(d_y);
    release(d_scratch);
    release(d_q3);
    release(d_q8);
    release(d_q4);
    release(d_x);
}

RF_TEST(fused_hc_q3a_gdp_is_bit_exact)
{
    require_gpu();
    enum : uint32_t {
        N = 512,
        TOKENS = 5,
        Q3_ROWS = 48,
        Q8_R0 = 8,
        Q8_R1 = 24
    };
    const float eps = 1e-5f;
    float *d_streams = random_device((size_t)TOKENS * 3 * N, 9201, 1.0f);

    float *d_rw0 = random_device(3, 9202, 1.0f);
    float *d_rw1 = random_device(3, 9203, 1.0f);
    float *d_rn0 = random_device(N, 9204, 1.0f);
    float *d_rn1 = random_device(N, 9205, 1.0f);
    float *d_y0_ref = upload(nullptr, (size_t)TOKENS * N * sizeof(float));
    float *d_y1_ref = upload(nullptr, (size_t)TOKENS * N * sizeof(float));
    float *d_y0_got = upload(nullptr, (size_t)TOKENS * N * sizeof(float));
    float *d_y1_got = upload(nullptr, (size_t)TOKENS * N * sizeof(float));

    const struct rf_nemochonk_read r_ref[2] = {{d_rw0, d_rn0, d_y0_ref}, {d_rw1, d_rn1, d_y1_ref}};
    const struct rf_nemochonk_read r_got[2] = {{d_rw0, d_rn0, d_y0_got}, {d_rw1, d_rn1, d_y1_got}};
    void *d_sc_ref = upload(nullptr, rf_nemochonk_q3a_scratch_bytes(TOKENS, N));
    void *d_sc_got = upload(nullptr, rf_nemochonk_q3a_scratch_bytes(TOKENS, N));
    uint8_t *d_q4 = random_q4_k(Q3_ROWS, N, 9206);
    uint8_t *d_q3 = upload(nullptr, rf_nemochonk_q3a_bytes(Q3_ROWS, N));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_build(RF_Q4_K, d_q4, Q3_ROWS, N, d_q3, nullptr)));
    uint8_t *d_q8_0 = random_q8_0(Q8_R0, N, 9207);
    uint8_t *d_q8_1 = random_q8_0(Q8_R1, N, 9208);

    float *d_q3_ref = upload(nullptr, (size_t)TOKENS * Q3_ROWS * sizeof(float));
    float *d_q3_got = upload(nullptr, (size_t)TOKENS * Q3_ROWS * sizeof(float));
    float *d_ab_ref = upload(nullptr, (size_t)TOKENS * (Q8_R0 + Q8_R1) * sizeof(float));
    float *d_ab_got = upload(nullptr, (size_t)TOKENS * (Q8_R0 + Q8_R1) * sizeof(float));

    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_hc_read_norm(d_streams, N, TOKENS, eps, r_ref, 2, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_hc_read_norm_q3a(d_streams, N, TOKENS, eps, r_got, 2, d_sc_got, nullptr)));
    RF_CHECK(same_bytes(d_y0_got, d_y0_ref, (size_t)TOKENS * N * sizeof(float)));
    RF_CHECK(same_bytes(d_y1_got, d_y1_ref, (size_t)TOKENS * N * sizeof(float)));

    const struct rf_nemochonk_q3a_segment q3_ref_s = {d_q3, d_q3_ref, Q3_ROWS, Q3_ROWS};
    const struct rf_nemochonk_q3a_segment q3_got_s = {d_q3, d_q3_got, Q3_ROWS, Q3_ROWS};
    const struct rf_matvec_segment q8_ref_s[2] = {
        {d_q8_0, Q8_R0, d_ab_ref, Q8_R0 + Q8_R1},
        {d_q8_1, Q8_R1, d_ab_ref + Q8_R0, Q8_R0 + Q8_R1},
    };
    const struct rf_matvec_segment q8_got_s[2] = {
        {d_q8_0, Q8_R0, d_ab_got, Q8_R0 + Q8_R1},
        {d_q8_1, Q8_R1, d_ab_got + Q8_R0, Q8_R0 + Q8_R1},
    };
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_gdp_tokens(&q3_ref_s, 1, nullptr, 0, N, d_y0_ref, N,
                                                        TOKENS, d_sc_ref, false, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_matvec_q8_0_segments(q8_ref_s, 2, N, d_y0_ref, N, TOKENS, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_q3a_gdp_tokens(&q3_got_s, 1, q8_got_s, 2, N, d_y0_got, N,
                                                        TOKENS, d_sc_got, true, nullptr)));
    RF_CHECK(same_bytes(d_q3_got, d_q3_ref, (size_t)TOKENS * Q3_ROWS * sizeof(float)));
    RF_CHECK(same_bytes(d_ab_got, d_ab_ref, (size_t)TOKENS * (Q8_R0 + Q8_R1) * sizeof(float)));

    release(d_ab_got);
    release(d_ab_ref);
    release(d_q3_got);
    release(d_q3_ref);
    release(d_q8_1);
    release(d_q8_0);
    release(d_q3);
    release(d_q4);
    release(d_sc_got);
    release(d_sc_ref);
    release(d_y1_got);
    release(d_y0_got);
    release(d_y1_ref);
    release(d_y0_ref);
    release(d_rn1);
    release(d_rn0);
    release(d_rw1);
    release(d_rw0);
    release(d_streams);
}

RF_TEST(fused_route_group_sum_norm_and_kv_store_are_bit_exact)
{
    require_gpu();
    enum : uint32_t {
        TOKENS = 5,
        EXPERTS = 512,
        USED = 10
    };
    float *d_rlog = random_device((size_t)TOKENS * EXPERTS, 9310, 2.0f);
    float *d_rbias = random_device(EXPERTS, 9311, 0.1f);
    float *d_pr_ref = upload(nullptr, (size_t)TOKENS * EXPERTS * sizeof(float));
    float *d_pr_got = upload(nullptr, (size_t)TOKENS * EXPERTS * sizeof(float));
    int32_t *d_ids_ref = upload(nullptr, (size_t)TOKENS * USED * sizeof(int32_t));
    int32_t *d_ids_got = upload(nullptr, (size_t)TOKENS * USED * sizeof(int32_t));
    float *d_w_ref = upload(nullptr, (size_t)TOKENS * USED * sizeof(float));
    float *d_w_got = upload(nullptr, (size_t)TOKENS * USED * sizeof(float));
    struct rf_nemochonk_moe_groups *d_grp_ref =
        upload(nullptr, sizeof(struct rf_nemochonk_moe_groups));
    struct rf_nemochonk_moe_groups *d_grp_got =
        upload(nullptr, sizeof(struct rf_nemochonk_moe_groups));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_route(d_rlog, d_rbias, EXPERTS, USED, false, TOKENS, 2.5f,
                                               d_pr_ref, d_ids_ref, d_w_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_group(d_ids_ref, TOKENS * USED, d_grp_ref, nullptr)));
    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_route_group(d_rlog, d_rbias, EXPERTS, USED, false, TOKENS, 2.5f,
                                              d_pr_got, d_ids_got, d_w_got, d_grp_got, nullptr)));
    RF_CHECK(same_bytes(d_pr_got, d_pr_ref, (size_t)TOKENS * EXPERTS * sizeof(float)));
    RF_CHECK(same_bytes(d_ids_got, d_ids_ref, (size_t)TOKENS * USED * sizeof(int32_t)));
    RF_CHECK(same_bytes(d_w_got, d_w_ref, (size_t)TOKENS * USED * sizeof(float)));
    struct rf_nemochonk_moe_groups h_grp_ref = {0};
    struct rf_nemochonk_moe_groups h_grp_got = {0};
    RF_REQUIRE(
        RF_HIP_CHECK(hipMemcpy(&h_grp_ref, d_grp_ref, sizeof h_grp_ref, hipMemcpyDeviceToHost)));
    RF_REQUIRE(
        RF_HIP_CHECK(hipMemcpy(&h_grp_got, d_grp_got, sizeof h_grp_got, hipMemcpyDeviceToHost)));
    RF_CHECK(h_grp_got.count == h_grp_ref.count);
    for (uint32_t g = 0; g < h_grp_ref.count; g++) {
        RF_CHECK(h_grp_got.expert[g] == h_grp_ref.expert[g]);
        RF_CHECK(h_grp_got.members[g][0] == h_grp_ref.members[g][0]);
        RF_CHECK(h_grp_got.members[g][1] == h_grp_ref.members[g][1]);
        RF_CHECK(h_grp_got.members[g][2] == h_grp_ref.members[g][2]);
    }

    /* 3. Fused moe_weighted_sum + rms_norm */
    enum : uint32_t {
        LATENT = 768
    };
    float *d_picked = random_device((size_t)TOKENS * USED * LATENT, 9320, 1.0f);
    float *d_nw = random_device(LATENT, 9321, 1.0f);
    float *d_ro_ref = upload(nullptr, (size_t)TOKENS * LATENT * sizeof(float));
    float *d_ro_got = upload(nullptr, (size_t)TOKENS * LATENT * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_moe_weighted_sum(d_picked, d_w_ref, USED, LATENT, TOKENS, d_ro_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_rms_norm(d_ro_ref, d_nw, TOKENS, LATENT, 1e-5f, d_ro_ref, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_moe_weighted_sum_norm(
        d_picked, d_w_ref, d_nw, USED, LATENT, TOKENS, 1e-5f, d_ro_got, nullptr)));
    RF_CHECK(same_bytes(d_ro_got, d_ro_ref, (size_t)TOKENS * LATENT * sizeof(float)));

    /* 4. Fused kv_store */
    enum : uint32_t {
        DIM = 256,
        IDX_DIM = 128
    };
    float *d_kv = random_device((size_t)TOKENS * 2 * DIM, 9330, 1.0f);
    float *d_ik = random_device((size_t)TOKENS * IDX_DIM, 9331, 1.0f);
    float *d_in = random_device(IDX_DIM, 9332, 1.0f);
    float *d_ib = random_device(IDX_DIM, 9333, 0.1f);
    uint16_t *d_k_ref = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_v_ref = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_i_ref = upload(nullptr, (size_t)TOKENS * IDX_DIM * sizeof(uint16_t));
    uint16_t *d_k_got = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_v_got = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_i_got = upload(nullptr, (size_t)TOKENS * IDX_DIM * sizeof(uint16_t));
    RF_REQUIRE(RF_HIP_CHECK(rf_to_f16(d_kv, (size_t)2 * DIM, TOKENS, DIM, d_k_ref, DIM, nullptr)));
    RF_REQUIRE(
        RF_HIP_CHECK(rf_to_f16(d_kv + DIM, (size_t)2 * DIM, TOKENS, DIM, d_v_ref, DIM, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_layer_norm(d_ik, d_in, d_ib, TOKENS, IDX_DIM, 1e-5f, nullptr, d_i_ref, nullptr)));
    const struct rf_nemochonk_kv_store_args kvs = {.k = d_kv,
                                                   .v = d_kv + DIM,
                                                   .idx_k = d_ik,
                                                   .idx_norm = d_in,
                                                   .idx_bias = d_ib,
                                                   .k_dst = d_k_got,
                                                   .v_dst = d_v_got,
                                                   .idx_dst = d_i_got,
                                                   .dim = DIM,
                                                   .idx_dim = IDX_DIM,
                                                   .tokens = TOKENS,
                                                   .norm_eps = 1e-5f};
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_kv_store(&kvs, nullptr)));
    RF_CHECK(same_bytes(d_k_got, d_k_ref, (size_t)TOKENS * DIM * sizeof(uint16_t)));
    RF_CHECK(same_bytes(d_v_got, d_v_ref, (size_t)TOKENS * DIM * sizeof(uint16_t)));
    RF_CHECK(same_bytes(d_i_got, d_i_ref, (size_t)TOKENS * IDX_DIM * sizeof(uint16_t)));

    release(d_i_got);
    release(d_v_got);
    release(d_k_got);
    release(d_i_ref);
    release(d_v_ref);
    release(d_k_ref);
    release(d_ib);
    release(d_in);
    release(d_ik);
    release(d_kv);
    release(d_ro_got);
    release(d_ro_ref);
    release(d_nw);
    release(d_picked);
    release(d_grp_got);
    release(d_grp_ref);
    release(d_w_got);
    release(d_w_ref);
    release(d_ids_got);
    release(d_ids_ref);
    release(d_pr_got);
    release(d_pr_ref);
    release(d_rbias);
    release(d_rlog);
}

static double ref_indexer_score_i8_point(const float *q, const int8_t *k, float scale_k,
                                         const float *w, uint32_t heads, uint32_t dim, float scale)
{
    double want = 0.0;
    for (uint32_t h = 0; h < heads; h++) {
        double dot = 0.0;
        for (uint32_t c = 0; c < dim; c++) {
            dot += (double)q[(size_t)h * dim + c] * ((double)k[c] * (double)scale_k);
        }
        if (dot > 0.0) {
            want += dot * (double)w[h] * (double)scale;
        }
    }
    return want;
}

RF_TEST(kv_store_int8_matches_f16_reference)
{
    require_gpu();
    enum : uint32_t {
        TOKENS = 7,
        DIM = 256,
        IDX_DIM = 128,
    };
    float *d_kv = random_device((size_t)TOKENS * 2 * DIM, 9340, 1.0f);
    float *d_ik = random_device((size_t)TOKENS * IDX_DIM, 9341, 1.0f);
    float *d_in = random_device(IDX_DIM, 9342, 1.0f);
    float *d_ib = random_device(IDX_DIM, 9343, 0.1f);
    uint16_t *d_k_got = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_v_got = upload(nullptr, (size_t)TOKENS * DIM * sizeof(uint16_t));
    uint16_t *d_i_ref = upload(nullptr, (size_t)TOKENS * IDX_DIM * sizeof(uint16_t));
    int8_t *d_i8 = upload(nullptr, (size_t)TOKENS * IDX_DIM * sizeof(int8_t));
    float *d_i8s = upload(nullptr, (size_t)TOKENS * sizeof(float));
    uint16_t *h_f16 = zalloc((size_t)TOKENS * IDX_DIM * sizeof(uint16_t));
    int8_t *h_i8 = zalloc((size_t)TOKENS * IDX_DIM * sizeof(int8_t));
    float *h_i8s = zalloc((size_t)TOKENS * sizeof(float));

    const struct rf_nemochonk_kv_store_args kvs_i8 = {.k = d_kv,
                                                      .v = d_kv + DIM,
                                                      .idx_k = d_ik,
                                                      .idx_norm = d_in,
                                                      .idx_bias = d_ib,
                                                      .k_dst = d_k_got,
                                                      .v_dst = d_v_got,
                                                      .idx_i8_dst = d_i8,
                                                      .idx_scale_dst = d_i8s,
                                                      .dim = DIM,
                                                      .idx_dim = IDX_DIM,
                                                      .tokens = TOKENS,
                                                      .norm_eps = 1e-5f};
    const bool kv_ok =
        RF_CHECK(RF_HIP_CHECK(
            rf_layer_norm(d_ik, d_in, d_ib, TOKENS, IDX_DIM, 1e-5f, nullptr, d_i_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_kv_store(&kvs_i8, nullptr))) &&
        RF_CHECK(download(h_f16, d_i_ref, (size_t)TOKENS * IDX_DIM * sizeof(uint16_t))) &&
        RF_CHECK(download(h_i8, d_i8, (size_t)TOKENS * IDX_DIM * sizeof(int8_t))) &&
        RF_CHECK(download(h_i8s, d_i8s, (size_t)TOKENS * sizeof(float)));
    if (kv_ok) {
        double worst_deq = 0.0;
        for (uint32_t t = 0; t < TOKENS; t++) {
            RF_CHECK(h_i8s[t] >= 0.0f);
            for (uint32_t c = 0; c < IDX_DIM; c++) {
                const double ref_v = (double)rf_half_to_float(h_f16[(size_t)t * IDX_DIM + c]);
                const double got_v = (double)h_i8[(size_t)t * IDX_DIM + c] * (double)h_i8s[t];
                const double err = fabs(got_v - ref_v);
                worst_deq = err > worst_deq ? err : worst_deq;
            }
        }
        RF_CHECK(worst_deq < 0.05);
    }

    struct rf_nemochonk_kv_store_args bad_kvs = kvs_i8;
    bad_kvs.idx_scale_dst = nullptr;
    expect_invalid(rf_nemochonk_kv_store(&bad_kvs, nullptr));
    bad_kvs.idx_i8_dst = nullptr;
    expect_invalid(rf_nemochonk_kv_store(&bad_kvs, nullptr));

    free(h_i8s);
    free(h_i8);
    free(h_f16);
    release(d_i8s);
    release(d_i8);
    release(d_i_ref);
    release(d_v_got);
    release(d_k_got);
    release(d_ib);
    release(d_in);
    release(d_ik);
    release(d_kv);
}

RF_TEST(indexer_score_int8_matches_reference)
{
    require_gpu();
    enum : uint32_t {
        IDX_DIM = 128,
        I8_POS = 300,
        I8_TOK = 6,
        I8_H = 4,
        I8_STRIDE = I8_POS + I8_TOK + 3,
    };
    const size_t i8_keys_n = (size_t)I8_POS + I8_TOK;
    float *qi8 = zalloc((size_t)I8_TOK * I8_H * IDX_DIM * sizeof(float));
    float *wi8 = zalloc((size_t)I8_TOK * I8_H * sizeof(float));
    int8_t *ki8 = zalloc(i8_keys_n * IDX_DIM * sizeof(int8_t));
    float *si8 = zalloc(i8_keys_n * sizeof(float));
    fill(qi8, (size_t)I8_TOK * I8_H * IDX_DIM, 9401, 1.0f);
    fill(wi8, (size_t)I8_TOK * I8_H, 9402, 1.5f);
    uint64_t i8_seed = 9403;
    for (size_t p = 0; p < i8_keys_n; p++) {
        si8[p] = p == 19 ? 0.0f : (0.005f + 0.02f * fabsf(random_float(&i8_seed, 1.0f)));
        for (uint32_t c = 0; c < IDX_DIM; c++) {
            ki8[p * IDX_DIM + c] = p == 19 ? 0 : (int8_t)lrintf(random_float(&i8_seed, 127.0f));
        }
    }
    const float i8_sc = 1.0f / sqrtf((float)(I8_H * IDX_DIM));
    float *d_qi8 = upload(qi8, (size_t)I8_TOK * I8_H * IDX_DIM * sizeof(float));
    float *d_wi8 = upload(wi8, (size_t)I8_TOK * I8_H * sizeof(float));
    int8_t *d_ki8 = upload(ki8, i8_keys_n * IDX_DIM * sizeof(int8_t));
    float *d_si8 = upload(si8, i8_keys_n * sizeof(float));
    float *d_sc_dec = upload(nullptr, (size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *d_sc_pre = upload(nullptr, (size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *d_sc_tree = upload(nullptr, (size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *d_sc_t1 = upload(nullptr, (size_t)I8_STRIDE * sizeof(float));
    float *h_dec = zalloc((size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *h_pre = zalloc((size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *h_tree = zalloc((size_t)I8_TOK * I8_STRIDE * sizeof(float));
    float *h_t1 = zalloc((size_t)I8_STRIDE * sizeof(float));

    const bool sc_ok =
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score(d_qi8, d_ki8, d_si8, d_wi8, I8_POS, I8_H,
                                                         IDX_DIM, I8_TOK, i8_sc, I8_STRIDE,
                                                         d_sc_dec, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_prefill(d_qi8, d_ki8, d_si8, d_wi8, I8_POS,
                                                                 I8_H, IDX_DIM, I8_TOK, i8_sc,
                                                                 I8_STRIDE, d_sc_pre, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_tree(
            d_qi8, d_ki8, d_si8, d_wi8, I8_POS, I8_H, IDX_DIM, I8_TOK, &sample_tree6, i8_sc,
            I8_STRIDE, d_sc_tree, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score(d_qi8, d_ki8, d_si8, d_wi8, I8_POS, I8_H,
                                                         IDX_DIM, 1, i8_sc, I8_STRIDE, d_sc_t1,
                                                         nullptr))) &&
        RF_CHECK(download(h_dec, d_sc_dec, (size_t)I8_TOK * I8_STRIDE * sizeof(float))) &&
        RF_CHECK(download(h_pre, d_sc_pre, (size_t)I8_TOK * I8_STRIDE * sizeof(float))) &&
        RF_CHECK(download(h_tree, d_sc_tree, (size_t)I8_TOK * I8_STRIDE * sizeof(float))) &&
        RF_CHECK(download(h_t1, d_sc_t1, (size_t)I8_STRIDE * sizeof(float)));
    if (sc_ok) {
        RF_CHECK_MEM_EQ(h_dec, h_t1, (size_t)I8_POS * sizeof(float));
        RF_CHECK_MEM_EQ(h_tree, h_t1, (size_t)I8_POS * sizeof(float));
        double worst_dec = 0.0;
        double worst_pre = 0.0;
        for (uint32_t t = 0; t < I8_TOK; t++) {
            for (size_t p = 0; p < I8_STRIDE; p++) {
                const float gd = h_dec[(size_t)t * I8_STRIDE + p];
                const float gp = h_pre[(size_t)t * I8_STRIDE + p];
                if (p >= (size_t)I8_POS + t) {
                    RF_CHECK(isinf(gd) && gd < 0.0f);
                    RF_CHECK(isinf(gp) && gp < 0.0f);
                    continue;
                }
                const double want = ref_indexer_score_i8_point(
                    qi8 + (size_t)t * I8_H * IDX_DIM, ki8 + p * IDX_DIM, si8[p],
                    wi8 + (size_t)t * I8_H, I8_H, IDX_DIM, i8_sc);
                const double ed = fabs((double)gd - want);
                const double ep = fabs((double)gp - want);
                worst_dec = fmax(worst_dec, ed);
                worst_pre = fmax(worst_pre, ep);
            }
        }
        RF_CHECK(worst_dec < 1e-4);
        RF_CHECK(worst_pre < 5e-3);
    }

    free(h_t1);
    free(h_tree);
    free(h_pre);
    free(h_dec);
    release(d_sc_t1);
    release(d_sc_tree);
    release(d_sc_pre);
    release(d_sc_dec);
    release(d_si8);
    release(d_ki8);
    release(d_wi8);
    release(d_qi8);
    free(si8);
    free(ki8);
    free(wi8);
    free(qi8);
}

static void ref_dequant_q4_row256(const uint8_t *row, float out[256])
{
    const uint32_t *words = (const uint32_t *)(const void *)row;
    const uint16_t *scales = (const uint16_t *)(const void *)(row + 128);
    for (uint32_t blk8 = 0; blk8 < 32; blk8++) {
        const uint32_t w = words[blk8];
        const float sc = rf_half_to_float(scales[blk8 >> 2]);
        for (uint32_t b = 0; b < 4; b++) {
            const uint32_t byte = (w >> (8U * b)) & 0xFFU;
            out[blk8 * 8U + b] = (float)((int)(byte & 0x0FU) - 8) * sc;
            out[blk8 * 8U + 4U + b] = (float)((int)(byte >> 4U) - 8) * sc;
        }
    }
}

/*
 * Verifies packed per-32 symmetric INT4 KV store + WMMA Split-K LDS-Q attention
 * (dense, sparse, tree; F16 and Q4; flat and split shared-prefix+tail) + prefill_kv.
 */
static void dequant_q4_kv_rows(const uint8_t *kq4, const uint8_t *vq4, uint32_t total,
                               uint16_t *kdq, uint16_t *vdq)
{
    for (uint32_t p = 0; p < total; p++) {
        float krow[256];
        float vrow[256];
        ref_dequant_q4_row256(kq4 + (size_t)p * RF_NEMOCHONK_KV_Q4_ROW_BYTES, krow);
        ref_dequant_q4_row256(vq4 + (size_t)p * RF_NEMOCHONK_KV_Q4_ROW_BYTES, vrow);
        for (uint32_t c = 0; c < 256U; c++) {
            kdq[(size_t)p * 256U + c] = rf_float_to_half(krow[c]);
            vdq[(size_t)p * 256U + c] = rf_float_to_half(vrow[c]);
        }
    }
}

static void check_wmma_split_and_t1(const struct rf_nemochonk_attention_wmma_args *flat,
                                    const struct rf_nemochonk_kv_view *split_kv, const float *d_ref,
                                    const float *d_got, float *d_got2, float *h_ref, float *h_got,
                                    float *h_got2, uint32_t h, uint32_t dim, bool check_t1)
{
    const size_t n_all = (size_t)flat->tokens * h * dim;
    const size_t n_one = (size_t)h * dim;
    struct rf_nemochonk_attention_wmma_args split = *flat;
    split.kv = *split_kv;
    split.out = d_got2;
    if (!RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_wmma(flat, nullptr))) ||
        !RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_wmma(&split, nullptr))) ||
        !download(h_ref, d_ref, n_all * sizeof(float)) ||
        !download(h_got, d_got, n_all * sizeof(float)) ||
        !download(h_got2, d_got2, n_all * sizeof(float))) {
        return;
    }
    RF_CHECK(max_abs_diff_f32(h_got, h_ref, n_all) < 2e-3);
    RF_CHECK_MEM_EQ(h_got, h_got2, n_all * sizeof(float));
    if (check_t1) {
        struct rf_nemochonk_attention_wmma_args t1 = *flat;
        t1.tokens = 1;
        t1.out = d_got2;
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_wmma(&t1, nullptr))) &&
            download(h_got2, d_got2, n_one * sizeof(float))) {
            RF_CHECK_MEM_EQ(h_got, h_got2, n_one * sizeof(float));
        }
    }
}

RF_TEST(attention_wmma_q4_and_split_prefix)
{
    require_gpu();
    enum : uint32_t {
        H = 16,
        DIM = 256,
        IDX_D = 128,
        POS = 200,
        TOKS = 6,
        TOTAL = POS + TOKS,
        TOP_K = 140,
        PFX = 128 /* multiple of RF_NEMOCHONK_ATTENTION_TILE (64) */
    };
    const float scale = 1.0f / sqrtf((float)DIM);
    float *q = zalloc((size_t)TOKS * H * DIM * sizeof(float));
    float *kv_raw = zalloc((size_t)TOTAL * 2U * DIM * sizeof(float));
    float *idx_k = zalloc((size_t)TOTAL * IDX_D * sizeof(float));
    float *idx_n = zalloc(IDX_D * sizeof(float));
    float *idx_b = zalloc(IDX_D * sizeof(float));
    uint32_t *vis = zalloc((size_t)TOKS * TOP_K * sizeof(uint32_t));
    fill(q, (size_t)TOKS * H * DIM, 9501, 0.7f);
    fill(kv_raw, (size_t)TOTAL * 2U * DIM, 9502, 1.5f);
    fill(idx_k, (size_t)TOTAL * IDX_D, 9503, 1.0f);
    fill(idx_n, IDX_D, 9504, 1.0f);
    fill(idx_b, IDX_D, 9505, 0.2f);
    /* Pick TOP_K positions spanning both prefix [0..PFX) and tail [PFX..TOTAL). */
    for (uint32_t t = 0; t < TOKS; t++) {
        const uint32_t n_vis = POS + t;
        for (uint32_t i = 0; i < TOP_K; i++) {
            vis[t * TOP_K + i] = (i * n_vis) / TOP_K;
        }
    }

    float *d_q = upload(q, (size_t)TOKS * H * DIM * sizeof(float));
    float *d_kv = upload(kv_raw, (size_t)TOTAL * 2U * DIM * sizeof(float));
    float *d_ik = upload(idx_k, (size_t)TOTAL * IDX_D * sizeof(float));
    float *d_in = upload(idx_n, IDX_D * sizeof(float));
    float *d_ib = upload(idx_b, IDX_D * sizeof(float));
    uint32_t *d_vis = upload(vis, (size_t)TOKS * TOP_K * sizeof(uint32_t));
    uint16_t *d_kf16 = upload(nullptr, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *d_vf16 = upload(nullptr, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint8_t *d_kq4 = upload(nullptr, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    uint8_t *d_vq4 = upload(nullptr, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    int8_t *d_ii8 = upload(nullptr, (size_t)TOTAL * IDX_D);
    float *d_isc = upload(nullptr, (size_t)TOTAL * sizeof(float));
    float *d_scratch =
        upload(nullptr, rf_nemochonk_attention_scratch(H, DIM, TOKS) * sizeof(float));
    float *d_ref = upload(nullptr, (size_t)TOKS * H * DIM * sizeof(float));
    float *d_got = upload(nullptr, (size_t)TOKS * H * DIM * sizeof(float));
    float *d_got2 = upload(nullptr, (size_t)TOKS * H * DIM * sizeof(float));

    const struct rf_nemochonk_kv_store_args kvs = {
        .k = d_kv,
        .v = d_kv + DIM,
        .idx_k = d_ik,
        .idx_norm = d_in,
        .idx_bias = d_ib,
        .k_dst = d_kf16,
        .v_dst = d_vf16,
        .k_q4_dst = d_kq4,
        .v_q4_dst = d_vq4,
        .idx_i8_dst = d_ii8,
        .idx_scale_dst = d_isc,
        .dim = DIM,
        .idx_dim = IDX_D,
        .tokens = TOTAL,
        .norm_eps = 1e-5f,
    };
    bool ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_kv_store(&kvs, nullptr)));

    /* Build dequantized-Q4 F16 reference K/V on host so Q4 WMMA matches F32 ref within FP16 err. */
    uint8_t *h_kq4 = zalloc((size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    uint8_t *h_vq4 = zalloc((size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    uint16_t *h_kdq = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *h_vdq = zalloc((size_t)TOTAL * DIM * sizeof(uint16_t));
    ok = ok && download(h_kq4, d_kq4, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES) &&
         download(h_vq4, d_vq4, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    if (ok) {
        dequant_q4_kv_rows(h_kq4, h_vq4, TOTAL, h_kdq, h_vdq);
    }
    uint16_t *d_kdq = upload(h_kdq, (size_t)TOTAL * DIM * sizeof(uint16_t));
    uint16_t *d_vdq = upload(h_vdq, (size_t)TOTAL * DIM * sizeof(uint16_t));

    float *h_ref = zalloc((size_t)TOKS * H * DIM * sizeof(float));
    float *h_got = zalloc((size_t)TOKS * H * DIM * sizeof(float));
    float *h_got2 = zalloc((size_t)TOKS * H * DIM * sizeof(float));

    const struct rf_nemochonk_kv_view kv_f16 = {.k = d_kf16, .v = d_vf16, .q4 = false};
    const struct rf_nemochonk_kv_view kv_q4 = {.k = d_kq4, .v = d_vq4, .q4 = true};
    const struct rf_nemochonk_kv_view kv_q4_split = {
        .k = d_kq4 + (size_t)PFX * RF_NEMOCHONK_KV_Q4_ROW_BYTES,
        .v = d_vq4 + (size_t)PFX * RF_NEMOCHONK_KV_Q4_ROW_BYTES,
        .prefix_k = d_kq4,
        .prefix_v = d_vq4,
        .prefix_len = PFX,
        .q4 = true,
    };

    /* 1. Dense decode WMMA (F16 + Q4 + split prefix + T=1 batch invariance). */
    const struct rf_nemochonk_attention_wmma_args dense_f16 = {
        .q = d_q,
        .kv = kv_f16,
        .positions = POS,
        .tokens = TOKS,
        .scale = scale,
        .scratch = d_scratch,
        .out = d_got,
    };
    struct rf_nemochonk_attention_wmma_args dense_q4 = dense_f16;
    dense_q4.kv = kv_q4;
    if (ok &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(d_q, d_kf16, d_vf16, POS, H, DIM, TOKS, scale,
                                                     d_scratch, d_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_wmma(&dense_f16, nullptr))) &&
        download(h_ref, d_ref, (size_t)TOKS * H * DIM * sizeof(float)) &&
        download(h_got, d_got, (size_t)TOKS * H * DIM * sizeof(float))) {
        RF_CHECK(max_abs_diff_f32(h_got, h_ref, (size_t)TOKS * H * DIM) < 2e-3);
    }
    if (ok && RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(d_q, d_kdq, d_vdq, POS, H, DIM, TOKS,
                                                           scale, d_scratch, d_ref, nullptr)))) {
        check_wmma_split_and_t1(&dense_q4, &kv_q4_split, d_ref, d_got, d_got2, h_ref, h_got, h_got2,
                                H, DIM, true);
    }

    /* 2. Sparse DSA decode WMMA (F16 + Q4 + split prefix + T=1 batch invariance). */
    const struct rf_nemochonk_attention_wmma_args sparse_q4 = {
        .q = d_q,
        .kv = kv_q4,
        .visible = d_vis,
        .positions = POS,
        .top_k = TOP_K,
        .tokens = TOKS,
        .scale = scale,
        .scratch = d_scratch,
        .out = d_got,
    };
    if (ok && RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_sparse(d_q, d_kdq, d_vdq, d_vis, POS,
                                                                  TOP_K, H, DIM, TOKS, scale,
                                                                  d_scratch, d_ref, nullptr)))) {
        check_wmma_split_and_t1(&sparse_q4, &kv_q4_split, d_ref, d_got, d_got2, h_ref, h_got,
                                h_got2, H, DIM, true);
    }

    /* 3. Dense tree WMMA (Q4 + split prefix matches scalar F32 dequantized reference). */
    const struct rf_nemochonk_attention_wmma_args tree_q4 = {
        .q = d_q,
        .kv = kv_q4,
        .tree = &sample_tree6,
        .positions = POS,
        .tokens = TOKS,
        .scale = scale,
        .scratch = d_scratch,
        .out = d_got,
    };
    if (ok && RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_tree(d_q, d_kdq, d_vdq, POS, H, DIM,
                                                                TOKS, &sample_tree6, scale,
                                                                d_scratch, d_ref, nullptr)))) {
        check_wmma_split_and_t1(&tree_q4, &kv_q4_split, d_ref, d_got, d_got2, h_ref, h_got, h_got2,
                                H, DIM, false);
    }

    /* 4. Prefill KV (dense and sparse, Q4 and split prefix). */
    if (ok &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(d_q, d_kdq, d_vdq, POS, H, DIM, TOKS, scale,
                                                     d_scratch, d_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill_kv(d_q, &kv_q4, nullptr, POS, 0, TOKS,
                                                                scale, d_got, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill_kv(d_q, &kv_q4_split, nullptr, POS, 0,
                                                                TOKS, scale, d_got2, nullptr))) &&
        download(h_ref, d_ref, (size_t)TOKS * H * DIM * sizeof(float)) &&
        download(h_got, d_got, (size_t)TOKS * H * DIM * sizeof(float)) &&
        download(h_got2, d_got2, (size_t)TOKS * H * DIM * sizeof(float))) {
        RF_CHECK(max_abs_diff_f32(h_got, h_ref, (size_t)TOKS * H * DIM) < 2e-3);
        RF_CHECK_MEM_EQ(h_got, h_got2, (size_t)TOKS * H * DIM * sizeof(float));
    }
    if (ok &&
        RF_CHECK(
            RF_HIP_CHECK(rf_nemochonk_attention_sparse(d_q, d_kdq, d_vdq, d_vis, POS, TOP_K, H, DIM,
                                                       TOKS, scale, d_scratch, d_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill_kv(d_q, &kv_q4, d_vis, POS, TOP_K,
                                                                TOKS, scale, d_got, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill_kv(
            d_q, &kv_q4_split, d_vis, POS, TOP_K, TOKS, scale, d_got2, nullptr))) &&
        download(h_ref, d_ref, (size_t)TOKS * H * DIM * sizeof(float)) &&
        download(h_got, d_got, (size_t)TOKS * H * DIM * sizeof(float)) &&
        download(h_got2, d_got2, (size_t)TOKS * H * DIM * sizeof(float))) {
        RF_CHECK(max_abs_diff_f32(h_got, h_ref, (size_t)TOKS * H * DIM) < 2e-3);
        RF_CHECK_MEM_EQ(h_got, h_got2, (size_t)TOKS * H * DIM * sizeof(float));
    }

    expect_invalid(rf_nemochonk_attention_wmma(nullptr, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill_kv(nullptr, &kv_q4, nullptr, POS, 0, TOKS, scale,
                                                     d_got, nullptr));
    struct rf_nemochonk_kv_view bad_kv = kv_q4_split;
    bad_kv.prefix_len = 17; /* not a multiple of RF_NEMOCHONK_ATTENTION_TILE */
    struct rf_nemochonk_attention_wmma_args bad_a = dense_q4;
    bad_a.kv = bad_kv;
    expect_invalid(rf_nemochonk_attention_wmma(&bad_a, nullptr));
    expect_invalid(rf_nemochonk_attention_prefill_kv(d_q, &bad_kv, nullptr, POS, 0, TOKS, scale,
                                                     d_got, nullptr));

    free(h_got2);
    free(h_got);
    free(h_ref);
    release(d_vdq);
    release(d_kdq);
    free(h_vdq);
    free(h_kdq);
    free(h_vq4);
    free(h_kq4);
    release(d_got2);
    release(d_got);
    release(d_ref);
    release(d_scratch);
    release(d_isc);
    release(d_ii8);
    release(d_vq4);
    release(d_kq4);
    release(d_vf16);
    release(d_kf16);
    release(d_vis);
    release(d_ib);
    release(d_in);
    release(d_ik);
    release(d_kv);
    release(d_q);
    free(vis);
    free(idx_b);
    free(idx_n);
    free(idx_k);
    free(kv_raw);
    free(q);
}

RF_TEST(indexer_score_view_split_prefix)
{
    require_gpu();
    enum : uint32_t {
        IH = 4,
        IDX_D = 128,
        PFX = 128,
        POS = 192,
        TOKS = 6,
        TOTAL = POS + TOKS - 1
    };
    const size_t sc_stride = (size_t)TOTAL + 8U;
    float *iq = zalloc((size_t)TOKS * IH * IDX_D * sizeof(float));
    float *iw = zalloc((size_t)TOKS * IH * sizeof(float));
    float *idx_k = zalloc((size_t)TOTAL * IDX_D * sizeof(float));
    float *idx_n = zalloc(IDX_D * sizeof(float));
    float *idx_b = zalloc(IDX_D * sizeof(float));
    float *kv_raw = zalloc((size_t)TOTAL * 2U * 256U * sizeof(float));
    uint16_t *ik_f16 = zalloc((size_t)TOTAL * IDX_D * sizeof(uint16_t));
    fill(iq, (size_t)TOKS * IH * IDX_D, 9551, 0.9f);
    fill(iw, (size_t)TOKS * IH, 9552, 1.3f);
    fill(idx_k, (size_t)TOTAL * IDX_D, 9503, 1.0f);
    fill(idx_n, IDX_D, 9504, 1.0f);
    fill(idx_b, IDX_D, 9505, 0.2f);
    fill(kv_raw, (size_t)TOTAL * 2U * 256U, 9502, 1.0f);
    uint64_t iseed = 9553;
    for (size_t i = 0; i < (size_t)TOTAL * IDX_D; i++) {
        ik_f16[i] = rf_float_to_half(random_float(&iseed, 1.0f));
    }
    float *d_iq = upload(iq, (size_t)TOKS * IH * IDX_D * sizeof(float));
    float *d_iw = upload(iw, (size_t)TOKS * IH * sizeof(float));
    float *d_kv = upload(kv_raw, (size_t)TOTAL * 2U * 256U * sizeof(float));
    float *d_ik = upload(idx_k, (size_t)TOTAL * IDX_D * sizeof(float));
    float *d_in = upload(idx_n, IDX_D * sizeof(float));
    float *d_ib = upload(idx_b, IDX_D * sizeof(float));
    uint8_t *d_kq4 = upload(nullptr, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    uint8_t *d_vq4 = upload(nullptr, (size_t)TOTAL * RF_NEMOCHONK_KV_Q4_ROW_BYTES);
    int8_t *d_ii8 = upload(nullptr, (size_t)TOTAL * IDX_D);
    float *d_isc = upload(nullptr, (size_t)TOTAL * sizeof(float));
    uint16_t *d_ik16 = upload(ik_f16, (size_t)TOTAL * IDX_D * sizeof(uint16_t));
    float *d_sc_flat = upload(nullptr, (size_t)TOKS * sc_stride * sizeof(float));
    float *d_sc_split = upload(nullptr, (size_t)TOKS * sc_stride * sizeof(float));
    float *h_sc_flat = zalloc((size_t)TOKS * sc_stride * sizeof(float));
    float *h_sc_split = zalloc((size_t)TOKS * sc_stride * sizeof(float));
    const float iscale = 1.0f / sqrtf((float)(IH * IDX_D));

    const struct rf_nemochonk_kv_store_args kvs = {
        .k = d_kv,
        .v = d_kv + 256U,
        .idx_k = d_ik,
        .idx_norm = d_in,
        .idx_bias = d_ib,
        .k_q4_dst = d_kq4,
        .v_q4_dst = d_vq4,
        .idx_i8_dst = d_ii8,
        .idx_scale_dst = d_isc,
        .dim = 256U,
        .idx_dim = IDX_D,
        .tokens = TOTAL,
        .norm_eps = 1e-5f,
    };
    const bool ok = RF_CHECK(RF_HIP_CHECK(rf_nemochonk_kv_store(&kvs, nullptr)));

    const struct rf_nemochonk_idx_view iv_i8_split = {
        .keys = d_ii8 + (size_t)PFX * IDX_D,
        .scales = d_isc + PFX,
        .prefix_keys = d_ii8,
        .prefix_scales = d_isc,
        .prefix_len = PFX,
    };
    const struct rf_nemochonk_idx_view iv_f16_split = {
        .keys = d_ik16 + (size_t)PFX * IDX_D,
        .prefix_keys = d_ik16,
        .prefix_len = PFX,
    };
    const struct rf_nemochonk_indexer_score_args is_dec_i8 = {
        .q = d_iq,
        .keys = iv_i8_split,
        .weights = d_iw,
        .positions = POS,
        .heads = IH,
        .dim = IDX_D,
        .tokens = TOKS,
        .scale = iscale,
        .score_stride = sc_stride,
        .scores = d_sc_split,
    };
    struct rf_nemochonk_indexer_score_args is_dec_f16 = is_dec_i8;
    is_dec_f16.keys = iv_f16_split;
    struct rf_nemochonk_indexer_score_args is_pre_i8 = is_dec_i8;
    is_pre_i8.prefill = true;
    struct rf_nemochonk_indexer_score_args is_tree_i8 = is_dec_i8;
    is_tree_i8.tree = &sample_tree6;

    const size_t sc_bytes = (size_t)TOKS * sc_stride * sizeof(float);
    if (ok &&
        RF_CHECK(
            RF_HIP_CHECK(rf_nemochonk_indexer_score(d_iq, d_ii8, d_isc, d_iw, POS, IH, IDX_D, TOKS,
                                                    iscale, sc_stride, d_sc_flat, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_view(&is_dec_i8, nullptr))) &&
        download(h_sc_flat, d_sc_flat, sc_bytes) && download(h_sc_split, d_sc_split, sc_bytes)) {
        RF_CHECK_MEM_EQ(h_sc_flat, h_sc_split, sc_bytes);
    }
    if (ok &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score(d_iq, d_ik16, nullptr, d_iw, POS, IH,
                                                         IDX_D, TOKS, iscale, sc_stride, d_sc_flat,
                                                         nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_view(&is_dec_f16, nullptr))) &&
        download(h_sc_flat, d_sc_flat, sc_bytes) && download(h_sc_split, d_sc_split, sc_bytes)) {
        RF_CHECK_MEM_EQ(h_sc_flat, h_sc_split, sc_bytes);
    }
    if (ok &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_prefill(d_iq, d_ii8, d_isc, d_iw, POS, IH,
                                                                 IDX_D, TOKS, iscale, sc_stride,
                                                                 d_sc_flat, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_view(&is_pre_i8, nullptr))) &&
        download(h_sc_flat, d_sc_flat, sc_bytes) && download(h_sc_split, d_sc_split, sc_bytes)) {
        RF_CHECK_MEM_EQ(h_sc_flat, h_sc_split, sc_bytes);
    }
    if (ok &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_tree(d_iq, d_ii8, d_isc, d_iw, POS, IH,
                                                              IDX_D, TOKS, &sample_tree6, iscale,
                                                              sc_stride, d_sc_flat, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_score_view(&is_tree_i8, nullptr))) &&
        download(h_sc_flat, d_sc_flat, sc_bytes) && download(h_sc_split, d_sc_split, sc_bytes)) {
        RF_CHECK_MEM_EQ(h_sc_flat, h_sc_split, sc_bytes);
    }
    expect_invalid(rf_nemochonk_indexer_score_view(nullptr, nullptr));
    struct rf_nemochonk_indexer_score_args bad_is = is_dec_i8;
    bad_is.keys.prefix_len = 32; /* not a multiple of 64 */
    expect_invalid(rf_nemochonk_indexer_score_view(&bad_is, nullptr));

    free(h_sc_split);
    free(h_sc_flat);
    release(d_sc_split);
    release(d_sc_flat);
    release(d_ik16);
    release(d_isc);
    release(d_ii8);
    release(d_vq4);
    release(d_kq4);
    release(d_ib);
    release(d_in);
    release(d_ik);
    release(d_kv);
    release(d_iw);
    release(d_iq);
    free(ik_f16);
    free(kv_raw);
    free(idx_b);
    free(idx_n);
    free(idx_k);
    free(iw);
    free(iq);
}

RF_TEST(dual_rms_norm_matches_separate_and_tree_gather)
{
    require_gpu();
    enum : uint32_t {
        N = 773, /* awkward non-power-of-two width */
        ROWS = 2,
        PAR_ROWS = 4,
    };
    const float eps = 1e-5f;
    float *x0 = zalloc((size_t)ROWS * N * sizeof(float));
    float *w0 = zalloc(N * sizeof(float));
    float *x1 = zalloc((size_t)PAR_ROWS * N * sizeof(float));
    float *w1 = zalloc(N * sizeof(float));
    float *got_eh = zalloc((size_t)ROWS * 2U * N * sizeof(float));
    float *ref0 = zalloc((size_t)ROWS * N * sizeof(float));
    float *ref1 = zalloc((size_t)PAR_ROWS * N * sizeof(float));
    fill(x0, (size_t)ROWS * N, 10101, 1.5f);
    fill(w0, N, 10102, 1.2f);
    fill(x1, (size_t)PAR_ROWS * N, 10103, 1.7f);
    fill(w1, N, 10104, 0.9f);

    float *d_x0 = upload(x0, (size_t)ROWS * N * sizeof(float));
    float *d_w0 = upload(w0, N * sizeof(float));
    float *d_x1 = upload(x1, (size_t)PAR_ROWS * N * sizeof(float));
    float *d_w1 = upload(w1, N * sizeof(float));
    float *d_eh = upload(nullptr, (size_t)ROWS * 2U * N * sizeof(float));
    float *d_ref0 = upload(nullptr, (size_t)ROWS * N * sizeof(float));
    float *d_ref1 = upload(nullptr, (size_t)PAR_ROWS * N * sizeof(float));

    const struct rf_nemochonk_tree tree = {.parent = {-1, 0, 0, 2, 1}, .first = 3};
    const struct rf_nemochonk_dual_norm_args eh_args = {
        .x0 = d_x0,
        .w0 = d_w0,
        .y0 = d_eh,
        .x1 = d_x1,
        .w1 = d_w1,
        .y1 = d_eh + N,
        .tree1 = &tree,
        .y0_stride = (size_t)2U * N,
        .y1_stride = (size_t)2U * N,
        .rows = ROWS,
        .n = N,
        .eps = eps,
    };
    if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_dual_rms_norm(&eh_args, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_rms_norm(d_x0, d_w0, ROWS, N, eps, d_ref0, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_rms_norm(d_x1, d_w1, PAR_ROWS, N, eps, d_ref1, nullptr))) &&
        download(got_eh, d_eh, (size_t)ROWS * 2U * N * sizeof(float)) &&
        download(ref0, d_ref0, (size_t)ROWS * N * sizeof(float)) &&
        download(ref1, d_ref1, (size_t)PAR_ROWS * N * sizeof(float))) {
        for (uint32_t r = 0; r < ROWS; r++) {
            const int8_t p = tree.parent[tree.first + r];
            const uint32_t par = p >= 0 ? (uint32_t)(uint8_t)p : 0U;
            RF_CHECK_MEM_EQ(got_eh + (size_t)r * 2U * N, ref0 + (size_t)r * N, N * sizeof(float));
            RF_CHECK_MEM_EQ(got_eh + (size_t)r * 2U * N + N, ref1 + (size_t)par * N,
                            N * sizeof(float));
        }
    }

    struct rf_nemochonk_dual_norm_args bad = eh_args;
    bad.y0_stride = N - 1U;
    expect_invalid(rf_nemochonk_dual_rms_norm(nullptr, nullptr));
    expect_invalid(rf_nemochonk_dual_rms_norm(&bad, nullptr));
    struct rf_nemochonk_tree bad_tree = tree;
    bad_tree.first = 0;
    bad = eh_args;
    bad.tree1 = &bad_tree;
    expect_invalid(rf_nemochonk_dual_rms_norm(&bad, nullptr));

    release(d_ref1);
    release(d_ref0);
    release(d_eh);
    release(d_w1);
    release(d_x1);
    release(d_w0);
    release(d_x0);
    free(ref1);
    free(ref0);
    free(got_eh);
    free(w1);
    free(x1);
    free(w0);
    free(x0);
}

static void verify_delta_replay_tree_nodes(const struct rf_nemochonk_tree *tree, uint32_t toks,
                                           uint32_t heads, uint32_t layers, uint32_t state,
                                           uint32_t slot_stride, uint32_t log_floats,
                                           uint32_t slots, uint32_t from_slot, uint32_t tree_wmask,
                                           float *d_st_got, const float *d_st_ref,
                                           const float *d_log, float *st_got, float *st_ref)
{
    uint32_t have = tree_wmask;
    for (uint32_t node = 0; node < toks; node++) {
        uint32_t chain[RF_BATCH_MAX] = {0};
        uint32_t len = 0;
        int32_t cur = (int32_t)node;
        while (cur >= 0) {
            chain[len++] = (uint32_t)cur;
            const int8_t p = tree->parent[cur];
            cur = p >= 0 ? (int32_t)(uint8_t)p : -1;
        }
        uint32_t path[RF_BATCH_MAX] = {0};
        for (uint32_t i = 0; i < len; i++) {
            path[i] = chain[len - 1U - i];
        }
        if ((have & (1U << node)) == 0U) {
            uint32_t m = len - 1U;
            while (m > 0U && (have & (1U << path[m])) == 0U) {
                m--;
            }
            struct rf_nemochonk_delta_replay_args ra = {
                .state_base = d_st_got,
                .log_base = d_log,
                .slot_stride = slot_stride,
                .layer_log_stride = log_floats,
                .layer_delta_offs = {0, state},
                .n_layers = layers,
                .n_steps = len - 1U - m,
                .heads = heads,
                .from_slot = (from_slot + 1U + path[m]) % slots,
                .to_slot = (from_slot + 1U + node) % slots,
            };
            for (uint32_t s = 0; s < ra.n_steps; s++) {
                ra.step_tokens[s] = (uint8_t)path[m + 1U + s];
            }
            RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_replay(&ra, nullptr)));
            have |= 1U << node;
        }
        const uint32_t slot_n = (from_slot + 1U + node) % slots;
        if (download(st_ref, d_st_ref + (size_t)slot_n * slot_stride,
                     (size_t)slot_stride * sizeof(float)) &&
            download(st_got, d_st_got + (size_t)slot_n * slot_stride,
                     (size_t)slot_stride * sizeof(float))) {
            RF_CHECK_MEM_EQ(st_got, st_ref, (size_t)slot_stride * sizeof(float));
        }
    }
}

RF_TEST(delta_gated_and_replay_match_separate_bit_for_bit)
{
    require_gpu();
    enum : uint32_t {
        H = 5, /* awkward non-power-of-two head count */
        TOKS = 7,
        LAYERS = 2,
        SLOTS = 9,
        FROM_SLOT = 6,
        GATE_TOK = H * (1U + STEPS),
        MIXED_TOK = H * D * (1U + STEPS) + STEPS * H * V,
        STATE = H * D * V,
        SLOT_STRIDE = LAYERS * STATE,
        LOG_FLOATS = 16U * H * RF_NEMOCHONK_DELTA_LOG_STRIDE,
    };
    const float eps = 1e-5f;
    float *mixed = zalloc((size_t)LAYERS * TOKS * MIXED_TOK * sizeof(float));
    float *gates = zalloc((size_t)LAYERS * TOKS * GATE_TOK * sizeof(float));
    float *gate = zalloc((size_t)LAYERS * TOKS * H * V * sizeof(float));
    float *dt = zalloc((size_t)LAYERS * H * sizeof(float));
    float *a = zalloc((size_t)LAYERS * H * sizeof(float));
    float *nw = zalloc((size_t)LAYERS * H * V * sizeof(float));
    float *st0 = zalloc(SLOT_STRIDE * sizeof(float));
    float *out_ref = zalloc((size_t)TOKS * H * V * sizeof(float));
    float *out_got = zalloc((size_t)TOKS * H * V * sizeof(float));
    float *st_ref = zalloc(SLOT_STRIDE * sizeof(float));
    float *st_got = zalloc(SLOT_STRIDE * sizeof(float));

    fill(mixed, (size_t)LAYERS * TOKS * MIXED_TOK, 20201, 1.0f);
    fill(gates, (size_t)LAYERS * TOKS * GATE_TOK, 20202, 2.0f);
    fill(gate, (size_t)LAYERS * TOKS * H * V, 20203, 1.5f);
    fill(dt, (size_t)LAYERS * H, 20204, 0.5f);
    fill(a, (size_t)LAYERS * H, 20205, 0.4f);
    fill(nw, (size_t)LAYERS * H * V, 20206, 1.2f);
    fill(st0, SLOT_STRIDE, 20207, 0.3f);
    for (uint32_t i = 0; i < LAYERS * H; i++) {
        a[i] = -fabsf(a[i]) - 0.1f;
    }

    float *d_mixed = upload(mixed, (size_t)LAYERS * TOKS * MIXED_TOK * sizeof(float));
    float *d_gates = upload(gates, (size_t)LAYERS * TOKS * GATE_TOK * sizeof(float));
    float *d_gate = upload(gate, (size_t)LAYERS * TOKS * H * V * sizeof(float));
    float *d_dt = upload(dt, (size_t)LAYERS * H * sizeof(float));
    float *d_a = upload(a, (size_t)LAYERS * H * sizeof(float));
    float *d_nw = upload(nw, (size_t)LAYERS * H * V * sizeof(float));
    float *d_st_ref = upload(nullptr, (size_t)SLOTS * SLOT_STRIDE * sizeof(float));
    float *d_st_got = upload(nullptr, (size_t)SLOTS * SLOT_STRIDE * sizeof(float));
    float *d_log = upload(nullptr, (size_t)LAYERS * LOG_FLOATS * sizeof(float));
    float *d_out_ref = upload(nullptr, (size_t)TOKS * H * V * sizeof(float));
    float *d_out_got = upload(nullptr, (size_t)TOKS * H * V * sizeof(float));

    /* 1. Linear 7-token pass (writing only t=0 and t=6, replaying t=1..keep-1). */
    RF_CHECK(RF_HIP_CHECK(hipMemset(d_st_ref, 0, (size_t)SLOTS * SLOT_STRIDE * sizeof(float))));
    RF_CHECK(RF_HIP_CHECK(hipMemset(d_st_got, 0, (size_t)SLOTS * SLOT_STRIDE * sizeof(float))));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_st_ref + (size_t)FROM_SLOT * SLOT_STRIDE, st0,
                                    SLOT_STRIDE * sizeof(float), hipMemcpyHostToDevice)));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_st_got + (size_t)FROM_SLOT * SLOT_STRIDE, st0,
                                    SLOT_STRIDE * sizeof(float), hipMemcpyHostToDevice)));
    const uint32_t lin_wmask = 1U | (1U << (TOKS - 1U));
    const uint32_t lin_lmask = ((1U << TOKS) - 1U) & ~lin_wmask;
    for (uint32_t ly = 0; ly < LAYERS; ly++) {
        const struct rf_ring r_ref = {.base = d_st_ref + (size_t)ly * STATE,
                                      .stride = SLOT_STRIDE,
                                      .slots = SLOTS,
                                      .from = FROM_SLOT};
        const struct rf_ring r_got = {.base = d_st_got + (size_t)ly * STATE,
                                      .stride = SLOT_STRIDE,
                                      .slots = SLOTS,
                                      .from = FROM_SLOT};
        const float *m_ly = d_mixed + (size_t)ly * TOKS * MIXED_TOK;
        const float *g_ly = d_gates + (size_t)ly * TOKS * GATE_TOK;
        const float *gt_ly = d_gate + (size_t)ly * TOKS * H * V;
        const float *dt_ly = d_dt + (size_t)ly * H;
        const float *a_ly = d_a + (size_t)ly * H;
        const float *nw_ly = d_nw + (size_t)ly * H * V;
        const struct rf_nemochonk_delta_gated_args dga = {
            .mixed = m_ly,
            .alpha = g_ly,
            .beta = g_ly + H,
            .gate_token = GATE_TOK,
            .dt_bias = dt_ly,
            .a = a_ly,
            .gate = gt_ly,
            .norm_weight = nw_ly,
            .state = r_got,
            .log_dst = d_log + (size_t)ly * LOG_FLOATS,
            .out = d_out_got,
            .heads = H,
            .tokens = TOKS,
            .write_state_mask = lin_wmask,
            .log_mask = lin_lmask,
            .norm_eps = eps,
        };
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta(m_ly, g_ly, g_ly + H, GATE_TOK, dt_ly, a_ly, H,
                                                     TOKS, r_ref, d_out_ref, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(
                rf_nemochonk_gate_norm(d_out_ref, gt_ly, nw_ly, H, V, TOKS, eps, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_gated(&dga, nullptr))) &&
            download(out_ref, d_out_ref, (size_t)TOKS * H * V * sizeof(float)) &&
            download(out_got, d_out_got, (size_t)TOKS * H * V * sizeof(float))) {
            RF_CHECK_MEM_EQ(out_got, out_ref, (size_t)TOKS * H * V * sizeof(float));
        }
    }
    for (uint32_t keep = 1; keep <= TOKS; keep++) {
        const uint32_t slot_k = (FROM_SLOT + keep) % SLOTS;
        if (keep > 1 && keep < TOKS) {
            struct rf_nemochonk_delta_replay_args ra = {
                .state_base = d_st_got,
                .log_base = d_log,
                .slot_stride = SLOT_STRIDE,
                .layer_log_stride = LOG_FLOATS,
                .layer_delta_offs = {0, STATE},
                .n_layers = LAYERS,
                .n_steps = keep - 1U,
                .heads = H,
                .from_slot = (FROM_SLOT + 1U) % SLOTS,
                .to_slot = slot_k,
            };
            for (uint32_t s = 0; s < ra.n_steps; s++) {
                ra.step_tokens[s] = (uint8_t)(1U + s);
            }
            RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_replay(&ra, nullptr)));
        }
        if (download(st_ref, d_st_ref + (size_t)slot_k * SLOT_STRIDE,
                     SLOT_STRIDE * sizeof(float)) &&
            download(st_got, d_st_got + (size_t)slot_k * SLOT_STRIDE,
                     SLOT_STRIDE * sizeof(float))) {
            RF_CHECK_MEM_EQ(st_got, st_ref, SLOT_STRIDE * sizeof(float));
        }
    }

    /* 2. Branching BFS tree (parents = {-1, 0, 0, 1, 2, 1, 4}): DFS walk + replay along every
     * root-to-node path matches delta_tree + gate_norm bit-for-bit. */
    const struct rf_nemochonk_tree tree = {.parent = {-1, 0, 0, 1, 2, 1, 4}, .first = 0};
    uint8_t dfs_ord[RF_BATCH_MAX] = {0};
    uint32_t tree_wmask = 0U;
    rf_nemochonk_tree_dfs_plan(&tree, TOKS, dfs_ord, &tree_wmask);
    const uint32_t tree_lmask = ((1U << TOKS) - 1U) & ~tree_wmask;
    RF_CHECK(RF_HIP_CHECK(hipMemset(d_st_ref, 0, (size_t)SLOTS * SLOT_STRIDE * sizeof(float))));
    RF_CHECK(RF_HIP_CHECK(hipMemset(d_st_got, 0, (size_t)SLOTS * SLOT_STRIDE * sizeof(float))));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_st_ref + (size_t)FROM_SLOT * SLOT_STRIDE, st0,
                                    SLOT_STRIDE * sizeof(float), hipMemcpyHostToDevice)));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_st_got + (size_t)FROM_SLOT * SLOT_STRIDE, st0,
                                    SLOT_STRIDE * sizeof(float), hipMemcpyHostToDevice)));
    for (uint32_t ly = 0; ly < LAYERS; ly++) {
        const struct rf_ring r_ref = {.base = d_st_ref + (size_t)ly * STATE,
                                      .stride = SLOT_STRIDE,
                                      .slots = SLOTS,
                                      .from = FROM_SLOT};
        const struct rf_ring r_got = {.base = d_st_got + (size_t)ly * STATE,
                                      .stride = SLOT_STRIDE,
                                      .slots = SLOTS,
                                      .from = FROM_SLOT};
        const float *m_ly = d_mixed + (size_t)ly * TOKS * MIXED_TOK;
        const float *g_ly = d_gates + (size_t)ly * TOKS * GATE_TOK;
        const float *gt_ly = d_gate + (size_t)ly * TOKS * H * V;
        const float *dt_ly = d_dt + (size_t)ly * H;
        const float *a_ly = d_a + (size_t)ly * H;
        const float *nw_ly = d_nw + (size_t)ly * H * V;
        struct rf_nemochonk_delta_gated_args dga_ref = {
            .mixed = m_ly,
            .alpha = g_ly,
            .beta = g_ly + H,
            .gate_token = GATE_TOK,
            .dt_bias = dt_ly,
            .a = a_ly,
            .gate = gt_ly,
            .norm_weight = nw_ly,
            .tree = &tree,
            .state = r_ref,
            .out = d_out_ref,
            .heads = H,
            .tokens = TOKS,
            .write_state_mask = (1U << TOKS) - 1U,
            .norm_eps = eps,
        };
        const struct rf_nemochonk_delta_gated_args dga = {
            .mixed = m_ly,
            .alpha = g_ly,
            .beta = g_ly + H,
            .gate_token = GATE_TOK,
            .dt_bias = dt_ly,
            .a = a_ly,
            .gate = gt_ly,
            .norm_weight = nw_ly,
            .tree = &tree,
            .state = r_got,
            .log_dst = d_log + (size_t)ly * LOG_FLOATS,
            .out = d_out_got,
            .heads = H,
            .tokens = TOKS,
            .write_state_mask = tree_wmask,
            .log_mask = tree_lmask,
            .norm_eps = eps,
        };
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_gated(&dga_ref, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(rf_nemochonk_delta_gated(&dga, nullptr))) &&
            download(out_ref, d_out_ref, (size_t)TOKS * H * V * sizeof(float)) &&
            download(out_got, d_out_got, (size_t)TOKS * H * V * sizeof(float))) {
            RF_CHECK_MEM_EQ(out_got, out_ref, (size_t)TOKS * H * V * sizeof(float));
        }
    }
    verify_delta_replay_tree_nodes(&tree, TOKS, H, LAYERS, STATE, SLOT_STRIDE, LOG_FLOATS, SLOTS,
                                   FROM_SLOT, tree_wmask, d_st_got, d_st_ref, d_log, st_got,
                                   st_ref);

    expect_invalid(rf_nemochonk_delta_gated(nullptr, nullptr));
    expect_invalid(rf_nemochonk_delta_replay(nullptr, nullptr));

    release(d_out_got);
    release(d_out_ref);
    release(d_log);
    release(d_st_got);
    release(d_st_ref);
    release(d_nw);
    release(d_a);
    release(d_dt);
    release(d_gate);
    release(d_gates);
    release(d_mixed);
    free(st_got);
    free(st_ref);
    free(out_got);
    free(out_ref);
    free(st0);
    free(nw);
    free(a);
    free(dt);
    free(gate);
    free(gates);
    free(mixed);
}

static void check_moe_prefill_fast_latent(uint32_t latent, uint64_t seed)
{
    enum : uint32_t {
        EXPERTS = 5,
        FF_K = 384,
        USED = 2,
        TOKENS = 115,
        PICKS = TOKENS * USED,
    };
    const size_t up_row_bytes = ((size_t)latent / 32U) * 17U;
    const size_t up_stride = (size_t)FF_K * up_row_bytes;
    const size_t down_row_bytes = ((size_t)FF_K / 32U) * 17U;
    const size_t down_stride = (size_t)latent * down_row_bytes;
    uint8_t *up_h = zalloc((size_t)EXPERTS * up_stride);
    uint8_t *down_h = zalloc((size_t)EXPERTS * down_stride);
    uint16_t *lat16_h = zalloc((size_t)TOKENS * latent * sizeof(uint16_t));
    int32_t *ids_h = zalloc((size_t)PICKS * sizeof(int32_t));
    uint16_t *y16_got = zalloc((size_t)PICKS * FF_K * sizeof(uint16_t));
    uint16_t *y16_ref = zalloc((size_t)PICKS * FF_K * sizeof(uint16_t));
    float *up_f32 = zalloc((size_t)PICKS * FF_K * sizeof(float));
    float *out_ref = zalloc((size_t)PICKS * latent * sizeof(float));
    float *out_got = zalloc((size_t)PICKS * latent * sizeof(float));

    for (size_t i = 0; i < (size_t)EXPERTS * up_stride; i++) {
        up_h[i] = (uint8_t)splitmix64(&seed);
    }
    for (size_t b = 0; b < (size_t)EXPERTS * up_stride; b += 17U) {
        up_h[b] = (uint8_t)(122U + (up_h[b] % 8U));
    }
    for (size_t i = 0; i < (size_t)EXPERTS * down_stride; i++) {
        down_h[i] = (uint8_t)splitmix64(&seed);
    }
    for (size_t b = 0; b < (size_t)EXPERTS * down_stride; b += 17U) {
        down_h[b] = (uint8_t)(122U + (down_h[b] % 8U));
    }
    for (size_t i = 0; i < (size_t)TOKENS * latent; i++) {
        lat16_h[i] = rf_float_to_half(random_float(&seed, 1.2f));
    }
    const uint32_t target_counts[EXPERTS] = {0, 11, 32, 79, 108};
    uint32_t idx = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        for (uint32_t c = 0; c < target_counts[e]; c++) {
            ids_h[idx++] = (int32_t)e;
        }
    }
    for (uint32_t i = PICKS - 1U; i > 0U; i--) {
        const uint32_t j = (uint32_t)(splitmix64(&seed) % (i + 1U));
        const int32_t tmp = ids_h[i];
        ids_h[i] = ids_h[j];
        ids_h[j] = tmp;
    }

    uint8_t *d_up = upload(up_h, (size_t)EXPERTS * up_stride);
    uint8_t *d_down_raw = upload(down_h, (size_t)EXPERTS * down_stride);
    uint8_t *d_down_paired = upload(nullptr, (size_t)EXPERTS * down_stride);
    uint16_t *d_lat16 = upload(lat16_h, (size_t)TOKENS * latent * sizeof(uint16_t));
    int32_t *d_ids = upload(ids_h, (size_t)PICKS * sizeof(int32_t));
    struct rf_moe_sorted *d_sorted = upload(nullptr, sizeof(struct rf_moe_sorted));
    float *d_up_f32 = upload(nullptr, (size_t)PICKS * FF_K * sizeof(float));
    uint16_t *d_y16_ref = upload(nullptr, (size_t)PICKS * FF_K * sizeof(uint16_t));
    uint16_t *d_y16_got = upload(nullptr, (size_t)PICKS * FF_K * sizeof(uint16_t));
    float *d_out_ref = upload(nullptr, (size_t)PICKS * latent * sizeof(float));
    float *d_out_got = upload(nullptr, (size_t)PICKS * latent * sizeof(float));

    const float clamp = 7.0f;
    if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_mxfp4_pair_repack(d_down_raw, d_down_paired, EXPERTS,
                                                             latent, FF_K, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, PICKS, EXPERTS, d_sorted, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_mxfp4(d_up, up_stride, FF_K, latent, d_sorted, PICKS,
                                                USED, d_lat16, d_up_f32, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_relu2(d_up_f32, PICKS * FF_K, clamp, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_to_f16(d_up_f32, FF_K, PICKS, FF_K, d_y16_ref, FF_K, nullptr))) &&
        RF_CHECK(
            RF_HIP_CHECK(rf_moe_gemm_mxfp4_relu2_f16(d_up, up_stride, FF_K, latent, d_sorted, PICKS,
                                                     USED, d_lat16, clamp, d_y16_got, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_mxfp4(d_down_raw, down_stride, latent, FF_K, d_sorted,
                                                PICKS, 1, d_y16_got, d_out_ref, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_mxfp4_paired(d_down_paired, down_stride, latent, FF_K,
                                                       d_sorted, PICKS, d_y16_got, d_out_got,
                                                       nullptr))) &&
        download(y16_ref, d_y16_ref, (size_t)PICKS * FF_K * sizeof(uint16_t)) &&
        download(y16_got, d_y16_got, (size_t)PICKS * FF_K * sizeof(uint16_t)) &&
        download(out_ref, d_out_ref, (size_t)PICKS * latent * sizeof(float)) &&
        download(out_got, d_out_got, (size_t)PICKS * latent * sizeof(float))) {
        size_t bad_u16 = 0;
        for (size_t i = 0; i < (size_t)PICKS * FF_K; i++) {
            const int diff = (int)y16_got[i] - (int)y16_ref[i];
            if (diff < -1 || diff > 1) {
                bad_u16++;
            }
        }
        RF_CHECK_UINT_EQ(bad_u16, 0);
        RF_CHECK_MEM_EQ(out_got, out_ref, (size_t)PICKS * latent * sizeof(float));
    }

    release(d_out_got);
    release(d_out_ref);
    release(d_y16_got);
    release(d_y16_ref);
    release(d_up_f32);
    release(d_sorted);
    release(d_ids);
    release(d_lat16);
    release(d_down_paired);
    release(d_down_raw);
    release(d_up);
    free(out_got);
    free(out_ref);
    free(up_f32);
    free(y16_ref);
    free(y16_got);
    free(ids_h);
    free(lat16_h);
    free(down_h);
    free(up_h);
}

RF_TEST(moe_prefill_fast_matches_reference_bit_for_bit)
{
    require_gpu();
    /* Test both the 256-row-aligned 8x8 byte-transposed fast path (512) and the ragged fallback
     * path (384 = 256 + 128) bit-for-bit against rf_moe_gemm_mxfp4. */
    check_moe_prefill_fast_latent(512, 40401);
    check_moe_prefill_fast_latent(384, 40402);
}

/* Exercises 512-key-tile 8-wave indexer_score_prefill (including heads > 4 overflow) and 256-thread
 * 13-bit vectorized indexer_select (odd score_stride, clustered 36K scores, and 10-bit Pass 1
 * refinement when a 13-bit bucket holds > 3552 elements without falling back to 4 DRAM passes). */
RF_TEST(dsa_prefill_long_select_and_overflow_heads_match_reference)
{
    require_gpu();
    enum : uint32_t {
        HEADS_OVER = 6, /* > 4: exercises s.q[3] overflow scratch across multiple 512-key tiles */
        IDX_DIM = 128,
        TOKENS = 35,
        POSITIONS = 1105, /* > 1024: spans 3 x 512-key tiles + partial tail */
        LONG_N = 36003,
        LONG_TOPK = 2048,
    };
    const size_t n_keys = (size_t)POSITIONS + TOKENS - 1U;
    const size_t odd_stride = n_keys + 3U; /* odd stride -> unaligned float4 starts on odd tokens */
    uint64_t seed = 51501;
    float *q_idx = zalloc((size_t)TOKENS * HEADS_OVER * IDX_DIM * sizeof(float));
    float *w_idx = zalloc((size_t)TOKENS * HEADS_OVER * sizeof(float));
    uint16_t *k_idx = zalloc(n_keys * IDX_DIM * sizeof(uint16_t));
    double *want_sc = zalloc((size_t)TOKENS * odd_stride * sizeof(double));
    float *got_sc = zalloc((size_t)TOKENS * odd_stride * sizeof(float));
    fill(q_idx, (size_t)TOKENS * HEADS_OVER * IDX_DIM, seed + 1, 1.0f);
    fill(w_idx, (size_t)TOKENS * HEADS_OVER, seed + 2, 1.5f);
    for (size_t i = 0; i < n_keys * IDX_DIM; i++) {
        k_idx[i] = rf_float_to_half(random_float(&seed, 1.0f));
    }
    const float idx_scale = 1.0f / sqrtf((float)(HEADS_OVER * IDX_DIM));
    reference_indexer_score(q_idx, k_idx, w_idx, POSITIONS, HEADS_OVER, IDX_DIM, TOKENS, idx_scale,
                            odd_stride, want_sc);

    float *d_qi = upload(q_idx, (size_t)TOKENS * HEADS_OVER * IDX_DIM * sizeof(float));
    float *d_wi = upload(w_idx, (size_t)TOKENS * HEADS_OVER * sizeof(float));
    uint16_t *d_ki = upload(k_idx, n_keys * IDX_DIM * sizeof(uint16_t));
    float *d_sc = upload(nullptr, (size_t)TOKENS * odd_stride * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_indexer_score_prefill(d_qi, d_ki, nullptr, d_wi, POSITIONS, HEADS_OVER,
                                           IDX_DIM, TOKENS, idx_scale, odd_stride, d_sc, nullptr)));
    RF_REQUIRE(RF_HIP_CHECK(hipMemcpy(got_sc, d_sc, (size_t)TOKENS * odd_stride * sizeof(float),
                                      hipMemcpyDeviceToHost)));
    double worst_sc = 0.0;
    for (uint32_t t = 0; t < TOKENS; t++) {
        for (size_t p = 0; p < odd_stride; p++) {
            const float g = got_sc[t * odd_stride + p];
            if (p >= POSITIONS + t) {
                RF_CHECK(isinf(g) && g < 0.0f);
            } else {
                const double e = fabs((double)g - want_sc[t * odd_stride + p]);
                worst_sc = e > worst_sc ? e : worst_sc;
            }
        }
    }
    RF_CHECK(worst_sc < 5e-3);

    /* 3 tokens x odd stride (36007): token 0 normal clustered scores; token 1 > 3552 scores inside
     * one 13-bit bucket [1.0, 1.0625) exercising 10-bit Pass 1 -> LDS compaction; token 2 ties. */
    enum : uint32_t {
        SEL_TOKS = 3
    };
    const size_t long_stride = LONG_N + 4; /* 36007: odd! */
    float *lsc = zalloc((size_t)SEL_TOKS * long_stride * sizeof(float));
    for (uint32_t p = 0; p < LONG_N + SEL_TOKS; p++) {
        lsc[0 * long_stride + p] = random_float(&seed, 4.0f);
        /* 4200 values in [1.0, 1.0625) share one 13-bit bin, but spread across 1024 10-bit bins. */
        lsc[1 * long_stride + p] =
            p < 4200U ? (1.0f + 0.0620f * ((float)p / 4200.0f)) : random_float(&seed, 0.9f);
        lsc[2 * long_stride + p] = (float)(int32_t)((p * 17U) % 53U) * 0.25f;
    }
    float *d_lsc = upload(lsc, (size_t)SEL_TOKS * long_stride * sizeof(float));
    uint32_t *d_lvis = upload(nullptr, (size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t));
    uint32_t *d_fvis = upload(nullptr, (size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t));
    const size_t sel_bytes = rf_nemochonk_indexer_select_scratch_bytes(SEL_TOKS);
    void *d_sel_sc = upload(nullptr, sel_bytes);
    uint32_t *lvis = zalloc((size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t));
    uint32_t *fvis = zalloc((size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t));
    if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_select(d_lsc, LONG_N, LONG_TOPK, SEL_TOKS,
                                                          long_stride, d_lvis, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(
            d_lsc, LONG_N, LONG_TOPK, SEL_TOKS, long_stride, d_sel_sc, d_fvis, nullptr))) &&
        download(lvis, d_lvis, (size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t)) &&
        download(fvis, d_fvis, (size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t))) {
        for (uint32_t t = 0; t < SEL_TOKS; t++) {
            check_indexer_selection(lsc + (size_t)t * long_stride, lvis + (size_t)t * LONG_TOPK,
                                    LONG_N + t, LONG_TOPK);
        }
        RF_CHECK_MEM_EQ(lvis, fvis, (size_t)SEL_TOKS * LONG_TOPK * sizeof(uint32_t));
    }

    release(d_sel_sc);
    release(d_fvis);
    release(d_lvis);
    release(d_lsc);
    release(d_sc);
    release(d_ki);
    release(d_wi);
    release(d_qi);
    free(fvis);
    free(lvis);
    free(lsc);
    free(got_sc);
    free(want_sc);
    free(k_idx);
    free(w_idx);
    free(q_idx);
}

RF_TEST(router_latent_q8_0_and_col_moe_tail_are_bit_exact)
{
    require_gpu();
    enum : uint32_t {
        ROT_ROWS = 99, /* awkward non-multiple-of-32 router rows */
        LAT_ROWS = 70, /* awkward non-multiple-of-32 latent rows */
        K = 640,       /* 20 Q8_0 blocks */
        X_STRIDE = 644,
        ROT_STRIDE = 104,
        LAT_STRIDE = 77,
        MAX_T = 13,      /* > 8: exercises 8 + 5 chunking and R_LAT/R_ROT = 1, 2, 3, 4 */
        TAIL_ROWS = 100, /* multiple of 4, NOT multiple of 32 or 128: partial tail wave & WG */
        DOWN_K = 512,
        TAIL_LAT_K = 1024, /* 32 Q8_0 blocks > rx_tile_blocks (24): multi-tile LDS loop */
    };
    uint64_t seed = 63001;
    uint16_t *h_rot = zalloc((size_t)ROT_ROWS * K * sizeof(uint16_t));
    for (size_t i = 0; i < (size_t)ROT_ROWS * K; i++) {
        const float f = random_float(&seed, 1.0f);
        uint32_t u = 0;
        memcpy(&u, &f, sizeof u);
        h_rot[i] = (uint16_t)(u >> 16);
    }
    uint16_t *d_rot = upload(h_rot, (size_t)ROT_ROWS * K * sizeof(uint16_t));
    free(h_rot);

    float *d_x = random_device((size_t)MAX_T * X_STRIDE, 63002, 1.2f);
    uint8_t *d_lat_q8 = random_q8_0(LAT_ROWS, K, 63003);
    float *d_ry_ref = upload(nullptr, (size_t)MAX_T * ROT_STRIDE * sizeof(float));
    float *d_ly_ref = upload(nullptr, (size_t)MAX_T * LAT_STRIDE * sizeof(float));
    float *d_ry_got = upload(nullptr, (size_t)MAX_T * ROT_STRIDE * sizeof(float));
    float *d_ly_got = upload(nullptr, (size_t)MAX_T * LAT_STRIDE * sizeof(float));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ry_ref, 0, (size_t)MAX_T * ROT_STRIDE * sizeof(float))));
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ly_ref, 0, (size_t)MAX_T * LAT_STRIDE * sizeof(float))));

    for (uint32_t t = 0; t < MAX_T; t++) {
        RF_REQUIRE(RF_HIP_CHECK(
            rf_matvec_bf16_tokens(d_rot, ROT_ROWS, K, d_x + (size_t)t * X_STRIDE, X_STRIDE,
                                  d_ry_ref + (size_t)t * ROT_STRIDE, ROT_STRIDE, 1, nullptr)));
        RF_REQUIRE(RF_HIP_CHECK(
            rf_matvec_q8_0_tokens(d_lat_q8, LAT_ROWS, K, d_x + (size_t)t * X_STRIDE, X_STRIDE,
                                  d_ly_ref + (size_t)t * LAT_STRIDE, LAT_STRIDE, 1, nullptr)));
    }

    const uint32_t counts[] = {1, 2, 3, 4, 5, 7, 8, MAX_T};
    for (size_t ci = 0; ci < sizeof counts / sizeof counts[0]; ci++) {
        const uint32_t n = counts[ci];
        RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ry_got, 0, (size_t)n * ROT_STRIDE * sizeof(float))));
        RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ly_got, 0, (size_t)n * LAT_STRIDE * sizeof(float))));
        const struct rf_nemochonk_router_latent_q8_args ab = {
            .router_bf16 = d_rot,
            .router_y = d_ry_got,
            .router_y_stride = ROT_STRIDE,
            .router_rows = ROT_ROWS,
            .latent_q8_0 = d_lat_q8,
            .latent_y = d_ly_got,
            .latent_y_stride = LAT_STRIDE,
            .latent_rows = LAT_ROWS,
            .x = d_x,
            .x_stride = X_STRIDE,
            .k = K,
            .tokens = n,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_router_latent_q8_0(&ab, nullptr)));
        RF_CHECK(same_bytes(d_ry_got, d_ry_ref, (size_t)n * ROT_STRIDE * sizeof(float)));
        RF_CHECK(same_bytes(d_ly_got, d_ly_ref, (size_t)n * LAT_STRIDE * sizeof(float)));
        if (n <= RF_BATCH_MAX) {
            RF_REQUIRE(
                RF_HIP_CHECK(hipMemset(d_ry_got, 0, (size_t)n * ROT_STRIDE * sizeof(float))));
            RF_REQUIRE(RF_HIP_CHECK(rf_matvec_bf16_tokens(d_rot, ROT_ROWS, K, d_x, X_STRIDE,
                                                          d_ry_got, ROT_STRIDE, n, nullptr)));
            RF_CHECK(same_bytes(d_ry_got, d_ry_ref, (size_t)n * ROT_STRIDE * sizeof(float)));
        }
    }

    const struct rf_nemochonk_router_latent_q8_args lat_only = {
        .latent_q8_0 = d_lat_q8,
        .latent_y = d_ly_got,
        .latent_y_stride = LAT_STRIDE,
        .latent_rows = LAT_ROWS,
        .x = d_x,
        .x_stride = X_STRIDE,
        .k = K,
        .tokens = 5,
    };
    RF_REQUIRE(RF_HIP_CHECK(hipMemset(d_ly_got, 0, (size_t)5U * LAT_STRIDE * sizeof(float))));
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_router_latent_q8_0(&lat_only, nullptr)));
    RF_CHECK(same_bytes(d_ly_got, d_ly_ref, (size_t)5U * LAT_STRIDE * sizeof(float)));

    expect_invalid(rf_nemochonk_router_latent_q8_0(nullptr, nullptr));
    struct rf_nemochonk_router_latent_q8_args bad = lat_only;
    bad.tokens = RF_NEMOCHONK_BATCH_MAX + 1u;
    expect_invalid(rf_nemochonk_router_latent_q8_0(&bad, nullptr));
    bad = lat_only;
    bad.k = 48; /* not multiple of 32 */
    expect_invalid(rf_nemochonk_router_latent_q8_0(&bad, nullptr));

    /* Verify partial-wave col_q4k_partial_kernel (TAIL_ROWS = 100) and multi-tile LDS
     * col_moe_tail_kernel (TAIL_LAT_K = 1024 > 768) across T = 1, 2, 5, 8. */
    uint8_t *d_down_q4 = random_q4_k(TAIL_ROWS, DOWN_K, 63010);
    uint8_t *d_tail_lat = random_q8_0(TAIL_ROWS, TAIL_LAT_K, 63011);
    void *d_col_buf = upload(nullptr, rf_nemochonk_col_q4k_bytes(TAIL_ROWS, DOWN_K));
    float *d_scratch = upload(nullptr, rf_nemochonk_col_q8_scratch_bytes(TAIL_ROWS));
    struct rf_nemochonk_col_q4k col_q4 = {0};
    RF_REQUIRE(RF_HIP_CHECK(
        rf_nemochonk_col_q4k_build(d_down_q4, TAIL_ROWS, DOWN_K, d_col_buf, &col_q4, nullptr)));

    float *h_sh = zalloc((size_t)8U * DOWN_K * sizeof(float));
    for (size_t i = 0; i < (size_t)8U * DOWN_K; i++) {
        const float r = random_float(&seed, 1.0f);
        h_sh[i] = r > 0.3f ? r * r : 0.0f;
    }
    float *d_sh = upload(h_sh, (size_t)8U * DOWN_K * sizeof(float));
    free(h_sh);
    float *d_rt = random_device((size_t)8U * TAIL_LAT_K, 63012, 1.0f);
    float *d_tail_t1 = upload(nullptr, (size_t)8U * TAIL_ROWS * sizeof(float));
    float *d_tail_b = upload(nullptr, (size_t)8U * TAIL_ROWS * sizeof(float));
    for (uint32_t t = 0; t < 8u; t++) {
        const struct rf_nemochonk_col_q4k_moe_tail_args t1 = {
            .down = &col_q4,
            .shared_x = d_sh + (size_t)t * DOWN_K,
            .latent_w = d_tail_lat,
            .routed_x = d_rt + (size_t)t * TAIL_LAT_K,
            .latent_k = TAIL_LAT_K,
            .tokens = 1,
            .scratch = d_scratch,
            .out = d_tail_t1 + (size_t)t * TAIL_ROWS,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k_moe_tail(&t1, nullptr)));
    }
    const uint32_t tail_ns[] = {2, 4, 5, 8};
    for (size_t bi = 0; bi < sizeof tail_ns / sizeof tail_ns[0]; bi++) {
        const uint32_t n = tail_ns[bi];
        const struct rf_nemochonk_col_q4k_moe_tail_args tb = {
            .down = &col_q4,
            .shared_x = d_sh,
            .latent_w = d_tail_lat,
            .routed_x = d_rt,
            .latent_k = TAIL_LAT_K,
            .tokens = n,
            .scratch = d_scratch,
            .out = d_tail_b,
        };
        RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_col_gemv_q4k_moe_tail(&tb, nullptr)));
        RF_CHECK(same_bytes(d_tail_b, d_tail_t1, (size_t)n * TAIL_ROWS * sizeof(float)));
    }

    release(d_tail_b);
    release(d_tail_t1);
    release(d_rt);
    release(d_sh);
    release(d_scratch);
    release(d_col_buf);
    release(d_tail_lat);
    release(d_down_q4);
    release(d_ly_got);
    release(d_ry_got);
    release(d_ly_ref);
    release(d_ry_ref);
    release(d_lat_q8);
    release(d_x);
    release(d_rot);
}

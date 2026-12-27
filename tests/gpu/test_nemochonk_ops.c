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
    RF_REQUIRE(
        RF_HIP_CHECK(rf_nemochonk_indexer_score(d_qi, d_ki, d_wi, POSITIONS, IDX_HEADS, IDX_DIM,
                                                TOKENS, idx_scale, stride, d_sc, nullptr)));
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
    RF_CHECK(rf_nemochonk_indexer_score(d_qi, d_ki, d_wi, 0, IDX_HEADS, IDX_DIM, 1, idx_scale,
                                        stride, d_sc, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_nemochonk_indexer_score_prefill(d_qi, d_ki, d_wi, 0, IDX_HEADS, IDX_DIM, 1,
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
    RF_REQUIRE(RF_HIP_CHECK(rf_nemochonk_indexer_score_prefill(d_qi, d_ki, d_wi, POSITIONS,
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

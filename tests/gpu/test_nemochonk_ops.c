/*
 * GPU tier: NemoChonk kernels (rf_nemochonk_ops.h) against CPU references written here, on
 * awkward sizes: head counts and widths the model does not have, attention over more
 * positions than a workgroup has threads, ties among the router's experts, and the limits.
 */

#include "rf_gpu.h"
#include "rf_half.h"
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
                                                 d_probs, d_ids, nullptr))) &&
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
    float probs[EXPERTS];
    fill(probs, EXPERTS, 140, 1.0f);
    for (size_t e = 0; e < EXPERTS; e++) {
        probs[e] = fabsf(probs[e]);
    }
    const int32_t ids[USED] = {39, 0, 7, 3, 21, 22, 5, 11, 30};
    const float scale = 3.16f;
    float *d_probs = upload(probs, sizeof probs);
    int32_t *d_ids = upload(ids, sizeof ids);
    float *d_weights = upload(nullptr, USED * sizeof(float));
    float got[USED];
    for (int tiny = 0; tiny < 2; tiny++) {
        if (tiny) { /* a sum under 2^-14 is clamped to it */
            for (size_t e = 0; e < EXPERTS; e++) {
                probs[e] = 1e-7f;
            }
            RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_probs, probs, sizeof probs, hipMemcpyHostToDevice)));
        }
        double sum = 0.0;
        for (size_t i = 0; i < USED; i++) {
            sum += (double)probs[ids[i]];
        }
        const float total = fmaxf((float)sum, 6.103515625e-5f);
        if (RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route_weights(d_probs, EXPERTS, d_ids, USED, 1,
                                                             scale, d_weights, nullptr))) &&
            download(got, d_weights, sizeof got)) {
            for (size_t i = 0; i < USED; i++) {
                RF_CHECK(rf_test_same_float(got[i], probs[ids[i]] / total * scale));
            }
        }
    }
    release(d_weights);
    release(d_ids);
    release(d_probs);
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
    expect_invalid(
        rf_nemochonk_route(f, f, RF_NEMOCHONK_ROUTE_EXPERTS_MAX + 1, 1, false, 1, f, ids, nullptr));
    expect_invalid(
        rf_nemochonk_route(f, f, 64, RF_NEMOCHONK_ROUTE_USED_MAX + 1, false, 1, f, ids, nullptr));
    expect_invalid(rf_nemochonk_route(f, f, 4, 5, false, 1, f, ids, nullptr));
    expect_invalid(rf_nemochonk_route_weights(f, 64, ids, RF_NEMOCHONK_ROUTE_USED_MAX + 1, 1, 1.0f,
                                              f, nullptr));
    /* nothing to do is no error */
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(f, h, h, 1, 0, 8, 1, 1.0f, f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention(f, h, h, 1, 1, 8, 0, 1.0f, f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_attention_prefill(f, h, h, 1, 4, 256, 0, 1.0f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(f, f, 0, 0, false, 1, f, ids, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(f, f, 4, 1, false, 0, f, ids, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route_weights(f, 64, ids, 0, 1, 1.0f, f, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route_weights(f, 64, ids, 4, 0, 1.0f, f, nullptr)));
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
    RF_CHECK(RF_HIP_CHECK(
        rf_nemochonk_route(logits, bias, experts, used, false, PASS, probs[0], ids[0], nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route_weights(probs[0], experts, ids[0], used, PASS, 3.16f,
                                                     weights[0], nullptr)));
    for (size_t t = 0; t < PASS; t++) {
        float *p = probs[1] + t * experts;
        int32_t *i = ids[1] + t * used;
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route(logits + t * experts, bias, experts, used, false,
                                                 1, p, i, nullptr)));
        RF_CHECK(RF_HIP_CHECK(rf_nemochonk_route_weights(p, experts, i, used, 1, 3.16f,
                                                         weights[1] + t * used, nullptr)));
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

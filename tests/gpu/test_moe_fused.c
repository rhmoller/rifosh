/*
 * GPU tier: the two fused MoE kernels against CPU references.
 *
 *   rf_moe_matvec_situ_q4_k    gate+up with SITU on its output; reference rf_matvec_ref of
 *                              the gate and up rows, then rf_situ
 *   rf_moe_matvec_sum_q8_0/q5_0/mxfp4  down with the router-weighted sum on its output;
 *                              reference rf_moe_matvec_sum_ref
 *
 * Outputs are pre-filled with NaN, so an unwritten value fails.
 */

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_moe.h"
#include "rf_quant.h"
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
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0; /* [0, 1) */
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

/*
 * Fills `bytes` of blocks of `type`: copies of the fixture's blocks if it is given, otherwise
 * random bytes with a random f16 between 2^-12 and 2^-5 in each of the first `halves` fields.
 */
static void fill_blocks(enum rf_qtype type, uint8_t *dst, size_t bytes, size_t halves,
                        uint64_t seed, const uint8_t *fixture, size_t fixture_bytes)
{
    const size_t block_bytes = rf_qtype_block_bytes(type);
    const size_t fixture_blocks = fixture_bytes / block_bytes;
    uint64_t state = seed;
    for (size_t b = 0; b < bytes / block_bytes; b++) {
        uint8_t *block = dst + b * block_bytes;
        if (fixture != nullptr) {
            memcpy(block, fixture + (b % fixture_blocks) * block_bytes, block_bytes);
            continue;
        }
        for (size_t i = 0; i < block_bytes; i++) {
            block[i] = (uint8_t)splitmix64(&state);
        }
        if (type == RF_MXFP4) { /* an E8M0 scale, 2^-10 .. 2^-1 (halved as ggml's) */
            block[0] = (uint8_t)(118 + splitmix64(&state) % 10);
            continue;
        }
        for (size_t i = 0; i < halves; i++) {
            const uint64_t r = splitmix64(&state);
            const uint16_t d = (uint16_t)((3 + r % 8) << 10 | ((r >> 8) & 0x3FFU));
            memcpy(block + 2 * i, &d, 2);
        }
    }
}

/* Loads tests/data/<name>_blocks.bin, or fails the test and returns false. */
static bool load_fixture(const char *name, uint8_t **data, size_t *size)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s_blocks.bin", RIFOSH_TEST_DATA_DIR, name);
    if (!rf_read_file(path, data, size)) {
        rf_test_fail(__FILE__, __LINE__, "cannot read %s", path);
        return false;
    }
    return true;
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* Copies host bytes to a new device buffer; null on failure. */
static void *upload(const void *host, size_t bytes)
{
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, bytes))) {
        return nullptr;
    }
    if (!RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice))) {
        (void)RF_HIP_CHECK(hipFree(device));
        return nullptr;
    }
    return device;
}

/* Reports at most a few mismatches per case, then a count. */
struct mismatches {
    const char *what;
    size_t count;
};

static void mismatch(struct mismatches *m, size_t index, double got, double want, double tol)
{
    if (m->count++ < 5) {
        rf_test_fail(__FILE__, __LINE__, "%s: [%zu] = %.9g, want %.9g (tolerance %.3g)", m->what,
                     index, got, want, tol);
    }
}

static void mismatch_summary(const struct mismatches *m)
{
    if (m->count > 5) {
        rf_test_fail(__FILE__, __LINE__, "%s: %zu mismatches in all", m->what, m->count);
    }
}

/* --- gate+up with SITU ------------------------------------------------------------------- */

struct situ_case {
    const char *name;
    uint32_t experts;
    uint32_t rows; /* gate and up rows together */
    uint32_t k;
    uint32_t n_ids;
    const int32_t *ids;
    bool shared_input;
    float beta;
    float linear_beta;
    bool fixture;
};

/*
 * The tolerance on situ(g, u) when g and u are each known to eg and eu: how far SITU moves at
 * the corners of that box, plus a few float roundings of the result.
 */
static double situ_tolerance(float g, float u, double eg, double eu, float beta, float lb)
{
    const double at = (double)rf_situ(g, u, beta, lb);
    double tol = 0.0;
    for (unsigned corner = 0; corner < 4; corner++) {
        const double dg = (corner & 1U) != 0 ? eg : -eg;
        const double du = (corner & 2U) != 0 ? eu : -eu;
        const double moved =
            (double)rf_situ((float)((double)g + dg), (float)((double)u + du), beta, lb);
        tol = fmax(tol, fabs(moved - at));
    }
    return tol + 1e-6 * fabs(at) + 1e-30;
}

static void check_situ(const struct situ_case *c, const uint8_t *weights, size_t expert_stride,
                       const float *x, const float *s)
{
    const uint32_t half = c->rows / 2;
    float *y = malloc(c->rows * sizeof *y);
    double *mag = malloc(c->rows * sizeof *mag);
    if (y == nullptr || mag == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of memory");
        free(y);
        free(mag);
        return;
    }
    struct mismatches m = {c->name, 0};
    for (uint32_t i = 0; i < c->n_ids; i++) {
        const uint8_t *expert = weights + (size_t)c->ids[i] * expert_stride;
        const float *xi = x + (c->shared_input ? 0 : (size_t)i * c->k);
        RF_CHECK(rf_matvec_ref(RF_Q4_K, expert, c->rows, c->k, xi, y, mag));
        for (uint32_t j = 0; j < half; j++) {
            const float g = y[j];
            const float u = y[half + j];
            const double want = (double)rf_situ(g, u, c->beta, c->linear_beta);
            const double tol =
                situ_tolerance(g, u, 1e-5 * mag[j], 1e-5 * mag[half + j], c->beta, c->linear_beta);
            const double got = (double)s[(size_t)i * half + j];
            if (!(fabs(got - want) <= tol)) {
                mismatch(&m, (size_t)i * half + j, got, want, tol);
            }
        }
    }
    mismatch_summary(&m);
    free(y);
    free(mag);
}

static void run_situ_case(const struct situ_case *c)
{
    const size_t expert_stride = (size_t)c->rows * rf_qtype_row_bytes(RF_Q4_K, c->k);
    const size_t weight_bytes = c->experts * expert_stride;
    const size_t inputs = c->shared_input ? 1 : c->n_ids;
    const size_t s_count = (size_t)c->n_ids * (c->rows / 2);
    uint8_t *fixture = nullptr;
    size_t fixture_bytes = 0;
    uint8_t *weights = malloc(weight_bytes);
    float *x = malloc(inputs * c->k * sizeof *x);
    float *s = malloc(s_count * sizeof *s);
    bool ok = weights != nullptr && x != nullptr && s != nullptr &&
              (!c->fixture || load_fixture("q4_k", &fixture, &fixture_bytes));
    RF_CHECK(ok);
    uint8_t *d_weights = nullptr;
    float *d_x = nullptr;
    float *d_s = nullptr;
    int32_t *d_ids = nullptr;
    if (ok) {
        fill_blocks(RF_Q4_K, weights, weight_bytes, 2, 0x5170 + c->rows, fixture, fixture_bytes);
        uint64_t state = 0xA11CE + c->k;
        for (size_t i = 0; i < inputs * c->k; i++) {
            x[i] = random_float(&state, 1.5f);
        }
        for (size_t i = 0; i < s_count; i++) {
            s[i] = NAN;
        }
        d_weights = upload(weights, weight_bytes);
        d_x = upload(x, inputs * c->k * sizeof *x);
        d_s = upload(s, s_count * sizeof *s);
        d_ids = upload(c->ids, c->n_ids * sizeof *c->ids);
        ok = d_weights != nullptr && d_x != nullptr && d_s != nullptr && d_ids != nullptr &&
             RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_situ_q4_k(
                 d_weights, expert_stride, c->rows, c->k, d_ids, c->n_ids, d_x,
                 c->shared_input ? 0 : c->k, c->beta, c->linear_beta, d_s, nullptr))) &&
             RF_CHECK(RF_HIP_CHECK(hipMemcpy(s, d_s, s_count * sizeof *s, hipMemcpyDeviceToHost)));
    }
    if (ok) {
        check_situ(c, weights, expert_stride, x, s);
    }
    (void)RF_HIP_CHECK(hipFree(d_ids));
    (void)RF_HIP_CHECK(hipFree(d_s));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_weights));
    free(fixture);
    free(s);
    free(x);
    free(weights);
}

RF_TEST(situ_q4_k_matches_reference)
{
    require_gpu();
    const int32_t model_ids[] = {8, 0, 3, 5, 1, 7, 2, 6};
    const int32_t repeated[] = {2, 2, 0, 1, 2};
    const int32_t two[] = {1, 0};
    const struct situ_case cases[] = {
        /* The model's shape: 2304 rows (1152 gate, 1152 up) of 2304, one shared input. */
        {"situ model shape", 9, 2304, 2304, 8, model_ids, true, 4.0f, 25.0f, false},
        /* 74 rows: the last workgroup is part empty. k = 512 takes the run-time loop. Repeated
         * experts, one input each, another beta, and up used as is (linear_beta 0). */
        {"situ small", 3, 74, 512, 5, repeated, false, 2.0f, 0.0f, false},
        /* Real blocks from the model (and its edge cases), at the model's k. */
        {"situ fixture", 2, 64, 2304, 2, two, true, 4.0f, 25.0f, true},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        run_situ_case(&cases[i]);
    }
}

/* --- down with the weighted sum ---------------------------------------------------------- */

typedef hipError_t (*sum_launcher)(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                   uint32_t k, const int32_t *ids, const float *expert_weights,
                                   uint32_t n_ids, const float *x, float *y, hipStream_t stream);

struct sum_format {
    enum rf_qtype type;
    sum_launcher launch;
    const char *fixture;
};

static const struct sum_format sum_q8_0 = {RF_Q8_0, rf_moe_matvec_sum_q8_0, "q8_0"};
static const struct sum_format sum_q5_0 = {RF_Q5_0, rf_moe_matvec_sum_q5_0, "q5_0"};
static const struct sum_format sum_mxfp4 = {RF_MXFP4, rf_moe_matvec_sum_mxfp4, "mxfp4"};

struct sum_case {
    const char *name;
    uint32_t experts;
    uint32_t rows;
    uint32_t k;
    uint32_t n_ids;
    const int32_t *ids;
    const float *router; /* n_ids router weights */
    bool fixture;
};

static void check_sum(const struct sum_format *f, const struct sum_case *c, const uint8_t *weights,
                      size_t expert_stride, const float *x, const float *y)
{
    float *want = malloc(c->rows * sizeof *want);
    double *mag = malloc(c->rows * sizeof *mag);
    if (want == nullptr || mag == nullptr ||
        !RF_CHECK(rf_moe_matvec_sum_ref(f->type, weights, expert_stride, c->rows, c->k, c->ids,
                                        c->router, c->n_ids, x, want, mag))) {
        free(want);
        free(mag);
        return;
    }
    char what[96];
    snprintf(what, sizeof what, "%s %s", f->fixture, c->name);
    struct mismatches m = {what, 0};
    for (uint32_t r = 0; r < c->rows; r++) {
        const double tol = 1e-5 * mag[r] + 1e-30;
        if (!(fabs((double)y[r] - (double)want[r]) <= tol)) {
            mismatch(&m, r, (double)y[r], (double)want[r], tol);
        }
    }
    mismatch_summary(&m);
    free(want);
    free(mag);
}

static void run_sum_case(const struct sum_format *f, const struct sum_case *c)
{
    const size_t expert_stride = (size_t)c->rows * rf_qtype_row_bytes(f->type, c->k);
    const size_t weight_bytes = c->experts * expert_stride;
    const size_t x_count = (size_t)c->n_ids * c->k;
    uint8_t *fixture = nullptr;
    size_t fixture_bytes = 0;
    uint8_t *weights = malloc(weight_bytes);
    float *x = malloc(x_count * sizeof *x);
    float *y = malloc(c->rows * sizeof *y);
    bool ok = weights != nullptr && x != nullptr && y != nullptr &&
              (!c->fixture || load_fixture(f->fixture, &fixture, &fixture_bytes));
    RF_CHECK(ok);
    uint8_t *d_weights = nullptr;
    float *d_x = nullptr;
    float *d_y = nullptr;
    float *d_router = nullptr;
    int32_t *d_ids = nullptr;
    if (ok) {
        fill_blocks(f->type, weights, weight_bytes, 1, 0x5050 + c->rows, fixture, fixture_bytes);
        uint64_t state = 0xD0E5 + c->k;
        for (size_t i = 0; i < x_count; i++) {
            x[i] = random_float(&state, 3.0f);
        }
        for (uint32_t r = 0; r < c->rows; r++) {
            y[r] = NAN;
        }
        d_weights = upload(weights, weight_bytes);
        d_x = upload(x, x_count * sizeof *x);
        d_y = upload(y, c->rows * sizeof *y);
        d_router = upload(c->router, c->n_ids * sizeof *c->router);
        d_ids = upload(c->ids, c->n_ids * sizeof *c->ids);
        ok = d_weights != nullptr && d_x != nullptr && d_y != nullptr && d_router != nullptr &&
             d_ids != nullptr &&
             RF_CHECK(RF_HIP_CHECK(f->launch(d_weights, expert_stride, c->rows, c->k, d_ids,
                                             d_router, c->n_ids, d_x, d_y, nullptr))) &&
             RF_CHECK(RF_HIP_CHECK(hipMemcpy(y, d_y, c->rows * sizeof *y, hipMemcpyDeviceToHost)));
    }
    if (ok) {
        check_sum(f, c, weights, expert_stride, x, y);
    }
    (void)RF_HIP_CHECK(hipFree(d_ids));
    (void)RF_HIP_CHECK(hipFree(d_router));
    (void)RF_HIP_CHECK(hipFree(d_y));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_weights));
    free(fixture);
    free(y);
    free(x);
    free(weights);
}

static void run_sum_cases(const struct sum_format *f)
{
    const int32_t model_ids[] = {8, 0, 3, 5, 1, 7, 2, 6};
    /* Router weights after the scale of 8, as the model produces them: they sum to 8. */
    const float model_router[] = {1.9f, 1.3f, 1.1f, 0.9f, 0.8f, 0.7f, 0.7f, 0.6f};
    const int32_t repeated[] = {1, 1, 0};
    const float odd_router[] = {0.5f, -2.0f, 0.0f};
    const int32_t one[] = {1};
    const float unit[] = {1.0f};
    const int32_t two[] = {1, 0};
    const float pair[] = {3.0f, 5.0f};
    /* 32 experts: their partials for a row of k = 1152 (19 floats each) leave LDS room for only
     * 26 rows, so the tile is narrower than sum_tile_rows_wanted. */
    int32_t many[32];
    float many_router[32];
    for (int i = 0; i < 32; i++) {
        many[i] = i % 3;
        many_router[i] = 0.25f * (float)(i % 5) - 0.5f;
    }
    const struct sum_case cases[] = {
        /* The model's shape: 8 experts, 2304 rows of 1152. */
        {"model shape", 9, 2304, 1152, 8, model_ids, model_router, false},
        /* 37 rows: one full tile and a partial one. k = 320 takes the run-time loop. A
         * repeated expert, a negative and a zero weight. */
        {"small", 2, 37, 320, 3, repeated, odd_router, false},
        /* One expert, the smallest k. */
        {"single", 2, 33, 64, 1, one, unit, false},
        /* Real blocks from the model, at the model's k. */
        {"fixture", 2, 64, 1152, 2, two, pair, true},
        {"narrow tile", 3, 70, 1152, 32, many, many_router, false},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        run_sum_case(f, &cases[i]);
    }
}

RF_TEST(sum_q8_0_matches_reference)
{
    require_gpu();
    run_sum_cases(&sum_q8_0);
}

RF_TEST(sum_q5_0_matches_reference)
{
    require_gpu();
    run_sum_cases(&sum_q5_0);
}

/* MXFP4, whose unit is 128 weights: the cases above with k a multiple of 128. */
RF_TEST(sum_mxfp4_matches_reference)
{
    require_gpu();
    const int32_t latent_ids[] = {8, 0, 3, 5, 1, 7, 2, 6, 9, 4};
    /* ten router weights that sum to the latent MoE's scale of 3.16 */
    const float latent_router[] = {0.52f, 0.44f, 0.38f, 0.33f, 0.30f,
                                   0.28f, 0.27f, 0.24f, 0.21f, 0.19f};
    const int32_t repeated[] = {1, 1, 0};
    const float odd_router[] = {0.5f, -2.0f, 0.0f};
    const int32_t one[] = {1};
    const float unit[] = {1.0f};
    const int32_t two[] = {1, 0};
    const float pair[] = {3.0f, 5.0f};
    /* 32 experts at k = 4096: 34 floats each a row (32 partials, a float of padding by row, the
     * weighted value), so 15 rows fit LDS, not 32 */
    int32_t many[32];
    float many_router[32];
    for (int i = 0; i < 32; i++) {
        many[i] = i % 3;
        many_router[i] = 0.25f * (float)(i % 5) - 0.5f;
    }
    const struct sum_case cases[] = {
        /* a latent MoE's down: 10 experts, 768 rows of 4096 */
        {"latent shape", 10, 768, 4096, 10, latent_ids, latent_router, false},
        {"small", 2, 37, 384, 3, repeated, odd_router, false},
        {"single", 2, 33, 128, 1, one, unit, false},
        /* No fixture case: its edge blocks' scales (up to 2^126) overflow float, and whether a
         * weighted sum of such rows is inf or finite depends on the order of its additions.
         * test_moe_matvec runs the fixture's blocks; two experts with weights 3 and 5 here. */
        {"two", 2, 64, 768, 2, two, pair, false},
        {"narrow tile", 3, 70, 4096, 32, many, many_router, false},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        run_sum_case(&sum_mxfp4, &cases[i]);
    }
}

/*
 * The products are added in order of expert. With one expert three times and weights 1e8,
 * -1e8, 1, in order the first two cancel exactly and leave d * 1 = d. In any other order d
 * is lost to rounding against d * 1e8. d itself comes from a run with one expert and weight 1,
 * which computes it the same way.
 */
static void check_sum_order(const struct sum_format *f)
{
    enum : size_t {
        ROWS = 40,
        K = 128
    };
    const size_t expert_stride = ROWS * rf_qtype_row_bytes(f->type, K);
    static uint8_t weights[(size_t)ROWS * 4 * 34]; /* the largest: Q8_0, 4 blocks a row */
    static float x[(size_t)3 * K];
    fill_blocks(f->type, weights, expert_stride, 1, 0x0D3E, nullptr, 0);
    uint64_t state = 0x0D3E;
    for (size_t i = 0; i < 3 * K; i++) {
        x[i] = random_float(&state, 3.0f);
    }
    memcpy(x + K, x, K * sizeof *x); /* the same input for all three */
    memcpy(x + 2 * K, x, K * sizeof *x);
    const int32_t ids[3] = {0, 0, 0};
    const float router[3] = {1e8f, -1e8f, 1.0f};
    const float one = 1.0f;
    float d[ROWS] = {0};
    float y[ROWS] = {0};
    for (size_t r = 0; r < ROWS; r++) {
        y[r] = NAN; /* so that a row the kernel skips fails */
    }
    uint8_t *d_weights = upload(weights, expert_stride);
    float *d_x = upload(x, sizeof x);
    int32_t *d_ids = upload(ids, sizeof ids);
    float *d_router = upload(router, sizeof router);
    float *d_one = upload(&one, sizeof one);
    float *d_y = upload(y, sizeof y);
    const bool ok = d_weights != nullptr && d_x != nullptr && d_ids != nullptr &&
                    d_router != nullptr && d_one != nullptr && d_y != nullptr &&
                    RF_CHECK(RF_HIP_CHECK(f->launch(d_weights, expert_stride, ROWS, K, d_ids, d_one,
                                                    1, d_x, d_y, nullptr))) &&
                    RF_CHECK(RF_HIP_CHECK(hipMemcpy(d, d_y, sizeof d, hipMemcpyDeviceToHost))) &&
                    RF_CHECK(RF_HIP_CHECK(f->launch(d_weights, expert_stride, ROWS, K, d_ids,
                                                    d_router, 3, d_x, d_y, nullptr))) &&
                    RF_CHECK(RF_HIP_CHECK(hipMemcpy(y, d_y, sizeof y, hipMemcpyDeviceToHost)));
    if (ok) {
        size_t wrong = 0;
        for (size_t r = 0; r < ROWS; r++) {
            wrong += !rf_test_same_float(y[r], d[r]);
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    (void)RF_HIP_CHECK(hipFree(d_y));
    (void)RF_HIP_CHECK(hipFree(d_one));
    (void)RF_HIP_CHECK(hipFree(d_router));
    (void)RF_HIP_CHECK(hipFree(d_ids));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_weights));
}

RF_TEST(sum_adds_experts_in_order)
{
    require_gpu();
    check_sum_order(&sum_q8_0);
    check_sum_order(&sum_q5_0);
    check_sum_order(&sum_mxfp4);
}

/* --- argument checks ----------------------------------------------------------------------- */

RF_TEST(bad_arguments_are_rejected_without_launching)
{
    require_gpu();
    void *mem = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&mem, 4096)));
    uint8_t *w = mem;
    float *f = mem;
    const int32_t *ids = mem;
    const hipError_t invalid = hipErrorInvalidValue;
    const hipError_t success = hipSuccess;

    hipError_t e = rf_moe_matvec_situ_q4_k(w, 1152, 3, 256, ids, 1, f, 0, 4.0f, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* odd rows */
    e = rf_moe_matvec_situ_q4_k(w, 1152, 4, 256, ids, 1, f, 0, 0.0f, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* beta 0 */
    e = rf_moe_matvec_situ_q4_k(w, 1152, 4, 256, ids, 1, f, 0, NAN, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* beta NaN */
    e = rf_moe_matvec_situ_q4_k(w, 1152, 4, 100, ids, 1, f, 0, 4.0f, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* k not whole blocks */
    e = rf_moe_matvec_situ_q4_k(w, 1152, 4, 256, ids, 1, f + 1, 0, 4.0f, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* x not 16-byte aligned */
    e = rf_moe_matvec_situ_q4_k(w, 1152, 0, 256, ids, 1, f, 0, 4.0f, 25.0f, f, nullptr);
    RF_CHECK_INT_EQ(e, success); /* nothing to do */

    const sum_launcher sums[] = {rf_moe_matvec_sum_q8_0, rf_moe_matvec_sum_q5_0};
    for (size_t i = 0; i < 2; i++) {
        e = sums[i](w, 64, 2, 100, ids, f, 1, f, f, nullptr);
        RF_CHECK_INT_EQ(e, invalid); /* k not a multiple of 64 */
        e = sums[i](w + 2, 64, 2, 64, ids, f, 1, f, f, nullptr);
        RF_CHECK_INT_EQ(e, invalid); /* weights not 4-byte aligned */
        e = sums[i](w, 66, 2, 64, ids, f, 1, f, f, nullptr);
        RF_CHECK_INT_EQ(e, invalid); /* expert stride not a multiple of 4 */
        e = sums[i](w, 64, 2, 64, ids, f, 1, f + 1, f, nullptr);
        RF_CHECK_INT_EQ(e, invalid); /* x not 16-byte aligned */
        e = sums[i](w, 64, 2, 1152, ids, f, 1000, f, f, nullptr);
        RF_CHECK_INT_EQ(e, invalid); /* one row of partials for 1000 experts exceeds LDS */
        e = sums[i](w, 64, 0, 64, ids, f, 1, f, f, nullptr);
        RF_CHECK_INT_EQ(e, success);
        e = sums[i](w, 64, 2, 64, ids, f, 0, f, f, nullptr);
        RF_CHECK_INT_EQ(e, success);
    }
    e = rf_moe_matvec_sum_mxfp4(w, 68, 2, 64, ids, f, 1, f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* k not a multiple of 128 */
    e = rf_moe_matvec_sum_mxfp4(w + 1, 68, 2, 128, ids, f, 1, f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* weights not 4-byte aligned */
    e = rf_moe_matvec_sum_mxfp4(w, 17, 2, 128, ids, f, 1, f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* expert stride not a multiple of 4 */
    e = rf_moe_matvec_sum_mxfp4(w, 68, 2, 128, ids, f, 1, f + 1, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* x not 16-byte aligned */
    e = rf_moe_matvec_sum_mxfp4(w, 68, 2, 4096, ids, f, 500, f, f, nullptr);
    RF_CHECK_INT_EQ(e, invalid); /* one row of partials for 500 experts exceeds LDS */
    e = rf_moe_matvec_sum_mxfp4(w, 68, 0, 128, ids, f, 1, f, f, nullptr);
    RF_CHECK_INT_EQ(e, success);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    (void)RF_HIP_CHECK(hipFree(mem));
}

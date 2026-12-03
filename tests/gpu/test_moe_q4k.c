/*
 * rf_moe_matvec_q4k against the CPU reference rf_q4k_matvec_ref, on shapes that do not
 * divide evenly, repeated and out-of-order expert choices, shared and per-expert inputs, and
 * the extreme blocks of the gguf-py fixture.
 */

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_q4k.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    FIXTURE_BLOCKS = 64
};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* A random half between 2^-12 and 2^-5, the range of real Q4_K scales. */
static uint16_t random_scale_half(uint64_t *state)
{
    const uint64_t r = splitmix64(state);
    const uint64_t exponent = 3 + r % 8; /* biased: 2^-12 .. 2^-5 */
    return (uint16_t)(exponent << 10 | ((r >> 8) & 0x3FFU));
}

/*
 * Fills `blocks` Q4_K blocks. With fixture blocks, block i copies fixture block
 * i % FIXTURE_BLOCKS; otherwise the bytes are random with realistic scales.
 */
static void fill_blocks(uint8_t *dst, size_t blocks, uint64_t seed, const uint8_t *fixture)
{
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *block = dst + b * RF_Q4K_BLOCK_BYTES;
        if (fixture != nullptr) {
            memcpy(block, fixture + (b % FIXTURE_BLOCKS) * RF_Q4K_BLOCK_BYTES, RF_Q4K_BLOCK_BYTES);
            continue;
        }
        for (size_t i = 0; i < RF_Q4K_BLOCK_BYTES; i += 8) {
            const uint64_t r = splitmix64(&state);
            memcpy(block + i, &r, 8);
        }
        const uint16_t d = random_scale_half(&state);
        const uint16_t dmin = random_scale_half(&state);
        memcpy(block, &d, 2);
        memcpy(block + 2, &dmin, 2);
    }
}

struct moe_case {
    uint32_t experts;
    uint32_t rows;
    uint32_t k;
    uint32_t n_ids;
    const int32_t *ids;
    bool shared_input;
    const uint8_t *fixture; /* null: random blocks */
};

/* A case's sizes and host buffers. */
struct case_buffers {
    size_t expert_stride;
    size_t weight_bytes;
    size_t x_stride;
    size_t x_count;
    size_t y_count;
    uint8_t *weights;
    float *x;
    float *y;
    float *want;
    double *magnitude;
};

/* Runs the kernel on the filled host buffers and compares with the reference. */
static void check_case(const struct moe_case *c, const struct case_buffers *h)
{
    uint8_t *d_weights = nullptr;
    float *d_x = nullptr;
    float *d_y = nullptr;
    int32_t *d_ids = nullptr;
    const size_t x_bytes = h->x_count * sizeof *h->x;
    const size_t y_bytes = h->y_count * sizeof *h->y;
    const size_t id_bytes = c->n_ids * sizeof *d_ids;
    bool ok =
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_weights, h->weight_bytes))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_x, x_bytes))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_y, y_bytes))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_ids, id_bytes))) &&
        RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(d_weights, h->weights, h->weight_bytes, hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_x, h->x, x_bytes, hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_ids, c->ids, id_bytes, hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemset(d_y, 0xFF, y_bytes))) && /* NaN */
        RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_q4k(d_weights, h->expert_stride, c->rows, c->k, d_ids,
                                                c->n_ids, d_x, h->x_stride, d_y, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(h->y, d_y, y_bytes, hipMemcpyDeviceToHost)));

    for (uint32_t s = 0; ok && s < c->n_ids; s++) {
        rf_q4k_matvec_ref(h->weights + (size_t)c->ids[s] * h->expert_stride, c->rows, c->k,
                          h->x + s * h->x_stride, h->want, h->magnitude);
        for (uint32_t r = 0; r < c->rows; r++) {
            /* Float accumulation in another order: judge the error against the sum of |terms|. */
            const float got = h->y[(size_t)s * c->rows + r];
            const double want = (double)h->want[r];
            if (!rf_test_near((double)got, want, 1e-5 * h->magnitude[r] + 1e-30, 0.0)) {
                rf_test_fail(__FILE__, __LINE__,
                             "k %u, selected %u (expert %d), row %u: %.9g, expected %.9g "
                             "(magnitude %.3g)",
                             c->k, s, c->ids[s], r, (double)got, want, h->magnitude[r]);
                ok = false;
            }
        }
    }

    (void)RF_HIP_CHECK(hipFree(d_ids));
    (void)RF_HIP_CHECK(hipFree(d_y));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_weights));
}

static void run_case(const struct moe_case *c)
{
    struct case_buffers h = {
        .expert_stride = (size_t)c->rows * (c->k / RF_Q4K_BLOCK_WEIGHTS) * RF_Q4K_BLOCK_BYTES,
        .x_stride = c->shared_input ? 0 : c->k,
        .x_count = c->shared_input ? c->k : (size_t)c->n_ids * c->k,
        .y_count = (size_t)c->n_ids * c->rows,
    };
    h.weight_bytes = c->experts * h.expert_stride;
    h.weights = malloc(h.weight_bytes);
    h.x = malloc(h.x_count * sizeof *h.x);
    h.y = malloc(h.y_count * sizeof *h.y);
    h.want = malloc(c->rows * sizeof *h.want);
    h.magnitude = malloc(c->rows * sizeof *h.magnitude);

    if (h.weights == nullptr || h.x == nullptr || h.y == nullptr || h.want == nullptr ||
        h.magnitude == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of host memory");
    } else {
        fill_blocks(h.weights, h.weight_bytes / RF_Q4K_BLOCK_BYTES, c->rows * 31 + c->k,
                    c->fixture);
        uint64_t state = 0xC0FFEE;
        for (size_t i = 0; i < h.x_count; i++) {
            h.x[i] = (float)((double)(splitmix64(&state) >> 11) * 0x1p-53 * 4.0 - 2.0);
        }
        check_case(c, &h);
    }

    free(h.magnitude);
    free(h.want);
    free(h.y);
    free(h.x);
    free(h.weights);
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

RF_TEST(model_shape_with_shared_input)
{
    require_gpu();
    /* gate+up of one visit: 8 of the experts, 2304 x 2304 each, one shared input. Fewer experts
     * than the model's 128 keep the test fast; the indexing is the same. */
    static const int32_t ids[8] = {11, 3, 0, 15, 7, 12, 1, 9};
    run_case(&(struct moe_case){
        .experts = 16, .rows = 2304, .k = 2304, .n_ids = 8, .ids = ids, .shared_input = true});
}

RF_TEST(per_expert_inputs_and_repeated_experts)
{
    require_gpu();
    static const int32_t ids[5] = {2, 2, 0, 4, 2};
    run_case(&(struct moe_case){
        .experts = 5, .rows = 37, .k = 2304, .n_ids = 5, .ids = ids, .shared_input = false});
}

RF_TEST(generic_row_length)
{
    require_gpu();
    /* k other than 2304 takes the kernel's run-time loop. */
    static const int32_t ids[3] = {1, 0, 2};
    run_case(&(struct moe_case){
        .experts = 3, .rows = 9, .k = 256, .n_ids = 3, .ids = ids, .shared_input = true});
    run_case(&(struct moe_case){
        .experts = 3, .rows = 41, .k = 1280, .n_ids = 3, .ids = ids, .shared_input = false});
}

RF_TEST(fixture_blocks_including_extremes)
{
    require_gpu();
    uint8_t *fixture = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(RIFOSH_TEST_DATA_DIR "/q4k_blocks.bin", &fixture, &size));
    RF_REQUIRE(size == (size_t)FIXTURE_BLOCKS * RF_Q4K_BLOCK_BYTES);
    static const int32_t ids[2] = {1, 0};
    run_case(&(struct moe_case){.experts = 2,
                                .rows = 13,
                                .k = 2304,
                                .n_ids = 2,
                                .ids = ids,
                                .shared_input = true,
                                .fixture = fixture});
    free(fixture);
}

RF_TEST(rejects_bad_arguments_without_launching)
{
    require_gpu();
    void *mem = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&mem, 4096)));
    const uint8_t *w = mem;
    const int32_t *ids = mem;
    float *d = mem;
    struct {
        const uint8_t *weights;
        size_t expert_stride;
        const float *x;
        size_t x_stride;
        uint32_t rows;
        uint32_t k;
        uint32_t n_ids;
        hipError_t want;
    } const cases[] = {
        {w, 0, d, 0, 1, 0, 1, hipErrorInvalidValue},       /* k 0 */
        {w, 0, d, 0, 1, 300, 1, hipErrorInvalidValue},     /* k not a multiple of 256 */
        {w + 4, 0, d, 0, 1, 256, 1, hipErrorInvalidValue}, /* weights misaligned */
        {w, 8, d, 0, 1, 256, 1, hipErrorInvalidValue},     /* expert stride misaligned */
        {w, 0, d + 1, 0, 1, 256, 1, hipErrorInvalidValue}, /* x misaligned */
        {w, 0, d, 3, 1, 256, 1, hipErrorInvalidValue},     /* x stride misaligned */
        {w, 0, d, 0, 0, 256, 1, hipSuccess},               /* no rows: nothing to do */
        {w, 0, d, 0, 1, 256, 0, hipSuccess},               /* no experts: nothing to do */
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        const hipError_t got =
            rf_moe_matvec_q4k(cases[i].weights, cases[i].expert_stride, cases[i].rows, cases[i].k,
                              ids, cases[i].n_ids, cases[i].x, cases[i].x_stride, d, nullptr);
        if (got != cases[i].want) {
            rf_test_fail(__FILE__, __LINE__, "case %zu: %s, expected %s", i, hipGetErrorName(got),
                         hipGetErrorName(cases[i].want));
        }
    }
    (void)RF_HIP_CHECK(hipFree(mem));
}

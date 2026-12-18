/*
 * The MoE matvec kernels (rf_kernels.h) against the CPU reference rf_matvec_ref, for each weight
 * format: the model's own shapes, shapes that do not divide evenly, repeated and out-of-order
 * expert choices, shared and per-expert inputs, run-time row lengths, the extreme blocks of
 * the gguf-py fixtures, and argument checking.
 */

#include "rf_file.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef hipError_t (*launcher)(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                               uint32_t k, const int32_t *ids, uint32_t n_ids, const float *x,
                               size_t x_stride, float *y, hipStream_t stream);

struct format {
    enum rf_qtype type;
    launcher launch;
    const char *fixture; /* tests/data/<fixture>_blocks.bin */
    size_t halves;       /* f16 fields at the start of each block */
    size_t weight_align; /* required alignment of weights and expert_stride */
    uint32_t k_multiple; /* k must be a positive multiple of this */
    /* MXFP4: the block's first byte, its E8M0 scale, is e_low + a random 0 .. e_span - 1 */
    unsigned e_low;
    unsigned e_span;    /* 0: no such byte */
    double input_scale; /* inputs are this times a random -2 .. 2 */
};

static const struct format q4_k = {RF_Q4_K, rf_moe_matvec_q4_k, "q4_k", 2, 16, 256, 0, 0, 1.0};
static const struct format q8_0 = {RF_Q8_0, rf_moe_matvec_q8_0, "q8_0", 1, 4, 64, 0, 0, 1.0};
static const struct format q5_0 = {RF_Q5_0, rf_moe_matvec_q5_0, "q5_0", 1, 4, 64, 0, 0, 1.0};
/* scales 2^-10 .. 2^-1 (halved as ggml's: the codes are twice the values) */
static const struct format mxfp4 = {RF_MXFP4, rf_moe_matvec_mxfp4, "mxfp4", 0, 4, 128, 118, 10,
                                    1.0};
/* only the subnormal scales, e 0 and 1 (2^-128 and 2^-127), with inputs to match */
static const struct format mxfp4_tiny = {RF_MXFP4, rf_moe_matvec_mxfp4, "mxfp4", 0, 4, 128, 0, 2,
                                         0x1p100};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* A random half between 2^-12 and 2^-5, the range of real block scales. */
static uint16_t random_scale_half(uint64_t *state)
{
    const uint64_t r = splitmix64(state);
    const uint64_t exponent = 3 + r % 8; /* biased: 2^-12 .. 2^-5 */
    return (uint16_t)(exponent << 10 | ((r >> 8) & 0x3FFU));
}

struct moe_case {
    const struct format *format;
    uint32_t experts;
    uint32_t rows;
    uint32_t k;
    uint32_t n_ids;
    const int32_t *ids;
    bool shared_input;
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

/*
 * Fills the weights. With a fixture, block i copies fixture block i % fixture_blocks;
 * otherwise the bytes are random with realistic scales.
 */
static void fill_weights(const struct format *f, const struct case_buffers *h, uint64_t seed,
                         const uint8_t *fixture, size_t fixture_blocks)
{
    const size_t block_bytes = rf_qtype_block_bytes(f->type);
    const size_t blocks = h->weight_bytes / block_bytes;
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *block = h->weights + b * block_bytes;
        if (fixture != nullptr) {
            memcpy(block, fixture + (b % fixture_blocks) * block_bytes, block_bytes);
            continue;
        }
        for (size_t i = 0; i < block_bytes; i++) {
            block[i] = (uint8_t)splitmix64(&state);
        }
        for (size_t i = 0; i < f->halves; i++) {
            const uint16_t d = random_scale_half(&state);
            memcpy(block + 2 * i, &d, 2);
        }
        if (f->e_span > 0) {
            block[0] = (uint8_t)(f->e_low + splitmix64(&state) % f->e_span);
        }
    }
}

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
        RF_CHECK(RF_HIP_CHECK(c->format->launch(d_weights, h->expert_stride, c->rows, c->k, d_ids,
                                                c->n_ids, d_x, h->x_stride, d_y, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(h->y, d_y, y_bytes, hipMemcpyDeviceToHost)));

    const char *name = rf_qtype_name(c->format->type);
    for (uint32_t s = 0; ok && s < c->n_ids; s++) {
        ok = RF_CHECK(rf_matvec_ref(c->format->type,
                                    h->weights + (size_t)c->ids[s] * h->expert_stride, c->rows,
                                    c->k, h->x + s * h->x_stride, h->want, h->magnitude));
        for (uint32_t r = 0; ok && r < c->rows; r++) {
            /* Float accumulation in another order: judge the error against the sum of |terms|. */
            const float got = h->y[(size_t)s * c->rows + r];
            const double want = (double)h->want[r];
            if (!rf_test_near((double)got, want, 1e-5 * h->magnitude[r] + 1e-30, 0.0)) {
                rf_test_fail(__FILE__, __LINE__,
                             "%s, k %u, selected %u (expert %d), row %u: %.9g, expected %.9g "
                             "(magnitude %.3g)",
                             name, c->k, s, c->ids[s], r, (double)got, want, h->magnitude[r]);
                ok = false;
            }
        }
    }

    (void)RF_HIP_CHECK(hipFree(d_ids));
    (void)RF_HIP_CHECK(hipFree(d_y));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_weights));
}

/* Runs one case: random weights, or the format's fixture blocks if use_fixture. */
static void run_case(const struct moe_case *c, bool use_fixture)
{
    const struct format *f = c->format;
    const size_t row_bytes = c->k / rf_qtype_block_weights(f->type) * rf_qtype_block_bytes(f->type);
    struct case_buffers h = {
        .expert_stride = (size_t)c->rows * row_bytes,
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

    uint8_t *fixture = nullptr;
    size_t fixture_size = 0;
    if (use_fixture) {
        char path[512];
        (void)snprintf(path, sizeof path, "%s/%s_blocks.bin", RIFOSH_TEST_DATA_DIR, f->fixture);
        (void)RF_CHECK(rf_read_file(path, &fixture, &fixture_size));
    }

    if (h.weights == nullptr || h.x == nullptr || h.y == nullptr || h.want == nullptr ||
        h.magnitude == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "out of host memory");
    } else if (use_fixture && fixture == nullptr) {
        /* reported above */
    } else {
        fill_weights(f, &h, c->rows * 31 + c->k, fixture,
                     fixture_size / rf_qtype_block_bytes(f->type));
        uint64_t state = 0xC0FFEE;
        for (size_t i = 0; i < h.x_count; i++) {
            h.x[i] = (float)(((double)(splitmix64(&state) >> 11) * 0x1p-53 * 4.0 - 2.0) *
                             f->input_scale);
        }
        check_case(c, &h);
    }

    free(fixture);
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

static const int32_t eight_ids[8] = {11, 3, 0, 15, 7, 12, 1, 9};
static const int32_t ten_ids[10] = {11, 3, 0, 15, 7, 12, 1, 9, 3, 14};
static const int32_t repeated_ids[5] = {2, 2, 0, 4, 2};
static const int32_t three_ids[3] = {1, 0, 2};
static const int32_t two_ids[2] = {1, 0};

/* Cases for every format: the indexing, partial tiles, and the run-time row length. */
static void run_common_cases(const struct format *f, uint32_t model_k)
{
    /* Repeated experts, per-expert and then shared inputs; 37 rows divides nothing. */
    run_case(&(struct moe_case){f, 5, 37, model_k, 5, repeated_ids, false}, false);
    run_case(&(struct moe_case){f, 5, 37, model_k, 5, repeated_ids, true}, false);
    /* A row length other than the model's takes the kernel's run-time loop. */
    run_case(&(struct moe_case){f, 3, 9, f->k_multiple, 3, three_ids, true}, false);
    run_case(&(struct moe_case){f, 3, 41, 5 * f->k_multiple, 3, three_ids, false}, false);
    /* The fixture's real and extreme blocks. */
    run_case(&(struct moe_case){f, 2, 13, model_k, 2, two_ids, true}, true);
}

RF_TEST(q4_k_gate_up)
{
    require_gpu();
    /* gate+up of one visit: 8 of 16 experts, 2304 x 2304 each, one shared input. Fewer experts
     * than the model's 128 keep the test fast; the indexing is the same. */
    run_case(&(struct moe_case){&q4_k, 16, 2304, 2304, 8, eight_ids, true}, false);
    run_common_cases(&q4_k, 2304);
}

/* The down projection of one visit: 8 of 16 experts, 2304 rows of 1152, an input each. */
static void run_down_cases(const struct format *f)
{
    run_case(&(struct moe_case){f, 16, 2304, 1152, 8, eight_ids, false}, false);
    run_common_cases(f, 1152);
    /* 300 rows end in a partial tile. */
    run_case(&(struct moe_case){f, 3, 300, 1152, 3, three_ids, false}, false);
    /* A row too long for a full tile in LDS: the tile shrinks to fit. */
    run_case(&(struct moe_case){f, 2, 20, 2000 * 64, 2, two_ids, true}, false);
}

RF_TEST(q8_0_down)
{
    require_gpu();
    run_down_cases(&q8_0);
}

RF_TEST(q5_0_down)
{
    require_gpu();
    run_down_cases(&q5_0);
}

/*
 * MXFP4 at the shapes of a latent MoE (10 of 16 experts): up 4096 rows of 768 from one shared
 * input, down 768 rows of 4096 from an input each; then the common cases at k = 768, where a
 * row is 6 units and a workgroup takes more rows, and a row too long for a full tile.
 */
RF_TEST(mxfp4_up_and_down)
{
    require_gpu();
    run_case(&(struct moe_case){&mxfp4, 16, 4096, 768, 10, ten_ids, true}, false);
    run_case(&(struct moe_case){&mxfp4, 16, 768, 4096, 10, ten_ids, false}, false);
    run_common_cases(&mxfp4, 768);
    run_case(&(struct moe_case){&mxfp4, 2, 20, 1000 * 128, 2, two_ids, true}, false);
    /* Subnormal scales: among normal ones (the fixture) they are below the tolerance. */
    run_case(&(struct moe_case){&mxfp4_tiny, 3, 41, 768, 3, three_ids, false}, false);
}

static void check_rejections(const struct format *f)
{
    void *mem = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc(&mem, 4096)));
    const uint8_t *w = mem;
    const int32_t *ids = mem;
    float *d = mem;
    const uint32_t k = f->k_multiple;
    const size_t half_align = f->weight_align / 2;
    struct {
        const uint8_t *weights;
        size_t expert_stride;
        const float *x;
        size_t x_stride;
        uint32_t rows;
        uint32_t k;
        uint32_t n_ids;
        hipError_t want;
        const char *what;
    } const cases[] = {
        {w, 0, d, 0, 1, 0, 1, hipErrorInvalidValue, "k 0"},
        {w, 0, d, 0, 1, k + k / 2, 1, hipErrorInvalidValue, "k not a whole multiple"},
        {w + half_align, 0, d, 0, 1, k, 1, hipErrorInvalidValue, "weights misaligned"},
        {w, half_align, d, 0, 1, k, 1, hipErrorInvalidValue, "expert stride misaligned"},
        {w, 0, d + 1, 0, 1, k, 1, hipErrorInvalidValue, "x misaligned"},
        {w, 0, d, 3, 1, k, 1, hipErrorInvalidValue, "x stride misaligned"},
        {w, 0, d, 0, 0, k, 1, hipSuccess, "no rows"},
        {w, 0, d, 0, 1, k, 0, hipSuccess, "no experts"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        const hipError_t got =
            f->launch(cases[i].weights, cases[i].expert_stride, cases[i].rows, cases[i].k, ids,
                      cases[i].n_ids, cases[i].x, cases[i].x_stride, d, nullptr);
        if (got != cases[i].want) {
            rf_test_fail(__FILE__, __LINE__, "%s, %s: %s, expected %s", rf_qtype_name(f->type),
                         cases[i].what, hipGetErrorName(got), hipGetErrorName(cases[i].want));
        }
    }
    (void)RF_HIP_CHECK(hipFree(mem));
}

RF_TEST(rejects_bad_arguments_without_launching)
{
    require_gpu();
    check_rejections(&q4_k);
    check_rejections(&q8_0);
    check_rejections(&q5_0);
    check_rejections(&mxfp4);
    /* A row whose partials cannot fit in LDS even one row at a time. */
    const hipError_t too_long =
        rf_moe_matvec_q8_0(nullptr, 0, 1, 64 * 16385, nullptr, 1, nullptr, 0, nullptr, nullptr);
    RF_CHECK(too_long == hipErrorInvalidValue);
    RF_CHECK(rf_moe_matvec_mxfp4(nullptr, 0, 1, 128 * 16385, nullptr, 1, nullptr, 0, nullptr,
                                 nullptr) == hipErrorInvalidValue);
}

/* Host memory a test cannot go on without: failure aborts. */
static void *must_alloc(size_t bytes)
{
    void *p = malloc(bytes);
    if (p == nullptr) {
        (void)fputs("test_moe_matvec: out of memory\n", stderr);
        abort();
    }
    return p;
}

/*
 * rf_matvec_q4_k_segments_tokens: several matrices in one launch, each output bit for bit what
 * rf_moe_matvec_q4_k gives for the matrix alone (the same lanes sum in the same order).
 * The shapes are one attention visit's (q, k, v, rel, sink, gate, both conv taps), scaled
 * down, plus an empty segment; inputs are shared by some segments and not others.
 */
static void check_segments(uint32_t k)
{
    enum {
        COUNT = RF_Q4_K_MAX_SEGMENTS
    };
    static const uint32_t rows[COUNT] = {300, 100, 0, 40, 24, 300, 32, 33};
    static const uint32_t input_of[COUNT] = {0, 1, 2, 1, 0, 0, 1, 2};
    const size_t row_bytes = (size_t)k / 256 * rf_qtype_block_bytes(RF_Q4_K);
    struct case_buffers h = {.weight_bytes = 0};
    size_t weight_at[COUNT];
    size_t y_at[COUNT];
    size_t y_count = 0;
    for (size_t s = 0; s < COUNT; s++) {
        weight_at[s] = h.weight_bytes;
        y_at[s] = y_count;
        h.weight_bytes += rows[s] * row_bytes;
        y_count += rows[s];
    }
    h.weights = must_alloc(h.weight_bytes);
    float *x = must_alloc(3 * (size_t)k * sizeof *x);
    float *got = must_alloc(y_count * sizeof *got);
    float *want = must_alloc(y_count * sizeof *want);
    fill_weights(&q4_k, &h, 77 + k, nullptr, 0);
    uint64_t state = 99;
    for (size_t i = 0; i < 3 * (size_t)k; i++) {
        x[i] = (float)((double)(splitmix64(&state) >> 11) * 0x1p-53 * 2.0 - 1.0);
    }
    uint8_t *d_w = nullptr;
    float *d_x = nullptr;
    float *d_got = nullptr;
    float *d_want = nullptr;
    int32_t *d_zero = nullptr;
    bool ok =
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_w, h.weight_bytes))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_x, 3 * (size_t)k * sizeof *x))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_got, y_count * sizeof *got))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_want, y_count * sizeof *got))) &&
        RF_CHECK(RF_HIP_CHECK(hipMalloc((void **)&d_zero, sizeof *d_zero))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemset(d_zero, 0, sizeof *d_zero))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemset(d_got, 0xFF, y_count * sizeof *got))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_w, h.weights, h.weight_bytes, hipMemcpyHostToDevice))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(d_x, x, 3 * (size_t)k * sizeof *x, hipMemcpyHostToDevice)));
    struct rf_q4_k_segment segments[COUNT];
    for (size_t s = 0; ok && s < COUNT; s++) {
        segments[s] = (struct rf_q4_k_segment){.weights = d_w + weight_at[s],
                                               .x = d_x + (size_t)input_of[s] * k,
                                               .y = d_got + y_at[s],
                                               .rows = rows[s]};
        ok =
            RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_q4_k(d_w + weight_at[s], 0, rows[s], k, d_zero, 1,
                                                     segments[s].x, 0, d_want + y_at[s], nullptr)));
    }
    ok = ok &&
         RF_CHECK(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(segments, COUNT, k, 1, nullptr))) &&
         RF_CHECK(
             RF_HIP_CHECK(hipMemcpy(got, d_got, y_count * sizeof *got, hipMemcpyDeviceToHost))) &&
         RF_CHECK(
             RF_HIP_CHECK(hipMemcpy(want, d_want, y_count * sizeof *got, hipMemcpyDeviceToHost)));
    size_t bad = 0;
    for (size_t i = 0; ok && i < y_count; i++) {
        uint32_t got_bits = 0;
        uint32_t want_bits = 0;
        memcpy(&got_bits, &got[i], sizeof got_bits);
        memcpy(&want_bits, &want[i], sizeof want_bits);
        if (got_bits != want_bits && bad++ < 3) {
            printf("    k %u, output %zu: %.9g, expected %.9g\n", k, i, (double)got[i],
                   (double)want[i]);
        }
    }
    RF_CHECK_UINT_EQ(bad, 0);
    (void)RF_HIP_CHECK(hipFree(d_zero));
    (void)RF_HIP_CHECK(hipFree(d_want));
    (void)RF_HIP_CHECK(hipFree(d_got));
    (void)RF_HIP_CHECK(hipFree(d_x));
    (void)RF_HIP_CHECK(hipFree(d_w));
    free(want);
    free(got);
    free(x);
    free(h.weights);
}

RF_TEST(q4_k_segments_match_one_matrix_at_a_time)
{
    require_gpu();
    check_segments(2304); /* the model's k, the unrolled kernel */
    check_segments(512);  /* the run-time loop */
    check_segments(2048); /* Qwen4's k, the kernel of 8 blocks */
}

RF_TEST(q4_k_segments_reject_bad_arguments)
{
    require_gpu();
    void *mem = nullptr;
    if (!RF_CHECK(RF_HIP_CHECK(hipMalloc(&mem, 4096)))) {
        return;
    }
    float *d = mem;
    struct rf_q4_k_segment seg[RF_Q4_K_MAX_SEGMENTS + 1];
    for (size_t s = 0; s <= RF_Q4_K_MAX_SEGMENTS; s++) {
        seg[s] = (struct rf_q4_k_segment){.weights = mem, .x = d, .y = d, .rows = 1};
    }
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, RF_Q4_K_MAX_SEGMENTS + 1, 256, 1, nullptr) ==
             hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, 1, 300, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, 1, 0, 1, nullptr) == hipErrorInvalidValue);
    seg[0].x = d + 1;
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    seg[0].x = d;
    seg[0].weights = (const uint8_t *)mem + 4;
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    seg[0].rows = 0;
    RF_CHECK(rf_matvec_q4_k_segments_tokens(seg, 0, 256, 1, nullptr) == hipSuccess);
    (void)RF_HIP_CHECK(hipFree(mem));
}

/*
 * GPU tier: the prefill matrix products (rf_gemm_q4_k_segments) against the CPU dequantizer,
 * to the f16 rounding of their inputs.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_moe.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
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

static void *host_alloc(size_t bytes)
{
    void *p = calloc(1, bytes > 0 ? bytes : 1);
    if (p == nullptr) {
        abort();
    }
    return p;
}

static float *random_host(size_t n, uint64_t seed, float scale)
{
    float *x = host_alloc(n * sizeof *x);
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        x[i] = uniform(&state, scale);
    }
    return x;
}

static void *to_device(const void *host, size_t bytes)
{
    void *d = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&d, bytes > 0 ? bytes : 1)) ||
        (host != nullptr && !RF_HIP_CHECK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice))) ||
        (host == nullptr && !RF_HIP_CHECK(hipMemset(d, 0, bytes > 0 ? bytes : 1)))) {
        abort();
    }
    return d;
}

static void from_device(void *host, const void *device, size_t bytes)
{
    if (!RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) ||
        !RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost)))) {
        memset(host, 0, bytes);
    }
}

static void release(void *device)
{
    (void)RF_HIP_CHECK(hipFree(device));
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* rows x k of Q4_K with random nibbles and scales, d and dmin around real ones. */
static uint8_t *random_q4_k(uint32_t rows, uint32_t k, uint64_t seed)
{
    const size_t blocks = (size_t)rows * (k / RF_Q4_K_BLOCK_WEIGHTS);
    uint8_t *w = host_alloc(blocks * RF_Q4_K_BLOCK_BYTES);
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t *block = w + b * RF_Q4_K_BLOCK_BYTES;
        for (size_t i = 4; i < RF_Q4_K_BLOCK_BYTES; i++) {
            block[i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.002f + 0.001f * uniform(&state, 1.0f));
        const uint16_t dmin = rf_float_to_half(0.004f + 0.002f * uniform(&state, 1.0f));
        memcpy(block, &d, 2);
        memcpy(block + 2, &dmin, 2);
    }
    return w;
}

struct gemm_case {
    uint32_t rows[3];
    uint32_t k;
    uint32_t tokens;
};

/* Three segments; the second reads the first's input. y_stride pads the third's output. */
static void check_gemm(struct gemm_case c)
{
    const size_t row_bytes = (size_t)(c.k / RF_Q4_K_BLOCK_WEIGHTS) * RF_Q4_K_BLOCK_BYTES;
    const size_t x_stride = (size_t)c.k + 4;
    float *x[2] = {random_host(c.tokens * x_stride, 1, 1.0f),
                   random_host(c.tokens * x_stride, 2, 3.0f)};
    float *dx[2] = {to_device(x[0], c.tokens * x_stride * sizeof(float)),
                    to_device(x[1], c.tokens * x_stride * sizeof(float))};
    struct rf_q4_k_segment seg[3];
    uint8_t *w[3];
    uint8_t *dw[3];
    float *dy[3];
    size_t y_stride[3];
    for (size_t s = 0; s < 3; s++) {
        w[s] = random_q4_k(c.rows[s], c.k, 10 + s);
        y_stride[s] = s == 2 ? c.rows[s] + 3 : c.rows[s];
        dy[s] = to_device(nullptr, c.tokens * y_stride[s] * sizeof(float));
        dw[s] = to_device(w[s], c.rows[s] * row_bytes);
        seg[s] = (struct rf_q4_k_segment){.weights = dw[s],
                                          .x = dx[s == 2 ? 1 : 0],
                                          .y = dy[s],
                                          .rows = c.rows[s],
                                          .x_stride = x_stride,
                                          .y_stride = s == 2 ? y_stride[s] : 0};
    }
    RF_CHECK(RF_HIP_CHECK(rf_gemm_q4_k_segments(seg, 3, c.k, c.tokens, nullptr)));
    float *row = host_alloc(c.k * sizeof *row);
    size_t misses = 0;
    for (size_t s = 0; s < 3; s++) {
        float *y = host_alloc(c.tokens * y_stride[s] * sizeof *y);
        from_device(y, dy[s], c.tokens * y_stride[s] * sizeof *y);
        const float *xs = x[s == 2 ? 1 : 0];
        for (size_t r = 0; r < c.rows[s]; r++) {
            RF_CHECK(
                rf_dequantize(RF_Q4_K, w[s] + r * row_bytes, c.k / RF_Q4_K_BLOCK_WEIGHTS, row));
            for (size_t t = 0; t < c.tokens; t++) {
                double want = 0.0;
                double size = 0.0;
                for (size_t i = 0; i < c.k; i++) {
                    want += (double)row[i] * (double)xs[t * x_stride + i];
                    size += fabs((double)row[i] * (double)xs[t * x_stride + i]);
                }
                /* both factors rounded to f16: 2^-11 relative each, at worst */
                misses += fabs((double)y[t * y_stride[s] + r] - want) > 1e-3 * size;
            }
        }
        free(y);
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(row);
    for (size_t s = 0; s < 3; s++) {
        release(dw[s]);
        release(dy[s]);
        free(w[s]);
    }
    for (size_t i = 0; i < 2; i++) {
        release(dx[i]);
        free(x[i]);
    }
}

RF_TEST(gemm_matches_the_dequantized_product)
{
    require_gpu();
    check_gemm((struct gemm_case){.rows = {128, 24, 32}, .k = 256, .tokens = 1});
    check_gemm((struct gemm_case){.rows = {300, 0, 17}, .k = 512, .tokens = 64});
    check_gemm((struct gemm_case){.rows = {256, 384, 130}, .k = 2304, .tokens = 100});
}

RF_TEST(gemm_refuses_bad_arguments)
{
    require_gpu();
    uint8_t *w = to_device(nullptr, (size_t)RF_Q4_K_BLOCK_BYTES * 16);
    float *x = to_device(nullptr, 1024 * sizeof(float));
    struct rf_q4_k_segment seg = {.weights = w, .x = x, .y = x, .rows = 4};
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 0, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 255, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 0, 256, 1, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_gemm_q4_k_segments(&seg, RF_Q4_K_MAX_SEGMENTS + 1, 256, 1, nullptr) ==
             hipErrorInvalidValue);
    seg.x_stride = 100; /* below k */
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    seg.x_stride = 0;
    seg.x = x + 1; /* misaligned */
    RF_CHECK(rf_gemm_q4_k_segments(&seg, 1, 256, 1, nullptr) == hipErrorInvalidValue);
    release(x);
    release(w);
}

/* --- experts ------------------------------------------------------------------------------ */

enum {
    EXPERTS = 6,
    FF = 384, /* down takes k in 128s; partial row tiles are the dense test's */
    HIDDEN = 256,
    USED = 3
};

/* Random bytes with d (and dmin) set around real ones, blocks of block_bytes. */
static uint8_t *random_blocks(size_t blocks, size_t block_bytes, bool q4_k, uint64_t seed)
{
    if (q4_k) {
        return random_q4_k((uint32_t)blocks, RF_Q4_K_BLOCK_WEIGHTS, seed);
    }
    uint8_t *w = host_alloc(blocks * block_bytes);
    uint64_t state = seed;
    for (size_t b = 0; b < blocks; b++) {
        for (size_t i = 2; i < block_bytes; i++) {
            w[b * block_bytes + i] = (uint8_t)splitmix64(&state);
        }
        const uint16_t d = rf_float_to_half(0.01f + 0.005f * uniform(&state, 1.0f));
        memcpy(w + b * block_bytes, &d, 2);
    }
    return w;
}

/* Pick p of `tokens` tokens: expert (p * 5 + p / 7) % EXPERTS, so some experts get many. */
static int32_t *picks_for(uint32_t tokens)
{
    int32_t *ids = host_alloc((size_t)tokens * USED * sizeof *ids);
    for (uint32_t t = 0; t < tokens; t++) {
        for (uint32_t j = 0; j < USED; j++) {
            const uint32_t p = t * USED + j;
            ids[p] = (int32_t)((t % 2 == 0 ? j : (p * 5 + p / 7)) % EXPERTS);
            for (uint32_t i = 0; i < j; i++) { /* distinct within a token */
                if (ids[t * USED + i] == ids[p]) {
                    ids[p] = (ids[p] + 1) % EXPERTS;
                    i = (uint32_t)-1;
                }
            }
        }
    }
    return ids;
}

static void check_sorted(const struct rf_moe_sorted *sorted, const int32_t *ids, uint32_t picks)
{
    uint32_t seen = 0;
    for (uint32_t t = 0; t < sorted->n_tiles; t++) {
        RF_CHECK(sorted->tile_count[t] >= 1 && sorted->tile_count[t] <= RF_MOE_TILE);
        for (uint32_t i = 0; i < sorted->tile_count[t]; i++) {
            const uint32_t p = sorted->pick[sorted->tile_start[t] + i];
            RF_CHECK(p < picks && ids[p] == (int32_t)sorted->tile_expert[t]);
            RF_CHECK(i == 0 || p > sorted->pick[sorted->tile_start[t] + i - 1]);
            seen++;
        }
    }
    RF_CHECK_UINT_EQ(seen, picks);
}

/* gate+up with SITU, then down (Q8_0 or Q5_0), against the dequantized weights in doubles. */
static void check_experts(uint32_t tokens, bool q8)
{
    const uint32_t picks = tokens * USED;
    int32_t *ids = picks_for(tokens);
    const size_t gu_row = (size_t)(HIDDEN / RF_Q4_K_BLOCK_WEIGHTS) * RF_Q4_K_BLOCK_BYTES;
    const size_t gu_stride = (size_t)2 * FF * gu_row;
    uint8_t *gate_up = random_q4_k(EXPERTS * 2 * FF, HIDDEN, 7);
    const size_t down_bytes = q8 ? RF_Q8_0_BLOCK_BYTES : RF_Q5_0_BLOCK_BYTES;
    const size_t down_row = (FF / 32) * down_bytes;
    uint8_t *down = random_blocks((size_t)EXPERTS * HIDDEN * (FF / 32), down_bytes, false, 8);
    const size_t x_stride = HIDDEN + 8;
    float *x = random_host(tokens * x_stride, 9, 1.0f);
    const float beta = 4.0f;
    const float linear_beta = 25.0f;

    int32_t *d_ids = to_device(ids, picks * sizeof *ids);
    struct rf_moe_sorted *d_sorted = to_device(nullptr, sizeof *d_sorted);
    uint8_t *d_gu = to_device(gate_up, EXPERTS * gu_stride);
    uint8_t *d_down = to_device(down, (size_t)EXPERTS * HIDDEN * down_row);
    float *d_x = to_device(x, tokens * x_stride * sizeof *x);
    float *d_s = to_device(nullptr, (size_t)picks * FF * sizeof(float));
    float *d_y = to_device(nullptr, (size_t)picks * HIDDEN * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_sort(d_ids, picks, EXPERTS, d_sorted, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_gemm_situ_q4_k(d_gu, gu_stride, FF, HIDDEN, d_sorted, picks, USED,
                                                d_x, x_stride, beta, linear_beta, d_s, nullptr)));
    RF_CHECK(RF_HIP_CHECK((q8 ? rf_moe_gemm_q8_0 : rf_moe_gemm_q5_0)(
        d_down, HIDDEN * down_row, HIDDEN, FF, d_sorted, picks, d_s, d_y, nullptr)));
    struct rf_moe_sorted *sorted = host_alloc(sizeof *sorted);
    float *s = host_alloc((size_t)picks * FF * sizeof *s);
    float *y = host_alloc((size_t)picks * HIDDEN * sizeof *y);
    from_device(sorted, d_sorted, sizeof *sorted);
    from_device(s, d_s, (size_t)picks * FF * sizeof *s);
    from_device(y, d_y, (size_t)picks * HIDDEN * sizeof *y);
    check_sorted(sorted, ids, picks);

    float *row = host_alloc((HIDDEN + FF) * sizeof *row); /* a gate or a down row */
    float *up_row = host_alloc(HIDDEN * sizeof *up_row);
    size_t misses = 0;
    for (uint32_t p = 0; p < picks; p++) {
        const uint8_t *e = gate_up + (size_t)ids[p] * gu_stride;
        const float *xp = x + (p / USED) * x_stride;
        for (uint32_t j = 0; j < FF; j++) {
            RF_CHECK(rf_dequantize(RF_Q4_K, e + j * gu_row, HIDDEN / 256, row));
            RF_CHECK(rf_dequantize(RF_Q4_K, e + (FF + j) * gu_row, HIDDEN / 256, up_row));
            double g = 0.0;
            double u = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < HIDDEN; i++) {
                g += (double)row[i] * (double)xp[i];
                u += (double)up_row[i] * (double)xp[i];
                size +=
                    fabs((double)row[i] * (double)xp[i]) + fabs((double)up_row[i] * (double)xp[i]);
            }
            const double want = (double)rf_situ((float)g, (float)u, beta, linear_beta);
            /* situ's slope is at most ~2 in each input here */
            misses += fabs((double)s[(size_t)p * FF + j] - want) > 4e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    for (uint32_t p = 0; p < picks; p++) {
        const uint8_t *e = down + (size_t)ids[p] * HIDDEN * down_row;
        for (uint32_t r = 0; r < HIDDEN; r++) {
            RF_CHECK(rf_dequantize(q8 ? RF_Q8_0 : RF_Q5_0, e + r * down_row, FF / 32, row));
            double want = 0.0;
            double size = 0.0;
            for (uint32_t i = 0; i < FF; i++) {
                want += (double)row[i] * (double)s[(size_t)p * FF + i];
                size += fabs((double)row[i] * (double)s[(size_t)p * FF + i]);
            }
            misses += fabs((double)y[(size_t)p * HIDDEN + r] - want) > 1e-3 * size;
        }
    }
    RF_CHECK_UINT_EQ(misses, 0);
    free(up_row);
    free(row);
    free(y);
    free(s);
    free(sorted);
    release(d_y);
    release(d_s);
    release(d_x);
    release(d_down);
    release(d_gu);
    release(d_sorted);
    release(d_ids);
    free(x);
    free(down);
    free(gate_up);
    free(ids);
}

RF_TEST(expert_gemms_match_the_dequantized_products)
{
    require_gpu();
    check_experts(1, true);
    check_experts(40, true); /* experts with more than a tile of picks */
    check_experts(40, false);
    check_experts(200, false);
}

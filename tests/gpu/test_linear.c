/*
 * rf_linear and rf_linear_f16, the dense products both models take, against the kernels they
 * pick called by hand: 11 tokens are two launches, the second of 3, with inputs further apart
 * than k.
 */

#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_linear.h"
#include "rf_ops.h"
#include "rf_quant.h"
#include "rf_test.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    ROWS = 37,
    K = 512,
    STRIDE = K + 4,
    TOKENS = 11,
};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* A device copy of host bytes, or zeros for null. Failure aborts. */
static void *upload(const void *host, size_t bytes)
{
    void *d = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&d, bytes)) ||
        !RF_HIP_CHECK(host != nullptr ? hipMemcpy(d, host, bytes, hipMemcpyHostToDevice)
                                      : hipMemset(d, 0, bytes))) {
        abort();
    }
    return d;
}

static void release(void *d)
{
    (void)RF_HIP_CHECK(hipFree(d));
}

/* Whether two device arrays of n floats have the same bits. */
static bool same_bits(const float *a, const float *b, size_t n)
{
    float *ha = malloc(n * sizeof *ha);
    float *hb = malloc(n * sizeof *hb);
    const bool same = ha != nullptr && hb != nullptr &&
                      RF_HIP_CHECK(hipMemcpy(ha, a, n * sizeof *ha, hipMemcpyDeviceToHost)) &&
                      RF_HIP_CHECK(hipMemcpy(hb, b, n * sizeof *hb, hipMemcpyDeviceToHost)) &&
                      memcmp(ha, hb, n * sizeof *ha) == 0;
    free(ha);
    free(hb);
    return same;
}

/* ROWS rows of K weights of random bytes, but each block's scales small f16s. */
static uint8_t *random_weights(enum rf_qtype type, uint64_t *state)
{
    const size_t block = rf_qtype_block_bytes(type);
    const size_t blocks = (size_t)ROWS * (K / rf_qtype_block_weights(type));
    uint8_t one[256]; /* a block: Q6_K's 210 bytes at most */
    uint8_t *w = malloc(blocks * block);
    if (w == nullptr || block < 4 || block > sizeof one) {
        abort();
    }
    const size_t d_at = type == RF_Q4_K ? 0 : block - 2; /* Q4_K: d, then dmin; Q6_K: d last */
    const uint8_t small[4] = {0x00, 0x20, 0x00, 0x20};   /* f16 2^-7, twice */
    for (size_t b = 0; b < blocks; b++) {
        for (size_t i = 0; i < block; i++) {
            one[i] = (uint8_t)splitmix64(state);
        }
        memcpy(one + d_at, small, type == RF_Q4_K ? 4 : 2);
        memcpy(w + b * block, one, block);
    }
    return w;
}

static void check(enum rf_qtype type)
{
    uint64_t state = 7 + (uint64_t)type;
    uint8_t *w = random_weights(type, &state);
    float *x = malloc((size_t)TOKENS * STRIDE * sizeof *x);
    if (x == nullptr) {
        abort();
    }
    for (size_t i = 0; i < (size_t)TOKENS * STRIDE; i++) {
        x[i] = (float)((int)(splitmix64(&state) % 2001) - 1000) / 1000.0f;
    }
    const size_t out_bytes = (size_t)TOKENS * ROWS * sizeof(float);
    uint8_t *dw = upload(w, rf_qtype_row_bytes(type, K) * ROWS);
    float *dx = upload(x, (size_t)TOKENS * STRIDE * sizeof *x);
    float *got = upload(nullptr, out_bytes);
    float *want = upload(nullptr, out_bytes);
    uint16_t *dx16 = upload(nullptr, (size_t)TOKENS * K * sizeof(uint16_t));
    const struct rf_weight weight = {.data = dw, .type = type, .rows = ROWS, .k = K};

    RF_CHECK(RF_HIP_CHECK(rf_linear(&weight, dx, STRIDE, TOKENS, got, nullptr)));
    for (uint32_t t0 = 0; t0 < TOKENS; t0 += RF_BATCH_MAX) {
        const uint32_t n = TOKENS - t0 < RF_BATCH_MAX ? TOKENS - t0 : RF_BATCH_MAX;
        const float *in = dx + (size_t)t0 * STRIDE;
        float *out = want + (size_t)t0 * ROWS;
        if (type == RF_Q4_K) {
            const struct rf_q4_k_segment segment = {
                .weights = dw, .x = in, .y = out, .rows = ROWS, .x_stride = STRIDE};
            RF_CHECK(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&segment, 1, K, n, nullptr)));
        } else {
            RF_CHECK(RF_HIP_CHECK(
                rf_matvec_q6_k_tokens(dw, ROWS, K, in, STRIDE, out, ROWS, n, nullptr)));
        }
    }
    RF_CHECK(same_bits(got, want, (size_t)TOKENS * ROWS));

    RF_CHECK(RF_HIP_CHECK(rf_to_f16(dx, STRIDE, TOKENS, K, dx16, K, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_linear_f16(&weight, dx16, TOKENS, got, nullptr)));
    const struct rf_q4_k_segment segment = {.weights = dw, .x16 = dx16, .y = want, .rows = ROWS};
    RF_CHECK(RF_HIP_CHECK(type == RF_Q4_K ? rf_gemm_q4_k_segments(&segment, 1, K, TOKENS, nullptr)
                                          : rf_gemm_q6_k(&segment, K, TOKENS, nullptr)));
    RF_CHECK(same_bits(got, want, (size_t)TOKENS * ROWS));

    release(dw);
    release(dx);
    release(got);
    release(want);
    release(dx16);
    free(w);
    free(x);
}

RF_TEST(linear_takes_its_types_kernels_a_tile_at_a_time)
{
    require_gpu();
    check(RF_Q4_K);
    check(RF_Q6_K);
}

RF_TEST(linear_refuses_the_types_it_does_not_take)
{
    const struct rf_weight w = {.type = RF_F32, .rows = 1, .k = K};
    RF_CHECK(rf_linear(&w, nullptr, K, 1, nullptr, nullptr) == hipErrorInvalidValue);
    RF_CHECK(rf_linear_f16(&w, nullptr, 1, nullptr, nullptr) == hipErrorInvalidValue);
}

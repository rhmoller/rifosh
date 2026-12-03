#include "rf_half.h"
#include "rf_q4k.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "rf_file.h"

enum {
    FIXTURE_BLOCKS = 64
};

RF_TEST(half_to_float_handles_every_class)
{
    RF_CHECK(rf_half_to_float(0x0000) == 0.0f && !signbit(rf_half_to_float(0x0000)));
    RF_CHECK(rf_half_to_float(0x8000) == 0.0f && signbit(rf_half_to_float(0x8000)));
    RF_CHECK(rf_half_to_float(0x3C00) == 1.0f);
    RF_CHECK(rf_half_to_float(0xC000) == -2.0f);
    RF_CHECK(rf_half_to_float(0x7BFF) == 65504.0f);
    RF_CHECK(rf_half_to_float(0x0001) == ldexpf(1.0f, -24));    /* smallest subnormal */
    RF_CHECK(rf_half_to_float(0x03FF) == ldexpf(1023.0f, -24)); /* largest subnormal */
    RF_CHECK(rf_half_to_float(0x0400) == ldexpf(1.0f, -14));    /* smallest normal */
    RF_CHECK(isinf(rf_half_to_float(0x7C00)) && rf_half_to_float(0x7C00) > 0.0f);
    RF_CHECK(isinf(rf_half_to_float(0xFC00)) && rf_half_to_float(0xFC00) < 0.0f);
    RF_CHECK(isnan(rf_half_to_float(0x7E00)));
}

/* Every finite half survives a trip through double and back. */
RF_TEST(half_to_float_is_exact_for_all_finite_values)
{
    unsigned mismatches = 0;
    for (uint32_t h = 0; h < 0x10000; h++) {
        if ((h & 0x7C00U) == 0x7C00U) {
            continue;
        }
        const float f = rf_half_to_float((uint16_t)h);
        const int exponent = (int)((h >> 10) & 0x1FU);
        const double mantissa = (double)(h & 0x3FFU);
        double expected =
            exponent == 0 ? ldexp(mantissa, -24) : ldexp(1024.0 + mantissa, exponent - 25);
        expected = (h & 0x8000U) != 0 ? -expected : expected;
        mismatches += (double)f != expected;
    }
    RF_CHECK_UINT_EQ(mismatches, 0);
}

/* Implementations may round d*sc*q - dmin*m with or without a fused multiply-add, so allow
 * one rounding relative to each block's largest value. */
static void compare_blocks(const float *actual, const float *want)
{
    for (size_t b = 0; b < FIXTURE_BLOCKS; b++) {
        float largest = 0.0f;
        for (size_t i = 0; i < RF_Q4K_BLOCK_WEIGHTS; i++) {
            largest = fmaxf(largest, fabsf(want[b * RF_Q4K_BLOCK_WEIGHTS + i]));
        }
        RF_CHECK_F32_ARRAY_NEAR(actual + b * RF_Q4K_BLOCK_WEIGHTS, want + b * RF_Q4K_BLOCK_WEIGHTS,
                                RF_Q4K_BLOCK_WEIGHTS, (double)largest * 0x1p-22, 0x1p-22);
    }
}

RF_TEST(dequantize_matches_gguf_py)
{
    enum {
        WEIGHTS = FIXTURE_BLOCKS * RF_Q4K_BLOCK_WEIGHTS
    };
    uint8_t *blocks = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(RIFOSH_TEST_DATA_DIR "/q4k_blocks.bin", &blocks, &size));
    if (!RF_CHECK(size == (size_t)FIXTURE_BLOCKS * RF_Q4K_BLOCK_BYTES)) {
        free(blocks);
        return;
    }
    struct rf_tensor expected;
    char error[256];
    if (!RF_CHECK(rf_tensor_load(RIFOSH_TEST_DATA_DIR "/q4k_dequant.rft", &expected, error,
                                 sizeof error))) {
        free(blocks);
        return;
    }
    if (RF_CHECK_UINT_EQ(expected.count, WEIGHTS)) {
        static float actual[WEIGHTS];
        rf_q4k_dequantize(blocks, FIXTURE_BLOCKS, actual);
        compare_blocks(actual, expected.data);
    }
    rf_tensor_free(&expected);
    free(blocks);
}

RF_TEST(matvec_ref_matches_dequantized_dot_products)
{
    uint8_t *blocks = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(RIFOSH_TEST_DATA_DIR "/q4k_blocks.bin", &blocks, &size));

    /* The first 27 fixture blocks are three real rows of 2304 weights. */
    enum {
        ROWS = 3,
        K = 2304
    };
    float x[K];
    for (size_t i = 0; i < K; i++) {
        x[i] = (float)((i * 37 % 101) - 50) / 50.0f;
    }
    float y[ROWS];
    double magnitude[ROWS];
    rf_q4k_matvec_ref(blocks, ROWS, K, x, y, magnitude);

    float w[K];
    for (size_t r = 0; r < ROWS; r++) {
        rf_q4k_dequantize(blocks + r * (K / RF_Q4K_BLOCK_WEIGHTS) * RF_Q4K_BLOCK_BYTES,
                          K / RF_Q4K_BLOCK_WEIGHTS, w);
        double sum = 0.0;
        double abs_sum = 0.0;
        for (size_t i = 0; i < K; i++) {
            sum += (double)w[i] * (double)x[i];
            abs_sum += fabs((double)w[i] * (double)x[i]);
        }
        RF_CHECK_NEAR(y[r], sum, 1e-6 * abs_sum, 0.0);
        RF_CHECK_NEAR(magnitude[r], abs_sum, 0.0, 1e-12);
        RF_CHECK(magnitude[r] > 0.0);
    }
    free(blocks);
}

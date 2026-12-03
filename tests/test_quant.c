#include "rf_file.h"
#include "rf_half.h"
#include "rf_quant.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

RF_TEST(type_table)
{
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(RF_Q4_K), 256);
    RF_CHECK_UINT_EQ(rf_qtype_block_bytes(RF_Q4_K), 144);
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(RF_Q8_0), 32);
    RF_CHECK_UINT_EQ(rf_qtype_block_bytes(RF_Q8_0), 34);
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(RF_Q5_0), 32);
    RF_CHECK_UINT_EQ(rf_qtype_block_bytes(RF_Q5_0), 22);
    RF_CHECK_STR_EQ(rf_qtype_name(RF_Q4_K), "q4_K");
    RF_CHECK_STR_EQ(rf_qtype_name(RF_Q8_0), "q8_0");
    RF_CHECK_STR_EQ(rf_qtype_name(RF_Q5_0), "q5_0");

    /* An unknown type (Q4_0 is 2) is refused, not guessed at. A GGUF file can name any type
     * number, so the value is outside the enumerators on purpose. */
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const enum rf_qtype q4_0 = (enum rf_qtype)2;
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(q4_0), 0);
    RF_CHECK_STR_EQ(rf_qtype_name(q4_0), "unknown");
    const uint8_t block[34] = {0};
    float out[32] = {0};
    RF_CHECK(!rf_dequantize(q4_0, block, 1, out));
    RF_CHECK(!rf_matvec_ref(q4_0, block, 1, 32, out, out, nullptr));
    RF_CHECK(!rf_matvec_ref(RF_Q8_0, block, 1, 48, out, out, nullptr)); /* k not whole blocks */
}

struct fixture {
    uint8_t *blocks;
    size_t count; /* blocks */
    struct rf_tensor values;
};

/* Loads tests/data/<name>_blocks.bin and <name>_dequant.rft, checking they agree in size. */
static bool load_fixture(enum rf_qtype type, const char *name, struct fixture *f)
{
    char path[512];
    size_t size = 0;
    (void)snprintf(path, sizeof path, "%s/%s_blocks.bin", RIFOSH_TEST_DATA_DIR, name);
    if (!RF_CHECK(rf_read_file(path, &f->blocks, &size))) {
        return false;
    }
    f->count = size / rf_qtype_block_bytes(type);
    char error[256];
    (void)snprintf(path, sizeof path, "%s/%s_dequant.rft", RIFOSH_TEST_DATA_DIR, name);
    if (!RF_CHECK(rf_tensor_load(path, &f->values, error, sizeof error))) {
        free(f->blocks);
        return false;
    }
    if (!RF_CHECK_UINT_EQ(size, f->count * rf_qtype_block_bytes(type)) ||
        !RF_CHECK_UINT_EQ(f->values.count, f->count * rf_qtype_block_weights(type))) {
        rf_tensor_free(&f->values);
        free(f->blocks);
        return false;
    }
    return true;
}

static void free_fixture(struct fixture *f)
{
    rf_tensor_free(&f->values);
    free(f->blocks);
}

/*
 * rf_dequantize against gguf-py on the fixture. Implementations may round d*sc*q - dmin*m with
 * or without a fused multiply-add, so allow one rounding relative to each block's largest value.
 */
static void check_dequantize(enum rf_qtype type, const char *name)
{
    struct fixture f;
    if (!load_fixture(type, name, &f)) {
        return;
    }
    const size_t block_weights = rf_qtype_block_weights(type);
    float *actual = malloc(f.values.count * sizeof *actual);
    if (RF_CHECK(actual != nullptr) && RF_CHECK(rf_dequantize(type, f.blocks, f.count, actual))) {
        const float *want = f.values.data;
        for (size_t b = 0; b < f.count; b++) {
            float largest = 0.0f;
            for (size_t i = 0; i < block_weights; i++) {
                largest = fmaxf(largest, fabsf(want[b * block_weights + i]));
            }
            RF_CHECK_F32_ARRAY_NEAR(actual + b * block_weights, want + b * block_weights,
                                    block_weights, (double)largest * 0x1p-22, 0x1p-22);
        }
    }
    free(actual);
    free_fixture(&f);
}

RF_TEST(q4_k_dequantize_matches_gguf_py)
{
    check_dequantize(RF_Q4_K, "q4_k");
}

RF_TEST(q8_0_dequantize_matches_gguf_py)
{
    check_dequantize(RF_Q8_0, "q8_0");
}

RF_TEST(q5_0_dequantize_matches_gguf_py)
{
    check_dequantize(RF_Q5_0, "q5_0");
}

/* rf_matvec_ref against dot products of dequantized rows, on the fixture's real rows. */
static void check_matvec_ref(enum rf_qtype type, const char *name, size_t rows, size_t k)
{
    enum {
        MAX_ROWS = 3,
        MAX_K = 2304
    };
    struct fixture f;
    if (!RF_CHECK(rows <= MAX_ROWS && k <= MAX_K) || !load_fixture(type, name, &f)) {
        return;
    }
    const size_t row_blocks = k / rf_qtype_block_weights(type);
    if (!RF_CHECK(rows * row_blocks <= f.count)) {
        free_fixture(&f);
        return;
    }

    float x[MAX_K] = {0};
    for (size_t i = 0; i < k; i++) {
        x[i] = (float)((int)(i * 37 % 101) - 50) / 50.0f;
    }
    float y[MAX_ROWS];
    double magnitude[MAX_ROWS];
    RF_CHECK(rf_matvec_ref(type, f.blocks, rows, k, x, y, magnitude));

    float w[MAX_K];
    for (size_t r = 0; r < rows; r++) {
        RF_CHECK(rf_dequantize(type, f.blocks + r * row_blocks * rf_qtype_block_bytes(type),
                               row_blocks, w));
        double sum = 0.0;
        double abs_sum = 0.0;
        for (size_t i = 0; i < k; i++) {
            sum += (double)w[i] * (double)x[i];
            abs_sum += fabs((double)w[i] * (double)x[i]);
        }
        RF_CHECK_NEAR(y[r], sum, 1e-6 * abs_sum, 0.0);
        RF_CHECK_NEAR(magnitude[r], abs_sum, 0.0, 1e-12);
        RF_CHECK(magnitude[r] > 0.0);
    }
    free_fixture(&f);
}

RF_TEST(matvec_ref_matches_dequantized_dot_products)
{
    /* The fixtures start with real rows: three of 2304 weights, two of 1152. */
    check_matvec_ref(RF_Q4_K, "q4_k", 3, 2304);
    check_matvec_ref(RF_Q8_0, "q8_0", 2, 1152);
    check_matvec_ref(RF_Q5_0, "q5_0", 2, 1152);
}

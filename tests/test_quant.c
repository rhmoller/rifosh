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
#include <string.h>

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

/* Round trip: every half, finite or not, converts to float and back to itself. */
RF_TEST(float_to_half_inverts_half_to_float)
{
    unsigned mismatches = 0;
    for (uint32_t h = 0; h < 0x10000; h++) {
        const bool nan = (h & 0x7C00U) == 0x7C00U && (h & 0x3FFU) != 0;
        const uint16_t back = rf_float_to_half(rf_half_to_float((uint16_t)h));
        /* A NaN comes back quiet, with its sign and payload. */
        mismatches += back != (nan ? (h | 0x200U) : h);
    }
    RF_CHECK_UINT_EQ(mismatches, 0);
}

/* Halfway between two halves goes to the even one; a hair either side goes to the nearer. */
RF_TEST(float_to_half_rounds_to_nearest_even)
{
    unsigned mismatches = 0;
    for (uint32_t h = 0; h < 0x7BFF; h++) { /* every pair of neighbouring non-negative halves */
        const double lo = (double)rf_half_to_float((uint16_t)h);
        const double hi = (double)rf_half_to_float((uint16_t)(h + 1));
        const float mid = (float)((lo + hi) / 2); /* exact: a float has 13 more bits */
        const uint16_t even = (h & 1U) == 0 ? (uint16_t)h : (uint16_t)(h + 1);
        mismatches += rf_float_to_half(mid) != even;
        mismatches += rf_float_to_half(nextafterf(mid, 0.0f)) != h;
        mismatches += rf_float_to_half(nextafterf(mid, INFINITY)) != h + 1;
        mismatches += rf_float_to_half(-mid) != (even | 0x8000U);
    }
    RF_CHECK_UINT_EQ(mismatches, 0);
    RF_CHECK_UINT_EQ(rf_float_to_half(65519.99f), 0x7BFF); /* below the halfway point to 2^16 */
    RF_CHECK_UINT_EQ(rf_float_to_half(65520.0f), 0x7C00);  /* halfway rounds to "even", inf */
    RF_CHECK_UINT_EQ(rf_float_to_half(1e30f), 0x7C00);
    RF_CHECK_UINT_EQ(rf_float_to_half(-INFINITY), 0xFC00);
    RF_CHECK_UINT_EQ(rf_float_to_half(ldexpf(1.0f, -25)), 0x0000); /* half of the smallest: even */
    RF_CHECK_UINT_EQ(rf_float_to_half(nextafterf(ldexpf(1.0f, -25), 1.0f)), 0x0001);
    RF_CHECK_UINT_EQ(rf_float_to_half(-ldexpf(1.0f, -30)), 0x8000);
    RF_CHECK(isnan(rf_half_to_float(rf_float_to_half(NAN))));
}

#ifdef __FLT16_MANT_DIG__
/* The compiler's own conversion (vcvtps2ph with F16C, else its runtime) on a spread of floats. */
RF_TEST(float_to_half_matches_the_compiler)
{
    unsigned mismatches = 0;
    for (uint64_t bits = 0; bits <= UINT32_MAX; bits += 4099) {
        float f = 0.0f;
        const uint32_t b = (uint32_t)bits;
        memcpy(&f, &b, sizeof f);
        if (isnan(f)) {
            continue;
        }
        const _Float16 expected = (_Float16)f;
        uint16_t expected_bits = 0;
        memcpy(&expected_bits, &expected, sizeof expected_bits);
        mismatches += rf_float_to_half(f) != expected_bits;
    }
    RF_CHECK_UINT_EQ(mismatches, 0);
}
#endif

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

    /* Every type ggml defines has a size and a name; removed numbers have neither. A GGUF
     * file can name any type number, so values outside the enumerators are cast on purpose. */
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(RF_Q6_K), 256);
    RF_CHECK_UINT_EQ(rf_qtype_block_bytes(RF_Q6_K), 210);
    RF_CHECK_STR_EQ(rf_qtype_name(RF_BF16), "bf16");
    RF_CHECK_STR_EQ(rf_qtype_name(RF_MXFP4), "mxfp4");
    RF_CHECK_UINT_EQ(rf_qtype_block_weights(RF_MXFP4), RF_MXFP4_BLOCK_WEIGHTS);
    RF_CHECK_UINT_EQ(rf_qtype_block_bytes(RF_MXFP4), RF_MXFP4_BLOCK_BYTES);
    RF_CHECK_UINT_EQ(rf_qtype_row_bytes(RF_MXFP4, 768), 24 * 17);
    const uint32_t removed[] = {4, 5, 31, 32, 33, 36, 37, 38, 44, 1000};
    for (size_t i = 0; i < sizeof removed / sizeof removed[0]; i++) {
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
        const enum rf_qtype type = (enum rf_qtype)removed[i];
        RF_CHECK_UINT_EQ(rf_qtype_block_weights(type), 0);
        RF_CHECK_UINT_EQ(rf_qtype_block_bytes(type), 0);
        RF_CHECK_STR_EQ(rf_qtype_name(type), "unknown");
        RF_CHECK_UINT_EQ(rf_qtype_row_bytes(type, 256), 0);
    }
    RF_CHECK_UINT_EQ(rf_qtype_row_bytes(RF_Q4_K, 2304), 9 * 144);
    RF_CHECK_UINT_EQ(rf_qtype_row_bytes(RF_Q4_K, 2300), 0);
    RF_CHECK_UINT_EQ(rf_qtype_row_bytes(RF_F32, UINT64_MAX / 2), 0); /* overflows */
    RF_CHECK(rf_qtype_supported(RF_Q4_0) && rf_qtype_supported(RF_Q5_0) &&
             rf_qtype_supported(RF_Q6_K) && rf_qtype_supported(RF_F32) &&
             rf_qtype_supported(RF_BF16) && rf_qtype_supported(RF_MXFP4) &&
             !rf_qtype_supported(RF_F16));

    /* A type with a size but no dequantizer (Q4_1 is 3) is refused, not guessed at. */
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    const enum rf_qtype q4_1 = (enum rf_qtype)3;
    RF_CHECK_STR_EQ(rf_qtype_name(q4_1), "q4_1");
    RF_CHECK(!rf_qtype_supported(q4_1));
    const uint8_t block[34] = {0};
    float out[32] = {0};
    RF_CHECK(!rf_dequantize(q4_1, block, 1, out));
    RF_CHECK(!rf_matvec_ref(q4_1, block, 1, 32, out, out, nullptr));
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

RF_TEST(q6_k_dequantize_matches_gguf_py)
{
    check_dequantize(RF_Q6_K, "q6_k");
}

RF_TEST(mxfp4_dequantize_matches_gguf_py)
{
    check_dequantize(RF_MXFP4, "mxfp4");
}

/* Every MXFP4 weight is a power of two times a small integer: exact, subnormal scales too. */
RF_TEST(mxfp4_dequantize_is_exact)
{
    static const float codes[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    uint8_t block[RF_MXFP4_BLOCK_BYTES];
    for (unsigned i = 0; i < 16; i++) {
        block[1 + i] = (uint8_t)(i | (15U - i) << 4);
    }
    const struct {
        uint8_t e;
        float scale; /* of the E2M1 value: 2^(e - 127) */
    } cases[] = {{127, 1.0f},    {130, 8.0f},    {100, 0x1p-27f},
                 {2, 0x1p-125f}, {1, 0x1p-126f}, {0, 0x1p-127f}};
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        block[0] = cases[c].e;
        float out[RF_MXFP4_BLOCK_WEIGHTS];
        RF_REQUIRE(rf_dequantize(RF_MXFP4, block, 1, out));
        unsigned wrong = 0;
        for (unsigned i = 0; i < 16; i++) {
            wrong += out[i] != codes[i] * cases[c].scale;
            wrong += out[16 + i] != codes[15 - i] * cases[c].scale;
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
}

/* NVFP4: 4 sub-blocks of 16 E2M1 weights with UE4M3 scales (exact, incl. subnormal and 0x7F). */
RF_TEST(nvfp4_dequantize_is_exact)
{
    static const float codes[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    /* Four sub-blocks cover zero (0x00), subnormal (0x05 -> 5 * 2^-9), normal (0x38 -> 1.0),
     * max normal (0x7E -> 448.0), and a second block checks NaN/0x7F -> 0 and high-bit ignored. */
    uint8_t blocks[2][RF_NVFP4_BLOCK_BYTES] = {0};
    blocks[0][0] = 0x00;
    blocks[0][1] = 0x05;
    blocks[0][2] = 0x38;
    blocks[0][3] = 0x7E;
    blocks[1][0] = 0x7F;
    blocks[1][1] = 0x08;
    blocks[1][2] = 0x3C; /* exp=7, man=4 -> 1.5 */
    blocks[1][3] = 0xB8; /* bit 7 ignored in ggml_ue4m3_to_fp32 -> same as 0x38 -> 1.0 */
    const float scales[2][4] = {
        {0.0f, 5.0f * 0x1p-9f, 1.0f, 448.0f},
        {0.0f, 0x1p-6f, 1.5f, 1.0f},
    };
    for (unsigned b = 0; b < 2; b++) {
        for (unsigned s = 0; s < 4; s++) {
            for (unsigned j = 0; j < 8; j++) {
                const unsigned lo = (s * 4 + j) & 15U;
                const unsigned hi = (15U - lo) & 15U;
                blocks[b][4 + s * 8 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
    float out[2 * RF_NVFP4_BLOCK_WEIGHTS] = {0};
    RF_REQUIRE(rf_dequantize(RF_NVFP4, blocks[0], 2, out));
    unsigned wrong = 0;
    for (size_t b = 0; b < 2; b++) {
        for (size_t s = 0; s < 4; s++) {
            const float *sub = out + b * RF_NVFP4_BLOCK_WEIGHTS + s * RF_NVFP4_SUB_WEIGHTS;
            for (size_t j = 0; j < 8; j++) {
                const unsigned lo = (unsigned)((s * 4 + j) & 15U);
                const unsigned hi = (15U - lo) & 15U;
                wrong += sub[j] != codes[lo] * scales[b][s];
                wrong += sub[8 + j] != codes[hi] * scales[b][s];
            }
        }
    }
    RF_CHECK_UINT_EQ(wrong, 0);

    float x[2 * RF_NVFP4_BLOCK_WEIGHTS];
    for (size_t i = 0; i < sizeof x / sizeof x[0]; i++) {
        x[i] = (float)((int)(i * 19 % 31) - 15) / 16.0f;
    }
    float y = 0.0f;
    double mag = 0.0;
    RF_REQUIRE(
        rf_matvec_ref(RF_NVFP4, blocks[0], 1, (size_t)2 * RF_NVFP4_BLOCK_WEIGHTS, x, &y, &mag));
    double ref = 0.0;
    double ref_mag = 0.0;
    for (size_t i = 0; i < sizeof x / sizeof x[0]; i++) {
        const double t = (double)out[i] * (double)x[i];
        ref += t;
        ref_mag += fabs(t);
    }
    RF_CHECK_NEAR(y, ref, 1e-6 * ref_mag, 0.0);
    RF_CHECK_NEAR(mag, ref_mag, 0.0, 1e-12);
}

RF_TEST(f32_dequantize_copies)
{
    const float values[3] = {1.5f, -0.0f, 3e38f};
    float out[3] = {0};
    RF_REQUIRE(rf_dequantize(RF_F32, (const uint8_t *)values, 3, out));
    RF_CHECK_MEM_EQ(out, values, sizeof values);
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
    check_matvec_ref(RF_Q6_K, "q6_k", 3, 2304);
    check_matvec_ref(RF_MXFP4, "mxfp4", 2, 768); /* and two of 768 */
}

/* Q8_K: one f32 scale from the signed input of largest magnitude, ties to even. */
RF_TEST(ggml_round_input_q8_k)
{
    float x[256] = {0};
    float out[256];
    x[0] = -127.0f; /* max is negative, so iscale = 1 and the quants are the inputs, rounded */
    x[1] = 2.5f;
    x[2] = 3.5f;
    x[3] = -0.5f;
    x[4] = 1.25f;
    x[255] = 127.0f; /* same magnitude as x[0]: the first one sets the sign */
    RF_REQUIRE(rf_ggml_round_input(RF_Q4_K, x, 256, out));
    RF_CHECK(out[0] == -127.0f && out[1] == 2.0f && out[2] == 4.0f && out[3] == 0.0f &&
             out[4] == 1.0f && out[255] == 127.0f);
    float out_q6_k[256];
    RF_REQUIRE(rf_ggml_round_input(RF_Q6_K, x, 256, out_q6_k)); /* Q6_K takes Q8_K inputs too */
    RF_CHECK_MEM_EQ(out_q6_k, out, sizeof out);

    /* A general block: every output is a multiple of the scale and within half a step. */
    for (size_t i = 0; i < 256; i++) {
        x[i] = (float)((int)(i * 37 % 101) - 50) * 0.013f;
    }
    RF_REQUIRE(rf_ggml_round_input(RF_Q4_K, x, 256, out));
    const float scale = 1.0f / (-127.0f / (-50.0f * 0.013f));
    unsigned bad = 0;
    for (size_t i = 0; i < 256; i++) {
        const float q = out[i] / scale;
        bad += fabsf(q - rintf(q)) > 1e-3f || fabsf(out[i] - x[i]) > fabsf(scale) * 0.5001f;
    }
    RF_CHECK_UINT_EQ(bad, 0);

    for (size_t i = 0; i < 256; i++) {
        x[i] = 0.0f;
    }
    out[7] = 1.0f;
    RF_REQUIRE(rf_ggml_round_input(RF_Q4_K, x, 256, out));
    RF_CHECK(out[7] == 0.0f);

    /* subnormals: iscale is -inf and the scale -0, so zeros, not NaN */
    for (size_t i = 0; i < 256; i++) {
        x[i] = i % 3 == 0 ? 0.0f : 1e-42f * (i % 2 == 0 ? 1.0f : -1.0f);
    }
    RF_REQUIRE(rf_ggml_round_input(RF_Q4_K, x, 256, out));
    bad = 0;
    for (size_t i = 0; i < 256; i++) {
        bad += out[i] != 0.0f;
    }
    RF_CHECK_UINT_EQ(bad, 0);
}

/* Q8_0 as x86 does it: quants from 127 / amax in f32, the scale amax / 127 rounded to f16. */
RF_TEST(ggml_round_input_q8_0)
{
    float x[64] = {0};
    float out[64];
    x[0] = 127.0f; /* scale 1, exact in f16 */
    x[1] = 2.5f;
    x[2] = -3.5f;
    x[32] = 1.0f; /* second block: scale 1/127, which f16 cannot hold */
    x[33] = -0.5f;
    RF_REQUIRE(rf_ggml_round_input(RF_Q8_0, x, 64, out));
    RF_CHECK(out[0] == 127.0f && out[1] == 2.0f && out[2] == -4.0f);
    const float d = rf_half_to_float(rf_float_to_half(1.0f / 127.0f));
    RF_CHECK(d != 1.0f / 127.0f);
    RF_CHECK(out[32] == 127.0f * d); /* the quant is 127, the scale the f16 one */
    RF_CHECK(out[33] == -64.0f * d); /* -63.5 rounds to the even -64 */
    RF_CHECK(out[34] == 0.0f);
    RF_REQUIRE(rf_ggml_round_input(RF_Q5_0, x, 64, out)); /* Q5_0 weights take Q8_0 inputs too */
    RF_CHECK(out[32] == 127.0f * d);
    float out_mxfp4[64];
    RF_REQUIRE(rf_ggml_round_input(RF_MXFP4, x, 64, out_mxfp4)); /* and so do MXFP4 weights */
    RF_CHECK_MEM_EQ(out_mxfp4, out, sizeof out);
    float out_nvfp4[64];
    RF_REQUIRE(rf_ggml_round_input(RF_NVFP4, x, 64, out_nvfp4)); /* and NVFP4 weights */
    RF_CHECK_MEM_EQ(out_nvfp4, out, sizeof out);

    /* a block of subnormals: 127 / amax is inf and the f16 scale 0, so zeros, not NaN */
    for (size_t j = 32; j < 64; j++) {
        x[j] = j % 2 == 0 ? 0.0f : -1e-42f;
    }
    RF_REQUIRE(rf_ggml_round_input(RF_Q8_0, x, 64, out));
    for (size_t j = 32; j < 64; j++) {
        RF_CHECK(out[j] == 0.0f);
    }

    RF_CHECK(!rf_ggml_round_input(RF_Q8_0, x, 48, out));
    RF_CHECK(!rf_ggml_round_input(RF_Q4_K, x, 64, out));
    RF_CHECK(!rf_ggml_round_input(RF_Q6_K, x, 64, out));
    RF_CHECK(!rf_ggml_round_input(RF_F32, x, 64, out));
}

RF_TEST(f32_weights_that_are_bf16_values_narrow_without_loss)
{
    /* little-endian F32: 1.0, -2.5, 0.0 and the smallest step above 1 that BF16 holds */
    const uint8_t exact[] = {0, 0, 0x80, 0x3F, 0, 0, 0x20, 0xC0, 0, 0, 0, 0, 0, 0, 0x81, 0x3F};
    uint16_t out[4] = {0};
    RF_CHECK(rf_f32_as_bf16(exact, 4, out));
    RF_CHECK_UINT_EQ(out[0], 0x3F80);
    RF_CHECK_UINT_EQ(out[1], 0xC020);
    RF_CHECK_UINT_EQ(out[2], 0);
    RF_CHECK_UINT_EQ(out[3], 0x3F81);
    const float want[4] = {1.0f, -2.5f, 0.0f, 1.0f + 0x1p-7f};
    float back[4] = {0};
    RF_REQUIRE(rf_dequantize(RF_BF16, (const uint8_t *)out, 4, back));
    for (size_t i = 0; i < 4; i++) {
        RF_CHECK(back[i] == want[i]);
    }
    /* a bit in either of the lower bytes, of any weight, is a loss */
    for (size_t at = 0; at < sizeof exact; at += 4) {
        for (size_t byte = 0; byte < 2; byte++) {
            uint8_t lossy[sizeof exact];
            memcpy(lossy, exact, sizeof lossy);
            lossy[at + byte] = 1;
            RF_CHECK(!rf_f32_as_bf16(lossy, 4, out));
        }
    }
    RF_CHECK(rf_f32_as_bf16(exact, 0, out));
}

RF_TEST(bf16_dequantize_and_round)
{
    /* 1.0, -2.5, the bf16 just above 1 (1 + 2^-7), and a NaN */
    const uint8_t raw[8] = {0x80, 0x3F, 0x20, 0xC0, 0x81, 0x3F, 0xC1, 0x7F};
    float out[4] = {0};
    RF_REQUIRE(rf_dequantize(RF_BF16, raw, 4, out));
    RF_CHECK(out[0] == 1.0f && out[1] == -2.5f && out[2] == 1.0f + 0x1p-7f && isnan(out[3]));

    const float step = 0x1p-7f;                                         /* a bf16 ulp at 1 */
    RF_CHECK(rf_round_bf16(1.0f + step / 2) == 1.0f);                   /* tie: to the even 1 */
    RF_CHECK(rf_round_bf16(1.0f + 3 * step / 2) == 1.0f + 2 * step);    /* tie: to the even */
    RF_CHECK(rf_round_bf16(1.0f + step / 2 + 0x1p-20f) == 1.0f + step); /* above the tie */
    RF_CHECK(rf_round_bf16(-1.0f - step / 2 - 0x1p-20f) == -1.0f - step);
    RF_CHECK(isnan(rf_round_bf16(nanf(""))));
    RF_CHECK(rf_round_bf16(INFINITY) == INFINITY);

    const float x[3] = {1.0f + step / 2, 3.14159f, -0.0f};
    float rounded[3];
    RF_REQUIRE(rf_ggml_round_input(RF_BF16, x, 3, rounded)); /* any k */
    for (size_t i = 0; i < 3; i++) {
        RF_CHECK(rounded[i] == rf_round_bf16(x[i]));
    }

    float y = 0.0f;
    RF_REQUIRE(rf_matvec_ref(RF_BF16, raw, 1, 3, (const float[]){1.0f, 2.0f, 4.0f}, &y, nullptr));
    RF_CHECK(y == 1.0f - 5.0f + 4.0f * (1.0f + step));
}

/* Row r of a table is what rf_dequantize gives for the row's bytes; n of part of a block is
 * refused. */
RF_TEST(dequantize_row_is_its_rows_blocks)
{
    enum {
        N = 512,
        ROWS = 3,
        MOST_ROW_BYTES = 544 /* Q8_0's 16 blocks of 34 */
    };
    static uint8_t table[ROWS * MOST_ROW_BYTES];
    for (size_t b = 0; b < sizeof table; b++) {
        table[b] = (uint8_t)(b * 37U + 11U);
    }
    const enum rf_qtype types[] = {RF_Q4_K, RF_Q8_0, RF_Q5_0, RF_Q6_K, RF_MXFP4, RF_NVFP4};
    for (size_t i = 0; i < sizeof types / sizeof types[0]; i++) {
        const size_t row_bytes = rf_qtype_row_bytes(types[i], N);
        RF_CHECK(row_bytes > 0 && row_bytes <= MOST_ROW_BYTES);
        float got[N];
        float want[N];
        RF_CHECK(rf_dequantize_row(types[i], table, 2, N, got));
        RF_CHECK(rf_dequantize(types[i], table + 2 * row_bytes,
                               N / rf_qtype_block_weights(types[i]), want));
        uint32_t wrong = 0;
        for (size_t j = 0; j < N; j++) {
            uint32_t a = 0;
            uint32_t b = 0;
            memcpy(&a, &got[j], sizeof a);
            memcpy(&b, &want[j], sizeof b);
            wrong += a != b ? 1U : 0U;
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    float out[N];
    RF_CHECK(!rf_dequantize_row(RF_Q4_K, table, 0, 100, out));
}

RF_TEST(q4_0_dequantize_and_q4_k_q6_k_quantize_roundtrip)
{
    /* Q4_0: scale 0.5 (0x3800), nibble 0 -> -4.0, nibble 8 -> 0.0, nibble 15 -> +3.5. */
    uint8_t q4_0_block[RF_Q4_0_BLOCK_BYTES] = {0x00, 0x38};
    for (unsigned i = 0; i < 16; i++) {
        q4_0_block[2 + i] = (uint8_t)((i & 15U) | ((15U - i) << 4));
    }
    float q4_0_out[RF_Q4_0_BLOCK_WEIGHTS] = {0};
    RF_REQUIRE(rf_dequantize(RF_Q4_0, q4_0_block, 1, q4_0_out));
    for (unsigned i = 0; i < 16; i++) {
        RF_CHECK(q4_0_out[i] == 0.5f * ((float)i - 8.0f));
        RF_CHECK(q4_0_out[16 + i] == 0.5f * ((float)(15U - i) - 8.0f));
    }

    /* Q4_K and Q6_K encoders: non-trivial + all-zero + negative-only blocks round-trip cleanly. */
    enum {
        BLOCKS = 3,
        COUNT = BLOCKS * 256
    };
    float src[COUNT] = {0};
    for (size_t i = 0; i < 256; i++) {
        src[i] = sinf((float)i * 0.17f) * 1.8f + 0.25f * cosf((float)i * 0.05f);
    }
    /* block 1 stays all-zero; block 2 is strictly negative */
    for (size_t i = 0; i < 256; i++) {
        src[512 + i] = -0.4f - 0.8f * (float)(i % 32) / 31.0f;
    }

    uint8_t q4k[BLOCKS * RF_Q4_K_BLOCK_BYTES];
    uint8_t q6k[BLOCKS * RF_Q6_K_BLOCK_BYTES];
    float dec4[COUNT] = {0};
    float dec6[COUNT] = {0};
    rf_quantize_q4_k(src, BLOCKS, q4k);
    rf_quantize_q6_k(src, BLOCKS, q6k);
    RF_REQUIRE(rf_dequantize(RF_Q4_K, q4k, BLOCKS, dec4));
    RF_REQUIRE(rf_dequantize(RF_Q6_K, q6k, BLOCKS, dec6));

    double err4 = 0.0;
    double err6 = 0.0;
    for (size_t i = 0; i < COUNT; i++) {
        const double d4 = (double)dec4[i] - (double)src[i];
        const double d6 = (double)dec6[i] - (double)src[i];
        err4 += d4 * d4;
        err6 += d6 * d6;
    }
    const double rmse4 = sqrt(err4 / (double)COUNT);
    const double rmse6 = sqrt(err6 / (double)COUNT);
    RF_CHECK(rmse4 < 0.09);
    RF_CHECK(rmse6 < 0.025);
    RF_CHECK(rmse6 < rmse4);
    for (size_t i = 256; i < 512; i++) {
        RF_CHECK(dec4[i] == 0.0f && dec6[i] == 0.0f);
    }

    RF_CHECK_UINT_EQ(rf_float_to_bf16(1.0f), 0x3F80);
    RF_CHECK_UINT_EQ(rf_float_to_bf16(-2.5f), 0xC020);
}

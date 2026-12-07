/* The harness's own float comparison, since every numeric test will lean on it. */

#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

RF_TEST(near_accepts_exact_matches)
{
    RF_CHECK(rf_test_near(1.5, 1.5, 0.0, 0.0));
    RF_CHECK(rf_test_near(0.0, -0.0, 0.0, 0.0));
    RF_CHECK(rf_test_near((double)INFINITY, (double)INFINITY, 0.0, 0.0));
}

RF_TEST(near_applies_absolute_tolerance)
{
    RF_CHECK(rf_test_near(1.0, 1.0009, 1e-3, 0.0));
    RF_CHECK(!rf_test_near(1.0, 1.0011, 1e-3, 0.0));
}

RF_TEST(near_applies_relative_tolerance)
{
    RF_CHECK(rf_test_near(1000.0, 1000.9, 0.0, 1e-3));
    RF_CHECK(!rf_test_near(1000.0, 1001.1, 0.0, 1e-3));
    RF_CHECK(!rf_test_near(0.0, 1e-9, 0.0, 1e-3));
}

RF_TEST(near_rejects_non_finite_values)
{
    double nan = (double)NAN;
    double inf = (double)INFINITY;
    RF_CHECK(!rf_test_near(nan, nan, 1.0, 1.0));
    RF_CHECK(!rf_test_near(nan, 0.0, 1.0, 1.0));
    RF_CHECK(!rf_test_near(inf, -inf, 1.0, 1.0));
    /* A relative tolerance must not turn "infinitely far apart" into a match. */
    RF_CHECK(!rf_test_near(inf, 1.0, 1.0, 1.0));
    RF_CHECK(!rf_test_near(1.0, inf, 1.0, 1.0));
}

RF_TEST(array_check_accepts_matching_arrays)
{
    const float a[] = {1.0f, 2.0f, 3.0f};
    const float b[] = {1.0f, 2.00001f, 3.0f};
    RF_CHECK(RF_CHECK_F32_ARRAY_NEAR(a, b, 3, 1e-4, 0.0));
    RF_CHECK(RF_CHECK_F32_ARRAY_NEAR(a, b, 0, 0.0, 0.0));
}

/* The length of the UTF-8 sequence lead byte c begins; 0 if c begins none. */
static size_t utf8_length(unsigned c)
{
    if (c < 0x80) {
        return 1;
    }
    if (c >> 5 == 6) {
        return 2;
    }
    if (c >> 4 == 14) {
        return 3;
    }
    return c >> 3 == 30 ? 4 : 0;
}

/* Whether s[0 .. n - 1] is valid UTF-8: shortest forms, no surrogates, nothing past U+10FFFF. */
static bool valid_utf8(const unsigned char *s, size_t n)
{
    static const unsigned least[] = {0, 0, 0x80, 0x800, 0x10000};
    for (size_t i = 0; i < n;) {
        const size_t len = utf8_length(s[i]);
        if (len == 0 || i + len > n) {
            return false;
        }
        unsigned cp = len == 1 ? s[i] : s[i] & (0x7FU >> len);
        for (size_t k = 1; k < len; k++) {
            if (s[i + k] >> 6 != 2) {
                return false;
            }
            cp = cp << 6 | (s[i + k] & 0x3FU);
        }
        if (cp < least[len] || (cp >= 0xD800 && cp < 0xE000) || cp > 0x10FFFF) {
            return false;
        }
        i += len;
    }
    return true;
}

RF_PROPERTY(generated_utf8_is_valid_and_fits, 300)
{
    char s[40];
    const size_t capacity = 1 + (size_t)rf_gen_below(gen, sizeof s);
    const size_t n = rf_gen_utf8(gen, s, capacity);
    RF_CHECK(n < capacity);
    RF_CHECK_INT_EQ(s[n], '\0');
    RF_CHECK(valid_utf8((const unsigned char *)s, n));
}

RF_PROPERTY(generated_values_stay_in_their_bounds, 300)
{
    const uint64_t n = 1 + rf_gen_below(gen, 1000);
    RF_CHECK(rf_gen_below(gen, n) < n);
    const size_t max = (size_t)rf_gen_below(gen, 1000);
    const size_t length = rf_gen_length(gen, max);
    RF_CHECK(length <= max);
    RF_CHECK(length <= (max * gen->size / 100 > 0 ? max * gen->size / 100 : 1));
}

RF_TEST(a_generator_repeats_itself_from_the_same_state)
{
    struct rf_gen a = {.state = 42, .size = 100};
    struct rf_gen b = a;
    for (int i = 0; i < 100; i++) {
        RF_CHECK_UINT_EQ(rf_gen_u64(&a), rf_gen_u64(&b));
    }
    struct rf_gen c = {.state = 43, .size = 100};
    RF_CHECK(rf_gen_u64(&a) != rf_gen_u64(&c));
}

/* The harness's own float comparison, since every numeric test will lean on it. */

#include "rf_test.h"

#include <math.h>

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

#include "rf_tensor_file.h"
#include "rf_test.h"

#include <stdint.h>
#include <string.h>

/* Builds a tensor file image in buf; returns its size. */
static size_t build(uint8_t *buf, uint32_t dtype, uint32_t ndim, const uint64_t *ne,
                    const char *name, const void *data, size_t data_size)
{
    static const uint8_t magic[4] = {'R', 'F', 'T', '1'};
    size_t n = 0;
    memcpy(buf + n, magic, sizeof magic);
    n += sizeof magic;
    memcpy(buf + n, &dtype, 4);
    n += 4;
    memcpy(buf + n, &ndim, 4);
    n += 4;
    memcpy(buf + n, ne, ndim * sizeof(uint64_t));
    n += ndim * sizeof(uint64_t);
    uint32_t name_len = (uint32_t)strlen(name);
    memcpy(buf + n, &name_len, 4);
    n += 4;
    for (uint32_t i = 0; i < name_len; i++) { /* the format stores no terminator */
        buf[n++] = (uint8_t)name[i];
    }
    memcpy(buf + n, data, data_size);
    n += data_size;
    return n;
}

RF_TEST(parses_a_2d_f32_tensor)
{
    const float values[6] = {1.0f, -2.5f, 3.0f, 0.0f, 1e-30f, 42.0f};
    const uint64_t ne[2] = {3, 2};
    uint8_t buf[256];
    size_t size = build(buf, RF_DTYPE_F32, 2, ne, "l_out-5", values, sizeof values);

    struct rf_tensor t;
    char error[128] = "";
    RF_REQUIRE(rf_tensor_parse(buf, size, &t, error, sizeof error));
    RF_CHECK_INT_EQ(t.dtype, RF_DTYPE_F32);
    RF_CHECK_UINT_EQ(t.ndim, 2);
    RF_CHECK_UINT_EQ(t.ne[0], 3);
    RF_CHECK_UINT_EQ(t.ne[1], 2);
    RF_CHECK_UINT_EQ(t.ne[2], 1);
    RF_CHECK_UINT_EQ(t.ne[3], 1);
    RF_CHECK_UINT_EQ(t.count, 6);
    RF_CHECK_STR_EQ(t.name, "l_out-5");
    RF_CHECK_F32_ARRAY_NEAR((const float *)t.data, values, 6, 0.0, 0.0);
    rf_tensor_free(&t);
    RF_CHECK(t.data == nullptr);
}

RF_TEST(parses_i32_and_empty_name)
{
    const int32_t values[4] = {7, -1, 0, 2147483647};
    const uint64_t ne[4] = {1, 2, 1, 2};
    uint8_t buf[256];
    size_t size = build(buf, RF_DTYPE_I32, 4, ne, "", values, sizeof values);

    struct rf_tensor t;
    RF_REQUIRE(rf_tensor_parse(buf, size, &t, nullptr, 0));
    RF_CHECK_INT_EQ(t.dtype, RF_DTYPE_I32);
    RF_CHECK_STR_EQ(t.name, "");
    RF_CHECK_MEM_EQ(t.data, values, sizeof values);
    rf_tensor_free(&t);
}

/* Each malformed image must be rejected with a message and leave the output empty. */
static void check_rejected(const uint8_t *buf, size_t size, const char *expected_error)
{
    struct rf_tensor t;
    char error[128] = "";
    RF_CHECK(!rf_tensor_parse(buf, size, &t, error, sizeof error));
    RF_CHECK(t.data == nullptr);
    if (strstr(error, expected_error) == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "error \"%s\" does not mention \"%s\"", error,
                     expected_error);
    }
    rf_tensor_free(&t);
}

RF_TEST(rejects_malformed_files)
{
    const float values[2] = {1.0f, 2.0f};
    const uint64_t ne[1] = {2};
    uint8_t good[128];
    size_t size = build(good, RF_DTYPE_F32, 1, ne, "x", values, sizeof values);
    uint8_t buf[128];

    check_rejected(good, 0, "magic");
    check_rejected(good, 7, "header");

    memcpy(buf, good, size);
    buf[0] = 'X';
    check_rejected(buf, size, "magic");

    /* Every truncation point, and one trailing byte too many. */
    for (size_t cut = 4; cut < size; cut++) {
        struct rf_tensor t;
        RF_CHECK(!rf_tensor_parse(good, cut, &t, nullptr, 0));
    }
    memcpy(buf, good, size);
    buf[size] = 0;
    check_rejected(buf, size + 1, "data is 9 bytes");

    const uint64_t zero[1] = {0};
    check_rejected(buf, build(buf, RF_DTYPE_F32, 1, zero, "x", values, 0), "zero");

    check_rejected(buf, build(buf, 9, 1, ne, "x", values, sizeof values), "dtype");
    check_rejected(buf, build(buf, RF_DTYPE_F32, 0, ne, "x", values, sizeof values), "ndim");
    const uint64_t five[5] = {1, 1, 1, 1, 2};
    check_rejected(buf, build(buf, RF_DTYPE_F32, 5, five, "x", values, sizeof values), "ndim");

    /* Dimensions whose product overflows size_t must not wrap around to a small count. */
    const uint64_t huge[2] = {(uint64_t)1 << 62, 4};
    check_rejected(buf, build(buf, RF_DTYPE_F32, 2, huge, "x", values, 0), "too large");

    size = build(buf, RF_DTYPE_F32, 1, ne, "ab", values, sizeof values);
    buf[4 + 4 + 4 + 8 + 4 + 1] = '\0'; /* second byte of the name */
    check_rejected(buf, size, "NUL");
}

RF_TEST(rejects_overlong_name)
{
    static uint8_t buf[1024];
    char name[RF_TENSOR_MAX_NAME + 2];
    memset(name, 'n', sizeof name - 1);
    name[sizeof name - 1] = '\0';
    const float value = 1.0f;
    const uint64_t ne[1] = {1};
    check_rejected(buf, build(buf, RF_DTYPE_F32, 1, ne, name, &value, sizeof value), "limit");

    name[RF_TENSOR_MAX_NAME] = '\0'; /* exactly at the limit is fine */
    struct rf_tensor t;
    RF_REQUIRE(rf_tensor_parse(buf, build(buf, RF_DTYPE_F32, 1, ne, name, &value, sizeof value), &t,
                               nullptr, 0));
    RF_CHECK_UINT_EQ(strlen(t.name), RF_TENSOR_MAX_NAME);
    rf_tensor_free(&t);
}

RF_TEST(load_reports_missing_file)
{
    struct rf_tensor t;
    char error[256] = "";
    RF_CHECK(!rf_tensor_load("/nonexistent/rifosh.rft", &t, error, sizeof error));
    RF_CHECK(strstr(error, "/nonexistent/rifosh.rft") != nullptr);
    RF_CHECK(t.data == nullptr);
}

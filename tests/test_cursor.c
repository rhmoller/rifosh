#include "rf_cursor.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>

RF_TEST(reads_little_endian_integers)
{
    const uint8_t data[] = {0x11, 0x44, 0x33, 0x22, 0x11, 0x08, 0x07,
                            0x06, 0x05, 0x04, 0x03, 0x02, 0x01};
    struct rf_cursor cursor = rf_cursor_make(data, sizeof data);

    uint8_t u8 = 0;
    RF_REQUIRE(rf_cursor_read_u8(&cursor, &u8));
    RF_CHECK_UINT_EQ(u8, 0x11);

    uint32_t u32 = 0;
    RF_REQUIRE(rf_cursor_read_u32(&cursor, &u32));
    RF_CHECK_UINT_EQ(u32, 0x11223344);

    uint64_t u64 = 0;
    RF_REQUIRE(rf_cursor_read_u64(&cursor, &u64));
    RF_CHECK_UINT_EQ(u64, 0x0102030405060708);

    RF_CHECK_UINT_EQ(rf_cursor_remaining(&cursor), 0);
}

RF_TEST(short_read_fails_and_changes_nothing)
{
    const uint8_t data[] = {0xaa, 0xbb, 0xcc};
    struct rf_cursor cursor = rf_cursor_make(data, sizeof data);

    uint32_t u32 = 0xdeadbeef;
    RF_CHECK(!rf_cursor_read_u32(&cursor, &u32));
    RF_CHECK_UINT_EQ(u32, 0xdeadbeef);

    uint64_t u64 = 7;
    RF_CHECK(!rf_cursor_read_u64(&cursor, &u64));
    RF_CHECK_UINT_EQ(u64, 7);

    RF_CHECK_UINT_EQ(cursor.pos, 0);
    RF_CHECK_UINT_EQ(rf_cursor_remaining(&cursor), 3);
}

RF_TEST(read_bytes_points_into_the_buffer)
{
    const uint8_t data[] = {1, 2, 3, 4, 5};
    struct rf_cursor cursor = rf_cursor_make(data, sizeof data);

    const uint8_t *bytes = nullptr;
    RF_REQUIRE(rf_cursor_read_bytes(&cursor, 2, &bytes));
    RF_CHECK(bytes == data);
    RF_REQUIRE(rf_cursor_read_bytes(&cursor, 3, &bytes));
    RF_CHECK(bytes == data + 2);
    RF_CHECK_MEM_EQ(bytes, ((const uint8_t[]){3, 4, 5}), 3);

    RF_CHECK(rf_cursor_read_bytes(&cursor, 0, &bytes));
    RF_CHECK(!rf_cursor_read_bytes(&cursor, 1, &bytes));
}

RF_TEST(huge_length_does_not_wrap)
{
    const uint8_t data[] = {1, 2, 3, 4};
    struct rf_cursor cursor = rf_cursor_make(data, sizeof data);

    uint8_t u8 = 0;
    RF_REQUIRE(rf_cursor_read_u8(&cursor, &u8));

    /* pos + n would overflow size_t and land back inside the buffer. */
    const uint8_t *bytes = nullptr;
    RF_CHECK(!rf_cursor_read_bytes(&cursor, SIZE_MAX, &bytes));
    RF_CHECK(bytes == nullptr);
    RF_CHECK_UINT_EQ(cursor.pos, 1);
}

RF_TEST(empty_buffer_with_null_data)
{
    struct rf_cursor cursor = rf_cursor_make(nullptr, 0);

    const uint8_t *bytes = nullptr;
    RF_CHECK(rf_cursor_read_bytes(&cursor, 0, &bytes));
    RF_CHECK(bytes == nullptr);

    uint8_t u8 = 0;
    RF_CHECK(!rf_cursor_read_u8(&cursor, &u8));
}

/* Little-endian bytes p[0 .. width - 1]. */
static uint64_t little_endian(const uint8_t *p, size_t width)
{
    uint64_t v = 0;
    for (size_t i = width; i-- > 0;) {
        v = v << 8 | p[i];
    }
    return v;
}

/*
 * Against a model (a position into a buffer): any sequence of reads reads what is at the
 * position and moves past it, and one the rest cannot hold fails and moves nothing.
 */
RF_PROPERTY(reads_follow_a_position_in_the_buffer, 400)
{
    uint8_t data[64];
    const size_t size = rf_gen_length(gen, sizeof data);
    rf_gen_bytes(gen, data, size);
    struct rf_cursor cursor = rf_cursor_make(data, size);
    size_t pos = 0;
    const size_t reads = rf_gen_length(gen, 24);
    for (size_t r = 0; r < reads; r++) {
        const uint64_t kind = rf_gen_below(gen, 4);
        static const size_t widths[] = {1, 4, 8};
        const size_t n = kind == 3 ? rf_gen_length(gen, 16) : widths[kind];
        const bool fits = n <= size - pos;
        uint64_t got = 0;
        const uint8_t *bytes = nullptr;
        bool ok = false;
        if (kind == 0) {
            uint8_t v = 0;
            ok = rf_cursor_read_u8(&cursor, &v);
            got = v;
        } else if (kind == 1) {
            uint32_t v = 0;
            ok = rf_cursor_read_u32(&cursor, &v);
            got = v;
        } else if (kind == 2) {
            ok = rf_cursor_read_u64(&cursor, &got);
        } else {
            ok = rf_cursor_read_bytes(&cursor, n, &bytes);
        }
        RF_REQUIRE(ok == fits);
        if (fits && kind < 3) {
            RF_CHECK_UINT_EQ(got, little_endian(data + pos, n));
        } else if (fits) {
            RF_CHECK(bytes == data + pos);
        }
        pos += fits ? n : 0;
        RF_CHECK_UINT_EQ(rf_cursor_remaining(&cursor), size - pos);
    }
}

#include "rf_cursor.h"
#include "rf_test.h"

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

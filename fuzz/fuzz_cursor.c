/*
 * Drives rf_cursor with an arbitrary sequence of reads and checks its contract: a read
 * never moves past the end, a failed read changes nothing, and returned byte ranges are
 * readable (AddressSanitizer verifies that when the bytes are summed).
 */

#include "fuzz_target.h"
#include "rf_cursor.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    struct rf_cursor cursor = rf_cursor_make(data, size);
    uint64_t sink = 0;

    for (;;) {
        uint8_t op = 0;
        if (!rf_cursor_read_u8(&cursor, &op)) {
            break;
        }
        const size_t before = cursor.pos;
        bool ok = false;

        switch (op & 3u) {
        case 0: {
            uint8_t value = 0;
            ok = rf_cursor_read_u8(&cursor, &value);
            sink += value;
            break;
        }
        case 1: {
            uint32_t value = 0;
            ok = rf_cursor_read_u32(&cursor, &value);
            sink += value;
            break;
        }
        case 2: {
            uint64_t value = 0;
            ok = rf_cursor_read_u64(&cursor, &value);
            sink += value;
            break;
        }
        default: {
            /* A length-prefixed byte string, as GGUF stores them. */
            uint64_t length = 0;
            const uint8_t *bytes = nullptr;
            ok = rf_cursor_read_u64(&cursor, &length) && length <= SIZE_MAX &&
                 rf_cursor_read_bytes(&cursor, (size_t)length, &bytes);
            if (ok) {
                for (size_t i = 0; i < (size_t)length; i++) {
                    sink += bytes[i];
                }
            } else {
                /* The length may have been consumed before the bytes turned out short. */
                cursor.pos = before;
            }
            break;
        }
        }

        FUZZ_ASSERT(cursor.pos <= cursor.size);
        if (!ok) {
            FUZZ_ASSERT(cursor.pos == before);
            break;
        }
        FUZZ_ASSERT(cursor.pos > before);
    }

    (void)sink;
    return 0;
}

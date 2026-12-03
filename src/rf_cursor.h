#ifndef RF_CURSOR_H
#define RF_CURSOR_H

#include <stddef.h>
#include <stdint.h>

/*
 * Bounds-checked little-endian reader over a byte buffer it does not own.
 *
 * Every read either succeeds and advances the cursor, or fails and leaves both the
 * cursor and the output untouched.
 */
struct rf_cursor {
    const uint8_t *data;
    size_t size;
    size_t pos;
};

struct rf_cursor rf_cursor_make(const uint8_t *data, size_t size);
size_t rf_cursor_remaining(const struct rf_cursor *cursor);

[[nodiscard]] bool rf_cursor_read_u8(struct rf_cursor *cursor, uint8_t *out);
[[nodiscard]] bool rf_cursor_read_u32(struct rf_cursor *cursor, uint32_t *out);
[[nodiscard]] bool rf_cursor_read_u64(struct rf_cursor *cursor, uint64_t *out);

/* Points *out at the next n bytes inside the buffer; no copy is made. */
[[nodiscard]] bool rf_cursor_read_bytes(struct rf_cursor *cursor, size_t n, const uint8_t **out);

#endif

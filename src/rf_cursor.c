#include "rf_cursor.h"

#include <stddef.h>
#include <stdint.h>

struct rf_cursor rf_cursor_make(const uint8_t *data, size_t size)
{
    return (struct rf_cursor){.data = data, .size = size, .pos = 0};
}

size_t rf_cursor_remaining(const struct rf_cursor *cursor)
{
    return cursor->size - cursor->pos;
}

/*
 * Consumes n >= 1 bytes and returns where they start, or nullptr if fewer remain. A
 * cursor with a null data pointer has nothing to give, whatever its size claims.
 */
static const uint8_t *take(struct rf_cursor *cursor, size_t n)
{
    if (cursor->data == nullptr || n > rf_cursor_remaining(cursor)) {
        return nullptr;
    }
    const uint8_t *bytes = cursor->data + cursor->pos;
    cursor->pos += n;
    return bytes;
}

bool rf_cursor_read_bytes(struct rf_cursor *cursor, size_t n, const uint8_t **out)
{
    if (n == 0) {
        /* An empty buffer may have a null data pointer, and null + 0 is undefined in C23. */
        *out = cursor->data == nullptr ? nullptr : cursor->data + cursor->pos;
        return true;
    }
    const uint8_t *bytes = take(cursor, n);
    if (bytes == nullptr) {
        return false;
    }
    *out = bytes;
    return true;
}

bool rf_cursor_read_u8(struct rf_cursor *cursor, uint8_t *out)
{
    const uint8_t *bytes = take(cursor, sizeof *out);
    if (bytes == nullptr) {
        return false;
    }
    *out = bytes[0];
    return true;
}

bool rf_cursor_read_u32(struct rf_cursor *cursor, uint32_t *out)
{
    const uint8_t *bytes = take(cursor, sizeof *out);
    if (bytes == nullptr) {
        return false;
    }
    uint32_t value = 0;
    for (unsigned i = 0; i < sizeof *out; i++) {
        value |= (uint32_t)bytes[i] << (8 * i);
    }
    *out = value;
    return true;
}

bool rf_cursor_read_u64(struct rf_cursor *cursor, uint64_t *out)
{
    const uint8_t *bytes = take(cursor, sizeof *out);
    if (bytes == nullptr) {
        return false;
    }
    uint64_t value = 0;
    for (unsigned i = 0; i < sizeof *out; i++) {
        value |= (uint64_t)bytes[i] << (8 * i);
    }
    *out = value;
    return true;
}

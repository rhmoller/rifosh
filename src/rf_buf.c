#include "rf_buf.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool reserve(struct rf_buf *b, size_t extra)
{
    if (b->failed) {
        return false;
    }
    if (extra > SIZE_MAX - b->length - 1) {
        b->failed = true;
        return false;
    }
    const size_t need = b->length + extra + 1;
    if (need <= b->capacity) {
        return true;
    }
    size_t capacity = b->capacity > 0 ? b->capacity : 64;
    while (capacity < need) {
        capacity = capacity > SIZE_MAX / 2 ? need : capacity * 2;
    }
    char *grown = realloc(b->data, capacity);
    if (grown == nullptr) {
        b->failed = true;
        return false;
    }
    b->data = grown;
    b->capacity = capacity;
    return true;
}

void rf_buf_append(struct rf_buf *b, const char *bytes, size_t n)
{
    if (!reserve(b, n)) {
        return;
    }
    if (n > 0) {
        memcpy(b->data + b->length, bytes, n);
    }
    b->length += n;
    b->data[b->length] = '\0';
}

void rf_buf_append_str(struct rf_buf *b, const char *s)
{
    rf_buf_append(b, s, strlen(s));
}

void rf_buf_append_char(struct rf_buf *b, char c)
{
    rf_buf_append(b, &c, 1);
}

void rf_buf_printf(struct rf_buf *b, const char *format, ...)
{
    va_list args;
    va_start(args, format);
    va_list again;
    va_copy(again, args);
    const int n = vsnprintf(nullptr, 0, format, args);
    va_end(args);
    if (n < 0) {
        b->failed = true;
    } else if (reserve(b, (size_t)n)) {
        (void)vsnprintf(b->data + b->length, (size_t)n + 1, format, again);
        b->length += (size_t)n;
    }
    va_end(again);
}

void rf_buf_truncate(struct rf_buf *b, size_t length)
{
    if (b->data != nullptr && length <= b->length) {
        b->length = length;
        b->data[length] = '\0';
    }
}

const char *rf_buf_str(const struct rf_buf *b)
{
    return b->data != nullptr ? b->data : "";
}

void rf_buf_free(struct rf_buf *b)
{
    free(b->data);
    *b = (struct rf_buf){0};
}

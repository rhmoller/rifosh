#ifndef RF_BUF_H
#define RF_BUF_H

/*
 * A growable byte buffer, always NUL-terminated. An allocation failure sets `failed` and makes
 * every later append a no-op, so a writer checks once at the end.
 */

#include <stddef.h>

struct rf_buf {
    char *data; /* null until the first append */
    size_t length;
    size_t capacity;
    bool failed;
};

void rf_buf_append(struct rf_buf *b, const char *bytes, size_t n);
void rf_buf_append_str(struct rf_buf *b, const char *s);
void rf_buf_append_char(struct rf_buf *b, char c);
[[gnu::format(printf, 2, 3)]] void rf_buf_printf(struct rf_buf *b, const char *format, ...);

/* Drops everything after the first `length` bytes (length <= b->length). */
void rf_buf_truncate(struct rf_buf *b, size_t length);

/* The contents ("" before the first append). */
const char *rf_buf_str(const struct rf_buf *b);

void rf_buf_free(struct rf_buf *b);

#endif

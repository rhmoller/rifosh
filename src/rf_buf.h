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

/* A stretch of a buffer or a text: `size` bytes from `start`. */
struct rf_span {
    size_t start;
    size_t size;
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

/* Fails b, as an allocation failure does: for a writer that cannot write what it was given. */
void rf_buf_fail(struct rf_buf *b);

/*
 * How many buffers have failed in this process so far. A caller that passes text through many
 * buffers (some of them other modules') reads it before and after instead of checking each: if
 * it moved, something was cut short.
 */
size_t rf_buf_failures(void);

#endif

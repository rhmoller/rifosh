#ifndef RF_GGUF_WRITER_H
#define RF_GGUF_WRITER_H

/*
 * A small in-memory GGUF writer for the tests, for well-formed and malformed files alike.
 */

#include "rf_gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct writer {
    uint8_t bytes[4096];
    size_t size;
};

static inline void put(struct writer *w, const void *p, size_t n)
{
    if (w->size + n > sizeof w->bytes) {
        abort(); /* a test wrote more than it should */
    }
    memcpy(w->bytes + w->size, p, n);
    w->size += n;
}

static inline void put_u32(struct writer *w, uint32_t v)
{
    const uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    put(w, b, 4);
}

static inline void put_u64(struct writer *w, uint64_t v)
{
    put_u32(w, (uint32_t)v);
    put_u32(w, (uint32_t)(v >> 32));
}

static inline void put_str(struct writer *w, const char *s)
{
    put_u64(w, strlen(s));
    put(w, s, strlen(s));
}

static inline void header(struct writer *w, uint32_t version, uint64_t tensors, uint64_t kvs)
{
    *w = (struct writer){0};
    put(w, "GGUF", 4);
    put_u32(w, version);
    put_u64(w, tensors);
    put_u64(w, kvs);
}

static inline void kv_u32(struct writer *w, const char *key, uint32_t v)
{
    put_str(w, key);
    put_u32(w, RF_GGUF_U32);
    put_u32(w, v);
}

static inline void kv_str(struct writer *w, const char *key, const char *v)
{
    put_str(w, key);
    put_u32(w, RF_GGUF_STRING);
    put_str(w, v);
}

static inline void tensor_info(struct writer *w, const char *name, uint32_t ndim,
                               const uint64_t *ne, uint32_t type, uint64_t offset)
{
    put_str(w, name);
    put_u32(w, ndim);
    for (uint32_t d = 0; d < ndim; d++) {
        put_u64(w, ne[d]);
    }
    put_u32(w, type);
    put_u64(w, offset);
}

/* Pads to `alignment` and appends `data_size` bytes of data, byte i being i mod 256. */
static inline void data_section(struct writer *w, size_t alignment, size_t data_size)
{
    while (w->size % alignment != 0) {
        put(w, "", 1);
    }
    for (size_t i = 0; i < data_size; i++) {
        const uint8_t b = (uint8_t)i;
        put(w, &b, 1);
    }
}

static inline void kv_f32(struct writer *w, const char *key, float v)
{
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof bits);
    put_str(w, key);
    put_u32(w, RF_GGUF_F32);
    put_u32(w, bits);
}

#endif

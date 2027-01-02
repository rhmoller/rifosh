#ifndef RF_GGUF_H
#define RF_GGUF_H

/*
 * Reader for GGUF, the model file format of llama.cpp (versions 2 and 3; spec: ggml's
 * docs/gguf.md, reference reader: ggml/src/gguf.cpp). Little-endian files only.
 *
 * Layout, all integers little-endian:
 *
 *   char     magic[4]       "GGUF"
 *   uint32   version        2 or 3
 *   uint64   tensor_count
 *   uint64   kv_count
 *   kv       kv[kv_count]   key (string), uint32 value type, value
 *   info     tensors[tensor_count]
 *                           name (string), uint32 n_dims (1-4), uint64 ne[n_dims],
 *                           uint32 ggml type, uint64 offset into the data section
 *   padding to `alignment` (the u32 key general.alignment, default 32, a power of two)
 *   data section
 *
 * A string is a uint64 length and that many bytes, not terminated. An array value is a
 * uint32 element type, a uint64 count and the elements; arrays of arrays are refused.
 *
 * Besides bounds, the parser refuses everything gguf.cpp refuses: empty or duplicate keys,
 * duplicate tensor names, names of more than 63 bytes, unknown tensor types, an element count
 * of INT64_MAX or more, ne[0] not a whole number of blocks, and any tensor offset other than
 * the end of the tensor before, rounded up to the alignment. It is stricter in three ways:
 * every tensor must lie inside the file, a bool must be 0 or 1, and a tensor name must not
 * contain a NUL byte.
 */

#include "rf_quant.h"

#include <stddef.h>
#include <stdint.h>

#define RF_GGUF_MAX_DIMS 4
#define RF_GGUF_MAX_NAME 63

enum rf_gguf_value_type : uint32_t {
    RF_GGUF_U8 = 0,
    RF_GGUF_I8 = 1,
    RF_GGUF_U16 = 2,
    RF_GGUF_I16 = 3,
    RF_GGUF_U32 = 4,
    RF_GGUF_I32 = 5,
    RF_GGUF_F32 = 6,
    RF_GGUF_BOOL = 7,
    RF_GGUF_STRING = 8,
    RF_GGUF_ARRAY = 9,
    RF_GGUF_U64 = 10,
    RF_GGUF_I64 = 11,
    RF_GGUF_F64 = 12,
};

/* Bytes inside the file image, not terminated. */
struct rf_gguf_string {
    const char *data;
    size_t size;
};

struct rf_gguf_array {
    enum rf_gguf_value_type type; /* never RF_GGUF_ARRAY */
    uint64_t count;
    const uint8_t *data; /* the elements as stored; for strings, length-prefixed one by one */
    size_t size;         /* bytes */
};

struct rf_gguf_kv {
    struct rf_gguf_string key;
    enum rf_gguf_value_type type;
    union {
        uint64_t u; /* U8, U16, U32, U64, and BOOL (0 or 1) */
        int64_t i;  /* I8, I16, I32, I64 */
        double f;   /* F32, F64 */
        struct rf_gguf_string s;
        struct rf_gguf_array array;
    } value;
};

struct rf_gguf_tensor {
    struct rf_gguf_string name;
    uint32_t ndim;
    uint64_t ne[RF_GGUF_MAX_DIMS]; /* dimensions past ndim are 1; ne[0] varies fastest */
    enum rf_qtype type;
    uint64_t offset;     /* from the start of the data section */
    size_t size;         /* bytes */
    const uint8_t *data; /* inside the file image */
};

struct rf_gguf_shard {
    const uint8_t *file;
    size_t file_size;
    void *mapping;
    const uint8_t *data; /* start of this shard's data section */
    size_t data_size;    /* bytes of this shard's data section */
    size_t data_offset;  /* aligned offset in the combined data section */
};

struct rf_gguf {
    uint32_t version;
    size_t alignment;
    size_t kv_count;
    struct rf_gguf_kv *kv;
    size_t tensor_count;
    struct rf_gguf_tensor *tensors;
    const uint8_t *data; /* start of the data section (shard 0 for a split file) */

    /* The file image. After rf_gguf_parse it belongs to the caller and must outlive this
     * struct; after rf_gguf_open on a single file, `mapping` is its mapping, which
     * rf_gguf_free unmaps. */
    const uint8_t *file;
    size_t file_size;
    void *mapping;

    /* For a multi-shard split GGUF (-00001-of-0000N.gguf), rf_gguf_open maps every shard
     * here and shifts each tensor's `offset` into the combined data section of
     * `total_data_size` bytes; empty (shard_count == 0) for a single file. */
    size_t shard_count;
    struct rf_gguf_shard *shards;
    size_t total_data_size;
};

/*
 * Parses a whole file image. On success *out points into `file`, owns its tables, and must
 * be released with rf_gguf_free. On failure *out is empty (safe to free) and, if error is not
 * null, it holds a message.
 */
[[nodiscard]] bool rf_gguf_parse(const uint8_t *file, size_t size, struct rf_gguf *out, char *error,
                                 size_t error_size);

/* Maps a file read-only and parses it. */
[[nodiscard]] bool rf_gguf_open(const char *path, struct rf_gguf *out, char *error,
                                size_t error_size);

void rf_gguf_free(struct rf_gguf *gguf);

/*
 * Lets go of the mapping's whole pages inside the n bytes from byte `at` of the file, for what
 * has been copied elsewhere: they leave the process's resident memory and stay in the page
 * cache, and a later read brings them back. Does nothing without a mapping (rf_gguf_parse) or
 * for bytes the file does not have.
 */
void rf_gguf_release(const struct rf_gguf *gguf, size_t at, size_t n);

/* Whether s holds exactly the C string text. */
[[nodiscard]] bool rf_gguf_string_eq(struct rf_gguf_string s, const char *text);

/* The tensor or key/value pair with this name, or null. */
[[nodiscard]] const struct rf_gguf_tensor *rf_gguf_find_tensor(const struct rf_gguf *gguf,
                                                               const char *name);
[[nodiscard]] const struct rf_gguf_kv *rf_gguf_find_kv(const struct rf_gguf *gguf, const char *key);

/*
 * Typed lookups: false if the key is missing or holds another kind of value. get_uint
 * accepts any unsigned type and any signed type holding a value >= 0; get_float F32 or F64.
 */
[[nodiscard]] bool rf_gguf_get_uint(const struct rf_gguf *gguf, const char *key, uint64_t *out);
[[nodiscard]] bool rf_gguf_get_float(const struct rf_gguf *gguf, const char *key, double *out);
[[nodiscard]] bool rf_gguf_get_string(const struct rf_gguf *gguf, const char *key,
                                      struct rf_gguf_string *out);

#endif

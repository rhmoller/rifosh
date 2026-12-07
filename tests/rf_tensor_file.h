#ifndef RF_TENSOR_FILE_H
#define RF_TENSOR_FILE_H

/*
 * One tensor in a file: the format golden reference dumps use (tools/golden), and the
 * format rifosh writes its own intermediates in to compare with them.
 *
 * Layout, all integers little-endian, no padding:
 *
 *   char     magic[4]      "RFT1"
 *   uint32   dtype         0 = f32, 1 = i32
 *   uint32   ndim          1 to 4
 *   uint64   ne[ndim]      elements per dimension, each >= 1; ne[0] varies fastest (ggml order)
 *   uint32   name_len      0 to RF_TENSOR_MAX_NAME
 *   char     name[name_len] no terminator, no NUL bytes
 *   element  data[ne[0] * ... * ne[ndim-1]]   4 bytes each, little-endian
 *
 * The file ends exactly after the data.
 */

#include <stddef.h>
#include <stdint.h>

#define RF_TENSOR_MAX_DIMS 4
#define RF_TENSOR_MAX_NAME 255

enum rf_dtype {
    RF_DTYPE_F32 = 0,
    RF_DTYPE_I32 = 1,
};

struct rf_tensor {
    enum rf_dtype dtype;
    uint32_t ndim;
    uint64_t ne[RF_TENSOR_MAX_DIMS]; /* dimensions past ndim are 1 */
    size_t count;                    /* number of elements */
    char name[RF_TENSOR_MAX_NAME + 1];
    void *data; /* count elements of dtype, owned, suitably aligned; float * or int32_t * */
};

/*
 * Parses a whole file image. On success *out owns a copy of the data and must be released
 * with rf_tensor_free. On failure *out is empty (safe to free) and, if error is not null, it
 * holds a message.
 */
[[nodiscard]] bool rf_tensor_parse(const uint8_t *bytes, size_t size, struct rf_tensor *out,
                                   char *error, size_t error_size);

/* rf_tensor_parse on the contents of a file. */
[[nodiscard]] bool rf_tensor_load(const char *path, struct rf_tensor *out, char *error,
                                  size_t error_size);

void rf_tensor_free(struct rf_tensor *tensor);

#endif

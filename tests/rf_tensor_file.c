#include "rf_tensor_file.h"

#include "rf_cursor.h"
#include "rf_file.h"

#include <stdarg.h>
#include <stdbit.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Element data is copied straight out of the file. */
static_assert(__STDC_ENDIAN_NATIVE__ == __STDC_ENDIAN_LITTLE__,
              "rifosh assumes a little-endian host");

static const uint8_t magic[4] = {'R', 'F', 'T', '1'};
static constexpr size_t element_size = 4;

[[gnu::format(printf, 3, 4)]] static bool fail(char *error, size_t error_size, const char *format,
                                               ...)
{
    if (error != nullptr && error_size > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return false;
}

static bool parse_header(struct rf_cursor *cursor, struct rf_tensor *out, char *error,
                         size_t error_size)
{
    const uint8_t *file_magic = nullptr;
    if (!rf_cursor_read_bytes(cursor, sizeof magic, &file_magic) ||
        memcmp(file_magic, magic, sizeof magic) != 0) {
        return fail(error, error_size, "not a tensor file (bad magic)");
    }

    uint32_t dtype = 0;
    if (!rf_cursor_read_u32(cursor, &dtype)) {
        return fail(error, error_size, "truncated header");
    }
    if (dtype != RF_DTYPE_F32 && dtype != RF_DTYPE_I32) {
        return fail(error, error_size, "unknown dtype %u", (unsigned)dtype);
    }
    out->dtype = (enum rf_dtype)dtype;

    if (!rf_cursor_read_u32(cursor, &out->ndim)) {
        return fail(error, error_size, "truncated header");
    }
    if (out->ndim < 1 || out->ndim > RF_TENSOR_MAX_DIMS) {
        return fail(error, error_size, "ndim %u is outside 1..%d", (unsigned)out->ndim,
                    RF_TENSOR_MAX_DIMS);
    }

    size_t count = 1;
    for (uint32_t d = 0; d < RF_TENSOR_MAX_DIMS; d++) {
        out->ne[d] = 1;
        if (d >= out->ndim) {
            continue;
        }
        if (!rf_cursor_read_u64(cursor, &out->ne[d])) {
            return fail(error, error_size, "truncated shape");
        }
        if (out->ne[d] == 0) {
            return fail(error, error_size, "dimension %u is zero", (unsigned)d);
        }
        if (out->ne[d] > SIZE_MAX / element_size / count) {
            return fail(error, error_size, "shape is too large");
        }
        count *= (size_t)out->ne[d];
    }
    out->count = count;

    uint32_t name_len = 0;
    const uint8_t *name = nullptr;
    if (!rf_cursor_read_u32(cursor, &name_len) || !rf_cursor_read_bytes(cursor, name_len, &name)) {
        return fail(error, error_size, "truncated name");
    }
    if (name_len > RF_TENSOR_MAX_NAME) {
        return fail(error, error_size, "name is %u bytes, over the limit of %d", (unsigned)name_len,
                    RF_TENSOR_MAX_NAME);
    }
    if (name_len > 0) {
        if (memchr(name, '\0', name_len) != nullptr) {
            return fail(error, error_size, "name contains a NUL byte");
        }
        memcpy(out->name, name, name_len);
    }
    out->name[name_len] = '\0';
    return true;
}

bool rf_tensor_parse(const uint8_t *bytes, size_t size, struct rf_tensor *out, char *error,
                     size_t error_size)
{
    *out = (struct rf_tensor){0};
    struct rf_tensor parsed = {0};
    struct rf_cursor cursor = rf_cursor_make(bytes, size);
    if (!parse_header(&cursor, &parsed, error, error_size)) {
        return false;
    }

    const size_t data_size = parsed.count * element_size;
    if (data_size == 0) { /* unreachable: every dimension is >= 1, but malloc(0) must not happen */
        return fail(error, error_size, "empty tensor");
    }
    if (rf_cursor_remaining(&cursor) != data_size) {
        return fail(error, error_size, "data is %zu bytes, shape needs %zu",
                    rf_cursor_remaining(&cursor), data_size);
    }
    const uint8_t *data = nullptr;
    if (!rf_cursor_read_bytes(&cursor, data_size, &data)) {
        return fail(error, error_size, "truncated data");
    }

    parsed.data = malloc(data_size);
    if (parsed.data == nullptr) {
        return fail(error, error_size, "out of memory for %zu bytes", data_size);
    }
    memcpy(parsed.data, data, data_size);
    *out = parsed;
    return true;
}

bool rf_tensor_load(const char *path, struct rf_tensor *out, char *error, size_t error_size)
{
    *out = (struct rf_tensor){0};
    uint8_t *bytes = nullptr;
    size_t size = 0;
    if (!rf_read_file(path, &bytes, &size)) {
        return fail(error, error_size, "%s: cannot read", path);
    }
    char parse_error[256] = "";
    bool ok = rf_tensor_parse(bytes, size, out, parse_error, sizeof parse_error);
    free(bytes);
    if (!ok) {
        return fail(error, error_size, "%s: %s", path, parse_error);
    }
    return true;
}

void rf_tensor_free(struct rf_tensor *tensor)
{
    free(tensor->data);
    *tensor = (struct rf_tensor){0};
}

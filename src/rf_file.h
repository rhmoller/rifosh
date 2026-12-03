#ifndef RF_FILE_H
#define RF_FILE_H

#include <stddef.h>
#include <stdint.h>

/*
 * Reads a whole file into a new malloc'd buffer. On success the caller frees *data (which is
 * non-null even for an empty file). On failure *data is null and the reason is printed to
 * stderr.
 */
[[nodiscard]] bool rf_read_file(const char *path, uint8_t **data, size_t *size);

#endif

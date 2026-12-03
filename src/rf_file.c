#include "rf_file.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

bool rf_read_file(const char *path, uint8_t **data, size_t *size)
{
    *data = nullptr;
    *size = 0;

    FILE *file = fopen(path, "rb");
    if (file == nullptr) {
        perror(path);
        return false;
    }

    size_t capacity = 4096;
    size_t used = 0;
    uint8_t *buffer = malloc(capacity);
    bool ok = buffer != nullptr;
    while (ok) {
        used += fread(buffer + used, 1, capacity - used, file);
        if (used < capacity) {
            ok = ferror(file) == 0;
            break;
        }
        if (capacity > SIZE_MAX / 2) {
            ok = false;
            break;
        }
        capacity *= 2;
        uint8_t *grown = realloc(buffer, capacity);
        if (grown == nullptr) {
            ok = false;
        } else {
            buffer = grown;
        }
    }
    fclose(file);

    if (!ok) {
        fprintf(stderr, "%s: read failed\n", path);
        free(buffer);
        return false;
    }
    *data = buffer;
    *size = used;
    return true;
}

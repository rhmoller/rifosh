/*
 * Fuzzes rf_image_decode (Wuffs header check + decode) on arbitrary bytes.
 */

#include "fuzz_target.h"
#include "rf_image.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    struct rf_image_rgb img = {0};
    char err[64] = "";
    if (rf_image_decode(data, size, &img, err, sizeof err)) {
        FUZZ_ASSERT(img.width > 0 && img.width <= RF_IMAGE_MAX_DIM);
        FUZZ_ASSERT(img.height > 0 && img.height <= RF_IMAGE_MAX_DIM);
        FUZZ_ASSERT((uint64_t)img.width * (uint64_t)img.height <= RF_IMAGE_MAX_PIXELS);
        FUZZ_ASSERT(img.pixels != nullptr);
        rf_image_rgb_free(&img);
    } else {
        FUZZ_ASSERT(img.pixels == nullptr && img.width == 0 && img.height == 0);
    }
    return 0;
}

/*
 * Fuzzes rf_base64_decode and rf_data_uri_parse on arbitrary bytes.
 */

#include "fuzz_target.h"
#include "rf_base64.h"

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
    static constexpr size_t max_out = (size_t)1024 * 1024;
    const char *text = (const char *)data;
    uint8_t *out = nullptr;
    size_t out_len = 0;
    if (rf_base64_decode(text, size, max_out, &out, &out_len)) {
        FUZZ_ASSERT(out_len <= max_out);
        FUZZ_ASSERT(out_len == 0 || out != nullptr);
    } else {
        FUZZ_ASSERT(out == nullptr && out_len == 0);
    }
    free(out);

    const char *b64 = nullptr;
    size_t b64_len = 0;
    char err[64] = "";
    if (rf_data_uri_parse(text, size, &b64, &b64_len, err, sizeof err)) {
        FUZZ_ASSERT(b64 >= text && b64 + b64_len <= text + size);
        out = nullptr;
        out_len = 0;
        if (rf_base64_decode(b64, b64_len, max_out, &out, &out_len)) {
            FUZZ_ASSERT(out_len <= max_out);
        }
        free(out);
    }
    return 0;
}

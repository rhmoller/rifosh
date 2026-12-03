/*
 * Parses arbitrary bytes as a tensor file. AddressSanitizer catches any read outside the
 * input, LeakSanitizer any lost allocation; the checks below hold the parser to its
 * contract on what it accepts.
 */

#include "fuzz_target.h"
#include "rf_tensor_file.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    struct rf_tensor tensor;
    char error[256];
    if (!rf_tensor_parse(data, size, &tensor, error, sizeof error)) {
        FUZZ_ASSERT(tensor.data == nullptr);
        FUZZ_ASSERT(error[0] != '\0');
        rf_tensor_free(&tensor);
        return 0;
    }

    FUZZ_ASSERT(tensor.ndim >= 1 && tensor.ndim <= RF_TENSOR_MAX_DIMS);
    FUZZ_ASSERT(tensor.dtype == RF_DTYPE_F32 || tensor.dtype == RF_DTYPE_I32);
    size_t count = 1;
    for (unsigned d = 0; d < RF_TENSOR_MAX_DIMS; d++) {
        FUZZ_ASSERT(tensor.ne[d] >= 1);
        FUZZ_ASSERT(d < tensor.ndim || tensor.ne[d] == 1);
        count *= (size_t)tensor.ne[d];
    }
    FUZZ_ASSERT(count == tensor.count);
    FUZZ_ASSERT(strlen(tensor.name) <= RF_TENSOR_MAX_NAME);
    /* The data must be the tail of the input, copied exactly. */
    FUZZ_ASSERT(size >= tensor.count * 4);
    FUZZ_ASSERT(memcmp(tensor.data, data + size - tensor.count * 4, tensor.count * 4) == 0);

    rf_tensor_free(&tensor);
    return 0;
}

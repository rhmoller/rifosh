/*
 * Parses arbitrary bytes as a safetensors shard and as a HuggingFace tokenizer.json.
 * AddressSanitizer catches any out-of-bounds read, LeakSanitizer any lost allocation.
 */

#include "fuzz_target.h"
#include "rf_safetensors.h"
#include "rf_tokenizer.h"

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
    char err[128];
    struct rf_safetensors st = {0};
    if (rf_st_parse(data, size, &st, err, sizeof err)) {
        for (size_t i = 0; i < st.tensor_count; i++) {
            const struct rf_st_tensor *t = &st.tensors[i];
            FUZZ_ASSERT(t->name != nullptr && t->name_len > 0);
            FUZZ_ASSERT(t->ndim <= RF_ST_MAX_DIMS);
            FUZZ_ASSERT(t->data >= data && (size_t)(t->data - data) <= size);
            FUZZ_ASSERT(t->size <= size - (size_t)(t->data - data));
            FUZZ_ASSERT(rf_st_find(&st, t->name) == t);
        }
        rf_st_free(&st);
    }
    struct rf_tokenizer tok = {0};
    if (rf_tokenizer_parse_hf(data, size, RF_PRE_GPT4O, &tok, err, sizeof err)) {
        int32_t out[32];
        (void)rf_tokenize(&tok, "hi", 2, true, out, 32);
        rf_tokenizer_free(&tok);
    }
    return 0;
}

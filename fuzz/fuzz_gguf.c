/*
 * Parses arbitrary bytes as a GGUF file. AddressSanitizer catches any read outside the input,
 * LeakSanitizer any lost allocation; the checks below hold the parser to its contract on what
 * it accepts (src/rf_gguf.h).
 */

#include "fuzz_target.h"
#include "rf_gguf.h"
#include "rf_quant.h"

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

static bool inside(const uint8_t *p, size_t n, const uint8_t *data, size_t size)
{
    return p >= data && (size_t)(p - data) <= size && n <= size - (size_t)(p - data);
}

static void check_kv(const struct rf_gguf *g, const uint8_t *data, size_t size)
{
    for (size_t i = 0; i < g->kv_count; i++) {
        const struct rf_gguf_kv *kv = &g->kv[i];
        FUZZ_ASSERT(kv->key.size > 0);
        FUZZ_ASSERT(inside((const uint8_t *)kv->key.data, kv->key.size, data, size));
        FUZZ_ASSERT(kv->type <= RF_GGUF_F64);
        if (kv->type == RF_GGUF_STRING) {
            FUZZ_ASSERT(inside((const uint8_t *)kv->value.s.data, kv->value.s.size, data, size));
        } else if (kv->type == RF_GGUF_ARRAY) {
            FUZZ_ASSERT(kv->value.array.type != RF_GGUF_ARRAY);
            FUZZ_ASSERT(inside(kv->value.array.data, kv->value.array.size, data, size));
        } else if (kv->type == RF_GGUF_BOOL) {
            FUZZ_ASSERT(kv->value.u <= 1);
        }
        for (size_t j = 0; j < i; j++) {
            FUZZ_ASSERT(kv->key.size != g->kv[j].key.size ||
                        memcmp(kv->key.data, g->kv[j].key.data, kv->key.size) != 0);
        }
    }
}

static void check_tensors(const struct rf_gguf *g, const uint8_t *data, size_t size)
{
    FUZZ_ASSERT(g->alignment > 0 && (g->alignment & (g->alignment - 1)) == 0);
    FUZZ_ASSERT(inside(g->data, 0, data, size));
    for (size_t i = 0; i < g->tensor_count; i++) {
        const struct rf_gguf_tensor *t = &g->tensors[i];
        FUZZ_ASSERT(t->name.size <= RF_GGUF_MAX_NAME);
        FUZZ_ASSERT(t->ndim >= 1 && t->ndim <= RF_GGUF_MAX_DIMS);
        uint64_t rows = 1;
        for (uint32_t d = 1; d < RF_GGUF_MAX_DIMS; d++) {
            FUZZ_ASSERT(d < t->ndim || t->ne[d] == 1);
            rows *= t->ne[d]; /* cannot overflow: the parser bounds the element count */
        }
        /* With no rows, ne[0] may be anything, even too large for a row size. */
        FUZZ_ASSERT(rf_qtype_block_weights(t->type) > 0);
        if (rows == 0) {
            FUZZ_ASSERT(t->size == 0);
        } else {
            const size_t row_bytes = rf_qtype_row_bytes(t->type, t->ne[0]);
            FUZZ_ASSERT(row_bytes > 0 || t->ne[0] == 0);
            FUZZ_ASSERT(t->size / rows == row_bytes && t->size % rows == 0);
        }
        FUZZ_ASSERT(t->offset % g->alignment == 0);
        FUZZ_ASSERT(t->data == g->data + t->offset);
        FUZZ_ASSERT(inside(t->data, t->size, data, size));
        /* Names hold no NUL, so a terminated copy finds this tensor and no other. */
        char name[RF_GGUF_MAX_NAME + 1];
        memcpy(name, t->name.data, t->name.size);
        name[t->name.size] = '\0';
        FUZZ_ASSERT(rf_gguf_find_tensor(g, name) == t);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    struct rf_gguf g;
    char error[256];
    if (!rf_gguf_parse(data, size, &g, error, sizeof error)) {
        FUZZ_ASSERT(g.kv == nullptr && g.tensors == nullptr);
        FUZZ_ASSERT(error[0] != '\0');
        rf_gguf_free(&g);
        return 0;
    }
    FUZZ_ASSERT(g.version == 2 || g.version == 3);
    FUZZ_ASSERT(g.file == data && g.file_size == size && g.mapping == nullptr);
    check_kv(&g, data, size);
    check_tensors(&g, data, size);
    rf_gguf_free(&g);
    return 0;
}

/*
 * rf_json on arbitrary bytes: parsing never reads out of bounds, and what parses writes back,
 * in either style, as text that parses to the same value (its writing is a fixed point).
 * "Infinity", which json.dumps writes for an overflowing number, is not JSON and ends the check.
 */

#include "fuzz_target.h"
#include "rf_buf.h"
#include "rf_json.h"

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

static void check_fixed_point(const struct rf_json *v, struct rf_json_style style)
{
    struct rf_buf once = {0};
    rf_json_write(&once, v, style);
    FUZZ_ASSERT(!once.failed);
    struct rf_json_doc again;
    if (!rf_json_parse(rf_buf_str(&once), once.length, &again, nullptr, 0)) {
        FUZZ_ASSERT(strstr(rf_buf_str(&once), "Infinity") != nullptr);
        rf_buf_free(&once);
        return;
    }
    struct rf_buf twice = {0};
    rf_json_write(&twice, again.root, style);
    FUZZ_ASSERT(!twice.failed && twice.length == once.length &&
                memcmp(rf_buf_str(&twice), rf_buf_str(&once), once.length) == 0);
    rf_buf_free(&twice);
    rf_json_free(&again);
    rf_buf_free(&once);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    struct rf_json_doc doc;
    char error[128];
    if (!rf_json_parse((const char *)data, size, &doc, error, sizeof error)) {
        FUZZ_ASSERT(doc.root == nullptr && doc.blocks == nullptr);
        return 0;
    }
    check_fixed_point(doc.root, (struct rf_json_style){0});
    check_fixed_point(doc.root, (struct rf_json_style){.sort_keys = true, .compact = true});
    rf_json_free(&doc);
    return 0;
}

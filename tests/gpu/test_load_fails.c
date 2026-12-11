/*
 * The model loaders without memory: rf_inkling_model_load and rf_qwen4_load return false, with "out
 * of memory" for a caller that takes the message, and without writing one for a caller that
 * passes null (their headers: "error (if not null)"). The loaders' first allocation fails
 * here: the linker wraps calloc for this test (-Wl,--wrap=calloc), and the wrapper refuses
 * when told. Needs no model and no GPU: that allocation comes before the file is opened.
 */
#include "rf_inkling_model.h"
#include "rf_qwen4.h"
#include "rf_test.h"

#include <stddef.h>

// The linker's names, and it must see them.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)
void *__real_calloc(size_t count, size_t size);
void *__wrap_calloc(size_t count, size_t size);

static bool refuse; /* the next calloc gives null */

void *__wrap_calloc(size_t count, size_t size)
{
    if (refuse) {
        refuse = false;
        return nullptr;
    }
    return __real_calloc(count, size);
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)

RF_TEST(inklings_loader_without_memory_says_so)
{
    struct rf_inkling_model *m = nullptr;
    char error[64] = "";
    refuse = true;
    const bool loaded = rf_inkling_model_load("no such file", &m, error, sizeof error);
    const bool refused = !refuse; /* it was the loader's allocation */
    refuse = false;
    RF_CHECK(!loaded && refused && m == nullptr);
    RF_CHECK_STR_EQ(error, "out of memory");
}

RF_TEST(inklings_loader_without_memory_writes_no_message_to_null)
{
    struct rf_inkling_model *m = nullptr;
    refuse = true;
    /* (a size with it: a loader that only looked at the size would write) */
    const bool loaded = rf_inkling_model_load("no such file", &m, nullptr, 64);
    refuse = false;
    RF_CHECK(!loaded && m == nullptr);
}

RF_TEST(qwen4s_loader_without_memory_says_so)
{
    struct rf_qwen4_model *m = nullptr;
    char error[64] = "";
    refuse = true;
    const bool loaded = rf_qwen4_load("no such file", &m, error, sizeof error);
    const bool refused = !refuse;
    refuse = false;
    RF_CHECK(!loaded && refused && m == nullptr);
    RF_CHECK_STR_EQ(error, "out of memory");
}

RF_TEST(qwen4s_loader_without_memory_writes_no_message_to_null)
{
    struct rf_qwen4_model *m = nullptr;
    refuse = true;
    const bool loaded = rf_qwen4_load("no such file", &m, nullptr, 64);
    refuse = false;
    RF_CHECK(!loaded && m == nullptr);
}

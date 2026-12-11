/*
 * Inkling files that are wrong in one tensor's type: the loader and the engine refuse them
 * and say why. A wrong file is made from the real one: its head (the keys and the tensor
 * table) with one tensor's type changed and the offsets after it moved, over a data section
 * that is a hole, so it takes megabytes on disk. Its weights are zeroes, which is enough for
 * what is checked before any pass. Needs RIFOSH_MODEL, RIFOSH_DRAFT and a GPU. Labels: model,
 * gpu.
 *
 * A file refused in the checking pass is refused before its weights go to the device: the
 * linker wraps rf_loader_copy for this test (-Wl,--wrap=rf_loader_copy), and the wrapper
 * counts the copies.
 */
#include "rf_engine.h"
#include "rf_engine_inkling.h"
#include "rf_engine_model.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_inkling_model.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const struct rf_engine_model *const families[] = {&rf_engine_inkling, nullptr};

struct rf_loader;

// The linker's names, and it must see them.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)
bool __real_rf_loader_copy(struct rf_loader *l, size_t *size);
bool __wrap_rf_loader_copy(struct rf_loader *l, size_t *size);

static unsigned copies; /* of a data section to the device, so far */

bool __wrap_rf_loader_copy(struct rf_loader *l, size_t *size)
{
    copies++;
    return __real_rf_loader_copy(l, size);
}
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming,misc-use-internal-linkage)

/* The real model's file, or the test is skipped. */
static const char *real_model(void)
{
    const char *model = getenv("RIFOSH_MODEL");
    if (model == nullptr || getenv("RIFOSH_DRAFT") == nullptr) {
        RF_SKIP("RIFOSH_MODEL or RIFOSH_DRAFT is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    return model;
}

/* The bytes of t's weights as another type. */
static size_t size_as(const struct rf_gguf_tensor *t, enum rf_qtype type)
{
    uint64_t weights = 1;
    for (uint32_t i = 0; i < t->ndim; i++) {
        weights *= t->ne[i];
    }
    return (size_t)(weights / rf_qtype_block_weights(type) * rf_qtype_block_bytes(type));
}

/*
 * Writes `model`'s head to `path` with `tensor` as `type`, each tensor's offset where the one
 * before it now ends (the parser asks for that), and the file as long as its tensors reach.
 */
static bool wrong_copy(const char *model, const char *tensor, enum rf_qtype type, const char *path)
{
    struct rf_gguf g;
    char error[128] = "";
    if (!rf_gguf_open(model, &g, error, sizeof error)) {
        return false;
    }
    const size_t head = (size_t)(g.data - g.file);
    uint8_t *copy = malloc(head);
    bool found = false;
    uint64_t at = 0; /* where the next tensor's weights start, in the data section */
    if (copy != nullptr) {
        memcpy(copy, g.file, head);
    }
    for (size_t i = 0; copy != nullptr && i < g.tensor_count; i++) {
        const struct rf_gguf_tensor *t = &g.tensors[i];
        /* after the name: u32 ndim, u64 ne[ndim], then u32 type and u64 offset */
        uint8_t *entry = copy + ((const uint8_t *)t->name.data - g.file) + t->name.size +
                         sizeof(uint32_t) + t->ndim * sizeof(uint64_t);
        size_t size = t->size;
        if (rf_gguf_string_eq(t->name, tensor)) {
            const uint32_t as = (uint32_t)type;
            memcpy(entry, &as, sizeof as);
            size = size_as(t, type);
            found = true;
        }
        memcpy(entry + sizeof(uint32_t), &at, sizeof at);
        at = (at + size + g.alignment - 1) / g.alignment * g.alignment;
    }
    FILE *f = found ? fopen(path, "wb") : nullptr;
    bool ok = f != nullptr && fwrite(copy, 1, head, f) == head && fflush(f) == 0 &&
              ftruncate(fileno(f), (off_t)(head + at)) == 0;
    if (f != nullptr) {
        ok = fclose(f) == 0 && ok;
    }
    free(copy);
    rf_gguf_free(&g);
    return ok;
}

/* rf_inkling_loop_controller reads the controllers as F32. One that is not is refused when the file
 * is checked, with its place and type, before anything is copied to the device. */
RF_TEST(loop_controllers_that_are_not_f32_are_refused)
{
    const char *model = real_model();
    static const char path[] = WRONG_MODEL_FILE;
    char name[96];
    (void)snprintf(name, sizeof name, "blk.%d.loop_k_ctrl_gain.weight", RF_INKLING_CORE_FIRST);
    RF_REQUIRE(wrong_copy(model, name, RF_BF16, path));
    struct rf_inkling_model *m = nullptr;
    char error[160] = "";
    const unsigned before = copies;
    const bool loaded = rf_inkling_model_load(path, &m, error, sizeof error);
    RF_CHECK(!loaded);
    RF_CHECK_UINT_EQ(copies - before, 0);
    char want[160];
    (void)snprintf(want, sizeof want, "loop controller 1 of layer %d is bf16, not f32",
                   RF_INKLING_CORE_FIRST);
    RF_CHECK_STR_EQ(error, want);
    if (loaded) {
        rf_inkling_model_free(m);
    }
    (void)remove(path);
}

/* The drafter reads the model's output head as Q6_K (rf_inkling_draft_block). With a head of
 * another type the engine does not open with the drafter, and says why; without it, it opens. */
RF_TEST(a_drafter_refuses_a_model_whose_output_is_not_q6_k)
{
    const char *model = real_model();
    static const char path[] = WRONG_MODEL_FILE;
    RF_REQUIRE(wrong_copy(model, "output.weight", RF_Q4_K, path));
    struct rf_engine_options o = {
        .model = path, .draft = getenv("RIFOSH_DRAFT"), .context = 256, .p_min = -1.0f};
    struct rf_engine e;
    char error[160] = "";
    const bool drafted = rf_engine_open(families, &o, &e, error, sizeof error);
    RF_CHECK(!drafted);
    RF_CHECK_STR_EQ(error, "the drafter reads the model's output.weight as q6_K");
    if (drafted) {
        rf_engine_close(&e);
    }
    o.draft = nullptr;
    error[0] = '\0';
    const unsigned before = copies;
    const bool plain = rf_engine_open(families, &o, &e, error, sizeof error);
    RF_CHECK(plain);
    RF_CHECK_UINT_EQ(copies - before, 1); /* (the wrapper sees the loader's copy) */
    RF_CHECK_STR_EQ(error, "");
    if (plain) {
        rf_engine_close(&e);
    }
    (void)remove(path);
}

/*
 * The loaders' shared part (rf_loader.h) on a file made here: the checks of keys and tensors,
 * and a device copy that leaves host tensors out and keeps the others' alignment.
 */

#include "gguf_writer.h"
#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_loader.h"
#include "rf_quant.h"
#include "rf_test.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ALIGNMENT = 32,
    A_AT = 0,      /* a: f32 [8], 32 bytes */
    HOST_AT = 32,  /* host: f32 [3], 12 bytes and 20 of padding */
    B_AT = 64,     /* b: f32 [4, 2], 32 bytes */
    Q_AT = 96,     /* q: q8_0 [32, 2], 68 bytes and 28 of padding */
    LAST_AT = 192, /* last: f32 [5], 20 bytes, and the file ends */
    DATA = 212
};

/* A key holding an array of `count` values of a fixed-width type, `bytes` in all. */
static void kv_array(struct writer *w, const char *key, enum rf_gguf_value_type type,
                     uint64_t count, const void *values, size_t bytes)
{
    put_str(w, key);
    put_u32(w, RF_GGUF_ARRAY);
    put_u32(w, type);
    put_u64(w, count);
    put(w, values, bytes);
}

/* The file, parsed where it was written: it lives as long as the process. */
static void toy_file(struct rf_gguf *g)
{
    static struct writer w;
    header(&w, 3, 5, 7);
    kv_str(&w, "general.architecture", "toy");
    kv_u32(&w, "toy.n", 7);
    kv_f32(&w, "toy.eps", 0.5f);
    kv_array(&w, "toy.layers", RF_GGUF_U32, 3, (const uint32_t[]){20, 24, 4000000000U}, 12);
    kv_array(&w, "toy.flags", RF_GGUF_BOOL, 3, (const uint8_t[]){1, 0, 1}, 3);
    kv_array(&w, "toy.wide", RF_GGUF_I64, 2, (const int64_t[]){5, INT64_MAX}, 16);
    kv_array(&w, "toy.signed", RF_GGUF_I32, 2, (const int32_t[]){5, -1}, 8);
    tensor_info(&w, "a", 1, (const uint64_t[]){8}, RF_F32, A_AT);
    tensor_info(&w, "host", 1, (const uint64_t[]){3}, RF_F32, HOST_AT);
    tensor_info(&w, "b", 2, (const uint64_t[]){4, 2}, RF_F32, B_AT);
    tensor_info(&w, "q", 2, (const uint64_t[]){32, 2}, RF_Q8_0, Q_AT);
    tensor_info(&w, "last", 1, (const uint64_t[]){5}, RF_F32, LAST_AT);
    data_section(&w, ALIGNMENT, DATA);
    char error[256] = "";
    if (!rf_gguf_parse(w.bytes, w.size, g, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "the toy file does not parse: %s", error);
        exit(1);
    }
}

static struct rf_loader loader(const struct rf_gguf *g, char *error, size_t error_size)
{
    error[0] = '\0';
    return (struct rf_loader){
        .g = g, .arch = "toy", .error = error, .error_size = error_size, .ok = true};
}

static bool only_f32(enum rf_qtype type)
{
    return type == RF_F32;
}

static bool only_q8_0(enum rf_qtype type)
{
    return type == RF_Q8_0;
}

RF_TEST(keys_are_read_under_the_architecture)
{
    struct rf_gguf g;
    toy_file(&g);
    char error[256];
    struct rf_loader l = loader(&g, error, sizeof error);
    rf_loader_check_architecture(&l);
    rf_loader_expect_uint(&l, "n", 7);
    RF_CHECK_UINT_EQ(rf_loader_uint(&l, "n"), 7);
    RF_CHECK(rf_test_same_float(rf_loader_float(&l, "eps"), 0.5f));
    RF_CHECK(l.ok);
    RF_CHECK_STR_EQ(error, "");

    rf_loader_expect_uint(&l, "n", 8);
    RF_CHECK(!l.ok);
    RF_CHECK_STR_EQ(error, "key toy.n is not 8");
    /* the first message is kept */
    RF_CHECK_UINT_EQ(rf_loader_uint(&l, "none"), 0);
    RF_CHECK_STR_EQ(error, "key toy.n is not 8");

    l = loader(&g, error, sizeof error);
    RF_CHECK_UINT_EQ(rf_loader_uint(&l, "none"), 0);
    RF_CHECK_STR_EQ(error, "key toy.none is missing");
    l = loader(&g, error, sizeof error);
    (void)rf_loader_float(&l, "none");
    RF_CHECK_STR_EQ(error, "key toy.none is missing");
    l = loader(&g, error, sizeof error);
    rf_loader_expect_uint(&l, "none", 0);
    RF_CHECK_STR_EQ(error, "key toy.none is not 0");
    l = loader(&g, error, sizeof error);
    l.arch = "other";
    rf_loader_check_architecture(&l);
    RF_CHECK_STR_EQ(error, "the file's architecture is not other");
    rf_gguf_free(&g);
}

RF_TEST(integer_arrays_are_read_whole_or_not_at_all)
{
    struct rf_gguf g;
    toy_file(&g);
    char error[256];
    struct rf_loader l = loader(&g, error, sizeof error);
    uint64_t v[3] = {0};
    rf_loader_uint_array(&l, "layers", 3, v);
    RF_CHECK(l.ok);
    RF_CHECK_UINT_EQ(v[0], 20);
    RF_CHECK_UINT_EQ(v[1], 24);
    RF_CHECK_UINT_EQ(v[2], 4000000000U); /* unsigned: not a negative int32 */
    rf_loader_uint_array(&l, "flags", 3, v);
    RF_CHECK(l.ok);
    RF_CHECK_UINT_EQ(v[0], 1);
    RF_CHECK_UINT_EQ(v[1], 0);
    RF_CHECK_UINT_EQ(v[2], 1);
    rf_loader_uint_array(&l, "wide", 2, v);
    RF_CHECK(l.ok);
    RF_CHECK_UINT_EQ(v[0], 5);
    RF_CHECK_UINT_EQ(v[1], (uint64_t)INT64_MAX);
    RF_CHECK_STR_EQ(error, "");

    /* another count, a key that is no array, a missing key, a negative element */
    rf_loader_uint_array(&l, "layers", 2, v);
    RF_CHECK(!l.ok);
    RF_CHECK_STR_EQ(error, "key toy.layers is not an array of 2");
    l = loader(&g, error, sizeof error);
    rf_loader_uint_array(&l, "layers", 4, v);
    RF_CHECK_STR_EQ(error, "key toy.layers is not an array of 4");
    l = loader(&g, error, sizeof error);
    rf_loader_uint_array(&l, "n", 1, v);
    RF_CHECK_STR_EQ(error, "key toy.n is not an array of 1");
    l = loader(&g, error, sizeof error);
    rf_loader_uint_array(&l, "none", 1, v);
    RF_CHECK_STR_EQ(error, "key toy.none is not an array of 1");
    l = loader(&g, error, sizeof error);
    v[0] = 0;
    rf_loader_uint_array(&l, "signed", 2, v);
    RF_CHECK(!l.ok);
    RF_CHECK_UINT_EQ(v[0], 5); /* the elements before the bad one were written */
    RF_CHECK_STR_EQ(error, "key toy.signed holds something other than unsigned integers");
    rf_gguf_free(&g);
}

RF_TEST(tensors_are_found_by_name_shape_and_type)
{
    struct rf_gguf g;
    toy_file(&g);
    char error[256];
    struct rf_loader l = loader(&g, error, sizeof error);
    const struct rf_gguf_tensor *a = rf_loader_find(&l, "a", 1, (const uint64_t[]){8}, false);
    RF_CHECK(a != nullptr && a->offset == A_AT);
    /* dimensions of 1 past a tensor's own are the same shape */
    RF_CHECK(rf_loader_find(&l, "a", 2, (const uint64_t[]){8, 1}, false) == a);
    RF_CHECK(rf_loader_find(&l, "b", 2, (const uint64_t[]){4, 2}, false) != nullptr);
    RF_CHECK(rf_loader_find(&l, "none", 1, (const uint64_t[]){8}, true) == nullptr);
    /* without the copy there is no device pointer, and no failure */
    RF_CHECK(rf_loader_vector(&l, "a", 8, 1, false) == nullptr);
    RF_CHECK(rf_loader_vector(&l, "b", 4, 2, false) == nullptr);
    RF_CHECK(rf_loader_tensor(&l, "q", RF_Q8_0, 32, 2, false) == nullptr);
    const struct rf_weight q = rf_loader_matrix(&l, "q", 32, 2, 1, only_q8_0);
    RF_CHECK(q.type == RF_Q8_0 && q.k == 32 && q.rows == 2 && q.data == nullptr);
    RF_CHECK(l.ok);
    RF_CHECK_STR_EQ(error, "");

    static const struct {
        const char *name;
        uint32_t ndim;
        uint64_t ne[2];
        const char *message;
    } wrong[] = {
        {"none", 1, {8, 1}, "tensor none is missing"},
        {"a", 1, {9, 1}, "tensor a has an unexpected shape"},
        {"b", 1, {4, 1}, "tensor b has an unexpected shape"}, /* its second dimension is 2 */
        {"b", 2, {4, 3}, "tensor b has an unexpected shape"},
        {"a", 2, {8, 2}, "tensor a has an unexpected shape"},
    };
    for (size_t i = 0; i < sizeof wrong / sizeof wrong[0]; i++) {
        l = loader(&g, error, sizeof error);
        RF_CHECK(rf_loader_find(&l, wrong[i].name, wrong[i].ndim, wrong[i].ne, false) == nullptr);
        RF_CHECK(!l.ok);
        RF_CHECK_STR_EQ(error, wrong[i].message);
    }
    l = loader(&g, error, sizeof error);
    RF_CHECK(rf_loader_vector(&l, "q", 32, 2, false) == nullptr);
    RF_CHECK_STR_EQ(error, "tensor q is q8_0, not f32");
    l = loader(&g, error, sizeof error);
    RF_CHECK(rf_loader_matrix(&l, "q", 32, 2, 1, only_f32).rows == 0);
    RF_CHECK_STR_EQ(error, "tensor q is q8_0, which rifosh does not read there");
    l = loader(&g, error, sizeof error);
    RF_CHECK(rf_loader_matrix(&l, "q", 32, 2, 3, only_q8_0).rows == 0);
    RF_CHECK_STR_EQ(error, "tensor q has an unexpected shape");
    rf_gguf_free(&g);
}

/* The device bytes at `at` are the file's n bytes at data offset `offset`. */
static bool device_holds(const struct rf_gguf *g, const void *at, size_t offset, size_t n)
{
    uint8_t got[DATA];
    return at != nullptr && RF_HIP_CHECK(hipMemcpy(got, at, n, hipMemcpyDeviceToHost)) &&
           memcmp(got, g->data + offset, n) == 0;
}

RF_TEST(the_copy_leaves_host_tensors_out_and_keeps_the_alignment)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    struct rf_gguf g;
    toy_file(&g);
    RF_CHECK_UINT_EQ(rf_loader_data_size(&g), DATA);
    char error[256];

    /* all of it */
    struct rf_loader l = loader(&g, error, sizeof error);
    size_t size = 0;
    RF_REQUIRE(rf_loader_copy(&l, &size));
    RF_CHECK_UINT_EQ(size, DATA);
    RF_CHECK(device_holds(&g, l.device, 0, DATA));
    RF_CHECK(rf_loader_vector(&l, "b", 4, 2, false) ==
             (const float *)(const void *)(l.device + B_AT));
    RF_CHECK(RF_HIP_CHECK(hipFree(l.device)));

    /* without `host` (12 bytes, and the 20 that pad it) and `last` (the file's end) */
    l = loader(&g, error, sizeof error);
    l.host[0] = rf_loader_find(&l, "host", 1, (const uint64_t[]){3}, false);
    l.host[1] = rf_loader_find(&l, "last", 1, (const uint64_t[]){5}, false);
    RF_REQUIRE(l.host[0] != nullptr && l.host[1] != nullptr);
    RF_REQUIRE(rf_loader_copy(&l, &size));
    RF_CHECK_UINT_EQ(size, DATA - 32 - 20);
    const void *a = rf_loader_vector(&l, "a", 8, 1, false);
    const void *b = rf_loader_vector(&l, "b", 4, 2, false);
    const struct rf_weight q = rf_loader_matrix(&l, "q", 32, 2, 1, only_q8_0);
    RF_CHECK(a == l.device);
    RF_CHECK(rf_loader_vector(&l, "host", 3, 1, false) == nullptr); /* not on the device */
    RF_CHECK(rf_loader_vector(&l, "last", 5, 1, false) == nullptr);
    RF_CHECK(b == l.device + B_AT - 32);
    RF_CHECK(q.data == l.device + Q_AT - 32);
    RF_CHECK_UINT_EQ((size_t)((const uint8_t *)b - l.device) % ALIGNMENT, 0);
    RF_CHECK(device_holds(&g, a, A_AT, 32));
    RF_CHECK(device_holds(&g, b, B_AT, 32));
    RF_CHECK(device_holds(&g, q.data, Q_AT, 68));
    RF_CHECK(l.ok);
    RF_CHECK(RF_HIP_CHECK(hipFree(l.device)));

    /* one host tensor, the first of the file's: the rest moves up by it and its padding */
    l = loader(&g, error, sizeof error);
    l.host[1] = rf_loader_find(&l, "a", 1, (const uint64_t[]){8}, false);
    RF_REQUIRE(rf_loader_copy(&l, &size));
    RF_CHECK_UINT_EQ(size, DATA - 32);
    RF_CHECK(device_holds(&g, l.device, HOST_AT, DATA - 32));
    RF_CHECK(rf_loader_vector(&l, "last", 5, 1, false) ==
             (const float *)(const void *)(l.device + LAST_AT - 32));
    RF_CHECK(RF_HIP_CHECK(hipFree(l.device)));
    rf_gguf_free(&g);
}

#include "gguf_writer.h"
#include "rf_gguf.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * The reference file: two keys and two tensors, f32 [3, 2] at 0 (24 bytes) and q8_0 [64] at
 * 32 (68 bytes), so the data section is 100 bytes and the file ends with the last tensor.
 */
static void reference_file(struct writer *w)
{
    header(w, 3, 2, 2);
    kv_str(w, "general.architecture", "test");
    kv_u32(w, "n", 7);
    tensor_info(w, "a", 2, (const uint64_t[]){3, 2}, RF_F32, 0);
    tensor_info(w, "b", 1, (const uint64_t[]){64}, RF_Q8_0, 32);
    data_section(w, 32, 100);
}

/* Parses from an exactly sized heap copy, so ASan sees any read past the end. */
static bool parse_copy(const struct writer *w, size_t size, struct rf_gguf *g, char *error,
                       size_t error_size, uint8_t **copy)
{
    *copy = malloc(size > 0 ? size : 1);
    if (*copy == nullptr) {
        abort();
    }
    if (size > 0) {
        memcpy(*copy, w->bytes, size);
    }
    return rf_gguf_parse(*copy, size, g, error, error_size);
}

/* Expects the file to be refused with a message containing `expected`. */
static void check_refused(const struct writer *w, const char *expected, int line)
{
    struct rf_gguf g;
    char error[256];
    uint8_t *copy = nullptr;
    if (parse_copy(w, w->size, &g, error, sizeof error, &copy)) {
        rf_test_fail(__FILE__, line, "accepted a file that should fail with \"%s\"", expected);
    } else {
        if (strstr(error, expected) == nullptr) {
            rf_test_fail(__FILE__, line, "error \"%s\" does not mention \"%s\"", error, expected);
        }
        if (g.kv != nullptr || g.tensors != nullptr || g.tensor_count != 0) {
            rf_test_fail(__FILE__, line, "a refused parse left the output non-empty");
        }
    }
    rf_gguf_free(&g);
    free(copy);
}

#define CHECK_REFUSED(w, expected) check_refused((w), (expected), __LINE__)

RF_TEST(reference_file_parses_and_places_tensors)
{
    struct writer w;
    reference_file(&w);
    struct rf_gguf g;
    char error[256];
    uint8_t *copy = nullptr;
    const bool ok = parse_copy(&w, w.size, &g, error, sizeof error, &copy);
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
    } else {
        RF_CHECK_UINT_EQ(g.version, 3);
        RF_CHECK_UINT_EQ(g.alignment, 32);
        RF_CHECK_UINT_EQ(g.kv_count, 2);
        RF_CHECK_UINT_EQ(g.tensor_count, 2);
        const size_t data_start = w.size - 100;
        RF_CHECK(g.data == copy + data_start);
        const struct rf_gguf_tensor *a = rf_gguf_find_tensor(&g, "a");
        const struct rf_gguf_tensor *b = rf_gguf_find_tensor(&g, "b");
        RF_CHECK(a != nullptr && b != nullptr && rf_gguf_find_tensor(&g, "c") == nullptr);
        if (a != nullptr && b != nullptr) {
            RF_CHECK_UINT_EQ(a->ndim, 2);
            RF_CHECK_UINT_EQ(a->ne[0], 3);
            RF_CHECK_UINT_EQ(a->ne[1], 2);
            RF_CHECK_UINT_EQ(a->ne[2], 1);
            RF_CHECK_UINT_EQ(a->ne[3], 1);
            RF_CHECK_UINT_EQ(a->size, 24);
            RF_CHECK(a->data == g.data);
            RF_CHECK_UINT_EQ(b->type, RF_Q8_0);
            RF_CHECK_UINT_EQ(b->offset, 32);
            RF_CHECK_UINT_EQ(b->size, 68);
            RF_CHECK(b->data == g.data + 32);
            RF_CHECK_UINT_EQ(b->data[0], 32); /* byte i of the data section is i mod 256 */
        }
        uint64_t n = 0;
        RF_CHECK(rf_gguf_get_uint(&g, "n", &n) && n == 7);
        struct rf_gguf_string arch;
        RF_CHECK(rf_gguf_get_string(&g, "general.architecture", &arch) &&
                 rf_gguf_string_eq(arch, "test"));
        RF_CHECK(!rf_gguf_get_string(&g, "n", &arch));
        RF_CHECK(!rf_gguf_get_uint(&g, "missing", &n));
    }
    rf_gguf_free(&g);
    free(copy);
}

/* Each strict prefix cuts something the file needs, so each must be refused cleanly. */
RF_TEST(every_truncation_is_refused)
{
    struct writer w;
    reference_file(&w);
    for (size_t size = 0; size < w.size; size++) {
        struct rf_gguf g;
        char error[256];
        uint8_t *copy = nullptr;
        if (parse_copy(&w, size, &g, error, sizeof error, &copy)) {
            rf_test_fail(__FILE__, __LINE__, "a prefix of %zu bytes was accepted", size);
        } else if (error[0] == '\0') {
            rf_test_fail(__FILE__, __LINE__, "no message for a prefix of %zu bytes", size);
        }
        rf_gguf_free(&g);
        free(copy);
    }
}

RF_TEST(bad_headers_are_refused)
{
    struct writer w;
    reference_file(&w);
    w.bytes[0] = 'g';
    CHECK_REFUSED(&w, "magic");

    header(&w, 1, 0, 0);
    CHECK_REFUSED(&w, "version 1");
    header(&w, 4, 0, 0);
    CHECK_REFUSED(&w, "version 4");

    header(&w, 3, 0, UINT64_MAX); /* refused before anything is allocated for it */
    CHECK_REFUSED(&w, "cannot fit");
    header(&w, 3, (uint64_t)1 << 40, 0);
    CHECK_REFUSED(&w, "cannot fit");
}

RF_TEST(bad_keys_and_values_are_refused)
{
    struct writer w;
    header(&w, 3, 0, 2);
    kv_u32(&w, "k", 1);
    kv_u32(&w, "k", 2);
    CHECK_REFUSED(&w, "duplicate");

    header(&w, 3, 0, 1);
    kv_u32(&w, "", 1);
    CHECK_REFUSED(&w, "empty");

    header(&w, 3, 0, 1);
    put_str(&w, "k");
    put_u32(&w, 13); /* no such value type */
    put_u32(&w, 0);
    CHECK_REFUSED(&w, "type 13");

    header(&w, 3, 0, 1);
    put_str(&w, "k");
    put_u32(&w, RF_GGUF_BOOL);
    put(&w, "\x02", 1);
    CHECK_REFUSED(&w, "type 7");

    header(&w, 3, 0, 1); /* an array of arrays */
    put_str(&w, "k");
    put_u32(&w, RF_GGUF_ARRAY);
    put_u32(&w, RF_GGUF_ARRAY);
    put_u64(&w, 1);
    put_u32(&w, RF_GGUF_U8);
    put_u64(&w, 0);
    CHECK_REFUSED(&w, "type 9");

    header(&w, 3, 0, 1); /* more elements than the file holds */
    put_str(&w, "k");
    put_u32(&w, RF_GGUF_ARRAY);
    put_u32(&w, RF_GGUF_U32);
    put_u64(&w, UINT64_MAX / 2);
    put_u32(&w, 0);
    CHECK_REFUSED(&w, "type 9");

    header(&w, 3, 0, 1); /* a string longer than the file */
    put_str(&w, "k");
    put_u32(&w, RF_GGUF_STRING);
    put_u64(&w, UINT64_MAX);
    CHECK_REFUSED(&w, "type 8");
}

RF_TEST(bad_alignment_is_refused)
{
    struct writer w;
    header(&w, 3, 0, 1);
    kv_u32(&w, "general.alignment", 48);
    CHECK_REFUSED(&w, "power of two");

    header(&w, 3, 0, 1);
    kv_u32(&w, "general.alignment", 0);
    CHECK_REFUSED(&w, "power of two");

    header(&w, 3, 0, 1);
    put_str(&w, "general.alignment");
    put_u32(&w, RF_GGUF_U64);
    put_u64(&w, 64);
    CHECK_REFUSED(&w, "not a u32");
}

/* One f32 [4] tensor with the given name, type, shape and offset. */
static void one_tensor(struct writer *w, const char *name, uint32_t ndim, const uint64_t *ne,
                       uint32_t type, uint64_t offset, size_t data_size)
{
    header(w, 3, 1, 0);
    tensor_info(w, name, ndim, ne, type, offset);
    data_section(w, 32, data_size);
}

RF_TEST(bad_tensor_infos_are_refused)
{
    struct writer w;
    const uint64_t four[] = {4};
    one_tensor(&w, "t", 0, four, RF_F32, 0, 16);
    CHECK_REFUSED(&w, "0 dimensions");
    one_tensor(&w, "t", 5, (const uint64_t[]){4, 1, 1, 1, 1}, RF_F32, 0, 16);
    CHECK_REFUSED(&w, "5 dimensions");
    one_tensor(&w, "t", 1, four, 4, 0, 16); /* Q4_2, removed from ggml */
    CHECK_REFUSED(&w, "unknown type 4");
    one_tensor(&w, "t", 1, four, 44, 0, 16);
    CHECK_REFUSED(&w, "unknown type 44");
    one_tensor(&w, "t", 1, (const uint64_t[]){48}, RF_Q8_0, 0, 51);
    CHECK_REFUSED(&w, "not whole q8_0 blocks");
    one_tensor(&w, "t", 2, (const uint64_t[]){(uint64_t)1 << 32, (uint64_t)1 << 31}, RF_F32, 0, 0);
    CHECK_REFUSED(&w, "overflows");
    one_tensor(&w, "t", 1, four, RF_F32, 32, 48);
    CHECK_REFUSED(&w, "offset 32, expected 0");
    one_tensor(&w, "t", 1, four, RF_F32, 0, 15);
    CHECK_REFUSED(&w, "past the end");
    one_tensor(&w, "0123456789012345678901234567890123456789012345678901234567890123", 1, four,
               RF_F32, 0, 16);
    CHECK_REFUSED(&w, "the limit is 63");

    header(&w, 3, 2, 0);
    tensor_info(&w, "t", 1, four, RF_F32, 0);
    tensor_info(&w, "t", 1, four, RF_F32, 32);
    data_section(&w, 32, 48);
    CHECK_REFUSED(&w, "duplicate");

    header(&w, 3, 2, 0); /* the second tensor must start at the next multiple of 32 */
    tensor_info(&w, "t", 1, four, RF_F32, 0);
    tensor_info(&w, "u", 1, four, RF_F32, 16);
    data_section(&w, 32, 48);
    CHECK_REFUSED(&w, "offset 16, expected 32");
}

/* The 63-byte limit is inclusive, and a file with no tensors needs no data section. */
RF_TEST(edge_cases_that_are_accepted)
{
    struct writer w;
    struct rf_gguf g;
    char error[256];
    uint8_t *copy = nullptr;
    one_tensor(&w, "012345678901234567890123456789012345678901234567890123456789012", 1,
               (const uint64_t[]){4}, RF_F32, 0, 16);
    RF_CHECK(parse_copy(&w, w.size, &g, error, sizeof error, &copy));
    rf_gguf_free(&g);
    free(copy);

    header(&w, 2, 0, 1); /* version 2, no tensors, file ends after the last value */
    kv_u32(&w, "general.alignment", 64);
    RF_CHECK(parse_copy(&w, w.size, &g, error, sizeof error, &copy));
    RF_CHECK_UINT_EQ(g.alignment, 64);
    RF_CHECK(g.data == copy + w.size);
    rf_gguf_free(&g);
    free(copy);
}

/* small.gguf comes from gguf-py's writer (tools/fixtures/make_gguf_fixtures.py). */
RF_TEST(file_written_by_gguf_py)
{
    struct rf_gguf g;
    char error[512];
    if (!rf_gguf_open(RIFOSH_TEST_DATA_DIR "/small.gguf", &g, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return;
    }
    RF_CHECK_UINT_EQ(g.version, 3);
    RF_CHECK_UINT_EQ(g.kv_count, 15);
    RF_CHECK_UINT_EQ(g.tensor_count, 4);

    uint64_t u = 0;
    RF_CHECK(rf_gguf_get_uint(&g, "t.u8", &u) && u == 200);
    RF_CHECK(rf_gguf_get_uint(&g, "t.u16", &u) && u == 60000);
    RF_CHECK(rf_gguf_get_uint(&g, "t.u32", &u) && u == 4000000000U);
    RF_CHECK(rf_gguf_get_uint(&g, "t.u64", &u) && u == (uint64_t)1 << 40);
    RF_CHECK(!rf_gguf_get_uint(&g, "t.i8", &u)); /* negative */
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(&g, "t.i8");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_I8 && kv->value.i == -5);
    kv = rf_gguf_find_kv(&g, "t.i16");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_I16 && kv->value.i == -30000);
    kv = rf_gguf_find_kv(&g, "t.i32");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_I32 && kv->value.i == -7);
    kv = rf_gguf_find_kv(&g, "t.i64");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_I64 && kv->value.i == -1099511627776); /* -2^40 */
    kv = rf_gguf_find_kv(&g, "t.bool");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_BOOL && kv->value.u == 1);
    double f = 0.0;
    RF_CHECK(rf_gguf_get_float(&g, "t.f32", &f) && f == 1.5);
    RF_CHECK(rf_gguf_get_float(&g, "t.f64", &f) && f == -0.125);
    struct rf_gguf_string s;
    RF_CHECK(rf_gguf_get_string(&g, "general.architecture", &s) && rf_gguf_string_eq(s, "rftest"));
    RF_CHECK(rf_gguf_get_string(&g, "t.string", &s) && rf_gguf_string_eq(s, "h\xc3\xa9llo"));

    kv = rf_gguf_find_kv(&g, "t.strings");
    RF_CHECK(kv != nullptr && kv->type == RF_GGUF_ARRAY && kv->value.array.type == RF_GGUF_STRING &&
             kv->value.array.count == 3);
    /* "a", "", "bcd": three 8-byte lengths and 4 bytes of text. */
    RF_CHECK(kv != nullptr && kv->value.array.size == 28);
    kv = rf_gguf_find_kv(&g, "t.ints");
    RF_CHECK(kv != nullptr && kv->value.array.type == RF_GGUF_I32 && kv->value.array.count == 3 &&
             kv->value.array.size == 12);
    if (kv != nullptr && kv->value.array.size == 12) {
        int32_t ints[3];
        memcpy(ints, kv->value.array.data, sizeof ints);
        RF_CHECK(ints[0] == 1 && ints[1] == -2 && ints[2] == 3);
    }

    const struct rf_gguf_tensor *a = rf_gguf_find_tensor(&g, "a.f32");
    RF_REQUIRE(a != nullptr);
    RF_CHECK(a->type == RF_F32 && a->ndim == 2 && a->ne[0] == 3 && a->ne[1] == 2 && a->size == 24);
    float values[6];
    memcpy(values, a->data, sizeof values);
    for (int i = 0; i < 6; i++) {
        RF_CHECK(values[i] == (float)i - 2.5f);
    }
    const struct rf_gguf_tensor *b = rf_gguf_find_tensor(&g, "b.f16");
    RF_REQUIRE(b != nullptr);
    RF_CHECK(b->type == RF_F16 && b->ne[0] == 4 && b->size == 8 && b->offset == 32);
    /* 1.0, -2.0, 0.5, 65504 as f16 */
    RF_CHECK_MEM_EQ(b->data, "\x00\x3c\x00\xc0\x00\x38\xff\x7b", 8);

    const struct {
        const char *name;
        enum rf_qtype type;
        uint64_t ne0, ne1;
        uint64_t offset;
        unsigned seed;
    } quantized[] = {
        {"c.q8_0", RF_Q8_0, 64, 2, 64, 1},
        {"d.q4_K", RF_Q4_K, 256, 3, 224, 2},
    };
    for (size_t q = 0; q < sizeof quantized / sizeof quantized[0]; q++) {
        const struct rf_gguf_tensor *t = rf_gguf_find_tensor(&g, quantized[q].name);
        RF_REQUIRE(t != nullptr);
        RF_CHECK_UINT_EQ(t->type, quantized[q].type);
        RF_CHECK_UINT_EQ(t->ne[0], quantized[q].ne0);
        RF_CHECK_UINT_EQ(t->ne[1], quantized[q].ne1);
        RF_CHECK_UINT_EQ(t->offset, quantized[q].offset);
        RF_CHECK_UINT_EQ(t->size, rf_qtype_row_bytes(t->type, t->ne[0]) * t->ne[1]);
        unsigned wrong = 0;
        for (size_t i = 0; i < t->size; i++) {
            wrong += t->data[i] != (uint8_t)((quantized[q].seed + 7 * i) % 251);
        }
        RF_CHECK_UINT_EQ(wrong, 0);
    }
    rf_gguf_free(&g);
}

/* The sum of n bytes: reads every page. */
static uint64_t sum_of(const uint8_t *p, size_t n)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += p[i];
    }
    return sum;
}

/* A file of one large tensor: what was read of it is resident, and released it is not, and
 * reads the same again. */
RF_TEST(released_pages_leave_the_process_and_read_the_same)
{
    enum : size_t {
        FLOATS = (size_t)8 << 20,
        BYTES = FLOATS * sizeof(float), /* 32 MiB: far above what the counter is off by */
        MOST = BYTES / 4 * 3
    };
    static const char path[] = "test_gguf_release.tmp";
    struct writer w;
    one_tensor(&w, "big", 1, (const uint64_t[]){FLOATS}, RF_F32, 0, 0);
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "cannot write %s", path);
        return;
    }
    bool written = fwrite(w.bytes, 1, w.size, f) == w.size;
    uint8_t block[4096];
    for (size_t at = 0; at < BYTES && written; at += sizeof block) {
        for (size_t i = 0; i < sizeof block; i++) {
            block[i] = (uint8_t)((at + i) * 2654435761U >> 24);
        }
        written = fwrite(block, 1, sizeof block, f) == sizeof block;
    }
    written = fclose(f) == 0 && written;
    struct rf_gguf g;
    char error[256];
    if (!written || !rf_gguf_open(path, &g, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", written ? error : "cannot write the file");
        (void)remove(path);
        return;
    }
    const size_t before = rf_test_resident_file_bytes();
    const uint64_t sum = sum_of(g.data, BYTES);
    const size_t read = rf_test_resident_file_bytes();
    if (read == 0) {
        printf("  no RssFile in /proc/self/status: only the bytes are checked\n");
    } else {
        RF_CHECK(read >= before + MOST);
    }
    /* bytes the file does not have, from past its end or more than are left: nothing happens */
    const size_t data = (size_t)(g.data - g.file);
    rf_gguf_release(&g, g.file_size + 4096, 4096);
    rf_gguf_release(&g, data, BYTES + 1);
    rf_gguf_release(&g, data + BYTES / 2, BYTES);
    RF_CHECK(read == 0 || rf_test_resident_file_bytes() >= before + MOST);

    rf_gguf_release(&g, data + 1, BYTES - 1); /* not from a page's first byte */
    RF_CHECK(read == 0 || rf_test_resident_file_bytes() <= read - MOST);
    RF_CHECK_UINT_EQ(sum_of(g.data, BYTES), sum);
    rf_gguf_free(&g);
    (void)remove(path);

    /* a parsed image has no mapping to let go of */
    uint8_t *copy = nullptr;
    one_tensor(&w, "small", 1, (const uint64_t[]){4}, RF_F32, 0, 16);
    RF_REQUIRE(parse_copy(&w, w.size, &g, error, sizeof error, &copy));
    rf_gguf_release(&g, 0, w.size);
    RF_CHECK_MEM_EQ(g.file, w.bytes, w.size);
    rf_gguf_free(&g);
    free(copy);
}

RF_TEST(open_reports_a_missing_file)
{
    struct rf_gguf g;
    char error[512];
    RF_CHECK(!rf_gguf_open(RIFOSH_TEST_DATA_DIR "/no-such-file.gguf", &g, error, sizeof error));
    RF_CHECK(strstr(error, "no-such-file.gguf") != nullptr);
    rf_gguf_free(&g);
}

static bool write_test_file(const char *path, const struct writer *w)
{
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    const bool ok = fwrite(w->bytes, 1, w->size, f) == w->size;
    return fclose(f) == 0 && ok;
}

static void fill_pattern(struct writer *w, size_t alignment, size_t data_size, uint8_t seed)
{
    while (w->size % alignment != 0) {
        put(w, "", 1);
    }
    for (size_t i = 0; i < data_size; i++) {
        const uint8_t b = (uint8_t)(seed + i * 13U);
        put(w, &b, 1);
    }
}

RF_TEST(split_gguf_shards_open_as_one_combined_file)
{
    static const char p1[] = "test_split_ok-00001-of-00003.gguf";
    static const char p2[] = "test_split_ok-00002-of-00003.gguf";
    static const char p3[] = "test_split_ok-00003-of-00003.gguf";
    struct writer w1;
    struct writer w2;
    struct writer w3;

    /* Shard 1: 20 bytes at 0, 12 bytes at 32 -> data_size = 44 (unaligned end). */
    header(&w1, 3, 2, 5);
    kv_str(&w1, "general.architecture", "split_test");
    kv_u32(&w1, "split_test.n", 42);
    kv_u32(&w1, "split.no", 0);
    kv_u32(&w1, "split.count", 3);
    kv_u32(&w1, "split.tensors.count", 4);
    tensor_info(&w1, "t0", 1, (const uint64_t[]){5}, RF_F32, 0);
    tensor_info(&w1, "t1", 1, (const uint64_t[]){3}, RF_F32, 32);
    fill_pattern(&w1, 32, 44, 10);

    /* Shard 2: 68 bytes at local 0 -> virtual offset align_up(44, 32) = 64. */
    header(&w2, 3, 1, 2);
    kv_u32(&w2, "split.no", 1);
    kv_u32(&w2, "split.count", 3);
    tensor_info(&w2, "t2", 1, (const uint64_t[]){64}, RF_Q8_0, 0);
    fill_pattern(&w2, 32, 68, 70);

    /* Shard 3: 16 bytes at local 0 -> virtual offset align_up(64 + 68, 32) = 160. */
    header(&w3, 3, 1, 2);
    kv_u32(&w3, "split.no", 2);
    kv_u32(&w3, "split.count", 3);
    tensor_info(&w3, "t3", 1, (const uint64_t[]){4}, RF_F32, 0);
    fill_pattern(&w3, 32, 16, 130);

    RF_REQUIRE(write_test_file(p1, &w1) && write_test_file(p2, &w2) && write_test_file(p3, &w3));

    /* Opening either shard 1 or shard 2 loads all three shards in order. */
    const char *const paths[2] = {p1, p2};
    for (size_t k = 0; k < 2; k++) {
        struct rf_gguf g;
        char error[512] = "";
        RF_REQUIRE(rf_gguf_open(paths[k], &g, error, sizeof error));
        RF_CHECK_UINT_EQ(g.shard_count, 3);
        RF_CHECK_UINT_EQ(g.tensor_count, 4);
        RF_CHECK_UINT_EQ(g.total_data_size, 176);

        uint64_t n = 0;
        struct rf_gguf_string arch = {0};
        RF_CHECK(rf_gguf_get_string(&g, "general.architecture", &arch) &&
                 rf_gguf_string_eq(arch, "split_test"));
        RF_CHECK(rf_gguf_get_uint(&g, "split_test.n", &n) && n == 42);

        const struct rf_gguf_tensor *t0 = rf_gguf_find_tensor(&g, "t0");
        const struct rf_gguf_tensor *t1 = rf_gguf_find_tensor(&g, "t1");
        const struct rf_gguf_tensor *t2 = rf_gguf_find_tensor(&g, "t2");
        const struct rf_gguf_tensor *t3 = rf_gguf_find_tensor(&g, "t3");
        RF_CHECK(t0 != nullptr && t1 != nullptr && t2 != nullptr && t3 != nullptr);
        if (t0 != nullptr && t1 != nullptr && t2 != nullptr && t3 != nullptr) {
            RF_CHECK_UINT_EQ(t0->offset, 0);
            RF_CHECK_UINT_EQ(t1->offset, 32);
            RF_CHECK_UINT_EQ(t2->offset, 64);
            RF_CHECK_UINT_EQ(t3->offset, 160);
            RF_CHECK_UINT_EQ(t0->data[0], 10);
            RF_CHECK_UINT_EQ(t1->data[0], (uint8_t)(10 + 32 * 13U));
            RF_CHECK_UINT_EQ(t2->data[0], 70);
            RF_CHECK_UINT_EQ(t3->data[0], 130);
        }
        rf_gguf_free(&g);
    }

    /* Missing shard 2 is reported by filename. */
    (void)remove(p2);
    struct rf_gguf g;
    char error[512] = "";
    RF_CHECK(!rf_gguf_open(p1, &g, error, sizeof error));
    RF_CHECK(strstr(error, p2) != nullptr);
    rf_gguf_free(&g);

    /* A shard renamed without -NNNNN-of-MMMMM.gguf is refused with a helpful hint. */
    static const char renamed[] = "test_split_renamed.gguf";
    RF_REQUIRE(write_test_file(renamed, &w1));
    RF_CHECK(!rf_gguf_open(renamed, &g, error, sizeof error));
    RF_CHECK(strstr(error, "split GGUF shard") != nullptr);
    rf_gguf_free(&g);

    (void)remove(p1);
    (void)remove(p3);
    (void)remove(renamed);
}

RF_TEST(malformed_split_gguf_sets_are_refused)
{
    struct rf_gguf g;
    char error[512] = "";

    /* Invalid shard numbers in filename. */
    RF_CHECK(!rf_gguf_open("bad-00000-of-00002.gguf", &g, error, sizeof error));
    RF_CHECK(strstr(error, "invalid split GGUF shard") != nullptr);
    RF_CHECK(!rf_gguf_open("bad-00003-of-00002.gguf", &g, error, sizeof error));
    RF_CHECK(strstr(error, "invalid split GGUF shard") != nullptr);
    RF_CHECK(!rf_gguf_open("bad-00001-of-02000.gguf", &g, error, sizeof error));
    RF_CHECK(strstr(error, "invalid split GGUF shard") != nullptr);

    static const char s1[] = "test_split_bad-00001-of-00002.gguf";
    static const char s2[] = "test_split_bad-00002-of-00002.gguf";
    struct writer w1;
    struct writer w2;

    /* Duplicate tensor name across shard 1 and shard 2. */
    header(&w1, 3, 1, 0);
    tensor_info(&w1, "dup", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w1, 32, 16);
    header(&w2, 3, 1, 0);
    tensor_info(&w2, "dup", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w2, 32, 16);
    RF_REQUIRE(write_test_file(s1, &w1) && write_test_file(s2, &w2));
    RF_CHECK(!rf_gguf_open(s1, &g, error, sizeof error));
    RF_CHECK(strstr(error, "duplicate across shards") != nullptr);
    rf_gguf_free(&g);

    /* Mismatched split.tensors.count across the set. */
    header(&w1, 3, 1, 1);
    kv_u32(&w1, "split.tensors.count", 5);
    tensor_info(&w1, "a", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w1, 32, 16);
    header(&w2, 3, 1, 0);
    tensor_info(&w2, "b", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w2, 32, 16);
    RF_REQUIRE(write_test_file(s1, &w1) && write_test_file(s2, &w2));
    RF_CHECK(!rf_gguf_open(s1, &g, error, sizeof error));
    RF_CHECK(strstr(error, "split.tensors.count") != nullptr);
    rf_gguf_free(&g);

    /* Mismatched alignment between shards. */
    header(&w1, 3, 1, 0);
    tensor_info(&w1, "a", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w1, 32, 16);
    header(&w2, 3, 1, 1);
    kv_u32(&w2, "general.alignment", 64);
    tensor_info(&w2, "b", 1, (const uint64_t[]){4}, RF_F32, 0);
    data_section(&w2, 64, 16);
    RF_REQUIRE(write_test_file(s1, &w1) && write_test_file(s2, &w2));
    RF_CHECK(!rf_gguf_open(s1, &g, error, sizeof error));
    RF_CHECK(strstr(error, "alignment") != nullptr);
    rf_gguf_free(&g);

    (void)remove(s1);
    (void)remove(s2);
}

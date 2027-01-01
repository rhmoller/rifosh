#include "rf_kvcache.h"
#include "rf_sha256.h"
#include "rf_test.h"

#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct blob {
    uint32_t pos;
    uint8_t *data;
    size_t len;
};

// cppcheck-suppress constParameterCallback ; an rf_kvcache_save_fn
static bool save_blob(void *ctx, struct rf_kvcache_io *io)
{
    const struct blob *b = ctx;
    return rf_kvcache_write(io, &b->pos, sizeof b->pos) &&
           rf_kvcache_write(io, &b->len, sizeof b->len) &&
           (b->len == 0 || rf_kvcache_write(io, b->data, b->len));
}

static bool load_blob(void *ctx, struct rf_kvcache_io *io, uint32_t *pos_out)
{
    struct blob *b = ctx;
    uint32_t pos = 0;
    size_t len = 0;
    if (!rf_kvcache_read(io, &pos, sizeof pos) || !rf_kvcache_read(io, &len, sizeof len)) {
        return false;
    }
    uint8_t *buf = len > 0 ? malloc(len) : nullptr;
    if (len > 0 && (buf == nullptr || !rf_kvcache_read(io, buf, len))) {
        free(buf);
        return false;
    }
    free(b->data);
    b->data = buf;
    b->len = len;
    b->pos = pos;
    *pos_out = pos;
    return true;
}

static size_t count_rfkv_files(const char *dir)
{
    DIR *d = opendir(dir);
    if (d == nullptr) {
        return 0;
    }
    size_t n = 0;
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        const size_t len = strlen(de->d_name);
        if (len > 5 && de->d_name[0] != '.' && memcmp(de->d_name + len - 5, ".rfkv", 5) == 0) {
            n++;
        }
    }
    (void)closedir(d);
    return n;
}

static void remove_rfkv_dir(const char *dir)
{
    DIR *d = opendir(dir);
    if (d != nullptr) {
        const struct dirent *de = nullptr;
        while ((de = readdir(d)) != nullptr) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) {
                continue;
            }
            char full[512];
            (void)snprintf(full, sizeof full, "%s/%s", dir, de->d_name);
            (void)unlink(full);
        }
        (void)closedir(d);
    }
    (void)rmdir(dir);
}

static bool make_temp_dir(char out[256])
{
    (void)snprintf(out, 256, "/tmp/rifosh-kvcache-test-XXXXXX");
    return mkdtemp(out) != nullptr;
}

RF_TEST(roundtrip_and_longest_prefix)
{
    char dir[256];
    RF_REQUIRE(make_temp_dir(dir));

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "model_a.gguf", nullptr, false, 0, false, fp);

    const int32_t p1[] = {10, 20, 30, 40};
    const int32_t p2[] = {10, 20, 30, 40, 50, 60};
    const int32_t prompt[] = {10, 20, 30, 40, 50, 60, 70};

    uint8_t d1[64];
    uint8_t d2[96];
    memset(d1, 0x11, sizeof d1);
    memset(d2, 0x22, sizeof d2);
    struct blob b1 = {.pos = 4, .data = d1, .len = sizeof d1};
    struct blob b2 = {.pos = 6, .data = d2, .len = sizeof d2};
    uint64_t written = 0;
    RF_REQUIRE(rf_kvcache_save(dir, 0, fp, p1, 4, nullptr, 0, save_blob, &b1, &written));
    RF_CHECK(written > sizeof d1);
    RF_REQUIRE(rf_kvcache_save(dir, 0, fp, p2, 6, nullptr, 0, save_blob, &b2, &written));
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 2u);

    struct blob loaded = {0};
    uint32_t restored = 0;
    RF_REQUIRE(
        rf_kvcache_restore_best(dir, fp, prompt, 7, nullptr, 0, 1, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 6u);
    RF_CHECK_UINT_EQ(loaded.len, sizeof d2);
    RF_CHECK_MEM_EQ(loaded.data, d2, sizeof d2);

    /* Exact prompt length (not strict prefix) must fall back to shorter prefix p1 (4 < 6). */
    restored = 0;
    RF_REQUIRE(
        rf_kvcache_restore_best(dir, fp, p2, 6, nullptr, 0, 1, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 4u);
    RF_CHECK_UINT_EQ(loaded.len, sizeof d1);
    RF_CHECK_MEM_EQ(loaded.data, d1, sizeof d1);

    /* Different fingerprint must not match. */
    uint8_t fp_other[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "model_b.gguf", nullptr, false, 0, false, fp_other);
    restored = 99;
    RF_REQUIRE(rf_kvcache_restore_best(dir, fp_other, prompt, 7, nullptr, 0, 1, load_blob, &loaded,
                                       &restored));
    RF_CHECK_UINT_EQ(restored, 0u);

    free(loaded.data);
    remove_rfkv_dir(dir);
}

RF_TEST(image_span_matching)
{
    char dir[256];
    RF_REQUIRE(make_temp_dir(dir));

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "mm.gguf", nullptr, false, 0, false, fp);

    const int32_t saved_toks[] = {1, -1, -1, 2};
    struct rf_kvcache_span s_saved = {.start = 1, .count = 2};
    memset(s_saved.sha256, 0xAB, RF_SHA256_BYTES);
    uint8_t payload[16] = {7};
    struct blob b = {.pos = 4, .data = payload, .len = sizeof payload};
    RF_REQUIRE(rf_kvcache_save(dir, 0, fp, saved_toks, 4, &s_saved, 1, save_blob, &b, nullptr));

    const int32_t prompt[] = {1, -1, -1, 2, 3};
    struct rf_kvcache_span s_same = s_saved;
    struct rf_kvcache_span s_diff = s_saved;
    s_diff.sha256[0] ^= 0xFF;

    struct blob loaded = {0};
    uint32_t restored = 0;
    RF_REQUIRE(
        rf_kvcache_restore_best(dir, fp, prompt, 5, &s_diff, 1, 0, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 0u);

    RF_REQUIRE(
        rf_kvcache_restore_best(dir, fp, prompt, 5, &s_same, 1, 0, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 4u);

    free(loaded.data);
    remove_rfkv_dir(dir);
}

static bool corrupt_first_rfkv(const char *dir)
{
    DIR *d = opendir(dir);
    if (d == nullptr) {
        return false;
    }
    char target[512] = "";
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (strstr(de->d_name, ".rfkv") != nullptr) {
            (void)snprintf(target, sizeof target, "%s/%s", dir, de->d_name);
            break;
        }
    }
    (void)closedir(d);
    if (target[0] == '\0') {
        return false;
    }
    FILE *f = fopen(target, "r+b");
    if (f == nullptr) {
        return false;
    }
    bool ok = false;
    if (fseek(f, -1, SEEK_END) == 0) {
        const int ch = fgetc(f);
        if (ch != EOF && fseek(f, -1, SEEK_END) == 0) {
            ok = fputc((int)((unsigned)ch ^ 0xFFu), f) != EOF;
        }
    }
    return fclose(f) == 0 && ok;
}

RF_TEST(corrupt_file_is_rejected_and_unlinked)
{
    char dir[256];
    RF_REQUIRE(make_temp_dir(dir));

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "corrupt.gguf", nullptr, false, 0, false, fp);

    const int32_t toks[] = {5, 6, 7};
    const int32_t prompt[] = {5, 6, 7, 8};
    uint8_t payload[128];
    memset(payload, 0x5A, sizeof payload);
    struct blob b = {.pos = 3, .data = payload, .len = sizeof payload};
    RF_REQUIRE(rf_kvcache_save(dir, 0, fp, toks, 3, nullptr, 0, save_blob, &b, nullptr));
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 1u);
    RF_REQUIRE(corrupt_first_rfkv(dir));

    struct blob loaded = {0};
    uint32_t restored = 99;
    RF_CHECK(
        !rf_kvcache_restore_best(dir, fp, prompt, 4, nullptr, 0, 0, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 0u);
    /* Corrupted file must have been removed so subsequent restores cleanly miss. */
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 0u);

    free(loaded.data);
    remove_rfkv_dir(dir);
}

RF_TEST(lru_budget_eviction)
{
    char dir[256];
    RF_REQUIRE(make_temp_dir(dir));

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "lru.gguf", nullptr, false, 0, false, fp);

    uint8_t big[4096];
    memset(big, 0x33, sizeof big);
    struct blob b = {.pos = 2, .data = big, .len = sizeof big};

    const int32_t t1[] = {1, 2};
    const int32_t t2[] = {3, 4};
    const int32_t t3[] = {5, 6};
    /* Budget allows at most 2 files (~8.4 KiB), so saving the 3rd must evict the oldest. */
    const uint64_t budget = 9000;
    RF_REQUIRE(rf_kvcache_save(dir, budget, fp, t1, 2, nullptr, 0, save_blob, &b, nullptr));
    RF_REQUIRE(rf_kvcache_save(dir, budget, fp, t2, 2, nullptr, 0, save_blob, &b, nullptr));
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 2u);
    RF_REQUIRE(rf_kvcache_save(dir, budget, fp, t3, 2, nullptr, 0, save_blob, &b, nullptr));
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 2u);

    remove_rfkv_dir(dir);
}

RF_TEST(nested_cache_dir_is_created)
{
    char root[256];
    RF_REQUIRE(make_temp_dir(root));

    char nested[320];
    (void)snprintf(nested, sizeof nested, "%s/a/b/kv", root);
    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "nested.gguf", nullptr, false, 0, false, fp);

    const int32_t toks[] = {11, 22, 33};
    const int32_t prompt[] = {11, 22, 33, 44};
    uint8_t payload[32];
    memset(payload, 0x77, sizeof payload);
    struct blob b = {.pos = 3, .data = payload, .len = sizeof payload};
    RF_REQUIRE(rf_kvcache_save(nested, 0, fp, toks, 3, nullptr, 0, save_blob, &b, nullptr));
    RF_CHECK_UINT_EQ(count_rfkv_files(nested), 1u);

    struct blob loaded = {0};
    uint32_t restored = 0;
    RF_REQUIRE(rf_kvcache_restore_best(nested, fp, prompt, 4, nullptr, 0, 0, load_blob, &loaded,
                                       &restored));
    RF_CHECK_UINT_EQ(restored, 3u);
    RF_CHECK_MEM_EQ(loaded.data, payload, sizeof payload);
    free(loaded.data);

    remove_rfkv_dir(nested);
    char mid[320];
    (void)snprintf(mid, sizeof mid, "%s/a/b", root);
    (void)rmdir(mid);
    (void)snprintf(mid, sizeof mid, "%s/a", root);
    (void)rmdir(mid);
    (void)rmdir(root);
}

RF_TEST(capture_and_flush_blob_roundtrip)
{
    char dir[256];
    RF_REQUIRE(make_temp_dir(dir));

    uint8_t fp[RF_SHA256_BYTES];
    rf_kvcache_fingerprint("toy", "async.gguf", nullptr, false, 0, false, fp);

    const int32_t toks[] = {5, 10, 15, 20, 25};
    const int32_t prompt[] = {5, 10, 15, 20, 25, 30};
    /* Larger than 1 MiB to exercise dynamic growth of the in-memory capture buffer. */
    const size_t nbytes = (1u << 20) + 12345u;
    uint8_t *payload = malloc(nbytes);
    if (payload == nullptr) {
        RF_CHECK(payload != nullptr);
        remove_rfkv_dir(dir);
        return;
    }
    for (size_t i = 0; i < nbytes; i++) {
        payload[i] = (uint8_t)((i * 31u + 7u) & 0xffu);
    }
    struct blob b = {.pos = 5, .data = payload, .len = nbytes};

    struct rf_kvcache_blob *discarded =
        rf_kvcache_capture(dir, 0, fp, toks, 5, nullptr, 0, save_blob, &b);
    RF_REQUIRE(discarded != nullptr);
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 0u);
    rf_kvcache_blob_free(discarded);

    struct rf_kvcache_blob *captured =
        rf_kvcache_capture(dir, 0, fp, toks, 5, nullptr, 0, save_blob, &b);
    RF_REQUIRE(captured != nullptr);
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 0u);

    uint64_t written = 0;
    RF_REQUIRE(rf_kvcache_flush_blob(captured, &written));
    RF_CHECK(written > nbytes);
    RF_CHECK_UINT_EQ(count_rfkv_files(dir), 1u);

    struct blob loaded = {0};
    uint32_t restored = 0;
    RF_REQUIRE(
        rf_kvcache_restore_best(dir, fp, prompt, 6, nullptr, 0, 1, load_blob, &loaded, &restored));
    RF_CHECK_UINT_EQ(restored, 5u);
    RF_CHECK_UINT_EQ(loaded.len, nbytes);
    RF_CHECK_MEM_EQ(loaded.data, payload, nbytes);

    free(loaded.data);
    free(payload);
    remove_rfkv_dir(dir);
}

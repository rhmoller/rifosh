/*
 * The bandwidth probe's kernels must read every byte exactly once, or the number it reports
 * means nothing. Each case fills a buffer on the GPU and checks the GPU's checksum against
 * one computed on the CPU, over every memory kind and awkward sizes and grids.
 */

#include "membench.h"
#include "rf_gpu.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

/* Fills `words` words in a buffer of the given kind and reads them back with `blocks` blocks. */
static void check_read(enum rf_mem_kind kind, size_t words, unsigned blocks)
{
    const uint64_t seed = 0x1234 + words;
    struct rf_membuf buf;
    RF_REQUIRE(rf_membuf_alloc(&buf, kind, words * sizeof(uint64_t)));

    uint64_t checksum = 0;
    float ms = 0.0f;
    if (RF_CHECK(rf_membench_fill(&buf, seed)) &&
        RF_CHECK(rf_membench_read(&buf, blocks, &checksum, &ms))) {
        RF_CHECK_UINT_EQ(checksum, rf_membench_reference_checksum(words, seed));
        RF_CHECK(ms > 0.0f);
    }
    rf_membuf_free(&buf);
}

RF_TEST(reference_checksum_matches_known_values)
{
    /* splitmix64 test vector: the first output for state 0. */
    RF_CHECK_UINT_EQ(rf_splitmix64(0), 0xe220a8397b1dcdafULL);
    RF_CHECK_UINT_EQ(rf_membench_reference_checksum(0, 99), 0);
    RF_CHECK_UINT_EQ(rf_membench_reference_checksum(2, 7), rf_splitmix64(7) + rf_splitmix64(8));
}

RF_TEST(reads_every_word_on_device_memory)
{
    require_gpu();
    /* One word, an odd count (the scalar tail), and sizes that end mid-unroll and mid-grid. */
    static const size_t sizes[] = {1, 2, 3, 1023, 4097, (size_t)1 << 20, ((size_t)8 << 20) + 5};
    static const unsigned grids[] = {1, 7, 640};
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        for (size_t g = 0; g < sizeof grids / sizeof grids[0]; g++) {
            check_read(RF_MEM_DEVICE, sizes[s], grids[g]);
        }
    }
}

RF_TEST(reads_every_word_on_every_memory_kind)
{
    require_gpu();
    for (unsigned k = 0; k < RF_MEM_KIND_COUNT; k++) {
        check_read((enum rf_mem_kind)k, ((size_t)4 << 20) + 3, 160);
    }
}

RF_TEST(rejects_bad_arguments)
{
    struct rf_membuf buf;
    RF_CHECK(!rf_membuf_alloc(&buf, RF_MEM_DEVICE, 0));
    RF_CHECK(!rf_membuf_alloc(&buf, RF_MEM_DEVICE, 12));
    RF_CHECK_UINT_EQ(buf.bytes, 0);
    rf_membuf_free(&buf); /* freeing a failed allocation is allowed */

    require_gpu();
    RF_REQUIRE(rf_membuf_alloc(&buf, RF_MEM_DEVICE, 4096));
    uint64_t checksum = 1;
    float ms = 0.0f;
    RF_CHECK(!rf_membench_read(&buf, 0, &checksum, &ms));
    RF_CHECK_UINT_EQ(checksum, 1);
    rf_membuf_free(&buf);
}

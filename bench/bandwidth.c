/*
 * GPU memory read bandwidth on this machine: the ceiling for single-stream decode, which reads
 * every active weight once per token.
 *
 *   bench_bandwidth [--size-mib N] [--iterations N] [--kind NAME] [--json] [--verbose]
 *
 * For each kind of memory it fills a buffer, then reads it with a range of grid sizes and
 * reports the best. Every read is checked against a checksum computed on the CPU, so a kernel
 * that skips data cannot report a bandwidth. --json prints one result per line for
 * tools/bench.sh; the table goes to stderr either way. --verbose also prints every grid size.
 */

#include "membench.h"
#include "rf_gpu.h"

#include <hip/hip_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct options {
    size_t bytes;
    unsigned iterations;
    const char *kind;
    bool json;
    bool verbose;
};

struct result {
    double best_gbps;
    double median_gbps;
    unsigned blocks;
};

static bool parse_unsigned(const char *text, unsigned long *out)
{
    char *end = nullptr;
    unsigned long value = strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value == 0) {
        return false;
    }
    *out = value;
    return true;
}

static bool parse_options(int argc, char **argv, struct options *options)
{
    *options = (struct options){.bytes = (size_t)4096 << 20, .iterations = 10};
    for (int i = 1; i < argc; i++) {
        unsigned long value = 0;
        bool has_value = i + 1 < argc;
        if (strcmp(argv[i], "--json") == 0) {
            options->json = true;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            options->verbose = true;
        } else if (strcmp(argv[i], "--size-mib") == 0 && has_value &&
                   parse_unsigned(argv[i + 1], &value)) {
            options->bytes = (size_t)value << 20;
            i++;
        } else if (strcmp(argv[i], "--iterations") == 0 && has_value &&
                   parse_unsigned(argv[i + 1], &value) && value <= 1000) {
            options->iterations = (unsigned)value;
            i++;
        } else if (strcmp(argv[i], "--kind") == 0 && has_value) {
            options->kind = argv[i + 1];
            i++;
        } else {
            return false;
        }
    }
    return true;
}

static int compare_floats(const void *a, const void *b)
{
    float x = *(const float *)a;
    float y = *(const float *)b;
    return (x > y) - (x < y);
}

static double gbps(size_t bytes, float milliseconds)
{
    return (double)bytes / ((double)milliseconds * 1e-3) / 1e9;
}

/* Reads the buffer `iterations` times per grid size and keeps the fastest grid. */
static bool measure(const struct rf_membuf *buf, uint64_t expected, unsigned compute_units,
                    unsigned iterations, bool verbose, struct result *out)
{
    /* Eighths of a block per compute unit, so the sweep also covers grids that leave some
     * units idle. */
    static const unsigned eighths_per_cu[] = {2, 4, 6, 8, 12, 16, 32, 64, 128, 256};
    float times[1000];
    *out = (struct result){0};

    for (size_t b = 0; b < sizeof eighths_per_cu / sizeof eighths_per_cu[0]; b++) {
        unsigned blocks = (compute_units * eighths_per_cu[b] + 7) / 8;
        uint64_t checksum = 0;
        float ms = 0.0f;
        if (!rf_membench_read(buf, blocks, &checksum, &ms)) { /* warm-up */
            return false;
        }
        for (unsigned it = 0; it < iterations; it++) {
            if (!rf_membench_read(buf, blocks, &checksum, &ms)) {
                return false;
            }
            if (checksum != expected) {
                fprintf(stderr, "%s, %u blocks: checksum %016llx, expected %016llx\n",
                        rf_mem_kind_name(buf->kind), blocks, (unsigned long long)checksum,
                        (unsigned long long)expected);
                return false;
            }
            times[it] = ms;
        }
        qsort(times, iterations, sizeof times[0], compare_floats);
        double best = gbps(buf->bytes, times[0]);
        if (verbose) {
            fprintf(stderr, "  %-16s %10.1f %12.1f %8u\n", rf_mem_kind_name(buf->kind), best,
                    gbps(buf->bytes, times[iterations / 2]), blocks);
        }
        if (best > out->best_gbps) {
            *out = (struct result){
                .best_gbps = best,
                .median_gbps = gbps(buf->bytes, times[iterations / 2]),
                .blocks = blocks,
            };
        }
    }
    return true;
}

static void print_device(void)
{
    hipDeviceProp_t props;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (RF_HIP_CHECK(hipGetDeviceProperties(&props, 0)) &&
        RF_HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes))) {
        fprintf(stderr, "%s (%s), %d compute units, %.1f of %.1f GiB free\n", props.name,
                props.gcnArchName, props.multiProcessorCount,
                (double)free_bytes / (double)(1ULL << 30),
                (double)total_bytes / (double)(1ULL << 30));
    }
}

int main(int argc, char **argv)
{
    struct options options;
    if (!parse_options(argc, argv, &options)) {
        fputs("usage: bench_bandwidth [--size-mib N] [--iterations N (<= 1000)] [--kind NAME] "
              "[--json] [--verbose]\n",
              stderr);
        return EXIT_FAILURE;
    }
    if (!rf_gpu_available()) {
        return RF_EXIT_SKIP;
    }

    int compute_units = 0;
    if (!RF_HIP_CHECK(
            hipDeviceGetAttribute(&compute_units, hipDeviceAttributeMultiprocessorCount, 0)) ||
        compute_units <= 0) {
        return EXIT_FAILURE;
    }
    print_device();
    fprintf(stderr, "buffer %zu MiB, best of %u reads per grid size\n\n", options.bytes >> 20,
            options.iterations);
    fprintf(stderr, "%-18s %10s %12s %8s\n", "memory", "best GB/s", "median GB/s", "blocks");

    bool ok = true;
    bool matched = false;
    for (unsigned k = 0; k < RF_MEM_KIND_COUNT; k++) {
        enum rf_mem_kind kind = (enum rf_mem_kind)k;
        if (options.kind != nullptr && strcmp(options.kind, rf_mem_kind_name(kind)) != 0) {
            continue;
        }
        matched = true;

        struct rf_membuf buf;
        if (!rf_membuf_alloc(&buf, kind, options.bytes)) {
            fprintf(stderr, "%-18s allocation failed\n", rf_mem_kind_name(kind));
            ok = false;
            continue;
        }
        uint64_t seed = 0x5eed0000ULL + k;
        uint64_t expected = rf_membench_reference_checksum(options.bytes / sizeof(uint64_t), seed);
        struct result result;
        if (rf_membench_fill(&buf, seed) && measure(&buf, expected, (unsigned)compute_units,
                                                    options.iterations, options.verbose, &result)) {
            fprintf(stderr, "%-18s %10.1f %12.1f %8u\n", rf_mem_kind_name(kind), result.best_gbps,
                    result.median_gbps, result.blocks);
            if (options.json) {
                printf("{\"name\": \"read.%s\", \"value\": %.2f, \"unit\": \"GB/s\", "
                       "\"better\": \"higher\"}\n",
                       rf_mem_kind_name(kind), result.best_gbps);
            }
        } else {
            ok = false;
        }
        rf_membuf_free(&buf);
    }

    if (!matched) {
        fprintf(stderr, "no memory kind named '%s'\n", options.kind);
        return EXIT_FAILURE;
    }
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

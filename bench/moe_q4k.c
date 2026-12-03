/*
 * Decode-shaped benchmark of rf_moe_matvec_q4k: the gate+up projection of every layer visit
 * of a token, on weights the size of the stock model's.
 *
 *   bench_moe_q4k [--tokens N] [--json]
 *
 * Allocates the 24 physical layers' ffn_gate_up_exps (128 experts x 2304 x 2304 Q4_K each,
 * 9.2 GB in all), then per token launches the kernel once per layer visit (48: prelude, the
 * core three times, coda) with 8 distinct random experts, as the router would. That reads
 * 1094 MiB of weights per token, the figure in LEARNINGS.md section 3. Reports the effective
 * read bandwidth and the time per token; the ceiling is the ~240 GB/s of bench_bandwidth.
 *
 * Weight values are random bytes: the kernel's speed does not depend on them, and its
 * correctness is tested in tests/gpu/test_moe_q4k.c.
 */

#include "membench_kernels.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_q4k.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = 2304,
    LAYERS = 24,
    EXPERTS = 128,
    EXPERTS_USED = 8,
    VISITS = 48,
    MAX_TOKENS = 1000,
};

static const size_t row_bytes = (size_t)HIDDEN / RF_Q4K_BLOCK_WEIGHTS * RF_Q4K_BLOCK_BYTES;
static const size_t expert_stride = (size_t)HIDDEN * row_bytes;

/* Physical layer of each visit (LEARNINGS.md 2.2). */
static int visit_layer(int visit)
{
    if (visit < 6) {
        return visit;
    }
    if (visit < 42) {
        return 6 + (visit - 6) % 12;
    }
    return visit - 24;
}

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* 8 distinct experts out of 128 for every visit of every token. */
static void choose_experts(int32_t *ids, unsigned tokens)
{
    uint64_t state = 0x1d5;
    for (size_t v = 0; v < (size_t)tokens * VISITS; v++) {
        uint64_t used[EXPERTS / 64] = {0};
        for (size_t k = 0; k < EXPERTS_USED;) {
            const uint64_t e = splitmix64(&state) % EXPERTS;
            const uint64_t bit = (uint64_t)1 << (e % 64);
            if ((used[e / 64] & bit) == 0) {
                used[e / 64] |= bit;
                ids[v * EXPERTS_USED + k++] = (int32_t)e;
            }
        }
    }
}

struct buffers {
    uint8_t *layers[LAYERS];
    float *x;
    float *y;
    int32_t *ids;
    hipEvent_t start;
    hipEvent_t stop;
};

static bool setup(struct buffers *b, unsigned tokens)
{
    const size_t layer_bytes = EXPERTS * expert_stride;
    for (int l = 0; l < LAYERS; l++) {
        if (!RF_HIP_CHECK(hipMalloc((void **)&b->layers[l], layer_bytes)) ||
            !RF_HIP_CHECK(rf_membench_launch_fill((uint64_t *)(void *)b->layers[l],
                                                  layer_bytes / sizeof(uint64_t), (uint64_t)l << 40,
                                                  nullptr))) {
            return false;
        }
    }

    float x[HIDDEN];
    for (size_t i = 0; i < HIDDEN; i++) {
        x[i] = (float)((int)(i % 17) - 8) / 8.0f;
    }
    const size_t id_count = (size_t)tokens * VISITS * EXPERTS_USED;
    int32_t *ids = malloc(id_count * sizeof *ids);
    if (ids == nullptr) {
        return false;
    }
    choose_experts(ids, tokens);
    const bool ok =
        RF_HIP_CHECK(hipMalloc((void **)&b->x, sizeof x)) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->y, (size_t)EXPERTS_USED * HIDDEN * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->ids, id_count * sizeof *ids)) &&
        RF_HIP_CHECK(hipMemcpy(b->x, x, sizeof x, hipMemcpyHostToDevice)) &&
        RF_HIP_CHECK(hipMemcpy(b->ids, ids, id_count * sizeof *ids, hipMemcpyHostToDevice)) &&
        RF_HIP_CHECK(hipEventCreate(&b->start)) && RF_HIP_CHECK(hipEventCreate(&b->stop)) &&
        RF_HIP_CHECK(hipDeviceSynchronize());
    free(ids);
    return ok;
}

static void teardown(struct buffers *b)
{
    if (b->stop != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(b->stop));
    }
    if (b->start != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(b->start));
    }
    (void)RF_HIP_CHECK(hipFree(b->ids));
    (void)RF_HIP_CHECK(hipFree(b->y));
    (void)RF_HIP_CHECK(hipFree(b->x));
    for (int l = 0; l < LAYERS; l++) {
        (void)RF_HIP_CHECK(hipFree(b->layers[l]));
    }
}

/* Runs tokens [first, first + count) and returns the elapsed milliseconds. */
static bool run_tokens(const struct buffers *b, unsigned first, unsigned count, float *ms)
{
    if (!RF_HIP_CHECK(hipEventRecord(b->start, nullptr))) {
        return false;
    }
    for (unsigned t = first; t < first + count; t++) {
        for (int v = 0; v < VISITS; v++) {
            const int32_t *ids = b->ids + ((size_t)t * VISITS + (size_t)v) * EXPERTS_USED;
            if (!RF_HIP_CHECK(rf_moe_matvec_q4k(b->layers[visit_layer(v)], expert_stride, HIDDEN,
                                                HIDDEN, ids, EXPERTS_USED, b->x, 0, b->y,
                                                nullptr))) {
                return false;
            }
        }
    }
    return RF_HIP_CHECK(hipEventRecord(b->stop, nullptr)) &&
           RF_HIP_CHECK(hipEventSynchronize(b->stop)) &&
           RF_HIP_CHECK(hipEventElapsedTime(ms, b->start, b->stop));
}

int main(int argc, char **argv)
{
    unsigned tokens = 50;
    bool json = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            json = true;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            char *end = nullptr;
            unsigned long n = strtoul(argv[++i], &end, 10);
            if (*end != '\0' || n == 0 || n > MAX_TOKENS) {
                fputs("--tokens must be 1..1000\n", stderr);
                return EXIT_FAILURE;
            }
            tokens = (unsigned)n;
        } else {
            fputs("usage: bench_moe_q4k [--tokens N] [--json]\n", stderr);
            return EXIT_FAILURE;
        }
    }
    if (!rf_gpu_available()) {
        return RF_EXIT_SKIP;
    }

    const unsigned warmup = 3;
    struct buffers b = {0};
    float ms = 0.0f;
    bool ok = setup(&b, warmup + tokens) && run_tokens(&b, 0, warmup, &ms) &&
              run_tokens(&b, warmup, tokens, &ms);
    teardown(&b);
    if (!ok) {
        return EXIT_FAILURE;
    }

    const double bytes_per_token = (double)VISITS * (double)EXPERTS_USED * (double)expert_stride;
    // NOLINTNEXTLINE(clang-analyzer-optin.taint.TaintedDiv): --tokens 0 is rejected above
    const double us_per_token = (double)ms * 1e3 / tokens;
    const double gbps = bytes_per_token / (us_per_token * 1e-6) / 1e9;
    fprintf(stderr, "gate+up Q4_K, %u tokens: %.1f MiB per token, %.1f us per token, %.1f GB/s\n",
            tokens, bytes_per_token / (1 << 20), us_per_token, gbps);
    if (json) {
        printf("{\"name\": \"moe_q4k.gate_up.gbps\", \"value\": %.2f, \"unit\": \"GB/s\", "
               "\"better\": \"higher\"}\n",
               gbps);
        printf("{\"name\": \"moe_q4k.gate_up.us_per_token\", \"value\": %.1f, \"unit\": \"us\", "
               "\"better\": \"lower\"}\n",
               us_per_token);
    }
    return EXIT_SUCCESS;
}

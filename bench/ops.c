/*
 * Decode-shaped benchmark of the small layer-visit kernels (rf_ops.h) that move little data,
 * where latency, not bandwidth, sets the time.
 *
 *   bench_ops [--tokens N] [--json]
 *
 * mix: the 120 depth mixes of one decode token, in the shapes the forward pass uses (counted
 * on the golden prompt, 2026-12-04): 2-5 states of 2304 floats, 1, 3 or 4 query columns.
 * Each token's calls go back to back on one stream, as in the forward pass, so the time
 * includes launch gaps.
 */

#include "rf_gpu.h"
#include "rf_ops.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = 2304,
    MAX_COLUMNS = 4
};

struct mix_shape {
    uint32_t states;
    uint32_t columns;
    uint32_t calls; /* per token */
};

/* One decode token of the stock model. */
static const struct mix_shape mix_shapes[] = {
    {2, 1, 13}, {2, 3, 1}, {2, 4, 24}, {3, 1, 33}, {3, 3, 3},
    {4, 1, 31}, {4, 3, 3}, {5, 1, 11}, {5, 3, 1},
};

static bool parse_args(int argc, char **argv, unsigned *tokens, bool *json)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            *json = true;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            const long v = strtol(argv[++i], nullptr, 10);
            if (v < 1 || v > 100000) {
                return false;
            }
            *tokens = (unsigned)v;
        } else {
            return false;
        }
    }
    return true;
}

/* All of one token's mixes. */
static bool mix_token(const struct rf_mix_states *all, const float *query, float *out)
{
    for (size_t s = 0; s < sizeof mix_shapes / sizeof mix_shapes[0]; s++) {
        struct rf_mix_states st = *all;
        st.count = mix_shapes[s].states;
        for (uint32_t c = 0; c < mix_shapes[s].calls; c++) {
            if (!RF_HIP_CHECK(rf_mix(st, query, mix_shapes[s].columns, HIDDEN, 1e-6f, 0.020833334f,
                                     out, nullptr))) {
                return false;
            }
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    unsigned tokens = 200;
    bool json = false;
    if (!parse_args(argc, argv, &tokens, &json)) {
        (void)fputs("usage: bench_ops [--tokens N] [--json]\n", stderr);
        return 2;
    }
    if (!rf_gpu_available()) {
        (void)fputs("bench_ops: no GPU\n", stderr);
        return 77;
    }

    /* states, query columns and output in one allocation, filled with small values */
    const size_t floats = (size_t)(RF_MIX_MAX_STATES + 2 * MAX_COLUMNS) * HIDDEN;
    float *host = malloc(floats * sizeof *host);
    float *device = nullptr;
    if (host == nullptr || !RF_HIP_CHECK(hipMalloc((void **)&device, floats * sizeof *device))) {
        free(host);
        return 1;
    }
    for (size_t i = 0; i < floats; i++) {
        host[i] = (float)((i * 2654435761U) % 1000) * 1e-3f - 0.5f;
    }
    struct rf_mix_states all = {.count = RF_MIX_MAX_STATES};
    for (size_t s = 0; s < RF_MIX_MAX_STATES; s++) {
        all.state[s] = device + s * HIDDEN;
    }
    const float *query = device + (size_t)RF_MIX_MAX_STATES * HIDDEN;
    float *out = device + (size_t)(RF_MIX_MAX_STATES + MAX_COLUMNS) * HIDDEN;

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    float ms = 0.0f;
    bool ok = RF_HIP_CHECK(hipMemcpy(device, host, floats * sizeof *host, hipMemcpyHostToDevice)) &&
              RF_HIP_CHECK(hipEventCreate(&start)) && RF_HIP_CHECK(hipEventCreate(&stop));
    for (unsigned t = 0; t < 10 && ok; t++) { /* warm up */
        ok = mix_token(&all, query, out);
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(start, nullptr));
    for (unsigned t = 0; t < tokens && ok; t++) {
        ok = mix_token(&all, query, out);
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(stop, nullptr)) &&
         RF_HIP_CHECK(hipEventSynchronize(stop)) &&
         RF_HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    if (start != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(start));
    }
    if (stop != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(stop));
    }
    (void)RF_HIP_CHECK(hipFree(device));
    free(host);
    if (!ok) {
        return 1;
    }

    unsigned calls = 0;
    for (size_t s = 0; s < sizeof mix_shapes / sizeof mix_shapes[0]; s++) {
        calls += mix_shapes[s].calls;
    }
    const double us_per_token = 1e3 * (double)ms / (double)tokens;
    if (json) {
        printf("{\"name\": \"ops.mix.us_per_token\", \"value\": %.1f, \"unit\": \"us\", "
               "\"better\": \"lower\"}\n",
               us_per_token);
    } else {
        printf("mix: %u calls per token, %.1f us per token, %.2f us per call (gaps included)\n",
               calls, us_per_token, us_per_token / (double)calls);
    }
    return 0;
}

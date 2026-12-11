/*
 * Decode-shaped benchmark of the small layer-visit kernels (rf_ops.h) that move little data,
 * where latency, not bandwidth, sets the time.
 *
 *   bench_ops [--tokens N] [--json]
 *
 * Each part replays the calls of one decode token, in the shapes the forward pass uses
 * (counted on the golden prompt, 2026-12-04). A token's calls go back to back on one stream,
 * as in the forward pass, so the time includes launch gaps.
 *
 *   mix       120 depth mixes: 2-5 states of 2304 floats, 1, 3 or 4 query columns
 *   rms_norm  394 norms: 192 of one 2304 row without a weight (the loop controllers before
 *             they were fused), 154 with one, and 48 of 8 rows of 128 (the per-head V norm)
 *   control   the 96 loop controllers, each with its own 2.36 MB of F32 weights (226 MB a
 *             token, the size the model reads), in two launches each
 *   control_fused  the same with counters and the norm after them, one launch each
 *   control_decode  what decoding runs: q, k and v in one launch on BF16 weights, then ffn
 *             alone on F32, both fused (141 MB a token)
 */

#include "rf_gpu.h"
#include "rf_inkling_ops.h"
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

/* Device buffers: states, query columns, an output and a weight, filled with small values. */
struct buffers {
    struct rf_inkling_mix_states states; /* all RF_INKLING_MIX_MAX_STATES */
    const float *query;
    const float *weight;
    float *out;
    hipStream_t stream; /* null: the default stream */
    float *controllers; /* CONTROLLERS sets of down, gain, forget: ~226 MB, more than any cache */
    float *low;
    uint32_t *counters; /* RF_INKLING_CONTROL_COUNTERS zeros */
    float *normed;
};

/* The 96 loop controllers of a token (4 per core visit on passes 1 and 2), each with its own
 * weights as in the model. */
enum {
    CONTROLLERS = 96,
    SET = 3, /* q, k and v share a launch */
    RANK = 64,
    CONTROLLER_FLOATS = 2 * HIDDEN * RANK + 2 * HIDDEN * RANK
};

struct mix_shape {
    uint32_t states;
    uint32_t columns;
    uint32_t calls; /* per token */
};

static const struct mix_shape mix_shapes[] = {
    {2, 1, 13}, {2, 3, 1}, {2, 4, 24}, {3, 1, 33}, {3, 3, 3},
    {4, 1, 31}, {4, 3, 3}, {5, 1, 11}, {5, 3, 1},
};

struct norm_shape {
    uint32_t rows;
    uint32_t n;
    bool weighted;
    uint32_t calls; /* per token */
};

static const struct norm_shape norm_shapes[] = {
    {1, HIDDEN, false, 192},
    {1, HIDDEN, true, 154},
    {8, 128, false, 48},
};

/* One token's mixes; returns the number of calls, 0 on failure. */
static unsigned mix_token(const struct buffers *b)
{
    unsigned calls = 0;
    for (size_t s = 0; s < sizeof mix_shapes / sizeof mix_shapes[0]; s++) {
        struct rf_inkling_mix_states st = b->states;
        st.count = mix_shapes[s].states;
        for (uint32_t c = 0; c < mix_shapes[s].calls; c++, calls++) {
            if (!RF_HIP_CHECK(rf_inkling_mix(st, b->query, mix_shapes[s].columns, HIDDEN, 1e-6f,
                                             0.020833334f, b->out, b->stream))) {
                return 0;
            }
        }
    }
    return calls;
}

/* One token's norms, out of place as most of the forward pass's are. */
static unsigned norm_token(const struct buffers *b)
{
    unsigned calls = 0;
    for (size_t s = 0; s < sizeof norm_shapes / sizeof norm_shapes[0]; s++) {
        const struct norm_shape *n = &norm_shapes[s];
        for (uint32_t c = 0; c < n->calls; c++, calls++) {
            if (!RF_HIP_CHECK(rf_rms_norm(b->states.state[0], n->weighted ? b->weight : nullptr,
                                          n->rows, n->n, 1e-6f, b->out, b->stream))) {
                return 0;
            }
        }
    }
    return calls;
}

/* Controller c's arguments: in two launches, or fused (counters and the norm after it) on F32
 * or BF16 weights, the BF16 being the first half of its F32. */
static struct rf_inkling_loop_controller_args controller(const struct buffers *b, unsigned c,
                                                         bool fused, bool bf16, unsigned slot)
{
    const size_t weight = bf16 ? sizeof(uint16_t) : sizeof(float);
    const uint8_t *w =
        (const uint8_t *)b->controllers + (size_t)c * CONTROLLER_FLOATS * sizeof(float);
    return (struct rf_inkling_loop_controller_args){
        .cur = b->states.state[0],
        .message = b->states.state[1],
        .down = w,
        .gain = w + (size_t)2 * HIDDEN * RANK * weight,
        .forget = w + (size_t)3 * HIDDEN * RANK * weight,
        .bf16 = bf16,
        .n = HIDDEN,
        .rank = RANK,
        .eps = 1e-6f,
        .low = b->low + (size_t)slot * RANK,
        .out = b->out + (size_t)slot * HIDDEN,
        .tokens = 1,
        .counters = fused ? b->counters + (size_t)slot * RF_INKLING_CONTROL_COUNTERS : nullptr,
        .norm_weight = fused ? b->weight : nullptr,
        .norm_eps = 1e-6f,
        .normed = fused ? b->normed + (size_t)slot * HIDDEN : nullptr,
    };
}

static unsigned controllers(const struct buffers *b, bool fused)
{
    for (unsigned c = 0; c < CONTROLLERS; c++) {
        const struct rf_inkling_loop_controller_args args = controller(b, c, fused, false, 0);
        if (!RF_HIP_CHECK(rf_inkling_loop_controller(&args, b->stream))) {
            return 0;
        }
    }
    return CONTROLLERS;
}

/* As a decoded token runs them: at each core visit q, k and v in one launch on BF16 weights,
 * then ffn alone on F32. */
static unsigned controller_sets(const struct buffers *b)
{
    for (unsigned c = 0; c + 4 <= CONTROLLERS; c += 4) {
        const struct rf_inkling_loop_controller_args set[3] = {controller(b, c, true, true, 0),
                                                               controller(b, c + 1, true, true, 1),
                                                               controller(b, c + 2, true, true, 2)};
        const struct rf_inkling_loop_controller_args one = controller(b, c + 3, true, false, 0);
        if (!RF_HIP_CHECK(rf_inkling_loop_controllers(set, 3, b->stream)) ||
            !RF_HIP_CHECK(rf_inkling_loop_controller(&one, b->stream))) {
            return 0;
        }
    }
    return CONTROLLERS / 2;
}

static unsigned controller_token(const struct buffers *b)
{
    return controllers(b, false);
}

static unsigned fused_controller_token(const struct buffers *b)
{
    return controllers(b, true);
}

static unsigned decode_controller_token(const struct buffers *b)
{
    return controller_sets(b);
}

/* Times `tokens` tokens of one part and prints the result. */
static bool time_part(const char *name, unsigned (*token)(const struct buffers *),
                      const struct buffers *b, unsigned tokens, bool json)
{
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    float ms = 0.0f;
    unsigned calls = 0;
    bool ok = RF_HIP_CHECK(hipEventCreate(&start)) && RF_HIP_CHECK(hipEventCreate(&stop));
    for (unsigned t = 0; t < 10 && ok; t++) { /* warm up */
        ok = token(b) > 0;
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(start, nullptr));
    for (unsigned t = 0; t < tokens && ok; t++) {
        calls = token(b);
        ok = calls > 0;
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
    if (!ok) {
        return false;
    }
    const double us_per_token = 1e3 * (double)ms / (double)tokens;
    if (json) {
        printf("{\"name\": \"ops.%s.us_per_token\", \"value\": %.1f, \"unit\": \"us\", "
               "\"better\": \"lower\"}\n",
               name, us_per_token);
    } else {
        printf("%-13s %u calls per token, %7.1f us per token, %.2f us per call (gaps included)\n",
               name, calls, us_per_token, us_per_token / (double)calls);
    }
    return true;
}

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

    /* states, query columns, output columns and a weight row in one allocation */
    const size_t floats = (size_t)(RF_INKLING_MIX_MAX_STATES + 2 * MAX_COLUMNS + 1) * HIDDEN;
    float *host = malloc(floats * sizeof *host);
    float *device = nullptr;
    if (host == nullptr || !RF_HIP_CHECK(hipMalloc((void **)&device, floats * sizeof *device))) {
        free(host);
        return 1;
    }
    for (size_t i = 0; i < floats; i++) {
        host[i] = (float)((i * 2654435761U) % 1000) * 1e-3f - 0.5f;
    }
    struct buffers b = {.states = {.count = RF_INKLING_MIX_MAX_STATES}};
    for (size_t s = 0; s < RF_INKLING_MIX_MAX_STATES; s++) {
        b.states.state[s] = device + s * HIDDEN;
    }
    b.query = device + (size_t)RF_INKLING_MIX_MAX_STATES * HIDDEN;
    b.out = device + (size_t)(RF_INKLING_MIX_MAX_STATES + MAX_COLUMNS) * HIDDEN;
    b.weight = device + (size_t)(RF_INKLING_MIX_MAX_STATES + 2 * MAX_COLUMNS) * HIDDEN;

    const size_t controller_bytes = (size_t)CONTROLLERS * CONTROLLER_FLOATS * sizeof(float);
    void *weights = nullptr;
    void *low = nullptr;
    void *counters = nullptr;
    void *normed = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&weights, controller_bytes)) ||
        !RF_HIP_CHECK(hipMemset(weights, 0, controller_bytes)) ||
        !RF_HIP_CHECK(hipMalloc(&low, (size_t)SET * RANK * sizeof(float))) ||
        !RF_HIP_CHECK(
            hipMalloc(&counters, (size_t)SET * RF_INKLING_CONTROL_COUNTERS * sizeof(uint32_t))) ||
        !RF_HIP_CHECK(
            hipMemset(counters, 0, (size_t)SET * RF_INKLING_CONTROL_COUNTERS * sizeof(uint32_t))) ||
        !RF_HIP_CHECK(hipMalloc(&normed, (size_t)SET * HIDDEN * sizeof(float)))) {
        return 1;
    }
    b.controllers = weights;
    b.low = low;
    b.counters = counters;
    b.normed = normed;
    const bool ok =
        RF_HIP_CHECK(hipMemcpy(device, host, floats * sizeof *host, hipMemcpyHostToDevice)) &&
        time_part("control", controller_token, &b, tokens, json) &&
        time_part("control_fused", fused_controller_token, &b, tokens, json) &&
        time_part("control_decode", decode_controller_token, &b, tokens, json) &&
        time_part("mix", mix_token, &b, tokens, json) &&
        time_part("rms_norm", norm_token, &b, tokens, json);
    (void)RF_HIP_CHECK(hipFree(normed));
    (void)RF_HIP_CHECK(hipFree(counters));
    (void)RF_HIP_CHECK(hipFree(low));
    (void)RF_HIP_CHECK(hipFree(weights));
    (void)RF_HIP_CHECK(hipFree(device));
    free(host);
    return ok ? 0 : 1;
}

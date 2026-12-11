/*
 * Decode-shaped benchmark of the MoE matvec kernels (rf_kernels.h), on weights the size and
 * format of the stock model's.
 *
 *   bench_moe [--tokens N] [--json]
 *
 * Allocates the 24 physical layers' expert tensors as the stock Q4_K_M file stores them:
 * ffn_gate_up_exps in Q4_K (128 x 2304 x 2304), ffn_down_exps in Q8_0 on layers 0-5, 8, 11,
 * 14, 17, 20, 23 and in Q5_0 on the rest (128 x 2304 x 1152); 16.3 GB in all. Per token it
 * launches the kernels once per layer visit (48: prelude, the core three times, coda) with 8
 * distinct random experts, as the router would:
 *
 *   gate+up  Q4_K, one shared input                     1093.5 MiB per token
 *   down     Q8_0 on 20 visits, Q5_0 on 28, an input     820.0 MiB per token
 *            per expert
 *   gate_up_situ  the gate+up weights through rf_moe_matvec_situ_q4_k, which writes
 *            SITU(gate, up) instead of gate and up
 *   down_sum the down weights through rf_moe_matvec_sum_*, which adds the 8 experts' outputs
 *            weighted by the router instead of writing them
 *   decode   the whole block in one launch (rf_inkling_moe_decode), as decoding runs it: the F32
 *            router (128 x 2304, its own picks), SITU of gate and up, the weighted down sum
 *
 * Each part is timed on its own, and down and down_sum also per format. Reports effective read
 * bandwidth and time per token; the ceiling is the ~240 GB/s of bench_bandwidth.
 *
 * Weight values are random bytes: the kernels' speed does not depend on them, and their
 * correctness is tested in tests/gpu/test_moe_matvec.c.
 */

#include "membench_kernels.h"
#include "rf_gpu.h"
#include "rf_inkling_ops.h"
#include "rf_kernels.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = 2304,
    FFN = 1152,
    LAYERS = 24,
    EXPERTS = 128,
    EXPERTS_USED = 8,
    VISITS = 48,
    MAX_TOKENS = 1000,
};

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

/* Format of a layer's ffn_down_exps in the stock file. */
static enum rf_qtype down_type(int layer)
{
    return layer < 6 || layer % 3 == 2 ? RF_Q8_0 : RF_Q5_0;
}

static size_t expert_bytes(enum rf_qtype type, size_t rows, size_t k)
{
    return rows * (k / rf_qtype_block_weights(type)) * rf_qtype_block_bytes(type);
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
    uint8_t *gate_up[LAYERS];
    uint8_t *down[LAYERS];
    float *x;              /* EXPERTS_USED inputs of HIDDEN floats; gate+up reads the first */
    float *y;              /* EXPERTS_USED outputs of HIDDEN floats */
    float *expert_weights; /* EXPERTS_USED router weights */
    int32_t *ids;
    /* rf_inkling_moe_decode's: every layer's router, a bias, its outputs and its counters */
    float *router, *bias, *logits, *norm, *scaled, *situ;
    int32_t *picked;
    uint32_t *counters; /* RF_INKLING_MOE_DECODE_COUNTERS, then the router's one */
    uint32_t *launch;   /* the host's count of rf_inkling_moe_decode launches */
    hipEvent_t start;
    hipEvent_t stop;
};

static bool alloc_filled(uint8_t **p, size_t bytes, uint64_t seed)
{
    return RF_HIP_CHECK(hipMalloc((void **)p, bytes)) &&
           RF_HIP_CHECK(rf_membench_launch_fill((uint64_t *)(void *)*p, bytes / sizeof(uint64_t),
                                                seed, nullptr));
}

static bool setup(struct buffers *b, unsigned tokens)
{
    const size_t gate_up_bytes = EXPERTS * expert_bytes(RF_Q4_K, HIDDEN, HIDDEN);
    for (int l = 0; l < LAYERS; l++) {
        const size_t down_bytes = EXPERTS * expert_bytes(down_type(l), HIDDEN, FFN);
        if (!alloc_filled(&b->gate_up[l], gate_up_bytes, (uint64_t)l << 40) ||
            !alloc_filled(&b->down[l], down_bytes, (uint64_t)(l + LAYERS) << 40)) {
            return false;
        }
    }

    static float x[(size_t)EXPERTS_USED * HIDDEN];
    for (size_t i = 0; i < (size_t)EXPERTS_USED * HIDDEN; i++) {
        x[i] = (float)((int)(i % 17) - 8) / 8.0f;
    }
    const size_t router_floats = (size_t)LAYERS * EXPERTS * HIDDEN;
    float *router = malloc(router_floats * sizeof *router);
    if (router == nullptr) {
        return false;
    }
    uint64_t state = 0x70a7;
    for (size_t i = 0; i < router_floats; i++) { /* small, so that the picks are real ones */
        router[i] = (float)((int)(splitmix64(&state) % 2001) - 1000) * 1e-4f;
    }
    const size_t counter_bytes = (RF_INKLING_MOE_DECODE_COUNTERS + 1) * sizeof(uint32_t);
    const bool decode_ok =
        RF_HIP_CHECK(hipMalloc((void **)&b->router, router_floats * sizeof *router)) &&
        RF_HIP_CHECK(
            hipMemcpy(b->router, router, router_floats * sizeof *router, hipMemcpyHostToDevice)) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->bias, EXPERTS * sizeof(float))) &&
        RF_HIP_CHECK(hipMemset(b->bias, 0, EXPERTS * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->logits, EXPERTS * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->norm, EXPERTS_USED * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->scaled, EXPERTS_USED * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->situ, (size_t)EXPERTS_USED * FFN * sizeof(float))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->picked, EXPERTS_USED * sizeof(int32_t))) &&
        RF_HIP_CHECK(hipMalloc((void **)&b->counters, counter_bytes)) &&
        RF_HIP_CHECK(hipMemset(b->counters, 0, counter_bytes));
    free(router);
    if (!decode_ok) {
        return false;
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
        RF_HIP_CHECK(hipMalloc((void **)&b->expert_weights, EXPERTS_USED * sizeof(float))) &&
        RF_HIP_CHECK(
            hipMemcpy(b->expert_weights, x, EXPERTS_USED * sizeof(float), hipMemcpyHostToDevice)) &&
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
    (void)RF_HIP_CHECK(hipFree(b->counters));
    (void)RF_HIP_CHECK(hipFree(b->picked));
    (void)RF_HIP_CHECK(hipFree(b->situ));
    (void)RF_HIP_CHECK(hipFree(b->scaled));
    (void)RF_HIP_CHECK(hipFree(b->norm));
    (void)RF_HIP_CHECK(hipFree(b->logits));
    (void)RF_HIP_CHECK(hipFree(b->bias));
    (void)RF_HIP_CHECK(hipFree(b->router));
    (void)RF_HIP_CHECK(hipFree(b->expert_weights));
    (void)RF_HIP_CHECK(hipFree(b->ids));
    (void)RF_HIP_CHECK(hipFree(b->y));
    (void)RF_HIP_CHECK(hipFree(b->x));
    for (int l = 0; l < LAYERS; l++) {
        (void)RF_HIP_CHECK(hipFree(b->down[l]));
        (void)RF_HIP_CHECK(hipFree(b->gate_up[l]));
    }
}

/* What a timed run launches. */
enum part {
    GATE_UP,
    GATE_UP_SITU,
    DOWN,      /* every visit's down projection */
    DOWN_Q8_0, /* only the visits whose down projection is Q8_0 */
    DOWN_Q5_0,
    SUM, /* the down projection with the weighted sum, every visit */
    SUM_Q8_0,
    SUM_Q5_0,
    DECODE, /* the router, gate and up, and the down sum in one launch */
};

/* Whether a part launches anything for a visit whose down weights are of this type. */
static bool part_covers(enum part part, enum rf_qtype type)
{
    if (part == DOWN_Q8_0 || part == SUM_Q8_0) {
        return type == RF_Q8_0;
    }
    if (part == DOWN_Q5_0 || part == SUM_Q5_0) {
        return type == RF_Q5_0;
    }
    return true;
}

static bool launch_visit(const struct buffers *b, enum part part, const int32_t *ids, int visit)
{
    const int layer = visit_layer(visit);
    if (part == DECODE) {
        const struct rf_inkling_moe_decode_args args = {
            .router = {.weights = b->router + (size_t)layer * EXPERTS * HIDDEN,
                       .x = b->x,
                       .k = HIDDEN,
                       .bias = b->bias,
                       .n_expert = EXPERTS,
                       .n_used = EXPERTS_USED,
                       .scale = 1.0f,
                       .logits = b->logits,
                       .ids = b->picked,
                       .norm = b->norm,
                       .scaled = b->scaled,
                       .counter = b->counters + RF_INKLING_MOE_DECODE_COUNTERS,
                       .tokens = 1},
            .gate_up = b->gate_up[layer],
            .gate_up_stride = expert_bytes(RF_Q4_K, HIDDEN, HIDDEN),
            .situ_beta = 4.0f,
            .situ_linear_beta = 25.0f,
            .down = b->down[layer],
            .down_stride = expert_bytes(down_type(layer), HIDDEN, FFN),
            .down_type = down_type(layer),
            .ff = FFN,
            .s = b->situ,
            .out = b->y,
            .counters = b->counters,
            .launch = ++*b->launch,
        };
        return RF_HIP_CHECK(rf_inkling_moe_decode(&args, nullptr));
    }
    if (part == GATE_UP) {
        return RF_HIP_CHECK(rf_moe_matvec_q4_k(b->gate_up[layer],
                                               expert_bytes(RF_Q4_K, HIDDEN, HIDDEN), HIDDEN,
                                               HIDDEN, ids, EXPERTS_USED, b->x, 0, b->y, nullptr));
    }
    if (part == GATE_UP_SITU) {
        return RF_HIP_CHECK(rf_moe_matvec_situ_q4_k(
            b->gate_up[layer], expert_bytes(RF_Q4_K, HIDDEN, HIDDEN), HIDDEN, HIDDEN, ids,
            EXPERTS_USED, b->x, 0, 4.0f, 25.0f, b->y, nullptr));
    }
    const enum rf_qtype type = down_type(layer);
    if (!part_covers(part, type)) {
        return true;
    }
    const size_t stride = expert_bytes(type, HIDDEN, FFN);
    if (part == SUM || part == SUM_Q8_0 || part == SUM_Q5_0) {
        const hipError_t err =
            type == RF_Q8_0
                ? rf_moe_matvec_sum_q8_0(b->down[layer], stride, HIDDEN, FFN, ids,
                                         b->expert_weights, EXPERTS_USED, b->x, b->y, nullptr)
                : rf_moe_matvec_sum_q5_0(b->down[layer], stride, HIDDEN, FFN, ids,
                                         b->expert_weights, EXPERTS_USED, b->x, b->y, nullptr);
        return RF_HIP_CHECK(err);
    }
    const hipError_t err = type == RF_Q8_0
                               ? rf_moe_matvec_q8_0(b->down[layer], stride, HIDDEN, FFN, ids,
                                                    EXPERTS_USED, b->x, FFN, b->y, nullptr)
                               : rf_moe_matvec_q5_0(b->down[layer], stride, HIDDEN, FFN, ids,
                                                    EXPERTS_USED, b->x, FFN, b->y, nullptr);
    return RF_HIP_CHECK(err);
}

/* Runs tokens [first, first + count) of one part and returns the elapsed milliseconds. */
static bool run_tokens(const struct buffers *b, enum part part, unsigned first, unsigned count,
                       float *ms)
{
    if (!RF_HIP_CHECK(hipEventRecord(b->start, nullptr))) {
        return false;
    }
    for (unsigned t = first; t < first + count; t++) {
        for (int v = 0; v < VISITS; v++) {
            const int32_t *ids = b->ids + ((size_t)t * VISITS + (size_t)v) * EXPERTS_USED;
            if (!launch_visit(b, part, ids, v)) {
                return false;
            }
        }
    }
    return RF_HIP_CHECK(hipEventRecord(b->stop, nullptr)) &&
           RF_HIP_CHECK(hipEventSynchronize(b->stop)) &&
           RF_HIP_CHECK(hipEventElapsedTime(ms, b->start, b->stop));
}

/* Weight bytes one token of a part reads. */
static double part_bytes(enum part part)
{
    double bytes = 0.0;
    for (int v = 0; v < VISITS; v++) {
        const enum rf_qtype type = down_type(visit_layer(v));
        size_t expert = 0;
        if (part == DECODE) {
            expert = expert_bytes(RF_Q4_K, HIDDEN, HIDDEN) + expert_bytes(type, HIDDEN, FFN);
            bytes += (double)((size_t)EXPERTS * HIDDEN * sizeof(float)); /* the router */
        } else if (part == GATE_UP || part == GATE_UP_SITU) {
            expert = expert_bytes(RF_Q4_K, HIDDEN, HIDDEN);
        } else if (part_covers(part, type)) {
            expert = expert_bytes(type, HIDDEN, FFN);
        }
        bytes += (double)EXPERTS_USED * (double)expert;
    }
    return bytes;
}

struct result {
    const char *name;
    enum part part;
    double us_per_token;
    double gbps;
};

static bool parse_args(int argc, char **argv, unsigned *tokens, bool *json)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            *json = true;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            char *end = nullptr;
            const unsigned long n = strtoul(argv[++i], &end, 10);
            if (*end != '\0' || n == 0 || n > MAX_TOKENS) {
                fputs("--tokens must be 1..1000\n", stderr);
                return false;
            }
            *tokens = (unsigned)n;
        } else {
            fputs("usage: bench_moe [--tokens N] [--json]\n", stderr);
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    unsigned tokens = 50;
    bool json = false;
    if (!parse_args(argc, argv, &tokens, &json)) {
        return EXIT_FAILURE;
    }
    if (!rf_gpu_available()) {
        return RF_EXIT_SKIP;
    }

    struct result results[] = {
        {"gate_up", GATE_UP, 0.0, 0.0},
        {"gate_up_situ", GATE_UP_SITU, 0.0, 0.0},
        {"down", DOWN, 0.0, 0.0},
        {"down_q8_0", DOWN_Q8_0, 0.0, 0.0},
        {"down_q5_0", DOWN_Q5_0, 0.0, 0.0},
        {"down_sum", SUM, 0.0, 0.0},
        {"down_sum_q8_0", SUM_Q8_0, 0.0, 0.0},
        {"down_sum_q5_0", SUM_Q5_0, 0.0, 0.0},
        {"decode", DECODE, 0.0, 0.0},
    };
    const unsigned warmup = 3;
    uint32_t launches = 0;
    struct buffers b = {.launch = &launches};
    bool ok = setup(&b, warmup + tokens);
    for (size_t i = 0; ok && i < sizeof results / sizeof results[0]; i++) {
        struct result *r = &results[i];
        float ms = 0.0f;
        ok =
            run_tokens(&b, r->part, 0, warmup, &ms) && run_tokens(&b, r->part, warmup, tokens, &ms);
        // NOLINTNEXTLINE(clang-analyzer-optin.taint.TaintedDiv): parse_args rejects 0
        r->us_per_token = (double)ms * 1e3 / tokens;
        r->gbps = part_bytes(r->part) / (r->us_per_token * 1e-6) / 1e9;
    }
    teardown(&b);
    if (!ok) {
        return EXIT_FAILURE;
    }

    for (size_t i = 0; i < sizeof results / sizeof results[0]; i++) {
        const struct result *r = &results[i];
        fprintf(stderr, "%-16s %7.1f MiB per token, %7.1f us per token, %6.1f GB/s\n", r->name,
                part_bytes(r->part) / (1 << 20), r->us_per_token, r->gbps);
        if (json) {
            printf("{\"name\": \"moe.%s.gbps\", \"value\": %.2f, \"unit\": \"GB/s\", "
                   "\"better\": \"higher\"}\n",
                   r->name, r->gbps);
            printf("{\"name\": \"moe.%s.us_per_token\", \"value\": %.1f, \"unit\": \"us\", "
                   "\"better\": \"lower\"}\n",
                   r->name, r->us_per_token);
        }
    }
    return EXIT_SUCCESS;
}

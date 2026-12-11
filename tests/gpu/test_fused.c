/*
 * Each fused kernel against the separate calls it replaces (rf_ops.h): the same inputs through
 * both, and every output, history and cache compared bit for bit. The separate calls are
 * checked against references in test_ops.c, so these tests only need equality.
 */

#include "rf_gpu.h"
#include "rf_inkling_ops.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_test.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* A device buffer of n random floats in [-scale, scale). Failure aborts. */
static float *random_device(size_t n, uint64_t seed, float scale)
{
    float *host = calloc(n > 0 ? n : 1, sizeof *host);
    void *device = nullptr;
    if (host == nullptr || !RF_HIP_CHECK(hipMalloc(&device, (n > 0 ? n : 1) * sizeof *host))) {
        (void)fputs("test_fused: out of memory\n", stderr);
        abort();
    }
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        const double unit = (double)(splitmix64(&state) >> 11) / 9007199254740992.0;
        host[i] = (float)((2.0 * unit - 1.0) * (double)scale);
    }
    if (!RF_HIP_CHECK(hipMemcpy(device, host, n * sizeof *host, hipMemcpyHostToDevice))) {
        abort();
    }
    free(host);
    return device;
}

/* A device copy of a device buffer. */
static void *clone(const void *device, size_t bytes)
{
    void *copy = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&copy, bytes)) ||
        !RF_HIP_CHECK(hipMemcpy(copy, device, bytes, hipMemcpyDeviceToDevice))) {
        abort();
    }
    return copy;
}

/* rf_inkling_short_conv for one token, in the arguments it used to take. */
static hipError_t short_conv(const float *x, const float *weight, const float *taps, uint32_t heads,
                             float *history, uint32_t channels, float inv_scale, float *y)
{
    const struct rf_inkling_conv_args args = {.x = x,
                                              .weight = weight,
                                              .taps = taps,
                                              .heads = heads,
                                              .history = history,
                                              .channels = channels,
                                              .inv_scale = inv_scale,
                                              .y = y};
    return rf_inkling_short_conv(&args, nullptr);
}

static void release(void *device)
{
    if (device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(device));
    }
}

/* Two device buffers hold the same bytes. */
static void same_bits(const char *what, const void *a, const void *b, size_t bytes)
{
    uint8_t *ha = malloc(bytes);
    uint8_t *hb = malloc(bytes);
    if (ha == nullptr || hb == nullptr) {
        abort();
    }
    if (RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(ha, a, bytes, hipMemcpyDeviceToHost))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(hb, b, bytes, hipMemcpyDeviceToHost)))) {
        size_t first = bytes;
        for (size_t i = 0; i < bytes && first == bytes; i++) {
            first = ha[i] != hb[i] ? i : bytes;
        }
        if (first != bytes) {
            rf_test_fail(__FILE__, __LINE__, "%s: differs from byte %zu on", what, first);
        }
    }
    free(hb);
    free(ha);
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

enum : size_t {
    N = 2304
};

/* --- mix + norm ------------------------------------------------------------------------ */

static void check_mix_norm(uint32_t count, uint32_t columns, uint64_t seed)
{
    float *states[RF_INKLING_MIX_MAX_STATES] = {nullptr};
    struct rf_inkling_mix_states s = {.count = count};
    for (uint32_t i = 0; i < count; i++) {
        /* magnitudes far apart, as the model's streams are */
        states[i] = random_device(N, seed + i, ldexpf(1.0f, (int)(3 * i) - 4));
        s.state[i] = states[i];
    }
    float *query = random_device((size_t)columns * N, seed + 50, 0.2f);
    float *weights = random_device((size_t)columns * N, seed + 60, 2.0f);
    float *mixed = random_device((size_t)columns * N, 0, 0.0f);
    float *want = random_device((size_t)columns * N, 0, 0.0f);
    float *got = random_device((size_t)columns * N, 0, 0.0f);
    struct rf_inkling_norm_after norm = {.eps = 1e-5f};
    for (uint32_t j = 0; j < columns && j < RF_INKLING_MIX_MAX_COLUMNS; j++) {
        /* column 1 without a weight */
        norm.weight[j] = j == 1 ? nullptr : weights + (size_t)j * N;
    }
    const float scale = 1.0f / sqrtf((float)N);
    bool ok =
        RF_CHECK(RF_HIP_CHECK(rf_inkling_mix(s, query, columns, N, 1e-6f, scale, mixed, nullptr)));
    for (uint32_t j = 0; ok && j < columns && j < RF_INKLING_MIX_MAX_COLUMNS; j++) {
        ok = RF_CHECK(RF_HIP_CHECK(rf_rms_norm(mixed + (size_t)j * N, norm.weight[j], 1, N,
                                               norm.eps, want + (size_t)j * N, nullptr)));
    }
    if (ok && RF_CHECK(RF_HIP_CHECK(
                  rf_inkling_mix_norm(s, query, columns, N, 1e-6f, scale, &norm, got, nullptr)))) {
        same_bits("mix_norm", got, want, (size_t)columns * N * sizeof *got);
    }
    release(got);
    release(want);
    release(mixed);
    release(weights);
    release(query);
    for (uint32_t i = 0; i < count; i++) {
        release(states[i]);
    }
}

RF_TEST(mix_norm_is_mix_then_rms_norm)
{
    require_gpu();
    for (uint32_t count = 1; count <= 5; count++) {
        check_mix_norm(count, 1, 10 * (uint64_t)count);
        check_mix_norm(count, 3, 10 * (uint64_t)count + 1);
    }
    check_mix_norm(8, 4, 99);
}

/* The mix with its last state's convolution (rf_inkling_mix_states.conv) against
 * rf_inkling_short_conv and then the mix: the same output, y, sum and history, bit for bit; with
 * and without the add, normed and not. */
static void check_mix_conv(uint32_t count, bool add, bool normed, uint64_t seed)
{
    float *states[RF_INKLING_MIX_MAX_STATES] = {nullptr};
    struct rf_inkling_mix_states s = {.count = count};
    for (uint32_t i = 0; i + 1 < count; i++) {
        states[i] = random_device(N, seed + i, ldexpf(1.0f, (int)(3 * i) - 4));
        s.state[i] = states[i];
    }
    float *x = random_device(N, seed + 20, 1.0f);
    float *weight = random_device((size_t)N * 4, seed + 21, 0.5f);
    float *history = random_device((size_t)N * 3, seed + 22, 1.0f);
    float *base = random_device(N, seed + 23, 4.0f);
    float *query = random_device(N, seed + 24, 0.2f);
    float *norm_weight = random_device(N, seed + 25, 2.0f);
    float *x2 = clone(x, N * sizeof(float));
    float *history2 = clone(history, (size_t)N * 3 * sizeof(float));
    float *sum = random_device(N, 0, 0.0f);
    float *sum2 = random_device(N, 0, 0.0f);
    float *want = random_device(N, 0, 0.0f);
    float *got = random_device(N, 0, 0.0f);
    const struct rf_inkling_conv_args conv = {.x = x,
                                              .weight = weight,
                                              .history = history,
                                              .channels = N,
                                              .inv_scale = 1.0f / sqrtf(5.0f),
                                              .y = x, /* in place, as the forward pass has it */
                                              .base = add ? base : nullptr,
                                              .sum = add ? sum : nullptr,
                                              .tokens = 1};
    struct rf_inkling_conv_args conv2 = conv;
    conv2.x = x2;
    conv2.y = x2;
    conv2.history = history2;
    conv2.sum = add ? sum2 : nullptr;
    const struct rf_inkling_norm_after norm = {.weight = {norm_weight}, .eps = 1e-5f};
    const float scale = 1.0f / sqrtf((float)N);
    /* the reference: the convolution, then the mix of its output */
    s.state[count - 1] = add ? sum : x;
    bool ok = RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&conv, nullptr))) &&
              RF_CHECK(RF_HIP_CHECK(
                  normed ? rf_inkling_mix_norm(s, query, 1, N, 1e-6f, scale, &norm, want, nullptr)
                         : rf_inkling_mix(s, query, 1, N, 1e-6f, scale, want, nullptr)));
    s.state[count - 1] = add ? sum2 : x2;
    s.conv = conv2;
    ok = ok && RF_CHECK(RF_HIP_CHECK(
                   normed ? rf_inkling_mix_norm(s, query, 1, N, 1e-6f, scale, &norm, got, nullptr)
                          : rf_inkling_mix(s, query, 1, N, 1e-6f, scale, got, nullptr)));
    if (ok) {
        same_bits("mix with its convolution", got, want, N * sizeof(float));
        same_bits("its y", x2, x, N * sizeof(float));
        same_bits("its history", history2, history, (size_t)N * 3 * sizeof(float));
        if (add) {
            same_bits("its sum", sum2, sum, N * sizeof(float));
        }
    }
    /* two columns, or two tokens, are refused */
    RF_CHECK(rf_inkling_mix(s, query, 2, N, 1e-6f, scale, got, nullptr) == hipErrorInvalidValue);
    s.tokens = 2;
    s.stride = N;
    RF_CHECK(rf_inkling_mix(s, query, 1, N, 1e-6f, scale, got, nullptr) == hipErrorInvalidValue);
    void *all[] = {x,  weight,   history, base, query, norm_weight,
                   x2, history2, sum,     sum2, want,  got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
    for (uint32_t i = 0; i + 1 < count; i++) {
        release(states[i]);
    }
}

RF_TEST(mix_with_its_convolution_is_the_two_launches)
{
    require_gpu();
    check_mix_conv(2, true, true, 300);
    check_mix_conv(5, true, true, 310);
    check_mix_conv(3, true, false, 320);
    check_mix_conv(1, false, true, 330); /* the state is y itself */
    check_mix_conv(4, false, false, 340);
}

/* --- attention inputs ------------------------------------------------------------------- */

enum : size_t {
    HEADS = 24,
    HEADS_KV = 8,
    D = 128,
    REL = 16,
    KV = HEADS_KV * D
};

struct prep_buffers {
    float *q, *k, *v, *rel, *k_history, *v_history;
    uint16_t *k_cache, *v_cache;
};

static struct prep_buffers prep_clone(const struct prep_buffers *b)
{
    return (struct prep_buffers){
        .q = clone(b->q, HEADS * D * sizeof(float)),
        .k = clone(b->k, KV * sizeof(float)),
        .v = clone(b->v, KV * sizeof(float)),
        .rel = clone(b->rel, HEADS * REL * sizeof(float)),
        .k_history = clone(b->k_history, KV * 3 * sizeof(float)),
        .v_history = clone(b->v_history, KV * 3 * sizeof(float)),
        .k_cache = clone(b->k_cache, KV * sizeof(uint16_t)),
        .v_cache = clone(b->v_cache, KV * sizeof(uint16_t)),
    };
}

static void prep_release(struct prep_buffers *b)
{
    void *all[] = {b->q, b->k, b->v, b->rel, b->k_history, b->v_history, b->k_cache, b->v_cache};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

static void check_prep(bool taps, float tau, uint64_t seed)
{
    struct prep_buffers a = {
        .q = random_device(HEADS * D, seed, 3.0f),
        .k = random_device(KV, seed + 1, 3.0f),
        .v = random_device(KV, seed + 2, 3.0f),
        .rel = random_device(HEADS * REL, seed + 3, 3.0f),
        .k_history = random_device(KV * 3, seed + 4, 3.0f),
        .v_history = random_device(KV * 3, seed + 5, 3.0f),
    };
    a.k_cache = clone(a.k, KV * sizeof(uint16_t)); /* any bytes */
    a.v_cache = clone(a.v, KV * sizeof(uint16_t));
    struct prep_buffers b = prep_clone(&a);
    float *q_scale = random_device(HEADS * D, seed + 6, 2.0f);
    float *rel_scale = random_device(HEADS * REL, seed + 7, 2.0f);
    float *k_conv = random_device(KV * 4, seed + 8, 0.5f);
    float *v_conv = random_device(KV * 4, seed + 9, 0.5f);
    float *k_taps = taps ? random_device(HEADS_KV * 4, seed + 10, 0.5f) : nullptr;
    float *v_taps = taps ? random_device(HEADS_KV * 4, seed + 11, 0.5f) : nullptr;
    const float qk = 3.5f;
    const float rel_threshold = 2.0f;
    const float conv_scale = 1.0f / sqrtf(taps ? 9.0f : 5.0f);
    const float eps = 1e-6f;

    bool ok =
        RF_CHECK(RF_HIP_CHECK(rf_inkling_clip(a.q, q_scale, HEADS, D, qk, tau, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(
            short_conv(a.k, k_conv, k_taps, HEADS_KV, a.k_history, KV, conv_scale, a.k))) &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_clip(a.k, nullptr, HEADS_KV, D, qk, 1.0f, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(
            short_conv(a.v, v_conv, v_taps, HEADS_KV, a.v_history, KV, conv_scale, a.v))) &&
        RF_CHECK(RF_HIP_CHECK(rf_rms_norm(a.v, nullptr, HEADS_KV, D, eps, a.v, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(
            rf_inkling_clip(a.rel, rel_scale, HEADS, REL, rel_threshold, tau, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_store_kv(a.k, a.v, KV, a.k_cache, a.v_cache, 0, nullptr)));
    const struct rf_inkling_attention_prep_args args = {
        .q = b.q,
        .q_scale = q_scale,
        .k = b.k,
        .k_conv = k_conv,
        .k_taps = k_taps,
        .k_history = b.k_history,
        .v = b.v,
        .v_conv = v_conv,
        .v_taps = v_taps,
        .v_history = b.v_history,
        .rel = b.rel,
        .rel_scale = rel_scale,
        .k_cache = b.k_cache,
        .v_cache = b.v_cache,
        .heads = HEADS,
        .heads_kv = HEADS_KV,
        .n_rel = REL,
        .qk_threshold = qk,
        .rel_threshold = rel_threshold,
        .tau = {tau},
        .conv_scale = conv_scale,
        .v_eps = eps,
    };
    if (ok && RF_CHECK(RF_HIP_CHECK(rf_inkling_attention_prep(&args, nullptr)))) {
        same_bits("q", b.q, a.q, HEADS * D * sizeof(float));
        same_bits("k", b.k, a.k, KV * sizeof(float));
        same_bits("v", b.v, a.v, KV * sizeof(float));
        same_bits("rel", b.rel, a.rel, HEADS * REL * sizeof(float));
        same_bits("k history", b.k_history, a.k_history, KV * 3 * sizeof(float));
        same_bits("v history", b.v_history, a.v_history, KV * 3 * sizeof(float));
        same_bits("k cache", b.k_cache, a.k_cache, KV * sizeof(uint16_t));
        same_bits("v cache", b.v_cache, a.v_cache, KV * sizeof(uint16_t));
    }
    void *rest[] = {q_scale, rel_scale, k_conv, v_conv, k_taps, v_taps};
    for (size_t i = 0; i < sizeof rest / sizeof rest[0]; i++) {
        release(rest[i]);
    }
    prep_release(&b);
    prep_release(&a);
}

RF_TEST(attention_prep_is_the_separate_ops)
{
    require_gpu();
    check_prep(false, 1.0f, 1); /* a window layer */
    check_prep(true, 1.37f, 2); /* a global layer: dynamic taps, tau */
}

/* --- attention with its gate ------------------------------------------------------------ */

/* rf_inkling_attention's scratch and counters, for up to `keys` keys and a batch. */
struct attention_scratch {
    float *floats;
    size_t n;
    uint32_t *counters;
};

static struct attention_scratch attention_scratch(uint32_t n_head, uint32_t n_head_kv,
                                                  uint32_t keys)
{
    struct attention_scratch s = {.n = rf_inkling_attention_scratch(n_head, keys, RF_BATCH_MAX)};
    void *floats = nullptr;
    void *counters = nullptr;
    const size_t n_counters = (size_t)RF_BATCH_MAX * n_head_kv;
    RF_CHECK(RF_HIP_CHECK(hipMalloc(&floats, s.n * sizeof(float))) &&
             RF_HIP_CHECK(hipMalloc(&counters, n_counters * sizeof(uint32_t))) &&
             RF_HIP_CHECK(hipMemset(counters, 0, n_counters * sizeof(uint32_t))));
    s.floats = floats;
    s.counters = counters;
    return s;
}

static void attention_scratch_free(struct attention_scratch *s)
{
    (void)RF_HIP_CHECK(hipFree(s->floats));
    (void)RF_HIP_CHECK(hipFree(s->counters));
}

RF_TEST(gated_attention_is_attention_then_mul_sigmoid)
{
    require_gpu();
    const uint32_t keys = 37;
    float *q = random_device(HEADS * D, 1, 1.5f);
    float *kv = random_device((size_t)keys * KV, 2, 1.5f);
    uint16_t *k_cache = nullptr;
    uint16_t *v_cache = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&k_cache, (size_t)keys * KV * sizeof(uint16_t))) &&
               RF_HIP_CHECK(hipMalloc((void **)&v_cache, (size_t)keys * KV * sizeof(uint16_t))));
    for (uint32_t t = 0; t < keys; t++) {
        RF_REQUIRE(
            RF_HIP_CHECK(rf_inkling_store_kv(kv + (size_t)t * KV, kv + (size_t)(keys - 1 - t) * KV,
                                             KV, k_cache, v_cache, t, nullptr)));
    }
    float *rel_bias = random_device((size_t)1024 * REL, 3, 0.5f);
    float *rel = random_device(HEADS * REL, 4, 0.5f);
    float *sink = random_device(HEADS, 5, 1.0f);
    float *gate = random_device(HEADS * D, 6, 4.0f);
    float *gate_copy = clone(gate, HEADS * D * sizeof(float));
    float *want = random_device(HEADS * D, 0, 0.0f);
    float *got = random_device(HEADS * D, 0, 0.0f);
    float *want_gated = random_device(HEADS * D, 0, 0.0f);
    struct attention_scratch scratch = attention_scratch(HEADS, HEADS_KV, keys);
    struct rf_inkling_attention_args args = {
        .q = q,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .n_keys = keys,
        .n_head = HEADS,
        .n_head_kv = HEADS_KV,
        .window = 1024,
        .rel_bias = rel_bias,
        .rel = rel,
        .n_rel = REL,
        .extent = 1024,
        .sink = sink,
        .scale = 1.0f / sqrtf((float)D),
        .out = want,
        .scratch = scratch.floats,
        .scratch_floats = scratch.n,
        .counters = scratch.counters,
    };
    if (RF_CHECK(RF_HIP_CHECK(rf_inkling_attention(&args, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_mul_sigmoid(want, gate, HEADS * D, want_gated, nullptr)))) {
        args.out = got;
        args.gate = gate_copy;
        args.gated = gate_copy; /* in place, as the forward pass runs it */
        if (RF_CHECK(RF_HIP_CHECK(rf_inkling_attention(&args, nullptr)))) {
            same_bits("attention", got, want, HEADS * D * sizeof(float));
            same_bits("gated", gate_copy, want_gated, HEADS * D * sizeof(float));
        }
    }
    attention_scratch_free(&scratch);
    void *all[] = {q,    kv,   k_cache,   v_cache, rel_bias, rel,
                   sink, gate, gate_copy, want,    got,      want_gated};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* --- convolution + residual add --------------------------------------------------------- */

RF_TEST(short_conv_add_is_short_conv_then_add)
{
    require_gpu();
    float *x = random_device(N, 1, 2.0f);
    float *weight = random_device((size_t)N * 4, 2, 0.5f);
    float *history = random_device((size_t)N * 3, 3, 2.0f);
    float *base = random_device(N, 4, 8.0f);
    float *x2 = clone(x, N * sizeof(float));
    float *history2 = clone(history, (size_t)N * 3 * sizeof(float));
    float *want = random_device(N, 0, 0.0f);
    float *got = random_device(N, 0, 0.0f);
    const float inv = 1.0f / sqrtf(5.0f);
    /* in place (y = x), as the forward pass runs both */
    const struct rf_inkling_conv_args fused = {.x = x2,
                                               .weight = weight,
                                               .history = history2,
                                               .channels = N,
                                               .inv_scale = inv,
                                               .y = x2,
                                               .base = base,
                                               .sum = got};
    if (RF_CHECK(RF_HIP_CHECK(short_conv(x, weight, nullptr, 0, history, N, inv, x))) &&
        RF_CHECK(RF_HIP_CHECK(rf_add(base, x, N, want, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&fused, nullptr)))) {
        same_bits("convolved", x2, x, N * sizeof(float));
        same_bits("history", history2, history, (size_t)N * 3 * sizeof(float));
        same_bits("sum", got, want, N * sizeof(float));
    }
    void *all[] = {x, weight, history, base, x2, history2, want, got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* With picked, the convolution's input is the experts' weighted sum: the bits of
 * rf_moe_weighted_sum, then the convolution in place with the add, for every batch size;
 * x is not read (null). */
static void check_conv_of_experts(uint32_t tokens)
{
    enum : uint32_t {
        USED = 8
    };
    const size_t values = (size_t)tokens * N;
    float *picked = random_device(values * USED, 20 + tokens, 1.5f);
    float *weights = random_device((size_t)tokens * USED, 30 + tokens, 0.4f);
    float *weight = random_device((size_t)N * 4, 2, 0.5f);
    float *history = random_device((size_t)N * 3, 3, 2.0f);
    float *base = random_device(values, 4, 8.0f);
    float *history2 = clone(history, (size_t)N * 3 * sizeof(float));
    float *backup = random_device((size_t)N * RF_INKLING_CONV_BACKUP, 0, 0.0f);
    float *backup2 = random_device((size_t)N * RF_INKLING_CONV_BACKUP, 0, 0.0f);
    float *x = random_device(values, 0, 0.0f);
    float *y = random_device(values, 5, 1.0f); /* overwritten */
    float *want = random_device(values, 0, 0.0f);
    float *got = random_device(values, 0, 0.0f);
    const float inv = 1.0f / sqrtf(5.0f);
    const struct rf_inkling_conv_args apart = {.x = x,
                                               .weight = weight,
                                               .history = history,
                                               .backup = backup,
                                               .channels = N,
                                               .inv_scale = inv,
                                               .y = x,
                                               .base = base,
                                               .sum = want,
                                               .tokens = tokens};
    const struct rf_inkling_conv_args fused = {.weight = weight,
                                               .history = history2,
                                               .backup = backup2,
                                               .channels = N,
                                               .inv_scale = inv,
                                               .y = y,
                                               .base = base,
                                               .sum = got,
                                               .tokens = tokens,
                                               .picked = picked,
                                               .expert_weights = weights,
                                               .n_used = USED};
    if (RF_CHECK(RF_HIP_CHECK(rf_moe_weighted_sum(picked, weights, USED, N, tokens, x, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&apart, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&fused, nullptr)))) {
        same_bits("convolved", y, x, values * sizeof(float));
        same_bits("history", history2, history, (size_t)N * 3 * sizeof(float));
        same_bits("backup", backup2, backup, (size_t)N * RF_INKLING_CONV_BACKUP * sizeof(float));
        same_bits("sum", got, want, values * sizeof(float));
    }
    void *all[] = {picked, weights, weight, history, base, history2,
                   backup, backup2, x,      y,       want, got};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(short_conv_add_sums_the_experts_first)
{
    require_gpu();
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        check_conv_of_experts(tokens);
    }
    /* picked needs the add, the expert weights and a batch's size at most */
    float *f = random_device(N, 0, 0.0f);
    const struct rf_inkling_conv_args good = {.weight = f,
                                              .history = f,
                                              .channels = 4,
                                              .y = f,
                                              .base = f,
                                              .sum = f,
                                              .tokens = 1,
                                              .picked = f,
                                              .expert_weights = f,
                                              .n_used = 1};
    struct rf_inkling_conv_args a = good;
    a.sum = nullptr;
    RF_CHECK(rf_inkling_short_conv(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.expert_weights = nullptr;
    RF_CHECK(rf_inkling_short_conv(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.n_used = 0;
    RF_CHECK(rf_inkling_short_conv(&a, nullptr) == hipErrorInvalidValue);
    a = good;
    a.tokens = RF_BATCH_MAX + 1;
    RF_CHECK(rf_inkling_short_conv(&a, nullptr) == hipErrorInvalidValue);
    RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize()));
    release(f);
}

/* --- router ----------------------------------------------------------------------------- */

RF_TEST(router_f32_is_matvec_router_and_scale)
{
    require_gpu();
    enum : size_t {
        EXPERTS = 128,
        USED = 8
    };
    float *w = random_device((size_t)EXPERTS * N, 1, 0.05f);
    float *bias = random_device(EXPERTS, 3, 0.1f);
    float *logits = random_device(EXPERTS, 0, 0.0f);
    float *norm = random_device(USED, 0, 0.0f);
    float *scaled = random_device(USED, 0, 0.0f);
    float *got_logits = random_device(EXPERTS, 0, 0.0f);
    float *got_probs = random_device(EXPERTS, 0, 0.0f);
    float *got_norm = random_device(USED, 0, 0.0f);
    float *got_scaled = random_device(USED, 0, 0.0f);
    float *probs = random_device(EXPERTS, 0, 0.0f);
    int32_t *ids = nullptr;
    int32_t *got_ids = nullptr;
    uint32_t *counter = nullptr;
    RF_REQUIRE(RF_HIP_CHECK(hipMalloc((void **)&ids, USED * sizeof *ids)) &&
               RF_HIP_CHECK(hipMalloc((void **)&got_ids, USED * sizeof *ids)) &&
               RF_HIP_CHECK(hipMalloc((void **)&counter, sizeof *counter)) &&
               RF_HIP_CHECK(hipMemset(counter, 0, sizeof *counter)));
    /* Several inputs through the same counter: it must come back to 0 each time. */
    for (uint64_t trial = 0; trial < 3; trial++) {
        float *x = random_device(N, 10 + trial, 1.0f);
        const struct rf_inkling_router_f32_args args = {
            .weights = w,
            .x = x,
            .k = N,
            .bias = trial == 1 ? nullptr : bias,
            .n_expert = EXPERTS,
            .n_used = USED,
            .scale = 2.5f,
            .logits = got_logits,
            .probs = got_probs,
            .ids = got_ids,
            .norm = got_norm,
            .scaled = got_scaled,
            .counter = counter,
        };
        if (RF_CHECK(RF_HIP_CHECK(rf_matvec_f32(w, EXPERTS, N, x, logits, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(rf_inkling_router(logits, args.bias, EXPERTS, USED, 1, probs, ids,
                                                    norm, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(rf_scale(norm, USED, 2.5f, scaled, nullptr))) &&
            RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&args, nullptr)))) {
            same_bits("logits", got_logits, logits, EXPERTS * sizeof(float));
            same_bits("probs", got_probs, probs, EXPERTS * sizeof(float));
            same_bits("ids", got_ids, ids, USED * sizeof(int32_t));
            same_bits("norm", got_norm, norm, USED * sizeof(float));
            same_bits("scaled", got_scaled, scaled, USED * sizeof(float));
            uint32_t left = 1;
            RF_CHECK(RF_HIP_CHECK(hipMemcpy(&left, counter, sizeof left, hipMemcpyDeviceToHost)));
            RF_CHECK_UINT_EQ(left, 0);
        }
        release(x);
    }
    void *all[] = {w,        bias,       logits, norm, scaled,  got_logits, got_probs,
                   got_norm, got_scaled, probs,  ids,  got_ids, counter};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(fused_kernels_reject_bad_arguments)
{
    require_gpu();
    float *d = random_device(64, 0, 0.0f);
    struct rf_inkling_mix_states one = {.count = 1, .state = {d}};
    struct rf_inkling_norm_after norm = {.eps = 1e-6f};
    RF_CHECK(rf_inkling_mix_norm(one, d, RF_INKLING_MIX_MAX_COLUMNS + 1, 4, 1e-6f, 1.0f, &norm, d,
                                 nullptr) == hipErrorInvalidValue);
    struct rf_inkling_attention_prep_args prep = {.heads = HEADS,
                                                  .heads_kv = HEADS_KV,
                                                  .n_rel = REL,
                                                  .qk_threshold = 0.0f,
                                                  .rel_threshold = 1.0f};
    RF_CHECK(rf_inkling_attention_prep(&prep, nullptr) == hipErrorInvalidValue);
    prep.qk_threshold = 1.0f;
    prep.n_rel = 129;
    RF_CHECK(rf_inkling_attention_prep(&prep, nullptr) == hipErrorInvalidValue);
    struct rf_inkling_router_f32_args router = {
        .weights = d, .x = d, .k = 4, .n_expert = 4, .n_used = 2, .counter = nullptr};
    RF_CHECK(rf_inkling_router_f32(&router, nullptr) == hipErrorInvalidValue); /* no counter */
    router.counter = (uint32_t *)(void *)d;
    router.k = 6;
    RF_CHECK(rf_inkling_router_f32(&router, nullptr) == hipErrorInvalidValue);
    router.k = 4;
    router.n_used = 5;
    RF_CHECK(rf_inkling_router_f32(&router, nullptr) == hipErrorInvalidValue);
    release(d);
}

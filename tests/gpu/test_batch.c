/*
 * Each batched kernel against the same kernel one token at a time (rf_ops.h, rf_kernels.h):
 * a batch must give every token the bits it gets alone, which is what lets the forward pass
 * run a prompt or a speculative check as a batch. The one-token kernels are checked against
 * references in test_ops.c, test_fused.c and the MoE tests, so equality is enough here.
 */

#include "rf_gpu.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_tier.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_quant.h"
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

static void *device_alloc(size_t bytes)
{
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, bytes > 0 ? bytes : 1)) ||
        !RF_HIP_CHECK(hipMemset(device, 0, bytes > 0 ? bytes : 1))) {
        (void)fputs("test_batch: out of device memory\n", stderr);
        abort();
    }
    return device;
}

static void upload_to(void *device, const void *host, size_t bytes)
{
    if (!RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice))) {
        abort();
    }
}

/* A device buffer of n random floats in [-scale, scale). */
static float *random_device(size_t n, uint64_t seed, float scale)
{
    float *host = calloc(n > 0 ? n : 1, sizeof *host);
    if (host == nullptr) {
        abort();
    }
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        const double unit = (double)(splitmix64(&state) >> 11) / 9007199254740992.0;
        host[i] = (float)((2.0 * unit - 1.0) * (double)scale);
    }
    float *device = device_alloc(n * sizeof *host);
    upload_to(device, host, n * sizeof *host);
    free(host);
    return device;
}

/* rows x k weights of a quantized type: random bytes, each f16 scale a valid small number. */
static uint8_t *random_weights(enum rf_qtype type, size_t rows, size_t k, uint64_t seed)
{
    const size_t block_bytes = rf_qtype_block_bytes(type);
    const size_t bytes = rows * rf_qtype_row_bytes(type, (uint32_t)k);
    uint8_t *host = malloc(bytes);
    if (host == nullptr) {
        abort();
    }
    uint64_t state = seed;
    for (size_t i = 0; i < bytes; i++) {
        host[i] = (uint8_t)splitmix64(&state);
    }
    /* where each block keeps its f16 scales */
    size_t at[2] = {0, 0};
    size_t halves = 1;
    if (type == RF_Q4_K) {
        at[1] = 2;
        halves = 2;
    } else if (type == RF_Q6_K) {
        at[0] = 208;
    }
    for (size_t b = 0; b < bytes / block_bytes && type == RF_MXFP4; b++) {
        host[b * block_bytes] = (uint8_t)(118 + splitmix64(&state) % 10); /* E8M0: 2^-9 .. 2^0 */
    }
    for (size_t b = 0; b < bytes / block_bytes && type != RF_MXFP4; b++) {
        for (size_t i = 0; i < halves; i++) {
            const uint64_t r = splitmix64(&state);
            const uint16_t d = (uint16_t)((3 + r % 8) << 10 | ((r >> 8) & 0x3FFU));
            memcpy(host + b * block_bytes + at[i], &d, 2);
        }
    }
    uint8_t *device = device_alloc(bytes);
    upload_to(device, host, bytes);
    free(host);
    return device;
}

static void release(void *device)
{
    if (device != nullptr) {
        (void)RF_HIP_CHECK(hipFree(device));
    }
}

/* Two device ranges hold the same bytes. */
static void same_bits(const char *what, unsigned token, const void *a, const void *b, size_t bytes)
{
    uint8_t *ha = malloc(bytes);
    uint8_t *hb = malloc(bytes);
    if (ha == nullptr || hb == nullptr) {
        abort();
    }
    if (RF_CHECK(RF_HIP_CHECK(hipDeviceSynchronize())) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(ha, a, bytes, hipMemcpyDeviceToHost))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(hb, b, bytes, hipMemcpyDeviceToHost)))) {
        for (size_t i = 0; i < bytes; i++) {
            if (ha[i] != hb[i]) {
                rf_test_fail(__FILE__, __LINE__, "%s, token %u: differs from byte %zu on", what,
                             token, i);
                break;
            }
        }
    }
    free(hb);
    free(ha);
}

static void expect_invalid(hipError_t e)
{
    RF_CHECK_INT_EQ(e, hipErrorInvalidValue);
}

static void require_gpu(void)
{
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
}

enum : size_t {
    N = 2304,
    PAD = 64 /* floats between one token's input and the next, to test strides */
};

/* --- dense matvecs ---------------------------------------------------------------------- */

static void check_segments(uint32_t k, uint32_t tokens)
{
    enum : size_t {
        SEGMENTS = 3
    };
    /* 130 rows: three workgroups when each lane group computes 2 rows */
    static const uint32_t rows[SEGMENTS] = {40, 33, 130};
    const size_t stride = k + PAD;
    struct rf_q4_k_segment batch[SEGMENTS];
    uint8_t *w[SEGMENTS];
    float *y[SEGMENTS];
    float *x = random_device(tokens * stride, k + tokens, 1.0f);
    for (size_t s = 0; s < SEGMENTS; s++) {
        w[s] = random_weights(RF_Q4_K, rows[s], k, 10 + s);
        y[s] = device_alloc((size_t)tokens * rows[s] * sizeof(float));
        batch[s] = (struct rf_q4_k_segment){
            .weights = w[s], .x = x, .y = y[s], .rows = rows[s], .x_stride = stride};
    }
    batch[1].x = x + 0; /* segments may share inputs */
    RF_CHECK(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(batch, SEGMENTS, k, tokens, nullptr)));
    float *one = device_alloc(130 * sizeof(float));
    for (uint32_t t = 0; t < tokens; t++) {
        for (size_t s = 0; s < SEGMENTS; s++) {
            const struct rf_q4_k_segment alone = {
                .weights = w[s], .x = x + t * stride, .y = one, .rows = rows[s]};
            RF_CHECK(RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&alone, 1, k, 1, nullptr)));
            same_bits("q4_k segment", t, y[s] + (size_t)t * rows[s], one, rows[s] * sizeof(float));
        }
    }
    release(one);
    for (size_t s = 0; s < SEGMENTS; s++) {
        release(w[s]);
        release(y[s]);
    }
    release(x);
}

RF_TEST(q4_k_segments_give_each_token_its_own_bits)
{
    require_gpu();
    for (uint32_t tokens = 1; tokens <= RF_Q4_K_MAX_TOKENS; tokens++) {
        check_segments(N, tokens);    /* the unrolled k = 2304 kernel */
        check_segments(512, tokens);  /* the general one */
        check_segments(2048, tokens); /* Qwen4's k: 8 blocks */
    }
    const struct rf_q4_k_segment seg = {.rows = 0};
    expect_invalid(rf_matvec_q4_k_segments_tokens(&seg, 1, N, 0, nullptr));
    expect_invalid(rf_matvec_q4_k_segments_tokens(&seg, 1, N, RF_Q4_K_MAX_TOKENS + 1, nullptr));
}

/* 50 rows: a partial last workgroup; 3: whole waves past the end, which still take part in
 * the staged kernels' barriers. */
static void check_q6_k_tokens(uint32_t rows)
{
    const uint32_t k = 512;
    const size_t stride = k + PAD;
    uint8_t *w = random_weights(RF_Q6_K, rows, k, 3);
    float *one = device_alloc(rows * sizeof(float));
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        float *x = random_device(tokens * stride, tokens, 1.0f);
        float *y = device_alloc((size_t)tokens * (rows + 3) * sizeof(float));
        RF_CHECK(RF_HIP_CHECK(
            rf_matvec_q6_k_tokens(w, rows, k, x, stride, y, rows + 3, tokens, nullptr)));
        for (uint32_t t = 0; t < tokens; t++) {
            RF_CHECK(RF_HIP_CHECK(
                rf_matvec_q6_k_tokens(w, rows, k, x + t * stride, k, one, rows, 1, nullptr)));
            same_bits("q6_k", t, y + (size_t)t * (rows + 3), one, rows * sizeof(float));
        }
        release(y);
        release(x);
    }
    release(one);
    release(w);
}

RF_TEST(q6_k_gives_each_token_its_own_bits)
{
    require_gpu();
    check_q6_k_tokens(50);
    check_q6_k_tokens(3);
    check_q6_k_tokens(1001);
}

/* --- grouped experts -------------------------------------------------------------------- */

enum : uint32_t {
    EXPERTS = 6,
    USED = 4,
    FF = 128 /* gate+up rows 2 * FF, down k = FF */
};

/* Each token picks USED different experts; neighbours share some. */
static void random_ids(int32_t *ids, uint32_t tokens, uint64_t seed)
{
    uint64_t state = seed;
    for (uint32_t t = 0; t < tokens; t++) {
        bool taken[EXPERTS] = {false};
        for (uint32_t j = 0; j < USED; j++) {
            uint32_t e = (uint32_t)(splitmix64(&state) % EXPERTS);
            while (taken[e]) {
                e = (e + 1) % EXPERTS;
            }
            taken[e] = true;
            ids[t * USED + j] = (int32_t)e;
        }
    }
}

static void check_groups(const int32_t *ids, uint32_t picks, const struct rf_moe_groups *got)
{
    uint32_t count = 0;
    for (uint32_t p = 0; p < picks; p++) {
        uint32_t u = 0;
        while (u < count && got->expert[u] != ids[p]) {
            u++;
        }
        if (u == count) {
            if (!RF_CHECK(count < got->count) || !RF_CHECK_INT_EQ(got->expert[count], ids[p])) {
                return;
            }
            count++;
        }
        RF_CHECK((got->members[u] >> p) & 1U);
    }
    RF_CHECK_UINT_EQ(got->count, count);
    uint64_t all = 0;
    for (uint32_t u = 0; u < got->count; u++) {
        RF_CHECK((all & got->members[u]) == 0); /* each pick in one group */
        all |= got->members[u];
    }
    RF_CHECK(all == (picks == 64 ? ~0ULL : (1ULL << picks) - 1));
}

struct moe_weights {
    uint8_t *gate_up;
    size_t gate_up_stride;
    uint8_t *down;
    size_t down_stride;
    enum rf_qtype down_type;
};

static void check_grouped(const struct moe_weights *w, uint32_t k, uint32_t tokens, uint64_t seed)
{
    const uint32_t picks = tokens * USED;
    int32_t host_ids[RF_MOE_MAX_PICKS];
    random_ids(host_ids, tokens, seed);
    int32_t *ids = device_alloc(sizeof host_ids);
    upload_to(ids, host_ids, picks * sizeof(int32_t));
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    const size_t stride = k + PAD;
    float *x = random_device(tokens * stride, seed + 1, 1.0f);
    float *s = device_alloc((size_t)picks * FF * sizeof(float));
    float *picked = device_alloc((size_t)picks * N * sizeof(float));
    float *weights = random_device(picks, seed + 2, 1.0f);
    float *out = device_alloc((size_t)tokens * N * sizeof(float));
    const bool q8 = w->down_type == RF_Q8_0;

    RF_CHECK(RF_HIP_CHECK(rf_moe_group(ids, picks, groups, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_situ_q4_k_grouped(w->gate_up, w->gate_up_stride, 2 * FF, k,
                                                          groups, picks, USED, x, stride, 1.5f,
                                                          6.0f, s, nullptr)));
    RF_CHECK(RF_HIP_CHECK((q8 ? rf_moe_matvec_q8_0_grouped : rf_moe_matvec_q5_0_grouped)(
        w->down, w->down_stride, N, FF, groups, picks, s, picked, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_weighted_sum(picked, weights, USED, N, tokens, out, nullptr)));
    struct rf_moe_groups host_groups;
    if (RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(&host_groups, groups, sizeof host_groups, hipMemcpyDeviceToHost)))) {
        check_groups(host_ids, picks, &host_groups);
    }

    float *s_one = device_alloc((size_t)USED * FF * sizeof(float));
    float *out_one = device_alloc(N * sizeof(float));
    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_situ_q4_k(w->gate_up, w->gate_up_stride, 2 * FF, k,
                                                      ids + (size_t)t * USED, USED, x + t * stride,
                                                      0, 1.5f, 6.0f, s_one, nullptr)));
        same_bits("grouped situ", t, s + (size_t)t * USED * FF, s_one,
                  (size_t)USED * FF * sizeof(float));
        RF_CHECK(RF_HIP_CHECK((q8 ? rf_moe_matvec_sum_q8_0 : rf_moe_matvec_sum_q5_0)(
            w->down, w->down_stride, N, FF, ids + (size_t)t * USED, weights + (size_t)t * USED,
            USED, s + (size_t)t * USED * FF, out_one, nullptr)));
        same_bits("grouped down + weighted sum", t, out + (size_t)t * N, out_one,
                  N * sizeof(float));
    }
    void *all[] = {ids, groups, x, s, picked, weights, out, s_one, out_one};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

static void check_grouped_format(enum rf_qtype down_type)
{
    for (uint32_t k = 512; k <= N; k += N - 512) { /* the general and the unrolled kernel */
        struct moe_weights w = {.down_type = down_type};
        w.gate_up_stride = (size_t)2 * FF * rf_qtype_row_bytes(RF_Q4_K, k);
        w.down_stride = (size_t)N * rf_qtype_row_bytes(down_type, FF);
        w.gate_up = random_weights(RF_Q4_K, (size_t)EXPERTS * 2 * FF, k, k);
        w.down = random_weights(down_type, (size_t)EXPERTS * N, FF, k + 1);
        for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
            check_grouped(&w, k, tokens, 100 * tokens + k);
        }
        release(w.gate_up);
        release(w.down);
    }
}

/*
 * MXFP4's grouped up (a token's input for its picks) and down (an input a pick) with the
 * weighted sum, against the one-token kernels; rows that leave the last workgroup's tile part
 * empty (up 1160 rows of 384: tiles of 85 rows; down 72 rows of 1152: tiles of 28). The down's
 * rows of 9 units go by row (moe_pairs.h's by_row), the up's of 3 along the row.
 */
static void check_grouped_mxfp4(uint32_t tokens, uint64_t seed)
{
    enum : uint32_t {
        UP_ROWS = 1160,
        UP_K = 384,
        DOWN_ROWS = 72,
        DOWN_K = 1152
    };
    static_assert(DOWN_K <= UP_ROWS);
    const uint32_t picks = tokens * USED;
    const size_t up_stride = (size_t)UP_ROWS * rf_qtype_row_bytes(RF_MXFP4, UP_K);
    const size_t down_stride = (size_t)DOWN_ROWS * rf_qtype_row_bytes(RF_MXFP4, DOWN_K);
    uint8_t *up = random_weights(RF_MXFP4, (size_t)EXPERTS * UP_ROWS, UP_K, seed);
    uint8_t *down = random_weights(RF_MXFP4, (size_t)EXPERTS * DOWN_ROWS, DOWN_K, seed + 1);
    int32_t host_ids[RF_MOE_MAX_PICKS];
    random_ids(host_ids, tokens, seed + 2);
    int32_t *ids = device_alloc(sizeof host_ids);
    upload_to(ids, host_ids, picks * sizeof(int32_t));
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    const size_t x_stride = UP_K + PAD;
    float *x = random_device(tokens * x_stride, seed + 3, 1.0f);
    float *ff = device_alloc((size_t)picks * UP_ROWS * sizeof(float));
    float *picked = device_alloc((size_t)picks * DOWN_ROWS * sizeof(float));
    float *weights = random_device(picks, seed + 4, 1.0f);
    float *out = device_alloc((size_t)tokens * DOWN_ROWS * sizeof(float));
    /* down reads the first DOWN_K of each pick's up rows: an input a pick, UP_ROWS apart */
    RF_CHECK(RF_HIP_CHECK(rf_moe_group(ids, picks, groups, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_mxfp4_grouped(up, up_stride, UP_ROWS, UP_K, groups, picks,
                                                      USED, x, x_stride, ff, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_mxfp4_grouped(down, down_stride, DOWN_ROWS, DOWN_K, groups,
                                                      picks, 1, ff, UP_ROWS, picked, nullptr)));
    RF_CHECK(
        RF_HIP_CHECK(rf_moe_weighted_sum(picked, weights, USED, DOWN_ROWS, tokens, out, nullptr)));

    float *ff_one = device_alloc((size_t)USED * UP_ROWS * sizeof(float));
    float *down_in = device_alloc((size_t)USED * DOWN_K * sizeof(float));
    float *out_one = device_alloc(DOWN_ROWS * sizeof(float));
    for (uint32_t t = 0; t < tokens; t++) {
        RF_CHECK(
            RF_HIP_CHECK(rf_moe_matvec_mxfp4(up, up_stride, UP_ROWS, UP_K, ids + (size_t)t * USED,
                                             USED, x + t * x_stride, 0, ff_one, nullptr)));
        same_bits("grouped mxfp4 up", t, ff + (size_t)t * USED * UP_ROWS, ff_one,
                  (size_t)USED * UP_ROWS * sizeof(float));
        /* the sum kernel takes its inputs packed, DOWN_K apart */
        RF_CHECK(RF_HIP_CHECK(hipMemcpy2D(down_in, DOWN_K * sizeof(float),
                                          ff + (size_t)t * USED * UP_ROWS, UP_ROWS * sizeof(float),
                                          DOWN_K * sizeof(float), USED, hipMemcpyDeviceToDevice)));
        RF_CHECK(RF_HIP_CHECK(
            rf_moe_matvec_sum_mxfp4(down, down_stride, DOWN_ROWS, DOWN_K, ids + (size_t)t * USED,
                                    weights + (size_t)t * USED, USED, down_in, out_one, nullptr)));
        same_bits("grouped mxfp4 down + weighted sum", t, out + (size_t)t * DOWN_ROWS, out_one,
                  DOWN_ROWS * sizeof(float));
    }
    void *all[] = {up, down, ids, groups, x, ff, picked, weights, out, ff_one, down_in, out_one};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(grouped_experts_give_each_token_its_own_bits_mxfp4)
{
    require_gpu();
    for (uint32_t tokens = 1; tokens <= RF_BATCH_MAX; tokens++) {
        check_grouped_mxfp4(tokens, 300 + tokens);
    }
}

/* Fused MXFP4 up + clamped ReLU^2 matches unfused up + CPU reference, and the grouped variant
 * matches the single-token variant bit-for-bit across T = 1..RF_BATCH_MAX. */
RF_TEST(mxfp4_relu2_single_and_grouped_match_reference)
{
    require_gpu();
    enum : uint32_t {
        UP_ROWS = 100,
        UP_K = 256,
        TOKENS = 5
    };
    const float limit = 16.0f;
    const uint32_t picks = TOKENS * USED;
    const size_t stride = (size_t)UP_ROWS * rf_qtype_row_bytes(RF_MXFP4, UP_K);
    uint8_t *up = random_weights(RF_MXFP4, (size_t)EXPERTS * UP_ROWS, UP_K, 410);
    int32_t host_ids[RF_MOE_MAX_PICKS];
    random_ids(host_ids, TOKENS, 411);
    int32_t *ids = device_alloc(sizeof host_ids);
    upload_to(ids, host_ids, picks * sizeof(int32_t));
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    const size_t x_stride = UP_K + 4;
    float *x = random_device((size_t)TOKENS * x_stride, 412, 2.0f);
    float *grouped = device_alloc((size_t)picks * UP_ROWS * sizeof(float));
    float *one_fused = device_alloc((size_t)USED * UP_ROWS * sizeof(float));
    float *one_raw = device_alloc((size_t)USED * UP_ROWS * sizeof(float));
    float h_fused[USED * UP_ROWS] = {0};
    float h_raw[USED * UP_ROWS] = {0};
    RF_CHECK(RF_HIP_CHECK(rf_moe_group(ids, picks, groups, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_mxfp4_grouped_relu2(
        up, stride, UP_ROWS, UP_K, groups, picks, USED, x, x_stride, limit, grouped, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        RF_CHECK(RF_HIP_CHECK(
            rf_moe_matvec_mxfp4_relu2(up, stride, UP_ROWS, UP_K, ids + (size_t)t * USED, USED,
                                      x + (size_t)t * x_stride, 0, limit, one_fused, nullptr)));
        same_bits("grouped mxfp4 relu2", t, grouped + (size_t)t * USED * UP_ROWS, one_fused,
                  (size_t)USED * UP_ROWS * sizeof(float));
        RF_CHECK(
            RF_HIP_CHECK(rf_moe_matvec_mxfp4(up, stride, UP_ROWS, UP_K, ids + (size_t)t * USED,
                                             USED, x + (size_t)t * x_stride, 0, one_raw, nullptr)));
        RF_CHECK(
            RF_HIP_CHECK(hipMemcpy(h_fused, one_fused, sizeof h_fused, hipMemcpyDeviceToHost)));
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(h_raw, one_raw, sizeof h_raw, hipMemcpyDeviceToHost)));
        for (size_t i = 0; i < (size_t)USED * UP_ROWS; i++) {
            float y = tanhf(h_raw[i] * (1.0f / limit)) * limit;
            y = y > 0.0f ? y : 0.0f;
            const float want = y * y;
            RF_CHECK(fabsf(h_fused[i] - want) <= 1e-5f * fmaxf(want, 1.0f));
        }
    }
    void *all[] = {up, ids, groups, x, grouped, one_fused, one_raw};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* Gate+up alone with 160 rows: from 4 tokens on each lane group computes two row groups, and
 * the last workgroup (64 row groups) is half past the end. */
RF_TEST(grouped_situ_takes_rows_past_the_last_workgroup)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 160,
        K = 512,
        TOKENS = 5
    };
    const uint32_t picks = TOKENS * USED;
    const size_t stride = (size_t)ROWS * rf_qtype_row_bytes(RF_Q4_K, K);
    uint8_t *gate_up = random_weights(RF_Q4_K, (size_t)EXPERTS * ROWS, K, 7);
    int32_t host_ids[RF_MOE_MAX_PICKS];
    random_ids(host_ids, TOKENS, 8);
    int32_t *ids = device_alloc(sizeof host_ids);
    upload_to(ids, host_ids, picks * sizeof(int32_t));
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    float *x = random_device((size_t)TOKENS * K, 9, 1.0f);
    float *s = device_alloc((size_t)picks * ROWS / 2 * sizeof(float));
    float *s_one = device_alloc((size_t)USED * ROWS / 2 * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(rf_moe_group(ids, picks, groups, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_matvec_situ_q4_k_grouped(gate_up, stride, ROWS, K, groups, picks,
                                                          USED, x, K, 1.5f, 6.0f, s, nullptr)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        RF_CHECK(RF_HIP_CHECK(
            rf_moe_matvec_situ_q4_k(gate_up, stride, ROWS, K, ids + (size_t)t * USED, USED,
                                    x + (size_t)t * K, 0, 1.5f, 6.0f, s_one, nullptr)));
        same_bits("grouped situ, 160 rows", t, s + (size_t)t * USED * ROWS / 2, s_one,
                  (size_t)USED * ROWS / 2 * sizeof(float));
    }
    void *all[] = {gate_up, ids, groups, x, s, s_one};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(grouped_experts_give_each_token_its_own_bits_q8_0)
{
    require_gpu();
    check_grouped_format(RF_Q8_0);
}

RF_TEST(grouped_experts_give_each_token_its_own_bits_q5_0)
{
    require_gpu();
    check_grouped_format(RF_Q5_0);
}

RF_TEST(grouped_experts_reject_bad_arguments)
{
    require_gpu();
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    float *f = device_alloc(4096);
    uint8_t *w = device_alloc(4096);
    int32_t *ids = device_alloc(4096);
    expect_invalid(rf_moe_group(ids, RF_MOE_MAX_PICKS + 1, groups, nullptr));
    expect_invalid(rf_moe_group(ids, 4, nullptr, nullptr));
    expect_invalid(rf_moe_matvec_situ_q4_k_grouped(w, 0, 2, 256, groups, 4, 0, f, 0, 1.0f, 0.0f, f,
                                                   nullptr)); /* n_used */
    expect_invalid(rf_moe_matvec_situ_q4_k_grouped(w, 0, 2, 256, groups, 4, 1, f, 0, 0.0f, 0.0f, f,
                                                   nullptr)); /* beta */
    expect_invalid(rf_moe_matvec_situ_q4_k_grouped(w, 0, 3, 256, groups, 4, 1, f, 0, 1.0f, 0.0f, f,
                                                   nullptr)); /* odd rows */
    expect_invalid(rf_moe_matvec_q8_0_grouped(w, 0, 2, 100, groups, 4, f, f, nullptr));
    expect_invalid(
        rf_moe_matvec_q5_0_grouped(w, 0, 2, 64, groups, RF_MOE_MAX_PICKS + 1, f, f, nullptr));
    expect_invalid(
        rf_moe_matvec_mxfp4_grouped(w, 0, 2, 64, groups, 4, 1, f, 64, f, nullptr)); /* k */
    expect_invalid(
        rf_moe_matvec_mxfp4_grouped(w, 0, 2, 128, groups, 4, 0, f, 128, f, nullptr)); /* n_used */
    expect_invalid(
        rf_moe_matvec_mxfp4_grouped(w, 0, 2, 128, groups, 4, 1, f, 130, f, nullptr)); /* x_stride */
    expect_invalid(rf_moe_matvec_mxfp4_grouped(w, 0, 2, 128, groups, RF_MOE_MAX_PICKS + 1, 1, f,
                                               128, f, nullptr));
    expect_invalid(rf_moe_matvec_mxfp4_relu2(w, 0, 2, 128, ids, 1, f, 0, 0.0f, f, nullptr));
    expect_invalid(
        rf_moe_matvec_mxfp4_grouped_relu2(w, 0, 2, 128, groups, 4, 1, f, 128, 0.0f, f, nullptr));
    expect_invalid(rf_moe_weighted_sum(f, f, 0, 4, 1, f, nullptr));
    expect_invalid(rf_moe_weighted_sum(f, f, 8, 4, RF_TOKENS_MAX + 1, f, nullptr));
    release(ids);
    release(w);
    release(f);
    release(groups);
}

/* --- one token's experts in one launch --------------------------------------------------- */

struct decode_case {
    uint32_t k;
    uint32_t ff;
    uint32_t experts;
    uint32_t used;
    enum rf_qtype down_type;
};

/* The router's outputs and the experts' for one token. */
struct decode_out {
    float *logits;
    int32_t *ids;
    float *norm;
    float *scaled;
    float *s;
    float *out;
    uint32_t *counter;
};

static struct decode_out decode_out(const struct decode_case *c)
{
    struct decode_out o = {
        .logits = device_alloc(c->experts * sizeof(float)),
        .ids = device_alloc(c->used * sizeof(int32_t)),
        .norm = device_alloc(c->used * sizeof(float)),
        .scaled = device_alloc(c->used * sizeof(float)),
        .s = device_alloc((size_t)c->used * c->ff * sizeof(float)),
        .out = device_alloc(c->k * sizeof(float)),
        .counter = device_alloc(sizeof(uint32_t)),
    };
    return o;
}

static void decode_out_release(struct decode_out *o)
{
    void *all[] = {o->logits, o->ids, o->norm, o->scaled, o->s, o->out, o->counter};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

static struct rf_inkling_router_f32_args router_args(const struct decode_case *c, const float *w,
                                                     const float *bias, const float *x,
                                                     const struct decode_out *o)
{
    const struct rf_inkling_router_f32_args a = {
        .weights = w,
        .x = x,
        .k = c->k,
        .bias = bias,
        .n_expert = c->experts,
        .n_used = c->used,
        .scale = 2.5f,
        .logits = o->logits,
        .ids = o->ids,
        .norm = o->norm,
        .scaled = o->scaled,
        .counter = o->counter,
    };
    return a;
}

/* rf_inkling_moe_decode against rf_inkling_router_f32, rf_moe_matvec_situ_q4_k and
 * rf_moe_matvec_sum_*, for several inputs through the same counters, which must come back as they
 * were. */
static void check_decode(const struct decode_case *c, uint64_t seed)
{
    const size_t gate_up_stride = (size_t)2 * c->ff * rf_qtype_row_bytes(RF_Q4_K, c->k);
    const size_t down_stride = (size_t)c->k * rf_qtype_row_bytes(c->down_type, c->ff);
    uint8_t *gate_up = random_weights(RF_Q4_K, (size_t)c->experts * 2 * c->ff, c->k, seed);
    uint8_t *down = random_weights(c->down_type, (size_t)c->experts * c->k, c->ff, seed + 1);
    float *w = random_device((size_t)c->experts * c->k, seed + 2, 0.05f);
    float *bias = random_device(c->experts, seed + 3, 0.1f);
    uint32_t *counters = device_alloc(RF_INKLING_MOE_DECODE_COUNTERS * sizeof(uint32_t));
    struct decode_out want = decode_out(c);
    struct decode_out got = decode_out(c);
    const bool q8 = c->down_type == RF_Q8_0;
    for (uint32_t launch = 1; launch <= 4; launch++) {
        float *x = random_device(c->k, seed + 10 + launch, 1.0f);
        const struct rf_inkling_router_f32_args ref = router_args(c, w, bias, x, &want);
        RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&ref, nullptr)));
        RF_CHECK(
            RF_HIP_CHECK(rf_moe_matvec_situ_q4_k(gate_up, gate_up_stride, 2 * c->ff, c->k, want.ids,
                                                 c->used, x, 0, 1.5f, 6.0f, want.s, nullptr)));
        RF_CHECK(RF_HIP_CHECK((q8 ? rf_moe_matvec_sum_q8_0 : rf_moe_matvec_sum_q5_0)(
            down, down_stride, c->k, c->ff, want.ids, want.scaled, c->used, want.s, want.out,
            nullptr)));
        const struct rf_inkling_moe_decode_args args = {
            .router = router_args(c, w, bias, x, &got),
            .gate_up = gate_up,
            .gate_up_stride = gate_up_stride,
            .situ_beta = 1.5f,
            .situ_linear_beta = 6.0f,
            .down = down,
            .down_stride = down_stride,
            .down_type = c->down_type,
            .ff = c->ff,
            .s = got.s,
            .out = got.out,
            .counters = counters,
            .launch = launch,
        };
        RF_CHECK(RF_HIP_CHECK(rf_inkling_moe_decode(&args, nullptr)));
        same_bits("decode ids", launch, got.ids, want.ids, c->used * sizeof(int32_t));
        same_bits("decode weights", launch, got.scaled, want.scaled, c->used * sizeof(float));
        same_bits("decode situ", launch, got.s, want.s, (size_t)c->used * c->ff * sizeof(float));
        same_bits("decode out", launch, got.out, want.out, c->k * sizeof(float));
        release(x);
    }
    /* every counter but the first (the last launch's number) back at 0 */
    uint32_t *host = calloc(RF_INKLING_MOE_DECODE_COUNTERS, sizeof *host);
    if (host != nullptr && RF_CHECK(RF_HIP_CHECK(hipMemcpy(
                               host, counters, RF_INKLING_MOE_DECODE_COUNTERS * sizeof *host,
                               hipMemcpyDeviceToHost)))) {
        RF_CHECK_UINT_EQ(host[0], 4);
        uint32_t nonzero = 0;
        for (size_t i = 1; i < RF_INKLING_MOE_DECODE_COUNTERS; i++) {
            nonzero += host[i] != 0;
        }
        RF_CHECK_UINT_EQ(nonzero, 0);
    }
    free(host);
    decode_out_release(&want);
    decode_out_release(&got);
    void *all[] = {gate_up, down, w, bias, counters};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(moe_decode_is_router_situ_and_sum)
{
    require_gpu();
    const struct decode_case cases[] = {
        {N, 1152, 16, 8, RF_Q8_0}, /* the model's shapes: the unrolled kernels */
        {N, 1152, 16, 8, RF_Q5_0},
        {512, FF, EXPERTS, USED, RF_Q8_0},
        {768, 192, 40, 3, RF_Q5_0},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        check_decode(&cases[i], 1000 * (i + 1));
    }
}

RF_TEST(moe_decode_rejects_bad_arguments)
{
    require_gpu();
    float *f = device_alloc(4096);
    uint32_t *counters = device_alloc(RF_INKLING_MOE_DECODE_COUNTERS * sizeof(uint32_t));
    const struct rf_inkling_moe_decode_args good = {
        .router = {.weights = f,
                   .x = f,
                   .k = 256,
                   .n_expert = 4,
                   .n_used = 2,
                   .logits = f,
                   .ids = (int32_t *)(void *)f,
                   .norm = f,
                   .scaled = f,
                   .counter = counters},
        .gate_up = (const uint8_t *)f,
        .situ_beta = 1.0f,
        .down = (const uint8_t *)f,
        .down_type = RF_Q8_0,
        .ff = 64,
        .s = f,
        .out = f,
        .counters = counters,
        .launch = 1,
    };
    struct rf_inkling_moe_decode_args a = good;
    a.launch = 0;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.router.tokens = 2; /* one token only */
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.down_type = RF_Q4_K;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.ff = 96;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.router.k = 300;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.counters = nullptr;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    a = good;
    a.situ_beta = 0.0f;
    expect_invalid(rf_inkling_moe_decode(&a, nullptr));
    release(counters);
    release(f);
}

/* --- small kernels ---------------------------------------------------------------------- */

RF_TEST(mix_gives_each_token_its_own_bits)
{
    require_gpu();
    const uint32_t tokens = 2 * RF_BATCH_MAX + 5; /* more than a batch: a grid row a token */
    const uint32_t count = 3;
    const uint32_t columns = 3;
    float *states[3];
    struct rf_inkling_mix_states batch = {.count = count, .tokens = tokens, .stride = N};
    for (uint32_t i = 0; i < count; i++) {
        states[i] = random_device(tokens * N, 20 + i, ldexpf(1.0f, (int)(3 * i) - 4));
        batch.state[i] = states[i];
    }
    float *query = random_device((size_t)columns * N, 30, 0.2f);
    float *weights = random_device((size_t)columns * N, 31, 2.0f);
    const struct rf_inkling_norm_after norm = {.weight = {weights, weights + N, weights + 2 * N},
                                               .eps = 1e-6f};
    float *out = device_alloc((size_t)tokens * columns * N * sizeof(float));
    float *normed = device_alloc((size_t)tokens * columns * N * sizeof(float));
    float *one = device_alloc((size_t)columns * N * sizeof(float));
    const float scale = 1.0f / sqrtf((float)N);
    RF_CHECK(RF_HIP_CHECK(rf_inkling_mix(batch, query, columns, N, 1e-6f, scale, out, nullptr)));
    RF_CHECK(RF_HIP_CHECK(
        rf_inkling_mix_norm(batch, query, columns, N, 1e-6f, scale, &norm, normed, nullptr)));
    for (uint32_t t = 0; t < tokens; t++) {
        struct rf_inkling_mix_states alone = {.count = count};
        for (uint32_t i = 0; i < count; i++) {
            alone.state[i] = states[i] + (size_t)t * N;
        }
        const size_t at = (size_t)t * columns * N;
        RF_CHECK(
            RF_HIP_CHECK(rf_inkling_mix(alone, query, columns, N, 1e-6f, scale, one, nullptr)));
        same_bits("mix", t, out + at, one, (size_t)columns * N * sizeof(float));
        RF_CHECK(RF_HIP_CHECK(
            rf_inkling_mix_norm(alone, query, columns, N, 1e-6f, scale, &norm, one, nullptr)));
        same_bits("mix + norm", t, normed + at, one, (size_t)columns * N * sizeof(float));
    }
    batch.tokens = RF_TOKENS_MAX + 1;
    expect_invalid(rf_inkling_mix(batch, query, 1, N, 1e-6f, scale, out, nullptr));
    batch.tokens = 2;
    batch.stride = N - 4;
    expect_invalid(rf_inkling_mix(batch, query, 1, N, 1e-6f, scale, out, nullptr));
    void *all[] = {states[0], states[1], states[2], query, weights, out, normed, one};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(loop_controller_gives_each_token_its_own_bits)
{
    require_gpu();
    const uint32_t tokens = 2 * RF_BATCH_MAX + 5; /* workgroup rows of 8, 8 and 5 tokens */
    const uint32_t rank = 64;
    const size_t cur_stride = 3 * N; /* as a mix column */
    float *cur = random_device(tokens * cur_stride, 1, 4.0f);
    float *message = random_device((size_t)tokens * 4 * N, 2, 1.0f);
    float *w = random_device((size_t)3 * rank * N, 3, 0.05f);
    float *low = device_alloc((size_t)tokens * rank * sizeof(float));
    float *out = device_alloc((size_t)tokens * N * sizeof(float));
    float *one = device_alloc(N * sizeof(float));
    struct rf_inkling_loop_controller_args a = {.cur = cur,
                                                .message = message + N,
                                                .down = w,
                                                .gain = w + (size_t)rank * N,
                                                .forget = w + (size_t)2 * rank * N,
                                                .n = N,
                                                .rank = rank,
                                                .eps = 1e-6f,
                                                .low = low,
                                                .out = out,
                                                .tokens = tokens,
                                                .cur_stride = cur_stride,
                                                .message_stride = 4 * N};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&a, nullptr)));
    for (uint32_t t = 0; t < tokens; t++) {
        struct rf_inkling_loop_controller_args alone = a;
        alone.cur = cur + t * cur_stride;
        alone.message = message + N + (size_t)t * 4 * N;
        alone.out = one;
        alone.tokens = 1;
        alone.cur_stride = 0;
        alone.message_stride = 0;
        RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&alone, nullptr)));
        same_bits("controller", t, out + (size_t)t * N, one, N * sizeof(float));
    }
    a.cur_stride = N + 2; /* not a whole number of float4s */
    expect_invalid(rf_inkling_loop_controller(&a, nullptr));
    a.cur_stride = N;
    a.tokens = RF_TOKENS_MAX + 1;
    expect_invalid(rf_inkling_loop_controller(&a, nullptr));
    void *all[] = {cur, message, w, low, out, one};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* The f16 copies a prefill's GEMMs take (rf_inkling_norm_after.out16, normed16): the bits rf_to_f16
 * gives from the f32 outputs, which it would otherwise be run on. */
RF_TEST(f16_copies_are_the_outputs_rounded)
{
    require_gpu();
    const uint32_t tokens = 40; /* past RF_BATCH_MAX: the tiled controller */
    const uint32_t columns = 3;
    float *states[2] = {random_device((size_t)tokens * N, 40, 4.0f),
                        random_device((size_t)tokens * N, 41, 0.5f)};
    float *query = random_device((size_t)columns * N, 42, 0.2f);
    float *weights = random_device((size_t)columns * N, 43, 2.0f);
    const size_t values = (size_t)tokens * columns * N;
    float *out = device_alloc(values * sizeof(float));
    uint16_t *out16 = device_alloc(values * sizeof(uint16_t));
    uint16_t *want16 = device_alloc(values * sizeof(uint16_t));
    const struct rf_inkling_mix_states batch = {
        .count = 2, .tokens = tokens, .stride = N, .state = {states[0], states[1]}};
    const struct rf_inkling_norm_after norm = {
        .weight = {weights, weights + N, weights + 2 * N}, .eps = 1e-6f, .out16 = out16};
    RF_CHECK(RF_HIP_CHECK(
        rf_inkling_mix_norm(batch, query, columns, N, 1e-6f, 0.02f, &norm, out, nullptr)));
    for (uint32_t j = 0; j < columns; j++) { /* column j's tokens together in out16 */
        RF_CHECK(RF_HIP_CHECK(rf_to_f16(out + (size_t)j * N, (size_t)columns * N, tokens, N,
                                        want16 + (size_t)j * tokens * N, N, nullptr)));
    }
    same_bits("mix + norm, f16", 0, out16, want16, values * sizeof(uint16_t));

    const uint32_t rank = 64;
    float *w = random_device((size_t)3 * rank * N, 44, 0.05f);
    float *low = device_alloc((size_t)tokens * rank * sizeof(float));
    float *normed = device_alloc((size_t)tokens * N * sizeof(float));
    const struct rf_inkling_loop_controller_args a = {.cur = states[0],
                                                      .message = states[1],
                                                      .down = w,
                                                      .gain = w + (size_t)rank * N,
                                                      .forget = w + (size_t)2 * rank * N,
                                                      .n = N,
                                                      .rank = rank,
                                                      .eps = 1e-6f,
                                                      .low = low,
                                                      .out = out,
                                                      .tokens = tokens,
                                                      .norm_weight = weights,
                                                      .norm_eps = 1e-6f,
                                                      .normed = normed,
                                                      .normed16 = out16,
                                                      .tiled = true};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&a, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_to_f16(normed, N, tokens, N, want16, N, nullptr)));
    same_bits("controller + norm, f16", 0, out16, want16, (size_t)tokens * N * sizeof(uint16_t));
    void *all[] = {states[0], states[1], query, weights, out, out16, want16, w, low, normed};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* n weights that are BF16 values, on the device as F32 (*wide) and as BF16 (*narrow). */
static void bf16_weights(size_t n, uint64_t seed, float scale, float **wide, uint16_t **narrow)
{
    float *host = calloc(n, sizeof *host);
    uint16_t *half = calloc(n, sizeof *half);
    if (host == nullptr || half == nullptr) {
        abort();
    }
    uint64_t state = seed;
    for (size_t i = 0; i < n; i++) {
        const double unit = (double)(splitmix64(&state) >> 11) / 9007199254740992.0;
        const float value = (float)((2.0 * unit - 1.0) * (double)scale);
        uint32_t bits = 0;
        memcpy(&bits, &value, sizeof bits);
        bits &= 0xFFFF0000U;
        memcpy(&host[i], &bits, sizeof bits);
        half[i] = (uint16_t)(bits >> 16);
    }
    *wide = device_alloc(n * sizeof *host);
    *narrow = device_alloc(n * sizeof *half);
    upload_to(*wide, host, n * sizeof *host);
    upload_to(*narrow, half, n * sizeof *half);
    free(host);
    free(half);
}

enum {
    BF16_RANK = 64,
    BF16_CONTROLLERS = 3
};

/* What check_bf16_controllers runs its controllers on. */
struct bf16_case {
    uint32_t tokens;
    const float *wide; /* each controller's down (RANK x 2N), gain and forget (N x RANK) */
    const uint16_t *narrow;
    const float *cur;
    const float *message;
    const float *norm_weight; /* or null: no norm after them */
    uint32_t *counters;
};

/* Controller c on the F32 weights or the BF16 ones, into buf (out, normed, low). */
static struct rf_inkling_loop_controller_args bf16_case_args(const struct bf16_case *k, size_t c,
                                                             bool bf16, float *const buf[3])
{
    const size_t per = (size_t)3 * BF16_RANK * N;
    const void *w = bf16 ? (const void *)(k->narrow + c * per) : (const void *)(k->wide + c * per);
    const size_t weight = bf16 ? sizeof(uint16_t) : sizeof(float);
    const bool norm = k->norm_weight != nullptr;
    return (struct rf_inkling_loop_controller_args){
        .cur = k->cur + c * N,
        .message = k->message + c * N,
        .down = w,
        .gain = (const uint8_t *)w + (size_t)BF16_RANK * 2 * N * weight,
        .forget = (const uint8_t *)w + (size_t)BF16_RANK * 3 * N * weight,
        .bf16 = bf16,
        .n = N,
        .rank = BF16_RANK,
        .eps = 1e-6f,
        .low = buf[2],
        .out = buf[0],
        .tokens = k->tokens,
        .cur_stride = (size_t)3 * N,
        .message_stride = (size_t)4 * N,
        .counters = k->counters + c * RF_INKLING_CONTROL_COUNTERS,
        .norm_weight = norm ? k->norm_weight + c * N : nullptr,
        .norm_eps = 1e-6f,
        .normed = norm ? buf[1] : nullptr};
}

/*
 * Controllers that share a launch, with BF16 weights, give the bits each gives alone on the
 * same values as F32: out, low and normed.
 */
static void check_bf16_controllers(uint32_t tokens, bool norm)
{
    float *wide = nullptr;
    uint16_t *narrow = nullptr;
    bf16_weights((size_t)BF16_CONTROLLERS * 3 * BF16_RANK * N, 300 + tokens, 0.05f, &wide, &narrow);
    float *cur = random_device((size_t)tokens * 3 * N, 310 + tokens, 4.0f);
    float *message = random_device((size_t)tokens * 4 * N, 320 + tokens, 1.0f);
    float *norm_weight = random_device((size_t)BF16_CONTROLLERS * N, 330, 2.0f);
    uint32_t *counters = device_alloc((size_t)RF_INKLING_CONTROLLERS_MAX *
                                      RF_INKLING_CONTROL_COUNTERS * sizeof(uint32_t));
    const struct bf16_case k = {.tokens = tokens,
                                .wide = wide,
                                .narrow = narrow,
                                .cur = cur,
                                .message = message,
                                .norm_weight = norm ? norm_weight : nullptr,
                                .counters = counters};
    const size_t outs = (size_t)tokens * N * sizeof(float);
    const size_t lows = (size_t)tokens * BF16_RANK * sizeof(float);
    float *buf[2][BF16_CONTROLLERS][3]; /* [F32, BF16][controller][out, normed, low] */
    struct rf_inkling_loop_controller_args args[2][BF16_CONTROLLERS];
    for (int half = 0; half < 2; half++) {
        for (size_t c = 0; c < BF16_CONTROLLERS; c++) {
            buf[half][c][0] = device_alloc(outs);
            buf[half][c][1] = device_alloc(outs);
            buf[half][c][2] = device_alloc(lows);
            args[half][c] = bf16_case_args(&k, c, half == 1, buf[half][c]);
        }
    }
    RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controllers(args[1], BF16_CONTROLLERS, nullptr)));
    for (unsigned c = 0; c < BF16_CONTROLLERS; c++) {
        RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&args[0][c], nullptr)));
        same_bits("bf16 controller: out", c, buf[1][c][0], buf[0][c][0], outs);
        same_bits("bf16 controller: low", c, buf[1][c][2], buf[0][c][2], lows);
        if (norm) {
            same_bits("bf16 controller: normed", c, buf[1][c][1], buf[0][c][1], outs);
        }
    }
    /* BF16 only where they share a launch: not one alone, not with F32 ones, not without
     * counters */
    expect_invalid(rf_inkling_loop_controller(&args[1][0], nullptr));
    expect_invalid(rf_inkling_loop_controllers(args[1], 1, nullptr));
    args[1][1] = args[0][1];
    expect_invalid(rf_inkling_loop_controllers(args[1], BF16_CONTROLLERS, nullptr));
    args[1][1] = bf16_case_args(&k, 1, true, buf[1][1]);
    args[1][2].counters = nullptr;
    expect_invalid(rf_inkling_loop_controllers(args[1], BF16_CONTROLLERS, nullptr));
    for (int half = 0; half < 2; half++) {
        for (size_t c = 0; c < BF16_CONTROLLERS; c++) {
            for (int b = 0; b < 3; b++) {
                release(buf[half][c][b]);
            }
        }
    }
    void *all[] = {wide, narrow, cur, message, norm_weight, counters};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(bf16_controllers_give_the_f32_ones_bits)
{
    require_gpu();
    check_bf16_controllers(1, true);
    check_bf16_controllers(5, true);
    check_bf16_controllers(7, false);
    check_bf16_controllers(8, true);
}

/* Three controllers in one launch (rf_inkling_loop_controllers) against each alone: the same out,
 * normed and low, twice in a row on the same counters (which it must leave at 0). */
static void check_controllers(uint32_t tokens, bool norm)
{
    const uint32_t rank = 64;
    const size_t stride = 3 * N;
    float *cur = random_device((size_t)tokens * stride, 70 + tokens, 4.0f);
    float *message = random_device((size_t)tokens * 4 * N, 80 + tokens, 1.0f);
    float *w = random_device((size_t)3 * 3 * rank * N, 90, 0.05f);
    float *norm_weight = random_device((size_t)3 * N, 91, 2.0f);
    uint32_t *counters = device_alloc((size_t)RF_INKLING_CONTROLLERS_MAX *
                                      RF_INKLING_CONTROL_COUNTERS * sizeof(uint32_t));
    (void)RF_CHECK(RF_HIP_CHECK(hipMemset(counters, 0,
                                          (size_t)RF_INKLING_CONTROLLERS_MAX *
                                              RF_INKLING_CONTROL_COUNTERS * sizeof(uint32_t))));
    const size_t outs = (size_t)tokens * N;
    float *buf[2][3][3]; /* [run: together, alone][controller][out, normed, low] */
    struct rf_inkling_loop_controller_args args[2][3];
    for (uint32_t r = 0; r < 2; r++) {
        for (uint32_t c = 0; c < 3; c++) {
            const float *wc = w + (size_t)c * 3 * rank * N;
            buf[r][c][0] = device_alloc(outs * sizeof(float));
            buf[r][c][1] = device_alloc(outs * sizeof(float));
            buf[r][c][2] = device_alloc((size_t)tokens * rank * sizeof(float));
            args[r][c] = (struct rf_inkling_loop_controller_args){
                .cur = cur + (size_t)c * N,
                .message = message + (size_t)c * N,
                .down = wc,
                .gain = wc + (size_t)rank * N,
                .forget = wc + (size_t)2 * rank * N,
                .n = N,
                .rank = rank,
                .eps = 1e-6f,
                .low = buf[r][c][2],
                .out = buf[r][c][0],
                .tokens = tokens,
                .cur_stride = stride,
                .message_stride = 4 * N,
                .counters = counters + (size_t)c * RF_INKLING_CONTROL_COUNTERS,
                .norm_weight = norm ? norm_weight + (size_t)c * N : nullptr,
                .norm_eps = 1e-6f,
                .normed = norm ? buf[r][c][1] : nullptr};
        }
    }
    for (int twice = 0; twice < 2; twice++) {
        RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controllers(args[0], 3, nullptr)));
        for (uint32_t c = 0; c < 3; c++) {
            RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controller(&args[1][c], nullptr)));
            same_bits("controllers: out", c, buf[0][c][0], buf[1][c][0], outs * sizeof(float));
            same_bits("controllers: low", c, buf[0][c][2], buf[1][c][2],
                      (size_t)tokens * rank * sizeof(float));
            if (norm) {
                same_bits("controllers: normed", c, buf[0][c][1], buf[1][c][1],
                          outs * sizeof(float));
            }
        }
    }
    args[0][1].counters = args[0][0].counters; /* shared counters: one after another, still */
    RF_CHECK(RF_HIP_CHECK(rf_inkling_loop_controllers(args[0], 3, nullptr)));
    expect_invalid(rf_inkling_loop_controllers(args[0], RF_INKLING_CONTROLLERS_MAX + 1, nullptr));
    for (uint32_t r = 0; r < 2; r++) {
        for (uint32_t c = 0; c < 3; c++) {
            for (uint32_t k = 0; k < 3; k++) {
                release(buf[r][c][k]);
            }
        }
    }
    void *all[] = {cur, message, w, norm_weight, counters};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(controllers_in_one_launch_are_each_alone)
{
    require_gpu();
    check_controllers(1, true);
    check_controllers(5, true);
    check_controllers(8, false);
}

/* A batch of convolutions against one token at a time, then rollback to each prefix (with a
 * backup: up to RF_BATCH_MAX tokens). */
static void check_conv(bool taps, bool add, uint32_t tokens)
{
    const bool keep = tokens <= RF_BATCH_MAX;
    const uint32_t heads = 4;
    const uint32_t channels = 512;
    float *x = random_device((size_t)tokens * channels, 1, 2.0f);
    float *weight = random_device((size_t)channels * 4, 2, 0.5f);
    float *tap = taps ? random_device((size_t)tokens * heads * 4, 3, 0.5f) : nullptr;
    float *base = random_device((size_t)tokens * channels, 4, 4.0f);
    float *history = random_device((size_t)channels * 3, 5, 2.0f);
    float *start = device_alloc((size_t)channels * 3 * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        hipMemcpy(start, history, (size_t)channels * 3 * sizeof(float), hipMemcpyDeviceToDevice)));
    float *backup = device_alloc((size_t)channels * RF_INKLING_CONV_BACKUP * sizeof(float));
    float *y = device_alloc((size_t)tokens * channels * sizeof(float));
    float *sum = device_alloc((size_t)tokens * channels * sizeof(float));
    const struct rf_inkling_conv_args batch = {.x = x,
                                               .weight = weight,
                                               .taps = tap,
                                               .heads = heads,
                                               .history = history,
                                               .backup = keep ? backup : nullptr,
                                               .channels = channels,
                                               .inv_scale = 1.0f / 3.0f,
                                               .y = y,
                                               .base = add ? base : nullptr,
                                               .sum = add ? sum : nullptr,
                                               .tokens = tokens};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&batch, nullptr)));

    /* one at a time, from the same start; the history after each token kept */
    float *h = device_alloc((size_t)channels * 3 * sizeof(float));
    float *after = device_alloc((size_t)(tokens + 1) * channels * 3 * sizeof(float));
    float *y1 = device_alloc(channels * sizeof(float));
    float *sum1 = device_alloc(channels * sizeof(float));
    const size_t h_bytes = (size_t)channels * 3 * sizeof(float);
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(h, start, h_bytes, hipMemcpyDeviceToDevice)));
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(after, start, h_bytes, hipMemcpyDeviceToDevice)));
    for (uint32_t t = 0; t < tokens; t++) {
        const struct rf_inkling_conv_args one = {
            .x = x + (size_t)t * channels,
            .weight = weight,
            .taps = taps ? tap + (size_t)t * heads * 4 : nullptr,
            .heads = heads,
            .history = h,
            .channels = channels,
            .inv_scale = 1.0f / 3.0f,
            .y = y1,
            .base = add ? base + (size_t)t * channels : nullptr,
            .sum = add ? sum1 : nullptr};
        RF_CHECK(RF_HIP_CHECK(rf_inkling_short_conv(&one, nullptr)));
        same_bits("conv", t, y + (size_t)t * channels, y1, channels * sizeof(float));
        if (add) {
            same_bits("conv + add", t, sum + (size_t)t * channels, sum1, channels * sizeof(float));
        }
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(after + (size_t)(t + 1) * channels * 3, h, h_bytes,
                                        hipMemcpyDeviceToDevice)));
    }
    same_bits("history after the batch", tokens, history, h, h_bytes);
    for (uint32_t accepted = 0; keep && accepted <= tokens; accepted++) {
        RF_CHECK(
            RF_HIP_CHECK(rf_inkling_conv_rollback(history, backup, channels, accepted, nullptr)));
        same_bits("rolled back history", accepted, history, after + (size_t)accepted * channels * 3,
                  h_bytes);
    }
    if (keep) { /* a backup holds at most a batch */
        struct rf_inkling_conv_args more = batch;
        more.tokens = RF_BATCH_MAX + 1;
        expect_invalid(rf_inkling_short_conv(&more, nullptr));
    } else { /* more than a batch goes in parallel: not in place */
        struct rf_inkling_conv_args in_place = batch;
        in_place.y = x;
        expect_invalid(rf_inkling_short_conv(&in_place, nullptr));
    }
    void *all[] = {x, weight, tap, base, history, start, backup, y, sum, h, after, y1, sum1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(convolution_gives_each_token_its_own_bits_and_rolls_back)
{
    require_gpu();
    check_conv(false, false, 7);
    check_conv(true, false, 7);
    check_conv(false, true, 7);
    check_conv(true, false, 3 * RF_BATCH_MAX + 2); /* no backup: any number of tokens */
    check_conv(false, true, 3 * RF_BATCH_MAX + 2);
}

enum : uint32_t {
    HEADS = 6,
    HEADS_KV = 2,
    D = RF_INKLING_HEAD_DIM,
    REL = 16
};

/* A batch of attention prep against one token at a time (in place, inline tau), the batch in
 * place too or out of place with a device tau per token. */
static void check_prep(uint32_t tokens, bool out_of_place)
{
    const size_t q_n = (size_t)HEADS * D;
    const size_t kv_n = (size_t)HEADS_KV * D;
    const size_t rel_n = (size_t)HEADS * REL;
    float *q = random_device(tokens * q_n, 1, 8.0f);
    float *k = random_device(tokens * kv_n, 2, 8.0f);
    float *v = random_device(tokens * kv_n, 3, 8.0f);
    float *rel = random_device(tokens * rel_n, 4, 8.0f);
    float *k_taps = random_device((size_t)tokens * HEADS_KV * 4, 5, 0.5f);
    float *v_taps = random_device((size_t)tokens * HEADS_KV * 4, 6, 0.5f);
    float *k_hist = random_device(kv_n * 3, 7, 2.0f);
    float *v_hist = random_device(kv_n * 3, 8, 2.0f);
    float *q_scale = random_device(q_n, 9, 2.0f);
    float *rel_scale = random_device(rel_n, 10, 2.0f);
    float *k_conv = random_device(kv_n * 4, 11, 0.5f);
    float *v_conv = random_device(kv_n * 4, 12, 0.5f);
    uint16_t *k_cache = device_alloc(tokens * kv_n * sizeof(uint16_t));
    uint16_t *v_cache = device_alloc(tokens * kv_n * sizeof(uint16_t));
    float *k_out = device_alloc(tokens * kv_n * sizeof(float));
    float *v_out = device_alloc(tokens * kv_n * sizeof(float));
    float host_tau[64] = {0};
    for (uint32_t t = 0; t < tokens && t < 64; t++) {
        host_tau[t] = 1.0f + 0.1f * (float)t;
    }
    float *tau = device_alloc(64 * sizeof(float));
    upload_to(tau, host_tau, 64 * sizeof(float));
    /* the one-token copies, run first: an in-place batch overwrites its inputs */
    float *q1 = device_alloc(tokens * q_n * sizeof(float));
    float *k1 = device_alloc(tokens * kv_n * sizeof(float));
    float *v1 = device_alloc(tokens * kv_n * sizeof(float));
    float *rel1 = device_alloc(tokens * rel_n * sizeof(float));
    float *k_hist1 = device_alloc(kv_n * 3 * sizeof(float));
    float *v_hist1 = device_alloc(kv_n * 3 * sizeof(float));
    uint16_t *k_cache1 = device_alloc(tokens * kv_n * sizeof(uint16_t));
    uint16_t *v_cache1 = device_alloc(tokens * kv_n * sizeof(uint16_t));
    const struct {
        void *to;
        const void *from;
        size_t bytes;
    } copies[] = {{q1, q, tokens * q_n * 4},    {k1, k, tokens * kv_n * 4},
                  {v1, v, tokens * kv_n * 4},   {rel1, rel, tokens * rel_n * 4},
                  {k_hist1, k_hist, kv_n * 12}, {v_hist1, v_hist, kv_n * 12}};
    for (size_t i = 0; i < sizeof copies / sizeof copies[0]; i++) {
        RF_CHECK(RF_HIP_CHECK(
            hipMemcpy(copies[i].to, copies[i].from, copies[i].bytes, hipMemcpyDeviceToDevice)));
    }
    struct rf_inkling_attention_prep_args a = {.q_scale = q_scale,
                                               .k_conv = k_conv,
                                               .v_conv = v_conv,
                                               .rel_scale = rel_scale,
                                               .heads = HEADS,
                                               .heads_kv = HEADS_KV,
                                               .n_rel = REL,
                                               .qk_threshold = 3.5f,
                                               .rel_threshold = 2.0f,
                                               .conv_scale = 1.0f / 3.0f,
                                               .v_eps = 1e-6f};
    for (uint32_t t = 0; t < tokens; t++) {
        struct rf_inkling_attention_prep_args one = a;
        one.q = q1 + t * q_n;
        one.k = k1 + t * kv_n;
        one.v = v1 + t * kv_n;
        one.rel = rel1 + t * rel_n;
        one.k_taps = k_taps + (size_t)t * HEADS_KV * 4;
        one.v_taps = v_taps + (size_t)t * HEADS_KV * 4;
        one.k_history = k_hist1;
        one.v_history = v_hist1;
        one.k_cache = k_cache1 + t * kv_n;
        one.v_cache = v_cache1 + t * kv_n;
        one.tau[0] = host_tau[t];
        RF_CHECK(RF_HIP_CHECK(rf_inkling_attention_prep(&one, nullptr)));
    }
    for (uint32_t t = 0; t < tokens && t < RF_BATCH_MAX; t++) {
        a.tau[t] = host_tau[t];
    }
    a.q = q;
    a.k = out_of_place ? k_out : k;
    a.v = out_of_place ? v_out : v;
    a.k_in = out_of_place ? k : nullptr;
    a.v_in = out_of_place ? v : nullptr;
    a.tau_tokens = out_of_place ? tau : nullptr;
    a.rel = rel;
    a.k_taps = k_taps;
    a.v_taps = v_taps;
    a.k_history = k_hist;
    a.v_history = v_hist;
    a.k_cache = k_cache;
    a.v_cache = v_cache;
    a.tokens = tokens;
    RF_CHECK(RF_HIP_CHECK(rf_inkling_attention_prep(&a, nullptr)));
    same_bits("prep q", tokens, q, q1, tokens * q_n * sizeof(float));
    same_bits("prep k", tokens, a.k, k1, tokens * kv_n * sizeof(float));
    same_bits("prep v", tokens, a.v, v1, tokens * kv_n * sizeof(float));
    same_bits("prep rel", tokens, rel, rel1, tokens * rel_n * sizeof(float));
    same_bits("prep k history", tokens, k_hist, k_hist1, kv_n * 3 * sizeof(float));
    same_bits("prep v history", tokens, v_hist, v_hist1, kv_n * 3 * sizeof(float));
    same_bits("prep k cache", tokens, k_cache, k_cache1, tokens * kv_n * sizeof(uint16_t));
    same_bits("prep v cache", tokens, v_cache, v_cache1, tokens * kv_n * sizeof(uint16_t));
    struct rf_inkling_attention_prep_args bad = a;
    bad.tokens = (out_of_place ? RF_TOKENS_MAX : RF_BATCH_MAX) + 1;
    expect_invalid(rf_inkling_attention_prep(&bad, nullptr));
    if (out_of_place) {
        bad = a;
        bad.v_in = nullptr; /* both or neither */
        expect_invalid(rf_inkling_attention_prep(&bad, nullptr));
        bad = a;
        bad.k_backup = k_out; /* no rollback out of place */
        expect_invalid(rf_inkling_attention_prep(&bad, nullptr));
    }
    if (tokens > RF_BATCH_MAX) {
        bad = a;
        bad.tau_tokens = nullptr; /* more than a batch needs tau per token */
        expect_invalid(rf_inkling_attention_prep(&bad, nullptr));
    }
    void *all[] = {q,         k,      v,      rel,     k_taps,  v_taps,   k_hist,  v_hist, q_scale,
                   rel_scale, k_conv, v_conv, k_cache, v_cache, k_out,    v_out,   tau,    q1,
                   k1,        v1,     rel1,   k_hist1, v_hist1, k_cache1, v_cache1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(attention_prep_gives_each_token_its_own_bits)
{
    require_gpu();
    check_prep(5, false);
    check_prep(5, true);
    check_prep(2, true);                    /* fewer tokens than the history */
    check_prep(4 * RF_BATCH_MAX + 3, true); /* chunks side by side */
}

/* rf_inkling_attention's scratch and counters, for up to `keys` keys and a batch. */
struct attention_scratch {
    float *floats;
    size_t n;
    uint32_t *counters;
};

static struct attention_scratch attention_scratch(uint32_t n_head, uint32_t n_head_kv,
                                                  uint32_t keys, uint32_t queries)
{
    struct attention_scratch s = {.n = rf_inkling_attention_scratch(n_head, keys, queries)};
    void *floats = nullptr;
    void *counters = nullptr;
    const size_t n_counters = (size_t)RF_INKLING_ATTENTION_GROUPS * n_head_kv;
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

struct attention_case {
    uint32_t window;
    bool gate;
    bool ring;
    bool tier; /* two-tier: each query takes its old keys by random scores */
    uint32_t queries;
    uint32_t keys;        /* the first query's */
    uint32_t scratch_for; /* the scratch holds this many queries' partials */
};

/* Two-tier thresholds for scores in [-1, 1): query i takes all, about half, a few or hardly any
 * of its old keys, by i % 4. */
static uint32_t *tier_thresholds(size_t heads)
{
    const float levels[4] = {-2.0f, 0.0f, 0.9f, 0.995f};
    uint32_t *host = calloc(heads, sizeof *host);
    if (host == nullptr) {
        abort();
    }
    for (size_t i = 0; i < heads; i++) {
        host[i] = i % 4 == 0 ? 0U : rf_inkling_tier_order(levels[i % 4]);
    }
    uint32_t *threshold = device_alloc(heads * sizeof *threshold);
    upload_to(threshold, host, heads * sizeof *host);
    free(host);
    return threshold;
}

/* Query t of a batch sees n_keys + t keys, as if it came alone after the ones before it. */
static void check_attention(struct attention_case c)
{
    const uint32_t window = c.window;
    const bool with_gate = c.gate;
    const bool ring = c.ring;
    const uint32_t queries = c.queries;
    const uint32_t keys = c.keys;
    const uint32_t total = keys + queries - 1;
    const size_t q_n = (size_t)HEADS * D;
    const size_t kv_n = (size_t)HEADS_KV * D;
    uint16_t *host_cache[2] = {malloc(total * kv_n * sizeof(uint16_t)),
                               malloc(total * kv_n * sizeof(uint16_t))};
    if (host_cache[0] == nullptr || host_cache[1] == nullptr) {
        RF_CHECK(false);
        free(host_cache[0]);
        free(host_cache[1]);
        return;
    }
    uint64_t state = 99;
    for (size_t h = 0; h < 2; h++) {
        for (size_t i = 0; i < total * kv_n; i++) {
            const float value =
                (float)((double)(splitmix64(&state) >> 11) / 9007199254740992.0 - 0.5);
            _Float16 x = (_Float16)value;
            memcpy(&host_cache[h][i], &x, sizeof x);
        }
    }
    /* a ring of just the window and the batch: position p in row p % rows */
    const uint32_t rows = ring ? window + queries - 1 : total;
    uint16_t *k_cache = device_alloc(rows * kv_n * sizeof(uint16_t));
    uint16_t *v_cache = device_alloc(rows * kv_n * sizeof(uint16_t));
    for (uint32_t p = 0; p < total; p++) {
        const size_t row = (size_t)(p % rows) * kv_n;
        upload_to(k_cache + row, host_cache[0] + (size_t)p * kv_n, kv_n * sizeof(uint16_t));
        upload_to(v_cache + row, host_cache[1] + (size_t)p * kv_n, kv_n * sizeof(uint16_t));
    }
    struct attention_scratch scratch = attention_scratch(HEADS, HEADS_KV, total, c.scratch_for);
    float *q = random_device(queries * q_n, 1, 1.0f);
    float *rel = random_device((size_t)queries * HEADS * REL, 2, 1.0f);
    float *rel_bias = random_device((size_t)8 * REL, 3, 1.0f);
    float *sink = random_device((size_t)queries * HEADS, 4, 1.0f);
    float *gate = random_device(queries * q_n, 5, 2.0f);
    float *out = device_alloc(queries * q_n * sizeof(float));
    float *gated = device_alloc(queries * q_n * sizeof(float));
    float *one = device_alloc(q_n * sizeof(float));
    float *gated1 = device_alloc(q_n * sizeof(float));
    /* two-tier: lists of every length, rounds of them past 256 */
    const size_t stride = total;
    const size_t heads = (size_t)queries * HEADS;
    float *scores = c.tier ? random_device(heads * stride, 6, 1.0f) : nullptr;
    uint32_t *threshold = c.tier ? tier_thresholds(heads) : nullptr;
    struct rf_inkling_attention_args a = {.q = q,
                                          .k_cache = k_cache,
                                          .v_cache = v_cache,
                                          .n_keys = keys,
                                          .n_head = HEADS,
                                          .n_head_kv = HEADS_KV,
                                          .window = window,
                                          .rel_bias = rel_bias,
                                          .rel = rel,
                                          .n_rel = REL,
                                          .extent = 8,
                                          .sink = sink,
                                          .scale = 0.088f,
                                          .out = out,
                                          .gate = with_gate ? gate : nullptr,
                                          .gated = with_gate ? gated : nullptr,
                                          .n_queries = queries,
                                          .ring = ring ? rows : 0,
                                          .scratch = scratch.floats,
                                          .scratch_floats = scratch.n,
                                          .counters = scratch.counters,
                                          .scores = scores,
                                          .scores_stride = stride,
                                          .threshold = threshold,
                                          .recent = c.tier ? 64 : 0};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_attention(&a, nullptr)));
    for (uint32_t t = 0; t < queries; t++) {
        struct rf_inkling_attention_args alone = a;
        alone.q = q + t * q_n;
        alone.rel = rel + (size_t)t * HEADS * REL;
        alone.sink = sink + (size_t)t * HEADS;
        alone.gate = with_gate ? gate + t * q_n : nullptr;
        alone.gated = with_gate ? gated1 : nullptr;
        alone.n_keys = keys + t;
        alone.out = one;
        alone.n_queries = 0;
        if (c.tier) {
            alone.scores = scores + (size_t)t * HEADS * stride;
            alone.threshold = threshold + (size_t)t * HEADS;
        }
        RF_CHECK(RF_HIP_CHECK(rf_inkling_attention(&alone, nullptr)));
        same_bits("attention", t, out + t * q_n, one, q_n * sizeof(float));
        if (with_gate) {
            same_bits("gated attention", t, gated + t * q_n, gated1, q_n * sizeof(float));
        }
    }
    if (c.tier) {
        release(scores);
        release(threshold);
    }
    if (ring) { /* one more query would overwrite a key the first still needs */
        a.n_queries = queries + 1;
        expect_invalid(rf_inkling_attention(&a, nullptr));
    }
    a.n_queries = RF_TOKENS_MAX + 1;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    a.n_queries = 2;
    a.n_keys = RF_INKLING_ATTENTION_MAX_KEYS;
    expect_invalid(rf_inkling_attention(&a, nullptr));
    free(host_cache[0]);
    free(host_cache[1]);
    void *all[] = {k_cache, v_cache, q, rel, rel_bias, sink, gate, out, gated, one, gated1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
    attention_scratch_free(&scratch);
}

RF_TEST(attention_gives_each_query_its_own_bits)
{
    require_gpu();
    const uint32_t b = RF_BATCH_MAX;
    const struct attention_case cases[] = {
        {.window = 0, .queries = 6, .keys = 40, .scratch_for = b},
        /* a sliding window that starts inside the batch */
        {.window = 16, .gate = true, .queries = 6, .keys = 40, .scratch_for = b},
        /* the same window in a ring that just holds it */
        {.window = 16, .gate = true, .ring = true, .queries = 6, .keys = 40, .scratch_for = b},
        /* more than a batch: groups of 8 side by side and the rest; with scratch for one
         * group a launch, then for all of them in one */
        {.window = 0, .gate = true, .queries = 4 * b + 5, .keys = 700, .scratch_for = b},
        {.window = 0, .queries = 4 * b + 5, .keys = 700, .scratch_for = 4 * b + 5},
        {.window = 300,
         .gate = true,
         .ring = true,
         .queries = 3 * b,
         .keys = 500,
         .scratch_for = 2 * b},
        {.window = 0, .queries = 2 * b + 1, .keys = 3, .scratch_for = b}, /* a single chunk */
        /* alone, enough chunks (130 workgroups) that a token loads its values early */
        {.window = 0, .gate = true, .queries = 3, .keys = 16400, .scratch_for = b},
        {.window = 16300, .ring = true, .queries = 3, .keys = 16450, .scratch_for = b},
        /* two-tier: the old keys by the sparse kernel, 2048 a workgroup (here 2, the second
         * with 1 and 3 chunks), the rest by the chunks */
        {.tier = true, .queries = 3, .keys = 2400, .scratch_for = b},
        {.tier = true, .gate = true, .queries = 6, .keys = 3000, .scratch_for = b},
        {.tier = true, .queries = 8, .keys = 4700, .scratch_for = b},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        check_attention(cases[i]);
    }
}

RF_TEST(router_gives_each_token_its_own_bits_and_groups_the_picks)
{
    require_gpu();
    enum : uint32_t {
        E = 128,
        K = 512,
        TOKENS = 5
    };
    const uint32_t used = 8;
    float *w = random_device((size_t)E * K, 1, 0.05f);
    float *bias = random_device(E, 2, 0.1f);
    const size_t stride = K + PAD;
    float *x = random_device(TOKENS * stride, 3, 1.0f);
    float *logits = device_alloc((size_t)TOKENS * E * sizeof(float));
    float *probs = device_alloc((size_t)TOKENS * E * sizeof(float));
    int32_t *ids = device_alloc((size_t)TOKENS * used * sizeof(int32_t));
    float *norm = device_alloc((size_t)TOKENS * used * sizeof(float));
    float *scaled = device_alloc((size_t)TOKENS * used * sizeof(float));
    uint32_t *counter = device_alloc(sizeof(uint32_t));
    struct rf_moe_groups *groups = device_alloc(sizeof *groups);
    struct rf_moe_groups *groups1 = device_alloc(sizeof *groups1);
    const struct rf_inkling_router_f32_args a = {.weights = w,
                                                 .x = x,
                                                 .k = K,
                                                 .bias = bias,
                                                 .n_expert = E,
                                                 .n_used = used,
                                                 .scale = 2.5f,
                                                 .logits = logits,
                                                 .probs = probs,
                                                 .ids = ids,
                                                 .norm = norm,
                                                 .scaled = scaled,
                                                 .counter = counter,
                                                 .tokens = TOKENS,
                                                 .x_stride = stride,
                                                 .groups = groups};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&a, nullptr)));
    /* the separate router over the batch's logits, and the grouping on its own */
    int32_t *ids1 = device_alloc((size_t)TOKENS * used * sizeof(int32_t));
    float *norm1 = device_alloc((size_t)TOKENS * used * sizeof(float));
    RF_CHECK(RF_HIP_CHECK(
        rf_inkling_router(logits, bias, E, used, TOKENS, nullptr, ids1, norm1, nullptr)));
    RF_CHECK(RF_HIP_CHECK(rf_moe_group(ids, TOKENS * used, groups1, nullptr)));
    same_bits("router ids", 0, ids1, ids, (size_t)TOKENS * used * sizeof(int32_t));
    same_bits("router norm", 0, norm1, norm, (size_t)TOKENS * used * sizeof(float));
    same_bits("groups", 0, groups1, groups, sizeof *groups);
    float *one = device_alloc((size_t)E * sizeof(float));
    float *scaled1 = device_alloc(used * sizeof(float));
    for (uint32_t t = 0; t < TOKENS; t++) {
        struct rf_inkling_router_f32_args alone = a;
        alone.x = x + t * stride;
        alone.tokens = 1;
        alone.x_stride = 0;
        alone.logits = one;
        alone.probs = nullptr;
        alone.ids = ids1;
        alone.norm = norm1;
        alone.scaled = scaled1;
        alone.groups = nullptr;
        RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&alone, nullptr)));
        same_bits("router logits", t, logits + (size_t)t * E, one, E * sizeof(float));
        same_bits("router ids", t, ids + (size_t)t * used, ids1, used * sizeof(int32_t));
        same_bits("router scaled", t, scaled + (size_t)t * used, scaled1, used * sizeof(float));
    }
    uint32_t left = 1;
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(&left, counter, sizeof left, hipMemcpyDeviceToHost)));
    RF_CHECK_UINT_EQ(left, 0);
    struct rf_inkling_router_f32_args too_many = a;
    too_many.tokens = RF_BATCH_MAX + 1;
    expect_invalid(rf_inkling_router_f32(&too_many, nullptr));
    void *all[] = {w,       bias,   x,       logits, probs, ids, norm,   scaled,
                   counter, groups, groups1, ids1,   norm1, one, scaled1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* Every expert with a twin (the same row, no bias), so the picks tie: a batch, which picks a
 * wave per token, and a token alone, which counts ranks, must break the ties alike (the lower
 * index first). */
RF_TEST(router_breaks_ties_in_a_batch_as_alone)
{
    require_gpu();
    enum : uint32_t {
        E = 128,
        K = 512,
        TOKENS = 5,
        PICKED = 8
    };
    float *w = random_device((size_t)E * K, 4, 0.05f);
    for (uint32_t e = 1; e < E; e += 2) {
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(w + (size_t)e * K, w + (size_t)(e - 1) * K,
                                        K * sizeof(float), hipMemcpyDeviceToDevice)));
    }
    float *x = random_device((size_t)TOKENS * K, 5, 1.0f);
    float *logits = device_alloc((size_t)TOKENS * E * sizeof(float));
    int32_t *ids = device_alloc((size_t)TOKENS * PICKED * sizeof(int32_t));
    float *norm = device_alloc((size_t)TOKENS * PICKED * sizeof(float));
    float *scaled = device_alloc((size_t)TOKENS * PICKED * sizeof(float));
    uint32_t *counter = device_alloc(sizeof(uint32_t));
    int32_t *ids1 = device_alloc(PICKED * sizeof(int32_t));
    const struct rf_inkling_router_f32_args a = {.weights = w,
                                                 .x = x,
                                                 .k = K,
                                                 .n_expert = E,
                                                 .n_used = PICKED,
                                                 .scale = 1.0f,
                                                 .logits = logits,
                                                 .ids = ids,
                                                 .norm = norm,
                                                 .scaled = scaled,
                                                 .counter = counter,
                                                 .tokens = TOKENS};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&a, nullptr)));
    int32_t host[TOKENS * PICKED];
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(host, ids, sizeof host, hipMemcpyDeviceToHost)));
    for (uint32_t t = 0; t < TOKENS; t++) {
        const int32_t *mine = host + (size_t)t * PICKED; /* the best pair first */
        RF_CHECK(mine[0] % 2 == 0 && mine[1] == mine[0] + 1);
        struct rf_inkling_router_f32_args alone = a;
        alone.x = x + (size_t)t * K;
        alone.tokens = 1;
        alone.ids = ids1;
        RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&alone, nullptr)));
        same_bits("tied router ids", t, ids + (size_t)t * PICKED, ids1, PICKED * sizeof(int32_t));
    }
    void *all[] = {w, x, logits, ids, norm, scaled, counter, ids1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

/* Without groups, more than a batch: workgroup rows of 8 tokens, a counter each. */
RF_TEST(router_takes_any_number_of_tokens_without_groups)
{
    require_gpu();
    enum : uint32_t {
        E = 128,
        K = 512,
        TOKENS = 2 * RF_BATCH_MAX + 3,
        CHUNKS = 3,
        PICKED = 8
    };
    float *w = random_device((size_t)E * K, 1, 0.05f);
    float *bias = random_device(E, 2, 0.1f);
    float *x = random_device((size_t)TOKENS * K, 3, 1.0f);
    float *logits = device_alloc((size_t)TOKENS * E * sizeof(float));
    int32_t *ids = device_alloc((size_t)TOKENS * PICKED * sizeof(int32_t));
    float *norm = device_alloc((size_t)TOKENS * PICKED * sizeof(float));
    float *scaled = device_alloc((size_t)TOKENS * PICKED * sizeof(float));
    uint32_t *counter = device_alloc(CHUNKS * sizeof(uint32_t));
    const struct rf_inkling_router_f32_args a = {.weights = w,
                                                 .x = x,
                                                 .k = K,
                                                 .bias = bias,
                                                 .n_expert = E,
                                                 .n_used = PICKED,
                                                 .scale = 2.5f,
                                                 .logits = logits,
                                                 .ids = ids,
                                                 .norm = norm,
                                                 .scaled = scaled,
                                                 .counter = counter,
                                                 .tokens = TOKENS};
    RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&a, nullptr)));
    float *one = device_alloc((size_t)E * sizeof(float));
    int32_t *ids1 = device_alloc(PICKED * sizeof(int32_t));
    float *norm1 = device_alloc(PICKED * sizeof(float));
    float *scaled1 = device_alloc(PICKED * sizeof(float));
    for (uint32_t t = 0; t < TOKENS; t++) {
        struct rf_inkling_router_f32_args alone = a;
        alone.x = x + (size_t)t * K;
        alone.tokens = 1;
        alone.logits = one;
        alone.ids = ids1;
        alone.norm = norm1;
        alone.scaled = scaled1;
        RF_CHECK(RF_HIP_CHECK(rf_inkling_router_f32(&alone, nullptr)));
        same_bits("router logits", t, logits + (size_t)t * E, one, E * sizeof(float));
        same_bits("router ids", t, ids + (size_t)t * PICKED, ids1, PICKED * sizeof(int32_t));
        same_bits("router scaled", t, scaled + (size_t)t * PICKED, scaled1, PICKED * sizeof(float));
    }
    uint32_t left[CHUNKS] = {1, 1, 1};
    RF_CHECK(RF_HIP_CHECK(hipMemcpy(left, counter, sizeof left, hipMemcpyDeviceToHost)));
    for (uint32_t c = 0; c < CHUNKS; c++) {
        RF_CHECK_UINT_EQ(left[c], 0);
    }
    struct rf_inkling_router_f32_args too_many = a;
    too_many.tokens = RF_TOKENS_MAX + 1;
    expect_invalid(rf_inkling_router_f32(&too_many, nullptr));
    void *all[] = {w, bias, x, logits, ids, norm, scaled, counter, one, ids1, norm1, scaled1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) {
        release(all[i]);
    }
}

RF_TEST(argmax_takes_the_first_of_the_largest)
{
    require_gpu();
    enum : uint32_t {
        ROWS = 5,
        COLS = 70001, /* not a multiple of anything */
        STRIDE = 70016
    };
    float *host = malloc((size_t)ROWS * STRIDE * sizeof *host);
    if (host == nullptr) {
        abort();
    }
    uint64_t state = 7;
    for (size_t i = 0; i < (size_t)ROWS * STRIDE; i++) {
        host[i] = (float)((double)(splitmix64(&state) >> 11) / 9007199254740992.0);
    }
    const uint32_t at[ROWS][2] = {{0, 5}, {69999, 70000}, {12345, 12345}, {3, 40000}, {70000, 1}};
    for (uint32_t r = 0; r < ROWS; r++) {
        host[(size_t)r * STRIDE + at[r][0]] = 2.0f;
        host[(size_t)r * STRIDE + at[r][1]] = 2.0f; /* a tie: the lower index wins */
        host[(size_t)r * STRIDE + COLS] = 9.0f;     /* past n: not looked at */
    }
    host[(size_t)3 * STRIDE + 7] = NAN; /* passed over */
    float *x = device_alloc((size_t)ROWS * STRIDE * sizeof *host);
    upload_to(x, host, (size_t)ROWS * STRIDE * sizeof *host);
    int32_t *out = device_alloc(ROWS * sizeof(int32_t));
    int32_t got[ROWS] = {0};
    if (RF_CHECK(RF_HIP_CHECK(rf_argmax_rows(x, ROWS, COLS, STRIDE, out, nullptr))) &&
        RF_CHECK(RF_HIP_CHECK(hipMemcpy(got, out, sizeof got, hipMemcpyDeviceToHost)))) {
        for (uint32_t r = 0; r < ROWS; r++) {
            const uint32_t want = at[r][0] < at[r][1] ? at[r][0] : at[r][1];
            RF_CHECK_INT_EQ(got[r], (int32_t)want);
        }
    }
    expect_invalid(rf_argmax_rows(x, 65, COLS, STRIDE, out, nullptr));
    expect_invalid(rf_argmax_rows(x, 1, 0, STRIDE, out, nullptr));
    RF_CHECK(rf_argmax_rows(x, 0, COLS, STRIDE, out, nullptr) == hipSuccess);
    release(out);
    release(x);
    free(host);
}

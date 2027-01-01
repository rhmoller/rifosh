/*
 * Decode- and prefill-shaped benchmark of Qwen4's kernels (rf_qwen4_ops.h, rf_kernels.h), on
 * weights the size and format of Qwen4-35B-A3B's Q4_K_M file.
 *
 *   bench_qwen4 [--tokens N] [--json]
 *
 * Each part replays one token's (or one pass's) calls back to back on one stream, as the
 * forward pass makes them, so its time includes the gaps between launches:
 *
 *   hc            the 81 hyper-connection mixers of a token: the norm (rf_qwen4_hc_post_norm),
 *                 the BF16 down product (260 rows of 8192) and rf_qwen4_hc_up (8192 rows of
 *                 256), each mixer with its own weights: 653 MiB a token
 *   moe           the 40 MoE blocks of a token: the router (BF16, as the model keeps the
 *                 files' F32), the top 8 of 256 experts, their
 *                 and the shared expert's gate and up (Q4_K) and down (Q6_K on half the layers,
 *                 Q4_K on the rest), and the weighted sum: 694 MiB a token
 *   moe_batch4    the same for a pass of 4 tokens, as a round of 3 drafts is checked (each
 *                 token with its own experts: text shares more)
 *   prefill_hc_down  the mixers' down products of a 512-token pass, on the matrix
 *                 instructions (rf_to_f16, rf_gemm_bf16 in 16 parts)
 *   prefill_q4_k  a pass's 30 DeltaNet input products (12288 rows of 2048, Q4_K), 512 tokens
 *   dense_q4_k    the same 30 products for one decoded token (rf_matvec_q4_k_segments_tokens): the
 *                 dense Q4_K rows of 8 blocks, as most of a token's are
 *   dense_q4_k_batch4  the same for a pass of 4 tokens (rf_matvec_q4_k_segments_tokens)
 *
 * The experts come from 8 layers' worth of weights (4.2 GB), visited in turn, the mixers' from
 * all 81. Reports time per token or pass and, for the decode parts, effective read bandwidth
 * against the ~240 GB/s of bench_bandwidth.
 *
 * Quantized and BF16 weights are random bytes: the kernels' speed does not depend on them,
 * and their correctness is tested in tests/gpu/test_qwen4_ops.c. The router's weights and the
 * inputs are small random floats, so that the experts picked are real ones.
 */

#include "membench_kernels.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_quant.h"
#include "rf_qwen4.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = RF_QWEN4_HIDDEN,
    HC = RF_QWEN4_HC,
    WIDTH = RF_QWEN4_HC_WIDTH,
    RANK = RF_QWEN4_HC_RANK,
    DOWN_ROWS = RANK + HC,
    MIXERS = 2 * RF_QWEN4_LAYERS + 1,
    EXPERTS = RF_QWEN4_EXPERTS,
    USED = RF_QWEN4_EXPERTS_USED,
    FF = RF_QWEN4_EXPERT_FF,
    LAYERS = RF_QWEN4_LAYERS,
    POOL = 8,      /* layers of expert weights held */
    BATCH = 4,     /* tokens of the batched part */
    INPUTS = 64,   /* token inputs to pick from */
    PREFILL = 512, /* tokens of a prefill pass */
    PREFILL_SPLITS = 16,
    QKV_ROWS = RF_QWEN4_SSM_QKV + RF_QWEN4_SSM_INNER,
    QKV_POOL = 8,
    QKV_CALLS = 30,
    ATTN_LAYERS = 10,
    ATTN_HEADS = RF_QWEN4_HEADS,
    ATTN_KV_HEADS = RF_QWEN4_KV_HEADS,
    ATTN_DIM = RF_QWEN4_HEAD_DIM,
    ATTN_KV_LEN = 2048,
    QSA_CTX = 98304,
    QSA_BLOCKS = QSA_CTX / RF_QWEN4_KPOOL,
    IDX_HEADS = RF_QWEN4_INDEXER_HEADS,
    IDX_DIM = RF_QWEN4_INDEXER_DIM,
    MAX_TOKENS = 1000,
};

struct buffers {
    /* mixers */
    uint16_t *hc_down[MIXERS], *hc_up[MIXERS];
    float *norm, *res, *xn, *low, *gate, *mixed, *inject;
    /* MoE */
    uint8_t *e_gate[POOL], *e_up[POOL], *e_down[POOL];
    uint8_t *s_gate[POOL], *s_up[POOL], *s_down[POOL];
    uint16_t *router[POOL]; /* EXPERTS rows, then the shared expert's gate row */
    float *x;               /* INPUTS token inputs of HIDDEN */
    float *logits, *probs, *weights, *s_logit, *e_act, *s_act, *e_out, *s_out, *block;
    int32_t *ids;
    /* prefill */
    uint8_t *qkv[QKV_POOL];
    float *wide, *partial, *y; /* PREFILL inputs of WIDTH; the parts; PREFILL outputs */
    uint16_t *x16;
    /* attention + QSA (10 attention layers) */
    float *attn_q, *attn_out, *attn_part;
    uint16_t *kv_k_f16[ATTN_LAYERS], *kv_v_f16[ATTN_LAYERS];
    uint8_t *kv_k_q4[ATTN_LAYERS], *kv_v_q4[ATTN_LAYERS];
    float *idx_q, *idx_score;
    uint16_t *idx_k_f16[ATTN_LAYERS];
    int8_t *idx_k_i8[ATTN_LAYERS];
    float *idx_k_scale[ATTN_LAYERS];
    hipEvent_t start, stop;
};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static size_t quant_bytes(enum rf_qtype type, size_t rows, size_t k)
{
    return rows * (k / rf_qtype_block_weights(type)) * rf_qtype_block_bytes(type);
}

/* Half the layers keep their experts' down weights in Q6_K, as the file does. */
static enum rf_qtype down_type(int pool_layer)
{
    return pool_layer % 2 == 0 ? RF_Q6_K : RF_Q4_K;
}

/* Device memory of random bytes (rounded up to whole words). */
static bool random_bytes(void **out, size_t bytes, uint64_t seed)
{
    const size_t words = (bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t);
    return RF_HIP_CHECK(hipMalloc(out, words * sizeof(uint64_t))) &&
           RF_HIP_CHECK(rf_membench_launch_fill(*out, words, seed << 40, nullptr));
}

/* A float uniform in [-scale, scale). */
static float uniform(float scale, uint64_t *state)
{
    const double unit = (double)(splitmix64(state) >> 11) / 9007199254740992.0;
    return (float)((2.0 * unit - 1.0) * (double)scale);
}

/* Device memory of n floats: uniform in [-scale, scale), or zero for scale 0. */
static bool floats(float **p, size_t n, float scale, uint64_t *state)
{
    float *host = calloc(n > 0 ? n : 1, sizeof *host);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; scale > 0.0f && i < n; i++) {
        host[i] = uniform(scale, state);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)p, n * sizeof *host)) &&
                    RF_HIP_CHECK(hipMemcpy(*p, host, n * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

/* The same as BF16: each float's upper half. */
static bool bf16s(uint16_t **p, size_t n, float scale, uint64_t *state)
{
    uint16_t *host = calloc(n > 0 ? n : 1, sizeof *host);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        const float value = uniform(scale, state);
        uint32_t bits;
        memcpy(&bits, &value, sizeof bits);
        host[i] = (uint16_t)(bits >> 16);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)p, n * sizeof *host)) &&
                    RF_HIP_CHECK(hipMemcpy(*p, host, n * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool setup(struct buffers *b)
{
    uint64_t state = 0x71e4;
    bool ok = true;
    for (int m = 0; ok && m < MIXERS; m++) {
        const uint64_t seed = 1000 + (uint64_t)m * 2;
        ok = random_bytes((void **)&b->hc_down[m], (size_t)DOWN_ROWS * WIDTH * sizeof(uint16_t),
                          seed) &&
             random_bytes((void **)&b->hc_up[m], (size_t)WIDTH * RANK * sizeof(uint16_t), seed + 1);
    }
    for (int l = 0; ok && l < POOL; l++) {
        const enum rf_qtype dt = down_type(l);
        const uint64_t seed = 2000 + (uint64_t)l * 6;
        const size_t gate_up = quant_bytes(RF_Q4_K, FF, HIDDEN);
        const size_t down = quant_bytes(dt, HIDDEN, FF);
        ok = random_bytes((void **)&b->e_gate[l], EXPERTS * gate_up, seed) &&
             random_bytes((void **)&b->e_up[l], EXPERTS * gate_up, seed + 1) &&
             random_bytes((void **)&b->e_down[l], EXPERTS * down, seed + 2) &&
             random_bytes((void **)&b->s_gate[l], gate_up, seed + 3) &&
             random_bytes((void **)&b->s_up[l], gate_up, seed + 4) &&
             random_bytes((void **)&b->s_down[l], down, seed + 5) &&
             bf16s(&b->router[l], (size_t)(EXPERTS + 1) * HIDDEN, 0.05f, &state);
    }
    for (int q = 0; ok && q < QKV_POOL; q++) {
        ok = random_bytes((void **)&b->qkv[q], quant_bytes(RF_Q4_K, QKV_ROWS, HIDDEN),
                          3000 + (uint64_t)q);
    }
    for (int l = 0; ok && l < ATTN_LAYERS; l++) {
        const uint64_t seed = 4000 + (uint64_t)l * 7;
        const size_t f16_kv = (size_t)ATTN_KV_LEN * ATTN_KV_HEADS * ATTN_DIM * sizeof(uint16_t);
        const size_t q4_kv = (size_t)ATTN_KV_LEN * ATTN_KV_HEADS * RF_QWEN4_KV_Q4_HEAD_BYTES;
        ok = random_bytes((void **)&b->kv_k_f16[l], f16_kv, seed) &&
             random_bytes((void **)&b->kv_v_f16[l], f16_kv, seed + 1) &&
             random_bytes((void **)&b->kv_k_q4[l], q4_kv, seed + 2) &&
             random_bytes((void **)&b->kv_v_q4[l], q4_kv, seed + 3) &&
             random_bytes((void **)&b->idx_k_f16[l],
                          (size_t)QSA_BLOCKS * IDX_DIM * sizeof(uint16_t), seed + 4) &&
             random_bytes((void **)&b->idx_k_i8[l], (size_t)QSA_BLOCKS * IDX_DIM, seed + 5) &&
             floats(&b->idx_k_scale[l], QSA_BLOCKS, 0.1f, &state);
    }
    const size_t part_floats =
        rf_qwen4_attention_partial_floats(ATTN_HEADS, ATTN_DIM, BATCH, ATTN_KV_LEN + BATCH);
    return ok && floats(&b->norm, WIDTH, 1.0f, &state) &&
           floats(&b->attn_q, (size_t)BATCH * ATTN_HEADS * ATTN_DIM, 1.0f, &state) &&
           floats(&b->attn_out, (size_t)BATCH * ATTN_HEADS * ATTN_DIM, 0.0f, &state) &&
           floats(&b->attn_part, part_floats, 0.0f, &state) &&
           floats(&b->idx_q, (size_t)BATCH * IDX_HEADS * IDX_DIM, 1.0f, &state) &&
           floats(&b->idx_score, (size_t)BATCH * QSA_BLOCKS, 0.0f, &state) &&
           floats(&b->res, (size_t)WIDTH * BATCH, 1.0f, &state) &&
           floats(&b->xn, (size_t)WIDTH * BATCH, 0.0f, &state) &&
           floats(&b->low, (size_t)DOWN_ROWS * BATCH, 0.0f, &state) &&
           floats(&b->gate, (size_t)WIDTH * BATCH, 0.0f, &state) &&
           floats(&b->mixed, (size_t)HIDDEN * BATCH, 0.0f, &state) &&
           floats(&b->inject, (size_t)HC * BATCH, 0.0f, &state) &&
           floats(&b->x, (size_t)INPUTS * HIDDEN, 1.0f, &state) &&
           floats(&b->logits, (size_t)EXPERTS * BATCH, 0.0f, &state) &&
           floats(&b->probs, (size_t)EXPERTS * BATCH, 0.0f, &state) &&
           floats(&b->weights, (size_t)USED * BATCH, 0.0f, &state) &&
           floats(&b->s_logit, BATCH, 0.0f, &state) &&
           floats(&b->e_act, (size_t)USED * FF * BATCH, 0.0f, &state) &&
           floats(&b->s_act, (size_t)FF * BATCH, 0.0f, &state) &&
           floats(&b->e_out, (size_t)USED * HIDDEN * BATCH, 0.0f, &state) &&
           floats(&b->s_out, (size_t)HIDDEN * BATCH, 0.0f, &state) &&
           floats(&b->block, (size_t)HIDDEN * BATCH, 0.0f, &state) &&
           floats(&b->wide, (size_t)PREFILL * WIDTH, 1.0f, &state) &&
           floats(&b->partial, (size_t)PREFILL_SPLITS * PREFILL * DOWN_ROWS, 0.0f, &state) &&
           floats(&b->y, (size_t)PREFILL * QKV_ROWS, 0.0f, &state) &&
           RF_HIP_CHECK(hipMalloc((void **)&b->ids, (size_t)USED * BATCH * sizeof(int32_t))) &&
           RF_HIP_CHECK(hipMalloc((void **)&b->x16, (size_t)PREFILL * WIDTH * sizeof(uint16_t))) &&
           RF_HIP_CHECK(hipEventCreate(&b->start)) && RF_HIP_CHECK(hipEventCreate(&b->stop)) &&
           RF_HIP_CHECK(hipDeviceSynchronize());
}

/* A token's mixers (`tokens` of them a pass). */
static bool hc_token(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    for (int m = 0; m < MIXERS; m++) {
        const struct rf_qwen4_hc_post_norm_args pn = {.res = b->res,
                                                      .weight = b->norm,
                                                      .xn = b->xn,
                                                      .n = HIDDEN,
                                                      .hc = HC,
                                                      .tokens = tokens,
                                                      .eps = 1e-6f};
        const struct rf_qwen4_hc_up_args up = {.weights = b->hc_up[m],
                                               .down = b->low,
                                               .xn = b->xn,
                                               .inject = b->inject,
                                               .gate = b->gate,
                                               .mixed = b->mixed,
                                               .n = HIDDEN,
                                               .hc = HC,
                                               .rank = RANK,
                                               .n_inject = HC,
                                               .tokens = tokens};
        if (!RF_HIP_CHECK(rf_qwen4_hc_post_norm(&pn, nullptr)) ||
            !RF_HIP_CHECK(rf_qwen4_matvec_bf16(b->hc_down[m], DOWN_ROWS, WIDTH, b->xn, b->low,
                                               tokens, nullptr)) ||
            !RF_HIP_CHECK(rf_qwen4_hc_up(&up, nullptr))) {
            return false;
        }
    }
    return true;
}

/* A token's MoE blocks: layer l on the pool's layer l % POOL, with inputs of its own. */
static bool moe_token(const struct buffers *b, unsigned token, uint32_t tokens)
{
    for (int l = 0; l < LAYERS; l++) {
        const int p = l % POOL;
        const enum rf_qtype dt = down_type(p);
        const float *x = b->x + (((size_t)l * 5 + (size_t)token * 7) % (INPUTS - BATCH)) * HIDDEN;
        const struct rf_qwen4_gate_up_args gu = {.gate = b->e_gate[p],
                                                 .up = b->e_up[p],
                                                 .expert_stride = quant_bytes(RF_Q4_K, FF, HIDDEN),
                                                 .ids = b->ids,
                                                 .n_ids = tokens * USED,
                                                 .ids_per_x = USED,
                                                 .shared_gate = b->s_gate[p],
                                                 .shared_up = b->s_up[p],
                                                 .tokens = tokens,
                                                 .x = x,
                                                 .x_stride = HIDDEN,
                                                 .ff = FF,
                                                 .k = HIDDEN,
                                                 .e_act = b->e_act,
                                                 .s_act = b->s_act};
        const struct rf_qwen4_down_args dn = {.weights = b->e_down[p],
                                              .expert_stride = quant_bytes(dt, HIDDEN, FF),
                                              .ids = b->ids,
                                              .n_ids = tokens * USED,
                                              .x = b->e_act,
                                              .shared = b->s_down[p],
                                              .shared_x = b->s_act,
                                              .tokens = tokens,
                                              .rows = HIDDEN,
                                              .k = FF,
                                              .y = b->e_out,
                                              .shared_y = b->s_out};
        if (!RF_HIP_CHECK(rf_qwen4_router_bf16(b->router[p], EXPERTS,
                                               b->router[p] + (size_t)EXPERTS * HIDDEN, HIDDEN, x,
                                               tokens, b->logits, b->s_logit, nullptr)) ||
            !RF_HIP_CHECK(rf_qwen4_route(b->logits, EXPERTS, USED, tokens, b->probs, b->ids,
                                         b->weights, nullptr)) ||
            !RF_HIP_CHECK(rf_qwen4_gate_up_q4_k(&gu, nullptr)) ||
            !RF_HIP_CHECK(dt == RF_Q6_K ? rf_qwen4_down_q6_k(&dn, nullptr)
                                        : rf_qwen4_down_q4_k(&dn, nullptr)) ||
            !RF_HIP_CHECK(rf_qwen4_moe_out(b->e_out, b->weights, USED, b->s_out, b->s_logit, HIDDEN,
                                           tokens, b->block, nullptr))) {
            return false;
        }
    }
    return true;
}

/* A prefill pass's down products of the mixers. */
static bool prefill_hc_down(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    for (int m = 0; m < MIXERS; m++) {
        const struct rf_q4_k_segment segment = {.weights =
                                                    (const uint8_t *)(const void *)b->hc_down[m],
                                                .x16 = b->x16,
                                                .y = b->y,
                                                .rows = DOWN_ROWS};
        if (!RF_HIP_CHECK(rf_to_f16(b->wide, WIDTH, tokens, WIDTH, b->x16, WIDTH, nullptr)) ||
            !RF_HIP_CHECK(
                rf_gemm_bf16(&segment, WIDTH, tokens, PREFILL_SPLITS, b->partial, nullptr))) {
            return false;
        }
    }
    return true;
}

/* A prefill pass's DeltaNet input products. */
static bool prefill_q4_k(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    for (int c = 0; c < QKV_CALLS; c++) {
        const struct rf_q4_k_segment segment = {
            .weights = b->qkv[c % QKV_POOL], .x16 = b->x16, .y = b->y, .rows = QKV_ROWS};
        if (!RF_HIP_CHECK(rf_to_f16(b->wide, HIDDEN, tokens, HIDDEN, b->x16, HIDDEN, nullptr)) ||
            !RF_HIP_CHECK(rf_gemm_q4_k_segments(&segment, 1, HIDDEN, tokens, nullptr))) {
            return false;
        }
    }
    return true;
}

/* The 30 DeltaNet input products of `tokens` decoded tokens (1 to 8), each its own weights. */
static bool dense_q4_k(const struct buffers *b, unsigned token, uint32_t tokens)
{
    for (int c = 0; c < QKV_CALLS; c++) {
        const struct rf_q4_k_segment segment = {.weights = b->qkv[(token + (unsigned)c) % QKV_POOL],
                                                .x = b->wide + (size_t)(token % 8) * HIDDEN,
                                                .y = b->y,
                                                .rows = QKV_ROWS,
                                                .x_stride = HIDDEN};
        const bool ok =
            tokens == 1
                ? RF_HIP_CHECK(rf_matvec_q4_k_segments_tokens(&segment, 1, HIDDEN, 1, nullptr))
                : RF_HIP_CHECK(
                      rf_matvec_q4_k_segments_tokens(&segment, 1, HIDDEN, tokens, nullptr));
        if (!ok) {
            return false;
        }
    }
    return true;
}

/* 10 attention layers at QSA top-K (2048 keys): F16 vs packed Q4 KV. */
static bool attn_2k_f16(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    const float scale = 1.0f / 16.0f;
    for (int l = 0; l < ATTN_LAYERS; l++) {
        const struct rf_qwen4_attention_args a = {
            .q = b->attn_q,
            .k_cache = b->kv_k_f16[l],
            .v_cache = b->kv_v_f16[l],
            .heads = ATTN_HEADS,
            .kv_heads = ATTN_KV_HEADS,
            .head_dim = ATTN_DIM,
            .n_kv = ATTN_KV_LEN - tokens + 1U,
            .tokens = tokens,
            .scale = scale,
            .partial = b->attn_part,
            .out = b->attn_out,
        };
        if (!RF_HIP_CHECK(rf_qwen4_attention(&a, nullptr))) {
            return false;
        }
    }
    return true;
}

static bool attn_2k_q4(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    const float scale = 1.0f / 16.0f;
    for (int l = 0; l < ATTN_LAYERS; l++) {
        const struct rf_qwen4_attention_args a = {
            .q = b->attn_q,
            .k_cache_q4 = b->kv_k_q4[l],
            .v_cache_q4 = b->kv_v_q4[l],
            .heads = ATTN_HEADS,
            .kv_heads = ATTN_KV_HEADS,
            .head_dim = ATTN_DIM,
            .n_kv = ATTN_KV_LEN - tokens + 1U,
            .tokens = tokens,
            .scale = scale,
            .partial = b->attn_part,
            .out = b->attn_out,
        };
        if (!RF_HIP_CHECK(rf_qwen4_attention(&a, nullptr))) {
            return false;
        }
    }
    return true;
}

/* 10 attention layers' QSA indexer score scan at 96K context (24,576 blocks): F16 vs INT8. */
static bool qsa_96k_f16(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    for (int l = 0; l < ATTN_LAYERS; l++) {
        const struct rf_qwen4_index_args a = {
            .q = b->idx_q,
            .keys = b->idx_k_f16[l],
            .heads = IDX_HEADS,
            .dim = IDX_DIM,
            .pos = QSA_CTX - tokens,
            .tokens = tokens,
            .weight = 1.0f / 11.313708f,
            .score = b->idx_score,
            .score_stride = QSA_BLOCKS,
        };
        if (!RF_HIP_CHECK(rf_qwen4_index_score(&a, nullptr))) {
            return false;
        }
    }
    return true;
}

static bool qsa_96k_i8(const struct buffers *b, unsigned token, uint32_t tokens)
{
    (void)token;
    for (int l = 0; l < ATTN_LAYERS; l++) {
        const struct rf_qwen4_index_args a = {
            .q = b->idx_q,
            .keys_i8 = b->idx_k_i8[l],
            .key_scales = b->idx_k_scale[l],
            .heads = IDX_HEADS,
            .dim = IDX_DIM,
            .pos = QSA_CTX - tokens,
            .tokens = tokens,
            .weight = 1.0f / 11.313708f,
            .score = b->idx_score,
            .score_stride = QSA_BLOCKS,
        };
        if (!RF_HIP_CHECK(rf_qwen4_index_score(&a, nullptr))) {
            return false;
        }
    }
    return true;
}

struct part {
    const char *name;
    bool (*run)(const struct buffers *, unsigned token, uint32_t tokens);
    double bytes;    /* of weights a pass reads; 0: not reported */
    const char *per; /* what a pass is */
    double us;
    uint32_t tokens;  /* of a pass */
    unsigned divisor; /* passes timed are the run's tokens over this (the long parts) */
};

/* Times `passes` passes of a part after a few to warm up. */
static bool time_part(const struct buffers *b, struct part *p, unsigned passes)
{
    float ms = 0.0f;
    bool ok = true;
    for (unsigned t = 0; ok && t < 3; t++) {
        ok = p->run(b, t, p->tokens);
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(b->start, nullptr));
    for (unsigned t = 0; ok && t < passes; t++) {
        ok = p->run(b, 3 + t, p->tokens);
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(b->stop, nullptr)) &&
         RF_HIP_CHECK(hipEventSynchronize(b->stop)) &&
         RF_HIP_CHECK(hipEventElapsedTime(&ms, b->start, b->stop));
    p->us = 1e3 * (double)ms / (double)passes;
    return ok;
}

static bool parse_args(int argc, char **argv, unsigned *tokens, bool *json)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            *json = true;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            char *end = nullptr;
            const unsigned long n = strtoul(argv[++i], &end, 10);
            if (*end != '\0' || n == 0 || n > MAX_TOKENS) {
                (void)fputs("--tokens must be 1..1000\n", stderr);
                return false;
            }
            *tokens = (unsigned)n;
        } else {
            (void)fputs("usage: bench_qwen4 [--tokens N] [--json]\n", stderr);
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    unsigned tokens = 100;
    bool json = false;
    if (!parse_args(argc, argv, &tokens, &json)) {
        return EXIT_FAILURE;
    }
    if (!rf_gpu_available()) {
        return RF_EXIT_SKIP;
    }
    const size_t hc_bytes =
        (size_t)MIXERS * ((size_t)DOWN_ROWS * WIDTH + (size_t)WIDTH * RANK) * sizeof(uint16_t);
    const size_t dense_bytes = (size_t)QKV_CALLS * quant_bytes(RF_Q4_K, QKV_ROWS, HIDDEN);
    size_t moe_bytes = 0;
    for (int l = 0; l < LAYERS; l++) {
        moe_bytes += (size_t)2 * (USED + 1) * quant_bytes(RF_Q4_K, FF, HIDDEN) +
                     (size_t)(USED + 1) * quant_bytes(down_type(l % POOL), HIDDEN, FF) +
                     (size_t)(EXPERTS + 1) * HIDDEN * sizeof(uint16_t);
    }
    const size_t attn_f16_bytes =
        (size_t)ATTN_LAYERS * 2U * ATTN_KV_LEN * ATTN_KV_HEADS * ATTN_DIM * sizeof(uint16_t);
    const size_t attn_q4_bytes =
        (size_t)ATTN_LAYERS * 2U * ATTN_KV_LEN * ATTN_KV_HEADS * RF_QWEN4_KV_Q4_HEAD_BYTES;
    const size_t qsa_f16_bytes = (size_t)ATTN_LAYERS * QSA_BLOCKS * IDX_DIM * sizeof(uint16_t);
    const size_t qsa_i8_bytes = (size_t)ATTN_LAYERS * QSA_BLOCKS * (IDX_DIM + sizeof(float));
    struct part parts[] = {
        {"hc", hc_token, (double)hc_bytes, "token", 0.0, 1, 1},
        {"moe", moe_token, (double)moe_bytes, "token", 0.0, 1, 1},
        {"moe_batch4", moe_token, 0.0, "pass", 0.0, BATCH, 1},
        {"prefill_hc_down", prefill_hc_down, 0.0, "pass", 0.0, PREFILL, 10},
        {"prefill_q4_k", prefill_q4_k, 0.0, "pass", 0.0, PREFILL, 10},
        {"dense_q4_k", dense_q4_k, (double)dense_bytes, "token", 0.0, 1, 1},
        {"dense_q4_k_batch4", dense_q4_k, 0.0, "pass", 0.0, BATCH, 1},
        {"attn_2k_f16", attn_2k_f16, (double)attn_f16_bytes, "token", 0.0, 1, 1},
        {"attn_2k_q4", attn_2k_q4, (double)attn_q4_bytes, "token", 0.0, 1, 1},
        {"attn_2k_f16_t4", attn_2k_f16, (double)attn_f16_bytes, "pass", 0.0, BATCH, 1},
        {"attn_2k_q4_t4", attn_2k_q4, (double)attn_q4_bytes, "pass", 0.0, BATCH, 1},
        {"qsa_96k_f16", qsa_96k_f16, (double)qsa_f16_bytes, "token", 0.0, 1, 1},
        {"qsa_96k_i8", qsa_96k_i8, (double)qsa_i8_bytes, "token", 0.0, 1, 1},
        {"qsa_96k_f16_t4", qsa_96k_f16, (double)qsa_f16_bytes, "pass", 0.0, BATCH, 1},
        {"qsa_96k_i8_t4", qsa_96k_i8, (double)qsa_i8_bytes, "pass", 0.0, BATCH, 1},
    };
    static struct buffers b; /* (device memory is the process's to give back) */
    bool ok = setup(&b);
    for (size_t i = 0; ok && i < sizeof parts / sizeof parts[0]; i++) {
        const unsigned passes = tokens / parts[i].divisor;
        ok = time_part(&b, &parts[i], passes > 0 ? passes : 1);
    }
    if (!ok) {
        return EXIT_FAILURE;
    }
    for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) {
        const struct part *p = &parts[i];
        const double gbps = p->bytes / (p->us * 1e-6) / 1e9;
        if (p->bytes > 0.0) {
            (void)fprintf(stderr, "%-16s %7.1f MiB a %s, %8.1f us a %s, %6.1f GB/s\n", p->name,
                          p->bytes / (1 << 20), p->per, p->us, p->per, gbps);
        } else {
            (void)fprintf(stderr, "%-16s %8.1f us a %s of %u tokens\n", p->name, p->us, p->per,
                          p->tokens);
        }
        if (json && p->bytes > 0.0) {
            printf("{\"name\": \"qwen4.%s.gbps\", \"value\": %.2f, \"unit\": \"GB/s\", "
                   "\"better\": \"higher\"}\n",
                   p->name, gbps);
        }
        if (json) {
            printf("{\"name\": \"qwen4.%s.us_per_%s\", \"value\": %.1f, \"unit\": \"us\", "
                   "\"better\": \"lower\"}\n",
                   p->name, p->per, p->us);
        }
    }
    return EXIT_SUCCESS;
}

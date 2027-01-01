/*
 * Decode-shaped benchmark of NemoChonk Nano's kernels, on weights the size and format of the
 * MXFP4_MOE file's. So far its latent experts and its attention:
 *
 *   bench_nemochonk [--tokens N] [--json]
 *
 *   moe_up        the routed experts' up (MXFP4, 4096 rows of the 768-wide latent), one
 *                 shared input, through rf_moe_matvec_mxfp4
 *   moe_down_sum  their down (MXFP4, 768 rows of 4096), an input per expert, with the router
 *                 weights' sum on the output (rf_moe_matvec_sum_mxfp4)
 *   attention_16k a token's attention in the 8 MQA layers at 16384 positions
 *                 (rf_nemochonk_attention): 16 heads on one KV head of 256, f16 caches of 8 MiB
 *                 a layer for K and as much for V
 *   prefill_8k    the same for a prefill pass of 512 tokens after 8192 positions
 *                 (rf_nemochonk_attention_prefill); time a pass, no bandwidth
 *   moe_batch4    a batch of 4 tokens' experts, up and down, grouped by expert
 *                 (rf_moe_group, rf_moe_matvec_mxfp4_grouped, rf_moe_weighted_sum): time a
 *                 pass, and the bandwidth of the distinct experts' weights it reads
 *
 * Per token each MoE part runs once for each of the 28 MoE layers, with 10 distinct random experts.
 * A layer holds 32 experts, not the model's 512 (3.0 GB in all, not 44.6 GiB): a token reads
 * 10 of them in each of 28 layers, 935 MB, so no expert is read twice a token and the 32 MiB
 * cache holds none from one token to the next. Reports effective read bandwidth and time per
 * token; the ceiling is the ~240 GB/s of bench_bandwidth.
 *
 * Weight values are random bytes with scales 2^-10 .. 2^-1: the kernels' speed does not depend
 * on them, and their correctness is tested in tests/gpu/test_moe_matvec.c and test_moe_fused.c.
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_nemochonk_ops.h"
#include "rf_ops.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    LAYERS = 28,      /* MoE layers */
    EXPERTS = 32,     /* a layer's, here */
    USED = 10,        /* experts a token */
    LATENT = 768,     /* the experts' input and output width */
    EXPERT_FF = 4096, /* their hidden width */
    MAX_TOKENS = 1000,
    BATCH = 4,                   /* moe_batch4's tokens */
    PASSES = MAX_TOKENS / BATCH, /* its passes, the ids of 4 tokens of the table each */
    MQA_LAYERS = 8,
    HEADS = 16,
    HEAD_DIM = 256,
    IDX_HEADS = 4,
    IDX_DIM = 128,
    IDX_TOP_K = 2048,
    HIDDEN = 3072,
    ROUTER_EXPERTS = 512,
    DECODE_POSITIONS = 16384,
    LONG_POSITIONS = 98304, /* 96K context for long-context DSA decode/prefill */
    PREFILL_SEEN = 8192,    /* positions before the pass */
    PREFILL_TOKENS = 512,
    DSA_BENCH_CHUNK = 64,
    CACHE = LONG_POSITIONS + PREFILL_TOKENS,
};

struct buffers {
    uint8_t *up[LAYERS];
    uint8_t *down[LAYERS];
    size_t up_stride;
    size_t down_stride;
    int32_t *ids;  /* MAX_TOKENS x LAYERS x USED distinct experts a layer */
    float *latent; /* LATENT */
    float *hidden; /* USED x EXPERT_FF */
    float *router; /* USED */
    float *out;    /* USED x EXPERT_FF */
    /* moe_batch4's: the ids, PASSES x LAYERS x BATCH x USED (pass p's are tokens 4p to 4p + 3's);
     * the inputs, BATCH x LATENT; the up's outputs, BATCH x USED x EXPERT_FF; the down's, BATCH
     * x USED x LATENT; the router weights, BATCH x USED; the sums, BATCH x LATENT; the bytes of
     * the distinct experts' weights a pass reads, a mean over the passes */
    int32_t *batch_ids;
    struct rf_moe_groups *groups;
    float *batch_latent, *batch_up, *batch_down, *batch_router, *batch_out;
    double batch_bytes;
    uint16_t *k[MQA_LAYERS], *v[MQA_LAYERS];      /* CACHE x HEAD_DIM */
    uint8_t *k_q4[MQA_LAYERS], *v_q4[MQA_LAYERS]; /* CACHE x RF_NEMOCHONK_KV_Q4_ROW_BYTES */
    int8_t *idx_k[MQA_LAYERS];                    /* CACHE x IDX_DIM (per-row int8) */
    float *idx_k_scale[MQA_LAYERS];               /* CACHE (per-row f32 scale) */
    float *q;                                     /* PREFILL_TOKENS x HEADS x HEAD_DIM */
    float *heads_out;                             /* as q */
    float *scratch;                               /* rf_nemochonk_attention's, a token */
    float *idx_q, *idx_w, *idx_scores; /* DSA scratch (up to PREFILL_TOKENS / DSA_BENCH_CHUNK) */
    uint32_t *idx_vis;
    void *idx_sel_scratch;
    /* Router + MoE tail benchmarks (across 28 layers, weights cold per token) */
    float *router_w[LAYERS];         /* ROUTER_EXPERTS x HIDDEN F32 */
    uint16_t *router_bf16_w[LAYERS]; /* ROUTER_EXPERTS x HIDDEN BF16 */
    uint8_t *sh_up_w[LAYERS];        /* EXPERT_FF x HIDDEN Q8_0 */
    uint8_t *sh_down_w[LAYERS];      /* HIDDEN x EXPERT_FF Q8_0 */
    uint8_t *sh_up_q4k_w[LAYERS];    /* EXPERT_FF x HIDDEN Q4_K */
    uint8_t *sh_down_q4k_w[LAYERS];  /* HIDDEN x EXPERT_FF Q4_K */
    uint8_t *lat_up_w[LAYERS];       /* HIDDEN x LATENT Q8_0 */
    float *x_batch;                  /* BATCH x HIDDEN */
    float *router_out;               /* BATCH x ROUTER_EXPERTS */
    float *sh_ff;                    /* BATCH x EXPERT_FF */
    float *streams;                  /* BATCH x 3 x HIDDEN */
    uint16_t *hc_mix;                /* 3 x 3 F16 */
    float *hc_write;                 /* 3 F32 */
    hipEvent_t start;
    hipEvent_t stop;
};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Random MXFP4 blocks with scales 2^-10 .. 2^-1, uploaded. */
static bool mxfp4_weights(uint8_t **device, size_t bytes, uint64_t *state)
{
    uint8_t *host = malloc(bytes);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < bytes; i++) {
        host[i] = (uint8_t)splitmix64(state);
    }
    for (size_t b = 0; b < bytes; b += RF_MXFP4_BLOCK_BYTES) {
        host[b] = (uint8_t)(118 + host[b] % 10);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)device, bytes)) &&
                    RF_HIP_CHECK(hipMemcpy(*device, host, bytes, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool zeros(float **device, size_t n)
{
    return RF_HIP_CHECK(hipMalloc((void **)device, n * sizeof(float))) &&
           RF_HIP_CHECK(hipMemset(*device, 0, n * sizeof(float)));
}

/* Random halves in [-1, 1), uploaded. */
static bool halves(uint16_t **device, size_t n, uint64_t *state)
{
    uint16_t *host = malloc(n * sizeof *host);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        host[i] = rf_float_to_half((float)(splitmix64(state) >> 40) / (float)(1 << 23) - 1.0f);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)device, n * sizeof *host)) &&
                    RF_HIP_CHECK(hipMemcpy(*device, host, n * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool rand_floats(float **device, size_t n, uint64_t *state)
{
    float *host = malloc(n * sizeof *host);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        host[i] = (float)(splitmix64(state) >> 40) / (float)(1 << 23) - 1.0f;
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)device, n * sizeof *host)) &&
                    RF_HIP_CHECK(hipMemcpy(*device, host, n * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool rand_i8(int8_t **device, size_t n, uint64_t *state)
{
    int8_t *host = malloc(n);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        host[i] = (int8_t)((int)(splitmix64(state) % 255U) - 127);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)device, n)) &&
                    RF_HIP_CHECK(hipMemcpy(*device, host, n, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool rand_pos_floats(float **device, size_t n, uint64_t *state)
{
    float *host = malloc(n * sizeof *host);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        host[i] = 0.004f + 0.01f * (float)(splitmix64(state) >> 40) / (float)(1 << 24);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)device, n * sizeof *host)) &&
                    RF_HIP_CHECK(hipMemcpy(*device, host, n * sizeof *host, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool setup_attention(struct buffers *b, uint64_t *state)
{
    bool ok = true;
    const size_t q4_bytes = (size_t)CACHE * RF_NEMOCHONK_KV_Q4_ROW_BYTES;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = halves(&b->k[l], (size_t)CACHE * HEAD_DIM, state) &&
             halves(&b->v[l], (size_t)CACHE * HEAD_DIM, state) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->k_q4[l], q4_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->k_q4[l], 0x88, q4_bytes)) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->v_q4[l], q4_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->v_q4[l], 0x88, q4_bytes)) &&
             rand_i8(&b->idx_k[l], (size_t)CACHE * IDX_DIM, state) &&
             rand_pos_floats(&b->idx_k_scale[l], CACHE, state);
    }
    return ok && zeros(&b->q, (size_t)PREFILL_TOKENS * HEADS * HEAD_DIM) &&
           zeros(&b->heads_out, (size_t)PREFILL_TOKENS * HEADS * HEAD_DIM) &&
           zeros(&b->scratch, rf_nemochonk_attention_scratch(HEADS, HEAD_DIM, 8)) &&
           rand_floats(&b->idx_q, (size_t)PREFILL_TOKENS * IDX_HEADS * IDX_DIM, state) &&
           rand_floats(&b->idx_w, (size_t)PREFILL_TOKENS * IDX_HEADS, state) &&
           zeros(&b->idx_scores, (size_t)DSA_BENCH_CHUNK * CACHE) &&
           RF_HIP_CHECK(hipMalloc((void **)&b->idx_vis,
                                  (size_t)DSA_BENCH_CHUNK * IDX_TOP_K * sizeof(uint32_t))) &&
           RF_HIP_CHECK(
               hipMemset(b->idx_vis, 0, (size_t)DSA_BENCH_CHUNK * IDX_TOP_K * sizeof(uint32_t))) &&
           RF_HIP_CHECK(
               hipMalloc(&b->idx_sel_scratch, rf_nemochonk_indexer_select_scratch_bytes(8)));
}

static bool setup_tail(struct buffers *b, uint64_t *state)
{
    const size_t sh_up_bytes = (size_t)EXPERT_FF * rf_qtype_row_bytes(RF_Q8_0, HIDDEN);
    const size_t sh_dn_bytes = (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q8_0, EXPERT_FF);
    const size_t sh_up_q4k_bytes = (size_t)EXPERT_FF * rf_qtype_row_bytes(RF_Q4_K, HIDDEN);
    const size_t sh_dn_q4k_bytes = (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q4_K, EXPERT_FF);
    const size_t lt_up_bytes = (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q8_0, LATENT);
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = zeros(&b->router_w[l], (size_t)ROUTER_EXPERTS * HIDDEN) &&
             halves(&b->router_bf16_w[l], (size_t)ROUTER_EXPERTS * HIDDEN, state) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->sh_up_w[l], sh_up_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->sh_up_w[l], 0, sh_up_bytes)) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->sh_down_w[l], sh_dn_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->sh_down_w[l], 0, sh_dn_bytes)) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->sh_up_q4k_w[l], sh_up_q4k_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->sh_up_q4k_w[l], 0, sh_up_q4k_bytes)) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->sh_down_q4k_w[l], sh_dn_q4k_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->sh_down_q4k_w[l], 0, sh_dn_q4k_bytes)) &&
             RF_HIP_CHECK(hipMalloc((void **)&b->lat_up_w[l], lt_up_bytes)) &&
             RF_HIP_CHECK(hipMemset(b->lat_up_w[l], 0, lt_up_bytes));
    }
    return ok && zeros(&b->x_batch, (size_t)BATCH * HIDDEN) &&
           zeros(&b->router_out, (size_t)BATCH * ROUTER_EXPERTS) &&
           zeros(&b->sh_ff, (size_t)BATCH * EXPERT_FF) &&
           zeros(&b->streams, (size_t)BATCH * 3 * HIDDEN) && halves(&b->hc_mix, 9, state) &&
           zeros(&b->hc_write, 3);
}

/* moe_batch4's buffers, its ids those of the token table's tokens 4p to 4p + 3 for pass p. */
static bool setup_batch(struct buffers *b, const int32_t *ids)
{
    enum : size_t {
        IDS = (size_t)MAX_TOKENS * LAYERS * USED
    };
    int32_t *batch_ids = malloc(IDS * sizeof *batch_ids);
    if (batch_ids == nullptr) {
        return false;
    }
    size_t distinct = 0;
    for (size_t pass = 0; pass < PASSES; pass++) {
        for (size_t l = 0; l < LAYERS; l++) {
            bool seen[EXPERTS] = {false};
            for (size_t i = 0; i < (size_t)BATCH * USED;
                 i++) { /* token i / USED, its pick i % USED */
                const int32_t e = ids[((pass * BATCH + i / USED) * LAYERS + l) * USED + i % USED];
                batch_ids[(pass * LAYERS + l) * BATCH * USED + i] = e;
                distinct += seen[e] ? 0 : 1;
                seen[e] = true;
            }
        }
    }
    b->batch_bytes = (double)distinct / (double)PASSES * (double)(b->up_stride + b->down_stride);
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)&b->batch_ids, IDS * sizeof *batch_ids)) &&
                    RF_HIP_CHECK(hipMemcpy(b->batch_ids, batch_ids, IDS * sizeof *batch_ids,
                                           hipMemcpyHostToDevice)) &&
                    RF_HIP_CHECK(hipMalloc((void **)&b->groups, sizeof *b->groups)) &&
                    zeros(&b->batch_latent, (size_t)BATCH * LATENT) &&
                    zeros(&b->batch_up, (size_t)BATCH * USED * EXPERT_FF) &&
                    zeros(&b->batch_down, (size_t)BATCH * USED * LATENT) &&
                    zeros(&b->batch_router, (size_t)BATCH * USED) &&
                    zeros(&b->batch_out, (size_t)BATCH * LATENT);
    free(batch_ids);
    return ok;
}

static bool setup(struct buffers *b)
{
    b->up_stride = (size_t)EXPERT_FF * rf_qtype_row_bytes(RF_MXFP4, LATENT);
    b->down_stride = (size_t)LATENT * rf_qtype_row_bytes(RF_MXFP4, EXPERT_FF);
    uint64_t state = 0x4E43;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = mxfp4_weights(&b->up[l], EXPERTS * b->up_stride, &state) &&
             mxfp4_weights(&b->down[l], EXPERTS * b->down_stride, &state);
    }
    enum : size_t {
        IDS = (size_t)MAX_TOKENS * LAYERS * USED
    };
    int32_t *ids = malloc(IDS * sizeof *ids);
    if (ids == nullptr) {
        return false;
    }
    for (size_t at = 0; at < IDS; at += USED) {
        bool taken[EXPERTS] = {false};
        for (size_t j = 0; j < USED; j++) {
            uint32_t e = (uint32_t)(splitmix64(&state) % EXPERTS);
            while (taken[e]) {
                e = (e + 1) % EXPERTS;
            }
            taken[e] = true;
            ids[at + j] = (int32_t)e;
        }
    }
    ok = ok && setup_batch(b, ids);
    ok = ok && setup_attention(b, &state) && setup_tail(b, &state) &&
         RF_HIP_CHECK(hipMalloc((void **)&b->ids, IDS * sizeof *ids)) &&
         RF_HIP_CHECK(hipMemcpy(b->ids, ids, IDS * sizeof *ids, hipMemcpyHostToDevice)) &&
         zeros(&b->latent, LATENT) && zeros(&b->hidden, (size_t)USED * EXPERT_FF) &&
         zeros(&b->router, USED) && zeros(&b->out, (size_t)USED * EXPERT_FF) &&
         RF_HIP_CHECK(hipEventCreate(&b->start)) && RF_HIP_CHECK(hipEventCreate(&b->stop));
    free(ids);
    return ok;
}

static const int32_t *token_ids(const struct buffers *b, unsigned token, int layer)
{
    return b->ids + ((size_t)(token % MAX_TOKENS) * LAYERS + (size_t)layer) * USED;
}

static bool moe_up(const struct buffers *b, unsigned token)
{
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_moe_matvec_mxfp4(b->up[l], b->up_stride, EXPERT_FF, LATENT,
                                              token_ids(b, token, l), USED, b->latent, 0, b->out,
                                              nullptr));
    }
    return ok;
}

static bool moe_down_sum(const struct buffers *b, unsigned token)
{
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_moe_matvec_sum_mxfp4(b->down[l], b->down_stride, LATENT, EXPERT_FF,
                                                  token_ids(b, token, l), b->router, USED,
                                                  b->hidden, b->out, nullptr));
    }
    return ok;
}

static bool moe_batch4(const struct buffers *b, unsigned pass)
{
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        const int32_t *ids =
            b->batch_ids + ((size_t)(pass % PASSES) * LAYERS + (size_t)l) * BATCH * USED;
        ok = RF_HIP_CHECK(rf_moe_group(ids, BATCH * USED, b->groups, nullptr)) &&
             RF_HIP_CHECK(rf_moe_matvec_mxfp4_grouped(
                 b->up[l], b->up_stride, EXPERT_FF, LATENT, b->groups, BATCH * USED, USED,
                 b->batch_latent, LATENT, b->batch_up, nullptr)) &&
             RF_HIP_CHECK(rf_moe_matvec_mxfp4_grouped(b->down[l], b->down_stride, LATENT, EXPERT_FF,
                                                      b->groups, BATCH * USED, 1, b->batch_up,
                                                      EXPERT_FF, b->batch_down, nullptr)) &&
             RF_HIP_CHECK(rf_moe_weighted_sum(b->batch_down, b->batch_router, USED, LATENT, BATCH,
                                              b->batch_out, nullptr));
    }
    return ok;
}

static bool attention_16k(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_attention(b->q, b->k[l], b->v[l], DECODE_POSITIONS, HEADS,
                                                 HEAD_DIM, 1, 0.0625f, b->scratch, b->heads_out,
                                                 nullptr));
    }
    return ok;
}

static bool attention_16k_wmma_f16(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k[l], .v = b->v[l], .q4 = false},
            .positions = DECODE_POSITIONS,
            .tokens = 1,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool attention_16k_wmma_q4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k_q4[l], .v = b->v_q4[l], .q4 = true},
            .positions = DECODE_POSITIONS,
            .tokens = 1,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool dsa_16k_wmma_q4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k_q4[l], .v = b->v_q4[l], .q4 = true},
            .visible = b->idx_vis,
            .positions = DECODE_POSITIONS,
            .top_k = IDX_TOP_K,
            .tokens = 1,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 b->idx_q, b->idx_k[l], b->idx_k_scale[l], b->idx_w, DECODE_POSITIONS, IDX_HEADS,
                 IDX_DIM, 1, 0.0441941738f, DECODE_POSITIONS, b->idx_scores, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(
                 b->idx_scores, DECODE_POSITIONS, IDX_TOP_K, 1, DECODE_POSITIONS,
                 b->idx_sel_scratch, b->idx_vis, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool sparse_2k_f16(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_attention_sparse(
            b->q, b->k[l], b->v[l], b->idx_vis, LONG_POSITIONS, IDX_TOP_K, HEADS, HEAD_DIM, 1,
            0.0625f, b->scratch, b->heads_out, nullptr));
    }
    return ok;
}

static bool sparse_2k_wmma_f16(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k[l], .v = b->v[l], .q4 = false},
            .visible = b->idx_vis,
            .positions = LONG_POSITIONS,
            .top_k = IDX_TOP_K,
            .tokens = 1,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool sparse_2k_wmma_q4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k_q4[l], .v = b->v_q4[l], .q4 = true},
            .visible = b->idx_vis,
            .positions = LONG_POSITIONS,
            .top_k = IDX_TOP_K,
            .tokens = 1,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool dsa_96k_t4_wmma_q4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    const size_t stride = LONG_POSITIONS + BATCH - 1;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        const struct rf_nemochonk_attention_wmma_args a = {
            .q = b->q,
            .kv = {.k = b->k_q4[l], .v = b->v_q4[l], .q4 = true},
            .visible = b->idx_vis,
            .positions = LONG_POSITIONS,
            .top_k = IDX_TOP_K,
            .tokens = BATCH,
            .scale = 0.0625f,
            .scratch = b->scratch,
            .out = b->heads_out,
        };
        ok = RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 b->idx_q, b->idx_k[l], b->idx_k_scale[l], b->idx_w, LONG_POSITIONS, IDX_HEADS,
                 IDX_DIM, BATCH, 0.0441941738f, stride, b->idx_scores, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(b->idx_scores, LONG_POSITIONS, IDX_TOP_K,
                                                           BATCH, stride, b->idx_sel_scratch,
                                                           b->idx_vis, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_attention_wmma(&a, nullptr));
    }
    return ok;
}

static bool dsa_16k(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 b->idx_q, b->idx_k[l], b->idx_k_scale[l], b->idx_w, DECODE_POSITIONS, IDX_HEADS,
                 IDX_DIM, 1, 0.0441941738f, DECODE_POSITIONS, b->idx_scores, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(
                 b->idx_scores, DECODE_POSITIONS, IDX_TOP_K, 1, DECODE_POSITIONS,
                 b->idx_sel_scratch, b->idx_vis, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_attention_sparse(
                 b->q, b->k[l], b->v[l], b->idx_vis, DECODE_POSITIONS, IDX_TOP_K, HEADS, HEAD_DIM,
                 1, 0.0625f, b->scratch, b->heads_out, nullptr));
    }
    return ok;
}

static bool dsa_96k_t1(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 b->idx_q, b->idx_k[l], b->idx_k_scale[l], b->idx_w, LONG_POSITIONS, IDX_HEADS,
                 IDX_DIM, 1, 0.0441941738f, LONG_POSITIONS, b->idx_scores, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(b->idx_scores, LONG_POSITIONS, IDX_TOP_K,
                                                           1, LONG_POSITIONS, b->idx_sel_scratch,
                                                           b->idx_vis, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_attention_sparse(
                 b->q, b->k[l], b->v[l], b->idx_vis, LONG_POSITIONS, IDX_TOP_K, HEADS, HEAD_DIM, 1,
                 0.0625f, b->scratch, b->heads_out, nullptr));
    }
    return ok;
}

static bool dsa_96k_t4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    const size_t stride = LONG_POSITIONS + BATCH - 1;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_indexer_score(
                 b->idx_q, b->idx_k[l], b->idx_k_scale[l], b->idx_w, LONG_POSITIONS, IDX_HEADS,
                 IDX_DIM, BATCH, 0.0441941738f, stride, b->idx_scores, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_indexer_select_fast(b->idx_scores, LONG_POSITIONS, IDX_TOP_K,
                                                           BATCH, stride, b->idx_sel_scratch,
                                                           b->idx_vis, nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_attention_sparse(
                 b->q, b->k[l], b->v[l], b->idx_vis, LONG_POSITIONS, IDX_TOP_K, HEADS, HEAD_DIM,
                 BATCH, 0.0625f, b->scratch, b->heads_out, nullptr));
    }
    return ok;
}

static bool dsa_prefill_96k(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        for (uint32_t t0 = 0; ok && t0 < PREFILL_TOKENS; t0 += DSA_BENCH_CHUNK) {
            const uint32_t n =
                PREFILL_TOKENS - t0 < DSA_BENCH_CHUNK ? PREFILL_TOKENS - t0 : DSA_BENCH_CHUNK;
            const uint32_t p0 = LONG_POSITIONS + 1 + t0;
            const size_t stride = (size_t)p0 + n - 1;
            ok = RF_HIP_CHECK(rf_nemochonk_indexer_score_prefill(
                     b->idx_q + (size_t)t0 * IDX_HEADS * IDX_DIM, b->idx_k[l], b->idx_k_scale[l],
                     b->idx_w + (size_t)t0 * IDX_HEADS, p0, IDX_HEADS, IDX_DIM, n, 0.0441941738f,
                     stride, b->idx_scores, nullptr)) &&
                 RF_HIP_CHECK(rf_nemochonk_indexer_select(b->idx_scores, p0, IDX_TOP_K, n, stride,
                                                          b->idx_vis, nullptr)) &&
                 RF_HIP_CHECK(rf_nemochonk_attention_sparse_prefill(
                     b->q + (size_t)t0 * HEADS * HEAD_DIM, b->k[l], b->v[l], b->idx_vis, p0,
                     IDX_TOP_K, HEADS, HEAD_DIM, n, 0.0625f,
                     b->heads_out + (size_t)t0 * HEADS * HEAD_DIM, nullptr));
        }
    }
    return ok;
}

static bool router_t1(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_matvec_f32_tokens(b->router_w[l], ROUTER_EXPERTS, HIDDEN, b->x_batch,
                                               HIDDEN, b->router_out, ROUTER_EXPERTS, 1, nullptr));
    }
    return ok;
}

static bool router_t4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_matvec_f32_tokens(b->router_w[l], ROUTER_EXPERTS, HIDDEN, b->x_batch,
                                               HIDDEN, b->router_out, ROUTER_EXPERTS, BATCH,
                                               nullptr));
    }
    return ok;
}

static bool router_bf16_t1(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_matvec_bf16_tokens(b->router_bf16_w[l], ROUTER_EXPERTS, HIDDEN,
                                                b->x_batch, HIDDEN, b->router_out, ROUTER_EXPERTS,
                                                1, nullptr));
    }
    return ok;
}

static bool router_bf16_t4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_matvec_bf16_tokens(b->router_bf16_w[l], ROUTER_EXPERTS, HIDDEN,
                                                b->x_batch, HIDDEN, b->router_out, ROUTER_EXPERTS,
                                                BATCH, nullptr));
    }
    return ok;
}

static bool moe_tail_t1(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        const struct rf_nemochonk_moe_tail_args tail = {.down_w = b->sh_down_w[l],
                                                        .shared_x = b->sh_ff,
                                                        .down_k = EXPERT_FF,
                                                        .latent_w = b->lat_up_w[l],
                                                        .routed_x = b->latent,
                                                        .latent_k = LATENT,
                                                        .rows = HIDDEN,
                                                        .tokens = 1,
                                                        .streams = b->streams,
                                                        .hc_mix = b->hc_mix,
                                                        .hc_write = b->hc_write};
        ok =
            RF_HIP_CHECK(rf_nemochonk_q8_0_relu2(b->sh_up_w[l], EXPERT_FF, HIDDEN, b->x_batch,
                                                 HIDDEN, 16.0f, b->sh_ff, EXPERT_FF, 1, nullptr)) &&
            RF_HIP_CHECK(rf_nemochonk_moe_tail(&tail, nullptr));
    }
    return ok;
}

static bool moe_tail_t4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        const struct rf_nemochonk_moe_tail_args tail = {.down_w = b->sh_down_w[l],
                                                        .shared_x = b->sh_ff,
                                                        .down_k = EXPERT_FF,
                                                        .latent_w = b->lat_up_w[l],
                                                        .routed_x = b->batch_latent,
                                                        .latent_k = LATENT,
                                                        .rows = HIDDEN,
                                                        .tokens = BATCH,
                                                        .streams = b->streams,
                                                        .hc_mix = b->hc_mix,
                                                        .hc_write = b->hc_write};
        ok = RF_HIP_CHECK(rf_nemochonk_q8_0_relu2(b->sh_up_w[l], EXPERT_FF, HIDDEN, b->x_batch,
                                                  HIDDEN, 16.0f, b->sh_ff, EXPERT_FF, BATCH,
                                                  nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_moe_tail(&tail, nullptr));
    }
    return ok;
}

static bool moe_tail_q4k_t1(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        const struct rf_nemochonk_moe_tail_args tail = {.down_w = b->sh_down_q4k_w[l],
                                                        .shared_x = b->sh_ff,
                                                        .down_k = EXPERT_FF,
                                                        .latent_w = b->lat_up_w[l],
                                                        .routed_x = b->latent,
                                                        .latent_k = LATENT,
                                                        .rows = HIDDEN,
                                                        .tokens = 1,
                                                        .streams = b->streams,
                                                        .hc_mix = b->hc_mix,
                                                        .hc_write = b->hc_write};
        ok =
            RF_HIP_CHECK(rf_nemochonk_q4_k_relu2(b->sh_up_q4k_w[l], EXPERT_FF, HIDDEN, b->x_batch,
                                                 HIDDEN, 16.0f, b->sh_ff, EXPERT_FF, 1, nullptr)) &&
            RF_HIP_CHECK(rf_nemochonk_moe_tail_q4_k(&tail, nullptr));
    }
    return ok;
}

static bool moe_tail_q4k_t4(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < LAYERS; l++) {
        const struct rf_nemochonk_moe_tail_args tail = {.down_w = b->sh_down_q4k_w[l],
                                                        .shared_x = b->sh_ff,
                                                        .down_k = EXPERT_FF,
                                                        .latent_w = b->lat_up_w[l],
                                                        .routed_x = b->batch_latent,
                                                        .latent_k = LATENT,
                                                        .rows = HIDDEN,
                                                        .tokens = BATCH,
                                                        .streams = b->streams,
                                                        .hc_mix = b->hc_mix,
                                                        .hc_write = b->hc_write};
        ok = RF_HIP_CHECK(rf_nemochonk_q4_k_relu2(b->sh_up_q4k_w[l], EXPERT_FF, HIDDEN, b->x_batch,
                                                  HIDDEN, 16.0f, b->sh_ff, EXPERT_FF, BATCH,
                                                  nullptr)) &&
             RF_HIP_CHECK(rf_nemochonk_moe_tail_q4_k(&tail, nullptr));
    }
    return ok;
}

static bool prefill_8k(const struct buffers *b, unsigned token)
{
    (void)token;
    bool ok = true;
    for (int l = 0; ok && l < MQA_LAYERS; l++) {
        ok = RF_HIP_CHECK(rf_nemochonk_attention_prefill(b->q, b->k[l], b->v[l], PREFILL_SEEN + 1,
                                                         HEADS, HEAD_DIM, PREFILL_TOKENS, 0.0625f,
                                                         b->heads_out, nullptr));
    }
    return ok;
}

struct part {
    const char *name;
    bool (*run)(const struct buffers *, unsigned token);
    double bytes; /* of weights (or K and V) a token reads; 0: no bandwidth */
    double us;    /* a token */
    bool pass;    /* a pass, not a token: moe_batch4's 4 tokens */
};

/* Times `tokens` tokens of a part after a few to warm up. */
static bool time_part(const struct buffers *b, struct part *p, unsigned tokens)
{
    bool ok = true;
    for (unsigned t = 0; ok && t < 3; t++) {
        ok = p->run(b, t);
    }
    float ms = 0.0f;
    ok = ok && RF_HIP_CHECK(hipEventRecord(b->start, nullptr));
    for (unsigned t = 0; ok && t < tokens; t++) {
        ok = p->run(b, 3 + t);
    }
    ok = ok && RF_HIP_CHECK(hipEventRecord(b->stop, nullptr)) &&
         RF_HIP_CHECK(hipEventSynchronize(b->stop)) &&
         RF_HIP_CHECK(hipEventElapsedTime(&ms, b->start, b->stop));
    // NOLINTNEXTLINE(clang-analyzer-optin.taint.TaintedDiv): parse_args rejects 0
    p->us = 1e3 * (double)ms / (double)tokens;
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
            (void)fputs("usage: bench_nemochonk [--tokens N] [--json]\n", stderr);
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
    static struct buffers b; /* (device memory is the process's to give back) */
    if (!setup(&b)) {
        return EXIT_FAILURE;
    }
    const double router_bytes = (double)((size_t)LAYERS * ROUTER_EXPERTS * HIDDEN * sizeof(float));
    const double tail_bytes =
        (double)((size_t)LAYERS * ((size_t)EXPERT_FF * rf_qtype_row_bytes(RF_Q8_0, HIDDEN) +
                                   (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q8_0, EXPERT_FF) +
                                   (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q8_0, LATENT)));
    const double tail_q4k_bytes =
        (double)((size_t)LAYERS * ((size_t)EXPERT_FF * rf_qtype_row_bytes(RF_Q4_K, HIDDEN) +
                                   (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q4_K, EXPERT_FF) +
                                   (size_t)HIDDEN * rf_qtype_row_bytes(RF_Q8_0, LATENT)));
    const size_t idx_row_bytes = (size_t)IDX_DIM * sizeof(int8_t) + sizeof(float);
    const double dsa_bytes =
        (double)((size_t)MQA_LAYERS * ((size_t)DECODE_POSITIONS * idx_row_bytes +
                                       (size_t)2 * IDX_TOP_K * HEAD_DIM * sizeof(uint16_t)));
    const double dsa_96k_bytes =
        (double)((size_t)MQA_LAYERS * ((size_t)LONG_POSITIONS * idx_row_bytes +
                                       (size_t)2 * IDX_TOP_K * HEAD_DIM * sizeof(uint16_t)));
    struct part parts[] = {
        {"moe_up", moe_up, (double)((size_t)LAYERS * USED * b.up_stride), 0.0, false},
        {"moe_down_sum", moe_down_sum, (double)((size_t)LAYERS * USED * b.down_stride), 0.0, false},
        {"moe_batch4", moe_batch4, b.batch_bytes, 0.0, true},
        {"router_t1", router_t1, router_bytes, 0.0, false},
        {"router_t4", router_t4, router_bytes, 0.0, true},
        {"router_bf16_t1", router_bf16_t1, router_bytes * 0.5, 0.0, false},
        {"router_bf16_t4", router_bf16_t4, router_bytes * 0.5, 0.0, true},
        {"moe_tail_t1", moe_tail_t1, tail_bytes, 0.0, false},
        {"moe_tail_t4", moe_tail_t4, tail_bytes, 0.0, true},
        {"moe_tail_q4_t1", moe_tail_q4k_t1, tail_q4k_bytes, 0.0, false},
        {"moe_tail_q4_t4", moe_tail_q4k_t4, tail_q4k_bytes, 0.0, true},
        {"attention_16k", attention_16k,
         (double)((size_t)MQA_LAYERS * 2 * DECODE_POSITIONS * HEAD_DIM * sizeof(uint16_t)), 0.0,
         false},
        {"attn16k_wmma", attention_16k_wmma_f16,
         (double)((size_t)MQA_LAYERS * 2 * DECODE_POSITIONS * HEAD_DIM * sizeof(uint16_t)), 0.0,
         false},
        {"attn16k_q4", attention_16k_wmma_q4,
         (double)((size_t)MQA_LAYERS * 2 * DECODE_POSITIONS * RF_NEMOCHONK_KV_Q4_ROW_BYTES), 0.0,
         false},
        {"sp2k_f16", sparse_2k_f16,
         (double)((size_t)MQA_LAYERS * 2 * IDX_TOP_K * HEAD_DIM * sizeof(uint16_t)), 0.0, false},
        {"sp2k_wmma_f16", sparse_2k_wmma_f16,
         (double)((size_t)MQA_LAYERS * 2 * IDX_TOP_K * HEAD_DIM * sizeof(uint16_t)), 0.0, false},
        {"sp2k_wmma_q4", sparse_2k_wmma_q4,
         (double)((size_t)MQA_LAYERS * 2 * IDX_TOP_K * RF_NEMOCHONK_KV_Q4_ROW_BYTES), 0.0, false},
        {"dsa_16k", dsa_16k, dsa_bytes, 0.0, false},
        {"dsa_16k_q4", dsa_16k_wmma_q4,
         (double)((size_t)MQA_LAYERS * ((size_t)DECODE_POSITIONS * idx_row_bytes +
                                        (size_t)2 * IDX_TOP_K * RF_NEMOCHONK_KV_Q4_ROW_BYTES)),
         0.0, false},
        {"dsa_96k_t1", dsa_96k_t1, dsa_96k_bytes, 0.0, false},
        {"dsa_96k_t4", dsa_96k_t4, dsa_96k_bytes, 0.0, true},
        {"dsa_96k_t4_q4", dsa_96k_t4_wmma_q4,
         (double)((size_t)MQA_LAYERS * ((size_t)LONG_POSITIONS * idx_row_bytes +
                                        (size_t)2 * IDX_TOP_K * RF_NEMOCHONK_KV_Q4_ROW_BYTES)),
         0.0, true},
        {"dsa_pref_96k", dsa_prefill_96k, 0.0, 0.0, true},
        {"prefill_8k", prefill_8k, 0.0, 0.0, false},
    };
    for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) {
        if (!time_part(&b, &parts[i], tokens)) {
            return EXIT_FAILURE;
        }
    }
    for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) {
        const struct part *p = &parts[i];
        if (p->bytes == 0.0) {
            (void)fprintf(stderr, "%-14s %8.1f us a pass\n", p->name, p->us);
            if (json) {
                printf("{\"name\": \"nemochonk.%s.us_per_pass\", \"value\": %.1f, \"unit\": "
                       "\"us\", \"better\": \"lower\"}\n",
                       p->name, p->us);
            }
            continue;
        }
        const double gbps = p->bytes / (p->us * 1e-6) / 1e9;
        const char *per = p->pass ? "pass" : "token";
        (void)fprintf(stderr, "%-14s %7.1f MiB a %s, %8.1f us a %s, %6.1f GB/s\n", p->name,
                      p->bytes / (1 << 20), per, p->us, per, gbps);
        if (json) {
            printf("{\"name\": \"nemochonk.%s.gbps\", \"value\": %.2f, \"unit\": \"GB/s\", "
                   "\"better\": \"higher\"}\n"
                   "{\"name\": \"nemochonk.%s.us_per_%s\", \"value\": %.1f, \"unit\": "
                   "\"us\", \"better\": \"lower\"}\n",
                   p->name, gbps, p->name, per, p->us);
        }
    }
    return EXIT_SUCCESS;
}

/*
 * Vision encoder benchmark on the shared GPU kernels (rf_vision_ops.h and rf_gemm_bf16):
 * replays each model's full ViT layer loop (norms, Q/K/V, 2D RoPE, non-causal WMMA flash
 * attention, O projection, FFN, residual/layer-scale) at its largest image sizes from
 * notes/2026-12-20-vision-plan.md.
 *
 *   bench_vision [--all] [--json]
 *
 *   nemochonk_8320   30 layers, d=2048, 16x128, SwiGLU f=6144, RMSNorm (1540x1174, cap 2116)
 *   inkling_16061    23 layers, d=1024, 16x64,  erf-GELU f=4096, LayerNorm + bias + ls
 *   qwen4_16060      27 layers, d=1152 (k padded to 1280), 16x80 (72 padded), tanh-GELU
 *                    f=4304 (k padded to 4352), LayerNorm + bias
 *
 * With --all, also benchmarks NemoChonk at 12100 patches (1540x1540 limit), Inkling at 3889
 * (cap 1024) and Qwen4 at 7104 (cap 2116).
 */

#include "rf_gpu.h"
#include "rf_half.h"
#include "rf_kernels.h"
#include "rf_ops.h"
#include "rf_vision_ops.h"

#include <hip/hip_runtime_api.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum ffn_kind {
    FFN_SWIGLU,
    FFN_GELU_ERF,
    FFN_GELU_TANH
};

struct encoder_spec {
    const char *name;
    uint32_t patches;
    uint32_t layers;
    uint32_t dim;
    uint32_t k_dim; /* dim rounded up to 256 for current rf_gemm_bf16 */
    uint32_t heads;
    uint32_t head_dim; /* 64, 80, or 128 */
    uint32_t ff;
    uint32_t k_ff; /* ff rounded up to 256 for current rf_gemm_bf16 */
    enum ffn_kind ffn;
    bool layer_norm;
    bool bias;
    bool layer_scale;
    bool interleaved_rope;
    bool always;
};

static const struct encoder_spec specs[] = {
    {"nemochonk_8320", 8320, 30, 2048, 2048, 16, 128, 6144, 6144, FFN_SWIGLU, false, false, false,
     true, true},
    {"nemochonk_12100", 12100, 30, 2048, 2048, 16, 128, 6144, 6144, FFN_SWIGLU, false, false, false,
     true, false},
    {"inkling_3889", 3889, 23, 1024, 1024, 16, 64, 4096, 4096, FFN_GELU_ERF, true, true, true,
     false, false},
    {"inkling_16061", 16061, 23, 1024, 1024, 16, 64, 4096, 4096, FFN_GELU_ERF, true, true, true,
     false, true},
    {"qwen4_7104", 7104, 27, 1152, 1280, 16, 80, 4304, 4352, FFN_GELU_TANH, true, true, false,
     false, false},
    {"qwen4_16060", 16060, 27, 1152, 1280, 16, 80, 4304, 4352, FFN_GELU_TANH, true, true, false,
     false, true},
};

struct bench_bufs {
    uint8_t *w_q;
    uint8_t *w_k;
    uint8_t *w_v;
    uint8_t *w_o;
    uint8_t *w_up;
    uint8_t *w_gate;
    uint8_t *w_down;
    float *norm_w;
    float *norm_b;
    float *bias_d;
    float *bias_ff;
    float *ls;
    int32_t *pos_a;
    int32_t *pos_b;
    float *resid;
    uint16_t *x16;
    float *q;
    float *k;
    uint16_t *q16;
    uint16_t *k16;
    uint16_t *v16;
    uint16_t *attn16;
    float *proj;
    float *ff_a;
    float *ff_b;
    uint16_t *ff16;
    hipEvent_t t0;
    hipEvent_t t1;
};

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t x = (*state += 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static bool alloc_zero(void **p, size_t bytes)
{
    return RF_HIP_CHECK(hipMalloc(p, bytes > 0 ? bytes : 16)) &&
           RF_HIP_CHECK(hipMemset(*p, 0, bytes > 0 ? bytes : 16));
}

static bool alloc_bf16(uint8_t **p, size_t elems, uint64_t *state)
{
    const size_t bytes = elems * sizeof(uint16_t);
    uint16_t *host = malloc(bytes);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < elems; i++) {
        const float v = ((float)(splitmix64(state) >> 40) / (float)(1 << 23) - 1.0f) * 0.05f;
        uint32_t bits = 0;
        memcpy(&bits, &v, sizeof bits);
        host[i] = (uint16_t)(bits >> 16);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)p, bytes)) &&
                    RF_HIP_CHECK(hipMemcpy(*p, host, bytes, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static bool alloc_halves(uint16_t **p, size_t elems, uint64_t *state)
{
    const size_t bytes = elems * sizeof(uint16_t);
    uint16_t *host = malloc(bytes);
    if (host == nullptr) {
        return false;
    }
    for (size_t i = 0; i < elems; i++) {
        const float v = ((float)(splitmix64(state) >> 40) / (float)(1 << 23) - 1.0f) * 0.5f;
        host[i] = rf_float_to_half(v);
    }
    const bool ok = RF_HIP_CHECK(hipMalloc((void **)p, bytes)) &&
                    RF_HIP_CHECK(hipMemcpy(*p, host, bytes, hipMemcpyHostToDevice));
    free(host);
    return ok;
}

static void free_bufs(struct bench_bufs *b)
{
    void *ptrs[] = {b->w_q,    b->w_k,    b->w_v,    b->w_o,     b->w_up, b->w_gate, b->w_down,
                    b->norm_w, b->norm_b, b->bias_d, b->bias_ff, b->ls,   b->pos_a,  b->pos_b,
                    b->resid,  b->x16,    b->q,      b->k,       b->q16,  b->k16,    b->v16,
                    b->attn16, b->proj,   b->ff_a,   b->ff_b,    b->ff16};
    for (size_t i = 0; i < sizeof ptrs / sizeof ptrs[0]; i++) {
        if (ptrs[i] != nullptr) {
            (void)hipFree(ptrs[i]);
        }
    }
    if (b->t0 != nullptr) {
        (void)hipEventDestroy(b->t0);
    }
    if (b->t1 != nullptr) {
        (void)hipEventDestroy(b->t1);
    }
    memset(b, 0, sizeof *b);
}

static bool setup_spec(const struct encoder_spec *s, struct bench_bufs *b)
{
    memset(b, 0, sizeof *b);
    uint64_t state = 0x56495400ULL + s->patches;
    const size_t attn_d = (size_t)s->heads * s->head_dim;
    const size_t p = s->patches;
    const bool ok =
        alloc_bf16(&b->w_q, attn_d * s->k_dim, &state) &&
        alloc_bf16(&b->w_k, attn_d * s->k_dim, &state) &&
        alloc_bf16(&b->w_v, attn_d * s->k_dim, &state) &&
        alloc_bf16(&b->w_o, (size_t)s->dim * s->k_dim, &state) &&
        alloc_bf16(&b->w_up, (size_t)s->ff * s->k_dim, &state) &&
        (s->ffn != FFN_SWIGLU || alloc_bf16(&b->w_gate, (size_t)s->ff * s->k_dim, &state)) &&
        alloc_bf16(&b->w_down, (size_t)s->dim * s->k_ff, &state) &&
        alloc_zero((void **)&b->norm_w, (size_t)s->k_dim * sizeof(float)) &&
        alloc_zero((void **)&b->norm_b, (size_t)s->k_dim * sizeof(float)) &&
        alloc_zero((void **)&b->bias_d, attn_d * sizeof(float)) &&
        alloc_zero((void **)&b->bias_ff, (size_t)s->k_ff * sizeof(float)) &&
        alloc_zero((void **)&b->ls, (size_t)s->dim * sizeof(float)) &&
        alloc_zero((void **)&b->pos_a, p * sizeof(int32_t)) &&
        alloc_zero((void **)&b->pos_b, p * sizeof(int32_t)) &&
        alloc_zero((void **)&b->resid, p * s->k_dim * sizeof(float)) &&
        alloc_zero((void **)&b->x16, p * s->k_dim * sizeof(uint16_t)) &&
        alloc_zero((void **)&b->q, p * attn_d * sizeof(float)) &&
        alloc_zero((void **)&b->k, p * attn_d * sizeof(float)) &&
        alloc_halves(&b->q16, p * attn_d, &state) && alloc_halves(&b->k16, p * attn_d, &state) &&
        alloc_halves(&b->v16, p * attn_d, &state) &&
        alloc_zero((void **)&b->attn16, p * s->k_dim * sizeof(uint16_t)) &&
        alloc_zero((void **)&b->proj, p * s->k_dim * sizeof(float)) &&
        alloc_zero((void **)&b->ff_a, p * s->k_ff * sizeof(float)) &&
        (s->ffn != FFN_SWIGLU || alloc_zero((void **)&b->ff_b, p * s->k_ff * sizeof(float))) &&
        alloc_zero((void **)&b->ff16, p * s->k_ff * sizeof(uint16_t)) &&
        RF_HIP_CHECK(hipEventCreate(&b->t0)) && RF_HIP_CHECK(hipEventCreate(&b->t1));
    if (!ok) {
        free_bufs(b);
    }
    return ok;
}

static bool run_norm(const struct encoder_spec *s, const struct bench_bufs *b)
{
    if (s->layer_norm) {
        return RF_HIP_CHECK(rf_layer_norm(b->resid, b->norm_w, b->norm_b, s->patches, s->dim, 1e-5f,
                                          nullptr, b->x16, nullptr));
    }
    return RF_HIP_CHECK(rf_vision_rms_norm(b->resid, b->norm_w, s->patches, s->dim, 1e-5f, nullptr,
                                           b->x16, nullptr));
}

static bool run_ffn(const struct encoder_spec *s, const struct bench_bufs *b)
{
    const float *bias_ff = s->bias ? b->bias_ff : nullptr;
    const float *bias_d = s->bias ? b->bias_d : nullptr;
    const struct rf_q4_k_segment up = {.weights = b->w_up,
                                       .x16 = b->x16,
                                       .y = b->ff_a,
                                       .rows = s->ff,
                                       .x_stride = s->k_dim,
                                       .y_stride = s->k_ff,
                                       .bias = bias_ff};
    if (!RF_HIP_CHECK(rf_gemm_bf16(&up, s->k_dim, s->patches, 1, nullptr, nullptr))) {
        return false;
    }
    const uint32_t ff_elems = s->patches * s->k_ff;
    if (s->ffn == FFN_SWIGLU) {
        const struct rf_q4_k_segment gate = {.weights = b->w_gate,
                                             .x16 = b->x16,
                                             .y = b->ff_b,
                                             .rows = s->ff,
                                             .x_stride = s->k_dim,
                                             .y_stride = s->k_ff,
                                             .bias = bias_ff};
        if (!RF_HIP_CHECK(rf_gemm_bf16(&gate, s->k_dim, s->patches, 1, nullptr, nullptr)) ||
            !RF_HIP_CHECK(rf_swiglu(b->ff_b, b->ff_a, ff_elems, nullptr, b->ff16, nullptr))) {
            return false;
        }
    } else if (s->ffn == FFN_GELU_ERF) {
        if (!RF_HIP_CHECK(rf_gelu_erf(b->ff_a, ff_elems, nullptr, b->ff16, nullptr))) {
            return false;
        }
    } else {
        if (!RF_HIP_CHECK(rf_gelu_tanh(b->ff_a, ff_elems, nullptr, b->ff16, nullptr))) {
            return false;
        }
    }
    const struct rf_q4_k_segment down = {.weights = b->w_down,
                                         .x16 = b->ff16,
                                         .y = b->proj,
                                         .rows = s->dim,
                                         .x_stride = s->k_ff,
                                         .y_stride = s->k_dim,
                                         .bias = bias_d,
                                         .x_bf16 = true};
    return RF_HIP_CHECK(rf_gemm_bf16(&down, s->k_ff, s->patches, 1, nullptr, nullptr));
}

static bool run_layer(const struct encoder_spec *s, const struct bench_bufs *b)
{
    const uint32_t attn_d = s->heads * s->head_dim;
    const float *bias_d = s->bias ? b->bias_d : nullptr;
    const struct rf_q4_k_segment q_seg = {.weights = b->w_q,
                                          .x16 = b->x16,
                                          .y = b->q,
                                          .rows = attn_d,
                                          .x_stride = s->k_dim,
                                          .bias = bias_d};
    const struct rf_q4_k_segment k_seg = {.weights = b->w_k,
                                          .x16 = b->x16,
                                          .y = b->k,
                                          .rows = attn_d,
                                          .x_stride = s->k_dim,
                                          .bias = bias_d};
    const struct rf_q4_k_segment v_seg = {.weights = b->w_v,
                                          .x16 = b->x16,
                                          .rows = attn_d,
                                          .x_stride = s->k_dim,
                                          .bias = bias_d,
                                          .y16 = b->v16};
    const struct rf_vision_attention_args attn = {.q16 = b->q16,
                                                  .k16 = b->k16,
                                                  .v16 = b->v16,
                                                  .tokens = s->patches,
                                                  .heads = s->heads,
                                                  .dim = s->head_dim,
                                                  .scale = 1.0f / sqrtf((float)s->head_dim),
                                                  .out16 = b->attn16};
    const struct rf_q4_k_segment o_seg = {.weights = b->w_o,
                                          .x16 = b->attn16,
                                          .y = b->proj,
                                          .rows = s->dim,
                                          .x_stride = s->k_dim,
                                          .y_stride = s->k_dim,
                                          .bias = bias_d};
    const uint32_t res_elems = s->patches * s->k_dim;
    if (!run_norm(s, b) ||
        !RF_HIP_CHECK(rf_gemm_bf16(&q_seg, s->k_dim, s->patches, 1, nullptr, nullptr)) ||
        !RF_HIP_CHECK(rf_gemm_bf16(&k_seg, s->k_dim, s->patches, 1, nullptr, nullptr)) ||
        !RF_HIP_CHECK(rf_gemm_bf16(&v_seg, s->k_dim, s->patches, 1, nullptr, nullptr)) ||
        !RF_HIP_CHECK(rf_rope_2d(b->q, b->pos_a, b->pos_b, s->patches, s->heads, s->head_dim,
                                 10000.0f, s->interleaved_rope, nullptr, b->q16, nullptr)) ||
        !RF_HIP_CHECK(rf_rope_2d(b->k, b->pos_a, b->pos_b, s->patches, s->heads, s->head_dim,
                                 10000.0f, s->interleaved_rope, nullptr, b->k16, nullptr)) ||
        !RF_HIP_CHECK(rf_vision_attention(&attn, nullptr)) ||
        !RF_HIP_CHECK(rf_gemm_bf16(&o_seg, s->k_dim, s->patches, 1, nullptr, nullptr))) {
        return false;
    }
    if (s->layer_scale) {
        if (!RF_HIP_CHECK(rf_layer_scale_add(b->resid, b->proj, b->ls, s->patches, s->dim, b->resid,
                                             nullptr))) {
            return false;
        }
    } else if (!RF_HIP_CHECK(rf_add(b->resid, b->proj, res_elems, b->resid, nullptr))) {
        return false;
    }
    if (!run_norm(s, b) || !run_ffn(s, b)) {
        return false;
    }
    if (s->layer_scale) {
        return RF_HIP_CHECK(
            rf_layer_scale_add(b->resid, b->proj, b->ls, s->patches, s->dim, b->resid, nullptr));
    }
    return RF_HIP_CHECK(rf_add(b->resid, b->proj, res_elems, b->resid, nullptr));
}

static bool time_encoder(const struct encoder_spec *s, double *total_ms, double *attn_ms)
{
    struct bench_bufs b;
    if (!setup_spec(s, &b)) {
        return false;
    }
    const struct rf_vision_attention_args attn = {.q16 = b.q16,
                                                  .k16 = b.k16,
                                                  .v16 = b.v16,
                                                  .tokens = s->patches,
                                                  .heads = s->heads,
                                                  .dim = s->head_dim,
                                                  .scale = 1.0f / sqrtf((float)s->head_dim),
                                                  .out16 = b.attn16};
    /* Warmup 1 layer + 1 attention */
    bool ok = run_layer(s, &b) && RF_HIP_CHECK(rf_vision_attention(&attn, nullptr)) &&
              RF_HIP_CHECK(hipDeviceSynchronize());

    /* Time attention alone across all layers */
    float ms_a = 0.0f;
    if (ok) {
        ok = RF_HIP_CHECK(hipEventRecord(b.t0, nullptr));
        for (uint32_t l = 0; ok && l < s->layers; l++) {
            ok = RF_HIP_CHECK(rf_vision_attention(&attn, nullptr));
        }
        ok = ok && RF_HIP_CHECK(hipEventRecord(b.t1, nullptr)) &&
             RF_HIP_CHECK(hipEventSynchronize(b.t1)) &&
             RF_HIP_CHECK(hipEventElapsedTime(&ms_a, b.t0, b.t1));
    }

    /* Time full encoder pass across all layers */
    float ms_all = 0.0f;
    if (ok) {
        ok = RF_HIP_CHECK(hipEventRecord(b.t0, nullptr));
        for (uint32_t l = 0; ok && l < s->layers; l++) {
            ok = run_layer(s, &b);
        }
        ok = ok && RF_HIP_CHECK(hipEventRecord(b.t1, nullptr)) &&
             RF_HIP_CHECK(hipEventSynchronize(b.t1)) &&
             RF_HIP_CHECK(hipEventElapsedTime(&ms_all, b.t0, b.t1));
    }

    free_bufs(&b);
    *total_ms = (double)ms_all;
    *attn_ms = (double)ms_a;
    return ok;
}

int main(int argc, char **argv)
{
    bool all = false;
    bool json = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) {
            all = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            json = true;
        } else {
            (void)fputs("usage: bench_vision [--all] [--json]\n", stderr);
            return EXIT_FAILURE;
        }
    }
    if (!rf_gpu_available()) {
        return RF_EXIT_SKIP;
    }
    for (size_t i = 0; i < sizeof specs / sizeof specs[0]; i++) {
        const struct encoder_spec *s = &specs[i];
        if (!all && !s->always) {
            continue;
        }
        double total_ms = 0.0;
        double attn_ms = 0.0;
        if (!time_encoder(s, &total_ms, &attn_ms)) {
            return EXIT_FAILURE;
        }
        const double attn_tflop = 4.0 * (double)s->patches * (double)s->patches *
                                  (double)(s->heads * s->head_dim) * (double)s->layers / 1e12;
        const double attn_tflops = attn_tflop / (attn_ms * 1e-3);
        (void)fprintf(stderr,
                      "%-16s P=%5u L=%2u: encode %7.1f ms  (attn %7.1f ms, %5.1f TFLOP/s)\n",
                      s->name, s->patches, s->layers, total_ms, attn_ms, attn_tflops);
        if (json) {
            printf("{\"name\": \"vision.%s.ms\", \"value\": %.1f, \"unit\": \"ms\", \"better\": "
                   "\"lower\"}\n"
                   "{\"name\": \"vision.%s.attn_ms\", \"value\": %.1f, \"unit\": \"ms\", "
                   "\"better\": \"lower\"}\n",
                   s->name, total_ms, s->name, attn_ms);
        }
    }
    return EXIT_SUCCESS;
}

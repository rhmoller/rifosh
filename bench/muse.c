/*
 * Synthetic GPU microbenchmark of Muse Glimmer 1.5's core kernels at real model shapes:
 *   bench_muse [--json]
 *
 *   nvfp4_matvec_t1    52-layer QKVG + wo + SwiGLU-gate/up + down NVFP4 T=1 matvec (GB/s)
 *   nvfp4_wmma16_t16   16-token WMMA16 QKVG + wo + fused SwiGLU + down (effective GB/s)
 *   nvfp4_wmma48_t512  512-token WMMA48 prefill FFN + QKVG (tok/s equivalent)
 *   gqa16_decode_t16   16-token Split-K 16:1 GQA at 4096 context (ms/pass)
 */

#include "rf_dense_ops.h"
#include "rf_gpu.h"
#include "rf_muse.h"
#include "rf_muse_ops.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *dev_alloc(size_t bytes)
{
    void *p = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&p, bytes)) || !RF_HIP_CHECK(hipMemset(p, 0x3c, bytes))) {
        exit(1);
    }
    return p;
}

static double elapsed_ms(hipEvent_t a, hipEvent_t b)
{
    float ms = 0.0f;
    if (!RF_HIP_CHECK(hipEventSynchronize(b)) || !RF_HIP_CHECK(hipEventElapsedTime(&ms, a, b))) {
        exit(1);
    }
    return (double)ms;
}

static void report(bool json, const char *name, double value, const char *unit, const char *better)
{
    if (json) {
        printf("{\"name\": \"%s\", \"value\": %.3f, \"unit\": \"%s\", \"better\": \"%s\"}\n", name,
               value, unit, better);
    } else {
        printf("  %-24s %10.2f %s\n", name, value, unit);
    }
}

int main(int argc, char **argv)
{
    bool json = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            json = true;
        }
    }
    if (!rf_gpu_available()) {
        return 77;
    }

    enum {
        H = RF_MUSE_HIDDEN,
        FF = RF_MUSE_FF,
        Q = RF_MUSE_Q,
        KV = RF_MUSE_KV,
        T16 = 16,
        T512 = 512,
        CTX = 4096,
        ITERS = 10
    };

    const size_t w_ff_bytes = (size_t)FF * rf_qtype_row_bytes(RF_NVFP4, H);
    const size_t w_down_bytes = (size_t)H * rf_qtype_row_bytes(RF_NVFP4, FF);
    uint8_t *w_gate = dev_alloc(w_ff_bytes);
    uint8_t *w_up = dev_alloc(w_ff_bytes);
    uint8_t *w_down = dev_alloc(w_down_bytes);

    float *x_f32 = dev_alloc((size_t)T512 * FF * sizeof(float));
    uint16_t *x_f16 = dev_alloc((size_t)T512 * FF * sizeof(uint16_t));
    float *y_f32 = dev_alloc((size_t)T512 * FF * sizeof(float));
    uint16_t *y_f16 = dev_alloc((size_t)T512 * FF * sizeof(uint16_t));

    uint16_t *q16 = dev_alloc((size_t)T16 * Q * sizeof(uint16_t));
    uint16_t *kc = dev_alloc((size_t)CTX * KV * sizeof(uint16_t));
    uint16_t *vc = dev_alloc((size_t)CTX * KV * sizeof(uint16_t));
    float *po = dev_alloc((size_t)T16 * 32 * 32 * 128 * sizeof(float));
    float *pm = dev_alloc((size_t)T16 * 32 * 32 * sizeof(float));
    float *pl = dev_alloc((size_t)T16 * 32 * 32 * sizeof(float));

    hipStream_t stream = nullptr;
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    if (!RF_HIP_CHECK(hipStreamCreate(&stream)) || !RF_HIP_CHECK(hipEventCreate(&e0)) ||
        !RF_HIP_CHECK(hipEventCreate(&e1))) {
        return 1;
    }

    const struct rf_dense_segment gu_segs[2] = {
        {.weights = w_gate, .y = y_f32, .y_stride = FF, .rows = FF, .scale = 1.0f},
        {.weights = w_up, .y = y_f32 + FF, .y_stride = FF, .rows = FF, .scale = 1.0f},
    };
    const struct rf_dense_segment dn_seg = {
        .weights = w_down, .y = y_f32, .y_stride = H, .rows = H, .scale = 1.0f};

    /* Warmup */
    (void)RF_HIP_CHECK(rf_matvec_nvfp4_segments(gu_segs, 2, H, x_f32, H, 1, stream));
    (void)RF_HIP_CHECK(rf_gemm_swiglu(RF_NVFP4, w_gate, 1.0f, w_up, 1.0f, FF, H, x_f16, H, T16,
                                      nullptr, y_f16, FF, stream));
    (void)RF_HIP_CHECK(rf_gemm_nvfp4_segments(&dn_seg, 1, FF, y_f16, FF, T512, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));

    /* 1. T=1 NVFP4 matvec bandwidth (gate + up + down = 3 * 74.8 MB = 224.4 MB). */
    const double ffn_bytes = (double)(2 * w_ff_bytes + w_down_bytes);
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_matvec_nvfp4_segments(gu_segs, 2, H, x_f32, H, 1, stream));
        (void)RF_HIP_CHECK(rf_matvec_nvfp4_segments(&dn_seg, 1, FF, x_f32, FF, 1, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.nvfp4_ffn_t1_bw", (ffn_bytes / 1e9) / (ms_t1 / 1e3), "GB/s", "higher");

    /* 2. T=16 WMMA16 fused SwiGLU + down (speculative verification). */
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_gemm_swiglu(RF_NVFP4, w_gate, 1.0f, w_up, 1.0f, FF, H, x_f16, H, T16,
                                          nullptr, y_f16, FF, stream));
        (void)RF_HIP_CHECK(
            rf_gemm_wmma16_segments(RF_NVFP4, &dn_seg, 1, FF, y_f16, FF, T16, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_t16 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.nvfp4_ffn_t16_ms", ms_t16, "ms", "lower");

    /* 3. T=512 WMMA48 prefill FFN (ms per layer). */
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_gemm_swiglu(RF_NVFP4, w_gate, 1.0f, w_up, 1.0f, FF, H, x_f16, H, T512,
                                          nullptr, y_f16, FF, stream));
        (void)RF_HIP_CHECK(rf_gemm_nvfp4_segments(&dn_seg, 1, FF, y_f16, FF, T512, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_t512 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.nvfp4_ffn_t512_ms", ms_t512, "ms", "lower");

    /* 4. T=16 Split-K 16:1 GQA decode at 4096 and 32768 context. */
    const struct rf_muse_gqa_decode_args gqa = {
        .q16 = q16,
        .k_cache = kc,
        .v_cache = vc,
        .part_o = po,
        .part_m = pm,
        .part_l = pl,
        .out = y_f32,
        .tokens = T16,
        .pos0 = CTX - T16,
        .window = 0,
        .ring_cap = 0,
        .keys_per_split = 256,
    };
    (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_gqa = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.gqa16_t16_4k_ms", ms_gqa, "ms", "lower");

    /* 5. T=16 Split-K 16:1 GQA decode at 32768 context (13 global layers total ms). */
    enum {
        CTX32 = 32768,
        DF_CTX = 2048,
        DF_RING = 2560,
        DF_KV = 1024
    };
    uint16_t *kc32 = dev_alloc((size_t)CTX32 * KV * sizeof(uint16_t));
    uint16_t *vc32 = dev_alloc((size_t)CTX32 * KV * sizeof(uint16_t));
    const struct rf_muse_gqa_decode_args gqa32 = {
        .q16 = q16,
        .k_cache = kc32,
        .v_cache = vc32,
        .part_o = po,
        .part_m = pm,
        .part_l = pl,
        .out = y_f32,
        .tokens = T16,
        .pos0 = CTX32 - T16,
        .window = 0,
        .ring_cap = 0,
        .keys_per_split = 1024,
    };
    (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa32, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa32, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_gqa32 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.gqa16_t16_32k_ms", ms_gqa32, "ms", "lower");

    /* 5b. Packed Q4 T=16 Split-K 16:1 GQA decode at 32768 context. */
    uint8_t *kc32_q4 = dev_alloc((size_t)CTX32 * RF_MUSE_OP_KV_Q4_ROW_BYTES);
    uint8_t *vc32_q4 = dev_alloc((size_t)CTX32 * RF_MUSE_OP_KV_Q4_ROW_BYTES);
    const struct rf_muse_gqa_decode_args gqa32_q4 = {
        .q16 = q16,
        .k_cache_q4 = kc32_q4,
        .v_cache_q4 = vc32_q4,
        .part_o = po,
        .part_m = pm,
        .part_l = pl,
        .out = y_f32,
        .tokens = T16,
        .pos0 = CTX32 - T16,
        .window = 0,
        .ring_cap = 0,
        .keys_per_split = 1024,
    };
    (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa32_q4, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_muse_gqa_decode(&gqa32_q4, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_gqa32_q4 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.gqa16_q4_t16_32k_ms", ms_gqa32_q4, "ms", "lower");
    (void)hipFree(vc32_q4);
    (void)hipFree(kc32_q4);

    /* 6. DFlash-2 non-causal 4:1 GQA at 2048 context (per layer ms). */
    uint16_t *df_kc = dev_alloc((size_t)DF_RING * DF_KV * sizeof(uint16_t));
    uint16_t *df_vc = dev_alloc((size_t)DF_RING * DF_KV * sizeof(uint16_t));
    const struct rf_muse_dflash_attn_args dfa = {
        .q = x_f32,
        .k_ctx = df_kc,
        .v_ctx = df_vc,
        .k_blk = x_f32,
        .v_blk = x_f32,
        .part_o = po,
        .part_m = pm,
        .part_l = pl,
        .out = y_f32,
        .block = T16,
        .ctx_len = DF_CTX,
        .window = DF_CTX,
        .ring_cap = DF_RING,
        .max_splits = 32,
        .scale = 0.0883883476f,
    };
    (void)RF_HIP_CHECK(rf_muse_dflash_attention(&dfa, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        (void)RF_HIP_CHECK(rf_muse_dflash_attention(&dfa, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_df = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "muse.dflash_attn_2k_ms", ms_df, "ms", "lower");

    (void)hipFree(df_vc);
    (void)hipFree(df_kc);
    (void)hipFree(vc32);
    (void)hipFree(kc32);

    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    (void)hipStreamDestroy(stream);
    (void)hipFree(pl);
    (void)hipFree(pm);
    (void)hipFree(po);
    (void)hipFree(vc);
    (void)hipFree(kc);
    (void)hipFree(q16);
    (void)hipFree(y_f16);
    (void)hipFree(y_f32);
    (void)hipFree(x_f16);
    (void)hipFree(x_f32);
    (void)hipFree(w_down);
    (void)hipFree(w_up);
    (void)hipFree(w_gate);
    return 0;
}

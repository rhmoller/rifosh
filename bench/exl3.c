/*
 * Synthetic GPU microbenchmark of EXL3 kernels at Muse Glimmer 1.5 shapes:
 *   bench_exl3 [--json]
 *
 *   exl3.ffn_3p5_t1_bw     FFN gate+up+down (6656<->19968) at 3.5 bpw MUL1, T=1 (GB/s)
 *   exl3.ffn_3p5_t16_ms    FFN gate+up+down at 3.5 bpw MUL1, T=16 batch_invariant (ms/layer)
 *   exl3.ffn_3p5_t512_ms   FFN gate+up+down at 3.5 bpw MUL1, T=512 prefill (ms/layer)
 *   exl3.qkvgo_4p0_t1_bw   Q+K+V+G+O (6656->8192/1024/1024/8192, 8192->6656) 4.0 bpw, T=1 (GB/s)
 *   exl3.head_8p0_t1_bw    lm_head (6656->202112) at 8.0 bpw MUL1, T=1 (GB/s)
 *   exl3.head_8p0_t16_ms   lm_head (6656->202112) at 8.0 bpw MUL1, T=16 (ms)
 */

#include "rf_exl3.h"
#include "rf_exl3_ops.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_muse.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void *dev_alloc(size_t bytes)
{
    void *p = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&p, bytes)) || !RF_HIP_CHECK(hipMemset(p, 0x3c, bytes))) {
        exit(1);
    }
    return p;
}

static size_t trellis_bytes(uint32_t k, uint32_t n_pad, uint8_t bits, bool half_bit)
{
    return (size_t)(k / 16U) * (size_t)(n_pad / 16U) * rf_exl3_tile_bytes(bits, half_bit);
}

struct owned_weight {
    uint16_t *trellis;
    uint16_t *suh;
    uint16_t *svh;
    struct rf_exl3_weight w;
    size_t bytes;
};

static struct owned_weight make_weight(uint32_t k, uint32_t rows, uint8_t bits, bool half_bit)
{
    const uint32_t n_pad = (rows + 127U) & ~127U;
    const size_t tbytes = trellis_bytes(k, n_pad, bits, half_bit);
    uint16_t *trellis = dev_alloc(tbytes);
    uint16_t *suh = dev_alloc((size_t)k * sizeof(uint16_t));
    uint16_t *svh = dev_alloc((size_t)n_pad * sizeof(uint16_t));
    return (struct owned_weight){
        .trellis = trellis,
        .suh = suh,
        .svh = svh,
        .w =
            {
                .trellis = trellis,
                .suh = suh,
                .svh = svh,
                .k = k,
                .rows = rows,
                .n_pad = n_pad,
                .bits = bits,
                .half_bit = half_bit,
                .cb = RF_EXL3_MUL1,
            },
        .bytes = tbytes,
    };
}

static void free_weight(const struct owned_weight *ow)
{
    (void)hipFree(ow->trellis);
    (void)hipFree(ow->suh);
    (void)hipFree(ow->svh);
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

static void run_exl3(const struct rf_exl3_weight *w, const float *x, uint16_t *xh, uint32_t tokens,
                     float *y, bool batch_inv, hipStream_t stream)
{
    (void)RF_HIP_CHECK(rf_exl3_had128_in(x, nullptr, w->k, w->suh, w->k, tokens, xh, stream));
    (void)RF_HIP_CHECK(rf_exl3_linear(w, xh, tokens, y, w->rows, nullptr, 0, batch_inv, stream));
}

static void bench_moe_and_ple(bool json, const float *x_f32, hipStream_t stream, hipEvent_t e0,
                              hipEvent_t e1)
{
    /* Inkling 2 Mini MoE (E=128, top-8, K=2304, FF=1152, 3.0 bpw MUL1) T=1 and T=512 */
    enum {
        E = 128,
        USED = 8,
        MK = 2304,
        MFF = 1152,
        MPICKS = 512 * USED
    };
    const size_t gu_u16 = (size_t)(MK / 16U) * (MFF / 16U) * rf_exl3_tile_u16(3, false);
    const size_t dn_u16 = (size_t)(MFF / 16U) * (MK / 16U) * rf_exl3_tile_u16(3, false);
    uint16_t *t_g = dev_alloc((size_t)E * gu_u16 * 2U);
    uint16_t *t_u = dev_alloc((size_t)E * gu_u16 * 2U);
    uint16_t *t_d = dev_alloc((size_t)E * dn_u16 * 2U);
    uint16_t *s_k = dev_alloc((size_t)E * MK * 2U);
    uint16_t *s_f = dev_alloc((size_t)E * MFF * 2U);
    uint16_t *xh_g = dev_alloc((size_t)MPICKS * MK * 2U);
    uint16_t *xh_u = dev_alloc((size_t)MPICKS * MK * 2U);
    uint16_t *xh_d = dev_alloc((size_t)MPICKS * MFF * 2U);
    float *m_g = dev_alloc((size_t)MPICKS * MFF * sizeof(float));
    float *m_u = dev_alloc((size_t)MPICKS * MFF * sizeof(float));
    float *m_out = dev_alloc((size_t)MPICKS * MK * sizeof(float));
    int32_t h_ids[MPICKS];
    for (int i = 0; i < MPICKS; i++) {
        h_ids[i] = i % E;
    }
    int32_t *d_ids = dev_alloc(sizeof h_ids);
    (void)RF_HIP_CHECK(hipMemcpy(d_ids, h_ids, sizeof h_ids, hipMemcpyHostToDevice));
    struct rf_moe_sorted *d_sorted = dev_alloc(sizeof *d_sorted);
    (void)RF_HIP_CHECK(rf_moe_sort(d_ids, MPICKS, E, d_sorted, stream));
    (void)RF_HIP_CHECK(rf_exl3_moe_pack64(d_sorted, stream));
    const struct rf_exl3_moe_weights wg = {.trellis = t_g,
                                           .suh = s_k,
                                           .svh = s_f,
                                           .trellis_stride_u16 = gu_u16,
                                           .n_experts = E,
                                           .k = MK,
                                           .n_pad = MFF,
                                           .rows = MFF,
                                           .bits = 3,
                                           .cb = RF_EXL3_MUL1};
    const struct rf_exl3_moe_weights wu = {.trellis = t_u,
                                           .suh = s_k,
                                           .svh = s_f,
                                           .trellis_stride_u16 = gu_u16,
                                           .n_experts = E,
                                           .k = MK,
                                           .n_pad = MFF,
                                           .rows = MFF,
                                           .bits = 3,
                                           .cb = RF_EXL3_MUL1};
    const struct rf_exl3_moe_weights wd = {.trellis = t_d,
                                           .suh = s_f,
                                           .svh = s_k,
                                           .trellis_stride_u16 = dn_u16,
                                           .n_experts = E,
                                           .k = MFF,
                                           .n_pad = MK,
                                           .rows = MK,
                                           .bits = 3,
                                           .cb = RF_EXL3_MUL1};
    const uint32_t max_tiles = MPICKS / 64U + E;
    bool had_done = true;
    (void)RF_HIP_CHECK(rf_exl3_moe_had128_in_dual(x_f32, nullptr, MK, s_k, s_k, d_ids, MK, USED,
                                                  USED, xh_g, xh_u, stream));
    (void)RF_HIP_CHECK(rf_exl3_moe_matvec_dual(&wg, &wu, xh_g, xh_u, d_ids, nullptr, USED, m_g, m_u,
                                               &had_done, stream));
    (void)RF_HIP_CHECK(rf_exl3_moe_swiglu_had128_in(m_g, m_u, had_done ? nullptr : s_f,
                                                    had_done ? nullptr : s_f, 4.0f, 25.0f, s_f,
                                                    d_ids, MFF, USED, xh_d, stream));
    (void)RF_HIP_CHECK(rf_exl3_moe_matvec(&wd, xh_d, d_ids, nullptr, USED, m_out, stream));
    (void)RF_HIP_CHECK(
        rf_exl3_moe_gemm_dual(&wg, &wu, xh_g, xh_u, d_sorted, max_tiles, m_g, m_u, stream));
    (void)RF_HIP_CHECK(rf_exl3_moe_gemm(&wd, xh_d, d_sorted, max_tiles, m_out, stream));
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 48; i++) {
        (void)RF_HIP_CHECK(rf_exl3_moe_had128_in_dual(x_f32, nullptr, MK, s_k, s_k, d_ids, MK, USED,
                                                      USED, xh_g, xh_u, stream));
        (void)RF_HIP_CHECK(rf_exl3_moe_matvec_dual(&wg, &wu, xh_g, xh_u, d_ids, nullptr, USED, m_g,
                                                   m_u, &had_done, stream));
        (void)RF_HIP_CHECK(rf_exl3_moe_swiglu_had128_in(m_g, m_u, had_done ? nullptr : s_f,
                                                        had_done ? nullptr : s_f, 4.0f, 25.0f, s_f,
                                                        d_ids, MFF, USED, xh_d, stream));
        (void)RF_HIP_CHECK(rf_exl3_moe_matvec(&wd, xh_d, d_ids, nullptr, USED, m_out, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_moe_t1 = elapsed_ms(e0, e1);
    const double moe_t1_bytes = 48.0 * 8.0 * 3.0 * (double)gu_u16 * 2.0;
    report(json, "exl3.ink_moe_48v_t1_ms", ms_moe_t1, "ms", "lower");
    report(json, "exl3.ink_moe_48v_t1_bw", (moe_t1_bytes / 1e9) / (ms_moe_t1 / 1e3), "GB/s",
           "higher");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 4; i++) {
        (void)RF_HIP_CHECK(rf_exl3_moe_had128_in_dual(x_f32, nullptr, MK, s_k, s_k, d_ids, MK,
                                                      MPICKS, USED, xh_g, xh_u, stream));
        (void)RF_HIP_CHECK(
            rf_exl3_moe_gemm_dual(&wg, &wu, xh_g, xh_u, d_sorted, max_tiles, m_g, m_u, stream));
        (void)RF_HIP_CHECK(rf_exl3_moe_swiglu_had128_in(m_g, m_u, nullptr, nullptr, 4.0f, 25.0f,
                                                        s_f, d_ids, MFF, MPICKS, xh_d, stream));
        (void)RF_HIP_CHECK(rf_exl3_moe_gemm(&wd, xh_d, d_sorted, max_tiles, m_out, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_moe_t512_1v = elapsed_ms(e0, e1) / 4.0;
    report(json, "exl3.ink_moe_48v_t512_ms", ms_moe_t512_1v * 48.0, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 4; i++) {
        (void)RF_HIP_CHECK(
            rf_exl3_moe_gemm_dual(&wg, &wu, xh_g, xh_u, d_sorted, max_tiles, m_g, m_u, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.ink_moe_gu_t512_ms", (elapsed_ms(e0, e1) / 4.0) * 48.0, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < 4; i++) {
        (void)RF_HIP_CHECK(rf_exl3_moe_gemm(&wd, xh_d, d_sorted, max_tiles, m_out, stream));
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.ink_moe_dn_t512_ms", (elapsed_ms(e0, e1) / 4.0) * 48.0, "ms", "lower");

    (void)hipFree(d_sorted);
    (void)hipFree(d_ids);
    (void)hipFree(m_out);
    (void)hipFree(m_u);
    (void)hipFree(m_g);
    (void)hipFree(xh_d);
    (void)hipFree(xh_u);
    (void)hipFree(xh_g);
    (void)hipFree(s_f);
    (void)hipFree(s_k);
    (void)hipFree(t_d);
    (void)hipFree(t_u);
    (void)hipFree(t_g);

    /* CPU ring dequant cost for Qwen4 PLE (512 * 16 = 8192 rows of dim=128, 8-bit) */
    const uint16_t packed[65] = {0x3c00U};
    float out[128];
    struct timespec t0 = {0};
    struct timespec t1 = {0};
    (void)timespec_get(&t0, TIME_UTC);
    for (int r = 0; r < 512 * 16; r++) {
        (void)rf_exl3_dequant_ring(packed, 128, 8, nullptr, nullptr, out);
    }
    (void)timespec_get(&t1, TIME_UTC);
    const double ms =
        ((double)(t1.tv_sec - t0.tv_sec) * 1e3) + ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-6);
    report(json, "exl3.ple_ring_8192_ms", ms, "ms", "lower");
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
        VOCAB = RF_MUSE_VOCAB,
        T16 = 16,
        T512 = 512,
        ITERS = 10,
    };

    const struct owned_weight w_gate = make_weight(H, FF, 3, true);
    const struct owned_weight w_up = make_weight(H, FF, 3, true);
    const struct owned_weight w_down = make_weight(FF, H, 3, true);
    const struct owned_weight w_q = make_weight(H, Q, 4, false);
    const struct owned_weight w_k = make_weight(H, KV, 4, false);
    const struct owned_weight w_v = make_weight(H, KV, 4, false);
    const struct owned_weight w_g = make_weight(H, Q, 4, false);
    const struct owned_weight w_o = make_weight(Q, H, 4, false);
    const struct owned_weight w_head = make_weight(H, VOCAB, 8, false);

    float *x_f32 = dev_alloc((size_t)T512 * FF * sizeof(float));
    uint16_t *xh = dev_alloc((size_t)T512 * FF * sizeof(uint16_t));
    float *y_f32 = dev_alloc((size_t)T16 * VOCAB * sizeof(float));
    float *y_ff = dev_alloc((size_t)T512 * FF * sizeof(float));

    hipStream_t stream = nullptr;
    hipEvent_t e0 = nullptr;
    hipEvent_t e1 = nullptr;
    if (!RF_HIP_CHECK(hipStreamCreate(&stream)) || !RF_HIP_CHECK(hipEventCreate(&e0)) ||
        !RF_HIP_CHECK(hipEventCreate(&e1))) {
        return 1;
    }

    /* Warmup */
    run_exl3(&w_gate.w, x_f32, xh, 1, y_ff, false, stream);
    run_exl3(&w_gate.w, x_f32, xh, T16, y_ff, true, stream);
    run_exl3(&w_gate.w, x_f32, xh, T512, y_ff, false, stream);
    run_exl3(&w_head.w, x_f32, xh, 1, y_f32, false, stream);
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));

    const double ffn_bytes = (double)(w_gate.bytes + w_up.bytes + w_down.bytes);
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_up.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_down.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_ffn_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.ffn_3p5_t1_bw", (ffn_bytes / 1e9) / (ms_ffn_t1 / 1e3), "GB/s", "higher");
    report(json, "exl3.ffn_3p5_t1_ms", ms_ffn_t1, "ms", "lower");

    /* Split FFN: gate vs down */
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_gate_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.gate_3p5_t1_bw", ((double)w_gate.bytes / 1e9) / (ms_gate_t1 / 1e3), "GB/s",
           "higher");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_down.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_down_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.down_3p5_t1_bw", ((double)w_down.bytes / 1e9) / (ms_down_t1 / 1e3), "GB/s",
           "higher");

    const struct owned_weight w_gate4 = make_weight(H, FF, 4, false);

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, 4, y_ff, false, stream);
        run_exl3(&w_up.w, x_f32, xh, 4, y_ff, false, stream);
        run_exl3(&w_down.w, x_f32, xh, 4, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.ffn_3p5_t4_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, T16, y_ff, true, stream);
        run_exl3(&w_up.w, x_f32, xh, T16, y_ff, true, stream);
        run_exl3(&w_down.w, x_f32, xh, T16, y_ff, true, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_ffn_t16 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.ffn_3p5_t16_ms", ms_ffn_t16, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate4.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.gate_4p0_t1_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate4.w, x_f32, xh, T16, y_ff, true, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.gate_4p0_t16_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate4.w, x_f32, xh, T512, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.gate_4p0_t512_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, T16, y_ff, true, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.gate_3p5_t16_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_down.w, x_f32, xh, T16, y_ff, true, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    report(json, "exl3.down_3p5_t16_ms", elapsed_ms(e0, e1) / (double)ITERS, "ms", "lower");

    free_weight(&w_gate4);

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_gate.w, x_f32, xh, T512, y_ff, false, stream);
        run_exl3(&w_up.w, x_f32, xh, T512, y_ff, false, stream);
        run_exl3(&w_down.w, x_f32, xh, T512, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_ffn_t512 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.ffn_3p5_t512_ms", ms_ffn_t512, "ms", "lower");

    const double qkvgo_bytes = (double)(w_q.bytes + w_k.bytes + w_v.bytes + w_g.bytes + w_o.bytes);
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_q.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_k.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_v.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_g.w, x_f32, xh, 1, y_ff, false, stream);
        run_exl3(&w_o.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_qkvgo_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.qkvgo_4p0_t1_bw", (qkvgo_bytes / 1e9) / (ms_qkvgo_t1 / 1e3), "GB/s",
           "higher");

    const double head_bytes = (double)w_head.bytes;
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_head.w, x_f32, xh, 1, y_f32, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_head_t1 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.head_8p0_t1_bw", (head_bytes / 1e9) / (ms_head_t1 / 1e3), "GB/s", "higher");
    report(json, "exl3.head_8p0_t1_ms", ms_head_t1, "ms", "lower");

    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS; i++) {
        run_exl3(&w_head.w, x_f32, xh, T16, y_f32, true, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_head_t16 = elapsed_ms(e0, e1) / (double)ITERS;
    report(json, "exl3.head_8p0_t16_ms", ms_head_t16, "ms", "lower");

    /* Qwen4 7-bit dense GDN (qkv 2048->8192, z 2048->4096, out 4096->2048) T=1 */
    const struct owned_weight w_qkv7 = make_weight(2048, 8192, 7, false);
    const struct owned_weight w_z7 = make_weight(2048, 4096, 7, false);
    const struct owned_weight w_out7 = make_weight(4096, 2048, 7, false);
    const double gdn7_bytes = (double)(w_qkv7.bytes + w_z7.bytes + w_out7.bytes);
    const struct rf_exl3_had_seg gdn_h[2] = {
        {.x_f32 = x_f32, .x_stride = 2048, .suh = w_qkv7.w.suh, .xh = xh},
        {.x_f32 = x_f32, .x_stride = 2048, .suh = w_z7.w.suh, .xh = xh + 2048},
    };
    const struct rf_exl3_linear_seg gdn_l[2] = {
        {.w = &w_qkv7.w, .xh = xh, .y = y_ff, .y_stride = 8192},
        {.w = &w_z7.w, .xh = xh + 2048, .y = y_f32, .y_stride = 4096},
    };
    (void)RF_HIP_CHECK(rf_exl3_had128_in_multi(gdn_h, 2, 2048, 1, stream));
    (void)RF_HIP_CHECK(rf_exl3_linear_segments(gdn_l, 2, 1, false, nullptr, stream));
    run_exl3(&w_out7.w, x_f32, xh, 1, y_ff, false, stream);
    (void)RF_HIP_CHECK(hipStreamSynchronize(stream));
    (void)RF_HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < ITERS * 3; i++) {
        (void)RF_HIP_CHECK(rf_exl3_had128_in_multi(gdn_h, 2, 2048, 1, stream));
        (void)RF_HIP_CHECK(rf_exl3_linear_segments(gdn_l, 2, 1, false, nullptr, stream));
        run_exl3(&w_out7.w, x_f32, xh, 1, y_ff, false, stream);
    }
    (void)RF_HIP_CHECK(hipEventRecord(e1, stream));
    const double ms_gdn7 = elapsed_ms(e0, e1) / (double)(ITERS * 3);
    report(json, "exl3.gdn_7p0_t1_bw", (gdn7_bytes / 1e9) / (ms_gdn7 / 1e3), "GB/s", "higher");
    report(json, "exl3.gdn_7p0_t1_ms", ms_gdn7, "ms", "lower");
    free_weight(&w_out7);
    free_weight(&w_z7);
    free_weight(&w_qkv7);

    bench_moe_and_ple(json, x_f32, stream, e0, e1);

    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    (void)hipStreamDestroy(stream);
    (void)hipFree(y_ff);
    (void)hipFree(y_f32);
    (void)hipFree(xh);
    (void)hipFree(x_f32);
    free_weight(&w_head);
    free_weight(&w_o);
    free_weight(&w_g);
    free_weight(&w_v);
    free_weight(&w_k);
    free_weight(&w_q);
    free_weight(&w_down);
    free_weight(&w_up);
    free_weight(&w_gate);
    return 0;
}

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
#include "rf_muse.h"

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

    const double qkvgo_bytes =
        (double)(w_q.bytes + w_k.bytes + w_v.bytes + w_g.bytes + w_o.bytes);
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

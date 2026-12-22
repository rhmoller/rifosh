/*
 * Shared host helpers for the ViT vision encoders (rf_vision_common.h).
 */
#include "rf_vision_common.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_kernels.h"
#include "rf_loader.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

bool rf_vision_bf16_only(enum rf_qtype type)
{
    return type == RF_BF16;
}

bool rf_vision_read_f32_array(struct rf_loader *l, const char *key, size_t n, float *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, key);
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.type != RF_GGUF_F32 ||
        kv->value.array.count != n) {
        rf_loader_fail(l, "key %s must be an array of %zu floats", key, n);
        return false;
    }
    memcpy(out, kv->value.array.data, n * sizeof *out);
    return true;
}

void *rf_vision_upload_f32_bf16(struct rf_loader *l, const struct rf_gguf_tensor *t0,
                                const struct rf_gguf_tensor *t1, uint32_t rows, uint32_t k_src,
                                uint32_t k_dst, const char *what)
{
    const size_t total = (size_t)rows * k_dst;
    uint16_t *buf = calloc(total, sizeof *buf);
    if (buf == nullptr) {
        rf_loader_fail(l, "out of memory converting %s", what);
        return nullptr;
    }
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < k_src; c++) {
            const size_t src = (size_t)r * k_src + c;
            float w0 = 0.0f;
            float w1 = 0.0f;
            memcpy(&w0, t0->data + src * sizeof w0, sizeof w0);
            if (t1 != nullptr) {
                memcpy(&w1, t1->data + src * sizeof w1, sizeof w1);
            }
            buf[(size_t)r * k_dst + c] = rf_vision_f32_to_bf16(w0 + w1);
        }
    }
    void *dev = rf_loader_device_copy(l, buf, total * sizeof *buf, what);
    free(buf);
    return dev;
}

bool rf_vision_gemm_bf16(const uint8_t *w, const uint16_t *x16, float *y, uint16_t *y16,
                         const float *bias, uint32_t rows, uint32_t k, uint32_t tokens,
                         hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x16, .y = y, .rows = rows, .bias = bias, .y16 = y16};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

bool rf_vision_gemm_bf16_in(const uint8_t *w, const uint16_t *x_bf16, float *y, const float *bias,
                            uint32_t rows, uint32_t k, uint32_t tokens, hipStream_t stream)
{
    const struct rf_q4_k_segment seg = {
        .weights = w, .x16 = x_bf16, .y = y, .rows = rows, .bias = bias, .x_bf16 = true};
    return RF_HIP_CHECK(rf_gemm_bf16(&seg, k, tokens, 1, nullptr, stream));
}

bool rf_vision_emit_trace(rf_vision_trace_fn trace, void *ctx, const char *name, int layer,
                          float *dev, size_t count, hipStream_t stream)
{
    if (trace == nullptr) {
        return true;
    }
    float *host = malloc(count * sizeof *host);
    if (host == nullptr) {
        return false;
    }
    bool ok = RF_HIP_CHECK(hipStreamSynchronize(stream)) &&
              RF_HIP_CHECK(hipMemcpy(host, dev, count * sizeof *host, hipMemcpyDeviceToHost));
    if (ok && trace(ctx, name, layer, host, count)) {
        ok = RF_HIP_CHECK(hipMemcpy(dev, host, count * sizeof *host, hipMemcpyHostToDevice));
    }
    free(host);
    return ok;
}

bool rf_vision_step_progress(rf_vision_progress_fn progress, void *ctx, uint32_t step,
                             uint32_t total, hipStream_t stream, bool *cancelled)
{
    if (progress == nullptr) {
        return true;
    }
    if (!RF_HIP_CHECK(hipStreamSynchronize(stream))) {
        return false;
    }
    if (!progress(ctx, step, total)) {
        if (cancelled != nullptr) {
            *cancelled = true;
        }
        return false;
    }
    return true;
}

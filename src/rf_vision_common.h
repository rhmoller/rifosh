#ifndef RF_VISION_COMMON_H
#define RF_VISION_COMMON_H

/*
 * Shared host helpers for the ViT vision encoders (rf_*_vision.c): mmproj metadata / F32->BF16
 * weight upload, 256-byte aligned device scratch carving, BF16 GEMM dispatch, trace hooks, and
 * stepped progress/cancellation. Knows no model family (core module in tools/layers.py).
 */

#include "rf_gguf.h"
#include "rf_loader.h"
#include "rf_quant.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef bool (*rf_vision_progress_fn)(void *ctx, uint32_t step, uint32_t total);
typedef bool (*rf_vision_trace_fn)(void *ctx, const char *name, int layer, float *values,
                                   size_t count);

/* Matrix qtype filter for rf_loader_matrix: accepts BF16 only. */
bool rf_vision_bf16_only(enum rf_qtype type);

/* IEEE-754 F32 -> BF16 round-to-nearest-even (preserving quiet NaN). */
static inline uint16_t rf_vision_f32_to_bf16(float x)
{
    uint32_t u = 0;
    memcpy(&u, &x, sizeof u);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16) | 64U);
    }
    return (uint16_t)((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

/* Reads an F32 array key of exact length `n` from l->g into `out`; fails `l` on mismatch. */
bool rf_vision_read_f32_array(struct rf_loader *l, const char *key, size_t n, float *out);

/* Converts an F32 [rows x k_src] tensor (or the sum t0 + t1 when t1 != nullptr) into a
 * zero-padded BF16 [rows x k_dst] device buffer via rf_loader_device_copy. */
[[nodiscard]] void *rf_vision_upload_f32_bf16(struct rf_loader *l, const struct rf_gguf_tensor *t0,
                                              const struct rf_gguf_tensor *t1, uint32_t rows,
                                              uint32_t k_src, uint32_t k_dst, const char *what);

/* Two-pass 256-byte aligned device scratch allocator (base == nullptr measures total bytes). */
struct rf_vision_carve {
    uint8_t *base;
    size_t used;
};

static inline size_t rf_vision_align256(size_t n)
{
    return (n + 255U) & ~(size_t)255U;
}

static inline void *rf_vision_take(struct rf_vision_carve *c, size_t count, size_t elem)
{
    const size_t at = rf_vision_align256(c->used);
    c->used = at + count * elem;
    return c->base != nullptr ? c->base + at : nullptr;
}

/* Single-segment BF16-weight GEMM wrappers (x16 in f16 vs bf16). */
[[nodiscard]] bool rf_vision_gemm_bf16(const uint8_t *w, const uint16_t *x16, float *y,
                                       uint16_t *y16, const float *bias, uint32_t rows, uint32_t k,
                                       uint32_t tokens, hipStream_t stream);
[[nodiscard]] bool rf_vision_gemm_bf16_in(const uint8_t *w, const uint16_t *x_bf16, float *y,
                                          const float *bias, uint32_t rows, uint32_t k,
                                          uint32_t tokens, hipStream_t stream);

/* Downloads `count` floats from `dev`, invokes `trace` (when non-null), and re-uploads if the
 * callback replaced values (for layer-by-layer golden verification). */
[[nodiscard]] bool rf_vision_emit_trace(rf_vision_trace_fn trace, void *ctx, const char *name,
                                        int layer, float *dev, size_t count, hipStream_t stream);

/* Synchronizes `stream` and reports progress step/total; sets *cancelled = true and returns false
 * when the callback requests cancellation, or returns false with *cancelled unchanged on HIP
 * error. No-op (returns true) when progress == nullptr. */
[[nodiscard]] bool rf_vision_step_progress(rf_vision_progress_fn progress, void *ctx, uint32_t step,
                                           uint32_t total, hipStream_t stream, bool *cancelled);

#endif

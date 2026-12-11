#ifndef RF_KERNELS_INKLING_COMMON_H
#define RF_KERNELS_INKLING_COMMON_H

// What Inkling's small kernels share beyond prim/ (inkling_ops.hip, inkling_mix.hip,
// inkling_attention.hip, inkling_control.hip): the router's row product, graph::clip of a row and
// the short convolution. In an anonymous namespace, as prim/math.h says.

#include "inkling_router.h"
#include "prim/math.h"
#include "prim/norm.h"
#include "prim/reduce.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using rf_routing::matvec_f32_row;

// --- Clip and short convolution (also the attention inputs') -------------------------------

// graph::clip of one row of dim floats by one wave (lane 0..31), in place.
[[maybe_unused]] __device__ void clip_row(float *row, const float *s, uint32_t dim, unsigned lane,
                                          float threshold, float tau)
{
    double sum = 0.0;
    for (unsigned i = lane; i < dim; i += wave) {
        const float v = s != nullptr ? row[i] * s[i] : row[i];
        row[i] = v;
        sum += static_cast<double>(v * v);
    }
    sum = wave_sum(sum);
    // ggml_l2_norm: x * (1 / max(sqrt(sum), eps)), the root taken in float.
    const float inv = 1.0f / fmaxf(sqrtf(static_cast<float>(sum)), threshold);
    for (unsigned i = lane; i < dim; i += wave) {
        float v = row[i] * inv * threshold;
        if (tau != 1.0f) {
            v *= tau;
        }
        row[i] = v;
    }
}

// Channel c of graph::convolve (rf_inkling_short_conv) over `tokens` tokens, token t's input at
// x[t * stride + c] and output at y[t * stride + c] (x and y may alias); token t's taps at
// taps + t * taps_stride. The history moves on by all the tokens; with backup, its old
// values and the inputs go to backup + c * RF_INKLING_CONV_BACKUP (rf_inkling_conv_rollback).
[[maybe_unused]] __device__ void conv_tokens(const float *x, size_t stride, const float *weight,
                                             const float *taps, size_t taps_stride,
                                             uint32_t per_head, float *history, float *backup,
                                             unsigned c, float inv_scale, uint32_t tokens, float *y)
{
    float *h = history + static_cast<size_t>(c) * 3;
    float h0 = h[0];
    float h1 = h[1];
    float h2 = h[2];
    float *b =
        backup != nullptr ? backup + static_cast<size_t>(c) * RF_INKLING_CONV_BACKUP : nullptr;
    if (b != nullptr) {
        b[0] = h0;
        b[1] = h1;
        b[2] = h2;
    }
    const float *k = weight + static_cast<size_t>(c) * 4;
    for (unsigned t = 0; t < tokens; t++) {
        const float cur = x[t * stride + c];
        if (b != nullptr) {
            b[3 + t] = cur;
        }
        const float w[4] = {h0, h1, h2, cur};
        float s = 0.0f;
        for (unsigned j = 0; j < 4; j++) {
            s += w[j] * k[j];
        }
        if (taps != nullptr) {
            const float *tp = taps + t * taps_stride + static_cast<size_t>(c / per_head) * 4;
            for (unsigned lag = 0; lag < 4; lag++) {
                s = s + w[3 - lag] * tp[lag];
            }
        }
        y[t * stride + c] = (cur + s) * inv_scale;
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    h[0] = h0;
    h[1] = h1;
    h[2] = h2;
}

// One output of the causal convolution from its window (oldest first) and the token's own
// input: conv_tokens' arithmetic in the same shape, so the same bits.
[[maybe_unused]] __device__ float conv_window(float h0, float h1, float h2, float cur,
                                              const float *k, const float *tp, float inv_scale)
{
    const float w[4] = {h0, h1, h2, cur};
    float s = 0.0f;
    for (unsigned j = 0; j < 4; j++) {
        s += w[j] * k[j];
    }
    if (tp != nullptr) {
        for (unsigned lag = 0; lag < 4; lag++) {
            s = s + w[3 - lag] * tp[lag];
        }
    }
    return (cur + s) * inv_scale;
}

// Tokens first .. end - 1 of channel c (y apart from x): the window starts from the old
// history (first 0) or the three inputs before first, so chunks go in parallel. The chunk with
// token 0 is the only reader of the old history; it leaves the new one, the last three inputs.
[[maybe_unused]] __device__ void conv_chunk(const float *x, size_t stride, const float *weight,
                                            const float *taps, size_t taps_stride,
                                            uint32_t per_head, float *history, unsigned c,
                                            float inv_scale, uint32_t first, uint32_t end,
                                            uint32_t tokens, float *y)
{
    float *h = history + static_cast<size_t>(c) * 3;
    const auto input = [&](uint32_t t) { return x[t * stride + c]; };
    float h0 = first == 0 ? h[0] : input(first - 3);
    float h1 = first == 0 ? h[1] : input(first - 2);
    float h2 = first == 0 ? h[2] : input(first - 1);
    const float *k = weight + static_cast<size_t>(c) * 4;
    for (uint32_t t = first; t < end; t++) {
        const float cur = input(t);
        const float *tp = taps != nullptr
                              ? taps + t * taps_stride + static_cast<size_t>(c / per_head) * 4
                              : nullptr;
        y[t * stride + c] = conv_window(h0, h1, h2, cur, k, tp, inv_scale);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
    if (first == 0) {
        const bool all = end == tokens; // else tokens > 3: the last three are inputs
        h[0] = all ? h0 : input(tokens - 3);
        h[1] = all ? h1 : input(tokens - 2);
        h[2] = all ? h2 : input(tokens - 1);
    }
}

} // namespace

#endif

// Inkling's small kernels of a layer visit (rf_inkling_ops.h) that are not the mix (mix.hip),
// the loop controllers (control.hip) or attention (attention.hip): the clip, the short
// convolution, the key and value store and the router. Written for correctness and for
// llama.cpp's rounding order first.

#include "inkling_common.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"
#include "router.h"
#include "weighted_sum.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

// --- Clip ------------------------------------------------------------------------------------

// One wave per head.
__global__ __launch_bounds__(threads) void clip_kernel(float *x, const float *scale, uint32_t heads,
                                                       uint32_t dim, float threshold, float tau)
{
    const unsigned head = blockIdx.x * waves_per_group + threadIdx.x / wave;
    if (head >= heads) {
        return;
    }
    clip_row(x + static_cast<size_t>(head) * dim,
             scale != nullptr ? scale + static_cast<size_t>(head) * dim : nullptr, dim,
             threadIdx.x % wave, threshold, tau);
}

// --- Short convolution -----------------------------------------------------------------------

constexpr uint32_t conv_tokens_per_group = 8;

// grid (channels, chunks of conv_tokens_per_group tokens)
__global__ void short_conv_parallel_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t first = blockIdx.y * conv_tokens_per_group;
    const uint32_t end = min(a.tokens, first + conv_tokens_per_group);
    if (c >= a.channels) {
        return;
    }
    conv_chunk(a.x, a.channels, a.weight, a.taps, a.taps_stride, a.per_head, a.history, c,
               a.inv_scale, first, end, a.tokens, a.y);
    if (a.sum != nullptr) {
        for (uint32_t t = first; t < end; t++) {
#pragma clang fp contract(off)
            const size_t at = static_cast<size_t>(t) * a.channels + c;
            a.sum[at] = a.base[at] + a.y[at];
        }
    }
}

__global__ void short_conv_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.channels) {
        conv_tokens(a.x, a.channels, a.weight, a.taps, a.taps_stride, a.per_head, a.history,
                    a.backup, c, a.inv_scale, a.tokens, a.y);
    }
}

// Channel c's convolution of a.x (or what is already in a.y, x == a.y) and the add.
__device__ void conv_add_channel(const rf_conv_args &a, const float *x, unsigned c)
{
    conv_tokens(x, a.channels, a.weight, nullptr, 0, 1, a.history, a.backup, c, a.inv_scale,
                a.tokens, a.y);
    for (unsigned t = 0; t < a.tokens; t++) {
        // As add_kernel: the convolution's last multiply is rounded first. Contraction
        // would fuse it into this add (it did: the test caught it).
#pragma clang fp contract(off)
        const size_t at = static_cast<size_t>(t) * a.channels + c;
        a.sum[at] = a.base[at] + a.y[at];
    }
}

__global__ void short_conv_add_kernel(rf_conv_args a)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.channels) {
        conv_add_channel(a, a.x, c);
    }
}

// short_conv_add_kernel on the experts' weighted sum (picked): a wave per token forms its sums
// for the workgroup's 32 channels into y, all at once; then the first wave runs the channels'
// convolutions over them. One thread per channel doing all of it waited on its loads one
// token after another, in 9 workgroups.
static_assert(threads / wave == RF_BATCH_MAX);

__global__ __launch_bounds__(threads) void short_conv_experts_kernel(rf_conv_args a)
{
    const unsigned t = threadIdx.x / wave;
    const unsigned c = blockIdx.x * wave + threadIdx.x % wave;
    if (t < a.tokens && c < a.channels) {
        a.y[static_cast<size_t>(t) * a.channels + c] = weighted_row(
            a.picked + static_cast<size_t>(t) * a.n_used * a.channels,
            a.expert_weights + static_cast<size_t>(t) * a.n_used, a.n_used, a.channels, c);
    }
    __syncthreads(); // the global writes, visible to the workgroup
    if (t == 0 && c < a.channels) {
        conv_add_channel(a, a.y, c);
    }
}

// Back to the history after `accepted` of a batch's tokens (rf_conv_rollback).
__global__ void conv_rollback_kernel(float *history, const float *backup, size_t channels,
                                     uint32_t accepted)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float *b = backup + c * RF_CONV_BACKUP;
    float *h = history + c * 3;
    // the last three of [b0, b1, b2, x_0 .. x_{accepted-1}]
    for (unsigned i = 0; i < 3; i++) {
        h[i] = b[accepted + i];
    }
}

__global__ void store_kv_kernel(const float *k, const float *v, uint32_t width, uint16_t *k_row,
                                uint16_t *v_row)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        k_row[i] = float_to_half_bits(k[i]);
        v_row[i] = float_to_half_bits(v[i]);
    }
}

// --- Router ----------------------------------------------------------------------------------

using rf_routing::group_picks;
using rf_routing::route;
using rf_routing::router_max_experts;
using rf_routing::router_max_used;
using rf_routing::router_waves;

__global__ void group_kernel(const int32_t *ids, uint32_t n, rf_moe_groups *groups)
{
    group_picks(ids, n, groups);
}

__global__ __launch_bounds__(router_max_experts) void router_kernel(const float *logits,
                                                                    const float *bias,
                                                                    uint32_t n_expert,
                                                                    uint32_t n_used, float *probs,
                                                                    int32_t *ids, float *norm)
{
    const size_t t = blockIdx.x; // a workgroup per token
    route(logits + t * n_expert, bias, n_expert, n_used,
          probs != nullptr ? probs + t * n_expert : nullptr, ids + t * n_used, norm + t * n_used,
          1.0f, nullptr);
}

__global__ __launch_bounds__(router_max_experts) void router_f32_kernel(rf_router_f32_args a)
{
    (void)rf_routing::router_f32_block<RF_BATCH_MAX>(a, blockIdx.x, blockIdx.y, gridDim.x);
}

} // namespace

extern "C" hipError_t rf_clip(float *x, const float *scale, uint32_t heads, uint32_t dim,
                              float threshold, float tau, hipStream_t stream)
{
    if (!(threshold > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dim == 0) {
        return hipSuccess;
    }
    clip_kernel<<<groups_for(heads, waves_per_group), threads, 0, stream>>>(x, scale, heads, dim,
                                                                            threshold, tau);
    return hipGetLastError();
}

extern "C" hipError_t rf_short_conv(const rf_conv_args *args, hipStream_t stream)
{
    rf_conv_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    const bool parallel = a.tokens > RF_BATCH_MAX;
    if ((a.taps != nullptr && (a.heads == 0 || a.channels % a.heads != 0)) ||
        a.tokens > (a.backup != nullptr ? uint32_t{RF_BATCH_MAX} : uint32_t{RF_TOKENS_MAX}) ||
        (parallel && a.y == a.x)) {
        return hipErrorInvalidValue;
    }
    if (a.channels == 0) {
        return hipSuccess;
    }
    a.per_head = a.taps != nullptr ? a.channels / a.heads : 1;
    if (a.taps_stride == 0) {
        a.taps_stride = static_cast<size_t>(a.heads) * 4;
    }
    if (a.sum != nullptr && (a.taps != nullptr || a.base == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (a.picked != nullptr && (a.sum == nullptr || a.expert_weights == nullptr || a.n_used == 0 ||
                                a.y == nullptr || parallel)) {
        return hipErrorInvalidValue;
    }
    if (parallel) {
        const dim3 grid(groups_for(a.channels, threads),
                        groups_for(a.tokens, conv_tokens_per_group));
        short_conv_parallel_kernel<<<grid, threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (a.picked != nullptr) {
        short_conv_experts_kernel<<<groups_for(a.channels, wave), threads, 0, stream>>>(a);
    } else if (a.sum != nullptr) {
        short_conv_add_kernel<<<groups_for(a.channels, threads), threads, 0, stream>>>(a);
    } else {
        short_conv_kernel<<<groups_for(a.channels, threads), threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_conv_rollback(float *history, const float *backup, size_t channels,
                                       uint32_t accepted, hipStream_t stream)
{
    if (accepted > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    if (channels == 0) {
        return hipSuccess;
    }
    conv_rollback_kernel<<<groups_for(channels, threads), threads, 0, stream>>>(history, backup,
                                                                                channels, accepted);
    return hipGetLastError();
}

extern "C" hipError_t rf_store_kv(const float *k, const float *v, uint32_t width, uint16_t *k_cache,
                                  uint16_t *v_cache, uint32_t pos, hipStream_t stream)
{
    if (width == 0) {
        return hipSuccess;
    }
    const size_t offset = static_cast<size_t>(pos) * width;
    store_kv_kernel<<<groups_for(width, threads), threads, 0, stream>>>(
        k, v, width, k_cache + offset, v_cache + offset);
    return hipGetLastError();
}

extern "C" hipError_t rf_router(const float *logits, const float *bias, uint32_t n_expert,
                                uint32_t n_used, uint32_t tokens, float *probs, int32_t *ids,
                                float *norm, hipStream_t stream)
{
    if (n_expert == 0 || n_expert > router_max_experts || n_used == 0 || n_used > router_max_used ||
        n_used > n_expert || tokens == 0 || tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    router_kernel<<<tokens, router_max_experts, 0, stream>>>(logits, bias, n_expert, n_used, probs,
                                                             ids, norm);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_group(const int32_t *ids, uint32_t n_picks, rf_moe_groups *groups,
                                   hipStream_t stream)
{
    if (n_picks > RF_MOE_MAX_PICKS || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    group_kernel<<<1, RF_MOE_MAX_PICKS, 0, stream>>>(ids, n_picks, groups);
    return hipGetLastError();
}

extern "C" hipError_t rf_router_f32(const rf_router_f32_args *args, hipStream_t stream)
{
    rf_router_f32_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    a.x_stride = a.x_stride > 0 ? a.x_stride : a.k;
    if (a.n_expert == 0 || a.n_expert > router_max_experts || a.n_used == 0 ||
        a.n_used > router_max_used || a.n_used > a.n_expert || a.k % 4 != 0 ||
        a.x_stride % 4 != 0 || a.tokens > RF_TOKENS_MAX ||
        (a.groups != nullptr && a.tokens * a.n_used > RF_MOE_MAX_PICKS) || !aligned16(a.weights) ||
        !aligned16(a.x) || a.counter == nullptr) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(a.n_expert, router_waves), groups_for(a.tokens, RF_BATCH_MAX));
    router_f32_kernel<<<grid, router_max_experts, 0, stream>>>(a);
    return hipGetLastError();
}

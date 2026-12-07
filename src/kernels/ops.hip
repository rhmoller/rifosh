// The small kernels of a layer visit (rf_ops.h) that are not the mix (mix.hip), the loop
// controllers (control.hip) or attention (attention.hip): norms, the dense matvecs, input
// rounding, elementwise ops, the clip, the short convolution, the router and the argmax.
// Written for correctness and for llama.cpp's rounding order first.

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

// --- Dense matvecs ---------------------------------------------------------------------------

// One wave per row.
__global__ __launch_bounds__(threads) void matvec_f32_kernel(const float *weights, uint32_t rows,
                                                             uint32_t k, const float *x, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const float acc = matvec_f32_row(weights, k, x, row, lane);
    if (lane == 0) {
        y[row] = acc;
    }
}

constexpr unsigned q6_k_block_bytes = 210;

// One wave per row; lane l takes, in each block, weights 128n + l + 32i for n = 0, 1 and
// i = 0..3: the four values one ql/qh byte pair encodes in each half (rf_quant.h). With T
// tokens, each weight is decoded once and applied to every token, in the same order.
//
// With T > 1 the input reads bound the kernel, as in segments_q4_k (moe_q4_k.hip): a lane
// reads 4 bytes of input per weight per token. 200058 rows (the output): 231 GB/s at T = 1,
// 156 at 5, 113 at 8. So a wave computes R rows (waves_per_group apart, so a workgroup's
// waves still read consecutive rows), each lane with the same weights of each row as alone,
// from one read of the input: the same bits (notes/2026-12-04-batch-segments.md).
// From T = 5 on the workgroup stages each block's inputs in LDS (q6_k_staged): 7 tokens' inputs
// (63 KB) do not stay in a CU's vector cache while its waves are at different blocks (a
// guess). It loses at T = 2 (227 -> 189 GB/s) and is even at 3 and 4.
// Rows per wave by T, the best on the output (200058 rows), GB/s at T = 2..8:
// unstaged, R = 1 227 207 177 157 140 124 113; R = 2 216 214 213 180 164 158 139;
// staged from 5, R = 2: 204 176 166 152; R = 3: 206 190 189 174; R = 4: 209 199 187 181;
// R = 5: 185 177 164 160 (notes/2026-12-04-batch-segments.md).
constexpr unsigned q6_k_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 1, 1, 2, 2, 4, 4, 3, 4};
template <unsigned T> constexpr unsigned q6_k_rows = q6_k_rows_by_tokens[T];
template <unsigned T> constexpr bool q6_k_staged = T >= 5;
static_assert(threads == 256); // matvec_q6_k_kernel copies a block's inputs a thread each

// The lane's four quants of half n of a Q6_K block (l + 32 i, i = 0..3, of its 128 weights);
// returns the half's 8 scales.
// Q6_K weights as global memory: with LDS in the kernel (the staged inputs), plain pointers to
// them became flat loads, which also wait on the LDS counter.
using q6_k_global = const __attribute__((address_space(1))) uint8_t;
using q6_k_scales = const __attribute__((address_space(1))) int8_t;

// Only a C-style cast converts to an address space (static_cast and reinterpret_cast refuse).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
__device__ q6_k_global *q6_k_weights(const uint8_t *p)
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast,google-readability-casting): see above
    return (q6_k_global *)p;
}
#pragma clang diagnostic pop

__device__ q6_k_scales *q6_k_half(q6_k_global *block, unsigned n, unsigned l, int (&q)[4])
{
    q6_k_global *low = block + size_t{64} * n;
    const unsigned h = block[128 + 32 * n + l];
    const unsigned lo0 = low[l];
    const unsigned lo1 = low[l + 32];
    q[0] = static_cast<int>((lo0 & 15U) | (h & 3U) << 4) - 32;
    q[1] = static_cast<int>((lo1 & 15U) | ((h >> 2) & 3U) << 4) - 32;
    q[2] = static_cast<int>((lo0 >> 4) | ((h >> 4) & 3U) << 4) - 32;
    q[3] = static_cast<int>((lo1 >> 4) | (h >> 6) << 4) - 32;
    return reinterpret_cast<q6_k_scales *>(block + 192 + size_t{8} * n);
}

// Half n of a block of R rows (scale d[r], quants q[r], scales sc[r]) applied to T tokens'
// inputs (in: the block's first input of token 0).
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots(const float (&d)[R], const int (&q)[R][4],
                               q6_k_scales *const (&sc)[R], const float *in, size_t x_stride,
                               unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float *xs = in + t * x_stride + static_cast<size_t>(128 * n + l);
        const float x0 = xs[0];
        const float x1 = xs[32];
        const float x2 = xs[64];
        const float x3 = xs[96];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x0;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x1;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x2;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x3;
        }
    }
}

// Half n of a block of R rows applied to T tokens, the inputs from LDS: xs[t][n][l] holds
// lane l's four inputs of half n (l + 32 i, i = 0..3) of token t. q6_k_half_dots' arithmetic.
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots_staged(const float (&d)[R], const int (&q)[R][4],
                                      q6_k_scales *const (&sc)[R], const float4 (*xs)[2][wave],
                                      unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float4 x = xs[t][n][l];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x.x;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x.y;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x.z;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x.w;
        }
    }
}

// The wave's R rows' blocks: rows first, first + waves_per_group, ...; a row past the end
// reads row 0 (and writes nothing).
template <unsigned R>
__device__ void q6_k_rows_start(const uint8_t *weights, unsigned first, uint32_t rows,
                                uint32_t blocks, q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const unsigned row = first + r * waves_per_group < rows ? first + r * waves_per_group : 0;
        block[r] = q6_k_weights(weights) + static_cast<size_t>(row) * blocks * q6_k_block_bytes;
    }
}

// The rows' next blocks.
template <unsigned R> __device__ void q6_k_next(q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        block[r] += q6_k_block_bytes;
    }
}

// The blocks' scales d.
template <unsigned R> __device__ void q6_k_scales_d(q6_k_global *const (&block)[R], float (&d)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const auto d_bits =
            static_cast<uint16_t>(block[r][208] | static_cast<unsigned>(block[r][209]) << 8);
        d[r] = half_bits_to_float(d_bits);
    }
}

// With staged, the workgroup first copies each block's T x 256 inputs to LDS (one read for
// its 8 waves' rows instead of one per wave), in the order a lane reads them.
template <unsigned T, bool staged>
__global__ __launch_bounds__(threads) void matvec_q6_k_kernel(const uint8_t *weights, uint32_t rows,
                                                              uint32_t blocks, const float *x,
                                                              size_t x_stride, float *y,
                                                              size_t y_stride)
{
    constexpr unsigned wave_rows = q6_k_rows<T>;
    __shared__ float4 xs[staged ? T : 1][2][wave];
    const unsigned first = blockIdx.x * waves_per_group * wave_rows + threadIdx.x / wave;
    const unsigned l = threadIdx.x % wave;
    if (!staged && first >= rows) {
        return;
    }
    q6_k_global *block[wave_rows];
    q6_k_rows_start<wave_rows>(weights, first, rows, blocks, block);
    const float *in = x;
    float acc[wave_rows][T] = {};
    // thread i copies input i of each token's block: half i / 128, lane i % 32, part i % 128 / 32
    const unsigned copy_n = threadIdx.x / 128;
    const unsigned copy_l = threadIdx.x % wave;
    const unsigned copy_i = threadIdx.x % 128 / wave;
    for (uint32_t b = 0; b < blocks; b++) {
        if constexpr (staged) {
            __syncthreads(); // the previous block's inputs read
#pragma unroll
            for (unsigned t = 0; t < T; t++) {
                reinterpret_cast<float *>(&xs[t][copy_n][copy_l])[copy_i] =
                    in[t * x_stride + threadIdx.x];
            }
            __syncthreads();
        }
        float d[wave_rows];
        q6_k_scales_d<wave_rows>(block, d);
#pragma unroll
        for (unsigned n = 0; n < 2; n++) {
            int q[wave_rows][4];
            q6_k_scales *sc[wave_rows];
#pragma unroll
            for (unsigned r = 0; r < wave_rows; r++) {
                sc[r] = q6_k_half(block[r], n, l, q[r]);
            }
            if constexpr (staged) {
                q6_k_half_dots_staged<T, wave_rows>(d, q, sc, xs, n, l, acc);
            } else {
                q6_k_half_dots<T, wave_rows>(d, q, sc, in, x_stride, n, l, acc);
            }
        }
        q6_k_next<wave_rows>(block);
        in += 256;
    }
#pragma unroll
    for (unsigned r = 0; r < wave_rows; r++) {
        const unsigned row = first + r * waves_per_group;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (l == 0 && row < rows) {
                y[t * y_stride + row] = sum;
            }
        }
    }
}

// --- Input rounding --------------------------------------------------------------------------

// One thread per Q8_K block of 256 (rf_quant.c round_q8_k).
__global__ void round_q8_k_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 256;
    float *o = out + static_cast<size_t>(b) * 256;
    float amax = 0.0f;
    float max = 0.0f;
    for (unsigned j = 0; j < 256; j++) {
        if (fabsf(in[j]) > amax) {
            amax = fabsf(in[j]);
            max = in[j];
        }
    }
    if (amax == 0.0f) {
        for (unsigned j = 0; j < 256; j++) {
            o[j] = 0.0f;
        }
        return;
    }
    const float iscale = -127.0f / max;
    const float scale = 1.0f / iscale;
    for (unsigned j = 0; j < 256; j++) {
        o[j] = scale * fminf(127.0f, rintf(iscale * in[j]));
    }
}

// One thread per Q8_0 block of 32, as x86 AVX computes it (rf_quant.c round_q8_0).
__global__ void round_q8_0_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 32;
    float *o = out + static_cast<size_t>(b) * 32;
    float amax = 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        amax = fmaxf(amax, fabsf(in[j]));
    }
    const float scale = half_bits_to_float(float_to_half_bits(amax / 127.0f));
    const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        o[j] = scale * rintf(in[j] * inverse);
    }
}

// --- Elementwise -----------------------------------------------------------------------------

__global__ void mul_sigmoid_kernel(const float *a, const float *gate, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * sigmoid(gate[i]);
    }
}

__global__ void add_kernel(const float *a, const float *b, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void scale_kernel(const float *x, uint32_t n, float s, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * s;
    }
}

__global__ void softcap_kernel(float *x, uint32_t n, float inv_cap, float cap)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = tanhf(x[i] * inv_cap) * cap;
    }
}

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

extern "C" hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                  float eps, float *y, hipStream_t stream)
{
    if (n > RF_NORM_MAX_N) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    if (weight != nullptr) {
        rms_norm_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    } else {
        rms_norm_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k, const float *x,
                                    float *y, hipStream_t stream)
{
    if (k % 4 != 0 || !aligned16(weights) || !aligned16(x)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_f32_kernel<<<groups_for(rows, waves_per_group), threads, 0, stream>>>(weights, rows, k,
                                                                                 x, y);
    return hipGetLastError();
}

namespace
{

template <unsigned T>
void q6_k_launch(const uint8_t *weights, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                 float *y, size_t y_stride, hipStream_t stream)
{
    matvec_q6_k_kernel<T, q6_k_staged<T>>
        <<<groups_for(rows, waves_per_group * q6_k_rows<T>), threads, 0, stream>>>(
            weights, rows, k / 256, x, x_stride, y, y_stride);
}

} // namespace

extern "C" hipError_t rf_matvec_q6_k_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                            const float *x, size_t x_stride, float *y,
                                            size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0 || tokens == 0 || tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    static_assert(RF_BATCH_MAX == 8);
    switch (tokens) {
    case 1:
        q6_k_launch<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        q6_k_launch<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        q6_k_launch<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        q6_k_launch<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        q6_k_launch<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        q6_k_launch<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        q6_k_launch<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        q6_k_launch<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q6_k(const uint8_t *weights, uint32_t rows, uint32_t k,
                                     const float *x, float *y, hipStream_t stream)
{
    return rf_matvec_q6_k_tokens(weights, rows, k, x, k, y, rows, 1, stream);
}

// --- Argmax ----------------------------------------------------------------------------------

namespace
{

// The largest value of a range and its index, the lowest index on ties.
struct best_of {
    float value;
    unsigned at;
};

__device__ best_of better(best_of a, best_of b)
{
    return b.value > a.value || (b.value == a.value && b.at < a.at) ? b : a;
}

// The workgroup's best of the values each thread offers.
__device__ best_of group_best(best_of mine)
{
    __shared__ float value[threads];
    __shared__ unsigned at[threads];
    value[threadIdx.x] = mine.value;
    at[threadIdx.x] = mine.at;
    __syncthreads();
    for (unsigned half = threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            const best_of b = better({value[threadIdx.x], at[threadIdx.x]},
                                     {value[threadIdx.x + half], at[threadIdx.x + half]});
            value[threadIdx.x] = b.value;
            at[threadIdx.x] = b.at;
        }
        __syncthreads();
    }
    return {value[0], at[0]};
}

// Two passes: argmax_chunks chunks per row, each a workgroup's best, then one workgroup per
// row over those.
constexpr unsigned argmax_chunks = 64;
constexpr unsigned argmax_max_rows = 64;
__device__ best_of argmax_partial[argmax_max_rows * argmax_chunks];

__global__ __launch_bounds__(threads) void argmax_chunk_kernel(const float *x, uint32_t n,
                                                               size_t stride)
{
    const float *row = x + static_cast<size_t>(blockIdx.y) * stride;
    const unsigned per_chunk = (n + argmax_chunks - 1) / argmax_chunks;
    const unsigned first = blockIdx.x * per_chunk;
    const unsigned end = min(n, first + per_chunk);
    best_of mine = {-INFINITY, 0xFFFFFFFFU};
    for (unsigned i = first + threadIdx.x; i < end; i += threads) {
        mine = better(mine, {row[i], i}); // ascending i: keeps the first of equal values
    }
    const best_of b = group_best(mine);
    if (threadIdx.x == 0) {
        argmax_partial[blockIdx.y * argmax_chunks + blockIdx.x] = b;
    }
}

__global__ __launch_bounds__(threads) void argmax_final_kernel(int32_t *out)
{
    best_of mine = {-INFINITY, 0xFFFFFFFFU};
    if (threadIdx.x < argmax_chunks) {
        mine = argmax_partial[blockIdx.x * argmax_chunks + threadIdx.x];
    }
    const best_of b = group_best(mine);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = static_cast<int32_t>(b.at);
    }
}

} // namespace

extern "C" hipError_t rf_argmax_rows(const float *x, uint32_t rows, uint32_t n, size_t stride,
                                     int32_t *out, hipStream_t stream)
{
    if (n == 0 || stride < n || rows > argmax_max_rows) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    argmax_chunk_kernel<<<dim3(argmax_chunks, rows), threads, 0, stream>>>(x, n, stride);
    argmax_final_kernel<<<rows, threads, 0, stream>>>(out);
    return hipGetLastError();
}

extern "C" hipError_t rf_round_input(enum rf_qtype weight_type, const float *x, uint32_t k,
                                     float *out, hipStream_t stream)
{
    uint32_t block = 0;
    if (weight_type == RF_Q4_K || weight_type == RF_Q6_K) {
        block = 256;
    } else if (weight_type == RF_Q8_0 || weight_type == RF_Q5_0) {
        block = 32;
    }
    if (block == 0 || k % block != 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = k / block;
    if (blocks == 0) {
        return hipSuccess;
    }
    if (block == 256) {
        round_q8_k_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    } else {
        round_q8_0_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    }
    return hipGetLastError();
}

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

extern "C" hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                     hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_add(const float *a, const float *b, uint32_t n, float *out,
                             hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    add_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, b, n, out);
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

extern "C" hipError_t rf_scale(const float *x, uint32_t n, float s, float *out, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    scale_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, s, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_softcap(float *x, uint32_t n, float cap, hipStream_t stream)
{
    if (!(cap > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    softcap_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, 1.0f / cap, cap);
    return hipGetLastError();
}

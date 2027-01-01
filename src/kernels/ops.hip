// The plain operations of rf_ops.h, for any model: norms, the dense matvecs, input rounding,
// elementwise ops and the argmax. Written for correctness and for llama.cpp's rounding order
// first.

#include "prim/math.h"
#include "prim/norm.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

using rf_device::matvec_f32_row;

// --- Dense matvecs ---------------------------------------------------------------------------

constexpr unsigned f32_waves = 4;
constexpr unsigned f32_threads = f32_waves * wave;

// One wave per row (4 waves/WG = 128 threads = 128 WGs on 512-row routers), unrolled to keep
// several float4 loads in flight per wave while preserving exact matvec_f32_row lane order.
template <unsigned T>
__global__ __launch_bounds__(f32_threads) void matvec_f32_tokens_kernel(
    const float *__restrict__ weights, uint32_t rows, uint32_t k, const float *__restrict__ x,
    size_t x_stride, float *__restrict__ y, size_t y_stride)
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned row = blockIdx.x * f32_waves + threadIdx.x / wave;
    if (row >= rows) {
        return;
    }
    if constexpr (T == 1) {
        const float acc = matvec_f32_row(weights, k, x, row, lane);
        if (lane == 0) {
            y[row] = acc;
        }
        return;
    }
    const auto *wr = reinterpret_cast<const float4 *>(weights + static_cast<size_t>(row) * k);
    float acc[T] = {};
#pragma unroll 6
    for (unsigned i = lane; i < k / 4; i += wave) {
        const float4 a = wr[i];
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 b = reinterpret_cast<const float4 *>(x + t * x_stride)[i];
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float sum = wave_sum(acc[t]);
        if (lane == 0) {
            y[t * y_stride + row] = sum;
        }
    }
}

template <unsigned T>
void launch_f32(const float *weights, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                float *y, size_t y_stride, hipStream_t stream)
{
    matvec_f32_tokens_kernel<T><<<groups_for(rows, f32_waves), f32_threads, 0, stream>>>(
        weights, rows, k, x, x_stride, y, y_stride);
}

// One wave per row: 4 waves/WG with R = 1 for <= 1024-row matrices (128 WGs on 512-row routers
// so all 40 CUs stay saturated), and 8 waves/WG with R rows/wave above 1024 rows for multi-token
// input reuse. Both read BF16 weights in 4-element uint2 chunks in exact matvec_f32_tokens_kernel
// lane order (0-ULP bit-identical across T = 1..RF_BATCH_MAX).
constexpr unsigned bf16_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 1, 2, 2, 2, 4, 4, 4, 4};

template <unsigned T, unsigned W, unsigned R>
__global__ __launch_bounds__(W *wave) void matvec_bf16_tokens_kernel(
    const uint16_t *__restrict__ weights, uint32_t rows, uint32_t k, const float *__restrict__ x,
    size_t x_stride, float *__restrict__ y, size_t y_stride)
{
    const unsigned lane = threadIdx.x % wave;
    const uint32_t first = blockIdx.x * W * R + threadIdx.x / wave;
    if (first >= rows) {
        return;
    }
    const uint16_t *rw[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row = first + r * W;
        rw[r] = weights + static_cast<size_t>(row < rows ? row : first) * k;
    }
    float acc[R][T] = {};
#pragma unroll 6
    for (unsigned i = lane; i < k / 4; i += wave) {
        float4 a[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            a[r] = weights4(rw[r], true, i);
        }
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 b = reinterpret_cast<const float4 *>(x + t * x_stride)[i];
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                acc[r][t] += a[r].x * b.x + a[r].y * b.y + a[r].z * b.z + a[r].w * b.w;
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row = first + r * W;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (lane == 0 && row < rows) {
                y[t * y_stride + row] = sum;
            }
        }
    }
}

template <unsigned T>
void launch_bf16(const uint16_t *weights, uint32_t rows, uint32_t k, const float *x,
                 size_t x_stride, float *y, size_t y_stride, hipStream_t stream)
{
    if (rows <= 1024U) {
        matvec_bf16_tokens_kernel<T, f32_waves, 1>
            <<<groups_for(rows, f32_waves), f32_threads, 0, stream>>>(weights, rows, k, x, x_stride,
                                                                      y, y_stride);
        return;
    }
    constexpr unsigned R = bf16_rows_by_tokens[T];
    matvec_bf16_tokens_kernel<T, waves_per_group, R>
        <<<groups_for(rows, waves_per_group * R), threads, 0, stream>>>(weights, rows, k, x,
                                                                        x_stride, y, y_stride);
}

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

// --- Q8_0 matvec ------------------------------------------------------------------------------

constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;
constexpr unsigned q8_lanes_per_block = 8; // 4 weights a lane

// Rows per wave by tokens (q8_0_rows): each of a wave's rows (waves_per_group apart, so a
// workgroup's waves still read consecutive rows) from one read of the inputs, each with the
// lane arithmetic of one row alone, so the same bits. With more tokens the input reads (4
// bytes per weight per token) bound the kernel. GB/s at T = 8 on the drafter's shapes (9216 x
// 2304, 2304 x 9216, 3072 x 2304, 2304 x 2304): R = 1 176 170 160 166; R = 2 188 186 150 176;
// R = 3 186 192 174 175; R = 4 128 95 99 93. R = 3 is also best or even from T = 2.
constexpr unsigned q8_0_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 1, 3, 3, 3, 3, 3, 3, 3};
template <unsigned T> constexpr unsigned q8_0_rows = q8_0_rows_by_tokens[T];

// A wave per row (R rows): lane l takes weights 4 * (l % 8) .. + 3 of every fourth block from
// l / 8. Workgroup `group` of the matrix's.
template <unsigned T, unsigned W = waves_per_group, unsigned R = q8_0_rows<T>>
__device__ __forceinline__ void q8_0_group(const uint8_t *w, uint32_t rows, uint32_t k,
                                           const float *x, size_t x_stride, float *y,
                                           size_t y_stride, uint32_t group)
{
    const unsigned lane = threadIdx.x % wave;
    const uint32_t first = group * W * R + threadIdx.x / wave;
    if (first >= rows) {
        return;
    }
    const uint32_t blocks = k / q8_block;
    const uint8_t *wr[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        // a row past the end reads the first and writes nothing
        const uint32_t row = first + r * W < rows ? first + r * W : first;
        wr[r] = w + static_cast<size_t>(row) * blocks * q8_bytes;
    }
    const unsigned sub = lane % q8_lanes_per_block;
    float acc[R][T] = {};
    for (uint32_t b = lane / q8_lanes_per_block; b < blocks; b += wave / q8_lanes_per_block) {
        float d[R];
        float wv[R][4];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const uint8_t *blk = wr[r] + static_cast<size_t>(b) * q8_bytes;
            d[r] = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
            const auto *qs =
                reinterpret_cast<const uint16_t *>(blk + 2 + static_cast<size_t>(4) * sub);
            const uint16_t q01 = qs[0];
            const uint16_t q23 = qs[1];
            wv[r][0] = static_cast<float>(static_cast<int8_t>(q01 & 0xFFU));
            wv[r][1] = static_cast<float>(static_cast<int8_t>(q01 >> 8));
            wv[r][2] = static_cast<float>(static_cast<int8_t>(q23 & 0xFFU));
            wv[r][3] = static_cast<float>(static_cast<int8_t>(q23 >> 8));
        }
        const size_t e = static_cast<size_t>(b) * q8_block + static_cast<size_t>(4) * sub;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + t * x_stride + e);
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                acc[r][t] +=
                    d[r] * (wv[r][0] * xv.x + wv[r][1] * xv.y + wv[r][2] * xv.z + wv[r][3] * xv.w);
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row = first + r * W;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (lane == 0 && row < rows) {
                y[t * y_stride + row] = sum;
            }
        }
    }
}

template <unsigned T, unsigned W = waves_per_group, unsigned R = q8_0_rows<T>>
__global__ __launch_bounds__(W *wave) void matvec_q8_0_kernel(const uint8_t *w, uint32_t rows,
                                                              uint32_t k, const float *x,
                                                              size_t x_stride, float *y,
                                                              size_t y_stride)
{
    q8_0_group<T, W, R>(w, rows, k, x, x_stride, y, y_stride, blockIdx.x);
}

// Several matrices of one k on the same inputs: workgroups first[i] .. first[i + 1] - 1 are
// matrix i's.
struct q8_0_segments {
    rf_matvec_segment segment[RF_MATVEC_SEGMENTS_MAX];
    uint32_t first[RF_MATVEC_SEGMENTS_MAX + 1];
    uint32_t count;
};

template <unsigned T>
__global__ __launch_bounds__(threads) void matvec_q8_0_segments_kernel(q8_0_segments table,
                                                                       uint32_t k, const float *x,
                                                                       size_t x_stride)
{
    unsigned i = 0;
    while (i + 1 < table.count && blockIdx.x >= table.first[i + 1]) {
        i++;
    }
    const rf_matvec_segment &m = table.segment[i];
    q8_0_group<T>(m.weights, m.rows, k, x, x_stride, m.y, m.y_stride, blockIdx.x - table.first[i]);
}

template <unsigned T>
void launch_q8_0(const uint8_t *w, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                 float *y, size_t y_stride, hipStream_t stream)
{
    if (rows <= 1024) {
        constexpr unsigned small_waves = 4;
        matvec_q8_0_kernel<T, small_waves, 1>
            <<<groups_for(rows, small_waves), small_waves * wave, 0, stream>>>(
                w, rows, k, x, x_stride, y, y_stride);
        return;
    }
    matvec_q8_0_kernel<T><<<groups_for(rows, waves_per_group * q8_0_rows<T>), threads, 0, stream>>>(
        w, rows, k, x, x_stride, y, y_stride);
}

template <unsigned T>
void launch_q8_0_segments(q8_0_segments &table, uint32_t k, const float *x, size_t x_stride,
                          hipStream_t stream)
{
    table.first[0] = 0;
    for (uint32_t i = 0; i < table.count; i++) {
        table.first[i + 1] =
            table.first[i] + groups_for(table.segment[i].rows, waves_per_group * q8_0_rows<T>);
    }
    matvec_q8_0_segments_kernel<T>
        <<<table.first[table.count], threads, 0, stream>>>(table, k, x, x_stride);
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
    const float scale = 1.0f / iscale; // as rf_ggml_round_input: 0 when iscale is inf, zeros
    for (unsigned j = 0; j < 256; j++) {
        o[j] = scale != 0.0f ? scale * fminf(127.0f, rintf(iscale * in[j])) : 0.0f;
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
    // as rf_ggml_round_input: a block whose scale rounds to 0 is zeros (127 / amax may be inf)
    const float scale = half_bits_to_float(float_to_half_bits(amax / 127.0f));
    const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        o[j] = scale != 0.0f ? scale * rintf(in[j] * inverse) : 0.0f;
    }
}

__global__ void round_bf16_kernel(const float *x, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = round_bf16(x[i]);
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

__global__ void silu_mul_kernel(const float *gate, const float *up, uint32_t n, float *out)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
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

// Streaming two-pass RMSNorm for rows wider than RF_NORM_MAX_N (e.g. hidden 6656), preserving
// double-equivalent pair_sum precision without spilling registers.
template <bool weighted>
__global__ __launch_bounds__(threads) void rms_norm_wide_kernel(const float *x, const float *weight,
                                                                uint32_t n, float eps, float *y)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    const float *row = x + at;
    pair_sum squares[1] = {};
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        squares[0] = add_square(squares[0], row[i]);
    }
    group_sum_each(squares);
    const float scale = 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
    float *out = y + at;
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        const float s = row[i] * scale;
        out[i] = weighted ? s * weight[i] : s;
    }
}

} // namespace

extern "C" hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                  float eps, float *y, hipStream_t stream)
{
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    if (n <= RF_NORM_MAX_N) {
        if (weight != nullptr) {
            rms_norm_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
        } else {
            rms_norm_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, nullptr);
        }
    } else if (weight != nullptr) {
        rms_norm_wide_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y);
    } else {
        rms_norm_wide_kernel<false><<<rows, threads, 0, stream>>>(x, weight, n, eps, y);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k, const float *x,
                                    float *y, hipStream_t stream)
{
    return rf_matvec_f32_tokens(weights, rows, k, x, k, y, rows, 1, stream);
}

extern "C" hipError_t rf_matvec_f32_tokens(const float *weights, uint32_t rows, uint32_t k,
                                           const float *x, size_t x_stride, float *y,
                                           size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (k % 4 != 0 || tokens == 0 || tokens > RF_BATCH_MAX || !aligned16(weights) ||
        !aligned16(x) || (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    switch (tokens) {
    case 1:
        launch_f32<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        launch_f32<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        launch_f32<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        launch_f32<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        launch_f32<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        launch_f32<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        launch_f32<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        launch_f32<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_bf16_tokens(const uint16_t *weights, uint32_t rows, uint32_t k,
                                            const float *x, size_t x_stride, float *y,
                                            size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (k % 4 != 0 || tokens == 0 || tokens > RF_BATCH_MAX || !aligned8(weights) || !aligned16(x) ||
        (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    switch (tokens) {
    case 1:
        launch_bf16<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        launch_bf16<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        launch_bf16<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        launch_bf16<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        launch_bf16<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        launch_bf16<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        launch_bf16<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        launch_bf16<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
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

extern "C" hipError_t rf_matvec_q8_0_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                            const float *x, size_t x_stride, float *y,
                                            size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (weights == nullptr || x == nullptr || y == nullptr || rows == 0 || k == 0 ||
        k % q8_block != 0 || tokens == 0 || tokens > RF_BATCH_MAX || !aligned16(x) ||
        (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    switch (tokens) {
    case 1:
        launch_q8_0<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        launch_q8_0<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        launch_q8_0<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        launch_q8_0<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        launch_q8_0<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        launch_q8_0<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        launch_q8_0<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        launch_q8_0<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q8_0_segments(const struct rf_matvec_segment *segments,
                                              uint32_t count, uint32_t k, const float *x,
                                              size_t x_stride, uint32_t tokens, hipStream_t stream)
{
    if (segments == nullptr || count == 0 || count > RF_MATVEC_SEGMENTS_MAX || x == nullptr ||
        k == 0 || k % q8_block != 0 || tokens == 0 || tokens > RF_BATCH_MAX || !aligned16(x) ||
        (tokens > 1 && (x_stride < k || x_stride % 4 != 0))) {
        return hipErrorInvalidValue;
    }
    q8_0_segments table = {};
    table.count = count;
    for (uint32_t i = 0; i < count; i++) {
        const rf_matvec_segment &m = segments[i];
        if (m.weights == nullptr || m.y == nullptr || m.rows == 0 ||
            (tokens > 1 && m.y_stride < m.rows)) {
            return hipErrorInvalidValue;
        }
        table.segment[i] = m;
    }
    switch (tokens) {
    case 1:
        launch_q8_0_segments<1>(table, k, x, x_stride, stream);
        break;
    case 2:
        launch_q8_0_segments<2>(table, k, x, x_stride, stream);
        break;
    case 3:
        launch_q8_0_segments<3>(table, k, x, x_stride, stream);
        break;
    case 4:
        launch_q8_0_segments<4>(table, k, x, x_stride, stream);
        break;
    case 5:
        launch_q8_0_segments<5>(table, k, x, x_stride, stream);
        break;
    case 6:
        launch_q8_0_segments<6>(table, k, x, x_stride, stream);
        break;
    case 7:
        launch_q8_0_segments<7>(table, k, x, x_stride, stream);
        break;
    default:
        launch_q8_0_segments<8>(table, k, x, x_stride, stream);
        break;
    }
    return hipGetLastError();
}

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
    if (weight_type == RF_BF16) {
        if (k == 0) {
            return hipSuccess;
        }
        round_bf16_kernel<<<groups_for(k, threads), threads, 0, stream>>>(x, k, out);
        return hipGetLastError();
    }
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

extern "C" hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                     hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_silu_mul(const float *gate, const float *up, uint32_t n, float *out,
                                  hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    if (gate == nullptr || up == nullptr || out == nullptr) {
        return hipErrorInvalidValue;
    }
    silu_mul_kernel<<<groups_for(n, threads), threads, 0, stream>>>(gate, up, n, out);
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

// --- A drafter's pick -----------------------------------------------------------------------

namespace
{

// rf_top_prob: top_groups workgroups each take a stretch of the logits, a thread every
// threads-th of it, and leave their part; one more workgroup merges the parts.
constexpr unsigned top_groups = RF_TOP_PROB_SCRATCH / 3;

// The largest logit seen (the first of equals), its index and the sum of exp(l - max) over the
// logits seen: kept online as the logits go by, merged across threads.
struct top_sum {
    float max;
    float sum; // 0: nothing seen
    uint32_t index;
};

__device__ top_sum merge(top_sum a, top_sum b)
{
    if (b.sum == 0.0f) {
        return a;
    }
    if (a.sum == 0.0f) {
        return b;
    }
    const bool b_first = b.max > a.max || (b.max == a.max && b.index < a.index);
    const top_sum &hi = b_first ? b : a;
    const top_sum &lo = b_first ? a : b;
    return top_sum{hi.max, hi.sum + lo.sum * expf(lo.max - hi.max), hi.index};
}

static_assert(sizeof(top_sum) == 3 * sizeof(float));

// The workgroup's threads' parts into one (part: one a thread, `count` of them a power of 2).
__device__ top_sum merge_all(top_sum *part, unsigned count)
{
    __syncthreads();
    for (unsigned half = count / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            part[threadIdx.x] = merge(part[threadIdx.x], part[threadIdx.x + half]);
        }
        __syncthreads();
    }
    return part[0];
}

__global__ __launch_bounds__(threads) void top_part_kernel(const float *logits, uint32_t n,
                                                           uint32_t stretch, top_sum *parts)
{
    __shared__ top_sum part[threads];
    const uint32_t from = blockIdx.x * stretch;
    const uint32_t to = from + stretch < n ? from + stretch : n;
    top_sum mine{0.0f, 0.0f, 0};
    for (uint32_t i = from + threadIdx.x; i < to; i += threads) {
        const float v = logits[i];
        if (!(v == v)) {
            continue; // NaN
        }
        mine = merge(mine, top_sum{v, 1.0f, i});
    }
    part[threadIdx.x] = mine;
    const top_sum all = merge_all(part, threads);
    if (threadIdx.x == 0) {
        parts[blockIdx.x] = all;
    }
}

__global__ __launch_bounds__(top_groups) void top_prob_kernel(const top_sum *parts, int32_t *pick,
                                                              float *p)
{
    __shared__ top_sum part[top_groups];
    part[threadIdx.x] = parts[threadIdx.x];
    const top_sum all = merge_all(part, top_groups);
    if (threadIdx.x == 0) {
        *pick = all.sum > 0.0f ? static_cast<int32_t>(all.index) : -1;
        *p = all.sum > 0.0f ? 1.0f / all.sum : 0.0f;
    }
}

} // namespace

extern "C" hipError_t rf_top_prob(const float *logits, uint32_t n, float *scratch, int32_t *pick,
                                  float *p, hipStream_t stream)
{
    static_assert((top_groups & (top_groups - 1)) == 0 && (threads & (threads - 1)) == 0);
    auto *parts = reinterpret_cast<top_sum *>(scratch);
    const uint32_t stretch = (n + top_groups - 1) / top_groups;
    top_part_kernel<<<top_groups, threads, 0, stream>>>(logits, n, stretch, parts);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    top_prob_kernel<<<1, top_groups, 0, stream>>>(parts, pick, p);
    return hipGetLastError();
}

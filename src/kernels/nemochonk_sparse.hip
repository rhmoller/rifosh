// Column-major Q8_0 activation-sparse GEMV for NemoChonk's ReLU^2 FFN down projections
// (dense_down: 12288 -> 3072 across 4 layers; down_shexp: 4096 -> 3072 across 28 MoE layers +
// MTP). Skips every exact-zero ReLU^2 input column across all tokens in the batch (typically
// 75-85% at T=1), and fuses the partial-sum reduction with hc_write (dense FFN) or with the
// Q8_0 latent_up projection + hc_write (MoE tail).

#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned col_slots = 32;
constexpr unsigned col_rows_per_thread = 4;
constexpr unsigned col_threads = 64;
constexpr unsigned col_rows_per_block = col_threads * col_rows_per_thread; // 256
constexpr unsigned reduce_threads = 256;
constexpr unsigned tail_lanes_per_row = 8;
constexpr unsigned tail_rows_per_wg = reduce_threads / tail_lanes_per_row; // 32
constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;
constexpr unsigned hc_streams = 3;

__device__ inline void hc_write_one(float *__restrict__ streams, const uint16_t *__restrict__ mix,
                                    const float *__restrict__ write, size_t idx, float update)
{
#pragma clang fp contract(off)
    float s[hc_streams];
#pragma unroll
    for (unsigned c = 0; c < hc_streams; c++) {
        s[c] = streams[idx * hc_streams + c];
    }
#pragma unroll
    for (unsigned r = 0; r < hc_streams; r++) {
        double sum = 0.0;
#pragma unroll
        for (unsigned c = 0; c < hc_streams; c++) {
            sum += static_cast<double>(half_bits_to_float(mix[r * hc_streams + c]) * s[c]);
        }
        streams[idx * hc_streams + r] = static_cast<float>(sum) + write[r] * update;
    }
}

// One thread per (row, 32-element block): transposes Q8_0 losslessly or requantizes Q4_K
// sub-blocks into column-major Q8_0 (qs[col * rows + row], d[block * rows + row]).
template <bool is_q4_k>
__global__ __launch_bounds__(256) void build_col_q8_kernel(const uint8_t *__restrict__ src,
                                                           uint32_t rows, uint32_t k,
                                                           int8_t *__restrict__ qs,
                                                           uint16_t *__restrict__ d)
{
    const uint32_t row = blockIdx.x * 256U + threadIdx.x;
    const uint32_t blk32 = blockIdx.y;
    if (row >= rows) {
        return;
    }
    const size_t n = rows;
    if constexpr (!is_q4_k) {
        const uint32_t blocks = k / q8_block;
        const uint8_t *blk = src + (static_cast<size_t>(row) * blocks + blk32) * q8_bytes;
        const uint16_t scale_h = *reinterpret_cast<const uint16_t *>(blk);
        d[static_cast<size_t>(blk32) * n + row] = scale_h;
        const uint32_t col0 = blk32 * q8_block;
        for (uint32_t i = 0; i < q8_block; i++) {
            qs[static_cast<size_t>(col0 + i) * n + row] = static_cast<int8_t>(blk[2U + i]);
        }
    } else {
        const uint32_t sb_per_row = k / rf_q4k::block_weights;
        const uint32_t sb = blk32 / 8U;
        const uint32_t sub = blk32 % 8U;
        const uint32_t group = sub / 2U;
        const uint32_t is_hi = sub % 2U;
        const uint8_t *blk =
            src + (static_cast<size_t>(row) * sb_per_row + sb) * rf_q4k::block_bytes;
        const uint4 header = *reinterpret_cast<const uint4 *>(blk);
        unsigned sc = 0;
        unsigned m = 0;
        rf_q4k::scale_min(sub, header.y, header.z, header.w, sc, m);
        const float d_sub =
            half_bits_to_float(static_cast<uint16_t>(header.x)) * static_cast<float>(sc);
        const float m_sub =
            half_bits_to_float(static_cast<uint16_t>(header.x >> 16)) * static_cast<float>(m);
        const uint8_t *qptr = blk + 16U + static_cast<size_t>(group) * 32U;

        float vals[q8_block];
        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < q8_block; i++) {
            const uint8_t byte = qptr[i];
            const unsigned q = is_hi != 0U ? (byte >> 4) : (byte & 0x0FU);
            const float v = d_sub * static_cast<float>(q) - m_sub;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const __half h_scale = __float2half(amax / 127.0f);
        const uint16_t scale_bits = __half_as_ushort(h_scale);
        const float scale_f = half_bits_to_float(scale_bits);
        const float inv = scale_f > 0.0f ? 1.0f / scale_f : 0.0f;
        d[static_cast<size_t>(blk32) * n + row] = scale_bits;
        const uint32_t col0 = blk32 * q8_block;
#pragma unroll
        for (uint32_t i = 0; i < q8_block; i++) {
            const int qi = min(max(static_cast<int>(rintf(vals[i] * inv)), -127), 127);
            qs[static_cast<size_t>(col0 + i) * n + row] = static_cast<int8_t>(qi);
        }
    }
}

template <unsigned T>
__device__ __forceinline__ unsigned load_x16_mask(const float *__restrict__ x, uint32_t k,
                                                  uint32_t off, float (&xv)[16][T])
{
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const auto *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(t) * k + off);
#pragma unroll
        for (unsigned q = 0; q < 4U; q++) {
            const float4 v = xp[q];
            xv[4U * q + 0U][t] = v.x;
            xv[4U * q + 1U][t] = v.y;
            xv[4U * q + 2U][t] = v.z;
            xv[4U * q + 3U][t] = v.w;
        }
    }
    unsigned need = 0U;
#pragma unroll
    for (unsigned i = 0; i < 16U; i++) {
        bool any = false;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            any |= xv[i][t] != 0.0f;
        }
        need |= any ? (1U << i) : 0U;
    }
    return need;
}

template <unsigned T>
__device__ __forceinline__ void
col_accum_block(const int8_t *__restrict__ qs, const uint16_t *__restrict__ d, size_t n,
                uint32_t r0, uint32_t off, unsigned need, const float (&xv)[16][T],
                float (&acc)[T][col_rows_per_thread])
{
    uint32_t w[16];
#pragma unroll
    for (unsigned i = 0; i < 16U; i++) {
        w[i] = ((need >> i) & 1U) != 0U
                   ? *reinterpret_cast<const uint32_t *>(qs + static_cast<size_t>(off + i) * n + r0)
                   : 0U;
    }
    float s[T][col_rows_per_thread] = {};
#pragma unroll
    for (unsigned i = 0; i < 16U; i++) {
        if (((need >> i) & 1U) == 0U) {
            continue;
        }
        const uint32_t word = w[i];
#pragma unroll
        for (unsigned r = 0; r < col_rows_per_thread; r++) {
            const float qv = static_cast<float>(static_cast<int8_t>(word >> (8U * r)));
#pragma unroll
            for (unsigned t = 0; t < T; t++) {
                s[t][r] = fmaf(qv, xv[i][t], s[t][r]);
            }
        }
    }
    const uint2 dv = *reinterpret_cast<const uint2 *>(d + static_cast<size_t>(off / 32U) * n + r0);
    const uint32_t dw[2] = {dv.x, dv.y};
#pragma unroll
    for (unsigned r = 0; r < col_rows_per_thread; r++) {
        const float sc = half_bits_to_float(static_cast<uint16_t>(dw[r / 2U] >> (16U * (r % 2U))));
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            acc[t][r] = fmaf(sc, s[t][r], acc[t][r]);
        }
    }
}

// Block (b, slot): rows [256 * b, +256) of slot `slot`'s partial sums for every token:
// partial[(t * 32 + slot) * rows + r]. Zero __syncthreads(); T = 1..4 stay in registers with
// zero scratch and 100% bit-identical per-token math (T = 5..8 tile in chunks of 4).
template <unsigned T>
__global__ __launch_bounds__(col_threads) void col_gemv_partial_kernel(
    const int8_t *__restrict__ qs, const uint16_t *__restrict__ d, uint32_t rows, uint32_t k,
    const float *__restrict__ x, float *__restrict__ partial)
{
    const uint32_t slot = blockIdx.y;
    const uint32_t r0 = blockIdx.x * col_rows_per_block + threadIdx.x * col_rows_per_thread;
    if (r0 >= rows) {
        return;
    }
    const size_t n = rows;
    float acc[T][col_rows_per_thread] = {};

    for (uint32_t off = slot * 16U; off < k; off += 16U * col_slots) {
        float xv[16][T];
        const unsigned need = load_x16_mask<T>(x, k, off, xv);
        if (need != 0U) {
            col_accum_block<T>(qs, d, n, r0, off, need, xv, acc);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        *reinterpret_cast<float4 *>(partial + (static_cast<size_t>(t) * col_slots + slot) * n +
                                    r0) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
}

// Reduces the 32 slots in fixed binary-tree order (bit-identical across T), optionally fusing
// hc_write directly into `streams`.
__global__ __launch_bounds__(reduce_threads) void col_gemv_reduce_kernel(
    const float *__restrict__ partial, uint32_t rows, float *__restrict__ streams,
    const uint16_t *__restrict__ hc_mix, const float *__restrict__ hc_write,
    float *__restrict__ out)
{
    const uint32_t row = blockIdx.x * reduce_threads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (row >= rows) {
        return;
    }
    const size_t n = rows;
    const float *p = partial + static_cast<size_t>(t) * col_slots * n + row;
    float v[col_slots];
#pragma unroll
    for (unsigned i = 0; i < col_slots; i++) {
        v[i] = p[static_cast<size_t>(i) * n];
    }
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (unsigned i = 0; i < o; i++) {
            v[i] = v[i] + v[i + o];
        }
    }
    const size_t idx = static_cast<size_t>(t) * n + row;
    if (streams != nullptr) {
        hc_write_one(streams, hc_mix, hc_write, idx, v[0]);
    } else {
        out[idx] = v[0];
    }
}

__device__ __forceinline__ float reduce8(float acc)
{
    for (unsigned off = tail_lanes_per_row / 2U; off > 0U; off /= 2U) {
        acc += __shfl_xor(acc, static_cast<int>(off), static_cast<int>(tail_lanes_per_row));
    }
    return acc;
}

// Fuses the 32-slot reduction of down_shexp's sparse partial sums with Q8_0 latent_up * routed_x
// and optional hc_write directly into streams (or out for MTP). Uses 8 lanes per row so each lane
// reduces 4 partial slots + 1/8 of each Q8_0 latent_up block.
template <unsigned T>
__global__ __launch_bounds__(reduce_threads) void col_moe_tail_kernel(
    const float *__restrict__ partial, const uint8_t *__restrict__ latent_w,
    const float *__restrict__ routed_x, uint32_t rows, uint32_t latent_k,
    float *__restrict__ streams, const uint16_t *__restrict__ hc_mix,
    const float *__restrict__ hc_write, float *__restrict__ out)
{
    const unsigned sub = threadIdx.x % tail_lanes_per_row;
    const uint32_t row = blockIdx.x * tail_rows_per_wg + threadIdx.x / tail_lanes_per_row;
    if (row >= rows) {
        return;
    }
    const size_t n = rows;
    const uint32_t blocks = latent_k / q8_block;
    const uint8_t *wr = latent_w + static_cast<size_t>(row) * blocks * q8_bytes;

    float lat_acc[T] = {};
    for (uint32_t b = 0; b < blocks; b++) {
        const uint8_t *blk = wr + static_cast<size_t>(b) * q8_bytes;
        const float d = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
        const auto *qs =
            reinterpret_cast<const uint16_t *>(blk + 2U + static_cast<size_t>(4) * sub);
        const uint16_t q01 = qs[0];
        const uint16_t q23 = qs[1];
        const auto w0 = static_cast<float>(static_cast<int8_t>(q01 & 0xFFU));
        const auto w1 = static_cast<float>(static_cast<int8_t>(q01 >> 8));
        const auto w2 = static_cast<float>(static_cast<int8_t>(q23 & 0xFFU));
        const auto w3 = static_cast<float>(static_cast<int8_t>(q23 >> 8));
        const size_t e = static_cast<size_t>(b) * q8_block + static_cast<size_t>(4) * sub;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 xv =
                *reinterpret_cast<const float4 *>(routed_x + static_cast<size_t>(t) * latent_k + e);
            lat_acc[t] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
        }
    }

#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float *p = partial + static_cast<size_t>(t) * col_slots * n + row;
        // Pair slots (sub, sub+8, sub+16, sub+24) in exact binary-tree order matching
        // reduce_kernel.
        const float s0 = p[static_cast<size_t>(sub) * n] + p[static_cast<size_t>(sub + 16U) * n];
        const float s1 =
            p[static_cast<size_t>(sub + 8U) * n] + p[static_cast<size_t>(sub + 24U) * n];
        const float sd = reduce8(s0 + s1);
        const float s_lat = reduce8(lat_acc[t]);
        if (sub == 0U) {
            const float update = sd + s_lat;
            const size_t idx = static_cast<size_t>(t) * n + row;
            if (streams != nullptr) {
                hc_write_one(streams, hc_mix, hc_write, idx, update);
            } else {
                out[idx] = update;
            }
        }
    }
}

void dispatch_col_partial(uint32_t tokens, const rf_nemochonk_col_q8 &w, const float *x,
                          float *scratch, hipStream_t stream)
{
    const dim3 grid(groups_for(w.rows, col_rows_per_block), col_slots);
    switch (tokens) {
    case 1:
        col_gemv_partial_kernel<1>
            <<<grid, col_threads, 0, stream>>>(w.qs, w.d, w.rows, w.k, x, scratch);
        break;
    case 2:
        col_gemv_partial_kernel<2>
            <<<grid, col_threads, 0, stream>>>(w.qs, w.d, w.rows, w.k, x, scratch);
        break;
    case 3:
        col_gemv_partial_kernel<3>
            <<<grid, col_threads, 0, stream>>>(w.qs, w.d, w.rows, w.k, x, scratch);
        break;
    default:
        col_gemv_partial_kernel<4>
            <<<grid, col_threads, 0, stream>>>(w.qs, w.d, w.rows, w.k, x, scratch);
        break;
    }
}

void dispatch_col_moe_tail(const rf_nemochonk_col_moe_tail_args &a, uint32_t tile, uint32_t t0,
                           hipStream_t stream)
{
    const uint32_t grid = groups_for(a.down->rows, tail_rows_per_wg);
    const float *routed = a.routed_x + static_cast<size_t>(t0) * a.latent_k;
    float *streams = a.streams != nullptr
                         ? a.streams + static_cast<size_t>(t0) * a.down->rows * hc_streams
                         : nullptr;
    float *out = a.out != nullptr ? a.out + static_cast<size_t>(t0) * a.down->rows : nullptr;
    switch (tile) {
    case 1:
        col_moe_tail_kernel<1>
            <<<grid, reduce_threads, 0, stream>>>(a.scratch, a.latent_w, routed, a.down->rows,
                                                  a.latent_k, streams, a.hc_mix, a.hc_write, out);
        break;
    case 2:
        col_moe_tail_kernel<2>
            <<<grid, reduce_threads, 0, stream>>>(a.scratch, a.latent_w, routed, a.down->rows,
                                                  a.latent_k, streams, a.hc_mix, a.hc_write, out);
        break;
    case 3:
        col_moe_tail_kernel<3>
            <<<grid, reduce_threads, 0, stream>>>(a.scratch, a.latent_w, routed, a.down->rows,
                                                  a.latent_k, streams, a.hc_mix, a.hc_write, out);
        break;
    default:
        col_moe_tail_kernel<4>
            <<<grid, reduce_threads, 0, stream>>>(a.scratch, a.latent_w, routed, a.down->rows,
                                                  a.latent_k, streams, a.hc_mix, a.hc_write, out);
        break;
    }
}

bool valid_hc_or_out(const float *streams, const uint16_t *hc_mix, const float *hc_write,
                     const float *out)
{
    if (streams != nullptr) {
        return hc_mix != nullptr && hc_write != nullptr && out == nullptr;
    }
    return hc_mix == nullptr && hc_write == nullptr && out != nullptr;
}

} // namespace

extern "C" hipError_t rf_nemochonk_col_q8_build(enum rf_qtype type, const uint8_t *weights,
                                                uint32_t rows, uint32_t k, void *storage,
                                                struct rf_nemochonk_col_q8 *out, hipStream_t stream)
{
    if (weights == nullptr || storage == nullptr || out == nullptr || rows == 0 ||
        rows % col_rows_per_thread != 0 || k == 0 || k % (16U * col_slots) != 0 ||
        (type != RF_Q8_0 && type != RF_Q4_K)) {
        return hipErrorInvalidValue;
    }
    const size_t qs_bytes = (static_cast<size_t>(rows) * k + 15U) & ~size_t{15};
    auto *qs = static_cast<int8_t *>(storage);
    auto *d = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(storage) + qs_bytes);
    const dim3 grid(groups_for(rows, 256U), k / q8_block);
    if (type == RF_Q4_K) {
        build_col_q8_kernel<true><<<grid, 256U, 0, stream>>>(weights, rows, k, qs, d);
    } else {
        build_col_q8_kernel<false><<<grid, 256U, 0, stream>>>(weights, rows, k, qs, d);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }
    out->qs = qs;
    out->d = d;
    out->rows = rows;
    out->k = k;
    return hipSuccess;
}

extern "C" hipError_t rf_nemochonk_col_gemv_q8(const struct rf_nemochonk_col_q8 *w, const float *x,
                                               uint32_t tokens, float *scratch, float *streams,
                                               const uint16_t *hc_mix, const float *hc_write,
                                               float *out, hipStream_t stream)
{
    if (w == nullptr || w->qs == nullptr || w->d == nullptr || x == nullptr || scratch == nullptr ||
        w->rows == 0 || w->rows % col_rows_per_thread != 0 || w->k == 0 ||
        w->k % (16U * col_slots) != 0 || tokens == 0 || tokens > RF_BATCH_MAX ||
        reinterpret_cast<uintptr_t>(x) % 16U != 0U ||
        !valid_hc_or_out(streams, hc_mix, hc_write, out)) {
        return hipErrorInvalidValue;
    }
    for (uint32_t t0 = 0; t0 < tokens; t0 += 4U) {
        const uint32_t tile = tokens - t0 < 4U ? tokens - t0 : 4U;
        dispatch_col_partial(tile, *w, x + static_cast<size_t>(t0) * w->k, scratch, stream);
        const dim3 rgrid(groups_for(w->rows, reduce_threads), tile);
        float *s_ptr =
            streams != nullptr ? streams + static_cast<size_t>(t0) * w->rows * hc_streams : nullptr;
        float *o_ptr = out != nullptr ? out + static_cast<size_t>(t0) * w->rows : nullptr;
        col_gemv_reduce_kernel<<<rgrid, reduce_threads, 0, stream>>>(scratch, w->rows, s_ptr,
                                                                     hc_mix, hc_write, o_ptr);
    }
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_col_gemv_moe_tail(const struct rf_nemochonk_col_moe_tail_args *args,
                               hipStream_t stream)
{
    if (args == nullptr || args->down == nullptr || args->down->qs == nullptr ||
        args->down->d == nullptr || args->shared_x == nullptr || args->latent_w == nullptr ||
        args->routed_x == nullptr || args->scratch == nullptr || args->down->rows == 0 ||
        args->down->rows % col_rows_per_thread != 0 || args->down->k == 0 ||
        args->down->k % (16U * col_slots) != 0 || args->latent_k == 0 ||
        args->latent_k % q8_block != 0 || args->tokens == 0 || args->tokens > RF_BATCH_MAX ||
        reinterpret_cast<uintptr_t>(args->shared_x) % 16U != 0U ||
        reinterpret_cast<uintptr_t>(args->routed_x) % 16U != 0U ||
        !valid_hc_or_out(args->streams, args->hc_mix, args->hc_write, args->out)) {
        return hipErrorInvalidValue;
    }
    for (uint32_t t0 = 0; t0 < args->tokens; t0 += 4U) {
        const uint32_t tile = args->tokens - t0 < 4U ? args->tokens - t0 : 4U;
        dispatch_col_partial(tile, *args->down,
                             args->shared_x + static_cast<size_t>(t0) * args->down->k,
                             args->scratch, stream);
        dispatch_col_moe_tail(*args, tile, t0, stream);
    }
    return hipGetLastError();
}

namespace
{

constexpr unsigned moe_down_waves = 16;
constexpr unsigned moe_down_threads = moe_down_waves * wave; // 512
constexpr unsigned moe_down_rows = 4U * wave;                // 128 rows per block
constexpr unsigned mxfp4_block_bytes = 17;

__global__ __launch_bounds__(256) void mxfp4_pair_repack_kernel(const uint8_t *__restrict__ src,
                                                                uint8_t *__restrict__ dst,
                                                                uint32_t rows, uint32_t k)
{
    const uint32_t row = blockIdx.x * 256U + threadIdx.x;
    const uint32_t c = blockIdx.y;
    const uint32_t e = blockIdx.z;
    if (row >= rows) {
        return;
    }
    const uint32_t kb = k / 32U;
    const size_t expert_stride = static_cast<size_t>(rows) * kb * mxfp4_block_bytes;
    const uint8_t *src_row =
        src + e * expert_stride +
        (static_cast<size_t>(row) * kb + static_cast<size_t>(4U * c)) * mxfp4_block_bytes;
    uint8_t *dst_qs = dst + e * expert_stride;
    uint8_t *dst_ex = dst_qs + static_cast<size_t>(kb) * 16U * rows;

    uint32_t ex_pack = 0U;
#pragma unroll
    for (uint32_t jb = 0; jb < 4U; jb++) {
        const uint8_t *blk = src_row + static_cast<size_t>(jb) * mxfp4_block_bytes;
        ex_pack |= static_cast<uint32_t>(blk[0]) << (8U * jb);
        const uint32_t b = 4U * c + jb;
#pragma unroll
        for (uint32_t j = 0; j < 16U; j++) {
            dst_qs[(static_cast<size_t>(b) * 16U + j) * rows + row] = blk[1U + j];
        }
    }
    *reinterpret_cast<uint32_t *>(dst_ex + (static_cast<size_t>(c) * rows + row) * 4U) = ex_pack;
}

__device__ __forceinline__ void unpack_e2m1_x4(uint32_t nibbles4, float (&wt)[4])
{
    const uint32_t doubled = rf_pairs::e2m1_doubled_bytes(nibbles4);
    wt[0] = static_cast<float>(static_cast<int8_t>(doubled & 0xFFU));
    wt[1] = static_cast<float>(static_cast<int8_t>((doubled >> 8) & 0xFFU));
    wt[2] = static_cast<float>(static_cast<int8_t>((doubled >> 16) & 0xFFU));
    wt[3] = static_cast<float>(static_cast<int8_t>(doubled >> 24));
}

template <unsigned M>
__device__ __forceinline__ void moe_down_accum_pairs(const uint32_t (&w)[16], unsigned any,
                                                     const unsigned (&nz)[M], const float (&xl)[M],
                                                     unsigned m, float (&sum)[M][4])
{
#pragma unroll
    for (unsigned t = 0; t < 32U; t++) {
        if (((any >> t) & 1U) == 0U) {
            continue;
        }
        const uint32_t word = w[t % 16U] >> (t < 16U ? 0U : 4U);
        float wt[4];
        unpack_e2m1_x4(word & 0x0F0F0F0FU, wt);
#pragma unroll
        for (unsigned p = 0; p < M; p++) {
            if (p >= m || ((nz[p] >> t) & 1U) == 0U) {
                continue;
            }
            const float xv = __int_as_float(
                __builtin_amdgcn_readlane(__float_as_int(xl[p]), static_cast<int>(t)));
#pragma unroll
            for (unsigned i = 0; i < 4U; i++) {
                sum[p][i] = fmaf(wt[i], xv, sum[p][i]);
            }
        }
    }
}

template <unsigned M>
__device__ __forceinline__ void
moe_down_block_dot(const uint8_t *__restrict__ qs, uint32_t rows, uint32_t r, uint32_t b,
                   uint32_t jb, const uint32_t (&scw)[4], const float *const (&xp)[M], unsigned m,
                   unsigned lane, float (&acc)[M][4])
{
    unsigned any = 0U;
    unsigned nz[M];
    float xl[M];
#pragma unroll
    for (unsigned p = 0; p < M; p++) {
        xl[p] = p < m ? xp[p][static_cast<size_t>(b) * 32U + lane] : 0.0f;
        nz[p] = p < m ? static_cast<unsigned>(__builtin_amdgcn_ballot_w32(xl[p] != 0.0f)) : 0U;
        any |= nz[p];
    }
    if (any == 0U) {
        return;
    }
    const unsigned pm = (any | (any >> 16)) & 0xFFFFU;
    const uint8_t *base = qs + static_cast<size_t>(b) * 16U * rows + r;
    uint32_t w[16];
#pragma unroll
    for (unsigned j = 0; j < 16U; j++) {
        w[j] = ((pm >> j) & 1U) != 0U
                   ? *reinterpret_cast<const uint32_t *>(base + static_cast<size_t>(j) * rows)
                   : 0U;
    }
    float sum[M][4] = {};
    moe_down_accum_pairs<M>(w, any, nz, xl, m, sum);
#pragma unroll
    for (unsigned i = 0; i < 4U; i++) {
        const float scale = rf_pairs::e8m0_half((scw[i] >> (8U * jb)) & 0xFFU);
#pragma unroll
        for (unsigned p = 0; p < M; p++) {
            if (p < m) {
                acc[p][i] += sum[p][i] * scale;
            }
        }
    }
}

template <unsigned M>
__device__ __forceinline__ void
moe_down_reduce_waves(const float (&acc)[M][4], unsigned m, unsigned w_idx, unsigned lane,
                      float (&part)[moe_down_waves][4][wave], float (&out)[M][4])
{
#pragma unroll
    for (unsigned p = 0; p < M; p++) {
        if (p >= m) {
            break;
        }
#pragma unroll
        for (unsigned i = 0; i < 4U; i++) {
            part[w_idx][i][lane] = acc[p][i];
        }
        __syncthreads();
        if (threadIdx.x < wave) {
#pragma unroll
            for (unsigned i = 0; i < 4U; i++) {
                float s = part[0][i][lane];
#pragma unroll
                for (unsigned wi = 1; wi < moe_down_waves; wi++) {
                    s += part[wi][i][lane];
                }
                out[p][i] = s;
            }
        }
        __syncthreads();
    }
}

// Sparse pair-plane MXFP4 down dot product for m (<= M) picks sharing one expert:
// skips every 32-element block with all-zero inputs, every pair-plane with both inputs zero, and
// every FMA with zero input. Exact same per-pick arithmetic across M = 1, 2, 4.
template <unsigned M>
__device__ inline void moe_down_pairs_dot(const uint8_t *__restrict__ qs,
                                          const uint8_t *__restrict__ ex, uint32_t rows, uint32_t k,
                                          uint32_t row0, const float *const (&xp)[M], unsigned m,
                                          float (&out)[M][4])
{
    __shared__ float part[moe_down_waves][4][wave];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w_idx =
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x / wave)));
    const uint32_t r = row0 + 4U * lane;
    const uint32_t nc = k / 128U;

    float acc[M][4] = {};
    for (uint32_t c = w_idx; c < nc; c += moe_down_waves) {
        const uint4 sc4 =
            *reinterpret_cast<const uint4 *>(ex + (static_cast<size_t>(c) * rows + r) * 4U);
        const uint32_t scw[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
#pragma unroll
        for (uint32_t jb = 0; jb < 4U; jb++) {
            moe_down_block_dot<M>(qs, rows, r, 4U * c + jb, jb, scw, xp, m, lane, acc);
        }
    }
    moe_down_reduce_waves<M>(acc, m, w_idx, lane, part, out);
}

__device__ __forceinline__ void store_pick_vec4(float *__restrict__ y, uint32_t rows, uint32_t pick,
                                                uint32_t row0, const float (&v)[4])
{
    const size_t col = static_cast<size_t>(row0) + static_cast<size_t>(4U * threadIdx.x);
    *reinterpret_cast<float4 *>(y + static_cast<size_t>(pick) * rows + col) =
        make_float4(v[0], v[1], v[2], v[3]);
}

__global__ __launch_bounds__(moe_down_threads) void moe_down_paired_kernel(
    const uint8_t *__restrict__ weights, size_t expert_stride, uint32_t rows, uint32_t k,
    const int32_t *__restrict__ ids, const float *__restrict__ x, float *__restrict__ y)
{
    const uint32_t slot = blockIdx.y;
    const uint32_t row0 = blockIdx.x * moe_down_rows;
    const int32_t e = ids[slot];
    const uint32_t kb = k / 32U;
    const uint8_t *qs = weights + static_cast<size_t>(e) * expert_stride;
    const uint8_t *ex = qs + static_cast<size_t>(kb) * 16U * rows;
    const float *xp[1] = {x + static_cast<size_t>(slot) * k};
    float v[1][4];
    moe_down_pairs_dot<1>(qs, ex, rows, k, row0, xp, 1U, v);
    if (threadIdx.x < wave) {
        store_pick_vec4(y, rows, slot, row0, v[0]);
    }
}

__global__ __launch_bounds__(moe_down_threads) void moe_down_paired_grouped_kernel(
    const uint8_t *__restrict__ weights, size_t expert_stride, uint32_t rows, uint32_t k,
    const rf_moe_groups *__restrict__ groups, const float *__restrict__ x, float *__restrict__ y)
{
    const uint32_t g = blockIdx.y;
    if (g >= groups->count) {
        return;
    }
    const uint32_t row0 = blockIdx.x * moe_down_rows;
    const int32_t e = groups->expert[g];
    const uint32_t kb = k / 32U;
    const uint8_t *qs = weights + static_cast<size_t>(e) * expert_stride;
    const uint8_t *ex = qs + static_cast<size_t>(kb) * 16U * rows;

    uint64_t rem = groups->members[g];
    const auto total = static_cast<uint32_t>(__popcll(rem));
    if (total == 1U) {
        const auto p0 = static_cast<unsigned>(__builtin_ctzll(rem));
        const float *xp[1] = {x + static_cast<size_t>(p0) * k};
        float v[1][4];
        moe_down_pairs_dot<1>(qs, ex, rows, k, row0, xp, 1U, v);
        if (threadIdx.x < wave) {
            store_pick_vec4(y, rows, p0, row0, v[0]);
        }
        return;
    }
    if (total == 2U) {
        const auto p0 = static_cast<unsigned>(__builtin_ctzll(rem));
        rem &= rem - 1ULL;
        const auto p1 = static_cast<unsigned>(__builtin_ctzll(rem));
        const float *xp[2] = {x + static_cast<size_t>(p0) * k, x + static_cast<size_t>(p1) * k};
        float v[2][4];
        moe_down_pairs_dot<2>(qs, ex, rows, k, row0, xp, 2U, v);
        if (threadIdx.x < wave) {
            store_pick_vec4(y, rows, p0, row0, v[0]);
            store_pick_vec4(y, rows, p1, row0, v[1]);
        }
        return;
    }
    while (rem != 0ULL) {
        unsigned picks[4] = {};
        const float *xp[4] = {};
        unsigned m = 0U;
        while (rem != 0ULL && m < 4U) {
            const auto p = static_cast<unsigned>(__builtin_ctzll(rem));
            rem &= rem - 1ULL;
            picks[m] = p;
            xp[m] = x + static_cast<size_t>(p) * k;
            m++;
        }
        float v[4][4];
        moe_down_pairs_dot<4>(qs, ex, rows, k, row0, xp, m, v);
        if (threadIdx.x < wave) {
#pragma unroll
            for (unsigned p = 0; p < 4U; p++) {
                if (p < m) {
                    store_pick_vec4(y, rows, picks[p], row0, v[p]);
                }
            }
        }
    }
}

} // namespace

extern "C" hipError_t rf_nemochonk_mxfp4_pair_repack(const uint8_t *src, uint8_t *dst,
                                                     uint32_t experts, uint32_t rows, uint32_t k,
                                                     hipStream_t stream)
{
    if (src == nullptr || dst == nullptr || src == dst || experts == 0 || experts > 65535U ||
        rows == 0 || rows % moe_down_rows != 0 || k == 0 || k % 128U != 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(rows, 256U), k / 128U, experts);
    mxfp4_pair_repack_kernel<<<grid, 256U, 0, stream>>>(src, dst, rows, k);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_moe_down_paired(const uint8_t *weights, size_t expert_stride,
                                                   uint32_t rows, uint32_t k, const int32_t *ids,
                                                   uint32_t n_ids, const float *x, float *y,
                                                   hipStream_t stream)
{
    if (weights == nullptr || ids == nullptr || x == nullptr || y == nullptr || rows == 0 ||
        rows % moe_down_rows != 0 || k == 0 || k % 128U != 0 || expert_stride % 16U != 0 ||
        reinterpret_cast<uintptr_t>(weights) % 16U != 0U ||
        reinterpret_cast<uintptr_t>(x) % 16U != 0U || reinterpret_cast<uintptr_t>(y) % 16U != 0U) {
        return hipErrorInvalidValue;
    }
    if (n_ids == 0) {
        return hipSuccess;
    }
    const dim3 grid(rows / moe_down_rows, n_ids);
    moe_down_paired_kernel<<<grid, moe_down_threads, 0, stream>>>(weights, expert_stride, rows, k,
                                                                  ids, x, y);
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_moe_down_paired_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                     uint32_t k, const struct rf_moe_groups *groups,
                                     uint32_t n_picks, const float *x, float *y, hipStream_t stream)
{
    if (weights == nullptr || groups == nullptr || x == nullptr || y == nullptr || rows == 0 ||
        rows % moe_down_rows != 0 || k == 0 || k % 128U != 0 || expert_stride % 16U != 0 ||
        n_picks > RF_MOE_MAX_PICKS || reinterpret_cast<uintptr_t>(weights) % 16U != 0U ||
        reinterpret_cast<uintptr_t>(x) % 16U != 0U || reinterpret_cast<uintptr_t>(y) % 16U != 0U) {
        return hipErrorInvalidValue;
    }
    if (n_picks == 0) {
        return hipSuccess;
    }
    const dim3 grid(rows / moe_down_rows, n_picks);
    moe_down_paired_grouped_kernel<<<grid, moe_down_threads, 0, stream>>>(weights, expert_stride,
                                                                          rows, k, groups, x, y);
    return hipGetLastError();
}

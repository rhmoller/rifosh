// EXL3 trellis-coded quantization kernels for RDNA 3.5 / gfx1151 (rf_exl3_ops.h).
//
// Design:
// - All 11 EXL3 bitrates: integer K = 1..8 (3INST, MCG, MUL1) and half-integer 1.5/2.5/3.5 (MUL1).
// - Full-rate RDNA 3.5 codeword hash: v_pk_mul_lo_u16 + v_mad_u32_u16 (replaces quarter-rate
//   v_mul_lo_u32), plus v_sad_u8 / v_sad_hi_u8 for MUL1 byte sum directly into packed f16x2.
// - Decode (T = 1..4):
//   * Narrow/medium matrices (n_blocks < 160, full 128-col blocks): in-WG split-K fdot2 per
//     16-col N-tile (4 or 8 waves/WG, U=4/2/1 k-tile prefetch) saturating all 40 CUs, followed
//     by in-place L2-resident H_128 * svh.
//   * Wide/pruned matrices (e.g. lm_head, or rows % 128 != 0): 8-wave 128-col fused H_128 * svh.
// - Batch verify (T = 1..16, batch_invariant) and T = 5..16:
//   * Barrier-free K-loop WMMA16 (direct L0/L2 uint4 A loads + software-pipelined B loads +
//     warp-private LDS B transpose with lgkmcnt(0) only). Split-K=4 per N-tile + in-place
//     H_128 * svh on narrow/medium matrices; fused 8-wave 128-col on wide/pruned matrices.
// - Prefill (T > 16): BK=64 register-prefetched 3-tile WMMA48 with software-pipelined B loads
//   and fused in-WG H_128 * svh. Zero scratch memory across all instantiations.

#include "exl3_common.h"
#include "rf_exl3_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using namespace rf_exl3_dev;

constexpr unsigned exl3_splitk_blk_cap = 128; // split-K below 16384 cols (40 CUs)

// --- 1. Input Hadamard, SwiGLU + Input Hadamard & In-place Output Hadamard -------------------

struct exl3_had_table {
    rf_exl3_had_seg seg[RF_EXL3_MAX_SEGMENTS];
    uint32_t k;
};

__device__ __forceinline__ void had128_in_body(const float *x_f32, const uint16_t *x_f16,
                                               size_t x_stride, const uint16_t *suh, uint32_t k,
                                               uint16_t *xh, uint32_t blk, uint32_t tok,
                                               unsigned lane)
{
    const uint32_t col = blk * 128U + lane * 4U;
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(suh) + col);
    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if (x_f32 != nullptr) {
        const float4 xv = *reinterpret_cast<const float4 *>(x_f32 + tok * x_stride + col);
        v0 = xv.x * static_cast<float>(sc[0]);
        v1 = xv.y * static_cast<float>(sc[1]);
        v2 = xv.z * static_cast<float>(sc[2]);
        v3 = xv.w * static_cast<float>(sc[3]);
    } else {
        const half4 xv = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(x_f16) + tok * x_stride + col);
        v0 = static_cast<float>(xv[0] * sc[0]);
        v1 = static_cast<float>(xv[1] * sc[1]);
        v2 = static_cast<float>(xv[2] * sc[2]);
        v3 = static_cast<float>(xv[3] * sc[3]);
    }
    had128_wave(v0, v1, v2, v3, lane);
    const half4 out = {static_cast<_Float16>(v0), static_cast<_Float16>(v1),
                       static_cast<_Float16>(v2), static_cast<_Float16>(v3)};
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh) + static_cast<size_t>(tok) * k +
                               col) = out;
}

__global__ __launch_bounds__(wave) void had128_in_kernel(const float *__restrict__ x_f32,
                                                         const uint16_t *__restrict__ x_f16,
                                                         size_t x_stride,
                                                         const uint16_t *__restrict__ suh,
                                                         uint32_t k, uint16_t *__restrict__ xh)
{
    had128_in_body(x_f32, x_f16, x_stride, suh, k, xh, blockIdx.x, blockIdx.y, threadIdx.x);
}

__global__ __launch_bounds__(wave) void had128_in_multi_kernel(exl3_had_table tbl)
{
    const rf_exl3_had_seg &s = tbl.seg[blockIdx.z];
    had128_in_body(s.x_f32, s.x_f16, s.x_stride, s.suh, tbl.k, s.xh, blockIdx.x, blockIdx.y,
                   threadIdx.x);
}

__global__ __launch_bounds__(wave) void swiglu_had128_in_kernel(
    const float *__restrict__ gate, const float *__restrict__ up,
    const uint16_t *__restrict__ gate_svh, const uint16_t *__restrict__ up_svh,
    const uint16_t *__restrict__ down_suh, uint32_t ff, uint16_t *__restrict__ xh_down)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blk * 128U + lane * 4U;
    const size_t off = static_cast<size_t>(tok) * ff + col;

    const float4 gv = *reinterpret_cast<const float4 *>(gate + off);
    const float4 uv = *reinterpret_cast<const float4 *>(up + off);
    float g0 = gv.x;
    float g1 = gv.y;
    float g2 = gv.z;
    float g3 = gv.w;
    if (gate_svh != nullptr) {
        had128_wave(g0, g1, g2, g3, lane);
        const half4 gsc =
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(gate_svh) + col);
        g0 *= static_cast<float>(gsc[0]);
        g1 *= static_cast<float>(gsc[1]);
        g2 *= static_cast<float>(gsc[2]);
        g3 *= static_cast<float>(gsc[3]);
    }
    float u0 = uv.x;
    float u1 = uv.y;
    float u2 = uv.z;
    float u3 = uv.w;
    if (up_svh != nullptr) {
        had128_wave(u0, u1, u2, u3, lane);
        const half4 usc =
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(up_svh) + col);
        u0 *= static_cast<float>(usc[0]);
        u1 *= static_cast<float>(usc[1]);
        u2 *= static_cast<float>(usc[2]);
        u3 *= static_cast<float>(usc[3]);
    }
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(down_suh) + col);
    float v0 = (g0 / (1.0f + expf(-g0))) * u0 * static_cast<float>(sc[0]);
    float v1 = (g1 / (1.0f + expf(-g1))) * u1 * static_cast<float>(sc[1]);
    float v2 = (g2 / (1.0f + expf(-g2))) * u2 * static_cast<float>(sc[2]);
    float v3 = (g3 / (1.0f + expf(-g3))) * u3 * static_cast<float>(sc[3]);
    had128_wave(v0, v1, v2, v3, lane);
    const half4 out = {static_cast<_Float16>(v0), static_cast<_Float16>(v1),
                       static_cast<_Float16>(v2), static_cast<_Float16>(v3)};
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh_down) + off) = out;
}

// --- Shared multi-segment linear table & inner fdot2 K-loop helper ---------------------------

struct exl3_seg_item {
    const uint16_t *trellis;
    const uint16_t *svh;
    const uint16_t *xh;
    float *y;
    size_t y_stride;
    uint32_t n_pad;
    uint32_t rows;
    uint32_t first_block;
};

struct exl3_seg_table {
    exl3_seg_item seg[RF_EXL3_MAX_SEGMENTS];
    const uint32_t *block_ids;
    uint32_t count;
    uint32_t k;
    uint32_t tokens;
    uint32_t total_blocks;
};

__device__ __forceinline__ unsigned find_seg(const exl3_seg_table &t, uint32_t global_blk)
{
    unsigned si = 0U;
    while (si + 1U < t.count && global_blk >= t.seg[si + 1U].first_block) {
        si++;
    }
    return si;
}

__global__ __launch_bounds__(exl3_threads) void had128_out_inplace_kernel(exl3_seg_table t)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t gblk = blockIdx.x * exl3_waves + wid;
    if (gblk >= t.total_blocks) {
        return;
    }
    const unsigned si = find_seg(t, gblk);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t blk = gblk - s.first_block;
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blk * 128U + lane * 4U;
    float *p = s.y + static_cast<size_t>(tok) * s.y_stride + col;
    const float4 yv = *reinterpret_cast<const float4 *>(p);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    had128_wave(v0, v1, v2, v3, lane);
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.svh) + col);
    *reinterpret_cast<float4 *>(p) =
        float4{v0 * static_cast<float>(sc[0]), v1 * static_cast<float>(sc[1]),
               v2 * static_cast<float>(sc[2]), v3 * static_cast<float>(sc[3])};
}

template <int BITS, int CB, unsigned M, unsigned U>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot K-loop keeps registers inline
__device__ __forceinline__ void fdot2_k_range(const exl3_seg_item &s, uint32_t k, uint32_t tile_n,
                                              uint32_t tok0, uint32_t valid_m, uint32_t kb0,
                                              uint32_t kb1, unsigned lane, float (&out_col)[M])
{
    const uint32_t n_tiles = uni_u32(s.n_pad >> 4);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);
    const uint32_t tile_n_u = uni_u32(tile_n);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }
    uint32_t a_off = (lane & 3U) * 4U;

    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(s.trellis)) +
                       (static_cast<size_t>(kb0_u) * n_tiles + tile_n_u) * tile_bytes;
    exl3_g_char *a_c = to_global_char(uni_ptr(s.xh) + static_cast<size_t>(tok0) * k +
                                      static_cast<size_t>(kb0_u) * 16U);
    const uint32_t k_bytes = uni_u32(k * 2U);
    uint32_t a_row[M];
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        a_row[r] = (r < valid_m ? r : valid_m - 1U) * k_bytes;
    }

    float acc_a[M] = {};
    float acc_b[M] = {};

    uint32_t kt = kb0_u;
    if constexpr (M == 1U && U > 1U) {
        for (; kt + U <= kb1_u; kt += U) {
#pragma unroll
            for (int i = 0; i < raw_n; i++) {
                opaque_u32(off[i]);
            }
            opaque_u32(a_off);
            uint32_t raw[U][raw_n];
            uint32_t a01[U];
            uint32_t a89[U];
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
#pragma unroll
                for (int i = 0; i < raw_n; i++) {
                    raw[u][i] = *reinterpret_cast<exl3_g_u32 *>(
                        b_c + static_cast<size_t>(u) * b_stride + off[i]);
                }
            }
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                a01[u] =
                    *reinterpret_cast<exl3_g_u32 *>(a_c + static_cast<size_t>(u) * 32U + a_off);
                a89[u] = *reinterpret_cast<exl3_g_u32 *>(a_c + static_cast<size_t>(u) * 32U + 16U +
                                                         a_off);
            }
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                half2 f0 = {};
                half2 f1 = {};
                half2 f2 = {};
                half2 f3 = {};
                dq_tile_lane<BITS, CB>(raw[u], lp, f0, f1, f2, f3);
                const half2 h01 = __builtin_bit_cast(half2, a01[u]);
                const half2 h89 = __builtin_bit_cast(half2, a89[u]);
                acc_a[0] = fdot2(h01, f0, acc_a[0]);
                acc_a[0] = fdot2(h89, f1, acc_a[0]);
                acc_b[0] = fdot2(h01, f2, acc_b[0]);
                acc_b[0] = fdot2(h89, f3, acc_b[0]);
            }
            b_c += static_cast<size_t>(U) * b_stride;
            a_c += static_cast<size_t>(U) * 32U;
        }
    }
    for (; kt < kb1_u; kt++) {
#pragma unroll
        for (int i = 0; i < raw_n; i++) {
            opaque_u32(off[i]);
        }
        opaque_u32(a_off);
        uint32_t raw[raw_n];
#pragma unroll
        for (int i = 0; i < raw_n; i++) {
            raw[i] = *reinterpret_cast<exl3_g_u32 *>(b_c + off[i]);
        }
        half2 a01[M];
        half2 a89[M];
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            a01[r] =
                __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_row[r] + a_off));
            a89[r] = __builtin_bit_cast(
                half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_row[r] + 16U + a_off));
        }
        half2 f0 = {};
        half2 f1 = {};
        half2 f2 = {};
        half2 f3 = {};
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            acc_a[r] = fdot2(a01[r], f0, acc_a[r]);
            acc_a[r] = fdot2(a89[r], f1, acc_a[r]);
            acc_b[r] = fdot2(a01[r], f2, acc_b[r]);
            acc_b[r] = fdot2(a89[r], f3, acc_b[r]);
        }
        b_c += b_stride;
        a_c += 32U;
    }

    const int src = static_cast<int>((lane & 7U) * 4U);
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        acc_a[r] += __shfl_xor(acc_a[r], 1, 32);
        acc_a[r] += __shfl_xor(acc_a[r], 2, 32);
        acc_b[r] += __shfl_xor(acc_b[r], 1, 32);
        acc_b[r] += __shfl_xor(acc_b[r], 2, 32);
        const float v_a = __shfl(acc_a[r], src, 32);
        const float v_b = __shfl(acc_b[r], src, 32);
        out_col[r] = (lane & 8U) != 0U ? v_b : v_a;
    }
}

// --- 2a. Split-K Decode fdot2 kernel (narrow/medium N, 1 WG per 16-col N-tile) ---------------

template <int BITS, int CB, unsigned M, unsigned W>
__global__ __launch_bounds__(W *wave) void exl3_matvec_splitk_kernel(exl3_seg_table t)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t gtile = blockIdx.x;
    const unsigned si = find_seg(t, gtile >> 3);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t tile_n = gtile - (s.first_block << 3);
    const uint32_t tok0 = blockIdx.y * M;
    const uint32_t valid_m = t.tokens - tok0 < M ? t.tokens - tok0 : M;
    const uint32_t k_tiles = t.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;

    float col_val[M] = {};
    if (kb0 < kb1) {
        constexpr unsigned unroll_k = (M == 1U) ? rate_traits<BITS>::unroll_t1 : 1U;
        fdot2_k_range<BITS, CB, M, unroll_k>(s, t.k, tile_n, tok0, valid_m, kb0, kb1, lane,
                                             col_val);
    }

    __shared__ float red[W][M][16];
    if (lane < 16U) {
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            red[wid][r][lane] = col_val[r];
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16U) {
        const uint32_t col = tile_n * 16U + lane;
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            if (r < valid_m) {
                float sum = 0.0f;
#pragma unroll
                for (unsigned w = 0; w < W; w++) {
                    sum += red[w][r][lane];
                }
                s.y[static_cast<size_t>(tok0 + r) * s.y_stride + col] = sum;
            }
        }
    }
}

// --- 2b. Fused 128-col Decode fdot2 kernel (wide N e.g. lm_head, or rows % 128 != 0) ---------

template <int BITS, int CB, unsigned M>
__global__ __launch_bounds__(exl3_threads) void exl3_matvec_fdot2_kernel(exl3_seg_table t)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t gblk = blockIdx.x;
    const unsigned si = find_seg(t, gblk);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t out_blk = gblk - s.first_block;
    const uint32_t tok0 = blockIdx.y * M;
    const uint32_t w_blk = t.block_ids != nullptr ? t.block_ids[out_blk] : out_blk;
    const uint32_t tile_n = w_blk * 8U + wid;
    const uint32_t k_tiles = t.k >> 4;
    const uint32_t valid_m = t.tokens - tok0 < M ? t.tokens - tok0 : M;

    float col_val[M] = {};
    constexpr unsigned unroll_k = (M == 1U) ? rate_traits<BITS>::unroll_t1 : 1U;
    fdot2_k_range<BITS, CB, M, unroll_k>(s, t.k, tile_n, tok0, valid_m, 0U, k_tiles, lane, col_val);

    __shared__ float smem[M][128];
    if (lane < 16U) {
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            smem[r][wid * 16U + lane] = col_val[r];
        }
    }
    __syncthreads();

    if (wid < valid_m) {
        const unsigned base_c = lane * 4U;
        float v0 = smem[wid][base_c + 0U];
        float v1 = smem[wid][base_c + 1U];
        float v2 = smem[wid][base_c + 2U];
        float v3 = smem[wid][base_c + 3U];
        had128_wave(v0, v1, v2, v3, lane);

        const uint32_t svh_col = w_blk * 128U + base_c;
        const half4 sc =
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.svh) + svh_col);
        v0 *= static_cast<float>(sc[0]);
        v1 *= static_cast<float>(sc[1]);
        v2 *= static_cast<float>(sc[2]);
        v3 *= static_cast<float>(sc[3]);

        const uint32_t out_col = out_blk * 128U + base_c;
        float *dst = s.y + static_cast<size_t>(tok0 + wid) * s.y_stride + out_col;
        const uint32_t col_limit = t.block_ids != nullptr ? t.total_blocks * 128U : s.rows;
        store_col4(dst, out_col, col_limit, v0, v1, v2, v3);
    }
}

// --- 3. Barrier-free Pipelined WMMA16 kernels (T = 1..16, bit-invariant) ---------------------
// Direct L0/L2-cached 128-bit A loads (only active token lanes l16 < tokens load; zero sm.a
// LDS, zero __syncthreads() in the K-loop), U-tile burst B loads, and 8-shfl DPP register B
// transpose. Narrow/medium matrices (32 <= total_blocks < 128) use in-WG split-K=4 per 16-col
// tile + in-place H_128 * svh; wide/pruned matrices fuse 8 waves (128 cols) + in-WG H_128 * svh.

__device__ __forceinline__ uint32_t block_id_or_self(const uint32_t *ids, uint32_t wg)
{
    return ids != nullptr ? ids[wg] : wg;
}

template <int BITS, int CB, unsigned U>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot WMMA K-loop keeps registers inline
__device__ __forceinline__ float8 wmma16_k_range(const exl3_seg_item &s, uint32_t k,
                                                 uint32_t tokens, uint32_t tile_n, uint32_t kb0,
                                                 uint32_t kb1, unsigned lane)
{
    const uint32_t n_tiles = uni_u32(s.n_pad >> 4);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);
    const uint32_t tile_n_u = uni_u32(tile_n);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }

    const unsigned l16 = lane & 15U;
    const bool active = l16 < tokens;
    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(s.trellis)) +
                       (static_cast<size_t>(kb0_u) * n_tiles + tile_n_u) * tile_bytes;
    const auto *xh_row = reinterpret_cast<const _Float16 *>(uni_ptr(s.xh)) +
                         static_cast<size_t>(active ? l16 : 0U) * k +
                         static_cast<size_t>(kb0_u) * 16U;

    using half8 = _Float16 __attribute__((ext_vector_type(8)));
    float8 acc = {};
    uint32_t kt = kb0_u;
    for (; kt + U <= kb1_u; kt += U) {
#pragma unroll
        for (int i = 0; i < raw_n; i++) {
            opaque_u32(off[i]);
        }
        uint32_t raw[U][raw_n];
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
#pragma unroll
            for (int i = 0; i < raw_n; i++) {
                raw[u][i] = *reinterpret_cast<exl3_g_u32 *>(
                    b_c + static_cast<size_t>(u) * b_stride + off[i]);
            }
        }
#pragma unroll
        for (unsigned u = 0; u < U; u++) {
            half16 a_frag = {};
            if (active) {
                const _Float16 *ap = xh_row + static_cast<size_t>(u) * 16U;
                const half8 lo = *reinterpret_cast<const half8 *>(ap);
                const half8 hi = *reinterpret_cast<const half8 *>(ap + 8U);
                a_frag = {lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                          hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
            }
            half2 f0 = {};
            half2 f1 = {};
            half2 f2 = {};
            half2 f3 = {};
            dq_tile_lane<BITS, CB>(raw[u], lp, f0, f1, f2, f3);
            const half16 b_frag = b_frag_from_dq(f0, f1, f2, f3, lane);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
        }
        b_c += static_cast<size_t>(U) * b_stride;
        xh_row += static_cast<size_t>(U) * 16U;
    }
    for (; kt < kb1_u; kt++) {
#pragma unroll
        for (int i = 0; i < raw_n; i++) {
            opaque_u32(off[i]);
        }
        uint32_t raw[raw_n];
#pragma unroll
        for (int i = 0; i < raw_n; i++) {
            raw[i] = *reinterpret_cast<exl3_g_u32 *>(b_c + off[i]);
        }
        half16 a_frag = {};
        if (active) {
            const half8 lo = *reinterpret_cast<const half8 *>(xh_row);
            const half8 hi = *reinterpret_cast<const half8 *>(xh_row + 8U);
            a_frag = {lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                      hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
        }
        half2 f0 = {};
        half2 f1 = {};
        half2 f2 = {};
        half2 f3 = {};
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
        const half16 b_frag = b_frag_from_dq(f0, f1, f2, f3, lane);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
        b_c += b_stride;
        xh_row += 16U;
    }
    return acc;
}

template <int BITS, int CB, unsigned W>
__global__ __launch_bounds__(W *wave) void exl3_wmma16_splitk_kernel(exl3_seg_table t)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t gtile = blockIdx.x;
    const unsigned si = find_seg(t, gtile >> 3);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t tile_n = gtile - (s.first_block << 3);
    const uint32_t k_tiles = t.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;

    float8 acc = {};
    if (kb0 < kb1) {
        acc = wmma16_k_range<BITS, CB, 4U>(s, t.k, t.tokens, tile_n, kb0, kb1, lane);
    }

    __shared__ float red[W][16][16];
    const unsigned l16 = lane & 15U;
    const unsigned half_w = lane >> 4;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        red[wid][2U * v + half_w][l16] = acc[v];
    }
    __syncthreads();

    const uint32_t col = tile_n * 16U + l16;
    const unsigned rows_per_wave = 16U / W;
#pragma unroll
    for (unsigned i = 0; i < rows_per_wave; i++) {
        const uint32_t tok = wid * rows_per_wave + i;
        if (tok < t.tokens && half_w == 0U) {
            float sum = 0.0f;
#pragma unroll
            for (unsigned w = 0; w < W; w++) {
                sum += red[w][tok][l16];
            }
            s.y[static_cast<size_t>(tok) * s.y_stride + col] = sum;
        }
    }
}

template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_wmma16_fused_kernel(exl3_seg_table t)
{
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t gblk = blockIdx.x;
    const unsigned si = find_seg(t, gblk);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t wg_n = gblk - s.first_block;
    const uint32_t w_blk = block_id_or_self(t.block_ids, wg_n);
    const uint32_t tile_n = uni_u32(w_blk * 8U + wid);
    const uint32_t k_tiles = uni_u32(t.k >> 4);

    const float8 acc = wmma16_k_range<BITS, CB, 4U>(s, t.k, t.tokens, tile_n, 0U, k_tiles, lane);

    __shared__ float sm_c[16][128];
    const unsigned l16 = lane & 15U;
    const unsigned half_w = lane >> 4;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        sm_c[2U * v + half_w][wid * 16U + l16] = acc[v];
    }
    __syncthreads();

    const unsigned base_c = lane * 4U;
    const uint32_t svh_col = w_blk * 128U + base_c;
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.svh) + svh_col);
    const uint32_t out_col = wg_n * 128U + base_c;
    const uint32_t col_limit = t.block_ids != nullptr ? t.total_blocks * 128U : s.rows;

#pragma unroll
    for (unsigned pass = 0; pass < 2U; pass++) {
        const uint32_t tok = wid + pass * 8U;
        if (tok < t.tokens) {
            float v0 = sm_c[tok][base_c + 0U];
            float v1 = sm_c[tok][base_c + 1U];
            float v2 = sm_c[tok][base_c + 2U];
            float v3 = sm_c[tok][base_c + 3U];
            had128_wave(v0, v1, v2, v3, lane);
            v0 *= static_cast<float>(sc[0]);
            v1 *= static_cast<float>(sc[1]);
            v2 *= static_cast<float>(sc[2]);
            v3 *= static_cast<float>(sc[3]);

            float *dst = s.y + static_cast<size_t>(tok) * s.y_stride + out_col;
            store_col4(dst, out_col, col_limit, v0, v1, v2, v3);
        }
    }
}

// --- 4. Prefill WMMA kernel (T > 16, MTILES = 2/4/8 -> 32/64/128 tok/WG, BK = 64) ------------

template <int BITS, int CB, unsigned MTILES>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot WMMA K-loop keeps registers inline
__global__ __launch_bounds__(exl3_threads) void exl3_wmma_prefill_kernel(exl3_seg_table t)
{
    constexpr unsigned tm = MTILES * 16U;
    constexpr unsigned bk_tiles = 4U; // 64 K elements per barrier
    constexpr unsigned bk = bk_tiles * 16U;
    constexpr unsigned sh_a_stride = bk + 8U; // 72 halves (16-byte aligned, bank-conflict-free)
    constexpr unsigned a_vecs_per_thread = (tm * bk / 4U) / exl3_threads;
    constexpr unsigned unroll_k = 2U;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t tok0 = blockIdx.x * tm;
    const uint32_t gblk = blockIdx.y;
    const unsigned si = find_seg(t, gblk);
    const exl3_seg_item &s = t.seg[si];
    const uint32_t out_blk = gblk - s.first_block;
    const uint32_t w_blk = t.block_ids != nullptr ? t.block_ids[out_blk] : out_blk;
    const uint32_t tile_n = uni_u32(w_blk * 8U + wid);
    const uint32_t n_tiles = uni_u32(s.n_pad >> 4);
    const uint32_t k_blocks = uni_u32(t.k >> 6);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }

    const unsigned l16 = lane & 15U;

    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_c =
        to_global_char(uni_ptr(s.trellis)) + static_cast<size_t>(tile_n) * tile_bytes;
    const auto *xh_base = reinterpret_cast<const _Float16 *>(uni_ptr(s.xh));

    union shared_mem {
        __attribute__((aligned(16))) _Float16 a[tm][sh_a_stride];
        float c[16][128];
    };
    __shared__ shared_mem sm;

    const auto load_a_reg = [&](uint32_t kb, half4(&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            const uint32_t t_idx = tok0 + r < t.tokens ? tok0 + r : t.tokens - 1U;
            v[i] = *reinterpret_cast<const half4 *>(xh_base + static_cast<size_t>(t_idx) * t.k +
                                                    static_cast<size_t>(kb) * bk + c4);
        }
    };
    const auto store_a_lds = [&](const half4(&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            *reinterpret_cast<half4 *>(&sm.a[r][c4]) = tok0 + r < t.tokens ? v[i] : half4{};
        }
    };
    using half8 = _Float16 __attribute__((ext_vector_type(8)));
    const auto load_a_frag = [&](unsigned mt, unsigned k_off) {
        const _Float16 *ap = &sm.a[mt * 16U + l16][k_off];
        const half8 a0 = *reinterpret_cast<const half8 *>(ap + 0U);
        const half8 a1 = *reinterpret_cast<const half8 *>(ap + 8U);
        return half16{a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], a0[6], a0[7],
                      a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], a1[6], a1[7]};
    };

    float8 acc[MTILES] = {};
    half4 a_pref[a_vecs_per_thread];
    load_a_reg(0U, a_pref);

    for (uint32_t kb = 0; kb < k_blocks; kb++) {
        __syncthreads();
        store_a_lds(a_pref);
        __syncthreads();
        if (kb + 1U < k_blocks) {
            load_a_reg(kb + 1U, a_pref);
        }

#pragma unroll
        for (unsigned g = 0; g < bk_tiles; g += unroll_k) {
#pragma unroll
            for (int i = 0; i < raw_n; i++) {
                opaque_u32(off[i]);
            }
            uint32_t raw[unroll_k][raw_n];
#pragma unroll
            for (unsigned u = 0; u < unroll_k; u++) {
#pragma unroll
                for (int i = 0; i < raw_n; i++) {
                    raw[u][i] = *reinterpret_cast<exl3_g_u32 *>(
                        b_c + static_cast<size_t>(g + u) * b_stride + off[i]);
                }
            }
#pragma unroll
            for (unsigned u = 0; u < unroll_k; u++) {
                half2 f0 = {};
                half2 f1 = {};
                half2 f2 = {};
                half2 f3 = {};
                dq_tile_lane<BITS, CB>(raw[u], lp, f0, f1, f2, f3);
                const half16 b_frag = b_frag_from_dq(f0, f1, f2, f3, lane);

                const unsigned k_off = (g + u) * 16U;
                half16 af_cur = load_a_frag(0U, k_off);
#pragma unroll
                for (unsigned mt = 0; mt < MTILES; mt++) {
                    half16 af_next = {};
                    if (mt + 1U < MTILES) {
                        af_next = load_a_frag(mt + 1U, k_off);
                    }
                    acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_cur, b_frag, acc[mt]);
                    if (mt + 1U < MTILES) {
                        af_cur = af_next;
                    }
                }
            }
        }
        b_c += static_cast<size_t>(bk_tiles) * b_stride;
    }

    // Epilogue: process one 16-token slice at a time in sm.c[16][128], apply H_128 * svh, store.
    const unsigned half_w = lane >> 4;
    const unsigned base_c = lane * 4U;
    const uint32_t svh_col = w_blk * 128U + base_c;
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.svh) + svh_col);
    const uint32_t out_col = out_blk * 128U + base_c;
    const uint32_t col_limit = t.block_ids != nullptr ? t.total_blocks * 128U : s.rows;

#pragma unroll
    for (unsigned mt = 0; mt < MTILES; mt++) {
        const uint32_t slice_t0 = tok0 + mt * 16U;
        if (slice_t0 >= t.tokens) {
            break;
        }
        __syncthreads();
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            const unsigned r = 2U * v + half_w;
            sm.c[r][wid * 16U + l16] = acc[mt][v];
        }
        __syncthreads();

#pragma unroll
        for (unsigned pass = 0; pass < 2U; pass++) {
            const unsigned r = wid + pass * 8U;
            const uint32_t tok = slice_t0 + r;
            if (tok < t.tokens) {
                float v0 = sm.c[r][base_c + 0U];
                float v1 = sm.c[r][base_c + 1U];
                float v2 = sm.c[r][base_c + 2U];
                float v3 = sm.c[r][base_c + 3U];
                had128_wave(v0, v1, v2, v3, lane);
                v0 *= static_cast<float>(sc[0]);
                v1 *= static_cast<float>(sc[1]);
                v2 *= static_cast<float>(sc[2]);
                v3 *= static_cast<float>(sc[3]);

                float *dst = s.y + static_cast<size_t>(tok) * s.y_stride + out_col;
                store_col4(dst, out_col, col_limit, v0, v1, v2, v3);
            }
        }
    }
}

// --- 5. Pruned-block row gather kernel -------------------------------------------------------

__global__ __launch_bounds__(exl3_threads) void gather_rows_kernel(
    const float *__restrict__ block_y, size_t block_stride, const uint32_t *__restrict__ pos_map,
    uint32_t n_rows, float *__restrict__ out, size_t out_stride)
{
    const uint32_t r = blockIdx.x * exl3_threads + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (r >= n_rows) {
        return;
    }
    out[static_cast<size_t>(tok) * out_stride + r] =
        block_y[static_cast<size_t>(tok) * block_stride + pos_map[r]];
}

// --- Dispatch helpers ------------------------------------------------------------------------

hipError_t launch_had128_out_inplace(const exl3_seg_table &t, hipStream_t stream)
{
    const dim3 grid((t.total_blocks + exl3_waves - 1U) / exl3_waves, t.tokens);
    had128_out_inplace_kernel<<<grid, exl3_threads, 0, stream>>>(t);
    return hipGetLastError();
}

template <int BITS, int CB, unsigned W>
hipError_t launch_matvec_splitk(const exl3_seg_table &t, bool *had_out_done, hipStream_t stream)
{
    if (t.tokens == 1U) {
        const dim3 grid(t.total_blocks * 8U, 1U);
        exl3_matvec_splitk_kernel<BITS, CB, 1U, W><<<grid, W * wave, 0, stream>>>(t);
    } else if (t.tokens == 2U) {
        const dim3 grid(t.total_blocks * 8U, 1U);
        exl3_matvec_splitk_kernel<BITS, CB, 2U, W><<<grid, W * wave, 0, stream>>>(t);
    } else if (t.tokens == 3U) {
        const dim3 grid(t.total_blocks * 8U, 1U);
        exl3_matvec_splitk_kernel<BITS, CB, 3U, W><<<grid, W * wave, 0, stream>>>(t);
    } else {
        const dim3 grid(t.total_blocks * 8U, (t.tokens + 3U) / 4U);
        exl3_matvec_splitk_kernel<BITS, CB, 4U, W><<<grid, W * wave, 0, stream>>>(t);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }
    if (had_out_done != nullptr) {
        *had_out_done = false;
        return hipSuccess;
    }
    return launch_had128_out_inplace(t, stream);
}

template <int BITS, int CB>
hipError_t launch_prefill(const exl3_seg_table &t, bool *had_out_done, hipStream_t stream)
{
    if (had_out_done != nullptr) {
        *had_out_done = true;
    }
    if (t.tokens >= 96U && ((t.tokens + 127U) / 128U) * t.total_blocks >= 80U) {
        const dim3 grid((t.tokens + 127U) / 128U, t.total_blocks);
        exl3_wmma_prefill_kernel<BITS, CB, 8U><<<grid, exl3_threads, 0, stream>>>(t);
    } else if (t.tokens >= 48U && ((t.tokens + 63U) / 64U) * t.total_blocks >= 40U) {
        const dim3 grid((t.tokens + 63U) / 64U, t.total_blocks);
        exl3_wmma_prefill_kernel<BITS, CB, 4U><<<grid, exl3_threads, 0, stream>>>(t);
    } else {
        const dim3 grid((t.tokens + 31U) / 32U, t.total_blocks);
        exl3_wmma_prefill_kernel<BITS, CB, 2U><<<grid, exl3_threads, 0, stream>>>(t);
    }
    return hipGetLastError();
}

template <int BITS, int CB>
hipError_t launch_wmma16(const exl3_seg_table &t, bool use_splitk, bool *had_out_done,
                         hipStream_t stream)
{
    if (use_splitk) {
        const dim3 grid(t.total_blocks * 8U, 1U);
        exl3_wmma16_splitk_kernel<BITS, CB, 4U><<<grid, 4U * wave, 0, stream>>>(t);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
        if (had_out_done != nullptr) {
            *had_out_done = false;
            return hipSuccess;
        }
        return launch_had128_out_inplace(t, stream);
    }
    if (had_out_done != nullptr) {
        *had_out_done = true;
    }
    const dim3 grid(t.total_blocks, 1U);
    exl3_wmma16_fused_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(t);
    return hipGetLastError();
}

template <int BITS, int CB>
hipError_t launch_exl3(const exl3_seg_table &t, bool batch_invariant, bool *had_out_done,
                       hipStream_t stream)
{
    bool all_full_blocks = t.block_ids == nullptr;
    for (uint32_t i = 0; i < t.count && all_full_blocks; i++) {
        all_full_blocks = t.seg[i].rows == t.seg[i].n_pad;
    }
    const bool use_splitk = t.total_blocks < exl3_splitk_blk_cap && all_full_blocks;

    if (t.tokens > 16U) {
        return launch_prefill<BITS, CB>(t, had_out_done, stream);
    }
    /* Narrow projections (N < 4096) starve CUs under 128-col WMMA16; split-K fdot2 in 4-token
     * chunks is bit-invariant across T = 1..16 and keeps all 40 CUs busy at T = 1..4. */
    if (use_splitk && t.total_blocks < 32U) {
        if ((t.k >> 4) <= 32U) {
            return launch_matvec_splitk<BITS, CB, 4U>(t, had_out_done, stream);
        }
        return launch_matvec_splitk<BITS, CB, 8U>(t, had_out_done, stream);
    }
    if (batch_invariant || t.tokens > 4U) {
        return launch_wmma16<BITS, CB>(t, use_splitk, had_out_done, stream);
    }
    /* Plain T = 1..4: >= 64 blocks (512+ waves) saturates all 40 CUs in a single fused launch,
     * avoiding the trailing had128_out_inplace pass on Inkling/Qwen4 multi-segment groups. */
    if (use_splitk && t.total_blocks < 64U) {
        return launch_matvec_splitk<BITS, CB, 4U>(t, had_out_done, stream);
    }
    if (had_out_done != nullptr) {
        *had_out_done = true;
    }
    const dim3 grid(t.total_blocks, 1U);
    if (t.tokens == 1U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 1U><<<grid, exl3_threads, 0, stream>>>(t);
    } else if (t.tokens == 2U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 2U><<<grid, exl3_threads, 0, stream>>>(t);
    } else if (t.tokens == 3U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 3U><<<grid, exl3_threads, 0, stream>>>(t);
    } else {
        exl3_matvec_fdot2_kernel<BITS, CB, 4U><<<grid, exl3_threads, 0, stream>>>(t);
    }
    return hipGetLastError();
}

template <int CB>
hipError_t dispatch_bits(int bits_code, const exl3_seg_table &t, bool batch_invariant,
                         bool *had_out_done, hipStream_t stream)
{
    switch (bits_code) {
    case 1:
        return launch_exl3<1, CB>(t, batch_invariant, had_out_done, stream);
    case 2:
        return launch_exl3<2, CB>(t, batch_invariant, had_out_done, stream);
    case 3:
        return launch_exl3<3, CB>(t, batch_invariant, had_out_done, stream);
    case 4:
        return launch_exl3<4, CB>(t, batch_invariant, had_out_done, stream);
    case 5:
        return launch_exl3<5, CB>(t, batch_invariant, had_out_done, stream);
    case 6:
        return launch_exl3<6, CB>(t, batch_invariant, had_out_done, stream);
    case 7:
        return launch_exl3<7, CB>(t, batch_invariant, had_out_done, stream);
    case 8:
        return launch_exl3<8, CB>(t, batch_invariant, had_out_done, stream);
    default:
        break;
    }
    if constexpr (CB == 2) {
        switch (bits_code) {
        case 17:
            return launch_exl3<17, 2>(t, batch_invariant, had_out_done, stream);
        case 18:
            return launch_exl3<18, 2>(t, batch_invariant, had_out_done, stream);
        case 19:
            return launch_exl3<19, 2>(t, batch_invariant, had_out_done, stream);
        default:
            break;
        }
    }
    return hipErrorInvalidValue;
}

hipError_t dispatch_cb(enum rf_exl3_cb cb, int bits_code, const exl3_seg_table &t,
                       bool batch_invariant, bool *had_out_done, hipStream_t stream)
{
    if (cb == RF_EXL3_3INST) {
        return dispatch_bits<0>(bits_code, t, batch_invariant, had_out_done, stream);
    }
    if (cb == RF_EXL3_MCG) {
        return dispatch_bits<1>(bits_code, t, batch_invariant, had_out_done, stream);
    }
    return dispatch_bits<2>(bits_code, t, batch_invariant, had_out_done, stream);
}

} // namespace

extern "C" {

hipError_t rf_exl3_had128_in(const float *x_f32, const uint16_t *x_f16, size_t x_stride,
                             const uint16_t *suh, uint32_t k, uint32_t tokens, uint16_t *xh,
                             hipStream_t stream)
{
    if (((x_f32 == nullptr) == (x_f16 == nullptr)) || suh == nullptr || xh == nullptr || k == 0 ||
        (k % 128U) != 0 || tokens == 0) {
        return hipErrorInvalidValue;
    }
    const size_t stride = x_stride != 0 ? x_stride : k;
    if (stride < k || (stride % 4U) != 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(k / 128U, tokens);
    had128_in_kernel<<<grid, wave, 0, stream>>>(x_f32, x_f16, stride, suh, k, xh);
    return hipGetLastError();
}

hipError_t rf_exl3_had128_in_multi(const struct rf_exl3_had_seg *segs, uint32_t count, uint32_t k,
                                   uint32_t tokens, hipStream_t stream)
{
    if (segs == nullptr || count == 0 || count > RF_EXL3_MAX_SEGMENTS || k == 0 ||
        (k % 128U) != 0 || tokens == 0) {
        return hipErrorInvalidValue;
    }
    exl3_had_table tbl = {};
    tbl.k = k;
    for (uint32_t i = 0; i < count; i++) {
        const rf_exl3_had_seg &s = segs[i];
        if (((s.x_f32 == nullptr) == (s.x_f16 == nullptr)) || s.suh == nullptr || s.xh == nullptr) {
            return hipErrorInvalidValue;
        }
        const size_t stride = s.x_stride != 0 ? s.x_stride : k;
        if (stride < k || (stride % 4U) != 0) {
            return hipErrorInvalidValue;
        }
        tbl.seg[i] = s;
        tbl.seg[i].x_stride = stride;
    }
    const dim3 grid(k / 128U, tokens, count);
    had128_in_multi_kernel<<<grid, wave, 0, stream>>>(tbl);
    return hipGetLastError();
}

hipError_t rf_exl3_linear(const struct rf_exl3_weight *w, const uint16_t *xh, uint32_t tokens,
                          float *y, size_t y_stride, const uint32_t *block_ids, uint32_t n_blocks,
                          bool batch_invariant, hipStream_t stream)
{
    if (w == nullptr || w->trellis == nullptr || w->svh == nullptr || xh == nullptr ||
        y == nullptr || w->k == 0 || (w->k % 128U) != 0 || w->n_pad == 0 ||
        (w->n_pad % 128U) != 0 || w->rows == 0 || w->rows > w->n_pad || tokens == 0 ||
        !rf_exl3_valid_rate(w->bits, w->half_bit, w->cb)) {
        return hipErrorInvalidValue;
    }
    const uint32_t nb = block_ids != nullptr ? n_blocks : w->n_pad / 128U;
    if (nb == 0) {
        return hipErrorInvalidValue;
    }
    const size_t default_stride = block_ids != nullptr ? static_cast<size_t>(nb) * 128U : w->rows;
    const size_t stride = y_stride != 0 ? y_stride : default_stride;
    if (stride < default_stride) {
        return hipErrorInvalidValue;
    }
    exl3_seg_table tbl = {};
    tbl.seg[0] = {
        .trellis = w->trellis,
        .svh = w->svh,
        .xh = xh,
        .y = y,
        .y_stride = stride,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .first_block = 0U,
    };
    tbl.block_ids = block_ids;
    tbl.count = 1U;
    tbl.k = w->k;
    tbl.tokens = tokens;
    tbl.total_blocks = nb;
    const int bits_code =
        w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    return dispatch_cb(w->cb, bits_code, tbl, batch_invariant, nullptr, stream);
}

hipError_t rf_exl3_linear_segments(const struct rf_exl3_linear_seg *segs, uint32_t count,
                                   uint32_t tokens, bool batch_invariant, bool *had_out_done,
                                   hipStream_t stream)
{
    if (segs == nullptr || count == 0 || count > RF_EXL3_MAX_SEGMENTS || tokens == 0 ||
        segs[0].w == nullptr) {
        return hipErrorInvalidValue;
    }
    const struct rf_exl3_weight *w0 = segs[0].w;
    if (w0->k == 0 || (w0->k % 128U) != 0 || !rf_exl3_valid_rate(w0->bits, w0->half_bit, w0->cb)) {
        return hipErrorInvalidValue;
    }
    exl3_seg_table tbl = {};
    tbl.count = count;
    tbl.k = w0->k;
    tbl.tokens = tokens;
    uint32_t blocks = 0U;
    for (uint32_t i = 0; i < count; i++) {
        const struct rf_exl3_weight *w = segs[i].w;
        if (w == nullptr || w->trellis == nullptr || w->svh == nullptr || segs[i].xh == nullptr ||
            segs[i].y == nullptr || w->k != w0->k || w->bits != w0->bits ||
            w->half_bit != w0->half_bit || w->cb != w0->cb || w->n_pad == 0 ||
            (w->n_pad % 128U) != 0 || w->rows == 0 || w->rows > w->n_pad) {
            return hipErrorInvalidValue;
        }
        const size_t stride = segs[i].y_stride != 0 ? segs[i].y_stride : w->rows;
        if (stride < w->rows) {
            return hipErrorInvalidValue;
        }
        tbl.seg[i] = {
            .trellis = w->trellis,
            .svh = w->svh,
            .xh = segs[i].xh,
            .y = segs[i].y,
            .y_stride = stride,
            .n_pad = w->n_pad,
            .rows = w->rows,
            .first_block = blocks,
        };
        blocks += w->n_pad / 128U;
    }
    tbl.total_blocks = blocks;
    const int bits_code =
        w0->half_bit ? (16 + static_cast<int>(w0->bits)) : static_cast<int>(w0->bits);
    return dispatch_cb(w0->cb, bits_code, tbl, batch_invariant, had_out_done, stream);
}

hipError_t rf_exl3_swiglu_had128_in(const float *gate, const float *up, const uint16_t *gate_svh,
                                    const uint16_t *up_svh, const uint16_t *down_suh, uint32_t ff,
                                    uint32_t tokens, uint16_t *xh_down, hipStream_t stream)
{
    if (gate == nullptr || up == nullptr || down_suh == nullptr || xh_down == nullptr || ff == 0 ||
        (ff % 128U) != 0 || tokens == 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(ff / 128U, tokens);
    swiglu_had128_in_kernel<<<grid, wave, 0, stream>>>(gate, up, gate_svh, up_svh, down_suh, ff,
                                                       xh_down);
    return hipGetLastError();
}

hipError_t rf_exl3_gather_rows(const float *block_y, size_t block_stride, const uint32_t *pos_map,
                               uint32_t n_rows, uint32_t tokens, float *out, size_t out_stride,
                               hipStream_t stream)
{
    if (block_y == nullptr || pos_map == nullptr || out == nullptr || n_rows == 0 || tokens == 0) {
        return hipErrorInvalidValue;
    }
    const size_t ostride = out_stride != 0 ? out_stride : n_rows;
    if (ostride < n_rows) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((n_rows + exl3_threads - 1U) / exl3_threads, tokens);
    gather_rows_kernel<<<grid, exl3_threads, 0, stream>>>(block_y, block_stride, pos_map, n_rows,
                                                          out, ostride);
    return hipGetLastError();
}

} // extern "C"

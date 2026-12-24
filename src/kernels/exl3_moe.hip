// Grouped & sorted MoE EXL3 kernels for RDNA 3.5 / gfx1151 (rf_exl3_ops.h).
//
// Serves both Qwen4 35B-A3B (256 experts, top-8, hidden=2048, ff=512, standard SwiGLU) and
// Inkling 2 Mini (128 experts, top-8, hidden=2304, ff=1152, softcapped SITU) with zero scratch
// across all 11 bitrates and 3 codebooks:
// - rf_exl3_moe_had128_in_dual: dual per-pick H_128(x * suh) / sqrt(128) -> FP16 for gate + up.
// - rf_exl3_moe_swiglu_had128_in: fused SwiGLU / Inkling SITU + down_proj H_128 input rotation.
// - rf_exl3_moe_matvec: decode (groups == nullptr: split-K=4 on narrow gate/up + fused 128-col
//   on wide/short-K down) and grouped speculative batch (groups != nullptr: bit-invariant across
//   batch sizes, reading each expert's weights once per chunk of up to 4 picks).
// - rf_exl3_moe_gemm: prefill WMMA over rf_moe_sorted tiles (up to RF_MOE_TILE = 32 picks/WG,
//   BK = 64, register-transposed ds_bpermute B, fused output H_128 * svh).

#include "exl3_common.h"
#include "moe_groups.h"
#include "rf_exl3_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using namespace rf_exl3_dev;

// --- 1. Per-pick input Hadamard & fused SwiGLU/SITU + down input Hadamard --------------------

__global__ __launch_bounds__(wave) void moe_had128_in_dual_kernel(
    const float *__restrict__ x_f32, const uint16_t *__restrict__ x_f16, size_t x_stride,
    const uint16_t *__restrict__ suh_a, const uint16_t *__restrict__ suh_b,
    const int32_t *__restrict__ ids, uint32_t k, uint32_t per_row, uint16_t *__restrict__ xh_a,
    uint16_t *__restrict__ xh_b)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(ids[pick]);
    const uint32_t row = pick / per_row;
    const uint32_t col = blk * 128U + lane * 4U;

    float x0 = 0.0f;
    float x1 = 0.0f;
    float x2 = 0.0f;
    float x3 = 0.0f;
    if (x_f32 != nullptr) {
        const float4 xv =
            *reinterpret_cast<const float4 *>(x_f32 + static_cast<size_t>(row) * x_stride + col);
        x0 = xv.x;
        x1 = xv.y;
        x2 = xv.z;
        x3 = xv.w;
    } else {
        const half4 xv = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(x_f16) + static_cast<size_t>(row) * x_stride + col);
        x0 = static_cast<float>(xv[0]);
        x1 = static_cast<float>(xv[1]);
        x2 = static_cast<float>(xv[2]);
        x3 = static_cast<float>(xv[3]);
    }
    const size_t e_off = static_cast<size_t>(expert) * k + col;
    const size_t p_off = static_cast<size_t>(pick) * k + col;

    const half4 sca =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(suh_a) + e_off);
    float a0 = x0 * static_cast<float>(sca[0]);
    float a1 = x1 * static_cast<float>(sca[1]);
    float a2 = x2 * static_cast<float>(sca[2]);
    float a3 = x3 * static_cast<float>(sca[3]);
    had128_wave(a0, a1, a2, a3, lane);
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh_a) +
                               p_off) = {static_cast<_Float16>(a0), static_cast<_Float16>(a1),
                                         static_cast<_Float16>(a2), static_cast<_Float16>(a3)};

    const half4 scb =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(suh_b) + e_off);
    float b0 = x0 * static_cast<float>(scb[0]);
    float b1 = x1 * static_cast<float>(scb[1]);
    float b2 = x2 * static_cast<float>(scb[2]);
    float b3 = x3 * static_cast<float>(scb[3]);
    had128_wave(b0, b1, b2, b3, lane);
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh_b) +
                               p_off) = {static_cast<_Float16>(b0), static_cast<_Float16>(b1),
                                         static_cast<_Float16>(b2), static_cast<_Float16>(b3)};
}

__device__ __forceinline__ float apply_act(float g, float u, float gate_cap, float inv_gate_cap,
                                           float up_cap, float inv_up_cap)
{
    const float sig = 1.0f / (1.0f + expf(-g));
    const float ga = gate_cap > 0.0f ? tanhf(g * inv_gate_cap) * gate_cap * sig : g * sig;
    const float ua = up_cap > 0.0f ? tanhf(u * inv_up_cap) * up_cap : u;
    return ga * ua;
}

__global__ __launch_bounds__(wave) void moe_swiglu_had128_in_kernel(
    const float *__restrict__ gate, const float *__restrict__ up,
    const uint16_t *__restrict__ gate_svh_all, const uint16_t *__restrict__ up_svh_all,
    float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap,
    const uint16_t *__restrict__ down_suh_all, const int32_t *__restrict__ ids, uint32_t ff,
    uint16_t *__restrict__ xh_down)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(ids[pick]);
    const uint32_t col = blk * 128U + lane * 4U;
    const size_t off = static_cast<size_t>(pick) * ff + col;
    const size_t e_off = static_cast<size_t>(expert) * ff + col;

    const float4 gv = *reinterpret_cast<const float4 *>(gate + off);
    const float4 uv = *reinterpret_cast<const float4 *>(up + off);
    float g0 = gv.x;
    float g1 = gv.y;
    float g2 = gv.z;
    float g3 = gv.w;
    if (gate_svh_all != nullptr) {
        had128_wave(g0, g1, g2, g3, lane);
        const half4 gsc = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(gate_svh_all) + e_off);
        g0 *= static_cast<float>(gsc[0]);
        g1 *= static_cast<float>(gsc[1]);
        g2 *= static_cast<float>(gsc[2]);
        g3 *= static_cast<float>(gsc[3]);
    }
    float u0 = uv.x;
    float u1 = uv.y;
    float u2 = uv.z;
    float u3 = uv.w;
    if (up_svh_all != nullptr) {
        had128_wave(u0, u1, u2, u3, lane);
        const half4 usc = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(up_svh_all) + e_off);
        u0 *= static_cast<float>(usc[0]);
        u1 *= static_cast<float>(usc[1]);
        u2 *= static_cast<float>(usc[2]);
        u3 *= static_cast<float>(usc[3]);
    }

    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(down_suh_all) + e_off);

    float v0 =
        apply_act(g0, u0, gate_cap, inv_gate_cap, up_cap, inv_up_cap) * static_cast<float>(sc[0]);
    float v1 =
        apply_act(g1, u1, gate_cap, inv_gate_cap, up_cap, inv_up_cap) * static_cast<float>(sc[1]);
    float v2 =
        apply_act(g2, u2, gate_cap, inv_gate_cap, up_cap, inv_up_cap) * static_cast<float>(sc[2]);
    float v3 =
        apply_act(g3, u3, gate_cap, inv_gate_cap, up_cap, inv_up_cap) * static_cast<float>(sc[3]);
    had128_wave(v0, v1, v2, v3, lane);
    const half4 out = {static_cast<_Float16>(v0), static_cast<_Float16>(v1),
                       static_cast<_Float16>(v2), static_cast<_Float16>(v3)};
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh_down) + off) = out;
}

// --- 2. MoE decode (split-K + fused 128-col) & grouped speculative batch kernels -------------

struct exl3_moe_args {
    const uint16_t *trellis[2];
    const uint16_t *svh[2];
    const uint16_t *xh[2];
    float *y[2];
    const int32_t *ids;
    const rf_moe_groups *groups;
    const rf_moe_sorted *sorted;
    size_t trellis_stride_u16;
    uint32_t k;
    uint32_t n_pad;
    uint32_t rows;
    uint32_t n_blocks;
    uint32_t n_proj;
};

__global__ __launch_bounds__(exl3_threads) void moe_had128_out_inplace_kernel(exl3_moe_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x * exl3_waves + wid;
    if (blk >= a.n_blocks) {
        return;
    }
    const uint32_t pick = blockIdx.y;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = static_cast<uint32_t>(a.ids[pick]);
    const uint32_t col = blk * 128U + lane * 4U;
    float *p = a.y[proj] + static_cast<size_t>(pick) * a.rows + col;
    const float4 yv = *reinterpret_cast<const float4 *>(p);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    had128_wave(v0, v1, v2, v3, lane);
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh[proj]) +
                                         static_cast<size_t>(expert) * a.rows + col);
    *reinterpret_cast<float4 *>(p) =
        float4{v0 * static_cast<float>(sc[0]), v1 * static_cast<float>(sc[1]),
               v2 * static_cast<float>(sc[2]), v3 * static_cast<float>(sc[3])};
}

template <int BITS, int CB, unsigned U>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot K-loop keeps registers inline
__device__ __forceinline__ float moe_fdot2_single(const uint16_t *trellis_e, const uint16_t *xh_p,
                                                  uint32_t n_tiles, uint32_t tile_n, uint32_t kb0,
                                                  uint32_t kb1, unsigned lane)
{
    const uint32_t n_tiles_u = uni_u32(n_tiles);
    const uint32_t tile_n_u = uni_u32(tile_n);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }
    uint32_t a_off = (lane & 3U) * 4U;

    const uint32_t b_stride = n_tiles_u * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(trellis_e)) +
                       (static_cast<size_t>(kb0_u) * n_tiles_u + tile_n_u) * tile_bytes;
    exl3_g_char *a_c = to_global_char(uni_ptr(xh_p) + static_cast<size_t>(kb0_u) * 16U);

    float acc_a = 0.0f;
    float acc_b = 0.0f;
    uint32_t kt = kb0_u;
    if constexpr (U > 1U) {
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
                acc_a = fdot2(__builtin_bit_cast(half2, a01[u]), f0, acc_a);
                acc_a = fdot2(__builtin_bit_cast(half2, a89[u]), f1, acc_a);
                acc_b = fdot2(__builtin_bit_cast(half2, a01[u]), f2, acc_b);
                acc_b = fdot2(__builtin_bit_cast(half2, a89[u]), f3, acc_b);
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
        const half2 h01 = __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_off));
        const half2 h89 =
            __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + 16U + a_off));
        half2 f0 = {};
        half2 f1 = {};
        half2 f2 = {};
        half2 f3 = {};
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
        acc_a = fdot2(h01, f0, acc_a);
        acc_a = fdot2(h89, f1, acc_a);
        acc_b = fdot2(h01, f2, acc_b);
        acc_b = fdot2(h89, f3, acc_b);
        b_c += b_stride;
        a_c += 32U;
    }

    acc_a += __shfl_xor(acc_a, 1, 32);
    acc_a += __shfl_xor(acc_a, 2, 32);
    acc_b += __shfl_xor(acc_b, 1, 32);
    acc_b += __shfl_xor(acc_b, 2, 32);
    const int src = static_cast<int>((lane & 7U) * 4U);
    const float v_a = __shfl(acc_a, src, 32);
    const float v_b = __shfl(acc_b, src, 32);
    return (lane & 8U) != 0U ? v_b : v_a;
}

// 2a. Split-K decode MoE kernel (W = 4 waves per 16-col N-tile, grid = (n_tiles, n_picks, n_proj))
template <int BITS, int CB, unsigned W>
__global__ __launch_bounds__(W *wave) void exl3_moe_splitk_kernel(exl3_moe_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = static_cast<uint32_t>(a.ids[pick]);
    const uint32_t k_tiles = a.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;

    float val = 0.0f;
    if (kb0 < kb1) {
        const uint16_t *te = a.trellis[proj] + static_cast<size_t>(expert) * a.trellis_stride_u16;
        const uint16_t *xp = a.xh[proj] + static_cast<size_t>(pick) * a.k;
        val = moe_fdot2_single<BITS, CB, rate_traits<BITS>::unroll_t1>(te, xp, a.n_pad >> 4, tile_n,
                                                                       kb0, kb1, lane);
    }

    __shared__ float red[W][16];
    if (lane < 16U) {
        red[wid][lane] = val;
    }
    __syncthreads();

    if (wid == 0 && lane < 16U) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < W; w++) {
            sum += red[w][lane];
        }
        a.y[proj][static_cast<size_t>(pick) * a.rows + static_cast<size_t>(tile_n) * 16U + lane] =
            sum;
    }
}

// 2b. Fused 128-col decode MoE kernel (8 waves/WG, grid = (n_blocks, n_picks, n_proj))
template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_moe_fused_kernel(exl3_moe_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = static_cast<uint32_t>(a.ids[pick]);
    const uint32_t tile_n = blk * 8U + wid;
    const uint32_t k_tiles = a.k >> 4;

    const uint16_t *te = a.trellis[proj] + static_cast<size_t>(expert) * a.trellis_stride_u16;
    const uint16_t *xp = a.xh[proj] + static_cast<size_t>(pick) * a.k;
    const float val = moe_fdot2_single<BITS, CB, rate_traits<BITS>::unroll_t1>(
        te, xp, a.n_pad >> 4, tile_n, 0U, k_tiles, lane);

    __shared__ float smem[128];
    if (lane < 16U) {
        smem[wid * 16U + lane] = val;
    }
    __syncthreads();

    if (wid == 0) {
        const unsigned base_c = lane * 4U;
        float v0 = smem[base_c + 0U];
        float v1 = smem[base_c + 1U];
        float v2 = smem[base_c + 2U];
        float v3 = smem[base_c + 3U];
        had128_wave(v0, v1, v2, v3, lane);

        const uint32_t col = blk * 128U + base_c;
        const half4 sc =
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh[proj]) +
                                             static_cast<size_t>(expert) * a.n_pad + col);
        v0 *= static_cast<float>(sc[0]);
        v1 *= static_cast<float>(sc[1]);
        v2 *= static_cast<float>(sc[2]);
        v3 *= static_cast<float>(sc[3]);

        float *dst = a.y[proj] + static_cast<size_t>(pick) * a.rows + col;
        store_col4(dst, col, a.rows, v0, v1, v2, v3);
    }
}

// Shared multi-pick (M = 2 or 4) K-range fdot2 helper for grouped MoE kernels.
template <int BITS, int CB, unsigned M>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): hot K-loop keeps registers inline
__device__ __forceinline__ void moe_fdot2_multi(const uint16_t *trellis_e, const uint16_t *xh_base,
                                                uint32_t k, uint32_t n_tiles, uint32_t tile_n,
                                                uint32_t kb0, uint32_t kb1, const unsigned *pick,
                                                unsigned m, unsigned lane, float (&out_col)[M])
{
    const uint32_t n_tiles_u = uni_u32(n_tiles);
    const uint32_t tile_n_u = uni_u32(tile_n);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }
    uint32_t a_off = (lane & 3U) * 4U;

    const uint32_t b_stride = n_tiles_u * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(trellis_e)) +
                       (static_cast<size_t>(kb0_u) * n_tiles_u + tile_n_u) * tile_bytes;
    exl3_g_char *xh_c = to_global_char(uni_ptr(xh_base));
    const size_t xh_row_bytes = static_cast<size_t>(k) * 2U;
    const size_t kb0_bytes = static_cast<size_t>(kb0_u) * 32U;

    exl3_g_char *a_ptr[M];
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        const unsigned p = r < m ? pick[r] : pick[0];
        a_ptr[r] = xh_c + static_cast<size_t>(p) * xh_row_bytes + kb0_bytes;
    }

    float acc_a[M] = {};
    float acc_b[M] = {};
    for (uint32_t kt = kb0_u; kt < kb1_u; kt++) {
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
        half2 h01[M];
        half2 h89[M];
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            h01[r] = __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_ptr[r] + a_off));
            h89[r] =
                __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_ptr[r] + 16U + a_off));
            a_ptr[r] += 32U;
        }
        half2 f0 = {};
        half2 f1 = {};
        half2 f2 = {};
        half2 f3 = {};
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            acc_a[r] = fdot2(h01[r], f0, acc_a[r]);
            acc_a[r] = fdot2(h89[r], f1, acc_a[r]);
            acc_b[r] = fdot2(h01[r], f2, acc_b[r]);
            acc_b[r] = fdot2(h89[r], f3, acc_b[r]);
        }
        b_c += b_stride;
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

// 2c. Split-K grouped speculative batch MoE kernel (W = 4 waves/16-col tile, bit-invariant).
// Saturates all 40 CUs on narrow gate/up (e.g. Qwen4 n_blocks=4 -> 256-512 WGs vs 32 WGs).
template <int BITS, int CB>
__device__ __forceinline__ void
moe_grouped_splitk_compute(const uint16_t *te, const uint16_t *xh, uint32_t k, uint32_t n_tiles,
                           uint32_t tile_n, uint32_t kb0, uint32_t kb1,
                           const unsigned pick[rf_groups::group_chunk], unsigned m, unsigned lane,
                           float red_row[rf_groups::group_chunk][16])
{
    float vals[rf_groups::group_chunk] = {};
    if (kb0 < kb1) {
        if (m == 1U) {
            vals[0] = moe_fdot2_single<BITS, CB, rate_traits<BITS>::unroll_t1>(
                te, xh + static_cast<size_t>(pick[0]) * k, n_tiles, tile_n, kb0, kb1, lane);
        } else if (m == 2U) {
            float v2[2] = {};
            moe_fdot2_multi<BITS, CB, 2U>(te, xh, k, n_tiles, tile_n, kb0, kb1, pick, 2U, lane, v2);
            vals[0] = v2[0];
            vals[1] = v2[1];
        } else {
            moe_fdot2_multi<BITS, CB, rf_groups::group_chunk>(te, xh, k, n_tiles, tile_n, kb0, kb1,
                                                              pick, m, lane, vals);
        }
    }
    if (lane < 16U) {
#pragma unroll
        for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
            red_row[r][lane] = vals[r];
        }
    }
}

template <unsigned W>
__device__ __forceinline__ void
moe_grouped_splitk_reduce(const float red[W][rf_groups::group_chunk][16],
                          const unsigned pick[rf_groups::group_chunk], unsigned m, uint32_t col,
                          uint32_t rows, unsigned lane, float *y)
{
    for (unsigned r = 0; r < m; r++) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < W; w++) {
            sum += red[w][r][lane];
        }
        y[static_cast<size_t>(pick[r]) * rows + col] = sum;
    }
}

template <int BITS, int CB, unsigned W>
__global__ __launch_bounds__(W *wave) void exl3_moe_grouped_splitk_kernel(exl3_moe_args a)
{
    const uint32_t g = blockIdx.y;
    if (g >= a.groups->count) {
        return;
    }
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = static_cast<uint32_t>(a.groups->expert[g]);
    const uint32_t n_tiles = a.n_pad >> 4;
    const uint32_t k_tiles = a.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;
    const uint16_t *te = a.trellis[proj] + static_cast<size_t>(expert) * a.trellis_stride_u16;

    __shared__ float red[W][rf_groups::group_chunk][16];

    uint64_t left = a.groups->members[g];
    while (left != 0U) {
        unsigned pick[rf_groups::group_chunk];
        const unsigned m = rf_groups::next_picks(left, pick);

        moe_grouped_splitk_compute<BITS, CB>(te, a.xh[proj], a.k, n_tiles, tile_n, kb0, kb1, pick,
                                             m, lane, red[wid]);
        __syncthreads();

        if (wid == 0 && lane < 16U) {
            moe_grouped_splitk_reduce<W>(red, pick, m, tile_n * 16U + lane, a.rows, lane,
                                         a.y[proj]);
        }
        __syncthreads();
    }
}

// 2d. Fused 128-col grouped speculative batch MoE kernel (bit-invariant, 1..4 picks/chunk)
template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_moe_grouped_kernel(exl3_moe_args a)
{
    const uint32_t g = blockIdx.y;
    if (g >= a.groups->count) {
        return;
    }
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = static_cast<uint32_t>(a.groups->expert[g]);
    const uint32_t tile_n = uni_u32(blk * 8U + wid);
    const uint32_t n_tiles = uni_u32(a.n_pad >> 4);
    const uint32_t k_tiles = uni_u32(a.k >> 4);
    const uint16_t *te = a.trellis[proj] + static_cast<size_t>(expert) * a.trellis_stride_u16;

    __shared__ float smem[rf_groups::group_chunk][128];

    uint64_t left = a.groups->members[g];
    while (left != 0U) {
        unsigned pick[rf_groups::group_chunk];
        const unsigned m = rf_groups::next_picks(left, pick);

        if (m == 1U) {
            const float val = moe_fdot2_single<BITS, CB, rate_traits<BITS>::unroll_t1>(
                te, a.xh[proj] + static_cast<size_t>(pick[0]) * a.k, n_tiles, tile_n, 0U, k_tiles,
                lane);
            if (lane < 16U) {
                smem[0][wid * 16U + lane] = val;
            }
        } else if (m == 2U) {
            float vals[2] = {};
            moe_fdot2_multi<BITS, CB, 2U>(te, a.xh[proj], a.k, n_tiles, tile_n, 0U, k_tiles, pick,
                                          2U, lane, vals);
            if (lane < 16U) {
                smem[0][wid * 16U + lane] = vals[0];
                smem[1][wid * 16U + lane] = vals[1];
            }
        } else {
            float vals[rf_groups::group_chunk] = {};
            moe_fdot2_multi<BITS, CB, rf_groups::group_chunk>(te, a.xh[proj], a.k, n_tiles, tile_n,
                                                              0U, k_tiles, pick, m, lane, vals);
            if (lane < 16U) {
#pragma unroll
                for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
                    smem[r][wid * 16U + lane] = vals[r];
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            const unsigned base_c = lane * 4U;
            float v0 = smem[wid][base_c + 0U];
            float v1 = smem[wid][base_c + 1U];
            float v2 = smem[wid][base_c + 2U];
            float v3 = smem[wid][base_c + 3U];
            had128_wave(v0, v1, v2, v3, lane);

            const uint32_t col = blk * 128U + base_c;
            const half4 sc =
                *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh[proj]) +
                                                 static_cast<size_t>(expert) * a.n_pad + col);
            v0 *= static_cast<float>(sc[0]);
            v1 *= static_cast<float>(sc[1]);
            v2 *= static_cast<float>(sc[2]);
            v3 *= static_cast<float>(sc[3]);

            float *dst = a.y[proj] + static_cast<size_t>(pick[wid]) * a.rows + col;
            store_col4(dst, col, a.rows, v0, v1, v2, v3);
        }
        __syncthreads();
    }
}

// --- 3. Prefill MoE WMMA GEMM over rf_moe_sorted tiles (up to 64 picks/WG after pack64) ------

constexpr unsigned moe_max_tile = 64U;
constexpr unsigned moe_max_mtiles = moe_max_tile / 16U; // 4

__global__ __launch_bounds__(1) void moe_pack64_kernel(rf_moe_sorted *sorted)
{
    const uint32_t n = sorted->n_tiles;
    uint32_t out = 0U;
    for (uint32_t i = 0U; i < n;) {
        const uint32_t exp = sorted->tile_expert[i];
        const uint32_t start = sorted->tile_start[i];
        uint32_t cnt = sorted->tile_count[i];
        i++;
        if (i < n && sorted->tile_expert[i] == exp && cnt + sorted->tile_count[i] <= moe_max_tile) {
            cnt += sorted->tile_count[i];
            i++;
        }
        sorted->tile_expert[out] = exp;
        sorted->tile_start[out] = start;
        sorted->tile_count[out] = cnt;
        out++;
    }
    sorted->n_tiles = out;
}

union moe_gemm_smem {
    __attribute__((aligned(16))) _Float16 a[moe_max_tile][72]; // 9.2 KB -> 6 WGs/CU
    float c[16][128];                                          // 8.2 KB
};

constexpr unsigned moe_gemm_bk_tiles = 4U;
constexpr unsigned moe_gemm_bk = moe_gemm_bk_tiles * 16U;
constexpr unsigned moe_gemm_a_vecs = (moe_max_tile * moe_gemm_bk / 4U) / exl3_threads; // 4

__device__ __forceinline__ void moe_gemm_load_a_reg(const _Float16 *xh_base,
                                                    const uint32_t picks[moe_max_tile], uint32_t k,
                                                    uint32_t kb, uint32_t count, unsigned tid,
                                                    half4 (&v)[moe_gemm_a_vecs])
{
#pragma unroll
    for (unsigned i = 0; i < moe_gemm_a_vecs; i++) {
        if (i * 16U < count) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            if (r < count) {
                const uint32_t p = picks[r];
                v[i] = *reinterpret_cast<const half4 *>(xh_base + static_cast<size_t>(p) * k +
                                                        static_cast<size_t>(kb) * moe_gemm_bk + c4);
            } else {
                v[i] = half4{};
            }
        }
    }
}

__device__ __forceinline__ void moe_gemm_store_a_lds(moe_gemm_smem &sm, uint32_t count,
                                                     unsigned tid,
                                                     const half4 (&v)[moe_gemm_a_vecs])
{
#pragma unroll
    for (unsigned i = 0; i < moe_gemm_a_vecs; i++) {
        if (i * 16U < count) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            *reinterpret_cast<half4 *>(&sm.a[r][c4]) = v[i];
        }
    }
}

__device__ __forceinline__ half16 moe_gemm_load_a_frag(const moe_gemm_smem &sm, unsigned mt,
                                                       unsigned l16, unsigned k_off)
{
    using half8 = _Float16 __attribute__((ext_vector_type(8)));
    const _Float16 *ap = &sm.a[mt * 16U + l16][k_off];
    const half8 a0 = *reinterpret_cast<const half8 *>(ap + 0U);
    const half8 a1 = *reinterpret_cast<const half8 *>(ap + 8U);
    return half16{a0[0], a0[1], a0[2], a0[3], a0[4], a0[5], a0[6], a0[7],
                  a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], a1[6], a1[7]};
}

template <int BITS, int CB>
__device__ __forceinline__ void
moe_gemm_kblock(const moe_gemm_smem &sm, exl3_g_char *b_c, uint32_t b_stride,
                const lane_plan<BITS> &lp, uint32_t (&off)[lane_plan<BITS>::raw_n], uint32_t count,
                unsigned lane, unsigned l16, float8 (&acc)[moe_max_mtiles])
{
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    constexpr unsigned unroll_k = rate_traits<BITS>::raw_count <= 2 ? 4U : 2U;

#pragma unroll
    for (unsigned g = 0; g < moe_gemm_bk_tiles; g += unroll_k) {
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
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                moe_gemm_load_a_frag(sm, 0U, l16, k_off), b_frag, acc[0]);
            if (count > 16U) {
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    moe_gemm_load_a_frag(sm, 1U, l16, k_off), b_frag, acc[1]);
            }
            if (count > 32U) {
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    moe_gemm_load_a_frag(sm, 2U, l16, k_off), b_frag, acc[2]);
            }
            if (count > 48U) {
                acc[3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    moe_gemm_load_a_frag(sm, 3U, l16, k_off), b_frag, acc[3]);
            }
        }
    }
}

__device__ __forceinline__ void moe_gemm_epilogue(moe_gemm_smem &sm,
                                                  const uint32_t picks[moe_max_tile],
                                                  const float8 (&acc)[moe_max_mtiles],
                                                  const uint16_t *svh, float *y, uint32_t expert,
                                                  uint32_t n_pad, uint32_t col_limit, uint32_t blk,
                                                  uint32_t count, unsigned wid, unsigned lane)
{
    const unsigned l16 = lane & 15U;
    const unsigned half_w = lane >> 4;
    const unsigned base_c = lane * 4U;
    const uint32_t out_col = blk * 128U + base_c;
    const half4 sc = *reinterpret_cast<const half4 *>(
        reinterpret_cast<const _Float16 *>(svh) + static_cast<size_t>(expert) * n_pad + out_col);

#pragma unroll
    for (unsigned mt = 0; mt < moe_max_mtiles; mt++) {
        const uint32_t slice_r0 = mt * 16U;
        if (slice_r0 >= count) {
            break;
        }
        __syncthreads();
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            sm.c[2U * v + half_w][wid * 16U + l16] = acc[mt][v];
        }
        __syncthreads();

#pragma unroll
        for (unsigned pass = 0; pass < 2U; pass++) {
            const unsigned r = wid + pass * 8U;
            const uint32_t idx = slice_r0 + r;
            if (idx < count) {
                float v0 = sm.c[r][base_c + 0U];
                float v1 = sm.c[r][base_c + 1U];
                float v2 = sm.c[r][base_c + 2U];
                float v3 = sm.c[r][base_c + 3U];
                had128_wave(v0, v1, v2, v3, lane);
                v0 *= static_cast<float>(sc[0]);
                v1 *= static_cast<float>(sc[1]);
                v2 *= static_cast<float>(sc[2]);
                v3 *= static_cast<float>(sc[3]);

                float *dst = y + static_cast<size_t>(picks[idx]) * col_limit + out_col;
                store_col4(dst, out_col, col_limit, v0, v1, v2, v3);
            }
        }
    }
}

template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_moe_gemm_kernel(exl3_moe_args a)
{
    const uint32_t ti = blockIdx.y;
    if (ti >= a.sorted->n_tiles) {
        return;
    }
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t blk = blockIdx.x;
    const uint32_t proj = blockIdx.z;
    const uint32_t expert = a.sorted->tile_expert[ti];
    const uint32_t start = a.sorted->tile_start[ti];
    const uint32_t count = a.sorted->tile_count[ti];
    const uint32_t tile_n = uni_u32(blk * 8U + wid);
    const uint32_t n_tiles = uni_u32(a.n_pad >> 4);
    const uint32_t k_blocks = uni_u32(a.k >> 6);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int raw_n = lane_plan<BITS>::raw_n;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[raw_n];
#pragma unroll
    for (int i = 0; i < raw_n; i++) {
        off[i] = lp.off[i];
    }

    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(a.trellis[proj] +
                                              static_cast<size_t>(expert) * a.trellis_stride_u16)) +
                       static_cast<size_t>(tile_n) * tile_bytes;
    const auto *xh_base = reinterpret_cast<const _Float16 *>(uni_ptr(a.xh[proj]));

    __shared__ moe_gemm_smem sm;
    __shared__ uint32_t picks[moe_max_tile];

    if (tid < moe_max_tile) {
        picks[tid] = tid < count ? a.sorted->pick[start + tid] : a.sorted->pick[start];
    }
    __syncthreads();

    float8 acc[moe_max_mtiles] = {};
    half4 a_pref[moe_gemm_a_vecs];
    moe_gemm_load_a_reg(xh_base, picks, a.k, 0U, count, tid, a_pref);

    for (uint32_t kb = 0; kb < k_blocks; kb++) {
        __syncthreads();
        moe_gemm_store_a_lds(sm, count, tid, a_pref);
        __syncthreads();
        if (kb + 1U < k_blocks) {
            moe_gemm_load_a_reg(xh_base, picks, a.k, kb + 1U, count, tid, a_pref);
        }
        moe_gemm_kblock<BITS, CB>(sm, b_c, b_stride, lp, off, count, lane, lane & 15U, acc);
        b_c += static_cast<size_t>(moe_gemm_bk_tiles) * b_stride;
    }

    moe_gemm_epilogue(sm, picks, acc, a.svh[proj], a.y[proj], expert, a.n_pad, a.rows, blk, count,
                      wid, lane);
}

// --- Dispatch helpers ------------------------------------------------------------------------

template <int BITS, int CB>
hipError_t launch_moe_matvec(const exl3_moe_args &a, uint32_t n_picks, bool *had_out_done,
                             hipStream_t stream)
{
    const bool use_splitk = a.rows == a.n_pad && a.n_blocks <= 12U && (a.k >> 4) >= 64U;
    if (a.groups != nullptr) {
        if (use_splitk && (had_out_done != nullptr || a.ids != nullptr)) {
            const dim3 grid(a.n_blocks * 8U, n_picks, a.n_proj);
            exl3_moe_grouped_splitk_kernel<BITS, CB, 4U><<<grid, 4U * wave, 0, stream>>>(a);
            const hipError_t err = hipGetLastError();
            if (err != hipSuccess) {
                return err;
            }
            if (had_out_done != nullptr) {
                *had_out_done = false;
                return hipSuccess;
            }
            const dim3 hgrid((a.n_blocks + exl3_waves - 1U) / exl3_waves, n_picks, a.n_proj);
            moe_had128_out_inplace_kernel<<<hgrid, exl3_threads, 0, stream>>>(a);
            return hipGetLastError();
        }
        if (had_out_done != nullptr) {
            *had_out_done = true;
        }
        const dim3 grid(a.n_blocks, n_picks, a.n_proj);
        exl3_moe_grouped_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (use_splitk) {
        const dim3 grid(a.n_blocks * 8U, n_picks, a.n_proj);
        exl3_moe_splitk_kernel<BITS, CB, 4U><<<grid, 4U * wave, 0, stream>>>(a);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
        if (had_out_done != nullptr) {
            *had_out_done = false;
            return hipSuccess;
        }
        const dim3 hgrid((a.n_blocks + exl3_waves - 1U) / exl3_waves, n_picks, a.n_proj);
        moe_had128_out_inplace_kernel<<<hgrid, exl3_threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (had_out_done != nullptr) {
        *had_out_done = true;
    }
    const dim3 grid(a.n_blocks, n_picks, a.n_proj);
    exl3_moe_fused_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
    return hipGetLastError();
}

template <int BITS, int CB>
hipError_t launch_moe_gemm(const exl3_moe_args &a, uint32_t max_tiles, hipStream_t stream)
{
    const dim3 grid(a.n_blocks, max_tiles, a.n_proj);
    exl3_moe_gemm_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
    return hipGetLastError();
}

template <int BITS, int CB, bool IS_GEMM>
hipError_t launch_moe_one(const exl3_moe_args &a, uint32_t count, bool *had_out_done,
                          hipStream_t stream)
{
    if constexpr (IS_GEMM) {
        return launch_moe_gemm<BITS, CB>(a, count, stream);
    } else {
        return launch_moe_matvec<BITS, CB>(a, count, had_out_done, stream);
    }
}

template <int CB, bool IS_GEMM>
hipError_t dispatch_moe_bits(int bits_code, const exl3_moe_args &a, uint32_t count,
                             bool *had_out_done, hipStream_t stream)
{
    switch (bits_code) {
    case 1:
        return launch_moe_one<1, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 2:
        return launch_moe_one<2, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 3:
        return launch_moe_one<3, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 4:
        return launch_moe_one<4, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 5:
        return launch_moe_one<5, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 6:
        return launch_moe_one<6, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 7:
        return launch_moe_one<7, CB, IS_GEMM>(a, count, had_out_done, stream);
    case 8:
        return launch_moe_one<8, CB, IS_GEMM>(a, count, had_out_done, stream);
    default:
        break;
    }
    if constexpr (CB == 2) {
        switch (bits_code) {
        case 17:
            return launch_moe_one<17, 2, IS_GEMM>(a, count, had_out_done, stream);
        case 18:
            return launch_moe_one<18, 2, IS_GEMM>(a, count, had_out_done, stream);
        case 19:
            return launch_moe_one<19, 2, IS_GEMM>(a, count, had_out_done, stream);
        default:
            break;
        }
    }
    return hipErrorInvalidValue;
}

template <bool IS_GEMM>
hipError_t dispatch_moe_cb(enum rf_exl3_cb cb, int bits_code, const exl3_moe_args &a,
                           uint32_t count, bool *had_out_done, hipStream_t stream)
{
    if (cb == RF_EXL3_3INST) {
        return dispatch_moe_bits<0, IS_GEMM>(bits_code, a, count, had_out_done, stream);
    }
    if (cb == RF_EXL3_MCG) {
        return dispatch_moe_bits<1, IS_GEMM>(bits_code, a, count, had_out_done, stream);
    }
    return dispatch_moe_bits<2, IS_GEMM>(bits_code, a, count, had_out_done, stream);
}

bool valid_moe_weights(const struct rf_exl3_moe_weights *w)
{
    return w != nullptr && w->trellis != nullptr && w->suh != nullptr && w->svh != nullptr &&
           w->n_experts > 0 && w->k > 0 && (w->k % 128U) == 0 && w->n_pad > 0 &&
           (w->n_pad % 128U) == 0 && w->rows > 0 && w->rows <= w->n_pad &&
           w->trellis_stride_u16 > 0 && rf_exl3_valid_rate(w->bits, w->half_bit, w->cb);
}

} // namespace

extern "C" {

hipError_t rf_exl3_moe_pack64(struct rf_moe_sorted *sorted, hipStream_t stream)
{
    if (sorted == nullptr) {
        return hipErrorInvalidValue;
    }
    moe_pack64_kernel<<<1, 1, 0, stream>>>(sorted);
    return hipGetLastError();
}

hipError_t rf_exl3_moe_had128_in_dual(const float *x_f32, const uint16_t *x_f16, size_t x_stride,
                                      const uint16_t *suh_a, const uint16_t *suh_b,
                                      const int32_t *ids, uint32_t k, uint32_t n_picks,
                                      uint32_t per_row, uint16_t *xh_a, uint16_t *xh_b,
                                      hipStream_t stream)
{
    if (((x_f32 == nullptr) == (x_f16 == nullptr)) || suh_a == nullptr || suh_b == nullptr ||
        ids == nullptr || xh_a == nullptr || xh_b == nullptr || k == 0 || (k % 128U) != 0 ||
        n_picks == 0 || per_row == 0) {
        return hipErrorInvalidValue;
    }
    const size_t stride = x_stride != 0 ? x_stride : k;
    if (stride < k || (stride % 4U) != 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(k / 128U, n_picks);
    moe_had128_in_dual_kernel<<<grid, wave, 0, stream>>>(x_f32, x_f16, stride, suh_a, suh_b, ids, k,
                                                         per_row, xh_a, xh_b);
    return hipGetLastError();
}

hipError_t rf_exl3_moe_swiglu_had128_in(const float *gate, const float *up,
                                        const uint16_t *gate_svh_all, const uint16_t *up_svh_all,
                                        float gate_cap, float up_cap, const uint16_t *down_suh_all,
                                        const int32_t *ids, uint32_t ff, uint32_t n_picks,
                                        uint16_t *xh_down, hipStream_t stream)
{
    if (gate == nullptr || up == nullptr || down_suh_all == nullptr || ids == nullptr ||
        xh_down == nullptr || ff == 0 || (ff % 128U) != 0 || n_picks == 0 || gate_cap < 0.0f ||
        up_cap < 0.0f) {
        return hipErrorInvalidValue;
    }
    const float inv_g = gate_cap > 0.0f ? 1.0f / gate_cap : 0.0f;
    const float inv_u = up_cap > 0.0f ? 1.0f / up_cap : 0.0f;
    const dim3 grid(ff / 128U, n_picks);
    moe_swiglu_had128_in_kernel<<<grid, wave, 0, stream>>>(gate, up, gate_svh_all, up_svh_all,
                                                           gate_cap, inv_g, up_cap, inv_u,
                                                           down_suh_all, ids, ff, xh_down);
    return hipGetLastError();
}

hipError_t rf_exl3_moe_matvec(const struct rf_exl3_moe_weights *w, const uint16_t *xh,
                              const int32_t *ids, const struct rf_moe_groups *groups,
                              uint32_t n_picks, float *y, hipStream_t stream)
{
    if (!valid_moe_weights(w) || xh == nullptr || y == nullptr || n_picks == 0 ||
        (groups == nullptr && ids == nullptr) ||
        (groups != nullptr && n_picks > RF_MOE_MAX_PICKS)) {
        return hipErrorInvalidValue;
    }
    const exl3_moe_args args = {
        .trellis = {w->trellis, nullptr},
        .svh = {w->svh, nullptr},
        .xh = {xh, nullptr},
        .y = {y, nullptr},
        .ids = ids,
        .groups = groups,
        .sorted = nullptr,
        .trellis_stride_u16 = w->trellis_stride_u16,
        .k = w->k,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .n_blocks = w->n_pad / 128U,
        .n_proj = 1U,
    };
    const int bits_code =
        w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    return dispatch_moe_cb<false>(w->cb, bits_code, args, n_picks, nullptr, stream);
}

hipError_t rf_exl3_moe_matvec_dual(const struct rf_exl3_moe_weights *w_a,
                                   const struct rf_exl3_moe_weights *w_b, const uint16_t *xh_a,
                                   const uint16_t *xh_b, const int32_t *ids,
                                   const struct rf_moe_groups *groups, uint32_t n_picks, float *y_a,
                                   float *y_b, bool *had_out_done, hipStream_t stream)
{
    if (!valid_moe_weights(w_a) || !valid_moe_weights(w_b) || xh_a == nullptr || xh_b == nullptr ||
        y_a == nullptr || y_b == nullptr || n_picks == 0 || w_a->k != w_b->k ||
        w_a->n_pad != w_b->n_pad || w_a->rows != w_b->rows || w_a->bits != w_b->bits ||
        w_a->half_bit != w_b->half_bit || w_a->cb != w_b->cb ||
        w_a->trellis_stride_u16 != w_b->trellis_stride_u16 ||
        (groups == nullptr && ids == nullptr) ||
        (groups != nullptr && n_picks > RF_MOE_MAX_PICKS)) {
        return hipErrorInvalidValue;
    }
    const exl3_moe_args args = {
        .trellis = {w_a->trellis, w_b->trellis},
        .svh = {w_a->svh, w_b->svh},
        .xh = {xh_a, xh_b},
        .y = {y_a, y_b},
        .ids = ids,
        .groups = groups,
        .sorted = nullptr,
        .trellis_stride_u16 = w_a->trellis_stride_u16,
        .k = w_a->k,
        .n_pad = w_a->n_pad,
        .rows = w_a->rows,
        .n_blocks = w_a->n_pad / 128U,
        .n_proj = 2U,
    };
    const int bits_code =
        w_a->half_bit ? (16 + static_cast<int>(w_a->bits)) : static_cast<int>(w_a->bits);
    return dispatch_moe_cb<false>(w_a->cb, bits_code, args, n_picks, had_out_done, stream);
}

hipError_t rf_exl3_moe_gemm(const struct rf_exl3_moe_weights *w, const uint16_t *xh,
                            const struct rf_moe_sorted *sorted, uint32_t max_tiles, float *y,
                            hipStream_t stream)
{
    if (!valid_moe_weights(w) || xh == nullptr || sorted == nullptr || y == nullptr ||
        max_tiles == 0 || max_tiles > RF_MOE_MAX_TILES) {
        return hipErrorInvalidValue;
    }
    const exl3_moe_args args = {
        .trellis = {w->trellis, nullptr},
        .svh = {w->svh, nullptr},
        .xh = {xh, nullptr},
        .y = {y, nullptr},
        .ids = nullptr,
        .groups = nullptr,
        .sorted = sorted,
        .trellis_stride_u16 = w->trellis_stride_u16,
        .k = w->k,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .n_blocks = w->n_pad / 128U,
        .n_proj = 1U,
    };
    const int bits_code =
        w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    return dispatch_moe_cb<true>(w->cb, bits_code, args, max_tiles, nullptr, stream);
}

hipError_t rf_exl3_moe_gemm_dual(const struct rf_exl3_moe_weights *w_a,
                                 const struct rf_exl3_moe_weights *w_b, const uint16_t *xh_a,
                                 const uint16_t *xh_b, const struct rf_moe_sorted *sorted,
                                 uint32_t max_tiles, float *y_a, float *y_b, hipStream_t stream)
{
    if (!valid_moe_weights(w_a) || !valid_moe_weights(w_b) || xh_a == nullptr || xh_b == nullptr ||
        sorted == nullptr || y_a == nullptr || y_b == nullptr || max_tiles == 0 ||
        max_tiles > RF_MOE_MAX_TILES || w_a->k != w_b->k || w_a->n_pad != w_b->n_pad ||
        w_a->rows != w_b->rows || w_a->bits != w_b->bits || w_a->half_bit != w_b->half_bit ||
        w_a->cb != w_b->cb || w_a->trellis_stride_u16 != w_b->trellis_stride_u16) {
        return hipErrorInvalidValue;
    }
    const exl3_moe_args args = {
        .trellis = {w_a->trellis, w_b->trellis},
        .svh = {w_a->svh, w_b->svh},
        .xh = {xh_a, xh_b},
        .y = {y_a, y_b},
        .ids = nullptr,
        .groups = nullptr,
        .sorted = sorted,
        .trellis_stride_u16 = w_a->trellis_stride_u16,
        .k = w_a->k,
        .n_pad = w_a->n_pad,
        .rows = w_a->rows,
        .n_blocks = w_a->n_pad / 128U,
        .n_proj = 2U,
    };
    const int bits_code =
        w_a->half_bit ? (16 + static_cast<int>(w_a->bits)) : static_cast<int>(w_a->bits);
    return dispatch_moe_cb<true>(w_a->cb, bits_code, args, max_tiles, nullptr, stream);
}

} // extern "C"

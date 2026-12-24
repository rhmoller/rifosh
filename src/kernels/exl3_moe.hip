// Grouped & sorted MoE EXL3 kernels for RDNA 3.5 / gfx1151 (rf_exl3_ops.h).
//
// Serves both Qwen4 35B-A3B (256 experts, top-8, hidden=2048, ff=512, standard SwiGLU) and
// Inkling 2 Mini (128 experts, top-8, hidden=2304, ff=1152, softcapped SITU) with zero scratch
// across all 11 bitrates and 3 codebooks:
// - rf_exl3_moe_had128_in: per-pick H_128(x[p / per_row] * suh[ids[p]]) / sqrt(128) -> FP16.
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

__global__ __launch_bounds__(wave) void moe_had128_in_kernel(
    const float *__restrict__ x_f32, const uint16_t *__restrict__ x_f16, size_t x_stride,
    const uint16_t *__restrict__ suh_all, const int32_t *__restrict__ ids, uint32_t k,
    uint32_t per_row, uint16_t *__restrict__ xh)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(ids[pick]);
    const uint32_t row = pick / per_row;
    const uint32_t col = blk * 128U + lane * 4U;

    const half4 sc = *reinterpret_cast<const half4 *>(
        reinterpret_cast<const _Float16 *>(suh_all) + static_cast<size_t>(expert) * k + col);
    float v0 = 0.0f;
    float v1 = 0.0f;
    float v2 = 0.0f;
    float v3 = 0.0f;
    if (x_f32 != nullptr) {
        const float4 xv =
            *reinterpret_cast<const float4 *>(x_f32 + static_cast<size_t>(row) * x_stride + col);
        v0 = xv.x * static_cast<float>(sc[0]);
        v1 = xv.y * static_cast<float>(sc[1]);
        v2 = xv.z * static_cast<float>(sc[2]);
        v3 = xv.w * static_cast<float>(sc[3]);
    } else {
        const half4 xv = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(x_f16) + static_cast<size_t>(row) * x_stride + col);
        v0 = static_cast<float>(xv[0] * sc[0]);
        v1 = static_cast<float>(xv[1] * sc[1]);
        v2 = static_cast<float>(xv[2] * sc[2]);
        v3 = static_cast<float>(xv[3] * sc[3]);
    }
    had128_wave(v0, v1, v2, v3, lane);
    const half4 out = {static_cast<_Float16>(v0), static_cast<_Float16>(v1),
                       static_cast<_Float16>(v2), static_cast<_Float16>(v3)};
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh) + static_cast<size_t>(pick) * k +
                               col) = out;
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
    const float *__restrict__ gate, const float *__restrict__ up, float gate_cap,
    float inv_gate_cap, float up_cap, float inv_up_cap, const uint16_t *__restrict__ down_suh_all,
    const int32_t *__restrict__ ids, uint32_t ff, uint16_t *__restrict__ xh_down)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(ids[pick]);
    const uint32_t col = blk * 128U + lane * 4U;
    const size_t off = static_cast<size_t>(pick) * ff + col;

    const float4 gv = *reinterpret_cast<const float4 *>(gate + off);
    const float4 uv = *reinterpret_cast<const float4 *>(up + off);
    const half4 sc = *reinterpret_cast<const half4 *>(
        reinterpret_cast<const _Float16 *>(down_suh_all) + static_cast<size_t>(expert) * ff + col);

    float v0 = apply_act(gv.x, uv.x, gate_cap, inv_gate_cap, up_cap, inv_up_cap) *
               static_cast<float>(sc[0]);
    float v1 = apply_act(gv.y, uv.y, gate_cap, inv_gate_cap, up_cap, inv_up_cap) *
               static_cast<float>(sc[1]);
    float v2 = apply_act(gv.z, uv.z, gate_cap, inv_gate_cap, up_cap, inv_up_cap) *
               static_cast<float>(sc[2]);
    float v3 = apply_act(gv.w, uv.w, gate_cap, inv_gate_cap, up_cap, inv_up_cap) *
               static_cast<float>(sc[3]);
    had128_wave(v0, v1, v2, v3, lane);
    const half4 out = {static_cast<_Float16>(v0), static_cast<_Float16>(v1),
                       static_cast<_Float16>(v2), static_cast<_Float16>(v3)};
    *reinterpret_cast<half4 *>(reinterpret_cast<_Float16 *>(xh_down) + off) = out;
}

__global__ __launch_bounds__(exl3_threads) void moe_had128_out_inplace_kernel(
    float *__restrict__ y, const uint16_t *__restrict__ svh_all, const int32_t *__restrict__ ids,
    uint32_t rows, uint32_t n_blocks)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x * exl3_waves + wid;
    if (blk >= n_blocks) {
        return;
    }
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(ids[pick]);
    const uint32_t col = blk * 128U + lane * 4U;
    float *p = y + static_cast<size_t>(pick) * rows + col;
    const float4 yv = *reinterpret_cast<const float4 *>(p);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    had128_wave(v0, v1, v2, v3, lane);
    const half4 sc = *reinterpret_cast<const half4 *>(
        reinterpret_cast<const _Float16 *>(svh_all) + static_cast<size_t>(expert) * rows + col);
    *reinterpret_cast<float4 *>(p) =
        float4{v0 * static_cast<float>(sc[0]), v1 * static_cast<float>(sc[1]),
               v2 * static_cast<float>(sc[2]), v3 * static_cast<float>(sc[3])};
}

// --- 2. MoE decode (split-K + fused 128-col) & grouped speculative batch kernels -------------

struct exl3_moe_args {
    const uint16_t *trellis;
    const uint16_t *svh;
    const uint16_t *xh;
    const int32_t *ids;
    const rf_moe_groups *groups;
    const rf_moe_sorted *sorted;
    float *y;
    size_t trellis_stride_u16;
    uint32_t k;
    uint32_t n_pad;
    uint32_t rows;
    uint32_t n_blocks;
};

template <int BITS, int CB, unsigned U>
__device__ __forceinline__ float moe_fdot2_single(const uint16_t *trellis_e, const uint16_t *xh_p,
                                                  uint32_t n_tiles, uint32_t tile_n, uint32_t kb0,
                                                  uint32_t kb1, unsigned lane)
{
    const uint32_t n_tiles_u = uni_u32(n_tiles);
    const uint32_t tile_n_u = uni_u32(tile_n);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int R = lane_plan<BITS>::R;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        off[i] = lp.off[i];
    }
    uint32_t a_off = (lane & 3U) * 4U;

    const uint32_t b_stride = n_tiles_u * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(trellis_e)) +
                       (static_cast<size_t>(kb0_u) * n_tiles_u + tile_n_u) * tile_bytes;
    exl3_g_char *a_c = to_global_char(uni_ptr(xh_p) + static_cast<size_t>(kb0_u) * 16U);

    float accA = 0.0f;
    float accB = 0.0f;
    uint32_t kt = kb0_u;
    if constexpr (U > 1U) {
        for (; kt + U <= kb1_u; kt += U) {
#pragma unroll
            for (int i = 0; i < R; i++) {
                opaque_u32(off[i]);
            }
            opaque_u32(a_off);
            uint32_t raw[U][R];
            uint32_t a01[U];
            uint32_t a89[U];
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
#pragma unroll
                for (int i = 0; i < R; i++) {
                    raw[u][i] = *reinterpret_cast<exl3_g_u32 *>(
                        b_c + static_cast<size_t>(u) * b_stride + off[i]);
                }
            }
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                a01[u] = *reinterpret_cast<exl3_g_u32 *>(a_c + u * 32U + a_off);
                a89[u] = *reinterpret_cast<exl3_g_u32 *>(a_c + u * 32U + 16U + a_off);
            }
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                half2 f0, f1, f2, f3;
                dq_tile_lane<BITS, CB>(raw[u], lp, f0, f1, f2, f3);
                accA = fdot2(__builtin_bit_cast(half2, a01[u]), f0, accA);
                accA = fdot2(__builtin_bit_cast(half2, a89[u]), f1, accA);
                accB = fdot2(__builtin_bit_cast(half2, a01[u]), f2, accB);
                accB = fdot2(__builtin_bit_cast(half2, a89[u]), f3, accB);
            }
            b_c += static_cast<size_t>(U) * b_stride;
            a_c += U * 32U;
        }
    }
    for (; kt < kb1_u; kt++) {
#pragma unroll
        for (int i = 0; i < R; i++) {
            opaque_u32(off[i]);
        }
        opaque_u32(a_off);
        uint32_t raw[R];
#pragma unroll
        for (int i = 0; i < R; i++) {
            raw[i] = *reinterpret_cast<exl3_g_u32 *>(b_c + off[i]);
        }
        const half2 h01 = __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_off));
        const half2 h89 =
            __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + 16U + a_off));
        half2 f0, f1, f2, f3;
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
        accA = fdot2(h01, f0, accA);
        accA = fdot2(h89, f1, accA);
        accB = fdot2(h01, f2, accB);
        accB = fdot2(h89, f3, accB);
        b_c += b_stride;
        a_c += 32U;
    }

    accA += __shfl_xor(accA, 1, 32);
    accA += __shfl_xor(accA, 2, 32);
    accB += __shfl_xor(accB, 1, 32);
    accB += __shfl_xor(accB, 2, 32);
    const int src = static_cast<int>((lane & 7U) * 4U);
    const float vA = __shfl(accA, src, 32);
    const float vB = __shfl(accB, src, 32);
    return (lane & 8U) != 0U ? vB : vA;
}

// 2a. Split-K decode MoE kernel (W = 4 waves per 16-col N-tile, grid = (n_tiles, n_picks))
template <int BITS, int CB, unsigned W>
__global__ __launch_bounds__(W * wave) void exl3_moe_splitk_kernel(exl3_moe_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(a.ids[pick]);
    const uint32_t k_tiles = a.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;

    float val = 0.0f;
    if (kb0 < kb1) {
        const uint16_t *te = a.trellis + static_cast<size_t>(expert) * a.trellis_stride_u16;
        const uint16_t *xp = a.xh + static_cast<size_t>(pick) * a.k;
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
        a.y[static_cast<size_t>(pick) * a.rows + tile_n * 16U + lane] = sum;
    }
}

// 2b. Fused 128-col decode MoE kernel (8 waves/WG, grid = (n_blocks, n_picks))
template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_moe_fused_kernel(exl3_moe_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x;
    const uint32_t pick = blockIdx.y;
    const uint32_t expert = static_cast<uint32_t>(a.ids[pick]);
    const uint32_t tile_n = blk * 8U + wid;
    const uint32_t k_tiles = a.k >> 4;

    const uint16_t *te = a.trellis + static_cast<size_t>(expert) * a.trellis_stride_u16;
    const uint16_t *xp = a.xh + static_cast<size_t>(pick) * a.k;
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
        const half4 sc = *reinterpret_cast<const half4 *>(
            reinterpret_cast<const _Float16 *>(a.svh) + static_cast<size_t>(expert) * a.n_pad + col);
        v0 *= static_cast<float>(sc[0]);
        v1 *= static_cast<float>(sc[1]);
        v2 *= static_cast<float>(sc[2]);
        v3 *= static_cast<float>(sc[3]);

        float *dst = a.y + static_cast<size_t>(pick) * a.rows + col;
        if (col + 4U <= a.rows) {
            *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
        } else {
            if (col + 0U < a.rows) {
                dst[0] = v0;
            }
            if (col + 1U < a.rows) {
                dst[1] = v1;
            }
            if (col + 2U < a.rows) {
                dst[2] = v2;
            }
            if (col + 3U < a.rows) {
                dst[3] = v3;
            }
        }
    }
}

// 2c. Grouped speculative batch MoE kernel (bit-invariant across batch sizes, 1..4 picks/chunk)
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
    const uint32_t expert = static_cast<uint32_t>(a.groups->expert[g]);
    const uint32_t tile_n = uni_u32(blk * 8U + wid);
    const uint32_t n_tiles = uni_u32(a.n_pad >> 4);
    const uint32_t k_tiles = uni_u32(a.k >> 4);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int R = lane_plan<BITS>::R;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        off[i] = lp.off[i];
    }
    uint32_t a_off = (lane & 3U) * 4U;

    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_base = to_global_char(uni_ptr(a.trellis + static_cast<size_t>(expert) *
                                                                  a.trellis_stride_u16)) +
                          static_cast<size_t>(tile_n) * tile_bytes;
    exl3_g_char *xh_base = to_global_char(uni_ptr(a.xh));
    const size_t xh_row_bytes = static_cast<size_t>(a.k) * 2U;

    __shared__ float smem[rf_groups::group_chunk][128];

    uint64_t left = a.groups->members[g];
    while (left != 0U) {
        unsigned pick[rf_groups::group_chunk];
        const unsigned m = rf_groups::next_picks(left, pick);

        if (m == 1U) {
            const uint16_t *te = a.trellis + static_cast<size_t>(expert) * a.trellis_stride_u16;
            const uint16_t *xp = a.xh + static_cast<size_t>(pick[0]) * a.k;
            const float val = moe_fdot2_single<BITS, CB, rate_traits<BITS>::unroll_t1>(
                te, xp, n_tiles, tile_n, 0U, k_tiles, lane);
            if (lane < 16U) {
                smem[0][wid * 16U + lane] = val;
            }
            __syncthreads();
        } else {
            exl3_g_char *a_ptr[rf_groups::group_chunk];
#pragma unroll
            for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
                const unsigned p = r < m ? pick[r] : pick[0];
                a_ptr[r] = xh_base + static_cast<size_t>(p) * xh_row_bytes;
            }

            float accA[rf_groups::group_chunk] = {};
            float accB[rf_groups::group_chunk] = {};
            exl3_g_char *b_c = b_base;

            for (uint32_t kt = 0; kt < k_tiles; kt++) {
#pragma unroll
                for (int i = 0; i < R; i++) {
                    opaque_u32(off[i]);
                }
                opaque_u32(a_off);
                uint32_t raw[R];
#pragma unroll
                for (int i = 0; i < R; i++) {
                    raw[i] = *reinterpret_cast<exl3_g_u32 *>(b_c + off[i]);
                }
                half2 h01[rf_groups::group_chunk];
                half2 h89[rf_groups::group_chunk];
#pragma unroll
                for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
                    h01[r] =
                        __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_ptr[r] + a_off));
                    h89[r] = __builtin_bit_cast(
                        half2, *reinterpret_cast<exl3_g_u32 *>(a_ptr[r] + 16U + a_off));
                    a_ptr[r] += 32U;
                }
                half2 f0, f1, f2, f3;
                dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
#pragma unroll
                for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
                    accA[r] = fdot2(h01[r], f0, accA[r]);
                    accA[r] = fdot2(h89[r], f1, accA[r]);
                    accB[r] = fdot2(h01[r], f2, accB[r]);
                    accB[r] = fdot2(h89[r], f3, accB[r]);
                }
                b_c += b_stride;
            }

            const int src = static_cast<int>((lane & 7U) * 4U);
#pragma unroll
            for (unsigned r = 0; r < rf_groups::group_chunk; r++) {
                accA[r] += __shfl_xor(accA[r], 1, 32);
                accA[r] += __shfl_xor(accA[r], 2, 32);
                accB[r] += __shfl_xor(accB[r], 1, 32);
                accB[r] += __shfl_xor(accB[r], 2, 32);
                const float vA = __shfl(accA[r], src, 32);
                const float vB = __shfl(accB[r], src, 32);
                if (lane < 16U) {
                    smem[r][wid * 16U + lane] = (lane & 8U) != 0U ? vB : vA;
                }
            }
            __syncthreads();
        }

        if (wid < m) {
            const unsigned base_c = lane * 4U;
            float v0 = smem[wid][base_c + 0U];
            float v1 = smem[wid][base_c + 1U];
            float v2 = smem[wid][base_c + 2U];
            float v3 = smem[wid][base_c + 3U];
            had128_wave(v0, v1, v2, v3, lane);

            const uint32_t col = blk * 128U + base_c;
            const half4 sc = *reinterpret_cast<const half4 *>(
                reinterpret_cast<const _Float16 *>(a.svh) + static_cast<size_t>(expert) * a.n_pad +
                col);
            v0 *= static_cast<float>(sc[0]);
            v1 *= static_cast<float>(sc[1]);
            v2 *= static_cast<float>(sc[2]);
            v3 *= static_cast<float>(sc[3]);

            float *dst = a.y + static_cast<size_t>(pick[wid]) * a.rows + col;
            if (col + 4U <= a.rows) {
                *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
            } else {
                if (col + 0U < a.rows) {
                    dst[0] = v0;
                }
                if (col + 1U < a.rows) {
                    dst[1] = v1;
                }
                if (col + 2U < a.rows) {
                    dst[2] = v2;
                }
                if (col + 3U < a.rows) {
                    dst[3] = v3;
                }
            }
        }
        __syncthreads();
    }
}

// --- 3. Prefill MoE WMMA GEMM over rf_moe_sorted tiles (up to RF_MOE_TILE = 32 picks/WG) -----

template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_moe_gemm_kernel(exl3_moe_args a)
{
    const uint32_t ti = blockIdx.y;
    if (ti >= a.sorted->n_tiles) {
        return;
    }
    constexpr unsigned mtiles = 2U;
    constexpr unsigned tm = mtiles * 16U; // 32 = RF_MOE_TILE
    static_assert(tm == RF_MOE_TILE);
    constexpr unsigned bk_tiles = 4U; // 64 K elements per barrier
    constexpr unsigned bk = bk_tiles * 16U;
    constexpr unsigned sh_a_stride = bk + 4U;
    constexpr unsigned a_vecs_per_thread = (tm * bk / 4U) / exl3_threads; // 2 half4s/thread
    constexpr unsigned U = 2U;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t blk = blockIdx.x;
    const uint32_t expert = a.sorted->tile_expert[ti];
    const uint32_t start = a.sorted->tile_start[ti];
    const uint32_t count = a.sorted->tile_count[ti];
    const uint32_t tile_n = uni_u32(blk * 8U + wid);
    const uint32_t n_tiles = uni_u32(a.n_pad >> 4);
    const uint32_t k_blocks = uni_u32(a.k >> 6);

    constexpr uint32_t tile_bytes = rate_traits<BITS>::tile_bytes;
    constexpr int R = lane_plan<BITS>::R;
    const lane_plan<BITS> lp = make_lane_plan<BITS>(lane);
    uint32_t off[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
        off[i] = lp.off[i];
    }
    const unsigned l16 = lane & 15U;

    const uint32_t b_stride = n_tiles * tile_bytes;
    exl3_g_char *b_c = to_global_char(uni_ptr(a.trellis + static_cast<size_t>(expert) *
                                                              a.trellis_stride_u16)) +
                       static_cast<size_t>(tile_n) * tile_bytes;
    const auto *xh_base = reinterpret_cast<const _Float16 *>(uni_ptr(a.xh));

    union Shared {
        _Float16 a[tm][sh_a_stride];
        float c[16][128];
    };
    __shared__ Shared sm;
    __shared__ uint32_t picks[tm];

    if (tid < tm) {
        picks[tid] = tid < count ? a.sorted->pick[start + tid] : a.sorted->pick[start];
    }
    __syncthreads();

    auto load_a_reg = [&](uint32_t kb, half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            const uint32_t p = picks[r];
            v[i] = *reinterpret_cast<const half4 *>(xh_base + static_cast<size_t>(p) * a.k +
                                                    static_cast<size_t>(kb) * bk + c4);
        }
    };
    auto store_a_lds = [&](const half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            *reinterpret_cast<half4 *>(&sm.a[r][c4]) = r < count ? v[i] : half4{};
        }
    };
    auto load_a_frag = [&](unsigned mt, unsigned k_off) {
        const _Float16 *ap = &sm.a[mt * 16U + l16][k_off];
        const half4 a0 = *reinterpret_cast<const half4 *>(ap + 0U);
        const half4 a1 = *reinterpret_cast<const half4 *>(ap + 4U);
        const half4 a2 = *reinterpret_cast<const half4 *>(ap + 8U);
        const half4 a3 = *reinterpret_cast<const half4 *>(ap + 12U);
        return half16{a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                      a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
    };

    float8 acc[mtiles] = {};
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
        for (unsigned g = 0; g < bk_tiles; g += U) {
#pragma unroll
            for (int i = 0; i < R; i++) {
                opaque_u32(off[i]);
            }
            uint32_t raw[U][R];
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
#pragma unroll
                for (int i = 0; i < R; i++) {
                    raw[u][i] = *reinterpret_cast<exl3_g_u32 *>(
                        b_c + static_cast<size_t>(g + u) * b_stride + off[i]);
                }
            }
#pragma unroll
            for (unsigned u = 0; u < U; u++) {
                half2 f0, f1, f2, f3;
                dq_tile_lane<BITS, CB>(raw[u], lp, f0, f1, f2, f3);
                const half16 b_frag = b_frag_from_dq(f0, f1, f2, f3, lane);

                const unsigned k_off = (g + u) * 16U;
                const half16 af0 = load_a_frag(0U, k_off);
                const half16 af1 = load_a_frag(1U, k_off);
                acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, b_frag, acc[0]);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, b_frag, acc[1]);
            }
        }
        b_c += static_cast<size_t>(bk_tiles) * b_stride;
    }

    const unsigned half_w = lane >> 4;
    const unsigned base_c = lane * 4U;
    const uint32_t col = blk * 128U + base_c;
    const half4 sc = *reinterpret_cast<const half4 *>(
        reinterpret_cast<const _Float16 *>(a.svh) + static_cast<size_t>(expert) * a.n_pad + col);

#pragma unroll
    for (unsigned mt = 0; mt < mtiles; mt++) {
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

                float *dst = a.y + static_cast<size_t>(picks[idx]) * a.rows + col;
                if (col + 4U <= a.rows) {
                    *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
                } else {
                    if (col + 0U < a.rows) {
                        dst[0] = v0;
                    }
                    if (col + 1U < a.rows) {
                        dst[1] = v1;
                    }
                    if (col + 2U < a.rows) {
                        dst[2] = v2;
                    }
                    if (col + 3U < a.rows) {
                        dst[3] = v3;
                    }
                }
            }
        }
    }
}

// --- Dispatch helpers ------------------------------------------------------------------------

template <int BITS, int CB>
hipError_t launch_moe_matvec(const exl3_moe_args &a, uint32_t n_picks, hipStream_t stream)
{
    if (a.groups != nullptr) {
        const dim3 grid(a.n_blocks, n_picks);
        exl3_moe_grouped_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    const bool use_splitk = a.rows == a.n_pad && a.n_blocks <= 12U && (a.k >> 4) >= 64U;
    if (use_splitk) {
        const dim3 grid(a.n_blocks * 8U, n_picks);
        exl3_moe_splitk_kernel<BITS, CB, 4U><<<grid, 4U * wave, 0, stream>>>(a);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
        const dim3 hgrid((a.n_blocks + exl3_waves - 1U) / exl3_waves, n_picks);
        moe_had128_out_inplace_kernel<<<hgrid, exl3_threads, 0, stream>>>(a.y, a.svh, a.ids, a.rows,
                                                                          a.n_blocks);
        return hipGetLastError();
    }
    const dim3 grid(a.n_blocks, n_picks);
    exl3_moe_fused_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
    return hipGetLastError();
}

template <int BITS, int CB>
hipError_t launch_moe_gemm(const exl3_moe_args &a, uint32_t max_tiles, hipStream_t stream)
{
    const dim3 grid(a.n_blocks, max_tiles);
    exl3_moe_gemm_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
    return hipGetLastError();
}

template <int BITS, int CB, bool IS_GEMM>
hipError_t launch_moe_one(const exl3_moe_args &a, uint32_t count, hipStream_t stream)
{
    if constexpr (IS_GEMM) {
        return launch_moe_gemm<BITS, CB>(a, count, stream);
    } else {
        return launch_moe_matvec<BITS, CB>(a, count, stream);
    }
}

template <int CB, bool IS_GEMM>
hipError_t dispatch_moe_bits(int bits_code, const exl3_moe_args &a, uint32_t count,
                             hipStream_t stream)
{
    switch (bits_code) {
    case 1:
        return launch_moe_one<1, CB, IS_GEMM>(a, count, stream);
    case 2:
        return launch_moe_one<2, CB, IS_GEMM>(a, count, stream);
    case 3:
        return launch_moe_one<3, CB, IS_GEMM>(a, count, stream);
    case 4:
        return launch_moe_one<4, CB, IS_GEMM>(a, count, stream);
    case 5:
        return launch_moe_one<5, CB, IS_GEMM>(a, count, stream);
    case 6:
        return launch_moe_one<6, CB, IS_GEMM>(a, count, stream);
    case 7:
        return launch_moe_one<7, CB, IS_GEMM>(a, count, stream);
    case 8:
        return launch_moe_one<8, CB, IS_GEMM>(a, count, stream);
    default:
        break;
    }
    if constexpr (CB == 2) {
        switch (bits_code) {
        case 17:
            return launch_moe_one<17, 2, IS_GEMM>(a, count, stream);
        case 18:
            return launch_moe_one<18, 2, IS_GEMM>(a, count, stream);
        case 19:
            return launch_moe_one<19, 2, IS_GEMM>(a, count, stream);
        default:
            break;
        }
    }
    return hipErrorInvalidValue;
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

hipError_t rf_exl3_moe_had128_in(const float *x_f32, const uint16_t *x_f16, size_t x_stride,
                                 const uint16_t *suh_all, const int32_t *ids, uint32_t k,
                                 uint32_t n_picks, uint32_t per_row, uint16_t *xh,
                                 hipStream_t stream)
{
    if (((x_f32 == nullptr) == (x_f16 == nullptr)) || suh_all == nullptr || ids == nullptr ||
        xh == nullptr || k == 0 || (k % 128U) != 0 || n_picks == 0 || per_row == 0) {
        return hipErrorInvalidValue;
    }
    const size_t stride = x_stride != 0 ? x_stride : k;
    if (stride < k || (stride % 4U) != 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(k / 128U, n_picks);
    moe_had128_in_kernel<<<grid, wave, 0, stream>>>(x_f32, x_f16, stride, suh_all, ids, k, per_row,
                                                    xh);
    return hipGetLastError();
}

hipError_t rf_exl3_moe_swiglu_had128_in(const float *gate, const float *up, float gate_cap,
                                        float up_cap, const uint16_t *down_suh_all,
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
    moe_swiglu_had128_in_kernel<<<grid, wave, 0, stream>>>(gate, up, gate_cap, inv_g, up_cap, inv_u,
                                                           down_suh_all, ids, ff, xh_down);
    return hipGetLastError();
}

hipError_t rf_exl3_moe_matvec(const struct rf_exl3_moe_weights *w, const uint16_t *xh,
                              const int32_t *ids, const struct rf_moe_groups *groups,
                              uint32_t n_picks, float *y, hipStream_t stream)
{
    if (!valid_moe_weights(w) || xh == nullptr || y == nullptr || n_picks == 0 ||
        (groups == nullptr && ids == nullptr) || (groups != nullptr && n_picks > RF_MOE_MAX_PICKS)) {
        return hipErrorInvalidValue;
    }
    const exl3_moe_args args = {
        .trellis = w->trellis,
        .svh = w->svh,
        .xh = xh,
        .ids = ids,
        .groups = groups,
        .sorted = nullptr,
        .y = y,
        .trellis_stride_u16 = w->trellis_stride_u16,
        .k = w->k,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .n_blocks = w->n_pad / 128U,
    };
    const int bits_code = w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    if (w->cb == RF_EXL3_3INST) {
        return dispatch_moe_bits<0, false>(bits_code, args, n_picks, stream);
    }
    if (w->cb == RF_EXL3_MCG) {
        return dispatch_moe_bits<1, false>(bits_code, args, n_picks, stream);
    }
    return dispatch_moe_bits<2, false>(bits_code, args, n_picks, stream);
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
        .trellis = w->trellis,
        .svh = w->svh,
        .xh = xh,
        .ids = nullptr,
        .groups = nullptr,
        .sorted = sorted,
        .y = y,
        .trellis_stride_u16 = w->trellis_stride_u16,
        .k = w->k,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .n_blocks = w->n_pad / 128U,
    };
    const int bits_code = w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    if (w->cb == RF_EXL3_3INST) {
        return dispatch_moe_bits<0, true>(bits_code, args, max_tiles, stream);
    }
    if (w->cb == RF_EXL3_MCG) {
        return dispatch_moe_bits<1, true>(bits_code, args, max_tiles, stream);
    }
    return dispatch_moe_bits<2, true>(bits_code, args, max_tiles, stream);
}

} // extern "C"

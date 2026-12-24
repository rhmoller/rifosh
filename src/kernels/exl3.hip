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

#include "prim/math.h"
#include "prim/reduce.h"
#include "rf_exl3.h"
#include "rf_exl3_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using half2 = _Float16 __attribute__((ext_vector_type(2)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::wave;

constexpr unsigned exl3_threads = 256;
constexpr unsigned exl3_waves = exl3_threads / wave; // 8 waves = 128 output cols
constexpr unsigned exl3_splitk_blk_cap = 128;        // split-K below 16384 cols (40 CUs)
constexpr float had128_rscale = 0.08838834764831845f; // 1 / sqrt(128)

using exl3_g_u32 = const __attribute__((address_space(1))) uint32_t;
using exl3_g_char = const __attribute__((address_space(1))) char;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
__device__ __forceinline__ exl3_g_char *to_global_char(const void *p)
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast,google-readability-casting): addrspace
    return (exl3_g_char *)p;
}
#pragma clang diagnostic pop

// --- Wave-uniform helpers & RDNA 3.5 codeword decoders ---------------------------------------

__device__ __forceinline__ uint32_t uni_u32(uint32_t x)
{
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(x)));
}

template <typename T> __device__ __forceinline__ T *uni_ptr(T *p)
{
    const auto v = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = uni_u32(static_cast<uint32_t>(v));
    const uint32_t hi = uni_u32(static_cast<uint32_t>(v >> 32));
    return reinterpret_cast<T *>((static_cast<uintptr_t>(hi) << 32) | lo);
}

__device__ __forceinline__ void opaque_u32(uint32_t &v)
{
    asm volatile("" : "+v"(v));
}

__device__ __forceinline__ uint32_t alignbit_r(uint32_t lo, uint32_t hi, uint32_t shift)
{
    return __builtin_amdgcn_alignbit(hi, lo, shift);
}

__device__ __forceinline__ uint32_t fshift64(uint32_t lo, uint32_t hi, uint32_t shift)
{
    const uint64_t merged = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(merged >> shift);
}

// Hash multiply P = x * C (+ D) mod 2^32 for the 16-bit x in low (HI=false) or high (HI=true)
// half of src, using two full-rate RDNA 3.5 instructions instead of quarter-rate v_mul_lo_u32.
template <uint32_t C, uint32_t D, bool HI>
__device__ __forceinline__ uint32_t hmul16(uint32_t src)
{
    constexpr uint32_t k_hi = C & 0xFFFF0000U;
    constexpr uint32_t c_lo = C & 0xFFFFU;
    uint32_t r = 0;
    uint32_t p = 0;
    if constexpr (D == 0U) {
        if constexpr (HI) {
            asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(src), "s"(k_hi));
        } else {
            asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(src), "s"(k_hi));
        }
    } else {
        constexpr uint32_t d = D;
        if constexpr (HI) {
            asm("v_pk_mad_u16 %0, %1, %2, %3" : "=v"(r) : "v"(src), "s"(k_hi), "s"(d));
        } else {
            asm("v_pk_mad_u16 %0, %1, %2, %3 op_sel_hi:[0,1,1]"
                : "=v"(r)
                : "v"(src), "s"(k_hi), "s"(d));
        }
    }
    if constexpr (HI) {
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]"
            : "=v"(p)
            : "v"(src), "s"(c_lo), "v"(r));
    } else {
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(src), "s"(c_lo), "v"(r));
    }
    return p;
}

template <int CB, bool HI> __device__ __forceinline__ uint32_t hash16(uint32_t src)
{
    if constexpr (CB == 0) {
        return hmul16<89226354U, 64248484U, HI>(src);
    }
    if constexpr (CB == 1) {
        return hmul16<0xCBAC1FEDU, 0U, HI>(src);
    }
    return hmul16<0x83DCD12DU, 0U, HI>(src);
}

template <int CB> __device__ __forceinline__ half2 decode_pair(uint32_t p0, uint32_t p1)
{
    if constexpr (CB == 2) {
        uint32_t s = __builtin_amdgcn_sad_u8(p0, 0U, 0x64006400U);
        s = __builtin_amdgcn_sad_hi_u8(p1, 0U, s);
        const half2 u = __builtin_bit_cast(half2, s);
        const _Float16 k_inv = __builtin_bit_cast(_Float16, static_cast<uint16_t>(0x1EEEU));
        const _Float16 k_bias = __builtin_bit_cast(_Float16, static_cast<uint16_t>(0xC931U));
        const half2 inv2{k_inv, k_inv};
        const half2 bias2{k_bias, k_bias};
        return u * inv2 + bias2;
    } else {
        p0 = (p0 & 0x8FFF8FFFU) ^ 0x3B603B60U;
        p1 = (p1 & 0x8FFF8FFFU) ^ 0x3B603B60U;
        const half2 h0 = __builtin_bit_cast(half2, p0);
        const half2 h1 = __builtin_bit_cast(half2, p1);
        return half2{h0.x + h0.y, h1.x + h1.y};
    }
}

template <int CB, bool HI0, bool HI1>
__device__ __forceinline__ half2 dq_pair(uint32_t src0, uint32_t src1)
{
    return decode_pair<CB>(hash16<CB, HI0>(src0), hash16<CB, HI1>(src1));
}

// --- Per-lane tile load plan & bit extraction (bits 1..8 and 17..19 = 1.5/2.5/3.5) -----------

template <int BITS> struct rate_traits {
    static constexpr bool is_half = BITS > 16;
    static constexpr int ka = is_half ? BITS - 16 : BITS;
    static constexpr uint32_t tile_bytes =
        is_half ? static_cast<uint32_t>(16 * (2 * ka + 1)) : static_cast<uint32_t>(32 * BITS);
    static constexpr int raw_count = is_half ? 4 : (BITS <= 4 ? 2 : 3);
    static constexpr unsigned unroll_t1 = is_half ? 4U : (BITS <= 3 ? 4U : (BITS <= 6 ? 2U : 1U));
};

template <int BITS> struct lane_plan {
    static constexpr int R = rate_traits<BITS>::raw_count;
    uint32_t off[R];
    uint32_t sh[R / 2];
};

template <int BITS> __device__ __forceinline__ lane_plan<BITS> make_lane_plan(uint32_t lane)
{
    lane_plan<BITS> p = {};
    const uint32_t t_offset = lane << 3;
    if constexpr (rate_traits<BITS>::is_half) {
        constexpr uint32_t ka = static_cast<uint32_t>(rate_traits<BITS>::ka);
        constexpr uint32_t bits2 = 2U * ka + 1U;
        constexpr uint32_t words = 4U * bits2;
        constexpr uint32_t gspan = 18U + 3U * ka;
        const uint32_t e7 = ((t_offset >> 1) + 4U) * bits2 + 128U * bits2;
        const uint32_t e3 = e7 - 2U * bits2;
        const uint32_t hi7 = (e7 - 1U) >> 5;
        const uint32_t lo7 = (e7 - gspan) >> 5;
        const uint32_t hi3 = (e3 - 1U) >> 5;
        const uint32_t lo3 = (e3 - gspan) >> 5;
        p.off[0] = (lo7 % words) * 4U;
        p.off[1] = (hi7 % words) * 4U;
        p.sh[0] = (hi7 + 1U) * 32U - e7;
        p.off[2] = (lo3 % words) * 4U;
        p.off[3] = (hi3 % words) * 4U;
        p.sh[1] = (hi3 + 1U) * 32U - e3;
    } else if constexpr (BITS == 1) {
        const uint32_t i1 = t_offset >> 5;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 7U) & 7U) * 4U;
        p.sh[0] = (~t_offset) & 24U;
    } else if constexpr (BITS == 2) {
        const uint32_t i1 = t_offset >> 4;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 15U) & 15U) * 4U;
        p.sh[0] = ((~t_offset) & 8U) << 1;
    } else if constexpr (BITS == 4) {
        const uint32_t i1 = t_offset >> 3;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 31U) & 31U) * 4U;
        p.sh[0] = 20U;
    } else if constexpr (BITS == 3) {
        const uint32_t b1 = (t_offset + 257U) * 3U;
        const uint32_t b0 = b1 - 16U;
        const uint32_t b2 = b1 + 21U;
        const uint32_t i0 = (b0 >> 5) % 24U;
        const uint32_t i2 = ((b2 - 1U) >> 5) % 24U;
        const uint32_t s2 = (((b2 - 1U) >> 5) + 1U) * 32U - b2;
        p.off[0] = i0 * 4U;
        p.off[1] = i2 * 4U;
        p.sh[0] = s2;
    } else {
        constexpr uint32_t words = 8U * static_cast<uint32_t>(BITS);
        const uint32_t b_hi = (t_offset + 264U) * static_cast<uint32_t>(BITS);
        const uint32_t i2 = (b_hi - 1U) >> 5;
        p.off[0] = ((i2 - 2U) % words) * 4U;
        p.off[1] = ((i2 - 1U) % words) * 4U;
        p.off[2] = (i2 % words) * 4U;
        p.sh[0] = ((i2 + 1U) << 5) - b_hi;
    }
    return p;
}

template <int BITS, int CB>
__device__ __forceinline__ void dq_tile_lane(const uint32_t *raw, const lane_plan<BITS> &lp,
                                             half2 &o0, half2 &o1, half2 &o2, half2 &o3)
{
    if constexpr (rate_traits<BITS>::is_half) {
        constexpr uint32_t ka = static_cast<uint32_t>(rate_traits<BITS>::ka);
        const uint32_t w7 = alignbit_r(raw[1], raw[0], lp.sh[0]);
        const uint32_t w6 = w7 >> (ka + 1U);
        const uint32_t w5 = w6 >> ka;
        const uint32_t w4 = w5 >> (ka + 1U);
        const uint32_t w3 = alignbit_r(raw[3], raw[2], lp.sh[1]);
        const uint32_t w2 = w3 >> (ka + 1U);
        const uint32_t w1 = w2 >> ka;
        const uint32_t w0 = w1 >> (ka + 1U);
        o0 = dq_pair<CB, false, false>(w0, w1);
        o1 = dq_pair<CB, false, false>(w2, w3);
        o2 = dq_pair<CB, false, false>(w4, w5);
        o3 = dq_pair<CB, false, false>(w6, w7);
    } else if constexpr (BITS == 1) {
        const uint32_t b = alignbit_r(raw[1], raw[0], lp.sh[0]);
        o0 = dq_pair<CB, false, false>(b >> 7, b >> 6);
        o1 = dq_pair<CB, false, false>(b >> 5, b >> 4);
        o2 = dq_pair<CB, false, false>(b >> 3, b >> 2);
        o3 = dq_pair<CB, false, false>(b >> 1, b);
    } else if constexpr (BITS == 2) {
        const uint32_t b = alignbit_r(raw[1], raw[0], lp.sh[0]);
        o0 = dq_pair<CB, false, false>(b >> 14, b >> 12);
        o1 = dq_pair<CB, false, false>(b >> 10, b >> 8);
        o2 = dq_pair<CB, false, false>(b >> 6, b >> 4);
        o3 = dq_pair<CB, false, false>(b >> 2, b);
    } else if constexpr (BITS == 4) {
        const uint32_t s = alignbit_r(raw[1], raw[0], 20U);
        o0 = dq_pair<CB, false, false>(s >> 8, s >> 4);
        o1 = dq_pair<CB, false, true>(s, raw[1]);
        o2 = dq_pair<CB, false, false>(raw[1] >> 12, raw[1] >> 8);
        o3 = dq_pair<CB, false, false>(raw[1] >> 4, raw[1]);
    } else if constexpr (BITS == 3) {
        const uint32_t w7 = fshift64(raw[1], raw[0], lp.sh[0]);
        const uint32_t w6 = w7 >> 3;
        const uint32_t w5 = w6 >> 3;
        const uint32_t w4 = w5 >> 3;
        const uint32_t w3 = fshift64(raw[1], raw[0], lp.sh[0] + 12U);
        const uint32_t w2 = w3 >> 3;
        const uint32_t w1 = w2 >> 3;
        const uint32_t w0 = w1 >> 3;
        o0 = dq_pair<CB, false, false>(w0, w1);
        o1 = dq_pair<CB, false, false>(w2, w3);
        o2 = dq_pair<CB, false, false>(w4, w5);
        o3 = dq_pair<CB, false, false>(w6, w7);
    } else if constexpr (BITS == 5) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh[0]);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh[0]);
        const uint32_t m0 = alignbit_r(lo, mid, 20U);
        o0 = dq_pair<CB, false, false>(m0 >> 15, m0 >> 10);
        o1 = dq_pair<CB, false, false>(m0 >> 5, m0);
        o2 = dq_pair<CB, false, false>(lo >> 15, lo >> 10);
        o3 = dq_pair<CB, false, false>(lo >> 5, lo);
    } else if constexpr (BITS == 6) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh[0]);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh[0]);
        const uint32_t m0 = alignbit_r(lo, mid, 18U);
        o0 = dq_pair<CB, false, false>(mid >> 10, mid >> 4);
        o1 = dq_pair<CB, false, false>(m0 >> 12, m0 >> 6);
        o2 = dq_pair<CB, false, false>(m0, lo >> 12);
        o3 = dq_pair<CB, false, false>(lo >> 6, lo);
    } else if constexpr (BITS == 7) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh[0]);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh[0]);
        const uint32_t hi = raw[0] >> lp.sh[0];
        const uint32_t m0 = alignbit_r(lo, mid, 21U);
        const uint32_t w0 = alignbit_r(mid, hi, 17U);
        o0 = dq_pair<CB, false, false>(w0, mid >> 10);
        o1 = dq_pair<CB, false, false>(m0 >> 14, m0 >> 7);
        o2 = dq_pair<CB, false, false>(m0, lo >> 14);
        o3 = dq_pair<CB, false, false>(lo >> 7, lo);
    } else {
        const uint32_t w0 = alignbit_r(raw[1], raw[0], 24U);
        const uint32_t w4 = alignbit_r(raw[2], raw[1], 24U);
        o0 = dq_pair<CB, false, true>(w0, raw[1]);
        o1 = dq_pair<CB, false, false>(raw[1] >> 8, raw[1]);
        o2 = dq_pair<CB, false, true>(w4, raw[2]);
        o3 = dq_pair<CB, false, false>(raw[2] >> 8, raw[2]);
    }
}

__device__ __forceinline__ float fdot2(half2 a, half2 b, float acc)
{
    return __builtin_amdgcn_fdot2(a, b, acc, false);
}

// --- In-wave 128-element Sylvester Hadamard butterfly (4 floats per lane, wave32) ------------

__device__ __forceinline__ void had128_wave(float &v0, float &v1, float &v2, float &v3,
                                            unsigned lane)
{
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
#pragma unroll
    for (unsigned i = 1U; i < 32U; i <<= 1) {
        const float sign = (lane & i) != 0U ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor(h0, static_cast<int>(i), 32));
        h1 = fmaf(h1, sign, __shfl_xor(h1, static_cast<int>(i), 32));
        h2 = fmaf(h2, sign, __shfl_xor(h2, static_cast<int>(i), 32));
        h3 = fmaf(h3, sign, __shfl_xor(h3, static_cast<int>(i), 32));
    }
    v0 = h0 * had128_rscale;
    v1 = h1 * had128_rscale;
    v2 = h2 * had128_rscale;
    v3 = h3 * had128_rscale;
}

// --- 1. Input Hadamard kernel & In-place Output Hadamard kernel ------------------------------

__global__ __launch_bounds__(wave) void had128_in_kernel(const float *__restrict__ x_f32,
                                                         const uint16_t *__restrict__ x_f16,
                                                         size_t x_stride,
                                                         const uint16_t *__restrict__ suh,
                                                         uint32_t k, uint16_t *__restrict__ xh)
{
    const unsigned lane = threadIdx.x;
    const uint32_t blk = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blk * 128U + lane * 4U;

    const half4 sc = *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(suh) + col);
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

__global__ __launch_bounds__(exl3_threads) void had128_out_inplace_kernel(
    float *__restrict__ y, size_t y_stride, const uint16_t *__restrict__ svh, uint32_t n_blocks)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t blk = blockIdx.x * exl3_waves + wid;
    if (blk >= n_blocks) {
        return;
    }
    const uint32_t tok = blockIdx.y;
    const uint32_t col = blk * 128U + lane * 4U;
    float *p = y + static_cast<size_t>(tok) * y_stride + col;
    const float4 yv = *reinterpret_cast<const float4 *>(p);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    had128_wave(v0, v1, v2, v3, lane);
    const half4 sc = *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(svh) + col);
    *reinterpret_cast<float4 *>(p) =
        float4{v0 * static_cast<float>(sc[0]), v1 * static_cast<float>(sc[1]),
               v2 * static_cast<float>(sc[2]), v3 * static_cast<float>(sc[3])};
}

// --- Shared linear arguments & inner fdot2 K-loop helper -------------------------------------

struct exl3_linear_args {
    const uint16_t *trellis;
    const uint16_t *svh;
    const uint16_t *xh;
    float *y;
    const uint32_t *block_ids;
    size_t y_stride;
    uint32_t k;
    uint32_t n_pad;
    uint32_t rows;
    uint32_t tokens;
    uint32_t n_blocks;
};

template <int BITS, int CB, unsigned M, unsigned U>
__device__ __forceinline__ void fdot2_k_range(const exl3_linear_args &a, uint32_t tile_n,
                                              uint32_t tok0, uint32_t valid_m, uint32_t kb0,
                                              uint32_t kb1, unsigned lane, float (&out_col)[M])
{
    const uint32_t n_tiles = uni_u32(a.n_pad >> 4);
    const uint32_t kb0_u = uni_u32(kb0);
    const uint32_t kb1_u = uni_u32(kb1);
    const uint32_t tile_n_u = uni_u32(tile_n);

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
    exl3_g_char *b_c = to_global_char(uni_ptr(a.trellis)) +
                       (static_cast<size_t>(kb0_u) * n_tiles + tile_n_u) * tile_bytes;
    exl3_g_char *a_c = to_global_char(uni_ptr(a.xh) + static_cast<size_t>(tok0) * a.k +
                                      static_cast<size_t>(kb0_u) * 16U);
    const uint32_t k_bytes = uni_u32(a.k * 2U);
    uint32_t a_row[M];
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        a_row[r] = (r < valid_m ? r : valid_m - 1U) * k_bytes;
    }

    float accA[M] = {};
    float accB[M] = {};

    uint32_t kt = kb0_u;
    if constexpr (M == 1U && U > 1U) {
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
                    raw[u][i] =
                        *reinterpret_cast<exl3_g_u32 *>(b_c + static_cast<size_t>(u) * b_stride + off[i]);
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
                const half2 h01 = __builtin_bit_cast(half2, a01[u]);
                const half2 h89 = __builtin_bit_cast(half2, a89[u]);
                accA[0] = fdot2(h01, f0, accA[0]);
                accA[0] = fdot2(h89, f1, accA[0]);
                accB[0] = fdot2(h01, f2, accB[0]);
                accB[0] = fdot2(h89, f3, accB[0]);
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
        half2 a01[M];
        half2 a89[M];
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            a01[r] = __builtin_bit_cast(half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_row[r] + a_off));
            a89[r] = __builtin_bit_cast(
                half2, *reinterpret_cast<exl3_g_u32 *>(a_c + a_row[r] + 16U + a_off));
        }
        half2 f0, f1, f2, f3;
        dq_tile_lane<BITS, CB>(raw, lp, f0, f1, f2, f3);
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            accA[r] = fdot2(a01[r], f0, accA[r]);
            accA[r] = fdot2(a89[r], f1, accA[r]);
            accB[r] = fdot2(a01[r], f2, accB[r]);
            accB[r] = fdot2(a89[r], f3, accB[r]);
        }
        b_c += b_stride;
        a_c += 32U;
    }

    const int src = static_cast<int>((lane & 7U) * 4U);
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        accA[r] += __shfl_xor(accA[r], 1, 32);
        accA[r] += __shfl_xor(accA[r], 2, 32);
        accB[r] += __shfl_xor(accB[r], 1, 32);
        accB[r] += __shfl_xor(accB[r], 2, 32);
        const float vA = __shfl(accA[r], src, 32);
        const float vB = __shfl(accB[r], src, 32);
        out_col[r] = (lane & 8U) != 0U ? vB : vA;
    }
}

// --- 2a. Split-K Decode fdot2 kernel (narrow/medium N, 1 WG per 16-col N-tile) ---------------

template <int BITS, int CB, unsigned M, unsigned W>
__global__ __launch_bounds__(W * wave) void exl3_matvec_splitk_kernel(exl3_linear_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t tile_n = blockIdx.x;
    const uint32_t tok0 = blockIdx.y * M;
    const uint32_t valid_m = a.tokens - tok0 < M ? a.tokens - tok0 : M;
    const uint32_t k_tiles = a.k >> 4;
    const uint32_t chunk = (k_tiles + W - 1U) / W;
    const uint32_t kb0 = wid * chunk;
    const uint32_t kb1 = kb0 + chunk < k_tiles ? kb0 + chunk : k_tiles;

    float col_val[M] = {};
    if (kb0 < kb1) {
        constexpr unsigned U = (M == 1U) ? rate_traits<BITS>::unroll_t1 : 1U;
        fdot2_k_range<BITS, CB, M, U>(a, tile_n, tok0, valid_m, kb0, kb1, lane, col_val);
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
                a.y[static_cast<size_t>(tok0 + r) * a.y_stride + col] = sum;
            }
        }
    }
}

// --- 2b. Fused 128-col Decode fdot2 kernel (wide N e.g. lm_head, or rows % 128 != 0) ---------

template <int BITS, int CB, unsigned M>
__global__ __launch_bounds__(exl3_threads) void exl3_matvec_fdot2_kernel(exl3_linear_args a)
{
    const unsigned lane = threadIdx.x & 31U;
    const unsigned wid = threadIdx.x >> 5;
    const uint32_t out_blk = blockIdx.x;
    const uint32_t tok0 = blockIdx.y * M;
    const uint32_t w_blk = a.block_ids != nullptr ? a.block_ids[out_blk] : out_blk;
    const uint32_t tile_n = w_blk * 8U + wid;
    const uint32_t k_tiles = a.k >> 4;
    const uint32_t valid_m = a.tokens - tok0 < M ? a.tokens - tok0 : M;

    float col_val[M] = {};
    constexpr unsigned U = (M == 1U) ? rate_traits<BITS>::unroll_t1 : 1U;
    fdot2_k_range<BITS, CB, M, U>(a, tile_n, tok0, valid_m, 0U, k_tiles, lane, col_val);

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
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh) + svh_col);
        v0 *= static_cast<float>(sc[0]);
        v1 *= static_cast<float>(sc[1]);
        v2 *= static_cast<float>(sc[2]);
        v3 *= static_cast<float>(sc[3]);

        const uint32_t out_col = out_blk * 128U + base_c;
        float *dst = a.y + static_cast<size_t>(tok0 + wid) * a.y_stride + out_col;
        const uint32_t col_limit = a.block_ids != nullptr ? a.n_blocks * 128U : a.rows;
        if (out_col + 4U <= col_limit) {
            *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
        } else {
            if (out_col + 0U < col_limit) {
                dst[0] = v0;
            }
            if (out_col + 1U < col_limit) {
                dst[1] = v1;
            }
            if (out_col + 2U < col_limit) {
                dst[2] = v2;
            }
            if (out_col + 3U < col_limit) {
                dst[3] = v3;
            }
        }
    }
}

__device__ __forceinline__ half16 b_frag_from_dq(half2 f0, half2 f1, half2 f2, half2 f3,
                                                 unsigned lane)
{
    const int q = static_cast<int>((lane & 7U) * 4U);
    const bool hi = (lane & 8U) != 0U;
    const uint32_t u0 = __builtin_bit_cast(uint32_t, f0);
    const uint32_t u1 = __builtin_bit_cast(uint32_t, f1);
    const uint32_t u2 = __builtin_bit_cast(uint32_t, f2);
    const uint32_t u3 = __builtin_bit_cast(uint32_t, f3);
    const uint32_t a0 = __shfl(u0, q + 0, 32);
    const uint32_t b0 = __shfl(u2, q + 0, 32);
    const uint32_t a1 = __shfl(u0, q + 1, 32);
    const uint32_t b1 = __shfl(u2, q + 1, 32);
    const uint32_t a2 = __shfl(u0, q + 2, 32);
    const uint32_t b2 = __shfl(u2, q + 2, 32);
    const uint32_t a3 = __shfl(u0, q + 3, 32);
    const uint32_t b3 = __shfl(u2, q + 3, 32);
    const uint32_t a4 = __shfl(u1, q + 0, 32);
    const uint32_t b4 = __shfl(u3, q + 0, 32);
    const uint32_t a5 = __shfl(u1, q + 1, 32);
    const uint32_t b5 = __shfl(u3, q + 1, 32);
    const uint32_t a6 = __shfl(u1, q + 2, 32);
    const uint32_t b6 = __shfl(u3, q + 2, 32);
    const uint32_t a7 = __shfl(u1, q + 3, 32);
    const uint32_t b7 = __shfl(u3, q + 3, 32);
    const half2 p0 = __builtin_bit_cast(half2, hi ? b0 : a0);
    const half2 p1 = __builtin_bit_cast(half2, hi ? b1 : a1);
    const half2 p2 = __builtin_bit_cast(half2, hi ? b2 : a2);
    const half2 p3 = __builtin_bit_cast(half2, hi ? b3 : a3);
    const half2 p4 = __builtin_bit_cast(half2, hi ? b4 : a4);
    const half2 p5 = __builtin_bit_cast(half2, hi ? b5 : a5);
    const half2 p6 = __builtin_bit_cast(half2, hi ? b6 : a6);
    const half2 p7 = __builtin_bit_cast(half2, hi ? b7 : a7);
    return half16{p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
}

// --- 3. Pipelined WMMA16 kernels (T = 1..16, bit-invariant) ----------------------------------
// Shared sm.a[16][BK+4] (BK = 64 = 4 k-tiles per barrier, register-prefetched across kb) gives
// 4x-8x A reuse with zero flat_load. B loads issue in U-tile bursts (U = 2 or 4) before decode,
// and B transposes purely in registers via ds_bpermute (zero sm.b LDS, zero wait_lds barriers).

template <int BITS, int CB, unsigned WAVES, bool FUSED_HAD>
__global__ __launch_bounds__(WAVES * wave) void exl3_wmma16_kernel(exl3_linear_args a)
{
    constexpr unsigned wg_threads = WAVES * wave;
    constexpr unsigned bk_tiles = 4U;
    constexpr unsigned bk = bk_tiles * 16U;
    constexpr unsigned sh_a_stride = bk + 4U;
    constexpr unsigned a_vecs_per_thread = (16U * bk / 4U) / wg_threads; // 4 (W=2), 2 (W=4), 1 (W=8)
    constexpr unsigned U = rate_traits<BITS>::raw_count <= 2 ? 4U : 2U;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t wg_n = blockIdx.x;
    const uint32_t w_blk = FUSED_HAD ? (a.block_ids != nullptr ? a.block_ids[wg_n] : wg_n) : 0U;
    const uint32_t tile_n = uni_u32(FUSED_HAD ? w_blk * 8U + wid : wg_n * WAVES + wid);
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
    exl3_g_char *b_c = to_global_char(uni_ptr(a.trellis)) + static_cast<size_t>(tile_n) * tile_bytes;
    const auto *xh_base = reinterpret_cast<const _Float16 *>(uni_ptr(a.xh));

    union Shared {
        _Float16 a[16][sh_a_stride];
        float c[16][WAVES * 16U];
    };
    __shared__ Shared sm;

    auto load_a_reg = [&](uint32_t kb, half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * wg_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            const uint32_t t_idx = r < a.tokens ? r : a.tokens - 1U;
            v[i] = *reinterpret_cast<const half4 *>(xh_base + static_cast<size_t>(t_idx) * a.k +
                                                    static_cast<size_t>(kb) * bk + c4);
        }
    };
    auto store_a_lds = [&](const half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * wg_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            *reinterpret_cast<half4 *>(&sm.a[r][c4]) = r < a.tokens ? v[i] : half4{};
        }
    };

    float8 acc = {};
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

                const _Float16 *ap = &sm.a[l16][(g + u) * 16U];
                const half4 a0 = *reinterpret_cast<const half4 *>(ap + 0U);
                const half4 a1 = *reinterpret_cast<const half4 *>(ap + 4U);
                const half4 a2 = *reinterpret_cast<const half4 *>(ap + 8U);
                const half4 a3 = *reinterpret_cast<const half4 *>(ap + 12U);
                const half16 a_frag = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3],
                                       a2[0], a2[1], a2[2], a2[3], a3[0], a3[1], a3[2], a3[3]};
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
            }
        }
        b_c += static_cast<size_t>(bk_tiles) * b_stride;
    }

    const unsigned half_w = lane >> 4;
    if constexpr (!FUSED_HAD) {
        const uint32_t col = tile_n * 16U + l16;
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            const uint32_t tok = 2U * v + half_w;
            if (tok < a.tokens) {
                a.y[static_cast<size_t>(tok) * a.y_stride + col] = acc[v];
            }
        }
        return;
    } else {
        __syncthreads();
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            sm.c[2U * v + half_w][wid * 16U + l16] = acc[v];
        }
        __syncthreads();

        const unsigned base_c = lane * 4U;
        const uint32_t svh_col = w_blk * 128U + base_c;
        const half4 sc =
            *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh) + svh_col);
        const uint32_t out_col = wg_n * 128U + base_c;
        const uint32_t col_limit = a.block_ids != nullptr ? a.n_blocks * 128U : a.rows;

#pragma unroll
        for (unsigned pass = 0; pass < 2U; pass++) {
            const uint32_t tok = wid + pass * 8U;
            if (tok < a.tokens) {
                float v0 = sm.c[tok][base_c + 0U];
                float v1 = sm.c[tok][base_c + 1U];
                float v2 = sm.c[tok][base_c + 2U];
                float v3 = sm.c[tok][base_c + 3U];
                had128_wave(v0, v1, v2, v3, lane);
                v0 *= static_cast<float>(sc[0]);
                v1 *= static_cast<float>(sc[1]);
                v2 *= static_cast<float>(sc[2]);
                v3 *= static_cast<float>(sc[3]);

                float *dst = a.y + static_cast<size_t>(tok) * a.y_stride + out_col;
                if (out_col + 4U <= col_limit) {
                    *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
                } else {
                    if (out_col + 0U < col_limit) {
                        dst[0] = v0;
                    }
                    if (out_col + 1U < col_limit) {
                        dst[1] = v1;
                    }
                    if (out_col + 2U < col_limit) {
                        dst[2] = v2;
                    }
                    if (out_col + 3U < col_limit) {
                        dst[3] = v3;
                    }
                }
            }
        }
    }
}

// --- 4. Prefill WMMA48 kernel (T > 16, BK = 64, M-fast grid, register B transpose) -----------

template <int BITS, int CB>
__global__ __launch_bounds__(exl3_threads) void exl3_wmma48_kernel(exl3_linear_args a)
{
    constexpr unsigned mtiles = 3U;
    constexpr unsigned tm = mtiles * 16U;     // 48 tokens/WG
    constexpr unsigned bk_tiles = 4U;         // 64 K elements per barrier
    constexpr unsigned bk = bk_tiles * 16U;
    constexpr unsigned sh_a_stride = bk + 4U; // 68 halves (bank-conflict-free)
    constexpr unsigned a_vecs_per_thread = (tm * bk / 4U) / exl3_threads; // 3 half4s/thread
    constexpr unsigned U = 2U;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31U;
    const unsigned wid = tid >> 5;
    const uint32_t tok0 = blockIdx.x * tm;
    const uint32_t out_blk = blockIdx.y;
    const uint32_t w_blk = a.block_ids != nullptr ? a.block_ids[out_blk] : out_blk;
    const uint32_t tile_n = uni_u32(w_blk * 8U + wid);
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
    exl3_g_char *b_c = to_global_char(uni_ptr(a.trellis)) + static_cast<size_t>(tile_n) * tile_bytes;
    const auto *xh_base = reinterpret_cast<const _Float16 *>(uni_ptr(a.xh));

    union Shared {
        _Float16 a[tm][sh_a_stride];
        float c[16][128];
    };
    __shared__ Shared sm;

    auto load_a_reg = [&](uint32_t kb, half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            const uint32_t t_idx = tok0 + r < a.tokens ? tok0 + r : a.tokens - 1U;
            v[i] = *reinterpret_cast<const half4 *>(xh_base + static_cast<size_t>(t_idx) * a.k +
                                                    static_cast<size_t>(kb) * bk + c4);
        }
    };
    auto store_a_lds = [&](const half4 (&v)[a_vecs_per_thread]) {
#pragma unroll
        for (unsigned i = 0; i < a_vecs_per_thread; i++) {
            const unsigned at = tid + i * exl3_threads;
            const unsigned r = at >> 4;
            const unsigned c4 = (at & 15U) * 4U;
            *reinterpret_cast<half4 *>(&sm.a[r][c4]) = tok0 + r < a.tokens ? v[i] : half4{};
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
                const half16 af2 = load_a_frag(2U, k_off);
                acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, b_frag, acc[1]);
                acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, b_frag, acc[2]);
            }
        }
        b_c += static_cast<size_t>(bk_tiles) * b_stride;
    }

    // Epilogue: process one 16-token slice at a time in sm.c[16][128], apply H_128 * svh, store.
    const unsigned half_w = lane >> 4;
    const unsigned base_c = lane * 4U;
    const uint32_t svh_col = w_blk * 128U + base_c;
    const half4 sc =
        *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.svh) + svh_col);
    const uint32_t out_col = out_blk * 128U + base_c;
    const uint32_t col_limit = a.block_ids != nullptr ? a.n_blocks * 128U : a.rows;

#pragma unroll
    for (unsigned mt = 0; mt < mtiles; mt++) {
        const uint32_t slice_t0 = tok0 + mt * 16U;
        if (slice_t0 >= a.tokens) {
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
            if (tok < a.tokens) {
                float v0 = sm.c[r][base_c + 0U];
                float v1 = sm.c[r][base_c + 1U];
                float v2 = sm.c[r][base_c + 2U];
                float v3 = sm.c[r][base_c + 3U];
                had128_wave(v0, v1, v2, v3, lane);
                v0 *= static_cast<float>(sc[0]);
                v1 *= static_cast<float>(sc[1]);
                v2 *= static_cast<float>(sc[2]);
                v3 *= static_cast<float>(sc[3]);

                float *dst = a.y + static_cast<size_t>(tok) * a.y_stride + out_col;
                if (out_col + 4U <= col_limit) {
                    *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
                } else {
                    if (out_col + 0U < col_limit) {
                        dst[0] = v0;
                    }
                    if (out_col + 1U < col_limit) {
                        dst[1] = v1;
                    }
                    if (out_col + 2U < col_limit) {
                        dst[2] = v2;
                    }
                    if (out_col + 3U < col_limit) {
                        dst[3] = v3;
                    }
                }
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

hipError_t launch_had128_out_inplace(const exl3_linear_args &a, hipStream_t stream)
{
    const dim3 grid((a.n_blocks + exl3_waves - 1U) / exl3_waves, a.tokens);
    had128_out_inplace_kernel<<<grid, exl3_threads, 0, stream>>>(a.y, a.y_stride, a.svh,
                                                                 a.n_blocks);
    return hipGetLastError();
}

template <int BITS, int CB, unsigned W>
hipError_t launch_matvec_splitk(const exl3_linear_args &a, hipStream_t stream)
{
    const dim3 grid(a.n_blocks * 8U, 1U);
    if (a.tokens == 1U) {
        exl3_matvec_splitk_kernel<BITS, CB, 1U, W><<<grid, W * wave, 0, stream>>>(a);
    } else if (a.tokens == 2U) {
        exl3_matvec_splitk_kernel<BITS, CB, 2U, W><<<grid, W * wave, 0, stream>>>(a);
    } else if (a.tokens == 3U) {
        exl3_matvec_splitk_kernel<BITS, CB, 3U, W><<<grid, W * wave, 0, stream>>>(a);
    } else {
        exl3_matvec_splitk_kernel<BITS, CB, 4U, W><<<grid, W * wave, 0, stream>>>(a);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? launch_had128_out_inplace(a, stream) : err;
}

template <int BITS, int CB>
hipError_t launch_exl3(const exl3_linear_args &a, bool batch_invariant, hipStream_t stream)
{
    const bool use_splitk =
        a.n_blocks < exl3_splitk_blk_cap && a.block_ids == nullptr && a.rows == a.n_pad;

    if (a.tokens > 16U) {
        const dim3 grid((a.tokens + 47U) / 48U, a.n_blocks);
        exl3_wmma48_kernel<BITS, CB><<<grid, exl3_threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (batch_invariant || a.tokens > 4U) {
        if (use_splitk) {
            const dim3 grid(a.n_blocks * 4U, 1U);
            exl3_wmma16_kernel<BITS, CB, 2U, false><<<grid, 2U * wave, 0, stream>>>(a);
            const hipError_t err = hipGetLastError();
            return err == hipSuccess ? launch_had128_out_inplace(a, stream) : err;
        }
        const dim3 grid(a.n_blocks, 1U);
        exl3_wmma16_kernel<BITS, CB, 8U, true><<<grid, exl3_threads, 0, stream>>>(a);
        return hipGetLastError();
    }
    if (use_splitk) {
        if (a.n_blocks < 32U) {
            return launch_matvec_splitk<BITS, CB, 8U>(a, stream);
        }
        return launch_matvec_splitk<BITS, CB, 4U>(a, stream);
    }
    const dim3 grid(a.n_blocks, 1U);
    if (a.tokens == 1U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 1U><<<grid, exl3_threads, 0, stream>>>(a);
    } else if (a.tokens == 2U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 2U><<<grid, exl3_threads, 0, stream>>>(a);
    } else if (a.tokens == 3U) {
        exl3_matvec_fdot2_kernel<BITS, CB, 3U><<<grid, exl3_threads, 0, stream>>>(a);
    } else {
        exl3_matvec_fdot2_kernel<BITS, CB, 4U><<<grid, exl3_threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

template <int CB>
hipError_t dispatch_bits(int bits_code, const exl3_linear_args &a, bool batch_invariant,
                         hipStream_t stream)
{
    switch (bits_code) {
    case 1:
        return launch_exl3<1, CB>(a, batch_invariant, stream);
    case 2:
        return launch_exl3<2, CB>(a, batch_invariant, stream);
    case 3:
        return launch_exl3<3, CB>(a, batch_invariant, stream);
    case 4:
        return launch_exl3<4, CB>(a, batch_invariant, stream);
    case 5:
        return launch_exl3<5, CB>(a, batch_invariant, stream);
    case 6:
        return launch_exl3<6, CB>(a, batch_invariant, stream);
    case 7:
        return launch_exl3<7, CB>(a, batch_invariant, stream);
    case 8:
        return launch_exl3<8, CB>(a, batch_invariant, stream);
    default:
        break;
    }
    if constexpr (CB == 2) {
        switch (bits_code) {
        case 17:
            return launch_exl3<17, 2>(a, batch_invariant, stream);
        case 18:
            return launch_exl3<18, 2>(a, batch_invariant, stream);
        case 19:
            return launch_exl3<19, 2>(a, batch_invariant, stream);
        default:
            break;
        }
    }
    return hipErrorInvalidValue;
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
    const exl3_linear_args args = {
        .trellis = w->trellis,
        .svh = w->svh,
        .xh = xh,
        .y = y,
        .block_ids = block_ids,
        .y_stride = stride,
        .k = w->k,
        .n_pad = w->n_pad,
        .rows = w->rows,
        .tokens = tokens,
        .n_blocks = nb,
    };
    const int bits_code = w->half_bit ? (16 + static_cast<int>(w->bits)) : static_cast<int>(w->bits);
    if (w->cb == RF_EXL3_3INST) {
        return dispatch_bits<0>(bits_code, args, batch_invariant, stream);
    }
    if (w->cb == RF_EXL3_MCG) {
        return dispatch_bits<1>(bits_code, args, batch_invariant, stream);
    }
    return dispatch_bits<2>(bits_code, args, batch_invariant, stream);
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

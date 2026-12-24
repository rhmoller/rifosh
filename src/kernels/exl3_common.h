#ifndef RF_KERNELS_EXL3_COMMON_H
#define RF_KERNELS_EXL3_COMMON_H

// Shared RDNA 3.5 EXL3 trellis-coded quantization device primitives for exl3.hip (dense) and
// exl3_moe.hip (MoE). All 11 bitrates (1..8 integer + 1.5/2.5/3.5 MUL1) and all 3 codebooks
// (3INST, MCG, MUL1).

#include "prim/math.h"
#include "prim/reduce.h"
#include "rf_exl3.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_exl3_dev
{

using half2 = _Float16 __attribute__((ext_vector_type(2)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::wave;

constexpr unsigned exl3_threads = 256;
constexpr unsigned exl3_waves = exl3_threads / wave;  // 8 waves = 128 output cols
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

__device__ __forceinline__ uint32_t uni_u32(uint32_t x)
{
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(x)));
}

template <typename T> __device__ __forceinline__ T *uni_ptr(T *p)
{
    const auto v = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = uni_u32(static_cast<uint32_t>(v));
    const uint32_t hi = uni_u32(static_cast<uint32_t>(v >> 32));
    // NOLINTNEXTLINE(performance-no-int-to-ptr): readfirstlane scalarizes uniform base pointer
    return reinterpret_cast<T *>((static_cast<uintptr_t>(hi) << 32) | lo);
}

// NOLINTNEXTLINE(misc-const-correctness): inline asm modifies v in place
__device__ __forceinline__ void opaque_u32(uint32_t &v)
{
    asm volatile("" : "+v"(v));
}

__device__ __forceinline__ uint32_t alignbit_r(uint32_t lo, uint32_t hi, uint32_t shift)
{
    return __builtin_amdgcn_alignbit(hi, lo, shift);
}

// Hash multiply P = x * C (+ D) mod 2^32 for the 16-bit x in low (HI=false) or high (HI=true)
// half of src, using two full-rate RDNA 3.5 instructions instead of quarter-rate v_mul_lo_u32.
template <uint32_t C, uint32_t D, bool HI> __device__ __forceinline__ uint32_t hmul16(uint32_t src)
{
    constexpr uint32_t k_hi = C & 0xFFFF0000U;
    constexpr uint32_t c_lo = C & 0xFFFFU;
    uint32_t r = 0; // NOLINT(misc-const-correctness): written by inline asm
    uint32_t p = 0; // NOLINT(misc-const-correctness): written by inline asm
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

constexpr int calc_raw_count(int bits)
{
    if (bits == 17) {
        return 2;
    }
    if (bits > 16) {
        return 3;
    }
    return bits <= 4 ? 2 : 3;
}

constexpr unsigned calc_unroll_t1(int /*bits*/)
{
    return 4U;
}

template <int BITS> struct rate_traits {
    static constexpr bool is_half = BITS > 16;
    static constexpr int ka = is_half ? BITS - 16 : BITS;
    static constexpr uint32_t tile_bytes =
        is_half ? static_cast<uint32_t>(16 * (2 * ka + 1)) : static_cast<uint32_t>(32 * BITS);
    static constexpr int raw_count = calc_raw_count(BITS);
    static constexpr unsigned unroll_t1 = calc_unroll_t1(BITS);
};

template <int BITS> struct lane_plan {
    static constexpr int raw_n = rate_traits<BITS>::raw_count;
    uint32_t off[raw_n];
    uint32_t sh;
};

template <int BITS> __device__ __forceinline__ lane_plan<BITS> make_lane_plan(uint32_t lane)
{
    lane_plan<BITS> p = {};
    const uint32_t t_offset = lane << 3;
    if constexpr (rate_traits<BITS>::is_half) {
        constexpr uint32_t ka = static_cast<uint32_t>(rate_traits<BITS>::ka);
        constexpr uint32_t bits2 = 2U * ka + 1U;
        constexpr uint32_t words = 4U * bits2;
        const uint32_t e7 = ((t_offset >> 1) + 4U) * bits2 + 128U * bits2;
        const uint32_t hi7 = (e7 - 1U) >> 5;
        if constexpr (BITS == 17) {
            p.off[0] = ((hi7 - 1U) % words) * 4U;
            p.off[1] = (hi7 % words) * 4U;
        } else {
            p.off[0] = ((hi7 - 2U) % words) * 4U;
            p.off[1] = ((hi7 - 1U) % words) * 4U;
            p.off[2] = (hi7 % words) * 4U;
        }
        p.sh = (hi7 + 1U) * 32U - e7;
    } else if constexpr (BITS == 1) {
        const uint32_t i1 = t_offset >> 5;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 7U) & 7U) * 4U;
        p.sh = (~t_offset) & 24U;
    } else if constexpr (BITS == 2) {
        const uint32_t i1 = t_offset >> 4;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 15U) & 15U) * 4U;
        p.sh = ((~t_offset) & 8U) << 1;
    } else if constexpr (BITS == 4) {
        const uint32_t i1 = t_offset >> 3;
        p.off[1] = i1 * 4U;
        p.off[0] = ((i1 + 31U) & 31U) * 4U;
        p.sh = 20U;
    } else if constexpr (BITS == 3) {
        const uint32_t b1 = (t_offset + 257U) * 3U;
        const uint32_t b0 = b1 - 16U;
        const uint32_t b2 = b1 + 21U;
        const uint32_t i0 = (b0 >> 5) % 24U;
        const uint32_t i2 = ((b2 - 1U) >> 5) % 24U;
        const uint32_t s2 = (((b2 - 1U) >> 5) + 1U) * 32U - b2;
        p.off[0] = i0 * 4U;
        p.off[1] = i2 * 4U;
        p.sh = s2;
    } else {
        constexpr uint32_t words = 8U * static_cast<uint32_t>(BITS);
        const uint32_t b_hi = (t_offset + 264U) * static_cast<uint32_t>(BITS);
        const uint32_t i2 = (b_hi - 1U) >> 5;
        p.off[0] = ((i2 - 2U) % words) * 4U;
        p.off[1] = ((i2 - 1U) % words) * 4U;
        p.off[2] = (i2 % words) * 4U;
        p.sh = ((i2 + 1U) << 5) - b_hi;
    }
    return p;
}

template <int BITS, int CB>
__device__ __forceinline__ void dq_tile_lane(const uint32_t *raw, const lane_plan<BITS> &lp,
                                             half2 &o0, half2 &o1, half2 &o2, half2 &o3)
{
    if constexpr (BITS == 17) {
        const uint32_t w7 = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t w6 = w7 >> 2U;
        const uint32_t w5 = w7 >> 3U;
        const uint32_t w4 = w7 >> 5U;
        const uint32_t w3 = alignbit_r(w7, raw[0] >> lp.sh, 6U);
        const uint32_t w2 = w3 >> 2U;
        const uint32_t w1 = w3 >> 3U;
        const uint32_t w0 = w3 >> 5U;
        o0 = dq_pair<CB, false, false>(w0, w1);
        o1 = dq_pair<CB, false, false>(w2, w3);
        o2 = dq_pair<CB, false, false>(w4, w5);
        o3 = dq_pair<CB, false, false>(w6, w7);
    } else if constexpr (rate_traits<BITS>::is_half) {
        constexpr uint32_t ka = static_cast<uint32_t>(rate_traits<BITS>::ka);
        constexpr uint32_t bits2 = 2U * ka + 1U;
        const uint32_t w7 = alignbit_r(raw[2], raw[1], lp.sh);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t w6 = w7 >> (ka + 1U);
        const uint32_t w5 = w7 >> bits2;
        const uint32_t w4 = w7 >> (bits2 + ka + 1U);
        const uint32_t w3 = alignbit_r(w7, mid, 2U * bits2);
        const uint32_t w2 = w3 >> (ka + 1U);
        const uint32_t w1 = w3 >> bits2;
        const uint32_t w0 = w3 >> (bits2 + ka + 1U);
        o0 = dq_pair<CB, false, false>(w0, w1);
        o1 = dq_pair<CB, false, false>(w2, w3);
        o2 = dq_pair<CB, false, false>(w4, w5);
        o3 = dq_pair<CB, false, false>(w6, w7);
    } else if constexpr (BITS == 1) {
        const uint32_t b = alignbit_r(raw[1], raw[0], lp.sh);
        o0 = dq_pair<CB, false, false>(b >> 7, b >> 6);
        o1 = dq_pair<CB, false, false>(b >> 5, b >> 4);
        o2 = dq_pair<CB, false, false>(b >> 3, b >> 2);
        o3 = dq_pair<CB, false, false>(b >> 1, b);
    } else if constexpr (BITS == 2) {
        const uint32_t b = alignbit_r(raw[1], raw[0], lp.sh);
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
        const uint32_t w7 = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t w6 = w7 >> 3;
        const uint32_t w5 = w7 >> 6;
        const uint32_t w4 = w7 >> 9;
        const uint32_t w3 = alignbit_r(w7, raw[0] >> lp.sh, 12U);
        const uint32_t w2 = w3 >> 3;
        const uint32_t w1 = w3 >> 6;
        const uint32_t w0 = w3 >> 9;
        o0 = dq_pair<CB, false, false>(w0, w1);
        o1 = dq_pair<CB, false, false>(w2, w3);
        o2 = dq_pair<CB, false, false>(w4, w5);
        o3 = dq_pair<CB, false, false>(w6, w7);
    } else if constexpr (BITS == 5) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t m0 = alignbit_r(lo, mid, 20U);
        o0 = dq_pair<CB, false, false>(m0 >> 15, m0 >> 10);
        o1 = dq_pair<CB, false, false>(m0 >> 5, m0);
        o2 = dq_pair<CB, false, false>(lo >> 15, lo >> 10);
        o3 = dq_pair<CB, false, false>(lo >> 5, lo);
    } else if constexpr (BITS == 6) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t m0 = alignbit_r(lo, mid, 18U);
        o0 = dq_pair<CB, false, false>(mid >> 10, mid >> 4);
        o1 = dq_pair<CB, false, false>(m0 >> 12, m0 >> 6);
        o2 = dq_pair<CB, false, false>(m0, lo >> 12);
        o3 = dq_pair<CB, false, false>(lo >> 6, lo);
    } else if constexpr (BITS == 7) {
        const uint32_t lo = alignbit_r(raw[2], raw[1], lp.sh);
        const uint32_t mid = alignbit_r(raw[1], raw[0], lp.sh);
        const uint32_t hi = raw[0] >> lp.sh;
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

__device__ __forceinline__ half16 b_frag_from_dq(half2 f0, half2 f1, half2 f2, half2 f3,
                                                 unsigned lane)
{
    const bool odd = (lane & 1U) != 0U;
    const int idx0 = static_cast<int>((lane & 7U) * 4U + ((lane >> 3) & 1U));
    const int idx2 = idx0 + 2;
    const uint32_t u0 = __builtin_bit_cast(uint32_t, f0);
    const uint32_t u1 = __builtin_bit_cast(uint32_t, f1);
    const uint32_t u2 = __builtin_bit_cast(uint32_t, f2);
    const uint32_t u3 = __builtin_bit_cast(uint32_t, f3);
    /* Pair each quad's cols (c, c+8) via unconditional 1-cycle VALU DPP quad_perm, cutting
     * ds_bpermute 16 -> 8. */
    const uint32_t u2_s = __shfl_xor(u2, 1, 32);
    const uint32_t u0_s = __shfl_xor(u0, 1, 32);
    const uint32_t u3_s = __shfl_xor(u3, 1, 32);
    const uint32_t u1_s = __shfl_xor(u1, 1, 32);
    const uint32_t m02 = odd ? u2_s : u0;
    const uint32_t m13 = odd ? u2 : u0_s;
    const uint32_t n02 = odd ? u3_s : u1;
    const uint32_t n13 = odd ? u3 : u1_s;
    const half2 p0 = __builtin_bit_cast(half2, __shfl(m02, idx0, 32));
    const half2 p1 = __builtin_bit_cast(half2, __shfl(m13, idx0, 32));
    const half2 p2 = __builtin_bit_cast(half2, __shfl(m02, idx2, 32));
    const half2 p3 = __builtin_bit_cast(half2, __shfl(m13, idx2, 32));
    const half2 p4 = __builtin_bit_cast(half2, __shfl(n02, idx0, 32));
    const half2 p5 = __builtin_bit_cast(half2, __shfl(n13, idx0, 32));
    const half2 p6 = __builtin_bit_cast(half2, __shfl(n02, idx2, 32));
    const half2 p7 = __builtin_bit_cast(half2, __shfl(n13, idx2, 32));
    return half16{p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y,
                  p4.x, p4.y, p5.x, p5.y, p6.x, p6.y, p7.x, p7.y};
}

__device__ __forceinline__ void store_col4(float *dst, uint32_t out_col, uint32_t col_limit,
                                           float v0, float v1, float v2, float v3)
{
    if (out_col + 4U <= col_limit) {
        *reinterpret_cast<float4 *>(dst) = float4{v0, v1, v2, v3};
        return;
    }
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

} // namespace rf_exl3_dev

#endif

#ifndef RF_KERNELS_PRIM_WMMA_BLOCKS_H
#define RF_KERNELS_PRIM_WMMA_BLOCKS_H

// What the kernels on the 16x16x16 f16 matrix instruction share (gemm.hip, and a model's own
// kernels of the kind): the workgroup's shape, the input's way through LDS (x_prefetch), a
// weight row's A fragments by format (q4_k_block, q6_k_block, bf16_block) and the B fragments.
// In an anonymous namespace, as when they were gemm.hip's (see prim/math.h): each kernel file
// gets its own copy of the same code.

#include "math.h"
#include "reduce.h"
#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::half_to_float;
using rf_device::wave;

constexpr unsigned waves = threads / wave;
constexpr unsigned tile_rows = 16 * waves; // a workgroup's rows (experts)
// 16 tokens each. 3 (25 KB of LDS for the inputs) beat 2, 4 and 6 at 2048 tokens: more reuse of
// each dequantized fragment against fewer workgroups a WGP (notes/2026-12-04-prefill.md).
constexpr unsigned token_tiles = 3;
constexpr unsigned tile_tokens = 16 * token_tiles;
constexpr unsigned block_weights = 256;
constexpr unsigned x_row = block_weights + 8; // halves; the padding spreads LDS banks

// Scale and min of sub-block j (0..7) from the 12 packed bytes (rf_quant.h).
[[maybe_unused]] __device__ void scale_min(unsigned j, const uint8_t *s, float &sc, float &m)
{
    const auto at = [&](unsigned i) { return static_cast<unsigned>(s[i]); };
    if (j < 4) {
        sc = static_cast<float>(at(j) & 63U);
        m = static_cast<float>(at(j + 4) & 63U);
    } else {
        sc = static_cast<float>((at(j + 4) & 15U) | ((at(j - 4) >> 6) << 4));
        m = static_cast<float>((at(j + 4) >> 4) | ((at(j) >> 6) << 4));
    }
}

// Tokens tok0.. of the input (x16), block b of k, a block ahead in registers (as
// pick_prefetch): load() issues the loads (a token past the batch reads the last one's row),
// store() puts them into LDS (zeros past the batch). Loads in between the barriers took the
// 2048-token prefill's dense kernel 200 ms, 175 without them; f32 a block ahead 191 (and
// pushed the Q6_K kernel into scratch).
class x_prefetch
{
  public:
    static constexpr unsigned per_thread = tile_tokens * block_weights / 4 / threads;
    static_assert(tile_tokens * block_weights / 4 % threads == 0);

    __device__ void load(const rf_q4_k_segment &s, uint32_t k, uint32_t tokens, uint32_t tok0,
                         uint32_t b)
    {
        const size_t stride = s.x_stride != 0 ? s.x_stride : k;
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = min(tok0 + at / (block_weights / 4), tokens - 1);
            const unsigned c = 4 * (at % (block_weights / 4));
            v[i] = *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.x16) +
                                                    t * stride +
                                                    static_cast<size_t>(b) * block_weights + c);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // the loads stay here (pick_prefetch)
    }

    __device__ void store(uint32_t tokens, uint32_t tok0, _Float16 (&xs)[tile_tokens][x_row]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (block_weights / 4);
            const unsigned c = 4 * (at % (block_weights / 4));
            *reinterpret_cast<half4 *>(&xs[t][c]) = tok0 + t < tokens ? v[i] : half4{};
        }
    }

  private:
    half4 v[per_thread];
};

// The A fragments of one 32-weight sub-block pair: 16 bytes of nibbles give 16 weights of
// sub-block 2g (low nibbles) and 16 of sub-block 2g + 1 (high).
using half2 = _Float16 __attribute__((ext_vector_type(2)));

// Bytes 0 and 1 (`pair` 0) or 2 and 3 (`pair` 1) of `bytes`, each below 256, as the halves
// 1024 + byte: 0x64 above each byte is 1024 and the byte is its low mantissa bits. One
// v_perm_b32 for two weights, instead of a conversion each.
[[maybe_unused]] __device__ half2 plus_1024(uint32_t bytes, unsigned pair)
{
    const uint32_t select = pair == 0 ? 0x04010400U : 0x04030402U;
    return __builtin_bit_cast(half2, __builtin_amdgcn_perm(0x64646464U, bytes, select));
}

// Two weights s n - m from their 1024 + n: the subtraction is exact, the multiply-add rounds
// once (v_pk_add_f16, v_pk_fma_f16).
[[maybe_unused]] __device__ half2 scaled(half2 biased, half2 s, half2 m)
{
    const half2 n = biased - half2{1024.0f16, 1024.0f16};
    return n * s - m;
}

[[maybe_unused]] __device__ half2 splat(float x)
{
    const auto h = static_cast<_Float16>(x);
    return half2{h, h};
}

// Half fragments. Each half-wave computes its own rows of D from its own copy of A and B
// (probed: garbage in lanes 16-31's A or B spoils only their outputs, and k permuted alike
// in both is fine). So lane half hh dequantizes only weights 8 hh .. 8 hh + 7 of a fragment
// and takes the other 8 from lane l ^ 16 (v_permlanex16): lanes 0-15 then hold k 0..15,
// lanes 16-31 k 8..15, 0..7, and b_joined reads their inputs in that order. Each weight
// is decoded once instead of twice.
using half8 = _Float16 __attribute__((ext_vector_type(8)));

[[maybe_unused]] __device__ unsigned lane_half()
{
    return threadIdx.x % wave / 16;
}

[[maybe_unused]] __device__ half16 join(half8 own)
{
    const auto o = __builtin_bit_cast(uint4, own);
    constexpr unsigned same_lo = 0x76543210U; // lane l ^ 16 for every lane
    constexpr unsigned same_hi = 0xFEDCBA98U;
    const uint4 t = {__builtin_amdgcn_permlanex16(o.x, o.x, same_lo, same_hi, false, false),
                     __builtin_amdgcn_permlanex16(o.y, o.y, same_lo, same_hi, false, false),
                     __builtin_amdgcn_permlanex16(o.z, o.z, same_lo, same_hi, false, false),
                     __builtin_amdgcn_permlanex16(o.w, o.w, same_lo, same_hi, false, false)};
    const auto other = __builtin_bit_cast(half8, t);
    return __builtin_shufflevector(own, other, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                                   15);
}

// lo: s0 (low nibble of byte i) - m0, hi: s1 (high nibble) - m1, i = 0..15.
[[maybe_unused]] __device__ void dequant16(uint4 q, float s0, float m0, float s1, float m1,
                                           half16 &lo, half16 &hi)
{
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    const half2 scale_lo = splat(s0);
    const half2 min_lo = splat(m0);
    const half2 scale_hi = splat(s1);
    const half2 min_hi = splat(m1);
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const uint32_t low = words[j] & 0x0F0F0F0FU;
        const uint32_t high = (words[j] >> 4) & 0x0F0F0F0FU;
#pragma unroll
        for (unsigned pair = 0; pair < 2; pair++) {
            const half2 l = scaled(plus_1024(low, pair), scale_lo, min_lo);
            const half2 h = scaled(plus_1024(high, pair), scale_hi, min_hi);
            lo[4 * j + 2 * pair] = l.x;
            lo[4 * j + 2 * pair + 1] = l.y;
            hi[4 * j + 2 * pair] = h.x;
            hi[4 * j + 2 * pair + 1] = h.y;
        }
    }
}

// lo: s0 (low nibble of byte i) - m0, hi: s1 (high nibble) - m1, i = 0..7.
[[maybe_unused]] __device__ void dequant8(uint2 q, float s0, float m0, float s1, float m1,
                                          half8 &lo, half8 &hi)
{
    const uint32_t words[2] = {q.x, q.y};
    const half2 scale_lo = splat(s0);
    const half2 min_lo = splat(m0);
    const half2 scale_hi = splat(s1);
    const half2 min_hi = splat(m1);
#pragma unroll
    for (unsigned j = 0; j < 2; j++) {
        const uint32_t low = words[j] & 0x0F0F0F0FU;
        const uint32_t high = (words[j] >> 4) & 0x0F0F0F0FU;
#pragma unroll
        for (unsigned pair = 0; pair < 2; pair++) {
            const half2 l = scaled(plus_1024(low, pair), scale_lo, min_lo);
            const half2 h = scaled(plus_1024(high, pair), scale_hi, min_hi);
            lo[4 * j + 2 * pair] = l.x;
            lo[4 * j + 2 * pair + 1] = l.y;
            hi[4 * j + 2 * pair] = h.x;
            hi[4 * j + 2 * pair + 1] = h.y;
        }
    }
}

// A row's Q4_K block, for A fragments: weights 64 g + 16 h .. + 15 (sub-block 2 g, low
// nibbles) and the 16 at + 32 (sub-block 2 g + 1, high nibbles) come from the same 16 bytes.
class q4_k_block
{
  public:
    __device__ explicit q4_k_block(const uint8_t *block) : p(block)
    {
        const uint4 header = *reinterpret_cast<const uint4 *>(block);
        d = half_to_float(header.x);
        dmin = half_to_float(header.x >> 16);
        const uint32_t packed[3] = {header.y, header.z, header.w};
#pragma unroll
        for (unsigned i = 0; i < 12; i++) {
            scales[i] = static_cast<uint8_t>(packed[i / 4] >> (8 * (i % 4)));
        }
    }

    __device__ void fragments(unsigned g, unsigned h, half16 &lo, half16 &hi) const
    {
        float sc0 = 0.0f;
        float m0 = 0.0f;
        float sc1 = 0.0f;
        float m1 = 0.0f;
        scale_min(2 * g, scales, sc0, m0);
        scale_min(2 * g + 1, scales, sc1, m1);
        const uint4 q = *reinterpret_cast<const uint4 *>(p + 16 + size_t{32 * g + 16 * h});
        dequant16(q, d * sc0, dmin * m0, d * sc1, dmin * m1, lo, hi);
    }

    // fragments, joined from halves (b_joined's order)
    __device__ void joined_fragments(unsigned g, unsigned h, half16 &lo, half16 &hi) const
    {
        float sc0 = 0.0f;
        float m0 = 0.0f;
        float sc1 = 0.0f;
        float m1 = 0.0f;
        scale_min(2 * g, scales, sc0, m0);
        scale_min(2 * g + 1, scales, sc1, m1);
        const uint2 q =
            *reinterpret_cast<const uint2 *>(p + 16 + size_t{32 * g + 16 * h + 8 * lane_half()});
        half8 own_lo;
        half8 own_hi;
        dequant8(q, d * sc0, dmin * m0, d * sc1, dmin * m1, own_lo, own_hi);
        lo = join(own_lo);
        hi = join(own_hi);
    }

    // f(a, b, k0) for its and other's 16 A fragments, holding weights k0 .. k0 + 15
    template <typename F> __device__ void each2(const q4_k_block &other, F f) const
    {
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
#pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                half16 lo;
                half16 hi;
                half16 lo2;
                half16 hi2;
                fragments(g, h, lo, hi);
                other.fragments(g, h, lo2, hi2);
                f(lo, lo2, 64 * g + 16 * h);
                f(hi, hi2, 64 * g + 16 * h + 32);
            }
        }
    }

    static constexpr unsigned bytes = 144;
    static constexpr bool ragged = false; // see bf16_block

  private:
    const uint8_t *p;
    float d;
    float dmin;
    uint8_t scales[12];
};

// A row's Q6_K block (rf_quant.h): ql[128], qh[64], scales[16] (int8), d. Weight 128 n + 32 s
// + l (n 0..1, s 0..3, l 0..31) is ql[64 n + 32 (s & 1) + l] >> 4 (s >> 1) & 15, with bits 4-5
// from qh[32 n + l] >> 2 s, minus 32, times d scales[8 n + 2 s + l / 16]. Blocks are 210 bytes,
// so only 2-byte aligned: read in halfwords.
class q6_k_block
{
  public:
    __device__ explicit q6_k_block(const uint8_t *block)
        : p(reinterpret_cast<const uint16_t *>(block)), d(half_to_float(p[104]))
    {
    }

    template <typename F> __device__ void each2(const q6_k_block &other, F f) const
    {
#pragma unroll
        for (unsigned j = 0; j < 16; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    static constexpr unsigned bytes = 210;
    static constexpr bool ragged = false;

    // weights 16 j .. 16 j + 15
    [[nodiscard]] __device__ half16 fragment(unsigned j) const
    {
        const unsigned n = j / 8;
        const unsigned s = (j % 8) / 2;
        const unsigned l0 = 16 * (j % 2);
        const unsigned ql = (64 * n + 32 * (s & 1) + l0) / 2; // halfwords
        const unsigned qh = (128 + 32 * n + l0) / 2;
        const auto scale_byte =
            static_cast<uint8_t>(p[(192 + 8 * n + 2 * s + l0 / 16) / 2] >> (8 * ((l0 / 16) % 2)));
        const half2 scale = splat(d * static_cast<float>(static_cast<int8_t>(scale_byte)));
        half16 a = {};
#pragma unroll
        for (unsigned w = 0; w < 4; w++) {
            const uint32_t low = static_cast<uint32_t>(p[ql + 2 * w]) |
                                 static_cast<uint32_t>(p[ql + 2 * w + 1]) << 16;
            const uint32_t high = static_cast<uint32_t>(p[qh + 2 * w]) |
                                  static_cast<uint32_t>(p[qh + 2 * w + 1]) << 16;
            const uint32_t q = ((low >> (4 * (s >> 1))) & 0x0F0F0F0FU) |
                               (((high >> (2 * s)) & 0x03030303U) << 4); // 6-bit q per byte
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                // (1024 + q) - 1056 = q - 32, exactly
                const half2 v = (plus_1024(q, pair) - half2{1056.0f16, 1056.0f16}) * scale;
                a[4 * w + 2 * pair] = v.x;
                a[4 * w + 2 * pair + 1] = v.y;
            }
        }
        return a;
    }

  private:
    const uint16_t *p;
    float d;
};

// 256 Q8_0 weights of a row: 8 blocks of 34 bytes, d then 32 signed bytes, 2-byte aligned. A
// lane decodes a whole fragment, 16 weights of one block, as q8_0_format (gemm.hip) does half:
// (1024 + q + 128) - 1152 = q exactly, times d rounded once to f16.
class q8_0_block
{
  public:
    __device__ explicit q8_0_block(const uint8_t *block)
        : p(reinterpret_cast<const uint16_t *>(block))
    {
    }

    template <typename F> __device__ void each2(const q8_0_block &other, F f) const
    {
#pragma unroll
        for (unsigned j = 0; j < 16; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    static constexpr unsigned bytes = 272;
    static constexpr bool ragged = false;

  private:
    // weights 16 j .. 16 j + 15: half j % 2 of block j / 2 (17 halfwords a block)
    [[nodiscard]] __device__ half16 fragment(unsigned j) const
    {
        const unsigned block = 17 * (j / 2);
        const unsigned q = block + 1 + 8 * (j % 2);
        const half2 d = splat(half_to_float(p[block]));
        half16 a = {};
#pragma unroll
        for (unsigned w = 0; w < 4; w++) {
            const uint32_t word = (static_cast<uint32_t>(p[q + 2 * w]) |
                                   static_cast<uint32_t>(p[q + 2 * w + 1]) << 16) ^
                                  0x80808080U;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 v = (plus_1024(word, pair) - half2{1152.0f16, 1152.0f16}) * d;
                a[4 * w + 2 * pair] = v.x;
                a[4 * w + 2 * pair + 1] = v.y;
            }
        }
        return a;
    }

    const uint16_t *p;
};

// 256 BF16 weights of a row (Qwen4's mixers), as f16: exact within f16's normal range (BF16
// keeps 8 bits of mantissa, f16 11), tiny weights rounded to f16's subnormals.
class bf16_block
{
  public:
    __device__ explicit bf16_block(const uint8_t *block) : p(reinterpret_cast<const uint4 *>(block))
    {
    }

    template <typename F> __device__ void each2(const bf16_block &other, F f) const
    {
#pragma unroll
        for (unsigned j = 0; j < 16; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    // First n_frags (<= 16) fragments of 16 weights each, for BF16 k in multiples of 16.
    template <typename F>
    __device__ void each2_n(const bf16_block &other, unsigned n_frags, F f) const
    {
        for (unsigned j = 0; j < n_frags; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    static constexpr unsigned bytes = 512;
    // Qwen4's mixers' down has 260 rows, 4 in its second tile: waves past the rows skip their
    // products. Not for the other formats, whose rows fill their tiles (and with the branch
    // the Q6_K kernel spilled 320 bytes to scratch).
    static constexpr bool ragged = true;

  private:
    // weights 16 j .. 16 j + 15
    [[nodiscard]] __device__ half16 fragment(unsigned j) const
    {
        const uint4 lo = p[size_t{2} * j];
        const uint4 hi = p[size_t{2} * j + 1];
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        half16 a = {};
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            a[2 * i] = static_cast<_Float16>(__builtin_bit_cast(float, words[i] << 16));
            a[2 * i + 1] = static_cast<_Float16>(__builtin_bit_cast(float, words[i] & 0xFFFF0000U));
        }
        return a;
    }

    const uint4 *p;
};

[[maybe_unused]] __device__ half16 b_fragment(const _Float16 *x)
{
    half16 b = {};
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        b[i] = x[i];
    }
    return b;
}

// inputs k 0..15 from x, for lanes 16-31 in the order k 8..15, 0..7 (join). The two halves
// read different LDS addresses: in the dense kernel, whose fragments each feed 3 products,
// that cost more than the halved dequantization saved (212 -> 253 ms a 2048-token prefill).
[[maybe_unused]] __device__ half16 b_joined(const _Float16 *x)
{
    const unsigned first = 8 * lane_half();
    half16 b = {};
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        b[i] = x[first + i];
        b[8 + i] = x[(8 - first) + i];
    }
    return b;
}

// Row groups of 16 a wave in the dense kernels: each input fragment feeds both groups'
// products (gemm_kernel has the measurements).
constexpr unsigned dense_groups = 2;

} // namespace

#endif

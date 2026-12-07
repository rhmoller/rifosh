// Matrix products for prefill batches (rf_kernels.h, rf_gemm_q4_k_segments): many tokens per
// weight read, on the 16x16x16 f16 matrix instructions of gfx1151 (WMMA, f32 sums).
//
// A wave computes 2 x 16 weight rows for 48 tokens: lane l % 16 dequantizes row l % 16 of a
// group straight into the A fragment (16 weights of k), lanes 16-31 the same again, as the
// instruction wants (the expert kernels instead decode half each and join). The
// workgroup's 48 tokens of x go through LDS as f16 a Q4_K block (256 of k) at a time; B
// fragment j holds token l % 16 of tile j. Results: lane l holds rows 2 v + l / 16
// (v = 0..7) of token l % 16.
//
// Weights and inputs are rounded to f16 on the way in, so the results differ from the
// matrix-vector kernels' (f32 throughout) by ~1e-3 relative: for prefill only, where batch
// invariance with decode is not needed.

#include "f32_rounded.h"
#include "rf_kernels.h"
#include "rf_qwen4_ops.h"
#include "router.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using float8 = float __attribute__((ext_vector_type(8)));

constexpr unsigned wave = 32;
constexpr unsigned threads = 256;
constexpr unsigned waves = threads / wave;
constexpr unsigned tile_rows = 16 * waves; // a workgroup's rows (experts)
// 16 tokens each. 3 (25 KB of LDS for the inputs) beat 2, 4 and 6 at 2048 tokens: more reuse of
// each dequantized fragment against fewer workgroups a WGP (notes/2026-12-04-prefill.md).
constexpr unsigned token_tiles = 3;
constexpr unsigned tile_tokens = 16 * token_tiles;
constexpr unsigned block_weights = 256;
constexpr unsigned x_row = block_weights + 8; // halves; the padding spreads LDS banks

struct segment_table {
    rf_q4_k_segment seg[RF_Q4_K_MAX_SEGMENTS];
    uint32_t first_tile[RF_Q4_K_MAX_SEGMENTS + 1]; // workgroup row tiles of the segments
    uint32_t count;
    uint32_t k;
    uint32_t tokens;
    uint32_t splits; // of k, for one segment: workgroup z sums its part into partial z
    float *partial;  // splits x tokens x rows
};

__device__ float half_to_float(uint32_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

// Scale and min of sub-block j (0..7) from the 12 packed bytes (rf_quant.h).
__device__ void scale_min(unsigned j, const uint8_t *s, float &sc, float &m)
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
__device__ half2 plus_1024(uint32_t bytes, unsigned pair)
{
    const uint32_t select = pair == 0 ? 0x04010400U : 0x04030402U;
    return __builtin_bit_cast(half2, __builtin_amdgcn_perm(0x64646464U, bytes, select));
}

// Two weights s n - m from their 1024 + n: the subtraction is exact, the multiply-add rounds
// once (v_pk_add_f16, v_pk_fma_f16).
__device__ half2 scaled(half2 biased, half2 s, half2 m)
{
    const half2 n = biased - half2{1024.0f16, 1024.0f16};
    return n * s - m;
}

__device__ half2 splat(float x)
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

__device__ unsigned lane_half()
{
    return threadIdx.x % wave / 16;
}

__device__ half16 join(half8 own)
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
__device__ void dequant16(uint4 q, float s0, float m0, float s1, float m1, half16 &lo, half16 &hi)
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
__device__ void dequant8(uint2 q, float s0, float m0, float s1, float m1, half8 &lo, half8 &hi)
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

__device__ half16 b_fragment(const _Float16 *x)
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
__device__ half16 b_joined(const _Float16 *x)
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

// Workgroup (row tile, token tile): 256 rows of one segment for 48 tokens, two groups of 16
// rows a wave, so that each input fragment feeds both groups' products: 211 -> 200 ms a
// 2048-token prefill, each output's sum as before. Whole fragments, not joined: with one group
// joining doubled the input reads from LDS (the halves no longer read the same addresses) and
// lost, 212 -> 253 ms; with two it gained (193 ms) but moved the model against batches of 8
// from KLD mean 0.00162 / max 0.00697 to 0.00269 / 0.0254 (top-1 100% -> 95%), for 0.5%.
constexpr unsigned dense_groups = 2;
constexpr unsigned dense_tile_rows = 16 * dense_groups * waves;

template <typename Block>
__global__ __launch_bounds__(threads) void gemm_kernel(segment_table table)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tokens][x_row];
    unsigned si = 0;
    while (si + 1 < table.count && blockIdx.x >= table.first_tile[si + 1]) {
        si++;
    }
    const rf_q4_k_segment &s = table.seg[si];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = (blockIdx.x - table.first_tile[si]) * dense_tile_rows +
                          threadIdx.x / wave * 16 * dense_groups;
    const unsigned row_a = min(row0 + lane % 16, s.rows - 1); // past the end: a copy
    const unsigned row_b = min(row0 + 16 + lane % 16, s.rows - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const uint32_t blocks = table.k / block_weights;
    const uint32_t b0 = blockIdx.z * (blocks / table.splits);
    const uint32_t b1 = blockIdx.z + 1 == table.splits ? blocks : b0 + blocks / table.splits;
    const uint8_t *w_a = s.weights + static_cast<size_t>(row_a) * blocks * Block::bytes;
    const uint8_t *w_b = s.weights + static_cast<size_t>(row_b) * blocks * Block::bytes;
    float8 acc[dense_groups][token_tiles] = {};
    x_prefetch next;
    next.load(s, table.k, table.tokens, tok0, b0);
    for (uint32_t b = b0; b < b1; b++) {
        __syncthreads(); // the last block's x is read
        next.store(table.tokens, tok0, xs);
        __syncthreads();
        next.load(s, table.k, table.tokens, tok0, min(b + 1, b1 - 1));
        if (Block::ragged && row0 >= s.rows) {
            continue; // a wave past the segment's rows only moves x
        }
        const Block block_a(w_a + static_cast<size_t>(b) * Block::bytes);
        const Block block_b(w_b + static_cast<size_t>(b) * Block::bytes);
        block_a.each2(block_b, [&](const half16 &a0, const half16 &a1, unsigned k0) {
#pragma unroll
            for (unsigned t = 0; t < token_tiles; t++) {
                const _Float16 *x = &xs[16 * t + lane % 16][k0];
                const half16 bf = b_fragment(x);
                acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
                acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
            }
        });
    }
    const bool split = table.splits > 1;
    float *y =
        split ? table.partial + static_cast<size_t>(blockIdx.z) * table.tokens * s.rows : s.y;
    const size_t y_stride = s.y_stride != 0 && !split ? s.y_stride : s.rows;
#pragma unroll
    for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
        for (unsigned t = 0; t < token_tiles; t++) {
            const uint32_t token = tok0 + 16 * t + lane % 16;
#pragma unroll
            for (unsigned v = 0; v < 8; v++) {
                const unsigned r = row0 + 16 * grp + 2 * v + lane / 16;
                if (token < table.tokens && r < s.rows) {
                    y[token * y_stride + r] = acc[grp][t][v];
                }
            }
        }
    }
}

// rf_qwen4_hc_up_gemm. Workgroup (column tile, token tile): 64 columns of the mix for 48
// tokens. A wave has 8 columns, 4 a group of 16 rows, row 2 v + p of a group being stream
// v % 4 of column 2 (v / 4) + p: a lane's 8 results a token (rows 2 v + lane / 16) are then
// the 4 streams' gates of 2 columns, and it mixes them without storing a gate. Each gate is
// gemm_kernel<bf16_block>'s sum for its row (stream * n + column) and each mixed value
// hc_pre_kernel's, with xn's values as hc_post_norm_kernel's norm_value computes them.
constexpr unsigned mix_streams = 4;
constexpr unsigned mix_group_cols = 16 / mix_streams;
constexpr unsigned mix_wave_cols = dense_groups * mix_group_cols;
constexpr unsigned mix_tile_cols = waves * mix_wave_cols;

__global__ __launch_bounds__(threads) void hc_up_gemm_kernel(rf_qwen4_hc_up_gemm_args a)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tokens][x_row];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row = lane % 16; // of a group: this lane's row of the A fragment
    const unsigned stream = row / 2 % mix_streams;
    const unsigned col0 = blockIdx.x * mix_tile_cols + threadIdx.x / wave * mix_wave_cols;
    const unsigned col = col0 + row / 8 * 2 + row % 2; // past n: a copy
    const size_t row_a = static_cast<size_t>(stream) * a.n + min(col, a.n - 1);
    const size_t row_b = static_cast<size_t>(stream) * a.n + min(col + mix_group_cols, a.n - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const auto *weights = reinterpret_cast<const uint8_t *>(a.weights);
    rf_q4_k_segment lo = {};
    lo.x16 = a.lo16;
    x_prefetch x;
    x.load(lo, block_weights, a.tokens, tok0, 0);
    x.store(a.tokens, tok0, xs);
    __syncthreads();
    float8 acc[dense_groups][token_tiles] = {};
    const bf16_block block_a(weights + row_a * bf16_block::bytes);
    const bf16_block block_b(weights + row_b * bf16_block::bytes);
    block_a.each2(block_b, [&](const half16 &a0, const half16 &a1, unsigned k0) {
#pragma unroll
        for (unsigned t = 0; t < token_tiles; t++) {
            const half16 bf = b_fragment(&xs[16 * t + lane % 16][k0]);
            acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
            acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
        }
    });
    const float inv_hc = 1.0f / static_cast<float>(mix_streams);
    // The gates of 16 tokens at a time go through LDS (x's, read by now), [token][stream]
    // [column], and thread i mixes 4 (token, column) of them, a wave 32 columns in a row.
    // Mixed in registers instead, the lanes' 144 loads spilled 708 bytes to scratch. The
    // loop stays a loop: unrolled, the later tiles' products were moved past the barriers,
    // their weights waiting in registers (264 bytes of scratch).
    static_assert(sizeof(float[16][mix_streams][mix_tile_cols]) <= sizeof xs);
    auto *gates = reinterpret_cast<float *>(&xs[0][0]);
#pragma clang loop unroll(disable)
    for (unsigned t = 0; t < token_tiles; t++) {
        float8 sums[dense_groups] = {acc[0][0], acc[1][0]}; // tile t's, chosen as values
#pragma unroll
        for (unsigned u = 1; u < token_tiles; u++) {
            if (t == u) {
                sums[0] = acc[0][u];
                sums[1] = acc[1][u];
            }
        }
        __syncthreads(); // x, or the tile before, is read
#pragma unroll
        for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
            for (unsigned v = 0; v < 8; v++) { // row 2 v + lane / 16 of the group
                const unsigned c = threadIdx.x / wave * mix_wave_cols + grp * mix_group_cols +
                                   v / mix_streams * 2 + lane / 16;
                gates[(lane % 16 * mix_streams + v % mix_streams) * mix_tile_cols + c] =
                    sums[grp][v];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < 16 * mix_tile_cols / threads; q++) {
            const unsigned at = threadIdx.x + q * threads;
            const unsigned tl = at / mix_tile_cols;
            const size_t token = tok0 + 16 * t + tl;
            const unsigned c = blockIdx.x * mix_tile_cols + at % mix_tile_cols;
            if (token >= a.tokens || c >= a.n) {
                continue;
            }
            float sum = 0.0f;
#pragma unroll
            for (unsigned s = 0; s < mix_streams; s++) {
                const size_t part = token * mix_streams + s;
                const float v = a.res[part * a.n + c];
                const float xn = v * a.scales[part] * a.norm[static_cast<size_t>(s) * a.n + c];
                const float gate =
                    gates[(tl * mix_streams + s) * mix_tile_cols + c % mix_tile_cols];
                sum += xn * rf_routing::sigmoid(gate);
            }
            a.mixed[token * a.n + c] = inv_hc * sum;
        }
    }
}

// y[t * y_stride + r] = the sum over z of partial[z][t][r], z in order: thread a value.
__global__ __launch_bounds__(threads) void sum_splits_kernel(const float *partial, uint32_t splits,
                                                             uint32_t rows, uint32_t tokens,
                                                             float *y, size_t y_stride)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    const size_t n = static_cast<size_t>(rows) * tokens;
    if (i >= n) {
        return;
    }
    float sum = partial[i];
    for (uint32_t z = 1; z < splits; z++) {
        sum += partial[z * n + i];
    }
    y[(i / rows) * y_stride + i % rows] = sum;
}

// --- experts ----------------------------------------------------------------------------------

constexpr unsigned sort_threads = 1024;
static_assert(RF_EXPERTS_SORT_MAX <= sort_threads);
constexpr unsigned moe_tiles = RF_MOE_TILE / 16; // token tiles of a workgroup

// Ids equal to e among groups q0 .. q1 - 1 of 8.
__device__ uint32_t sort_count(const uint4 *id, uint32_t q0, uint32_t q1, unsigned e)
{
    uint32_t c = 0;
    for (uint32_t q = q0; q < q1; q++) {
        const uint4 v = id[q];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            c += (words[i] & 0xFFFFU) == e ? 1U : 0U;
            c += words[i] >> 16 == e ? 1U : 0U;
        }
    }
    return c;
}

// Each thread's count into its first position (expert by expert, segment by segment), and the
// tiles: one thread.
__device__ void sort_lay_out(uint32_t *count, unsigned segs, uint32_t n_experts,
                             rf_moe_sorted *sorted)
{
    uint32_t at = 0;
    uint32_t tiles = 0;
    for (unsigned x = 0; x < n_experts; x++) {
        const uint32_t first_pick = at;
        for (unsigned g = 0; g < segs; g++) {
            const uint32_t n = count[x * segs + g];
            count[x * segs + g] = at;
            at += n;
        }
        for (uint32_t first = first_pick; first < at; first += RF_MOE_TILE) {
            sorted->tile_expert[tiles] = x;
            sorted->tile_start[tiles] = first;
            sorted->tile_count[tiles] = min(uint32_t{RF_MOE_TILE}, at - first);
            tiles++;
        }
    }
    sorted->n_tiles = tiles;
}

// One workgroup: expert e's picks are counted and then listed by `segs` threads, each over its
// own contiguous run of the picks, so that the result is in pick order whatever the timing.
// Thread 0 lays out the offsets and the tiles in between. One thread an expert over all the
// picks took 0.72 ms at 16384 picks (LDS latency, an id a read).
__global__ __launch_bounds__(sort_threads) void moe_sort_kernel(const int32_t *ids,
                                                                uint32_t n_picks,
                                                                uint32_t n_experts,
                                                                rf_moe_sorted *sorted)
{
    // 16 bits an id (experts below RF_EXPERTS_SORT_MAX; others, and the padding to a whole
    // number of 8, become one that matches none), read 8 at a time
    __shared__ uint4 id[RF_MOE_SORT_MAX_PICKS / 8];
    __shared__ uint32_t count[sort_threads]; // then each thread's first position
    auto *id16 = reinterpret_cast<uint16_t *>(id);
    const uint32_t padded = (n_picks + 7) / 8 * 8;
    for (uint32_t p = threadIdx.x; p < padded; p += sort_threads) {
        const int32_t e = p < n_picks ? ids[p] : -1;
        id16[p] = static_cast<uint16_t>(e >= 0 && e < RF_EXPERTS_SORT_MAX ? e : 0xFFFF);
    }
    __syncthreads();
    const unsigned segs = sort_threads / n_experts; // threads an expert, at least 1
    const unsigned e = threadIdx.x / segs;
    const unsigned seg = threadIdx.x % segs;
    const uint32_t groups = padded / 8;
    const uint32_t per_seg = (groups + segs - 1) / segs;
    const uint32_t q0 = min(groups, seg * per_seg);
    const uint32_t q1 = e < n_experts ? min(groups, q0 + per_seg) : q0;
    count[threadIdx.x] = sort_count(id, q0, q1, e);
    __syncthreads();
    if (threadIdx.x == 0) {
        sort_lay_out(count, segs, n_experts, sorted);
    }
    __syncthreads();
    uint32_t at = count[threadIdx.x];
    for (uint32_t q = q0; q < q1; q++) {
        const uint4 v = id[q];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            if ((words[i / 2] >> (16 * (i % 2)) & 0xFFFFU) == e) {
                sorted->pick[at++] = 8 * q + i;
            }
        }
    }
}

// SITU constants; the reciprocals rounded to float on the host, as ggml_scale's are.
struct situ_params {
    float beta;
    float inv_beta;
    float linear_beta;
    float inv_linear_beta;
};

// rf_situ (rf_moe.h), in the same float operations and order as moe_q4_k.hip's.
__device__ float situ(float gate, float up, situ_params p)
{
    const float act = tanhf(gate * p.inv_beta) * p.beta * (1.0f / (1.0f + expf(-gate)));
    const float u = p.linear_beta > 0.0f ? tanhf(up * p.inv_linear_beta) * p.linear_beta : up;
    return act * u;
}

// A tile's picks' inputs (f16), `width` k values at a time, a block ahead in registers:
// load() issues the loads of the k values from k0 on, store() puts them into LDS (row t: pick
// t of the tile, zeros past its count). A pick's input is row pick / per_row of x. A pick past
// the count is pick 0's row (tile_picks), so the loads need no branch; a load that only some
// lanes made waited for each on its own. Issued after the barrier that follows store(), so
// that the barrier's wait for the loads (workgroup scope in WGP mode) does not take them in:
// they complete under the block's products. The gate+up kernel took 372 ms a 2048-token
// prefill with f32 loads in between its barriers, 308 with no loads at all; 358 with f32
// loads a block ahead, 333 with f16 (and Q5_0 / Q8_0 down 132 / 113 -> 123 / 98).

template <unsigned width> class pick_prefetch
{
  public:
    static constexpr unsigned per_thread = RF_MOE_TILE * width / 4 / threads;
    static_assert(RF_MOE_TILE * width / 4 % threads == 0);

    __device__ void load(const _Float16 *x, size_t x_stride, uint32_t per_row,
                         const uint32_t (&pick)[RF_MOE_TILE], uint32_t k0)
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (width / 4);
            const unsigned c = 4 * (at % (width / 4));
            v[i] = *reinterpret_cast<const half4 *>(x + (pick[t] / per_row) * x_stride + k0 + c);
        }
        // the loads stay here: the compiler otherwise moved them past the products, to just
        // before the barrier that waits for them (a compiler-only fence: no instruction)
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }

    __device__ void store(uint32_t count, _Float16 (&xs)[RF_MOE_TILE][width + 8]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (width / 4);
            const unsigned c = 4 * (at % (width / 4));
            *reinterpret_cast<half4 *>(&xs[t][c]) = t < count ? v[i] : half4{};
        }
    }

  private:
    half4 v[per_thread];
};

// The tile's picks and count, into LDS.
__device__ uint32_t tile_picks(const rf_moe_sorted *sorted, unsigned tile,
                               uint32_t (&pick)[RF_MOE_TILE])
{
    const uint32_t count = sorted->tile_count[tile];
    const uint32_t start = sorted->tile_start[tile];
    for (unsigned t = threadIdx.x; t < RF_MOE_TILE; t += threads) {
        pick[t] = t < count ? sorted->pick[start + t] : 0;
    }
    __syncthreads();
    return count;
}

// The activations of gate and up.
class situ_act
{
  public:
    explicit situ_act(situ_params params) : sp(params)
    {
    }

    __device__ float operator()(float gate, float up) const
    {
        return situ(gate, up, sp);
    }

  private:
    situ_params sp;
};

struct swiglu_act {
    __device__ float operator()(float gate, float up) const
    {
        return gate / (1.0f + expf(-gate)) * up;
    }
};

// Workgroup (column tile, pick tile): gate row j of the tile's expert and the up row up_offset
// bytes on (Inkling: row ff + j of the same matrix; Qwen4: row j of its own) for 128 j, so
// each lane has gate and up of the same j: s[pick * ff + j] = act(gate, up), as Out (float, or
// _Float16 for the down kernels).
template <typename Out, typename Act>
__global__ __launch_bounds__(threads) void moe_gemm_situ_q4_k_kernel(
    const uint8_t *weights, ptrdiff_t up_offset, size_t expert_stride, uint32_t ff, uint32_t k,
    const rf_moe_sorted *sorted, uint32_t n_used, const _Float16 *x, size_t x_stride, Act act,
    Out *s)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][block_weights + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned j0 = blockIdx.x * tile_rows + threadIdx.x / wave * 16;
    const unsigned j = min(j0 + lane % 16, ff - 1);
    const uint32_t blocks = k / block_weights;
    const uint8_t *expert = weights + sorted->tile_expert[blockIdx.y] * expert_stride;
    const uint8_t *gate_row = expert + static_cast<size_t>(j) * blocks * q4_k_block::bytes;
    const uint8_t *up_row = gate_row + up_offset;
    float8 gate[moe_tiles] = {};
    float8 up[moe_tiles] = {};
    pick_prefetch<block_weights> next;
    next.load(x, x_stride, n_used, pick, 0);
    for (uint32_t b = 0; b < blocks; b++) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, x_stride, n_used, pick, min(b + 1, blocks - 1) * block_weights);
        const q4_k_block g_block(gate_row + static_cast<size_t>(b) * q4_k_block::bytes);
        const q4_k_block u_block(up_row + static_cast<size_t>(b) * q4_k_block::bytes);
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
#pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                half16 g_lo;
                half16 g_hi;
                half16 u_lo;
                half16 u_hi;
                g_block.joined_fragments(g, h, g_lo, g_hi);
                u_block.joined_fragments(g, h, u_lo, u_hi);
                const unsigned k_lo = 64 * g + 16 * h;
#pragma unroll
                for (unsigned t = 0; t < moe_tiles; t++) {
                    const _Float16 *xt = &xs[16 * t + lane % 16][0];
                    const half16 b_lo = b_joined(xt + k_lo);
                    const half16 b_hi = b_joined(xt + k_lo + 32);
                    gate[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(g_lo, b_lo, gate[t]);
                    gate[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(g_hi, b_hi, gate[t]);
                    up[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(u_lo, b_lo, up[t]);
                    up[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(u_hi, b_hi, up[t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < moe_tiles; t++) {
        const unsigned i = 16 * t + lane % 16;
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const unsigned r = j0 + 2 * v + lane / 16;
            if (i < count && r < ff) {
                s[static_cast<size_t>(pick[i]) * ff + r] =
                    static_cast<Out>(rf_round::f32_rounded(act(gate[t][v], up[t][v])));
            }
        }
    }
}

// Q8_0: 34-byte blocks, d then 32 signed bytes. Q5_0: 22-byte blocks, d, 4 bytes of fifth
// bits, 16 bytes of nibbles (weights i and i + 16 in byte i). A fragment: weights 16 h ..
// 16 h + 15 of a block, from its 2-byte aligned bytes, joined from halves (b_joined).
// groups: row groups of 16 a wave in moe_gemm_down_kernel (ms a 2048-token prefill, 1 / 2
// groups: Q8_0 113 / 133, Q5_0 146 / 132)
struct q8_0_format {
    static constexpr unsigned bytes = 34;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = true;

    __device__ static half16 fragment(const uint8_t *block, unsigned h)
    {
        const auto *p = reinterpret_cast<const uint16_t *>(block); // 2-byte aligned
        const half2 d = splat(half_to_float(p[0]));
        half8 a = {};
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned j = 2 * lane_half() + i;
            // weights q + 128 as unsigned bytes, then (1024 + q + 128) - 1152 = q, exactly
            const uint32_t word = (static_cast<uint32_t>(p[1 + 8 * h + 2 * j]) |
                                   static_cast<uint32_t>(p[2 + 8 * h + 2 * j]) << 16) ^
                                  0x80808080U;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 w = (plus_1024(word, pair) - half2{1152.0f16, 1152.0f16}) * d;
                a[4 * i + 2 * pair] = w.x;
                a[4 * i + 2 * pair + 1] = w.y;
            }
        }
        return join(a);
    }

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return fragment(row + static_cast<size_t>(m / 2) * bytes, m % 2);
    }
};

struct q5_0_format {
    static constexpr unsigned bytes = 22;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned groups = 2;
    static constexpr bool joined = true;

    __device__ static half16 fragment(const uint8_t *block, unsigned h)
    {
        const auto *p = reinterpret_cast<const uint16_t *>(block); // 2-byte aligned
        const half2 d = splat(half_to_float(p[0]));
        const uint32_t high =
            (static_cast<uint32_t>(p[1]) | static_cast<uint32_t>(p[2]) << 16) >> (16 * h);
        half8 a = {};
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned j = 2 * lane_half() + i;
            const uint32_t word =
                static_cast<uint32_t>(p[3 + 2 * j]) | static_cast<uint32_t>(p[4 + 2 * j]) << 16;
            // bits 4 j .. 4 j + 3 of high to bit 4 of bytes 0..3
            const uint32_t spread = (((high >> (4 * j)) & 15U) * 0x00204081U & 0x01010101U) << 4;
            const uint32_t q = ((word >> (4 * h)) & 0x0F0F0F0FU) | spread; // 5-bit q per byte
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                // (1024 + q) - 1040 = q - 16, exactly
                const half2 w = (plus_1024(q, pair) - half2{1040.0f16, 1040.0f16}) * d;
                a[4 * i + 2 * pair] = w.x;
                a[4 * i + 2 * pair + 1] = w.y;
            }
        }
        return join(a);
    }

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return fragment(row + static_cast<size_t>(m / 2) * bytes, m % 2);
    }
};

// Q4_K for the down kernel: fragment m (weights 16 m .. 16 m + 15 of the row) of 256-weight
// blocks, joined from halves. Weights 64 g + 0..31 are the low nibbles of bytes 32 g ..
// 32 g + 31, 64 g + 32..63 the high ones; sub-block 2 g and 2 g + 1.
struct q4_k_format {
    static constexpr unsigned bytes = 144;
    static constexpr unsigned block_weights = 256;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = true;

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        const uint8_t *block = row + static_cast<size_t>(m / 16) * bytes;
        const unsigned w = m % 16;
        const unsigned g = w / 4;
        const unsigned high = (w % 4) / 2;
        const unsigned h = w % 2;
        const uint4 header = *reinterpret_cast<const uint4 *>(block);
        const uint32_t packed[3] = {header.y, header.z, header.w};
        uint8_t scales[12];
#pragma unroll
        for (unsigned i = 0; i < 12; i++) {
            scales[i] = static_cast<uint8_t>(packed[i / 4] >> (8 * (i % 4)));
        }
        float sc = 0.0f;
        float mn = 0.0f;
        scale_min(2 * g + high, scales, sc, mn);
        const half2 scale = splat(half_to_float(header.x) * sc);
        const half2 min = splat(half_to_float(header.x >> 16) * mn);
        const uint2 q = *reinterpret_cast<const uint2 *>(block + 16 +
                                                         size_t{32 * g + 16 * h + 8 * lane_half()});
        const uint32_t words[2] = {q.x, q.y};
        half8 a = {};
#pragma unroll
        for (unsigned j = 0; j < 2; j++) {
            const uint32_t nibbles = (words[j] >> (4 * high)) & 0x0F0F0F0FU;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 v = scaled(plus_1024(nibbles, pair), scale, min);
                a[4 * j + 2 * pair] = v.x;
                a[4 * j + 2 * pair + 1] = v.y;
            }
        }
        return join(a);
    }
};

// Q6_K for the down kernel: fragment m whole (q6_k_block's), so with b_fragment's inputs.
struct q6_k_format {
    static constexpr unsigned bytes = 210;
    static constexpr unsigned block_weights = 256;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = false;

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return q6_k_block(row + static_cast<size_t>(m / 16) * bytes).fragment(m % 16);
    }
};

constexpr unsigned down_width = 128; // k per LDS fill: 4 blocks of 32

// A row group's results: y[pick * rows + r] for rows r0 .. r0 + 15.
__device__ void write_picks(const float8 (&acc)[moe_tiles], unsigned r0, uint32_t rows,
                            const uint32_t *pick, uint32_t count, float *y)
{
    const unsigned lane = threadIdx.x % wave;
#pragma unroll
    for (unsigned t = 0; t < moe_tiles; t++) {
        const unsigned i = 16 * t + lane % 16;
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const unsigned out = r0 + 2 * v + lane / 16;
            if (i < count && out < rows) {
                y[static_cast<size_t>(pick[i]) * rows + out] = acc[t][v];
            }
        }
    }
}

// Workgroup (row tile, pick tile): y[pick * rows + r] = row r of the tile's expert times the
// pick's input (x + pick * k). A wave takes Groups groups of 16 rows, each input fragment
// feeding all of them.
template <typename Format, unsigned Groups>
__global__ __launch_bounds__(threads) void moe_gemm_down_kernel(const uint8_t *weights,
                                                                size_t expert_stride, uint32_t rows,
                                                                uint32_t k,
                                                                const rf_moe_sorted *sorted,
                                                                const _Float16 *x, float *y)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][down_width + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned r0 = blockIdx.x * tile_rows * Groups + threadIdx.x / wave * 16 * Groups;
    const uint32_t blocks = k / Format::block_weights;
    const uint8_t *row[Groups];
#pragma unroll
    for (unsigned grp = 0; grp < Groups; grp++) {
        const unsigned r = min(r0 + 16 * grp + lane % 16, rows - 1);
        row[grp] = weights + sorted->tile_expert[blockIdx.y] * expert_stride +
                   static_cast<size_t>(r) * blocks * Format::bytes;
    }
    float8 acc[Groups][moe_tiles] = {};
    pick_prefetch<down_width> next;
    next.load(x, k, 1, pick, 0);
    for (uint32_t k0 = 0; k0 < k; k0 += down_width) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, k, 1, pick, min(k0 + down_width, k - down_width));
#pragma unroll
        for (unsigned c = 0; c < down_width / 16; c++) {
            half16 a[Groups];
#pragma unroll
            for (unsigned grp = 0; grp < Groups; grp++) {
                a[grp] = Format::fragment_at(row[grp], (k0 + 16 * c) / 16);
            }
#pragma unroll
            for (unsigned t = 0; t < moe_tiles; t++) {
                const _Float16 *xt = &xs[16 * t + lane % 16][size_t{16} * c];
                const half16 b = Format::joined ? b_joined(xt) : b_fragment(xt);
#pragma unroll
                for (unsigned grp = 0; grp < Groups; grp++) {
                    acc[grp][t] =
                        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[grp], b, acc[grp][t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned grp = 0; grp < Groups; grp++) {
        write_picks(acc[grp], r0 + 16 * grp, rows, pick, count, y);
    }
}

bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

bool aligned8(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 8 == 0;
}

template <typename Format>
hipError_t launch_down(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                       const rf_moe_sorted *sorted, uint32_t n_picks, const uint16_t *x, float *y,
                       hipStream_t stream)
{
    if (weights == nullptr || sorted == nullptr || x == nullptr || y == nullptr ||
        expert_stride % (Format::block_weights == 256 && Format::bytes % 16 == 0 ? 16 : 2) != 0 ||
        (Format::bytes % 16 == 0 && !aligned16(weights)) || k == 0 || k % down_width != 0 ||
        k % Format::block_weights != 0 || !aligned8(x) || n_picks > RF_MOE_SORT_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const unsigned rows_a_tile = tile_rows * Format::groups;
    const dim3 grid((rows + rows_a_tile - 1) / rows_a_tile, rf_moe_max_tiles(n_picks));
    moe_gemm_down_kernel<Format, Format::groups><<<grid, threads, 0, stream>>>(
        weights, expert_stride, rows, k, sorted, reinterpret_cast<const _Float16 *>(x), y);
    return hipGetLastError();
}

// y[r * y_stride + c] = x[r * x_stride + c] as f16: a thread 4 of them.
__global__ __launch_bounds__(threads) void to_f16_kernel(const float *x, size_t x_stride,
                                                         uint32_t n, _Float16 *y, size_t y_stride)
{
    const unsigned c = 4 * (blockIdx.x * threads + threadIdx.x);
    if (c >= n) {
        return;
    }
    const float4 v = *reinterpret_cast<const float4 *>(x + blockIdx.y * x_stride + c);
    *reinterpret_cast<half4 *>(y + blockIdx.y * y_stride + c) =
        half4{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y), static_cast<_Float16>(v.z),
              static_cast<_Float16>(v.w)};
}

} // namespace

extern "C" uint32_t rf_moe_max_tiles(uint32_t n_picks)
{
    return (n_picks + RF_MOE_TILE - 1) / RF_MOE_TILE + RF_EXPERTS_SORT_MAX;
}

extern "C" hipError_t rf_moe_sort(const int32_t *ids, uint32_t n_picks, uint32_t n_experts,
                                  rf_moe_sorted *sorted, hipStream_t stream)
{
    if (ids == nullptr || sorted == nullptr || n_picks == 0 || n_picks > RF_MOE_SORT_MAX_PICKS ||
        n_experts == 0 || n_experts > RF_EXPERTS_SORT_MAX) {
        return hipErrorInvalidValue;
    }
    moe_sort_kernel<<<1, sort_threads, 0, stream>>>(ids, n_picks, n_experts, sorted);
    return hipGetLastError();
}

extern "C" hipError_t rf_to_f16(const float *x, size_t x_stride, uint32_t rows, uint32_t n,
                                uint16_t *y, size_t y_stride, hipStream_t stream)
{
    if (x == nullptr || y == nullptr || !aligned16(x) || !aligned8(y) || n % 4 != 0 ||
        x_stride % 4 != 0 || x_stride < n || y_stride % 4 != 0 || y_stride < n || rows > 65535) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    const dim3 grid((n / 4 + threads - 1) / threads, rows);
    to_f16_kernel<<<grid, threads, 0, stream>>>(x, x_stride, n, reinterpret_cast<_Float16 *>(y),
                                                y_stride);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_situ_q4_k(const uint8_t *weights, size_t expert_stride,
                                            uint32_t ff, uint32_t k, const rf_moe_sorted *sorted,
                                            uint32_t n_picks, uint32_t n_used, const uint16_t *x,
                                            size_t x_stride, float beta, float linear_beta,
                                            float *s, uint16_t *s16, hipStream_t stream)
{
    if (weights == nullptr || sorted == nullptr || x == nullptr ||
        (s == nullptr) == (s16 == nullptr) || !aligned16(weights) || expert_stride % 16 != 0 ||
        k == 0 || k % block_weights != 0 || !aligned8(x) || x_stride % 4 != 0 || x_stride < k ||
        n_used == 0 || n_picks > RF_MOE_SORT_MAX_PICKS || !(beta > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (ff == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const situ_act act(situ_params{beta, 1.0f / beta, linear_beta,
                                   linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f});
    const dim3 grid((ff + tile_rows - 1) / tile_rows, rf_moe_max_tiles(n_picks));
    const auto *x16 = reinterpret_cast<const _Float16 *>(x);
    // up row j is row ff + j of the same matrix
    const auto up_offset = static_cast<ptrdiff_t>(ff) * (k / block_weights) * q4_k_block::bytes;
    if (s16 != nullptr) {
        moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
            weights, up_offset, expert_stride, ff, k, sorted, n_used, x16, x_stride, act,
            reinterpret_cast<_Float16 *>(s16));
    } else {
        moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
            weights, up_offset, expert_stride, ff, k, sorted, n_used, x16, x_stride, act, s);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_swiglu_q4_k(const uint8_t *gate, const uint8_t *up,
                                              size_t expert_stride, uint32_t ff, uint32_t k,
                                              const rf_moe_sorted *sorted, uint32_t n_picks,
                                              uint32_t n_used, const uint16_t *x, size_t x_stride,
                                              uint16_t *s16, hipStream_t stream)
{
    if (gate == nullptr || up == nullptr || sorted == nullptr || x == nullptr || s16 == nullptr ||
        !aligned16(gate) || !aligned16(up) || expert_stride % 16 != 0 || k == 0 ||
        k % block_weights != 0 || !aligned8(x) || x_stride % 4 != 0 || x_stride < k ||
        n_used == 0 || n_picks > RF_MOE_SORT_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (ff == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const dim3 grid((ff + tile_rows - 1) / tile_rows, rf_moe_max_tiles(n_picks));
    moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
        gate, up - gate, expert_stride, ff, k, sorted, n_used,
        reinterpret_cast<const _Float16 *>(x), x_stride, swiglu_act{},
        reinterpret_cast<_Float16 *>(s16));
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_q8_0(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q8_0_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_q5_0(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q5_0_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_q4_k(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q4_k_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_q6_k(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q6_k_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

namespace
{

template <typename Block>
hipError_t launch_gemm(const rf_q4_k_segment *segments, uint32_t count, uint32_t k, uint32_t tokens,
                       bool aligned_rows, hipStream_t stream, uint32_t splits = 1,
                       float *partial = nullptr)
{
    if (segments == nullptr || count == 0 || count > RF_Q4_K_MAX_SEGMENTS || k == 0 ||
        k % block_weights != 0 || tokens == 0 || splits == 0 || splits > k / block_weights ||
        (splits > 1 && (count != 1 || partial == nullptr))) {
        return hipErrorInvalidValue;
    }
    segment_table table = {};
    table.count = count;
    table.k = k;
    table.tokens = tokens;
    table.splits = splits;
    table.partial = partial;
    uint32_t tiles = 0;
    for (uint32_t i = 0; i < count; i++) {
        const rf_q4_k_segment &s = segments[i];
        const bool weights_aligned =
            aligned_rows ? aligned16(s.weights) : reinterpret_cast<uintptr_t>(s.weights) % 2 == 0;
        if (s.weights == nullptr || s.x16 == nullptr || s.y == nullptr || !weights_aligned ||
            !aligned8(s.x16) || s.x_stride % 4 != 0 || (s.x_stride != 0 && s.x_stride < k) ||
            (s.y_stride != 0 && s.y_stride < s.rows)) {
            return hipErrorInvalidValue;
        }
        table.seg[i] = s;
        table.first_tile[i] = tiles;
        tiles += (s.rows + dense_tile_rows - 1) / dense_tile_rows;
    }
    table.first_tile[count] = tiles;
    if (tiles == 0) {
        return hipSuccess;
    }
    const dim3 grid(tiles, (tokens + tile_tokens - 1) / tile_tokens, splits);
    gemm_kernel<Block><<<grid, threads, 0, stream>>>(table);
    if (splits > 1) {
        const rf_q4_k_segment &s = segments[0];
        const size_t n = static_cast<size_t>(s.rows) * tokens;
        sum_splits_kernel<<<static_cast<uint32_t>((n + threads - 1) / threads), threads, 0,
                            stream>>>(partial, splits, s.rows, tokens, s.y,
                                      s.y_stride != 0 ? s.y_stride : s.rows);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_gemm_q4_k_segments(const rf_q4_k_segment *segments, uint32_t count,
                                            uint32_t k, uint32_t tokens, hipStream_t stream)
{
    return launch_gemm<q4_k_block>(segments, count, k, tokens, true, stream);
}

extern "C" hipError_t rf_gemm_q6_k(const rf_q4_k_segment *segment, uint32_t k, uint32_t tokens,
                                   hipStream_t stream)
{
    return launch_gemm<q6_k_block>(segment, 1, k, tokens, false, stream);
}

extern "C" hipError_t rf_qwen4_hc_up_gemm(const rf_qwen4_hc_up_gemm_args *args, hipStream_t stream)
{
    const rf_qwen4_hc_up_gemm_args &a = *args;
    if (!aligned16(a.weights) || a.weights == nullptr || a.lo16 == nullptr || !aligned8(a.lo16) ||
        a.res == nullptr || a.scales == nullptr || a.norm == nullptr || a.mixed == nullptr) {
        return hipErrorInvalidValue;
    }
    if (a.n == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid((a.n + mix_tile_cols - 1) / mix_tile_cols,
                    (a.tokens + tile_tokens - 1) / tile_tokens);
    hc_up_gemm_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_gemm_bf16(const rf_q4_k_segment *segment, uint32_t k, uint32_t tokens,
                                   uint32_t splits, float *partial, hipStream_t stream)
{
    return launch_gemm<bf16_block>(segment, 1, k, tokens, true, stream, splits, partial);
}

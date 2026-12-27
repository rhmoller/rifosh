// Shared dense matrix-vector and WMMA matrix-matrix kernels (rf_dense_ops.h):
//  - RF_NVFP4 scalar decode matvec (T = 1..8, exact f32 sums)
//  - Bit-invariant 1-tile WMMA16 for Q4_K, Q6_K, Q8_0, NVFP4 (BK=64) and BF16 (T = 1..16)
//  - Adaptive BK=64 WMMA prefill (64/128 tok/WG) for RF_NVFP4 (T >= 1)
//  - Fused dense SwiGLU (WMMA16 for T <= 16, adaptive prefill for T > 16)

#include "prim/math.h"
#include "prim/reduce.h"
#include "prim/wmma_blocks.h"
#include "rf_dense_ops.h"
#include "rf_quant.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned dense_tile_rows = 16 * dense_groups * waves; // 256 rows/WG
constexpr unsigned dense_small_waves = 2;                       // 64 threads, 64 rows/WG
constexpr unsigned dense_small_rows = 16 * dense_groups * dense_small_waves;
constexpr unsigned dense_small_threshold = 32;    // switch to 64 rows/WG below 32 big tiles
constexpr unsigned swiglu_tile_rows = 16 * waves; // 128 rows/WG

// --- NVFP4 decoding primitives ---------------------------------------------------------------

// Branchless UE4M3 -> exact f16 * 0.5 (0 mismatches across 0..255 vs ggml_ue4m3_to_fp32;
// bias 8 in UE4M3 already carries the 0.5 factor for doubled E2M1 integer codes).
// Check: u = 8 (exp=1, man=0) -> 2^(1-8) = 2^-7 = (8 << 10) = (8<<7) + (7<<10).
//        u = 0x7E (exp=15, man=6) -> 1.75 * 2^(15-8) = 224.0 = (22<<10)|(6<<7).
__device__ inline _Float16 ue4m3_half_f16(uint32_t byte_val)
{
    const uint32_t u = byte_val & 0x7FU;
    const bool normal = (u >= 8U) & (byte_val != 0x7FU);
    const uint16_t norm_bits = static_cast<uint16_t>((u << 7) + (7U << 10));
    const _Float16 norm_h = __builtin_bit_cast(_Float16, norm_bits);
    const _Float16 sub_h = byte_val == 0x7FU
                               ? static_cast<_Float16>(0.0f)
                               : static_cast<_Float16>(u) * static_cast<_Float16>(1.0f / 1024.0f);
    return normal ? norm_h : sub_h;
}

// Maps 4 low nibbles (each in 0..15) in `v` to 4 bytes holding 128 + e2m1_doubled[nibble]:
//   +e2m1_doubled: 0, 1, 2, 3, 4, 6, 8, 12  -> +128: 0x80,0x81,0x82,0x83, 0x84,0x86,0x88,0x8C
//   -e2m1_doubled: 0,-1,-2,-3,-4,-6,-8,-12  -> +128: 0x80,0x7F,0x7E,0x7D, 0x7C,0x7A,0x78,0x74
__device__ inline uint32_t e2m1_biased_bytes(uint32_t v)
{
    constexpr uint32_t pos_lo = 0x83828180U;
    constexpr uint32_t pos_hi = 0x8C888684U;
    constexpr uint32_t neg_lo = 0x7D7E7F80U;
    constexpr uint32_t neg_hi = 0x74787A7CU;
    const uint32_t idx = v & 0x07070707U;
    const uint32_t pos = __builtin_amdgcn_perm(pos_hi, pos_lo, idx);
    const uint32_t neg = __builtin_amdgcn_perm(neg_hi, neg_lo, idx);
    const uint32_t sign = ((v >> 3) & 0x01010101U) * 0xFFU;
    return (neg & sign) | (pos & ~sign);
}

// Joined half-wave NVFP4 256-weight block (4 x 36 bytes = 144 bytes, 4-byte aligned):
// lane half 0 decodes low nibbles (weights 0..7) and lane half 1 decodes high nibbles (8..15),
// joining via v_permlanex16 (matching b_joined_lds128).
class nvfp4_joined_block
{
  public:
    __device__ explicit nvfp4_joined_block(const uint8_t *block)
        : p(reinterpret_cast<const uint32_t *>(block))
    {
    }

    template <typename F> __device__ void each2(const nvfp4_joined_block &other, F f) const
    {
        const unsigned shift = 4U * lane_half();
#pragma unroll
        for (unsigned blk = 0; blk < 4; blk++) {
            const size_t boff = size_t{9} * blk;
            const uint32_t da = p[boff];
            const uint32_t db = other.p[boff];
            const uint32_t *qa = p + boff + 1U;
            const uint32_t *qb = other.p + boff + 1U;
#pragma unroll
            for (unsigned sub = 0; sub < 4; sub++) {
                const _Float16 sa_h = ue4m3_half_f16((da >> (8U * sub)) & 0xFFU);
                const _Float16 sb_h = ue4m3_half_f16((db >> (8U * sub)) & 0xFFU);
                const half2 sa{sa_h, sa_h};
                const half2 sb{sb_h, sb_h};
                const size_t qoff = size_t{2} * sub;
                const uint2 wa = {qa[qoff], qa[qoff + 1U]};
                const uint2 wb = {qb[qoff], qb[qoff + 1U]};
                f(join(decode8(wa, shift, sa)), join(decode8(wb, shift, sb)),
                  64U * blk + 16U * sub);
            }
        }
    }

    static constexpr unsigned bytes = 144;

  private:
    __device__ static half8 decode8(uint2 w, unsigned shift, half2 scale)
    {
        constexpr half2 bias{1152.0f16, 1152.0f16};
        const uint32_t b0 = e2m1_biased_bytes(w.x >> shift);
        const uint32_t b1 = e2m1_biased_bytes(w.y >> shift);
        const half2 v0 = (plus_1024(b0, 0) - bias) * scale;
        const half2 v1 = (plus_1024(b0, 1) - bias) * scale;
        const half2 v2 = (plus_1024(b1, 0) - bias) * scale;
        const half2 v3 = (plus_1024(b1, 1) - bias) * scale;
        return half8{v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
    }

    const uint32_t *p;
};

// Joined half-wave NVFP4 64-weight block (36 bytes = 9 uint32s): lane half 0 decodes low
// nibbles (0..7) and lane half 1 decodes high nibbles (8..15), joining via v_permlanex16.
class nvfp4_joined_block_64
{
  public:
    __device__ explicit nvfp4_joined_block_64(const uint8_t *block)
        : p(reinterpret_cast<const uint32_t *>(block))
    {
    }

    template <typename F> __device__ void each2(const nvfp4_joined_block_64 &other, F f) const
    {
        const unsigned shift = 4U * lane_half();
        const uint32_t da = p[0];
        const uint32_t db = other.p[0];
#pragma unroll
        for (unsigned sub = 0; sub < 4; sub++) {
            const _Float16 sa_h = ue4m3_half_f16((da >> (8U * sub)) & 0xFFU);
            const _Float16 sb_h = ue4m3_half_f16((db >> (8U * sub)) & 0xFFU);
            const half2 sa{sa_h, sa_h};
            const half2 sb{sb_h, sb_h};
            const size_t qoff = 1U + size_t{2} * sub;
            const uint2 wa = {p[qoff], p[qoff + 1U]};
            const uint2 wb = {other.p[qoff], other.p[qoff + 1U]};
            f(join(decode8(wa, shift, sa)), join(decode8(wb, shift, sb)), 16U * sub);
        }
    }

    static constexpr unsigned bytes = RF_NVFP4_BLOCK_BYTES;

  private:
    __device__ static half8 decode8(uint2 w, unsigned shift, half2 scale)
    {
        constexpr half2 bias{1152.0f16, 1152.0f16};
        const uint32_t b0 = e2m1_biased_bytes(w.x >> shift);
        const uint32_t b1 = e2m1_biased_bytes(w.y >> shift);
        const half2 v0 = (plus_1024(b0, 0) - bias) * scale;
        const half2 v1 = (plus_1024(b0, 1) - bias) * scale;
        const half2 v2 = (plus_1024(b1, 0) - bias) * scale;
        const half2 v3 = (plus_1024(b1, 1) - bias) * scale;
        return half8{v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
    }

    const uint32_t *p;
};

__device__ inline half16 b_lds128(const _Float16 *x)
{
    const half8 lo = *reinterpret_cast<const half8 *>(x);
    const half8 hi = *reinterpret_cast<const half8 *>(x + 8U);
    return half16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                  hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

__device__ inline half16 b_joined_lds128(const _Float16 *x)
{
    const unsigned first = 8U * lane_half();
    const half8 lo = *reinterpret_cast<const half8 *>(x + first);
    const half8 hi = *reinterpret_cast<const half8 *>(x + (8U - first));
    return half16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                  hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

// --- Multi-segment descriptors ---------------------------------------------------------------

struct dense_table {
    rf_dense_segment seg[RF_DENSE_MAX_SEGMENTS];
    uint32_t first_tile[RF_DENSE_MAX_SEGMENTS + 1];
    uint32_t count;
    uint32_t k;
    uint32_t tokens;
    const float *x;
    const uint16_t *x16;
    size_t x_stride;
};

__device__ inline float effective_scale(float s)
{
    return s != 0.0f ? s : 1.0f;
}

__device__ inline uint32_t mapped_row(const rf_dense_segment &s, uint32_t r)
{
    const uint32_t clamped = min(r, s.rows - 1U);
    return s.row_ids != nullptr ? s.row_ids[clamped] : clamped;
}

// --- 1. NVFP4 scalar decode matvec (T = 1..8) ------------------------------------------------
// One wave per row (32 lanes/row, 8 rows/WG): each lane takes one 16-weight sub-block
// (sb = lane % 4) of block `b = lane / 4, +8, ...`, so all 32 lanes of a wave read 8
// consecutive 36-byte blocks (288 contiguous bytes) of one row and 128 contiguous floats of x.
// Both low and high nibbles share one branchless UE4M3 scale and decode via exact half2
// plus_1024, accumulating every dot product in exact f32.

constexpr unsigned nvfp4_rows_per_wg = waves; // 8 rows/WG (1 wave/row)

template <unsigned T>
__global__ __launch_bounds__(threads) void matvec_nvfp4_segments_kernel(dense_table table)
{
    unsigned si = 0;
    while (si + 1 < table.count && blockIdx.x >= table.first_tile[si + 1]) {
        si++;
    }
    const rf_dense_segment &s = table.seg[si];
    const unsigned lane = threadIdx.x % wave;
    const uint32_t row =
        (blockIdx.x - table.first_tile[si]) * nvfp4_rows_per_wg + threadIdx.x / wave;
    if (row >= s.rows) {
        return;
    }
    const unsigned sb = lane & 3U;
    const unsigned b_lane = lane >> 2U;
    const uint32_t blocks = table.k / RF_NVFP4_BLOCK_WEIGHTS;
    const uint32_t w_row = s.row_ids != nullptr ? s.row_ids[row] : row;
    const auto *wp = reinterpret_cast<const uint32_t *>(
        s.weights + static_cast<size_t>(w_row) * blocks * RF_NVFP4_BLOCK_BYTES);

    constexpr half2 bias{1152.0f16, 1152.0f16};
    float acc[T] = {};
#pragma unroll 2
    for (uint32_t b = b_lane; b < blocks; b += 8U) {
        const size_t base = static_cast<size_t>(b) * 9U;
        const uint32_t d_word = wp[base];
        const float d = static_cast<float>(ue4m3_half_f16((d_word >> (8U * sb)) & 0xFFU));
        const size_t sb_off = size_t{2} * sb;
        const uint32_t q0 = wp[base + 1U + sb_off];
        const uint32_t q1 = wp[base + 2U + sb_off];
        const uint32_t bl0 = e2m1_biased_bytes(q0);
        const uint32_t bl1 = e2m1_biased_bytes(q1);
        const uint32_t bh0 = e2m1_biased_bytes(q0 >> 4U);
        const uint32_t bh1 = e2m1_biased_bytes(q1 >> 4U);
        const half2 vl0 = plus_1024(bl0, 0) - bias;
        const half2 vl1 = plus_1024(bl0, 1) - bias;
        const half2 vl2 = plus_1024(bl1, 0) - bias;
        const half2 vl3 = plus_1024(bl1, 1) - bias;
        const half2 vh0 = plus_1024(bh0, 0) - bias;
        const half2 vh1 = plus_1024(bh0, 1) - bias;
        const half2 vh2 = plus_1024(bh1, 0) - bias;
        const half2 vh3 = plus_1024(bh1, 1) - bias;
        const size_t col = static_cast<size_t>(b) * RF_NVFP4_BLOCK_WEIGHTS + size_t{16} * sb;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const auto *xp = reinterpret_cast<const float4 *>(table.x + t * table.x_stride + col);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
            const float4 x2 = xp[2];
            const float4 x3 = xp[3];
            const float dot_lo =
                (static_cast<float>(vl0.x) * x0.x + static_cast<float>(vl0.y) * x0.y +
                 static_cast<float>(vl1.x) * x0.z + static_cast<float>(vl1.y) * x0.w) +
                (static_cast<float>(vl2.x) * x1.x + static_cast<float>(vl2.y) * x1.y +
                 static_cast<float>(vl3.x) * x1.z + static_cast<float>(vl3.y) * x1.w);
            const float dot_hi =
                (static_cast<float>(vh0.x) * x2.x + static_cast<float>(vh0.y) * x2.y +
                 static_cast<float>(vh1.x) * x2.z + static_cast<float>(vh1.y) * x2.w) +
                (static_cast<float>(vh2.x) * x3.x + static_cast<float>(vh2.y) * x3.y +
                 static_cast<float>(vh3.x) * x3.z + static_cast<float>(vh3.y) * x3.w);
            acc[t] += (dot_lo + dot_hi) * d;
        }
    }

    const float scale = effective_scale(s.scale);
    const size_t y_stride = s.y_stride != 0 ? s.y_stride : s.rows;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float sum = wave_sum(acc[t]);
        if (lane == 0) {
            s.y[t * y_stride + row] = sum * scale;
        }
    }
}

// --- 2. Parameterized x_prefetch (BK = 256 for legacy blocks, BK = 64 for NVFP4 prefill) -----

template <unsigned TokTiles, unsigned Bk = block_weights, unsigned WgThreads = threads>
class dense_x_prefetch
{
  public:
    static constexpr unsigned tile_tok = 16 * TokTiles;
    static constexpr unsigned x_stride_lds = Bk + 8;
    static constexpr unsigned per_thread = tile_tok * Bk / 4 / WgThreads;
    static_assert(tile_tok * Bk / 4 % WgThreads == 0);

    __device__ void load(const uint16_t *x16, size_t x_stride, uint32_t tokens, uint32_t tok0,
                         uint32_t b)
    {
        const auto *xh = reinterpret_cast<const _Float16 *>(x16);
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * WgThreads;
            const unsigned t = min(tok0 + at / (Bk / 4), tokens - 1U);
            const unsigned c = 4U * (at % (Bk / 4));
            v[i] = *reinterpret_cast<const half4 *>(xh + t * x_stride +
                                                    static_cast<size_t>(b) * Bk + c);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }

    __device__ void store(uint32_t tokens, uint32_t tok0,
                          _Float16 (&xs)[tile_tok][x_stride_lds]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * WgThreads;
            const unsigned t = at / (Bk / 4);
            const unsigned c = 4U * (at % (Bk / 4));
            *reinterpret_cast<half4 *>(&xs[t][c]) = tok0 + t < tokens ? v[i] : half4{};
        }
    }

  private:
    half4 v[per_thread];
};

// --- 3. Multi-segment WMMA dense kernel (TokTiles = 1 for WMMA16, 4/8 for NVFP4 prefill) -----

template <typename Block, unsigned TokTiles, unsigned Bk = block_weights, bool Joined = false,
          unsigned WgWaves = waves>
__global__ __launch_bounds__(WgWaves *wave) void wmma_dense_kernel(dense_table table)
{
    constexpr unsigned wg_threads = WgWaves * wave;
    constexpr unsigned wg_tile_rows = 16 * dense_groups * WgWaves;
    constexpr unsigned tile_tok = 16 * TokTiles;
    constexpr unsigned xs_stride = Bk + 8;
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tok][xs_stride];

    unsigned si = 0;
    while (si + 1 < table.count && blockIdx.x >= table.first_tile[si + 1]) {
        si++;
    }
    const rf_dense_segment &s = table.seg[si];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = (blockIdx.x - table.first_tile[si]) * wg_tile_rows +
                          (threadIdx.x / wave) * 16U * dense_groups;
    const uint32_t row_a = mapped_row(s, row0 + lane % 16U);
    const uint32_t row_b = mapped_row(s, row0 + 16U + lane % 16U);
    const uint32_t tok0 = blockIdx.y * tile_tok;
    const uint32_t blocks = table.k / Bk;
    const uint8_t *w_a = s.weights + static_cast<size_t>(row_a) * blocks * Block::bytes;
    const uint8_t *w_b = s.weights + static_cast<size_t>(row_b) * blocks * Block::bytes;

    float8 acc[dense_groups][TokTiles] = {};
    dense_x_prefetch<TokTiles, Bk, wg_threads> next;
    next.load(table.x16, table.x_stride, table.tokens, tok0, 0);
    for (uint32_t b = 0; b < blocks; b++) {
        __syncthreads();
        next.store(table.tokens, tok0, xs);
        __syncthreads();
        next.load(table.x16, table.x_stride, table.tokens, tok0, min(b + 1U, blocks - 1U));
        if (row0 >= s.rows) {
            continue;
        }
        const Block block_a(w_a + static_cast<size_t>(b) * Block::bytes);
        const Block block_b(w_b + static_cast<size_t>(b) * Block::bytes);
        block_a.each2(block_b, [&](const half16 &a0, const half16 &a1, unsigned k0) {
#pragma unroll
            for (unsigned t = 0; t < TokTiles; t++) {
                const _Float16 *x = &xs[16U * t + lane % 16U][k0];
                const half16 bf = Joined ? b_joined_lds128(x) : b_lds128(x);
                acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
                acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
            }
        });
    }

    const float scale = effective_scale(s.scale);
    const size_t y_stride = s.y_stride != 0 ? s.y_stride : s.rows;
#pragma unroll
    for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
        for (unsigned t = 0; t < TokTiles; t++) {
            const uint32_t token = tok0 + 16U * t + lane % 16U;
#pragma unroll
            for (unsigned v = 0; v < 8; v++) {
                const uint32_t r = row0 + 16U * grp + 2U * v + lane / 16U;
                if (token < table.tokens && r < s.rows) {
                    s.y[token * y_stride + r] = acc[grp][t][v] * scale;
                }
            }
        }
    }
}

// --- 4. Fused dense SwiGLU WMMA kernel (TokTiles = 1 for WMMA16, 3/4/8 for prefill) ----------

struct swiglu_args {
    const uint8_t *gate;
    const uint8_t *up;
    const uint16_t *x16;
    float *y;
    uint16_t *y16;
    size_t x_stride;
    size_t y_stride;
    uint32_t rows;
    uint32_t k;
    uint32_t tokens;
    float gate_scale;
    float up_scale;
};

template <typename Block, unsigned TokTiles, unsigned Bk = block_weights, bool Joined = false>
__global__ __launch_bounds__(threads) void wmma_swiglu_kernel(swiglu_args a)
{
    constexpr unsigned tile_tok = 16 * TokTiles;
    constexpr unsigned xs_stride = Bk + 8;
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tok][xs_stride];

    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = blockIdx.x * swiglu_tile_rows + (threadIdx.x / wave) * 16U;
    const uint32_t row = min(row0 + lane % 16U, a.rows - 1U);
    const uint32_t tok0 = blockIdx.y * tile_tok;
    const uint32_t blocks = a.k / Bk;
    const uint8_t *wg = a.gate + static_cast<size_t>(row) * blocks * Block::bytes;
    const uint8_t *wu = a.up + static_cast<size_t>(row) * blocks * Block::bytes;

    float8 acc_g[TokTiles] = {};
    float8 acc_u[TokTiles] = {};
    dense_x_prefetch<TokTiles, Bk> next;
    next.load(a.x16, a.x_stride, a.tokens, tok0, 0);
    for (uint32_t b = 0; b < blocks; b++) {
        __syncthreads();
        next.store(a.tokens, tok0, xs);
        __syncthreads();
        next.load(a.x16, a.x_stride, a.tokens, tok0, min(b + 1U, blocks - 1U));
        if (row0 >= a.rows) {
            continue;
        }
        const Block bg(wg + static_cast<size_t>(b) * Block::bytes);
        const Block bu(wu + static_cast<size_t>(b) * Block::bytes);
        bg.each2(bu, [&](const half16 &ag, const half16 &au, unsigned k0) {
#pragma unroll
            for (unsigned t = 0; t < TokTiles; t++) {
                const _Float16 *x = &xs[16U * t + lane % 16U][k0];
                const half16 bf = Joined ? b_joined_lds128(x) : b_lds128(x);
                acc_g[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ag, bf, acc_g[t]);
                acc_u[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(au, bf, acc_u[t]);
            }
        });
    }

    const float gs = effective_scale(a.gate_scale);
    const float us = effective_scale(a.up_scale);
    auto *y16 = reinterpret_cast<_Float16 *>(a.y16);
#pragma unroll
    for (unsigned t = 0; t < TokTiles; t++) {
        const uint32_t token = tok0 + 16U * t + lane % 16U;
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const uint32_t r = row0 + 2U * v + lane / 16U;
            if (token < a.tokens && r < a.rows) {
                const float g = acc_g[t][v] * gs;
                const float u = acc_u[t][v] * us;
                const float val = (g / (1.0f + expf(-g))) * u;
                const size_t idx = token * a.y_stride + r;
                if (a.y != nullptr) {
                    a.y[idx] = val;
                }
                if (y16 != nullptr) {
                    y16[idx] = static_cast<_Float16>(val);
                }
            }
        }
    }
}

// --- Validation & dispatch helpers -----------------------------------------------------------

bool weights_aligned(const void *p, enum rf_qtype type)
{
    const auto addr = reinterpret_cast<uintptr_t>(p);
    switch (type) {
    case RF_Q4_K:
    case RF_BF16:
        return addr % 16 == 0;
    case RF_NVFP4:
        return addr % 4 == 0;
    case RF_Q6_K:
    case RF_Q8_0:
        return addr % 2 == 0;
    default:
        return false;
    }
}

bool supported_wmma_type(enum rf_qtype type)
{
    return type == RF_Q4_K || type == RF_Q6_K || type == RF_Q8_0 || type == RF_NVFP4 ||
           type == RF_BF16;
}

bool build_table(const rf_dense_segment *segments, uint32_t count, uint32_t k, uint32_t tokens,
                 size_t x_stride, uint32_t tile_rows_per_wg, enum rf_qtype type, dense_table &table,
                 uint32_t &tiles)
{
    if (segments == nullptr || count == 0 || count > RF_DENSE_MAX_SEGMENTS || tokens == 0 ||
        x_stride % 4 != 0 || (x_stride != 0 && x_stride < k)) {
        return false;
    }
    table.count = count;
    table.k = k;
    table.tokens = tokens;
    table.x_stride = x_stride != 0 ? x_stride : k;
    tiles = 0;
    for (uint32_t i = 0; i < count; i++) {
        const rf_dense_segment &s = segments[i];
        if (s.weights == nullptr || s.y == nullptr || !weights_aligned(s.weights, type) ||
            (s.y_stride != 0 && s.y_stride < s.rows)) {
            return false;
        }
        table.seg[i] = s;
        table.first_tile[i] = tiles;
        tiles += (s.rows + tile_rows_per_wg - 1U) / tile_rows_per_wg;
    }
    table.first_tile[count] = tiles;
    return true;
}

template <unsigned T>
hipError_t launch_nvfp4_matvec(const dense_table &table, uint32_t tiles, hipStream_t stream)
{
    matvec_nvfp4_segments_kernel<T><<<tiles, threads, 0, stream>>>(table);
    return hipGetLastError();
}

template <typename Block, bool Joined>
hipError_t launch_swiglu_block(const swiglu_args &a, hipStream_t stream)
{
    const uint32_t row_tiles = (a.rows + swiglu_tile_rows - 1U) / swiglu_tile_rows;
    if (a.tokens <= RF_DENSE_WMMA16_MAX_TOKENS) {
        const dim3 grid(row_tiles, 1, 1);
        wmma_swiglu_kernel<Block, 1, block_weights, Joined><<<grid, threads, 0, stream>>>(a);
    } else {
        const dim3 grid(row_tiles, (a.tokens + tile_tokens - 1U) / tile_tokens, 1);
        wmma_swiglu_kernel<Block, token_tiles, block_weights, Joined>
            <<<grid, threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

hipError_t launch_swiglu_nvfp4(const swiglu_args &a, hipStream_t stream)
{
    const uint32_t row_tiles = (a.rows + swiglu_tile_rows - 1U) / swiglu_tile_rows;
    if (a.tokens <= RF_DENSE_WMMA16_MAX_TOKENS) {
        const dim3 grid(row_tiles, 1, 1);
        wmma_swiglu_kernel<nvfp4_joined_block, 1, block_weights, true>
            <<<grid, threads, 0, stream>>>(a);
    } else if (a.tokens <= 64U) {
        const dim3 grid(row_tiles, (a.tokens + 63U) / 64U, 1);
        wmma_swiglu_kernel<nvfp4_joined_block_64, 4, RF_NVFP4_BLOCK_WEIGHTS, true>
            <<<grid, threads, 0, stream>>>(a);
    } else {
        const dim3 grid(row_tiles, (a.tokens + 127U) / 128U, 1);
        wmma_swiglu_kernel<nvfp4_joined_block_64, 8, RF_NVFP4_BLOCK_WEIGHTS, true>
            <<<grid, threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_matvec_nvfp4_segments(const rf_dense_segment *segments, uint32_t count,
                                               uint32_t k, const float *x, size_t x_stride,
                                               uint32_t tokens, hipStream_t stream)
{
    if (k == 0 || k % RF_NVFP4_BLOCK_WEIGHTS != 0 || x == nullptr || !aligned16(x) || tokens == 0 ||
        tokens > RF_DENSE_MATVEC_MAX_TOKENS) {
        return hipErrorInvalidValue;
    }
    dense_table table = {};
    uint32_t tiles = 0;
    if (!build_table(segments, count, k, tokens, x_stride, nvfp4_rows_per_wg, RF_NVFP4, table,
                     tiles)) {
        return hipErrorInvalidValue;
    }
    table.x = x;
    if (tiles == 0) {
        return hipSuccess;
    }
    switch (tokens) {
    case 1:
        return launch_nvfp4_matvec<1>(table, tiles, stream);
    case 2:
        return launch_nvfp4_matvec<2>(table, tiles, stream);
    case 3:
        return launch_nvfp4_matvec<3>(table, tiles, stream);
    case 4:
        return launch_nvfp4_matvec<4>(table, tiles, stream);
    case 5:
        return launch_nvfp4_matvec<5>(table, tiles, stream);
    case 6:
        return launch_nvfp4_matvec<6>(table, tiles, stream);
    case 7:
        return launch_nvfp4_matvec<7>(table, tiles, stream);
    case 8:
        return launch_nvfp4_matvec<8>(table, tiles, stream);
    default:
        return hipErrorInvalidValue;
    }
}

extern "C" hipError_t rf_gemm_wmma16_segments(enum rf_qtype type, const rf_dense_segment *segments,
                                              uint32_t count, uint32_t k, const uint16_t *x16,
                                              size_t x_stride, uint32_t tokens, hipStream_t stream)
{
    if (!supported_wmma_type(type) || k == 0 || k % block_weights != 0 || x16 == nullptr ||
        !aligned8(x16) || tokens == 0 || tokens > RF_DENSE_WMMA16_MAX_TOKENS) {
        return hipErrorInvalidValue;
    }
    dense_table table = {};
    uint32_t tiles = 0;
    if (!build_table(segments, count, k, tokens, x_stride, dense_tile_rows, type, table, tiles)) {
        return hipErrorInvalidValue;
    }
    table.x16 = x16;
    if (tiles == 0) {
        return hipSuccess;
    }
    if (tiles < dense_small_threshold) {
        if (!build_table(segments, count, k, tokens, x_stride, dense_small_rows, type, table,
                         tiles)) {
            return hipErrorInvalidValue;
        }
        table.x16 = x16;
        const dim3 grid(tiles, 1, 1);
        constexpr unsigned small_threads = dense_small_waves * wave;
        switch (type) {
        case RF_Q4_K:
            wmma_dense_kernel<q4_k_block, 1, block_weights, false, dense_small_waves>
                <<<grid, small_threads, 0, stream>>>(table);
            return hipGetLastError();
        case RF_Q6_K:
            wmma_dense_kernel<q6_k_block, 1, block_weights, false, dense_small_waves>
                <<<grid, small_threads, 0, stream>>>(table);
            return hipGetLastError();
        case RF_Q8_0:
            wmma_dense_kernel<q8_0_block, 1, block_weights, false, dense_small_waves>
                <<<grid, small_threads, 0, stream>>>(table);
            return hipGetLastError();
        case RF_NVFP4:
            wmma_dense_kernel<nvfp4_joined_block, 1, block_weights, true, dense_small_waves>
                <<<grid, small_threads, 0, stream>>>(table);
            return hipGetLastError();
        case RF_BF16:
            wmma_dense_kernel<bf16_block, 1, block_weights, false, dense_small_waves>
                <<<grid, small_threads, 0, stream>>>(table);
            return hipGetLastError();
        default:
            return hipErrorInvalidValue;
        }
    }
    const dim3 grid(tiles, 1, 1);
    switch (type) {
    case RF_Q4_K:
        wmma_dense_kernel<q4_k_block, 1, block_weights, false><<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    case RF_Q6_K:
        wmma_dense_kernel<q6_k_block, 1, block_weights, false><<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    case RF_Q8_0:
        wmma_dense_kernel<q8_0_block, 1, block_weights, false><<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    case RF_NVFP4:
        wmma_dense_kernel<nvfp4_joined_block, 1, block_weights, true>
            <<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    case RF_BF16:
        wmma_dense_kernel<bf16_block, 1, block_weights, false><<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    default:
        return hipErrorInvalidValue;
    }
}

extern "C" hipError_t rf_gemm_nvfp4_segments(const rf_dense_segment *segments, uint32_t count,
                                             uint32_t k, const uint16_t *x16, size_t x_stride,
                                             uint32_t tokens, hipStream_t stream)
{
    if (k == 0 || k % block_weights != 0 || x16 == nullptr || !aligned8(x16) || tokens == 0) {
        return hipErrorInvalidValue;
    }
    dense_table table = {};
    uint32_t tiles = 0;
    if (!build_table(segments, count, k, tokens, x_stride, dense_tile_rows, RF_NVFP4, table,
                     tiles)) {
        return hipErrorInvalidValue;
    }
    table.x16 = x16;
    if (tiles == 0) {
        return hipSuccess;
    }
    if (tokens <= 64U) {
        const dim3 grid(tiles, (tokens + 63U) / 64U, 1);
        wmma_dense_kernel<nvfp4_joined_block_64, 4, RF_NVFP4_BLOCK_WEIGHTS, true>
            <<<grid, threads, 0, stream>>>(table);
    } else {
        const dim3 grid(tiles, (tokens + 127U) / 128U, 1);
        wmma_dense_kernel<nvfp4_joined_block_64, 8, RF_NVFP4_BLOCK_WEIGHTS, true>
            <<<grid, threads, 0, stream>>>(table);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_gemm_swiglu(enum rf_qtype type, const uint8_t *gate, float gate_scale,
                                     const uint8_t *up, float up_scale, uint32_t rows, uint32_t k,
                                     const uint16_t *x16, size_t x_stride, uint32_t tokens,
                                     float *y, uint16_t *y16, size_t y_stride, hipStream_t stream)
{
    if (!supported_wmma_type(type) || gate == nullptr || up == nullptr || x16 == nullptr ||
        (y == nullptr && y16 == nullptr) || !weights_aligned(gate, type) ||
        !weights_aligned(up, type) || !aligned8(x16) || k == 0 || k % block_weights != 0 ||
        tokens == 0 || x_stride % 4 != 0 || (x_stride != 0 && x_stride < k) ||
        (y_stride != 0 && y_stride < rows)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    const swiglu_args a = {
        .gate = gate,
        .up = up,
        .x16 = x16,
        .y = y,
        .y16 = y16,
        .x_stride = x_stride != 0 ? x_stride : k,
        .y_stride = y_stride != 0 ? y_stride : rows,
        .rows = rows,
        .k = k,
        .tokens = tokens,
        .gate_scale = gate_scale,
        .up_scale = up_scale,
    };
    switch (type) {
    case RF_Q4_K:
        return launch_swiglu_block<q4_k_block, false>(a, stream);
    case RF_Q6_K:
        return launch_swiglu_block<q6_k_block, false>(a, stream);
    case RF_Q8_0:
        return launch_swiglu_block<q8_0_block, false>(a, stream);
    case RF_NVFP4:
        return launch_swiglu_nvfp4(a, stream);
    case RF_BF16:
        return launch_swiglu_block<bf16_block, false>(a, stream);
    default:
        return hipErrorInvalidValue;
    }
}

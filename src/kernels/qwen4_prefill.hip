// Qwen4's kernels for a prefill pass (rf_qwen4_ops.h): attention and QSA's indexer scores on
// the 16x16x16 f16 matrix instructions, the router's F32 product tiled through LDS.
//
// --- Attention ---
//
// rf_qwen4_attention_prefill: rf_qwen4_attention's result with q and the softmax weights
// rounded to f16 on the way into the products (f32 sums). Inkling's prefill attention
// (inkling_flash.hip) for head dim 256, 8 query heads a KV head, no sink or bias, and QSA's picks.
//
// A workgroup takes KV head g and 16 query tokens; wave w the 16 tokens of query head
// 8 g + w / 2 and half of the head's dims, 128 (w % 2) .. 128 (w % 2) + 127. Q and O of 16
// tokens and 256 dims in one wave would need 128 + 128 VGPRs (B fragments are held twice, once
// in each half of the wave), so a wave holds its half of each: it computes S over its dims,
// the pair exchange those through LDS and add them (lower dims first, so both get the same
// sums), and each adds P V into its half of O. It walks the keys the tokens see in tiles of
// 16, K into LDS as [key][dim] and V as [dim][key]; a tile no token of the workgroup sees
// (QSA) is skipped. S^T = K Q^T (lane l: query l % 16, keys 2 v + l / 16), then O^T += V^T P^T:
// a lane holds one query's scores, so the row max and sum take one shuffle with lane l ^ 16,
// and P^T's B fragment another 8.

#include "prim/math.h"
#include "prim/wmma_blocks.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using rf_device::wave;

constexpr unsigned dim = RF_QWEN4_PREFILL_HEAD_DIM;
constexpr unsigned dim_blocks = dim / 16;
constexpr unsigned group = RF_QWEN4_PREFILL_GROUP; // query heads per KV head
constexpr unsigned halves = 2;                     // of the dims, a wave each
constexpr unsigned half_blocks = dim_blocks / halves;
constexpr unsigned pre_tile_tokens = 16;
constexpr unsigned pre_waves = group * halves;
constexpr unsigned pre_threads = pre_waves * wave;
constexpr unsigned tile_keys = 16;
constexpr unsigned k_row = dim + 8;       // halves; padding spreads LDS banks
constexpr unsigned v_row = tile_keys + 8; // halves
constexpr unsigned pool = RF_QWEN4_KPOOL;
constexpr float no_max = -1e30f; // the running max before any key: finite, so exp(m - m) = 1

// Whether token t (of the pass) sees key j: causal, and with QSA among its picks (the
// positions of its incomplete block always).
class visibility
{
  public:
    __device__ explicit visibility(const rf_qwen4_prefill_attention_args &a)
        : pick(a.pick), stride(a.pick_stride), pos(a.pos), tokens(a.tokens), pick_from(a.pick_from)
    {
    }

    [[nodiscard]] __device__ uint32_t position(uint32_t t) const
    {
        return pos + t;
    }

    [[nodiscard]] __device__ bool sees(uint32_t t, uint32_t j) const
    {
        const uint32_t p = position(t);
        if (t >= tokens || j > p) {
            return false;
        }
        if (pick == nullptr || t < pick_from || j >= (p + 1) / pool * pool) {
            return true;
        }
        return pick[t * stride + j / pool] != 0;
    }

    // Whether t sees any key of j0 .. j0 + n - 1 (n a multiple of the pool, j0 too).
    [[nodiscard]] __device__ bool sees_any(uint32_t t, uint32_t j0, uint32_t n) const
    {
        bool any = false;
        for (uint32_t j = j0; j < j0 + n; j += pool) {
            any = any || sees(t, j);
        }
        return any;
    }

  private:
    const uint8_t *pick;
    size_t stride;
    uint32_t pos;
    uint32_t tokens;
    uint32_t pick_from;
};

__device__ inline const uint8_t *pre_kv_q4_ptr(const rf_qwen4_prefill_attention_args &a, bool is_v,
                                               uint32_t pos, unsigned g)
{
    const bool in_pfx = a.prefix_len > 0U && pos < a.prefix_len;
    const void *pfx_ptr = is_v ? a.prefix_v : a.prefix_k;
    const void *tail_ptr = is_v ? a.v_cache_q4 : a.k_cache_q4;
    const auto *base = static_cast<const uint8_t *>(in_pfx ? pfx_ptr : tail_ptr);
    const uint32_t slot = in_pfx ? pos : pos - a.prefix_len;
    return base + (static_cast<size_t>(slot) * a.kv_heads + g) * RF_QWEN4_KV_Q4_HEAD_BYTES;
}

__device__ inline const uint16_t *pre_kv_f16_ptr(const rf_qwen4_prefill_attention_args &a,
                                                 bool is_v, uint32_t pos, unsigned g)
{
    const bool in_pfx = a.prefix_len > 0U && pos < a.prefix_len;
    const void *pfx_ptr = is_v ? a.prefix_v : a.prefix_k;
    const void *tail_ptr = is_v ? a.v_cache : a.k_cache;
    const auto *base = static_cast<const uint16_t *>(in_pfx ? pfx_ptr : tail_ptr);
    const uint32_t slot = in_pfx ? pos : pos - a.prefix_len;
    return base + (static_cast<size_t>(slot) * a.kv_heads + g) * dim;
}

__device__ inline void unpack_q4_8_pre(const uint8_t *row_ptr, unsigned blk8, half4 &lo4,
                                       half4 &hi4)
{
    const uint32_t w = reinterpret_cast<const uint32_t *>(row_ptr)[blk8];
    const _Float16 sc_h = reinterpret_cast<const _Float16 *>(row_ptr + 128U)[blk8 >> 2U];
    const half2 sc{sc_h, sc_h};
    constexpr half2 bias{1032.0f16, 1032.0f16};
    const uint32_t lo = w & 0x0F0F0F0FU;
    const uint32_t hi = (w >> 4U) & 0x0F0F0F0FU;
    const half2 h0 = (plus_1024(lo, 0) - bias) * sc;
    const half2 h1 = (plus_1024(lo, 1) - bias) * sc;
    const half2 h2 = (plus_1024(hi, 0) - bias) * sc;
    const half2 h3 = (plus_1024(hi, 1) - bias) * sc;
    lo4 = half4{h0.x, h0.y, h1.x, h1.y};
    hi4 = half4{h2.x, h2.y, h3.x, h3.y};
}

// K and V of keys first .. first + tile_keys - 1 (those up to last) into LDS.
template <bool Q4>
__device__ void load_tile(const rf_qwen4_prefill_attention_args &a, unsigned g, uint32_t first,
                          uint32_t last, _Float16 (&k)[tile_keys][k_row], _Float16 (&v)[dim][v_row])
{
    constexpr unsigned pieces = dim / 8; // 16-byte pieces of a row
    for (unsigned i = threadIdx.x; i < tile_keys * pieces; i += pre_threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        if (first + r <= last) {
            if constexpr (Q4) {
                const uint8_t *kp = pre_kv_q4_ptr(a, false, first + r, g);
                const uint8_t *vp = pre_kv_q4_ptr(a, true, first + r, g);
                half4 klo = {};
                half4 khi = {};
                unpack_q4_8_pre(kp, c, klo, khi);
                *reinterpret_cast<half4 *>(&k[r][size_t{8} * c]) = klo;
                *reinterpret_cast<half4 *>(&k[r][size_t{8} * c + 4U]) = khi;
                half4 vlo = {};
                half4 vhi = {};
                unpack_q4_8_pre(vp, c, vlo, vhi);
                v[8U * c + 0U][r] = vlo.x;
                v[8U * c + 1U][r] = vlo.y;
                v[8U * c + 2U][r] = vlo.z;
                v[8U * c + 3U][r] = vlo.w;
                v[8U * c + 4U][r] = vhi.x;
                v[8U * c + 5U][r] = vhi.y;
                v[8U * c + 6U][r] = vhi.z;
                v[8U * c + 7U][r] = vhi.w;
            } else {
                const uint4 kp =
                    reinterpret_cast<const uint4 *>(pre_kv_f16_ptr(a, false, first + r, g))[c];
                const uint4 vp =
                    reinterpret_cast<const uint4 *>(pre_kv_f16_ptr(a, true, first + r, g))[c];
                *reinterpret_cast<uint4 *>(&k[r][size_t{8} * c]) = kp;
                const auto *vh = reinterpret_cast<const _Float16 *>(&vp);
#pragma unroll
                for (unsigned j = 0; j < 8; j++) {
                    v[8 * c + j][r] = vh[j];
                }
            }
        } else {
            *reinterpret_cast<uint4 *>(&k[r][size_t{8} * c]) = uint4{};
#pragma unroll
            for (unsigned j = 0; j < 8; j++) {
                v[8 * c + j][r] = static_cast<_Float16>(0.0f);
            }
        }
    }
}

// The online softmax of a lane's query over its keys, and its half of O^T (lane: dims
// 16 (b0 + b) + 2 i + l / 16).
class softmax_sum
{
  public:
    // Keys j0 + 2 i + half (i = 0..7) with logits l; partner lane l ^ 16 has the others. V^T
    // of the 16 keys from LDS, dims from 16 b0 on.
    __device__ void add(const float (&l)[8], unsigned half, unsigned lane,
                        const _Float16 (&v)[dim][v_row], unsigned b0)
    {
        float block_max = -INFINITY;
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            block_max = fmaxf(block_max, l[i]);
        }
        block_max = fmaxf(block_max, __shfl_xor(block_max, 16, wave));
        const float m_new = fmaxf(m, block_max);
        const float factor = expf(m - m_new);
        m = m_new;
        sum *= factor;
#pragma unroll
        for (unsigned b = 0; b < half_blocks; b++) {
            acc[b] *= factor;
        }
        // P^T's B fragment: query lane % 16, keys 0..15 in order
        half16 pf = {};
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const float p = expf(l[i] - m); // 0 where masked
            sum += p;
            const float other = __shfl_xor(p, 16, wave);
            pf[2 * i] = static_cast<_Float16>(half == 0 ? p : other);
            pf[2 * i + 1] = static_cast<_Float16>(half == 0 ? other : p);
        }
#pragma unroll
        for (unsigned b = 0; b < half_blocks; b++) {
            const half16 vf =
                *reinterpret_cast<const half16 *>(&v[size_t{16} * (b0 + b) + lane % 16][0]);
            acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
        }
    }

    // out at (token, head) row `at`, dims from 16 b0 on.
    __device__ void write(float *out, size_t at, unsigned half, unsigned b0) const
    {
        const float total = sum + __shfl_xor(sum, 16, wave);
#pragma unroll
        for (unsigned b = 0; b < half_blocks; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                out[at * dim + size_t{16} * (b0 + b) + size_t{2} * i + half] = acc[b][i] / total;
            }
        }
    }

  private:
    float8 acc[half_blocks] = {};
    float m = no_max;
    float sum = 0.0f;
};

template <bool Q4>
__global__
__launch_bounds__(pre_threads) void attention_prefill_kernel(rf_qwen4_prefill_attention_args a)
{
    __shared__ _Float16 k[tile_keys][k_row];
    __shared__ _Float16 v[dim][v_row];
    __shared__ float8 part[pre_waves][wave]; // each wave's S over its dims

    const visibility vis(a);
    const unsigned g = blockIdx.x;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned head = g * group + w / halves;
    const unsigned b0 = half_blocks * (w % halves); // the wave's dims from 16 b0 on
    const uint32_t t0 = blockIdx.y * pre_tile_tokens;
    const uint32_t t = t0 + lane % 16; // the lane's query
    const uint32_t last_t = min(t0 + pre_tile_tokens, a.tokens) - 1;
    const uint32_t last = vis.position(last_t); // the last key any query here sees

    // Q^T's B fragments over the wave's dims: query lane % 16, dims 16 (b0 + c) + 0..15
    half16 q[half_blocks];
    {
        const float *qp =
            a.q + (static_cast<size_t>(min(t, last_t)) * a.heads + head) * dim + size_t{16} * b0;
#pragma unroll
        for (unsigned c = 0; c < half_blocks; c++) {
#pragma unroll
            for (unsigned i = 0; i < 16; i++) {
                q[c][i] = static_cast<_Float16>(qp[size_t{16} * c + i]);
            }
        }
    }
    softmax_sum out;
    for (uint32_t j0 = 0; j0 <= last; j0 += tile_keys) {
        // thread: (token, block of the tile); is the tile seen at all?
        constexpr unsigned blocks = tile_keys / pool;
        const bool seen =
            threadIdx.x < pre_tile_tokens * blocks &&
            vis.sees_any(t0 + threadIdx.x / blocks, j0 + pool * (threadIdx.x % blocks), pool);
        // also: the last tile's K, V and S are read
        if (__syncthreads_or(static_cast<int>(seen)) == 0) {
            continue;
        }
        load_tile<Q4>(a, g, j0, last, k, v);
        __syncthreads();
        // S^T = K Q^T over the wave's dims; lane: keys j0 + 2 i + half
        float8 s = {};
#pragma unroll
        for (unsigned c = 0; c < half_blocks; c++) {
            const half16 kf =
                *reinterpret_cast<const half16 *>(&k[lane % 16][size_t{16} * (b0 + c)]);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q[c], s);
        }
        part[w][lane] = s;
        __syncthreads();
        const size_t pair = size_t{w / halves} * halves; // the pair's first wave
        const float8 lower = part[pair][lane];
        const float8 upper = part[pair + 1][lane];
        float l[8];
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const uint32_t j = j0 + 2 * i + half;
            l[i] = vis.sees(t, j) ? (lower[i] + upper[i]) * a.scale : -INFINITY;
        }
        out.add(l, half, lane, v, b0);
    }
    if (t < a.tokens) {
        out.write(a.out, static_cast<size_t>(t) * a.heads + head, half, b0);
    }
}

// --- QSA's indexer scores -------------------------------------------------------------------
//
// S^T = K Q^T with A 16 pooled keys (blocks) and B's 16 columns 4 tokens x 4 heads: lane l
// holds column l % 16 (token (l % 16) / 4, head l % 4) of blocks 2 i + l / 16, so a block's
// score for a token, sum over heads of max(dot, 0) x weight, takes two shuffles. A workgroup
// takes 32 tokens (4 a wave) and 256 blocks; each wave reads the keys' fragments itself (the
// 8 share them through the caches).

constexpr unsigned idx_dim = RF_QWEN4_PREFILL_INDEX_DIM;
constexpr unsigned idx_heads = 4;
constexpr unsigned idx_wave_tokens = 16 / idx_heads;
constexpr unsigned idx_waves = 8;
constexpr unsigned idx_threads = idx_waves * wave;
constexpr unsigned idx_tokens = idx_waves * idx_wave_tokens;
constexpr unsigned idx_blocks = 256;

template <bool Int8>
__device__ inline float8 idx_pre_wmma_tile(const rf_qwen4_index_args &a, uint32_t blk,
                                           const half16 (&q)[idx_dim / 16], float &lane_scale)
{
    const bool in_pfx = a.prefix_blocks > 0U && blk < a.prefix_blocks;
    const size_t slot = in_pfx ? blk : blk - a.prefix_blocks;
    float8 s = {};
    if constexpr (Int8) {
        const auto *kbase = static_cast<const int8_t *>(
            in_pfx ? a.prefix_keys : static_cast<const void *>(a.keys_i8));
        const float *sbase = in_pfx ? a.prefix_key_scales : a.key_scales;
        const int8_t *key = kbase + slot * idx_dim;
        lane_scale = sbase[slot];
#pragma unroll
        for (unsigned c = 0; c < idx_dim / 16; c++) {
            const uint4 kw = *reinterpret_cast<const uint4 *>(key + size_t{16} * c);
            const uint32_t ws[4] = {kw.x, kw.y, kw.z, kw.w};
            half16 kf = {};
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const uint32_t pack = ws[j];
                kf[j * 4 + 0] = static_cast<_Float16>(static_cast<int8_t>(pack & 0xFFU));
                kf[j * 4 + 1] = static_cast<_Float16>(static_cast<int8_t>((pack >> 8U) & 0xFFU));
                kf[j * 4 + 2] = static_cast<_Float16>(static_cast<int8_t>((pack >> 16U) & 0xFFU));
                kf[j * 4 + 3] = static_cast<_Float16>(static_cast<int8_t>(pack >> 24U));
            }
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q[c], s);
        }
    } else {
        lane_scale = 1.0f;
        const auto *kbase = static_cast<const uint16_t *>(
            in_pfx ? a.prefix_keys : static_cast<const void *>(a.keys));
        const uint16_t *key = kbase + slot * idx_dim;
#pragma unroll
        for (unsigned c = 0; c < idx_dim / 16; c++) {
            const half16 kf = *reinterpret_cast<const half16 *>(key + size_t{16} * c);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q[c], s);
        }
    }
    return s;
}

template <bool Int8>
__global__ __launch_bounds__(idx_threads) void index_score_prefill_kernel(rf_qwen4_index_args a)
{
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned col = lane % 16;
    const uint32_t t = blockIdx.y * idx_tokens + w * idx_wave_tokens + col / idx_heads;
    const uint32_t n_last = (a.pos + a.tokens) / pool; // the blocks the last token sees
    const uint32_t n_vis = (a.pos + t + 1) / pool;     // and this lane's
    half16 q[idx_dim / 16];
    {
        const float *qp =
            a.q +
            (static_cast<size_t>(min(t, a.tokens - 1)) * idx_heads + col % idx_heads) * idx_dim;
#pragma unroll
        for (unsigned c = 0; c < idx_dim / 16; c++) {
#pragma unroll
            for (unsigned i = 0; i < 16; i++) {
                q[c][i] = static_cast<_Float16>(qp[size_t{16} * c + i]);
            }
        }
    }
    const uint32_t first = blockIdx.x * idx_blocks;
    for (uint32_t b0 = first; b0 < min(first + idx_blocks, n_last); b0 += 16) {
        const uint32_t blk = min(b0 + col, n_last - 1);
        float lane_scale = 1.0f;
        const float8 s = idx_pre_wmma_tile<Int8>(a, blk, q, lane_scale);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const float ks =
                Int8 ? __shfl(lane_scale, static_cast<int>(2U * i + half), wave) : 1.0f;
            float score = fmaxf(s[i], 0.0f) * (a.weight * ks);
            score += __shfl_xor(score, 1, wave);
            score += __shfl_xor(score, 2, wave);
            const uint32_t b = b0 + 2 * i + half;
            if (col % idx_heads == 0 && t < a.tokens && b < n_vis) {
                a.score[t * a.score_stride + b] = score;
            }
        }
    }
}

} // namespace

extern "C" hipError_t rf_qwen4_attention_prefill(const rf_qwen4_prefill_attention_args *args,
                                                 hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const rf_qwen4_prefill_attention_args &a = *args;
    const bool use_q4 = a.k_cache_q4 != nullptr || a.v_cache_q4 != nullptr;
    if (a.q == nullptr || a.out == nullptr || a.kv_heads == 0 || a.heads != group * a.kv_heads ||
        (use_q4 && (a.k_cache_q4 == nullptr || a.v_cache_q4 == nullptr)) ||
        (!use_q4 && (a.k_cache == nullptr || a.v_cache == nullptr)) ||
        (a.prefix_len > 0U && (a.prefix_k == nullptr || a.prefix_v == nullptr)) ||
        (a.pick != nullptr && a.pick_stride < (static_cast<size_t>(a.pos) + a.tokens) / pool)) {
        return hipErrorInvalidValue;
    }
    if (a.tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(a.kv_heads, (a.tokens + pre_tile_tokens - 1) / pre_tile_tokens);
    if (use_q4) {
        attention_prefill_kernel<true><<<grid, pre_threads, 0, stream>>>(a);
    } else {
        attention_prefill_kernel<false><<<grid, pre_threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_score_prefill(const rf_qwen4_index_args *args,
                                                   hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const rf_qwen4_index_args &a = *args;
    const bool use_i8 = a.keys_i8 != nullptr || a.key_scales != nullptr;
    if (a.q == nullptr || a.score == nullptr || a.heads != idx_heads || a.dim != idx_dim ||
        (use_i8 && (a.keys_i8 == nullptr || a.key_scales == nullptr)) ||
        (!use_i8 && a.keys == nullptr) ||
        (a.prefix_blocks > 0U &&
         (a.prefix_keys == nullptr || (use_i8 && a.prefix_key_scales == nullptr))) ||
        a.score_stride < (static_cast<size_t>(a.pos) + a.tokens) / pool) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_last = (a.pos + a.tokens) / pool;
    if (a.tokens == 0 || n_last == 0) {
        return hipSuccess;
    }
    const dim3 grid((n_last + idx_blocks - 1) / idx_blocks,
                    (a.tokens + idx_tokens - 1) / idx_tokens);
    if (use_i8) {
        index_score_prefill_kernel<true><<<grid, idx_threads, 0, stream>>>(a);
    } else {
        index_score_prefill_kernel<false><<<grid, idx_threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

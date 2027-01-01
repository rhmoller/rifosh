// NemoChonk's attention (rf_nemochonk_ops.h): MQA, every query head on the one KV head.
//
// rf_nemochonk_attention, for decoding and batches, in f32: a token's positions are split into
// up to `attention_splits` runs of whole tiles of `tile` positions, by its own count of
// positions alone, so a token gets the same bits in any pass. A workgroup takes one run of
// one token, all its heads: its waves score the tile's positions for every head at once (a
// lane holds 8 of a key's dims and 8 of each head's q), then wave w runs the online softmax
// and the weighted sum of V for heads w and w + 8, V staged in LDS. It writes each head's
// unnormalized sum, its max and its total; a second kernel merges a token's runs in order.
//
// rf_nemochonk_attention_prefill, for a prefill pass: on the 16x16x16 f16 matrix instructions,
// with q and the softmax weights rounded to f16 on the way into the products (f32 sums), as
// kernels/inkling_flash.hip. A workgroup takes `heads_a_group` query heads of 16 tokens, a
// wave a head; the waves share the keys: K into LDS as [key][dim] and V as [dim][key], 16 keys
// at a time. Per 16 keys a wave computes S^T = K Q^T (lane l: query l % 16, keys 2 i + l / 16),
// then O^T += V^T P^T: in that layout a lane holds one query's scores, so the row max and sum
// take one shuffle with lane l ^ 16, and P^T's B fragment (lane l % 16: query l % 16, its 16
// keys) another 8. Not batch invariant: for prefill only.

#include "prim/math.h"
#include "prim/reduce.h"
#include "prim/wmma_blocks.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

// --- decoding and batches --------------------------------------------------------------------

constexpr unsigned tile = RF_NEMOCHONK_ATTENTION_TILE;
constexpr unsigned heads_max = RF_NEMOCHONK_ATTENTION_HEADS_MAX;
constexpr unsigned dim_max = RF_NEMOCHONK_ATTENTION_DIM_MAX;
constexpr unsigned per_lane = 8; // dims a lane holds
static_assert(dim_max == wave * per_lane && tile == 2 * wave && heads_max == 2 * waves_per_group);

// How a token's positions split into runs: `per` tiles a run, `runs` runs.
struct split {
    uint32_t tiles;
    uint32_t per;
    uint32_t runs;
};

__host__ __device__ split split_of(uint32_t positions)
{
    const uint32_t tiles = (positions + tile - 1) / tile;
    const uint32_t limit = RF_NEMOCHONK_ATTENTION_SPLITS;
    const uint32_t per = (tiles + limit - 1) / limit;
    return {tiles, per, (tiles + per - 1) / per};
}

// Each of a lane's 16 sums (one a head) summed over the wave: lanes 2 h and 2 h + 1 get head
// h's. Halving the values with each exchange: 16 shuffles where 16 wave sums take 80.
__device__ float heads_sum(float (&d)[heads_max], unsigned lane)
{
#pragma unroll
    for (unsigned half = heads_max / 2, mask = wave / 2; half > 0; half /= 2, mask /= 2) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (unsigned j = 0; j < half; j++) {
            const float send = upper ? d[j] : d[j + half];
            const float keep = upper ? d[j + half] : d[j];
            d[j] = keep + __shfl_xor(send, static_cast<int>(mask), static_cast<int>(wave));
        }
    }
    return d[0] + __shfl_xor(d[0], 1, static_cast<int>(wave));
}

// 8 halves as floats.
__device__ void unpack(uint4 bits, float (&x)[per_lane])
{
    const auto *h = reinterpret_cast<const _Float16 *>(&bits);
#pragma unroll
    for (unsigned i = 0; i < per_lane; i++) {
        x[i] = static_cast<float>(h[i]);
    }
}

struct split_lds {
    float scores[heads_max][tile];
    uint4 v[tile][dim_max / per_lane];
};

__device__ float lane_value(float x, uint32_t lane)
{
    return __builtin_bit_cast(
        float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), static_cast<int>(lane)));
}

// A wave's online softmax and weighted sum of V for one head: lane l holds dims 8 l .. 8 l + 7.
class head_sum
{
  public:
    // The tile's n scores (n at least 1) into weights; the sum so far rescaled.
    __device__ void weigh(const float (&scores)[tile], uint32_t n, unsigned lane)
    {
        const float x0 = lane < n ? scores[lane] : -INFINITY;
        const float x1 = lane + wave < n ? scores[lane + wave] : -INFINITY;
        const float next = fmaxf(most, wave_max(fmaxf(x0, x1)));
        const float factor = expf(most - next); // 0 on the first tile
        most = next;
        p0 = expf(x0 - next);
        p1 = expf(x1 - next);
        total = total * factor + wave_sum(p0 + p1);
#pragma unroll
        for (unsigned i = 0; i < per_lane; i++) {
            acc[i] *= factor;
        }
    }

    // The weight of the tile's position j (the same in every lane).
    __device__ float weight(uint32_t j) const
    {
        return j < wave ? lane_value(p0, j) : lane_value(p1, j - wave);
    }

    __device__ void add(float p, const float (&value)[per_lane])
    {
#pragma unroll
        for (unsigned i = 0; i < per_lane; i++) {
            acc[i] = fmaf(p, value[i], acc[i]);
        }
    }

    // The sums at `at` (dim of them), then the max and the total.
    __device__ void write(float *at, uint32_t dim, unsigned lane, bool live) const
    {
        if (live) {
#pragma unroll
            for (unsigned i = 0; i < per_lane; i++) {
                at[per_lane * lane + i] = acc[i];
            }
        }
        if (lane == 0) {
            at[dim] = most;
            at[dim + 1] = total;
        }
    }

  private:
    float most = -INFINITY;
    float total = 0.0f;
    float acc[per_lane] = {};
    float p0 = 0.0f; // the tile's weights: position lane, and lane + 32
    float p1 = 0.0f;
};

// A lane's 8 dims of each head's q of the token (zeros past heads and dim).
__device__ void load_query(const float *q, uint32_t heads, uint32_t dim, unsigned lane, bool live,
                           float (&query)[heads_max][per_lane])
{
#pragma unroll
    for (unsigned h = 0; h < heads_max; h++) {
        float4 a = {};
        float4 b = {};
        if (h < heads && live) {
            const float *at = q + size_t{h} * dim + size_t{per_lane} * lane;
            a = *reinterpret_cast<const float4 *>(at);
            b = *reinterpret_cast<const float4 *>(at + 4);
        }
        query[h][0] = a.x;
        query[h][1] = a.y;
        query[h][2] = a.z;
        query[h][3] = a.w;
        query[h][4] = b.x;
        query[h][5] = b.y;
        query[h][6] = b.z;
        query[h][7] = b.w;
    }
}

// The tile's n values (from position p0) into LDS, and its scores for every head, wave w the
// positions w + 8 i.
__device__ void score_tile(const uint16_t *k, const uint16_t *v, uint32_t p0, uint32_t n,
                           uint32_t heads, uint32_t dim, float scale,
                           const float (&query)[heads_max][per_lane], split_lds &s)
{
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const uint32_t pieces = dim / per_lane; // a row's 16-byte pieces
    for (uint32_t i = threadIdx.x; i < n * pieces; i += threads) {
        const uint32_t r = i / pieces;
        const uint32_t c = i % pieces;
        s.v[r][c] = *reinterpret_cast<const uint4 *>(v + static_cast<size_t>(p0 + r) * dim +
                                                     size_t{per_lane} * c);
    }
    for (uint32_t j = w; j < n; j += waves_per_group) {
        float key[per_lane] = {};
        if (lane < pieces) {
            unpack(*reinterpret_cast<const uint4 *>(k + static_cast<size_t>(p0 + j) * dim +
                                                    size_t{per_lane} * lane),
                   key);
        }
        float dots[heads_max];
#pragma unroll
        for (unsigned h = 0; h < heads_max; h++) {
            float d = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < per_lane; i++) {
                d = fmaf(query[h][i], key[i], d);
            }
            dots[h] = d;
        }
        const float dot = heads_sum(dots, lane);
        const unsigned h = lane / 2;
        if (lane % 2 == 0 && h < heads) {
            s.scores[h][j] = dot * scale;
        }
    }
}

// The wave's heads w and w + 8 (those below heads) over the tile's n scored positions.
__device__ void sum_tile(const split_lds &s, uint32_t n, uint32_t heads, bool live,
                         head_sum (&sums)[2])
{
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
#pragma unroll
    for (unsigned a = 0; a < 2; a++) {
        if (w + a * waves_per_group < heads) {
            sums[a].weigh(s.scores[w + a * waves_per_group], n, lane);
        }
    }
    for (uint32_t j = 0; j < n; j++) {
        float value[per_lane] = {};
        if (live) {
            unpack(s.v[j][lane], value);
        }
#pragma unroll
        for (unsigned a = 0; a < 2; a++) {
            if (w + a * waves_per_group < heads) {
                sums[a].add(sums[a].weight(j), value);
            }
        }
    }
}

// Workgroup (run, token): run blockIdx.x of token blockIdx.y, which sees seen + blockIdx.y
// positions. part: a (token, run, head)'s dim sums, then its max and total.
__global__ __launch_bounds__(threads) void attention_split_kernel(const float *q, const uint16_t *k,
                                                                  const uint16_t *v, uint32_t seen,
                                                                  uint32_t heads, uint32_t dim,
                                                                  float scale, float *part)
{
    __shared__ split_lds s;
    const uint32_t token = blockIdx.y;
    const split sp = split_of(seen + token);
    if (blockIdx.x >= sp.runs) {
        return;
    }
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const bool live = lane < dim / per_lane;
    float query[heads_max][per_lane];
    load_query(q + static_cast<size_t>(token) * heads * dim, heads, dim, lane, live, query);
    head_sum sums[2];
    const uint32_t first = blockIdx.x * sp.per;
    const uint32_t end = min(first + sp.per, sp.tiles);
    for (uint32_t t = first; t < end; t++) {
        const uint32_t p0 = t * tile;
        const uint32_t n = min(tile, seen + token - p0);
        score_tile(k, v, p0, n, heads, dim, scale, query, s);
        __syncthreads();
        sum_tile(s, n, heads, live, sums);
        __syncthreads(); // the next tile's scores and values go where these were
    }
    const size_t part_row =
        (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS + blockIdx.x) * heads;
#pragma unroll
    for (unsigned a = 0; a < 2; a++) {
        const unsigned h = w + a * waves_per_group;
        if (h < heads) {
            sums[a].write(part + (part_row + h) * (dim + 2), dim, lane, live);
        }
    }
}

// 8 signed bytes as floats.
__device__ void unpack_i8(uint2 bits, float (&x)[per_lane])
{
    const auto *b = reinterpret_cast<const int8_t *>(&bits);
#pragma unroll
    for (unsigned i = 0; i < per_lane; i++) {
        x[i] = static_cast<float>(b[i]);
    }
}

__device__ float group_max_abs(float x)
{
    __shared__ float wmax[waves_per_group];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    float m = wave_max(fabsf(x));
    if (lane == 0U) {
        wmax[w] = m;
    }
    __syncthreads();
    if (w == 0U) {
        const float v = lane < waves_per_group ? wmax[lane] : 0.0f;
        m = wave_max(v);
        if (lane == 0U) {
            wmax[0] = m;
        }
    }
    __syncthreads();
    return wmax[0];
}

__device__ inline uint32_t quant_q4_nibble(float v, float inv_sc)
{
    const float q = fminf(fmaxf(rintf(v * inv_sc), -7.0f), 7.0f);
    return static_cast<uint32_t>(static_cast<int32_t>(q) + 8);
}

// Packs 256 elements (one per thread across 8 waves of 32 lanes) into 144 bytes:
// 32 uint32s of 8 nibbles (bytes 0..127) + 8 FP16 per-32 scales (bytes 128..143).
__device__ inline void store_q4_row_256(float val, uint8_t *dst)
{
    const unsigned g = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const float m = wave_max(fabsf(val));
    const _Float16 sc_h = static_cast<_Float16>(m * (1.0f / 7.0f));
    const float sc_f = static_cast<float>(sc_h);
    const float inv = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
    const uint32_t q = quant_q4_nibble(val, inv);
    const uint32_t q_hi = __shfl_xor(q, 4, wave);
    const uint32_t b0 = q | (q_hi << 4U);
    const uint32_t b1 = __shfl_xor(b0, 1, wave);
    const uint32_t b2 = __shfl_xor(b0, 2, wave);
    const uint32_t b3 = __shfl_xor(b1, 2, wave);
    if ((lane & 7U) == 0U) {
        reinterpret_cast<uint32_t *>(dst)[g * 4U + (lane >> 3U)] =
            b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
    }
    if (lane == 0U) {
        reinterpret_cast<_Float16 *>(dst + 128U)[g] = sc_h;
    }
}

__device__ inline void store_idx_i8_row(const rf_nemochonk_kv_store_args &a, size_t t, unsigned i,
                                        bool in_idx, float r)
{
    const float max_abs = group_max_abs(in_idx ? r : 0.0f);
    const float k_scale = max_abs * (1.0f / 127.0f);
    const float inv_scale = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
    if (in_idx) {
        int q = static_cast<int>(rintf(r * inv_scale));
        q = q > 127 ? 127 : q;
        q = q < -127 ? -127 : q;
        a.idx_i8_dst[t * a.idx_dim + i] = static_cast<int8_t>(q);
    }
    if (i == 0U) {
        a.idx_scale_dst[t] = k_scale;
    }
}

__global__ __launch_bounds__(threads) void kv_store_kernel(rf_nemochonk_kv_store_args a)
{
    const size_t t = blockIdx.x;
    const unsigned i = threadIdx.x;
    const size_t src = t * 2U * a.dim + i;
    const float kv_k = i < a.dim ? a.k[src] : 0.0f;
    const float kv_v = i < a.dim ? a.v[src] : 0.0f;
    if (a.k_dst != nullptr && i < a.dim) {
        const size_t dst = t * a.dim + i;
        a.k_dst[dst] = float_to_half_bits(kv_k);
        a.v_dst[dst] = float_to_half_bits(kv_v);
    }
    if (a.k_q4_dst != nullptr) {
        const size_t qoff = t * static_cast<size_t>(RF_NEMOCHONK_KV_Q4_ROW_BYTES);
        store_q4_row_256(kv_k, a.k_q4_dst + qoff);
        store_q4_row_256(kv_v, a.v_q4_dst + qoff);
    }
    const size_t idx_at = t * a.idx_dim;
    const bool in_idx = i < a.idx_dim;
    const float v = in_idx ? a.idx_k[idx_at + i] : 0.0f;
    pair_sum sum[1] = {};
    sum[0] = add_term(sum[0], v);
    group_sum_each(sum);
    const float mean = divide(sum[0], static_cast<float>(a.idx_dim));
    const float d = in_idx ? v - mean : 0.0f;
    pair_sum sq[1] = {};
    sq[0] = add_square(sq[0], d);
    group_sum_each(sq);
    const float scale = 1.0f / sqrtf(divide(sq[0], static_cast<float>(a.idx_dim)) + a.norm_eps);
    float r = 0.0f;
    if (in_idx) {
        r = d * scale;
        if (a.idx_norm != nullptr) {
            r *= a.idx_norm[i];
        }
        if (a.idx_bias != nullptr) {
            r += a.idx_bias[i];
        }
        if (a.idx_dst != nullptr) {
            a.idx_dst[idx_at + i] = float_to_half_bits(r);
        }
    }
    if (a.idx_i8_dst != nullptr) {
        store_idx_i8_row(a, t, i, in_idx, r);
    }
}

// Workgroup (head, token): the token's runs merged in order, thread d its dim d.
__global__ __launch_bounds__(threads) void attention_merge_kernel(const float *part, uint32_t seen,
                                                                  uint32_t dim, float *out)
{
    const uint32_t heads = gridDim.x;
    const uint32_t token = blockIdx.y;
    const split sp = split_of(seen + token);
    const size_t stride = static_cast<size_t>(heads) * (dim + 2);
    const float *at =
        part + (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS * heads + blockIdx.x) *
                   (dim + 2);
    float most = -INFINITY;
    for (uint32_t r = 0; r < sp.runs; r++) {
        most = fmaxf(most, at[r * stride + dim]);
    }
    if (threadIdx.x >= dim) {
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint32_t r = 0; r < sp.runs; r++) {
        const float *run = at + r * stride;
        const float factor = expf(run[dim] - most);
        total = fmaf(factor, run[dim + 1], total);
        acc = fmaf(factor, run[threadIdx.x], acc);
    }
    out[(static_cast<size_t>(token) * heads + blockIdx.x) * dim + threadIdx.x] = acc / total;
}

// --- prefill ---------------------------------------------------------------------------------

using half8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ inline half16 b_vec128(const _Float16 *x)
{
    const half8 lo = *reinterpret_cast<const half8 *>(x);
    const half8 hi = *reinterpret_cast<const half8 *>(x + 8U);
    return half16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                  hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

constexpr unsigned flash_dim = RF_NEMOCHONK_ATTENTION_PREFILL_DIM;
constexpr unsigned heads_a_group = 4; // waves
constexpr unsigned flash_threads = heads_a_group * wave;
constexpr unsigned tile_keys = 16;
constexpr unsigned row = flash_dim + 8;   // halves; padding spreads LDS banks
constexpr unsigned v_row = tile_keys + 8; // halves
static_assert(flash_dim % 16 == 0);

struct flash_lds {
    _Float16 q[heads_a_group][16][row];
    _Float16 k[tile_keys][row];
    _Float16 v[flash_dim][v_row];
};

// The wave's head's q of tokens t0 .. t0 + 15 (those below tokens) into LDS, as f16.
__device__ void load_queries(const float *q, uint32_t heads, unsigned head, uint32_t t0,
                             uint32_t tokens, _Float16 (&qs)[16][row])
{
    const unsigned lane = threadIdx.x % wave;
    for (unsigned i = lane; i < 16 * flash_dim / 4; i += wave) {
        const unsigned t = i / (flash_dim / 4);
        const unsigned c = 4 * (i % (flash_dim / 4));
        float4 x = {};
        if (t0 + t < tokens) {
            x = *reinterpret_cast<const float4 *>(
                q + (static_cast<size_t>(t0 + t) * heads + head) * flash_dim + c);
        }
        qs[t][c] = static_cast<_Float16>(x.x);
        qs[t][c + 1] = static_cast<_Float16>(x.y);
        qs[t][c + 2] = static_cast<_Float16>(x.z);
        qs[t][c + 3] = static_cast<_Float16>(x.w);
    }
}

// K and V of keys first .. first + tile_keys - 1 (those up to last) into LDS.
__device__ void load_keys(const uint16_t *k, const uint16_t *v, uint32_t first, uint32_t last,
                          flash_lds &s)
{
    constexpr unsigned pieces = flash_dim / 8; // 16-byte pieces of a row
    for (unsigned i = threadIdx.x; i < tile_keys * pieces; i += flash_threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        uint4 kp = {};
        uint4 vp = {};
        if (first + r <= last) {
            const size_t at = static_cast<size_t>(first + r) * flash_dim + size_t{8} * c;
            kp = *reinterpret_cast<const uint4 *>(k + at);
            vp = *reinterpret_cast<const uint4 *>(v + at);
        }
        *reinterpret_cast<uint4 *>(&s.k[r][size_t{8} * c]) = kp;
        const auto *vh = reinterpret_cast<const _Float16 *>(&vp);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            s.v[8 * c + j][r] = vh[j];
        }
    }
}

// The online softmax of a lane's query over its keys, and O^T (lane: dims 16 b + 2 i + l / 16).
class softmax_sum
{
  public:
    // Keys j0 + 2 i + half (i = 0..7) with logits l (-inf where unseen); partner lane l ^ 16
    // has the others. Key 0, which every query sees, comes first: m is finite after it.
    __device__ __forceinline__ void add(const float (&l)[8], unsigned half, unsigned lane,
                                        const _Float16 (&v)[flash_dim][v_row])
    {
        float block_max = -INFINITY;
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            block_max = fmaxf(block_max, l[i]);
        }
        block_max = fmaxf(block_max, __shfl_xor(block_max, 16, wave));
        const float m_new = fmaxf(m, block_max);
        const float factor = expf(m - m_new); // 0 on the first block (m -inf)
        m = m_new;
        sum *= factor;
#pragma unroll
        for (unsigned b = 0; b < flash_dim / 16; b++) {
            acc[b] *= factor;
        }
        half16 pf = {}; // P^T's B fragment: query lane % 16, keys 0..15 in order
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const float p = expf(l[i] - m); // 0 where unseen
            sum += p;
            const float other = __shfl_xor(p, 16, wave);
            pf[2 * i] = static_cast<_Float16>(half == 0 ? p : other);
            pf[2 * i + 1] = static_cast<_Float16>(half == 0 ? other : p);
        }
#pragma unroll
        for (unsigned b = 0; b < flash_dim / 16; b++) {
            const half16 vf = *reinterpret_cast<const half16 *>(&v[size_t{16} * b + lane % 16][0]);
            acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
            if ((b & 3U) == 3U) {
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    // out of query (t, head), if t is one of the pass's tokens.
    __device__ __forceinline__ void write(float *out, size_t at, bool live, unsigned half) const
    {
        const float total = sum + __shfl_xor(sum, 16, wave);
        if (!live) {
            return;
        }
#pragma unroll
        for (unsigned b = 0; b < flash_dim / 16; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                out[at * flash_dim + size_t{16} * b + size_t{2} * i + half] = acc[b][i] / total;
            }
        }
    }

    __device__ float row_max() const
    {
        return m;
    }

    __device__ float row_sum() const
    {
        return sum + __shfl_xor(sum, 16, wave);
    }

    __device__ __forceinline__ void store_heads(float (&dst)[4][flash_dim], unsigned h0,
                                                unsigned lane) const
    {
        const unsigned h = lane % 16;
        const unsigned half = lane / 16;
        if (h < h0 || h >= h0 + 4) {
            return;
        }
        float *row_out = dst[h - h0];
#pragma unroll
        for (unsigned b = 0; b < flash_dim / 16; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                row_out[size_t{16} * b + size_t{2} * i + half] = acc[b][i];
            }
        }
    }

  private:
    float8 acc[flash_dim / 16] = {};
    float m = -INFINITY;
    float sum = 0.0f;
};

// Workgroup (head group, token tile): heads 4 g .. 4 g + 3 of tokens 16 y .. 16 y + 15; token
// t sees keys 0 .. seen - 1 + t.
__global__ __launch_bounds__(flash_threads) void attention_prefill_kernel(
    const float *q, const uint16_t *k, const uint16_t *v, uint32_t seen, uint32_t heads,
    uint32_t tokens, float scale, float *out)
{
    __shared__ flash_lds s;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned head = blockIdx.x * heads_a_group + w;
    const uint32_t t0 = blockIdx.y * 16;
    const uint32_t last_t = min(t0 + 15, tokens - 1);
    // a lane past the pass's tokens stands in for its last, and writes nothing
    const uint32_t t = min(t0 + lane % 16, last_t);
    const uint32_t pos = seen - 1 + t; // the last key query t sees
    const uint32_t tile_last = seen - 1 + last_t;
    load_queries(q, heads, head, t0, tokens, s.q[w]);
    softmax_sum o;
    for (uint32_t first = 0; first <= tile_last; first += tile_keys) {
        __syncthreads(); // the last tile's readers are done (and the queries are in)
        load_keys(k, v, first, tile_last, s);
        __syncthreads();
        // S^T = K Q^T; lane: keys first + 2 i + half
        float8 sc = {};
#pragma unroll
        for (unsigned c = 0; c < flash_dim / 16; c++) {
            const half16 kf = *reinterpret_cast<const half16 *>(&s.k[lane % 16][size_t{16} * c]);
            const half16 qf = *reinterpret_cast<const half16 *>(&s.q[w][lane % 16][size_t{16} * c]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc);
        }
        float l[8];
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            l[i] = first + 2 * i + half <= pos ? sc[i] * scale : -INFINITY;
        }
        o.add(l, half, lane, s.v);
    }
    o.write(out, static_cast<size_t>(t) * heads + head, t0 + lane % 16 < tokens, half);
}

bool aligned(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// --- DSA lightning indexer and sparse MQA attention ------------------------------------------

constexpr unsigned idx_threads = 256;
constexpr unsigned idx_lanes_per_key = 16; // 16 lanes * 8 halves = 128 dims (100% coalesced)
constexpr unsigned idx_keys_per_step = idx_threads / idx_lanes_per_key; // 16 keys/step
constexpr unsigned idx_key_steps = 4;                                   // 64 keys/WG
constexpr unsigned idx_keys_per_group = idx_keys_per_step * idx_key_steps;
constexpr unsigned idx_t_tile = 8; // 16 KiB LDS: single idx_k pass for T = 1..8 Tree-MTP
constexpr unsigned idx_q_max = RF_NEMOCHONK_INDEXER_HEADS_MAX * RF_NEMOCHONK_INDEXER_DIM_MAX;

__device__ float index_score_heads(const float *qt, const float *wt, const float kv[8],
                                   uint32_t heads, uint32_t dim, unsigned words, unsigned lane16)
{
    float score = 0.0f;
    for (unsigned h = 0; h < heads; h++) {
        float dot = 0.0f;
        if (lane16 < words) {
            const float *qh = qt + static_cast<size_t>(h) * dim + static_cast<size_t>(lane16) * 8;
            const float4 a = *reinterpret_cast<const float4 *>(qh);
            const float4 b = *reinterpret_cast<const float4 *>(qh + 4);
            const float d0 = fmaf(a.x, kv[0], b.x * kv[4]);
            const float d1 = fmaf(a.y, kv[1], b.y * kv[5]);
            const float d2 = fmaf(a.z, kv[2], b.z * kv[6]);
            const float d3 = fmaf(a.w, kv[3], b.w * kv[7]);
            dot = (d0 + d1) + (d2 + d3);
        }
#pragma unroll
        for (unsigned off = idx_lanes_per_key / 2; off > 0; off /= 2) {
            dot += __shfl_xor(dot, static_cast<int>(off), static_cast<int>(wave));
        }
        score += fmaxf(dot, 0.0f) * wt[h];
    }
    return score;
}

// Fast path for heads == 4, dim == 128: reduces all 4 head dot products across 16 lanes via
// butterfly halving (7 shuffles instead of 16, 4-way independent FMA chains, float4 LDS reads).
__device__ float index_score_4h128(const float *qt, const float *wt, const float kv[8],
                                   unsigned lane16)
{
    float d[4];
#pragma unroll
    for (unsigned h = 0; h < 4; h++) {
        const float *qh = qt + static_cast<size_t>(h) * 128 + static_cast<size_t>(lane16) * 8;
        const float4 a = *reinterpret_cast<const float4 *>(qh);
        const float4 b = *reinterpret_cast<const float4 *>(qh + 4);
        const float s0 = fmaf(a.x, kv[0], b.x * kv[4]);
        const float s1 = fmaf(a.y, kv[1], b.y * kv[5]);
        const float s2 = fmaf(a.z, kv[2], b.z * kv[6]);
        const float s3 = fmaf(a.w, kv[3], b.w * kv[7]);
        d[h] = (s0 + s1) + (s2 + s3);
    }
    const bool up8 = (lane16 & 8U) != 0U;
    d[0] = (up8 ? d[2] : d[0]) + __shfl_xor(up8 ? d[0] : d[2], 8, static_cast<int>(wave));
    d[1] = (up8 ? d[3] : d[1]) + __shfl_xor(up8 ? d[1] : d[3], 8, static_cast<int>(wave));
    const bool up4 = (lane16 & 4U) != 0U;
    float v = (up4 ? d[1] : d[0]) + __shfl_xor(up4 ? d[0] : d[1], 4, static_cast<int>(wave));
    v += __shfl_xor(v, 2, static_cast<int>(wave));
    v += __shfl_xor(v, 1, static_cast<int>(wave));
    const unsigned my_h = lane16 >> 2U;
    float w_term = (lane16 & 3U) == 0U ? fmaxf(v, 0.0f) * wt[my_h] : 0.0f;
    w_term += __shfl_xor(w_term, 4, static_cast<int>(wave));
    w_term += __shfl_xor(w_term, 8, static_cast<int>(wave));
    return w_term;
}

// --- Split-FP16 WMMA lightning indexer (heads == 4, dim == 128, T = 1..8) --------------------
// Splits F32 q into exact two-term FP16 (q_hi + q_lo, ~22-bit mantissa -> <1e-6 vs F32) and
// packs 4 tokens x 4 heads = 16 rows per WMMA M-tile against 64 keys/step (4 waves x 16 keys)
// loaded once into LDS. Every (token, head) dot product executes the exact same WMMA reduction
// regardless of T or tree layout -> 100% batch-invariant and tree bit-exact.

constexpr unsigned idx_wmma_waves = 4;
constexpr unsigned idx_wmma_threads = idx_wmma_waves * wave;
constexpr unsigned idx_wmma_k_step = idx_wmma_waves * 16; // 64 keys/step (16 per wave)
constexpr unsigned idx_wmma_k_iters = 4;                  // 256 keys/WG
constexpr unsigned idx_wmma_k_tile = idx_wmma_k_step * idx_wmma_k_iters;
constexpr unsigned idx_wmma_dim = 128;
constexpr unsigned idx_wmma_row = idx_wmma_dim + 8; // halves; +8 spreads LDS banks
constexpr unsigned idx_wmma_t_tile = 8;             // 2 M-tiles of 4 tokens x 4 heads

struct idx_wmma_lds {
    _Float16 q_hi[idx_wmma_t_tile * 4][idx_wmma_row]; // 32 * 136 * 2 = 8,704 B
    _Float16 q_lo[idx_wmma_t_tile * 4][idx_wmma_row]; // 32 * 136 * 2 = 8,704 B
    _Float16 k[idx_wmma_k_step][idx_wmma_row];        // 64 * 136 * 2 = 17,408 B
    float w[idx_wmma_t_tile][4];                      // 128 B
};

__device__ void idx_wmma_load_q(const float *q, const float *weights, uint32_t t0, uint32_t t_count,
                                float scale, idx_wmma_lds &s)
{
    constexpr unsigned vec4_per_row = idx_wmma_dim / 4; // 32 float4s per head row
    const unsigned total_rows = t_count * 4U;
    for (unsigned i = threadIdx.x; i < total_rows * vec4_per_row; i += idx_wmma_threads) {
        const unsigned r = i / vec4_per_row;
        const unsigned c = 4U * (i % vec4_per_row);
        const float4 x = *reinterpret_cast<const float4 *>(
            q + static_cast<size_t>(t0) * (size_t{4} * idx_wmma_dim) +
            static_cast<size_t>(r) * idx_wmma_dim + c);
        const _Float16 h0 = static_cast<_Float16>(x.x);
        const _Float16 h1 = static_cast<_Float16>(x.y);
        const _Float16 h2 = static_cast<_Float16>(x.z);
        const _Float16 h3 = static_cast<_Float16>(x.w);
        s.q_hi[r][c + 0] = h0;
        s.q_hi[r][c + 1] = h1;
        s.q_hi[r][c + 2] = h2;
        s.q_hi[r][c + 3] = h3;
        s.q_lo[r][c + 0] = static_cast<_Float16>(x.x - static_cast<float>(h0));
        s.q_lo[r][c + 1] = static_cast<_Float16>(x.y - static_cast<float>(h1));
        s.q_lo[r][c + 2] = static_cast<_Float16>(x.z - static_cast<float>(h2));
        s.q_lo[r][c + 3] = static_cast<_Float16>(x.w - static_cast<float>(h3));
    }
    if (threadIdx.x < t_count * 4U) {
        const unsigned dt = threadIdx.x / 4U;
        const unsigned h = threadIdx.x % 4U;
        s.w[dt][h] = weights[static_cast<size_t>(t0 + dt) * 4U + h] * scale;
    }
}

__device__ void idx_wmma_load_k(const uint16_t *keys, size_t p_step, size_t max_vis,
                                _Float16 dst[idx_wmma_k_step][idx_wmma_row])
{
    constexpr unsigned pieces = idx_wmma_dim / 8; // 16 uint4s per key
    for (unsigned i = threadIdx.x; i < idx_wmma_k_step * pieces; i += idx_wmma_threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        const size_t p = p_step + r;
        const uint4 kp =
            p < max_vis ? *reinterpret_cast<const uint4 *>(keys + p * idx_wmma_dim + size_t{8} * c)
                        : uint4{};
        *reinterpret_cast<uint4 *>(&dst[r][size_t{8} * c]) = kp;
    }
}

__device__ void idx_wmma_load_k_i8(const int8_t *keys, size_t p_step, size_t max_vis,
                                   _Float16 dst[idx_wmma_k_step][idx_wmma_row])
{
    constexpr unsigned pieces = idx_wmma_dim / 16; // 8 uint4s (128 B) per key
    for (unsigned i = threadIdx.x; i < idx_wmma_k_step * pieces; i += idx_wmma_threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        const size_t p = p_step + r;
        const uint4 kp =
            p < max_vis ? *reinterpret_cast<const uint4 *>(keys + p * idx_wmma_dim + size_t{16} * c)
                        : uint4{};
        const auto *b = reinterpret_cast<const int8_t *>(&kp);
        half8 h0 = {};
        half8 h1 = {};
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            h0[j] = static_cast<_Float16>(b[j]);
            h1[j] = static_cast<_Float16>(b[j + 8]);
        }
        *reinterpret_cast<half8 *>(&dst[r][size_t{16} * c]) = h0;
        *reinterpret_cast<half8 *>(&dst[r][size_t{16} * c + 8]) = h1;
    }
}

__device__ float8 idx_wmma_dot_tile(const idx_wmma_lds &s, unsigned m_row_base, unsigned kw,
                                    unsigned col)
{
    float8 d = {};
#pragma unroll 2
    for (unsigned c = 0; c < idx_wmma_dim / 16; c++) {
        const half16 qh =
            *reinterpret_cast<const half16 *>(&s.q_hi[m_row_base + col][size_t{16} * c]);
        const half16 kf = *reinterpret_cast<const half16 *>(&s.k[kw * 16 + col][size_t{16} * c]);
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh, kf, d);
    }
#pragma unroll 2
    for (unsigned c = 0; c < idx_wmma_dim / 16; c++) {
        const half16 ql =
            *reinterpret_cast<const half16 *>(&s.q_lo[m_row_base + col][size_t{16} * c]);
        const half16 kf = *reinterpret_cast<const half16 *>(&s.k[kw * 16 + col][size_t{16} * c]);
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ql, kf, d);
    }
    return d;
}

__device__ void idx_wmma_reduce_4tok(const float8 &d, const float w[4][4], unsigned half,
                                     float out[4])
{
    // half == 0 holds heads {0, 2} for each of 4 tokens; half == 1 holds heads {1, 3}.
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const float h_even =
            fmaxf(d[2U * i], 0.0f) * w[i][half] + fmaxf(d[2U * i + 1U], 0.0f) * w[i][2U + half];
        const float partner = __shfl_xor(h_even, 16, static_cast<int>(wave));
        out[i] = h_even + partner;
    }
}

template <bool Int8>
__device__ void idx_wmma_load_k_any(const void *keys, size_t p_step, size_t max_vis,
                                    _Float16 dst[idx_wmma_k_step][idx_wmma_row])
{
    if constexpr (Int8) {
        idx_wmma_load_k_i8(static_cast<const int8_t *>(keys), p_step, max_vis, dst);
    } else {
        idx_wmma_load_k(static_cast<const uint16_t *>(keys), p_step, max_vis, dst);
    }
}

__device__ void idx_wmma_write_neg_inf(float *scores, size_t score_stride, uint32_t t0,
                                       uint32_t t_count, size_t p_out)
{
    for (uint32_t dt = 0; dt < t_count; dt++) {
        scores[static_cast<size_t>(t0 + dt) * score_stride + p_out] = -INFINITY;
    }
}

template <bool Int8>
__device__ void idx_wmma_store_4tok(float *scores, size_t score_stride, uint32_t positions,
                                    uint32_t t0, uint32_t t_count, uint32_t dt_base, size_t p_out,
                                    float ks, const float sc[4])
{
    const uint32_t dt_lim = min(4U, t_count - dt_base);
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        if (i < dt_lim) {
            const uint32_t tok = t0 + dt_base + i;
            const size_t n_vis = static_cast<size_t>(positions) + tok;
            const float val = Int8 ? sc[i] * ks : sc[i];
            scores[static_cast<size_t>(tok) * score_stride + p_out] =
                p_out < n_vis ? val : -INFINITY;
        }
    }
}

template <bool Int8>
__global__ __launch_bounds__(idx_wmma_threads) void index_score_wmma_kernel(
    const float *q, const void *keys, const float *key_scales, const void *pfx_keys,
    const float *pfx_scales, uint32_t prefix_len, const float *weights, uint32_t positions,
    uint32_t tokens, float scale, size_t score_stride, float *scores)
{
    __shared__ idx_wmma_lds s;
    const uint32_t t0 = blockIdx.y * idx_wmma_t_tile;
    const uint32_t t_count = min(idx_wmma_t_tile, tokens - t0);
    idx_wmma_load_q(q, weights, t0, t_count, scale, s);
    __syncthreads();

    const unsigned kw = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane >> 4U;
    const unsigned col = lane & 15U;
    const size_t wg_p0 = static_cast<size_t>(blockIdx.x) * idx_wmma_k_tile;
    const size_t max_vis = static_cast<size_t>(positions) + t0 + t_count - 1U;
    const unsigned m_tiles = (t_count + 3U) / 4U;

    for (unsigned step = 0; step < idx_wmma_k_iters; step++) {
        const size_t p_step = wg_p0 + static_cast<size_t>(step) * idx_wmma_k_step;
        if (p_step >= score_stride) {
            return;
        }
        const size_t p_out = p_step + static_cast<size_t>(kw) * 16U + col;
        const bool write_lane = half == 0U && p_out < score_stride;
        if (p_step >= max_vis) {
            if (write_lane) {
                idx_wmma_write_neg_inf(scores, score_stride, t0, t_count, p_out);
            }
            continue;
        }
        const bool in_pfx = prefix_len > 0U && p_step < prefix_len;
        const void *step_keys = in_pfx ? pfx_keys : keys;
        const float *step_scales = in_pfx ? pfx_scales : key_scales;
        const size_t step_off = in_pfx ? 0U : prefix_len;
        __syncthreads();
        idx_wmma_load_k_any<Int8>(step_keys, p_step - step_off, max_vis - step_off, s.k);
        __syncthreads();

        const float ks =
            (Int8 && write_lane && p_out < max_vis) ? step_scales[p_out - step_off] : 1.0f;
        for (unsigned mt = 0; mt < m_tiles; mt++) {
            const float8 d = idx_wmma_dot_tile(s, mt * 16U, kw, col);
            float sc[4];
            idx_wmma_reduce_4tok(d, s.w + static_cast<size_t>(mt) * 4U, half, sc);
            if (write_lane) {
                idx_wmma_store_4tok<Int8>(scores, score_stride, positions, t0, t_count, mt * 4U,
                                          p_out, ks, sc);
            }
        }
    }
}

__device__ void idx_scalar_load_q(const float *q, const float *weights, uint32_t t0,
                                  uint32_t t_count, uint32_t heads, uint32_t dim, float scale,
                                  float qs[idx_t_tile][idx_q_max],
                                  float ws[idx_t_tile][RF_NEMOCHONK_INDEXER_HEADS_MAX])
{
    const unsigned width = heads * dim;
    for (uint32_t dt = 0; dt < t_count; dt++) {
        for (unsigned i = threadIdx.x; i < width; i += idx_threads) {
            qs[dt][i] = q[static_cast<size_t>(t0 + dt) * width + i];
        }
        if (threadIdx.x < heads) {
            ws[dt][threadIdx.x] =
                weights[static_cast<size_t>(t0 + dt) * heads + threadIdx.x] * scale;
        }
    }
    __syncthreads();
}

template <bool Int8>
__device__ void idx_scalar_load_k(const void *keys, size_t p, size_t max_vis, uint32_t dim,
                                  unsigned words, unsigned lane16, float (&kv)[8])
{
    if (p >= max_vis || lane16 >= words) {
        return;
    }
    if constexpr (Int8) {
        const uint2 raw =
            reinterpret_cast<const uint2 *>(static_cast<const int8_t *>(keys) + p * dim)[lane16];
        unpack_i8(raw, kv);
    } else {
        const uint4 raw =
            reinterpret_cast<const uint4 *>(static_cast<const uint16_t *>(keys) + p * dim)[lane16];
        unpack(raw, kv);
    }
}

__device__ float index_score_eval(const float *qt, const float *wt, const float kv[8],
                                  uint32_t heads, uint32_t dim, unsigned words, unsigned lane16,
                                  bool fast4)
{
    return fast4 ? index_score_4h128(qt, wt, kv, lane16)
                 : index_score_heads(qt, wt, kv, heads, dim, words, lane16);
}

template <bool Int8>
__device__ inline float
idx_scalar_load_split_k(const void *keys, const float *key_scales, const void *pfx_keys,
                        const float *pfx_scales, uint32_t prefix_len, size_t p, size_t max_vis,
                        uint32_t dim, unsigned words, unsigned lane16, float (&kv)[8])
{
    const bool in_pfx = prefix_len > 0U && p < prefix_len;
    const void *step_keys = in_pfx ? pfx_keys : keys;
    const float *step_scales = in_pfx ? pfx_scales : key_scales;
    const size_t step_off = in_pfx ? 0U : prefix_len;
    idx_scalar_load_k<Int8>(step_keys, p - step_off, max_vis - step_off, dim, words, lane16, kv);
    return (Int8 && lane16 == 0U && p < max_vis) ? step_scales[p - step_off] : 1.0f;
}

// Workgroup (key_block, token_tile): scores up to idx_t_tile tokens against idx_keys_per_group
// keys (idx_key_steps x 16 keys); 16 consecutive lanes cooperate on each key row so key loads
// are 100% coalesced and qs stays hot in LDS across all 64 keys.
template <bool Int8>
__global__ __launch_bounds__(idx_threads) void index_score_kernel(
    const float *q, const void *keys, const float *key_scales, const void *pfx_keys,
    const float *pfx_scales, uint32_t prefix_len, const float *weights, uint32_t positions,
    uint32_t heads, uint32_t dim, uint32_t tokens, float scale, size_t score_stride, float *scores)
{
    __shared__ float qs[idx_t_tile][idx_q_max];
    __shared__ float ws[idx_t_tile][RF_NEMOCHONK_INDEXER_HEADS_MAX];

    const uint32_t t0 = blockIdx.y * idx_t_tile;
    const uint32_t t_count = min(idx_t_tile, tokens - t0);
    idx_scalar_load_q(q, weights, t0, t_count, heads, dim, scale, qs, ws);

    const unsigned key_in_step = threadIdx.x / idx_lanes_per_key;
    const unsigned lane16 = threadIdx.x % idx_lanes_per_key;
    const size_t base_p = static_cast<size_t>(blockIdx.x) * idx_keys_per_group + key_in_step;
    const size_t max_vis = static_cast<size_t>(positions) + t0 + t_count - 1;
    const unsigned words = dim / 8;
    const bool fast4 = heads == 4 && dim == 128;

    for (unsigned step = 0; step < idx_key_steps; step++) {
        const size_t p = base_p + static_cast<size_t>(step) * idx_keys_per_step;
        if (p >= score_stride) {
            return;
        }
        float kv[8] = {};
        const float ks = idx_scalar_load_split_k<Int8>(
            keys, key_scales, pfx_keys, pfx_scales, prefix_len, p, max_vis, dim, words, lane16, kv);
        for (uint32_t dt = 0; dt < t_count; dt++) {
            const size_t n_vis = static_cast<size_t>(positions) + t0 + dt;
            const float raw_score =
                p < n_vis ? index_score_eval(qs[dt], ws[dt], kv, heads, dim, words, lane16, fast4)
                          : -INFINITY;
            const float score = (Int8 && p < n_vis) ? raw_score * ks : raw_score;
            if (lane16 == 0) {
                scores[static_cast<size_t>(t0 + dt) * score_stride + p] = score;
            }
        }
    }
}

constexpr unsigned idx_pre_waves = 8;
constexpr unsigned idx_pre_threads = idx_pre_waves * wave;
constexpr unsigned idx_pre_t_waves = 2;                   // 2 waves along tokens = 32 tokens/WG
constexpr unsigned idx_pre_k_waves = 4;                   // 4 waves along keys = 64 keys/iter
constexpr unsigned idx_pre_t_tile = idx_pre_t_waves * 16; // 32 tokens per WG
constexpr unsigned idx_pre_k_step = idx_pre_k_waves * 16; // 64 keys per loop iteration
constexpr unsigned idx_pre_k_iters = 8;                   // 512 keys per WG (Q loaded once)
constexpr unsigned idx_pre_k_tile = idx_pre_k_step * idx_pre_k_iters;
constexpr unsigned idx_pre_dim = RF_NEMOCHONK_INDEXER_DIM_MAX;
constexpr unsigned idx_pre_row = idx_pre_dim + 8; // halves; padding spreads LDS banks
constexpr unsigned idx_pre_heads_lds = 4;         // all 4 NemoChonk indexer heads resident in LDS

struct idx_pre_lds {
    _Float16 q[idx_pre_heads_lds][idx_pre_t_tile][idx_pre_row]; // 4 * 32 * 136 * 2 = 34,816 B
    _Float16 k[idx_pre_k_step][idx_pre_row];                    // 64 * 136 * 2 = 17,408 B
    float w[idx_pre_heads_lds][idx_pre_t_tile];                 // 4 * 32 * 4 = 512 B
};

__device__ void idx_pre_load_q_head(const float *q, uint32_t wg_t0, uint32_t tokens, uint32_t heads,
                                    uint32_t h, _Float16 dst[idx_pre_t_tile][idx_pre_row])
{
    constexpr unsigned q_vec4 = idx_pre_dim / 4; // 32 float4s per row
    const unsigned q_stride = heads * idx_pre_dim;
    for (unsigned i = threadIdx.x; i < idx_pre_t_tile * q_vec4; i += idx_pre_threads) {
        const unsigned r = i / q_vec4;
        const unsigned c = 4 * (i % q_vec4);
        const uint32_t t = wg_t0 + r;
        float4 x = {};
        if (t < tokens) {
            x = *reinterpret_cast<const float4 *>(q + static_cast<size_t>(t) * q_stride +
                                                  static_cast<size_t>(h) * idx_pre_dim + c);
        }
        dst[r][c] = static_cast<_Float16>(x.x);
        dst[r][c + 1] = static_cast<_Float16>(x.y);
        dst[r][c + 2] = static_cast<_Float16>(x.z);
        dst[r][c + 3] = static_cast<_Float16>(x.w);
    }
}

template <bool Int8> struct idx_pre_k_regs {
    uint4 v0;
    uint4 v1;
    uint4 v2;
    uint4 v3;
};

template <> struct idx_pre_k_regs<true> {
    uint4 v0;
    uint4 v1;
};

__device__ __forceinline__ uint4 idx_pre_load_i8_piece(const void *keys, const void *pfx_keys,
                                                       uint32_t prefix_len, size_t p_step,
                                                       size_t max_vis, unsigned i)
{
    constexpr unsigned k_pieces = idx_pre_dim / 16U;
    const unsigned r = i / k_pieces;
    const unsigned c = i % k_pieces;
    const size_t p = p_step + r;
    if (p >= max_vis) {
        return uint4{};
    }
    const bool in_pfx = prefix_len > 0U && p < prefix_len;
    const auto *src = static_cast<const int8_t *>(in_pfx ? pfx_keys : keys);
    const size_t slot = in_pfx ? p : p - prefix_len;
    return *reinterpret_cast<const uint4 *>(src + slot * idx_pre_dim + size_t{16} * c);
}

__device__ __forceinline__ uint4 idx_pre_load_f16_piece(const void *keys, const void *pfx_keys,
                                                        uint32_t prefix_len, size_t p_step,
                                                        size_t max_vis, unsigned i)
{
    constexpr unsigned k_pieces = idx_pre_dim / 8U;
    const unsigned r = i / k_pieces;
    const unsigned c = i % k_pieces;
    const size_t p = p_step + r;
    if (p >= max_vis) {
        return uint4{};
    }
    const bool in_pfx = prefix_len > 0U && p < prefix_len;
    const auto *src = static_cast<const uint16_t *>(in_pfx ? pfx_keys : keys);
    const size_t slot = in_pfx ? p : p - prefix_len;
    return *reinterpret_cast<const uint4 *>(src + slot * idx_pre_dim + size_t{8} * c);
}

template <bool Int8>
__device__ __forceinline__ void
idx_pre_prefetch_k(const void *keys, const float *key_scales, const void *pfx_keys,
                   const float *pfx_scales, uint32_t prefix_len, size_t p_step, size_t p_out,
                   size_t max_vis, idx_pre_k_regs<Int8> &kr, float &ks)
{
    if constexpr (Int8) {
        kr.v0 = idx_pre_load_i8_piece(keys, pfx_keys, prefix_len, p_step, max_vis, threadIdx.x);
        kr.v1 = idx_pre_load_i8_piece(keys, pfx_keys, prefix_len, p_step, max_vis,
                                      threadIdx.x + idx_pre_threads);
        if (p_out < max_vis) {
            const bool out_pfx = prefix_len > 0U && p_out < prefix_len;
            const float *sc_src = out_pfx ? pfx_scales : key_scales;
            ks = sc_src[out_pfx ? p_out : p_out - prefix_len];
        } else {
            ks = 1.0f;
        }
    } else {
        kr.v0 = idx_pre_load_f16_piece(keys, pfx_keys, prefix_len, p_step, max_vis, threadIdx.x);
        kr.v1 = idx_pre_load_f16_piece(keys, pfx_keys, prefix_len, p_step, max_vis,
                                       threadIdx.x + idx_pre_threads);
        kr.v2 = idx_pre_load_f16_piece(keys, pfx_keys, prefix_len, p_step, max_vis,
                                       threadIdx.x + 2U * idx_pre_threads);
        kr.v3 = idx_pre_load_f16_piece(keys, pfx_keys, prefix_len, p_step, max_vis,
                                       threadIdx.x + 3U * idx_pre_threads);
        ks = 1.0f;
    }
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
}

__device__ __forceinline__ void idx_pre_store_i8_piece(uint4 v, unsigned i,
                                                       _Float16 dst[idx_pre_k_step][idx_pre_row])
{
    constexpr unsigned k_pieces = idx_pre_dim / 16U;
    const unsigned r = i / k_pieces;
    const unsigned c = i % k_pieces;
    const auto *b = reinterpret_cast<const int8_t *>(&v);
    half8 h0 = {};
    half8 h1 = {};
#pragma unroll
    for (unsigned j = 0U; j < 8U; j++) {
        h0[j] = static_cast<_Float16>(b[j]);
        h1[j] = static_cast<_Float16>(b[j + 8U]);
    }
    *reinterpret_cast<half8 *>(&dst[r][size_t{16} * c]) = h0;
    *reinterpret_cast<half8 *>(&dst[r][size_t{16} * c + 8U]) = h1;
}

__device__ __forceinline__ void idx_pre_store_f16_piece(uint4 v, unsigned i,
                                                        _Float16 dst[idx_pre_k_step][idx_pre_row])
{
    constexpr unsigned k_pieces = idx_pre_dim / 8U;
    const unsigned r = i / k_pieces;
    const unsigned c = i % k_pieces;
    *reinterpret_cast<uint4 *>(&dst[r][size_t{8} * c]) = v;
}

template <bool Int8>
__device__ __forceinline__ void idx_pre_store_k(const idx_pre_k_regs<Int8> &kr,
                                                _Float16 dst[idx_pre_k_step][idx_pre_row])
{
    if constexpr (Int8) {
        idx_pre_store_i8_piece(kr.v0, threadIdx.x, dst);
        idx_pre_store_i8_piece(kr.v1, threadIdx.x + idx_pre_threads, dst);
    } else {
        idx_pre_store_f16_piece(kr.v0, threadIdx.x, dst);
        idx_pre_store_f16_piece(kr.v1, threadIdx.x + idx_pre_threads, dst);
        idx_pre_store_f16_piece(kr.v2, threadIdx.x + 2U * idx_pre_threads, dst);
        idx_pre_store_f16_piece(kr.v3, threadIdx.x + 3U * idx_pre_threads, dst);
    }
}

__device__ __forceinline__ float8 idx_pre_wmma_head(
    const _Float16 q_lds[idx_pre_t_tile][idx_pre_row],
    const _Float16 k_lds[idx_pre_k_step][idx_pre_row], unsigned tw, unsigned kw, unsigned col)
{
    float8 d = {};
#pragma unroll 4
    for (unsigned c = 0; c < idx_pre_dim / 16; c++) {
        const half16 qf = *reinterpret_cast<const half16 *>(&q_lds[tw * 16 + col][size_t{16} * c]);
        const half16 kf = *reinterpret_cast<const half16 *>(&k_lds[kw * 16 + col][size_t{16} * c]);
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, d);
    }
    return d;
}

__device__ void idx_pre_write_neg_inf(float *scores, size_t score_stride, uint32_t t_base,
                                      uint32_t tokens, unsigned half, size_t p)
{
    if (p >= score_stride) {
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const uint32_t t = t_base + 2 * i + half;
        if (t < tokens) {
            scores[static_cast<size_t>(t) * score_stride + p] = -INFINITY;
        }
    }
}

template <bool Int8>
__device__ void idx_pre_write_step(float *scores, size_t score_stride, uint32_t positions,
                                   uint32_t t_base, uint32_t tokens, unsigned half, size_t p_out,
                                   float ks, const float (&sum)[8])
{
    if (p_out >= score_stride) {
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const uint32_t t = t_base + 2 * i + half;
        if (t < tokens) {
            const size_t n_vis = static_cast<size_t>(positions) + t;
            const float val = Int8 ? sum[i] * ks : sum[i];
            scores[static_cast<size_t>(t) * score_stride + p_out] = p_out < n_vis ? val : -INFINITY;
        }
    }
}

__device__ void idx_pre_overflow_heads(const float *q, const float *weights, uint32_t wg_t0,
                                       uint32_t t_base, uint32_t tokens, uint32_t heads,
                                       unsigned q_heads_in_lds, float scale, unsigned tw,
                                       unsigned kw, unsigned half, unsigned col, idx_pre_lds &s,
                                       float (&sum)[8])
{
    constexpr unsigned scratch_h = idx_pre_heads_lds - 1U;
    for (uint32_t h = q_heads_in_lds; h < heads; h++) {
        __syncthreads();
        idx_pre_load_q_head(q, wg_t0, tokens, heads, h, s.q[scratch_h]);
        __syncthreads();
        const float8 d = idx_pre_wmma_head(s.q[scratch_h], s.k, tw, kw, col);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const uint32_t t = t_base + 2 * i + half;
            const float wt =
                t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.0f;
            sum[i] = fmaf(fmaxf(d[i], 0.0f), wt, sum[i]);
        }
    }
}

__device__ void idx_pre_load_q_all(const float *q, const float *weights, uint32_t wg_t0,
                                   uint32_t tokens, uint32_t heads, unsigned q_heads_in_lds,
                                   float scale, idx_pre_lds &s)
{
    for (unsigned h = 0; h < q_heads_in_lds; h++) {
        idx_pre_load_q_head(q, wg_t0, tokens, heads, h, s.q[h]);
        if (threadIdx.x < idx_pre_t_tile) {
            const uint32_t t = wg_t0 + threadIdx.x;
            s.w[h][threadIdx.x] =
                t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.0f;
        }
    }
}

// Prefill WMMA lightning indexer: 8 waves arranged 2x4 (32 tokens x 64 keys/iter) looping over
// 512 keys per WG, with next-tile K prefetched into registers behind the 32 WMMAs.
template <bool Int8>
__global__ __launch_bounds__(idx_pre_threads) void index_score_prefill_kernel(
    const float *q, const void *keys, const float *key_scales, const void *pfx_keys,
    const float *pfx_scales, uint32_t prefix_len, const float *weights, uint32_t positions,
    uint32_t heads, uint32_t tokens, float scale, size_t score_stride, float *scores)
{
    __shared__ idx_pre_lds s;
    const unsigned w = threadIdx.x / wave;
    const unsigned tw = w / idx_pre_k_waves; // 0..1 (token tile of 16)
    const unsigned kw = w % idx_pre_k_waves; // 0..3 (key tile of 16)
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned col = lane % 16;
    const uint32_t wg_t0 = blockIdx.y * idx_pre_t_tile;
    const uint32_t t_base = wg_t0 + tw * 16;
    const size_t wg_p0 = static_cast<size_t>(blockIdx.x) * idx_pre_k_tile;
    const uint32_t last_t = min(wg_t0 + idx_pre_t_tile - 1, tokens - 1);
    const size_t max_vis = static_cast<size_t>(positions) + last_t;

    if (wg_p0 >= max_vis) {
        for (unsigned it = 0; it < idx_pre_k_iters; it++) {
            const size_t p = wg_p0 + static_cast<size_t>(it) * idx_pre_k_step +
                             static_cast<size_t>(kw) * 16 + col;
            idx_pre_write_neg_inf(scores, score_stride, t_base, tokens, half, p);
        }
        return;
    }

    const unsigned q_heads_in_lds = heads <= idx_pre_heads_lds ? heads : (idx_pre_heads_lds - 1U);
    idx_pre_load_q_all(q, weights, wg_t0, tokens, heads, q_heads_in_lds, scale, s);

    idx_pre_k_regs<Int8> kr = {};
    float ks_next = 1.0f;
    idx_pre_prefetch_k<Int8>(keys, key_scales, pfx_keys, pfx_scales, prefix_len, wg_p0,
                             wg_p0 + static_cast<size_t>(kw) * 16 + col, max_vis, kr, ks_next);

    for (unsigned it = 0; it < idx_pre_k_iters; it++) {
        const size_t p_step = wg_p0 + static_cast<size_t>(it) * idx_pre_k_step;
        if (p_step >= score_stride) {
            break;
        }
        const size_t p_out = p_step + static_cast<size_t>(kw) * 16 + col;
        if (p_step >= max_vis) {
            idx_pre_write_neg_inf(scores, score_stride, t_base, tokens, half, p_out);
            continue;
        }
        __syncthreads();
        idx_pre_store_k<Int8>(kr, s.k);
        const float ks = ks_next;
        __syncthreads();

        const size_t next_step = p_step + idx_pre_k_step;
        if (it + 1U < idx_pre_k_iters && next_step < score_stride && next_step < max_vis) {
            idx_pre_prefetch_k<Int8>(keys, key_scales, pfx_keys, pfx_scales, prefix_len, next_step,
                                     next_step + static_cast<size_t>(kw) * 16 + col, max_vis, kr,
                                     ks_next);
        }

        float sum[8] = {};
#pragma unroll 1
        for (unsigned h = 0U; h < q_heads_in_lds; h++) {
            const float8 d = idx_pre_wmma_head(s.q[h], s.k, tw, kw, col);
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                sum[i] = fmaf(fmaxf(d[i], 0.0f), s.w[h][tw * 16U + 2U * i + half], sum[i]);
            }
        }
        if (heads > q_heads_in_lds) {
            idx_pre_overflow_heads(q, weights, wg_t0, t_base, tokens, heads, q_heads_in_lds, scale,
                                   tw, kw, half, col, s, sum);
        }
        idx_pre_write_step<Int8>(scores, score_stride, positions, t_base, tokens, half, p_out, ks,
                                 sum);
    }
}

constexpr unsigned select_threads = 1024;
constexpr unsigned select_waves = select_threads / wave;
constexpr unsigned radix11_bins = 2048;
constexpr unsigned radix10_bins = 1024;
constexpr unsigned select_cand_cap = 5120; // 40 KiB LDS + 8 KiB hist = 48 KiB <= 64 KiB

__device__ uint32_t score_key(float score)
{
    return order_key(score + 0.0f);
}

__device__ unsigned rank_among(bool flag, unsigned &total)
{
    __shared__ unsigned wave_counts[select_waves];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const auto bits = static_cast<uint64_t>(__ballot(flag)) & 0xFFFFFFFFULL;
    if (lane == 0) {
        wave_counts[w] = __popcll(bits);
    }
    __syncthreads();
    if (w == 0) {
        unsigned v = wave_counts[lane];
        for (unsigned o = 1; o < wave; o *= 2) {
            const unsigned u = __shfl_up(v, o, static_cast<int>(wave));
            v += lane >= o ? u : 0U;
        }
        wave_counts[lane] = v;
    }
    __syncthreads();
    const unsigned before = w > 0 ? wave_counts[w - 1] : 0U;
    total = wave_counts[select_waves - 1];
    __syncthreads();
    return before + __popcll(bits & ((1ULL << lane) - 1ULL));
}

// Finds the descending digit in hist[0..bins-1] (bins = 1024 or 2048) whose cumulative count
// reaches `need`. Writes {prefix | digit << shift, need - above, with_digit} into found[3].
__device__ void select_hist_digit(const unsigned *hist, unsigned bins, unsigned shift,
                                  unsigned &prefix, unsigned &need, unsigned &total_ge)
{
    __shared__ unsigned wave_totals[select_waves];
    __shared__ unsigned found[3];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const bool two = bins == radix11_bins;
    const unsigned d0 = two ? (radix11_bins - 1U - 2U * threadIdx.x) : (bins - 1U - threadIdx.x);
    const unsigned d1 = two ? (d0 - 1U) : 0U;
    const unsigned c0 = hist[d0];
    const unsigned c1 = two ? hist[d1] : 0U;
    unsigned v = c0 + c1;
    for (unsigned o = 1; o < wave; o *= 2) {
        const unsigned u = __shfl_up(v, o, static_cast<int>(wave));
        v += lane >= o ? u : 0U;
    }
    if (lane == wave - 1) {
        wave_totals[w] = v;
    }
    __syncthreads();
    if (w == 0) {
        unsigned wt = wave_totals[lane];
        for (unsigned o = 1; o < wave; o *= 2) {
            const unsigned u = __shfl_up(wt, o, static_cast<int>(wave));
            wt += lane >= o ? u : 0U;
        }
        wave_totals[lane] = wt;
    }
    __syncthreads();
    const unsigned base = w > 0 ? wave_totals[w - 1] : 0U;
    const unsigned with0 = base + v - c1;
    const unsigned above0 = with0 - c0;
    const unsigned with1 = base + v;
    const unsigned above1 = with0;
    if ((with0 >= need && above0 < need) || (!two && d0 == 0U && with0 < need)) {
        found[0] = prefix | (d0 << shift);
        found[1] = need - above0;
        found[2] = with0;
    } else if (two && ((with1 >= need && above1 < need) || (d1 == 0U && with1 < need))) {
        found[0] = prefix | (d1 << shift);
        found[1] = need - above1;
        found[2] = with1;
    }
    __syncthreads();
    prefix = found[0];
    need = found[1];
    total_ge = found[2];
    __syncthreads();
}

__device__ void radix_pass_dram(const float *sc, unsigned n, unsigned bins, unsigned shift,
                                unsigned mask, unsigned *hist, unsigned &prefix, unsigned &need,
                                unsigned &total_ge)
{
    for (unsigned i = threadIdx.x; i < bins; i += select_threads) {
        hist[i] = 0U;
    }
    __syncthreads();
    const unsigned bin_mask = bins - 1U;
    for (unsigned p = threadIdx.x; p < n; p += select_threads) {
        const unsigned key = score_key(sc[p]);
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & bin_mask], 1U);
        }
    }
    __syncthreads();
    select_hist_digit(hist, bins, shift, prefix, need, total_ge);
}

__device__ void radix_pass_lds(const uint32_t *keys, unsigned n, unsigned bins, unsigned shift,
                               unsigned mask, unsigned *hist, unsigned &prefix, unsigned &need)
{
    for (unsigned i = threadIdx.x; i < bins; i += select_threads) {
        hist[i] = 0U;
    }
    __syncthreads();
    const unsigned bin_mask = bins - 1U;
    for (unsigned i = threadIdx.x; i < n; i += select_threads) {
        const unsigned key = keys[i];
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & bin_mask], 1U);
        }
    }
    __syncthreads();
    unsigned ignored = 0U;
    select_hist_digit(hist, bins, shift, prefix, need, ignored);
}

__device__ void select_emit_dram(const float *sc, unsigned n_kv, unsigned prefix, unsigned need,
                                 uint32_t *vis)
{
    unsigned taken = 0U;
    unsigned listed = 0U;
    for (unsigned base = 0U; base < n_kv; base += select_threads) {
        const unsigned p = base + threadIdx.x;
        const unsigned key = p < n_kv ? score_key(sc[p]) : 0U;
        const bool tie = p < n_kv && key == prefix;
        unsigned ties = 0U;
        const unsigned tie_rank = rank_among(tie, ties);
        const bool picked = p < n_kv && (key > prefix || (tie && taken + tie_rank < need));
        taken += ties;
        unsigned picked_n = 0U;
        const unsigned out_rank = rank_among(picked, picked_n);
        if (picked) {
            vis[listed + out_rank] = p;
        }
        listed += picked_n;
    }
}

// --- Vectorized barrier-free DSA top-k selection (256-thread 13-bit prefill + 1024-thread short) -

constexpr unsigned sel_pre_threads = 256;
constexpr unsigned radix13_bins = 8192;
constexpr unsigned radix9_bins = 512;
constexpr unsigned sel_pre_cand_cap = 3552;
static_assert(2U * sel_pre_cand_cap + radix10_bins + 64U == radix13_bins);

template <unsigned Threads>
__device__ __forceinline__ void
sel_pre_find_winner(const uint32_t *hist, unsigned d_hi, unsigned bpt, unsigned above_me,
                    unsigned with_me, unsigned need, unsigned &win_d, unsigned &win_above,
                    unsigned &win_with, bool &have_win)
{
    if ((with_me < need || above_me >= need) && (threadIdx.x != Threads - 1U || with_me >= need)) {
        return;
    }
    unsigned cur_above = above_me;
    for (unsigned k = 0U; k < bpt; k++) {
        const unsigned d = d_hi - k;
        const unsigned cur_with = cur_above + hist[d];
        if ((cur_with >= need && cur_above < need) || (d == 0U && cur_with < need)) {
            win_d = d;
            win_above = cur_above;
            win_with = cur_with;
            have_win = true;
            return;
        }
        cur_above = cur_with;
    }
}

template <unsigned Threads>
__device__ void sel_pre_hist_digit(uint32_t *hist, unsigned bins, unsigned shift, unsigned &prefix,
                                   unsigned &need, unsigned &total_ge)
{
    constexpr unsigned n_waves = Threads / wave;
    const unsigned tx = threadIdx.x;
    const unsigned lane = tx % wave;
    const unsigned w = tx / wave;
    const unsigned bpt = bins / Threads;
    const unsigned d_hi = bins - 1U - tx * bpt;
    unsigned my_sum = 0U;
    for (unsigned k = 0U; k < bpt; k++) {
        my_sum += hist[d_hi - k];
    }
    const uint32_t saved_lo = tx < 32U ? hist[tx] : 0U;
    __syncthreads();

    unsigned scan = my_sum;
#pragma unroll
    for (unsigned o = 1U; o < wave; o <<= 1U) {
        const unsigned u = __shfl_up(scan, o, static_cast<int>(wave));
        if (lane >= o) {
            scan += u;
        }
    }
    if (lane == wave - 1U) {
        hist[w] = scan;
    }
    __syncthreads();
    if (w == 0U) {
        unsigned wt = lane < n_waves ? hist[lane] : 0U;
#pragma unroll
        for (unsigned o = 1U; o < n_waves; o <<= 1U) {
            const unsigned u = __shfl_up(wt, o, static_cast<int>(wave));
            if (lane >= o) {
                wt += u;
            }
        }
        if (lane < n_waves) {
            hist[lane] = wt;
        }
    }
    __syncthreads();
    const unsigned wave_before = w > 0U ? hist[w - 1U] : 0U;
    const unsigned above_me = wave_before + (scan - my_sum);
    const unsigned with_me = wave_before + scan;
    __syncthreads();
    if (tx < 32U) {
        hist[tx] = saved_lo;
    }
    __syncthreads();

    unsigned win_d = 0U;
    unsigned win_above = above_me;
    unsigned win_with = with_me;
    bool have_win = false;
    sel_pre_find_winner<Threads>(hist, d_hi, bpt, above_me, with_me, need, win_d, win_above,
                                 win_with, have_win);
    __syncthreads();
    if (have_win) {
        hist[0] = prefix | (win_d << shift);
        hist[1] = need - win_above;
        hist[2] = win_with;
    }
    __syncthreads();
    prefix = hist[0];
    need = hist[1];
    total_ge = hist[2];
    __syncthreads();
}

template <unsigned Threads>
__device__ void sel_pre_radix_dram(const float *sc, unsigned n_kv, unsigned bins, unsigned shift,
                                   unsigned mask, uint32_t *hist, unsigned &prefix, unsigned &need,
                                   unsigned &total_ge)
{
    const unsigned tx = threadIdx.x;
    for (unsigned i = tx; i < bins; i += Threads) {
        hist[i] = 0U;
    }
    __syncthreads();

    const unsigned bin_mask = bins - 1U;
    const auto addr = reinterpret_cast<uintptr_t>(sc);
    unsigned head = (4U - static_cast<unsigned>((addr >> 2U) & 3U)) & 3U;
    head = std::min(head, n_kv);
    if (tx < head) {
        const uint32_t key = score_key(sc[tx]);
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & bin_mask], 1U);
        }
    }
    const auto *sc4 = reinterpret_cast<const float4 *>(sc + head);
    const unsigned n_vec4 = (n_kv - head) >> 2U;
    for (unsigned v = tx; v < n_vec4; v += Threads) {
        const float4 x = sc4[v];
        const uint32_t k0 = score_key(x.x);
        const uint32_t k1 = score_key(x.y);
        const uint32_t k2 = score_key(x.z);
        const uint32_t k3 = score_key(x.w);
        if ((k0 & mask) == prefix) {
            atomicAdd(&hist[(k0 >> shift) & bin_mask], 1U);
        }
        if ((k1 & mask) == prefix) {
            atomicAdd(&hist[(k1 >> shift) & bin_mask], 1U);
        }
        if ((k2 & mask) == prefix) {
            atomicAdd(&hist[(k2 >> shift) & bin_mask], 1U);
        }
        if ((k3 & mask) == prefix) {
            atomicAdd(&hist[(k3 >> shift) & bin_mask], 1U);
        }
    }
    const unsigned tail_start = head + (n_vec4 << 2U);
    const unsigned tail = n_kv - tail_start;
    if (tx < tail) {
        const uint32_t key = score_key(sc[tail_start + tx]);
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & bin_mask], 1U);
        }
    }
    __syncthreads();
    sel_pre_hist_digit<Threads>(hist, bins, shift, prefix, need, total_ge);
}

template <unsigned Threads>
__device__ void sel_pre_radix_lds(const uint32_t *keys, unsigned n, unsigned bins, unsigned shift,
                                  unsigned mask, uint32_t *hist, unsigned &prefix, unsigned &need)
{
    for (unsigned i = threadIdx.x; i < bins; i += Threads) {
        hist[i] = 0U;
    }
    __syncthreads();
    const unsigned bin_mask = bins - 1U;
    for (unsigned i = threadIdx.x; i < n; i += Threads) {
        const uint32_t key = keys[i];
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & bin_mask], 1U);
        }
    }
    __syncthreads();
    unsigned ignored = 0U;
    sel_pre_hist_digit<Threads>(hist, bins, shift, prefix, need, ignored);
}

__device__ __forceinline__ void sel_pre_store_wave_matches(unsigned lane, unsigned my_cnt,
                                                           unsigned base_p, const uint32_t (&kv)[4],
                                                           const unsigned (&mv)[4],
                                                           uint32_t *cand_key, uint32_t *cand_pos,
                                                           uint32_t *ctrl)
{
    unsigned scan = my_cnt;
#pragma unroll
    for (unsigned o = 1U; o < wave; o <<= 1U) {
        const unsigned u = __shfl_up(scan, o, static_cast<int>(wave));
        if (lane >= o) {
            scan += u;
        }
    }
    const unsigned wave_total = __shfl(scan, static_cast<int>(wave - 1U), static_cast<int>(wave));
    unsigned wave_base = 0U;
    if (lane == 0U) {
        wave_base = atomicAdd(&ctrl[0], wave_total);
    }
    wave_base = __shfl(wave_base, 0, static_cast<int>(wave));
    unsigned dst = wave_base + (scan - my_cnt);
#pragma unroll
    for (unsigned j = 0U; j < 4U; j++) {
        if (mv[j] != 0U && dst < sel_pre_cand_cap) {
            cand_key[dst] = kv[j];
            cand_pos[dst] = base_p + j;
            dst++;
        }
    }
}

template <unsigned Threads>
__device__ unsigned sel_pre_compact_lds(const float *sc, unsigned n_kv, unsigned shift,
                                        unsigned cut_hi, uint32_t *cand_key, uint32_t *cand_pos,
                                        uint32_t *ctrl)
{
    const unsigned tx = threadIdx.x % Threads;
    const unsigned lane = tx % wave;
    if (tx == 0U) {
        ctrl[0] = 0U;
    }
    __syncthreads();

    const auto addr = reinterpret_cast<uintptr_t>(sc);
    unsigned head = (4U - static_cast<unsigned>((addr >> 2U) & 3U)) & 3U;
    head = std::min(head, n_kv);
    if (tx < head) {
        const uint32_t key = score_key(sc[tx]);
        if ((key >> shift) >= cut_hi) {
            const unsigned dst = atomicAdd(&ctrl[0], 1U);
            if (dst < sel_pre_cand_cap) {
                cand_key[dst] = key;
                cand_pos[dst] = tx;
            }
        }
    }

    const auto *sc4 = reinterpret_cast<const float4 *>(sc + head);
    const unsigned n_vec4 = (n_kv - head) >> 2U;
    for (unsigned v_base = 0U; v_base < n_vec4; v_base += Threads) {
        const unsigned v = v_base + tx;
        uint32_t kv[4] = {};
        unsigned mv[4] = {};
        if (v < n_vec4) {
            const float4 x = sc4[v];
            kv[0] = score_key(x.x);
            kv[1] = score_key(x.y);
            kv[2] = score_key(x.z);
            kv[3] = score_key(x.w);
            mv[0] = static_cast<unsigned>((kv[0] >> shift) >= cut_hi);
            mv[1] = static_cast<unsigned>((kv[1] >> shift) >= cut_hi);
            mv[2] = static_cast<unsigned>((kv[2] >> shift) >= cut_hi);
            mv[3] = static_cast<unsigned>((kv[3] >> shift) >= cut_hi);
        }
        const unsigned my_cnt = mv[0] + mv[1] + mv[2] + mv[3];
        if (__ballot(my_cnt != 0U) != 0ULL) {
            sel_pre_store_wave_matches(lane, my_cnt, head + (v << 2U), kv, mv, cand_key, cand_pos,
                                       ctrl);
        }
    }

    const unsigned tail_start = head + (n_vec4 << 2U);
    const unsigned tail = n_kv - tail_start;
    if (tx < tail) {
        const unsigned p = tail_start + tx;
        const uint32_t key = score_key(sc[p]);
        if ((key >> shift) >= cut_hi) {
            const unsigned dst = atomicAdd(&ctrl[0], 1U);
            if (dst < sel_pre_cand_cap) {
                cand_key[dst] = key;
                cand_pos[dst] = p;
            }
        }
    }
    __syncthreads();
    return min(ctrl[0], sel_pre_cand_cap);
}

template <unsigned Threads>
__device__ unsigned sel_pre_rank_lds(bool flag, unsigned &total, uint32_t *wc)
{
    constexpr unsigned n_waves = Threads / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const auto bits = static_cast<uint64_t>(__ballot(flag)) & 0xFFFFFFFFULL;
    if (lane == 0U) {
        wc[w] = static_cast<uint32_t>(__popcll(bits));
    }
    __syncthreads();
    if (w == 0U) {
        unsigned v = lane < n_waves ? wc[lane] : 0U;
#pragma unroll
        for (unsigned o = 1U; o < n_waves; o <<= 1U) {
            const unsigned u = __shfl_up(v, o, static_cast<int>(wave));
            if (lane >= o) {
                v += u;
            }
        }
        if (lane < n_waves) {
            wc[lane] = v;
        }
    }
    __syncthreads();
    const unsigned before = w > 0U ? wc[w - 1U] : 0U;
    total = wc[n_waves - 1U];
    __syncthreads();
    return before + __popcll(bits & ((1ULL << lane) - 1ULL));
}

template <unsigned Threads>
__device__ void sel_pre_emit_dram(const float *sc, unsigned n_kv, unsigned prefix, unsigned need,
                                  uint32_t *wc, uint32_t *vis)
{
    unsigned taken = 0U;
    unsigned listed = 0U;
    for (unsigned base = 0U; base < n_kv; base += Threads) {
        const unsigned p = base + threadIdx.x;
        const unsigned key = p < n_kv ? score_key(sc[p]) : 0U;
        const bool tie = p < n_kv && key == prefix;
        unsigned ties = 0U;
        const unsigned tie_rank = sel_pre_rank_lds<Threads>(tie, ties, wc);
        const bool picked = p < n_kv && (key > prefix || (tie && taken + tie_rank < need));
        taken += ties;
        unsigned picked_n = 0U;
        const unsigned out_rank = sel_pre_rank_lds<Threads>(picked, picked_n, wc);
        if (picked) {
            vis[listed + out_rank] = p;
        }
        listed += picked_n;
    }
}

__device__ unsigned sel_pre_next_pow2(unsigned n)
{
    unsigned p = 1U;
    while (p < n) {
        p <<= 1U;
    }
    return p;
}

template <unsigned Threads> __device__ void sel_pre_bitonic_sort(uint32_t *buf, unsigned n_pow2)
{
    for (unsigned k = 2U; k <= n_pow2; k <<= 1U) {
        for (unsigned j = k >> 1U; j > 0U; j >>= 1U) {
            for (unsigned idx = threadIdx.x; idx < n_pow2 / 2U; idx += Threads) {
                const unsigned block = idx / j;
                const unsigned off = idx & (j - 1U);
                const unsigned i = block * (2U * j) + off;
                const unsigned ixj = i + j;
                const bool asc = (i & k) == 0U;
                const uint32_t a = buf[i];
                const uint32_t b = buf[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    buf[i] = b;
                    buf[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

template <unsigned Threads>
__device__ void sel_pre_partition_lds(uint32_t *cand_key, const uint32_t *cand_pos, uint32_t *ctrl,
                                      unsigned listed, unsigned prefix, uint32_t top_k,
                                      uint32_t *vis)
{
    const unsigned tx = threadIdx.x % Threads;
    if (tx == 0U) {
        ctrl[1] = 0U;
        ctrl[2] = 0U;
    }
    __syncthreads();
    for (unsigned base = 0U; base < listed; base += Threads) {
        const unsigned i = base + tx;
        bool is_gt = false;
        bool is_tie = false;
        uint32_t pos = 0U;
        if (i < listed) {
            const uint32_t key = cand_key[i];
            pos = cand_pos[i];
            is_gt = key > prefix;
            is_tie = key == prefix;
        }
        __syncthreads();
        if (is_gt) {
            const unsigned slot = atomicAdd(&ctrl[1], 1U);
            if (slot < top_k) {
                vis[slot] = pos;
            }
        }
        if (is_tie) {
            const unsigned tslot = atomicAdd(&ctrl[2], 1U);
            if (tslot < sel_pre_cand_cap) {
                cand_key[tslot] = pos;
            }
        }
        __syncthreads();
    }
}

template <unsigned Threads, unsigned LdsWords>
__device__ void sel_pre_finish_lds(uint32_t (&lds)[LdsWords], uint32_t *cand_key,
                                   const uint32_t *cand_pos, uint32_t *ctrl, unsigned listed_in,
                                   unsigned prefix, uint32_t top_k, uint32_t *vis)
{
    const unsigned tx = threadIdx.x % Threads;
    const unsigned listed = std::min(listed_in, sel_pre_cand_cap);
    sel_pre_partition_lds<Threads>(cand_key, cand_pos, ctrl, listed, prefix, top_k, vis);

    const unsigned n_gt = std::min(ctrl[1], top_k);
    const unsigned n_tie = std::min(ctrl[2], sel_pre_cand_cap);
    const unsigned want_ties = top_k - n_gt;
    if (want_ties > 0U) {
        if (n_tie <= want_ties) {
            for (unsigned i = tx; i < n_tie; i += Threads) {
                vis[n_gt + i] = cand_key[i];
            }
            __syncthreads();
        } else {
            const unsigned tie_pow2 = std::min(sel_pre_next_pow2(n_tie), LdsWords);
            for (unsigned i = n_tie + tx; i < tie_pow2; i += Threads) {
                lds[i] = UINT32_MAX;
            }
            __syncthreads();
            sel_pre_bitonic_sort<Threads>(lds, tie_pow2);
            for (unsigned i = tx; i < want_ties && i < LdsWords; i += Threads) {
                vis[n_gt + i] = lds[i];
            }
            __syncthreads();
        }
    }

    const unsigned tk = std::min(top_k, LdsWords);
    const unsigned out_pow2 = std::min(sel_pre_next_pow2(tk), LdsWords);
    for (unsigned i = tx; i < out_pow2; i += Threads) {
        lds[i] = i < tk ? vis[i] : UINT32_MAX;
    }
    __syncthreads();
    sel_pre_bitonic_sort<Threads>(lds, out_pow2);
    for (unsigned i = tx; i < tk; i += Threads) {
        vis[i] = lds[i];
    }
}

template <unsigned Threads, unsigned Pass0Bins, unsigned Pass0Shift, unsigned Pass1Bins,
          unsigned Pass1Shift, unsigned Pass2Bins>
__global__ __launch_bounds__(Threads) void index_select_kernel(const float *scores,
                                                               uint32_t positions, uint32_t top_k,
                                                               size_t score_stride,
                                                               uint32_t *visible)
{
    constexpr unsigned refine_words = 2U * sel_pre_cand_cap + Pass1Bins + 64U;
    constexpr unsigned lds_words = Pass0Bins > refine_words ? Pass0Bins : refine_words;
    __shared__ uint32_t lds[lds_words];

    const size_t t = blockIdx.x;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    const float *sc = scores + t * score_stride;
    uint32_t *vis = visible + t * top_k;
    const unsigned tx = threadIdx.x;
    if (n_kv <= top_k) {
        for (unsigned p = tx; p < n_kv; p += Threads) {
            vis[p] = p;
        }
        return;
    }

    unsigned prefix = 0U;
    unsigned need = top_k;
    unsigned total_ge = 0U;
    sel_pre_radix_dram<Threads>(sc, n_kv, Pass0Bins, Pass0Shift, 0U, lds, prefix, need, total_ge);

    unsigned cut_shift = Pass0Shift;
    bool have_pass1 = false;
    if (top_k <= sel_pre_cand_cap && total_ge > sel_pre_cand_cap) {
        const unsigned strict_above = top_k - need;
        unsigned in_pfx_ge = 0U;
        sel_pre_radix_dram<Threads>(sc, n_kv, Pass1Bins, Pass1Shift, ~0U << Pass0Shift, lds, prefix,
                                    need, in_pfx_ge);
        total_ge = strict_above + in_pfx_ge;
        cut_shift = Pass1Shift;
        have_pass1 = true;
    }

    if (top_k > sel_pre_cand_cap || total_ge > sel_pre_cand_cap) {
        unsigned ignored = 0U;
        if (!have_pass1) {
            sel_pre_radix_dram<Threads>(sc, n_kv, Pass1Bins, Pass1Shift, ~0U << Pass0Shift, lds,
                                        prefix, need, ignored);
        }
        sel_pre_radix_dram<Threads>(sc, n_kv, Pass2Bins, 0U, ~0U << Pass1Shift, lds, prefix, need,
                                    ignored);
        sel_pre_emit_dram<Threads>(sc, n_kv, prefix, need, lds, vis);
        return;
    }

    uint32_t *cand_key = lds;
    uint32_t *cand_pos = lds + sel_pre_cand_cap;
    uint32_t *hist1 = cand_pos + sel_pre_cand_cap;
    uint32_t *ctrl = hist1 + Pass1Bins;

    const unsigned listed = sel_pre_compact_lds<Threads>(sc, n_kv, cut_shift, prefix >> cut_shift,
                                                         cand_key, cand_pos, ctrl);
    if (cut_shift == Pass0Shift) {
        sel_pre_radix_lds<Threads>(cand_key, listed, Pass1Bins, Pass1Shift, ~0U << Pass0Shift,
                                   hist1, prefix, need);
    }
    sel_pre_radix_lds<Threads>(cand_key, listed, Pass2Bins, 0U, ~0U << Pass1Shift, hist1, prefix,
                               need);
    sel_pre_finish_lds<Threads>(lds, cand_key, cand_pos, ctrl, listed, prefix, top_k, vis);
}

// --- Multi-workgroup parallel DSA top-k selection (small tokens, long context) ---------------

constexpr unsigned sel_fast_threads = 256;
constexpr unsigned sel_fast_waves = sel_fast_threads / wave;
constexpr unsigned sel_fast_max_tokens = 16;
constexpr unsigned sel_fast_min_pos = 32768;
constexpr unsigned sel_fast_wg_buf = 1024;
constexpr unsigned sel_sort_max = 8192; // >= select_cand_cap (5120), power of 2

__device__ void sel_short_emit_lds(const float *sc, unsigned n_kv, unsigned &prefix, unsigned &need,
                                   unsigned (&hist)[radix11_bins],
                                   uint32_t (&cand_key)[select_cand_cap],
                                   uint32_t (&cand_pos)[select_cand_cap], uint32_t *vis)
{
    const unsigned tx = threadIdx.x % select_threads;
    const unsigned cut_hi = prefix >> 21U;
    unsigned listed = 0U;
    for (unsigned base = 0U; base < n_kv; base += select_threads) {
        const unsigned p = base + tx;
        const uint32_t key = p < n_kv ? score_key(sc[p]) : 0U;
        const bool keep = p < n_kv && (key >> 21U) >= cut_hi;
        unsigned cnt = 0U;
        const unsigned rank = rank_among(keep, cnt);
        if (keep && listed + rank < select_cand_cap) {
            cand_key[listed + rank] = key;
            cand_pos[listed + rank] = p;
        }
        listed += cnt;
    }
    listed = std::min(listed, select_cand_cap);
    __syncthreads();
    radix_pass_lds(cand_key, listed, radix11_bins, 10U, ~0U << 21U, hist, prefix, need);
    radix_pass_lds(cand_key, listed, radix10_bins, 0U, ~0U << 10U, hist, prefix, need);
    unsigned taken = 0U;
    unsigned out_n = 0U;
    for (unsigned base = 0U; base < listed; base += select_threads) {
        const unsigned i = base + tx;
        const bool in = i < listed && i < select_cand_cap;
        const uint32_t key = in ? cand_key[i] : 0U;
        const bool tie = in && key == prefix;
        unsigned ties = 0U;
        const unsigned tie_rank = rank_among(tie, ties);
        const bool picked = in && (key > prefix || (tie && taken + tie_rank < need));
        taken += ties;
        unsigned picked_n = 0U;
        const unsigned out_rank = rank_among(picked, picked_n);
        if (picked) {
            vis[out_n + out_rank] = cand_pos[i];
        }
        out_n += picked_n;
    }
}

// Short-context / few-token single-WG selector (tokens <= 16, n_kv <= 32768): 1024 threads (all 32
// waves of a WGP), vectorized float4 11-bit Pass 0 with register zero-score accumulator, and direct
// ascending LDS compaction + emit (no bitonic sort overhead).
__global__ __launch_bounds__(select_threads) void index_select_short_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride, uint32_t *visible)
{
    __shared__ unsigned hist[radix11_bins];
    __shared__ uint32_t cand_key[select_cand_cap];
    __shared__ uint32_t cand_pos[select_cand_cap];

    const size_t t = blockIdx.x;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    const float *sc = scores + t * score_stride;
    uint32_t *vis = visible + t * top_k;
    const unsigned tx = threadIdx.x;
    if (n_kv <= top_k) {
        for (unsigned p = tx; p < n_kv; p += select_threads) {
            vis[p] = p;
        }
        return;
    }

    for (unsigned i = tx; i < radix11_bins; i += select_threads) {
        hist[i] = 0U;
    }
    __syncthreads();

    const auto addr = reinterpret_cast<uintptr_t>(sc);
    unsigned head = (4U - static_cast<unsigned>((addr >> 2U) & 3U)) & 3U;
    head = std::min(head, n_kv);
    if (tx < head) {
        atomicAdd(&hist[score_key(sc[tx]) >> 21U], 1U);
    }
    const auto *sc4 = reinterpret_cast<const float4 *>(sc + head);
    const unsigned n_vec4 = (n_kv - head) >> 2U;
    for (unsigned v = tx; v < n_vec4; v += select_threads) {
        const float4 x = sc4[v];
        atomicAdd(&hist[score_key(x.x) >> 21U], 1U);
        atomicAdd(&hist[score_key(x.y) >> 21U], 1U);
        atomicAdd(&hist[score_key(x.z) >> 21U], 1U);
        atomicAdd(&hist[score_key(x.w) >> 21U], 1U);
    }
    const unsigned tail_start = head + (n_vec4 << 2U);
    if (tx < n_kv - tail_start) {
        atomicAdd(&hist[score_key(sc[tail_start + tx]) >> 21U], 1U);
    }
    __syncthreads();

    unsigned prefix = 0U;
    unsigned need = top_k;
    unsigned total_ge = 0U;
    select_hist_digit(hist, radix11_bins, 21U, prefix, need, total_ge);

    if (total_ge <= select_cand_cap) {
        sel_short_emit_lds(sc, n_kv, prefix, need, hist, cand_key, cand_pos, vis);
        return;
    }

    unsigned ignored = 0U;
    radix_pass_dram(sc, n_kv, radix11_bins, 10U, ~0U << 21U, hist, prefix, need, ignored);
    radix_pass_dram(sc, n_kv, radix10_bins, 0U, ~0U << 10U, hist, prefix, need, ignored);
    select_emit_dram(sc, n_kv, prefix, need, vis);
}

void launch_index_select_single_wg(const float *scores, uint32_t positions, uint32_t top_k,
                                   uint32_t tokens, size_t score_stride, uint32_t *visible,
                                   hipStream_t stream)
{
    if (tokens <= sel_fast_max_tokens &&
        static_cast<size_t>(positions) + tokens <= sel_fast_min_pos) {
        index_select_short_kernel<<<tokens, select_threads, 0, stream>>>(scores, positions, top_k,
                                                                         score_stride, visible);
    } else {
        index_select_kernel<sel_pre_threads, radix13_bins, 19U, radix10_bins, 9U, radix9_bins>
            <<<tokens, sel_pre_threads, 0, stream>>>(scores, positions, top_k, score_stride,
                                                     visible);
    }
}

// Scratch layout for `tokens` <= sel_fast_max_tokens:
//   [0]                          hist[max_tokens][radix11_bins]    (uint32_t)
//   [hist_end]                   meta[max_tokens][8]               (uint32_t)
//     meta[t] = {prefix, need, total_ge, cand_count, refine_flag, cut_shift, hist2_prefix, 0}
//   [meta_end]                   cand_key[max_tokens][cand_cap]    (uint32_t)
//   [cand_key_end]               cand_pos[max_tokens][cand_cap]    (uint32_t)
struct sel_fast_ptrs {
    uint32_t *hist;
    uint32_t *meta;
    uint32_t *cand_key;
    uint32_t *cand_pos;
};

__host__ __device__ sel_fast_ptrs sel_fast_layout(void *scratch, uint32_t max_tokens)
{
    auto *base = static_cast<uint32_t *>(scratch);
    const size_t n_hist = static_cast<size_t>(max_tokens) * radix11_bins;
    const size_t n_meta = static_cast<size_t>(max_tokens) * 8U;
    const size_t n_cand = static_cast<size_t>(max_tokens) * select_cand_cap;
    return {base, base + n_hist, base + n_hist + n_meta, base + n_hist + n_meta + n_cand};
}

__device__ unsigned sel_fast_rank_256(bool flag, unsigned &total)
{
    __shared__ unsigned wc[sel_fast_waves];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const auto bits = static_cast<uint64_t>(__ballot(flag)) & 0xFFFFFFFFULL;
    if (lane == 0U) {
        wc[w] = __popcll(bits);
    }
    __syncthreads();
    if (w == 0U) {
        unsigned v = lane < sel_fast_waves ? wc[lane] : 0U;
        for (unsigned o = 1U; o < sel_fast_waves; o *= 2U) {
            const unsigned u = __shfl_up(v, o, static_cast<int>(wave));
            v += lane >= o ? u : 0U;
        }
        if (lane < sel_fast_waves) {
            wc[lane] = v;
        }
    }
    __syncthreads();
    const unsigned before = w > 0U ? wc[w - 1U] : 0U;
    total = wc[sel_fast_waves - 1U];
    __syncthreads();
    return before + __popcll(bits & ((1ULL << lane) - 1ULL));
}

__device__ void sel_split_bounds(unsigned n_kv, unsigned s, unsigned splits, unsigned &lo,
                                 unsigned &hi)
{
    lo = s == 0U ? 0U : (static_cast<unsigned>((static_cast<uint64_t>(n_kv) * s) / splits) & ~3U);
    hi = s + 1U == splits
             ? n_kv
             : (static_cast<unsigned>((static_cast<uint64_t>(n_kv) * (s + 1U)) / splits) & ~3U);
}

__global__ __launch_bounds__(sel_fast_threads) void index_select_hist_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride, uint32_t *ghist)
{
    __shared__ unsigned lhist[radix11_bins];
    const size_t t = blockIdx.y;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    if (n_kv <= top_k) {
        return;
    }
    for (unsigned i = threadIdx.x; i < radix11_bins; i += sel_fast_threads) {
        lhist[i] = 0U;
    }
    __syncthreads();

    unsigned lo = 0U;
    unsigned hi = 0U;
    sel_split_bounds(n_kv, blockIdx.x, gridDim.x, lo, hi);
    const float *sc = scores + t * score_stride;
    for (unsigned p = lo + threadIdx.x; p < hi; p += sel_fast_threads) {
        atomicAdd(&lhist[score_key(sc[p]) >> 21U], 1U);
    }
    __syncthreads();

    uint32_t *dst = ghist + t * radix11_bins;
    for (unsigned i = threadIdx.x; i < radix11_bins; i += sel_fast_threads) {
        const unsigned c = lhist[i];
        if (c != 0U) {
            atomicAdd(&dst[i], c);
        }
    }
}

__global__ __launch_bounds__(select_threads) void index_select_cut_kernel(uint32_t positions,
                                                                          uint32_t top_k,
                                                                          uint32_t *ghist,
                                                                          uint32_t *meta)
{
    __shared__ unsigned hist[radix11_bins];
    const size_t t = blockIdx.x;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    if (n_kv <= top_k) {
        if (threadIdx.x < 8U) {
            meta[t * 8U + threadIdx.x] = 0U;
        }
        return;
    }
    uint32_t *src = ghist + t * radix11_bins;
    for (unsigned i = threadIdx.x; i < radix11_bins; i += select_threads) {
        hist[i] = src[i];
    }
    __syncthreads();

    unsigned prefix = 0U;
    unsigned need = top_k;
    unsigned total_ge = 0U;
    select_hist_digit(hist, radix11_bins, 21U, prefix, need, total_ge);
    const bool refine = total_ge > select_cand_cap;
    if (refine) {
        for (unsigned i = threadIdx.x; i < radix11_bins; i += select_threads) {
            src[i] = 0U;
        }
    }
    if (threadIdx.x == 0U) {
        meta[t * 8U + 0U] = prefix;
        meta[t * 8U + 1U] = need;
        meta[t * 8U + 2U] = total_ge;
        meta[t * 8U + 3U] = 0U;
        meta[t * 8U + 4U] = refine ? 1U : 0U;
        meta[t * 8U + 5U] = 21U;
        meta[t * 8U + 6U] = prefix;
        meta[t * 8U + 7U] = top_k - need; // strict_above from pass 0
    }
}

// Conditional Pass 2 parallel histogram on bits 20..10 when the top 11-bit bucket held >
// select_cand_cap entries (common at 128K-256K context). Instant no-op when refine == 0.
__global__ __launch_bounds__(sel_fast_threads) void index_select_hist2_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride,
    const uint32_t *meta, uint32_t *ghist)
{
    const size_t t = blockIdx.y;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    if (n_kv <= top_k || meta[t * 8U + 4U] == 0U) {
        return;
    }
    __shared__ unsigned lhist[radix11_bins];
    for (unsigned i = threadIdx.x; i < radix11_bins; i += sel_fast_threads) {
        lhist[i] = 0U;
    }
    __syncthreads();

    const unsigned pfx11 = meta[t * 8U + 6U];
    unsigned lo = 0U;
    unsigned hi = 0U;
    sel_split_bounds(n_kv, blockIdx.x, gridDim.x, lo, hi);
    const float *sc = scores + t * score_stride;
    for (unsigned p = lo + threadIdx.x; p < hi; p += sel_fast_threads) {
        const unsigned key = score_key(sc[p]);
        if ((key & (~0U << 21U)) == pfx11) {
            atomicAdd(&lhist[(key >> 10U) & (radix11_bins - 1U)], 1U);
        }
    }
    __syncthreads();

    uint32_t *dst = ghist + t * radix11_bins;
    for (unsigned i = threadIdx.x; i < radix11_bins; i += sel_fast_threads) {
        const unsigned c = lhist[i];
        if (c != 0U) {
            atomicAdd(&dst[i], c);
        }
    }
}

__global__ __launch_bounds__(select_threads) void index_select_cut2_kernel(uint32_t positions,
                                                                           uint32_t top_k,
                                                                           const uint32_t *ghist,
                                                                           uint32_t *meta)
{
    const size_t t = blockIdx.x;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    if (n_kv <= top_k || meta[t * 8U + 4U] == 0U) {
        return;
    }
    __shared__ unsigned hist[radix11_bins];
    const uint32_t *src = ghist + t * radix11_bins;
    for (unsigned i = threadIdx.x; i < radix11_bins; i += select_threads) {
        hist[i] = src[i];
    }
    __syncthreads();

    unsigned prefix = meta[t * 8U + 0U];
    unsigned need = meta[t * 8U + 1U];
    unsigned in_pfx_ge = 0U;
    select_hist_digit(hist, radix11_bins, 10U, prefix, need, in_pfx_ge);
    const unsigned strict_above = meta[t * 8U + 7U];
    if (threadIdx.x == 0U) {
        meta[t * 8U + 0U] = prefix;
        meta[t * 8U + 1U] = need;
        meta[t * 8U + 2U] = strict_above + in_pfx_ge;
        meta[t * 8U + 3U] = 0U;
        meta[t * 8U + 5U] = 10U;
    }
}

__device__ void sel_compact_flush(const uint32_t (&lkey)[sel_fast_wg_buf],
                                  const uint32_t (&lpos)[sel_fast_wg_buf], unsigned count,
                                  uint32_t *counter, unsigned &wg_base, uint32_t *gkey,
                                  uint32_t *gpos)
{
    const unsigned n = min(count, sel_fast_wg_buf);
    if (n == 0U) {
        return;
    }
    if (threadIdx.x == 0U) {
        wg_base = atomicAdd(counter, n);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += sel_fast_threads) {
        const unsigned dst = wg_base + i;
        if (dst < select_cand_cap) {
            gkey[dst] = lkey[i];
            gpos[dst] = lpos[i];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(sel_fast_threads) void index_select_compact_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride, uint32_t *meta,
    uint32_t *cand_key_all, uint32_t *cand_pos_all)
{
    __shared__ uint32_t lkey[sel_fast_wg_buf];
    __shared__ uint32_t lpos[sel_fast_wg_buf];
    __shared__ unsigned wg_base;

    const size_t t = blockIdx.y;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    const unsigned total_ge = meta[t * 8U + 2U];
    if (n_kv <= top_k || total_ge > select_cand_cap) {
        return;
    }
    const unsigned shift = meta[t * 8U + 5U];
    const unsigned cut_hi = meta[t * 8U + 0U] >> shift;
    uint32_t *gkey = cand_key_all + t * select_cand_cap;
    uint32_t *gpos = cand_pos_all + t * select_cand_cap;

    unsigned lo = 0U;
    unsigned hi = 0U;
    sel_split_bounds(n_kv, blockIdx.x, gridDim.x, lo, hi);
    const float *sc = scores + t * score_stride;
    unsigned buffered = 0U;
    for (unsigned base = lo; base < hi; base += sel_fast_threads) {
        const unsigned p = base + threadIdx.x;
        const unsigned key = p < hi ? score_key(sc[p]) : 0U;
        const bool keep = p < hi && (key >> shift) >= cut_hi;
        unsigned cnt = 0U;
        const unsigned rank = sel_fast_rank_256(keep, cnt);
        if (buffered + cnt > sel_fast_wg_buf) {
            sel_compact_flush(lkey, lpos, buffered, &meta[t * 8U + 3U], wg_base, gkey, gpos);
            buffered = 0U;
        }
        const unsigned slot = buffered + rank;
        if (keep && rank < sel_fast_wg_buf && slot < sel_fast_wg_buf) {
            lkey[slot] = key;
            lpos[slot] = p;
        }
        buffered = min(buffered + cnt, sel_fast_wg_buf);
        __syncthreads();
    }
    sel_compact_flush(lkey, lpos, buffered, &meta[t * 8U + 3U], wg_base, gkey, gpos);
}

__device__ unsigned next_pow2_u32(unsigned n)
{
    unsigned p = 1U;
    while (p < n) {
        p <<= 1U;
    }
    return p;
}

__device__ void bitonic_sort_u32_lds(uint32_t *buf, unsigned n_pow2)
{
    for (unsigned k = 2U; k <= n_pow2; k <<= 1U) {
        for (unsigned j = k >> 1U; j > 0U; j >>= 1U) {
            for (unsigned idx = threadIdx.x; idx < n_pow2 / 2U; idx += select_threads) {
                const unsigned block = idx / j;
                const unsigned off = idx & (j - 1U);
                const unsigned i = block * (2U * j) + off;
                const unsigned ixj = i + j;
                const bool asc = (i & k) == 0U;
                const uint32_t a = buf[i];
                const uint32_t b = buf[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    buf[i] = b;
                    buf[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

union sel_finish_lds {
    struct {
        unsigned hist[radix11_bins];
        uint32_t cand_key[select_cand_cap];
        uint32_t cand_pos[select_cand_cap];
    } p;
    uint32_t sort_buf[sel_sort_max];
};

__device__ void sel_finish_partition(const uint32_t *cand_key, const uint32_t *cand_pos,
                                     unsigned listed, unsigned prefix, unsigned top_k,
                                     uint32_t *vis, uint32_t *gpos, unsigned &n_gt_out,
                                     unsigned &n_tie_out)
{
    unsigned n_gt = 0U;
    unsigned n_tie = 0U;
    for (unsigned base = 0U; base < listed; base += select_threads) {
        const unsigned i = base + threadIdx.x;
        const unsigned key = i < listed ? cand_key[i] : 0U;
        const bool gt = i < listed && key > prefix;
        const bool tie = i < listed && key == prefix;
        unsigned gt_cnt = 0U;
        const unsigned gt_rank = rank_among(gt, gt_cnt);
        if (gt && n_gt + gt_rank < top_k) {
            vis[n_gt + gt_rank] = cand_pos[i];
        }
        n_gt += gt_cnt;
        unsigned tie_cnt = 0U;
        const unsigned tie_rank = rank_among(tie, tie_cnt);
        if (tie) {
            gpos[n_tie + tie_rank] = cand_pos[i];
        }
        n_tie += tie_cnt;
    }
    __syncthreads();
    n_gt_out = n_gt;
    n_tie_out = n_tie;
}

__device__ void sel_finish_pick_ties(uint32_t *sort_buf, const uint32_t *gpos, unsigned n_tie,
                                     unsigned n_gt, unsigned want_ties, uint32_t *vis)
{
    if (want_ties == 0U) {
        return;
    }
    if (n_tie <= want_ties) {
        for (unsigned i = threadIdx.x; i < n_tie; i += select_threads) {
            vis[n_gt + i] = gpos[i];
        }
        __syncthreads();
        return;
    }
    const unsigned tie_pow2 = next_pow2_u32(n_tie);
    for (unsigned i = threadIdx.x; i < tie_pow2; i += select_threads) {
        sort_buf[i] = i < n_tie ? gpos[i] : UINT32_MAX;
    }
    __syncthreads();
    bitonic_sort_u32_lds(sort_buf, tie_pow2);
    for (unsigned i = threadIdx.x; i < want_ties; i += select_threads) {
        vis[n_gt + i] = sort_buf[i];
    }
    __syncthreads();
}

__device__ void sel_finish_sort_vis(uint32_t *sort_buf, uint32_t *vis, unsigned top_k)
{
    const unsigned out_pow2 = next_pow2_u32(top_k);
    for (unsigned i = threadIdx.x; i < out_pow2; i += select_threads) {
        sort_buf[i] = i < top_k ? vis[i] : UINT32_MAX;
    }
    __syncthreads();
    bitonic_sort_u32_lds(sort_buf, out_pow2);
    for (unsigned i = threadIdx.x; i < top_k; i += select_threads) {
        vis[i] = sort_buf[i];
    }
}

__global__ __launch_bounds__(select_threads) void index_select_finish_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride,
    const uint32_t *meta, const uint32_t *cand_key_all, uint32_t *cand_pos_all, uint32_t *visible)
{
    __shared__ sel_finish_lds s;

    const size_t t = blockIdx.x;
    const unsigned n_kv = positions + static_cast<unsigned>(t);
    const float *sc = scores + t * score_stride;
    uint32_t *vis = visible + t * top_k;
    if (n_kv <= top_k) {
        for (unsigned p = threadIdx.x; p < n_kv; p += select_threads) {
            vis[p] = p;
        }
        return;
    }
    unsigned prefix = meta[t * 8U + 0U];
    unsigned need = meta[t * 8U + 1U];
    const unsigned total_ge = meta[t * 8U + 2U];
    const unsigned shift = meta[t * 8U + 5U];

    if (total_ge > select_cand_cap) {
        unsigned ignored = 0U;
        if (shift == 21U) {
            radix_pass_dram(sc, n_kv, radix11_bins, 10U, ~0U << 21U, s.p.hist, prefix, need,
                            ignored);
        }
        radix_pass_dram(sc, n_kv, radix10_bins, 0U, ~0U << 10U, s.p.hist, prefix, need, ignored);
        select_emit_dram(sc, n_kv, prefix, need, vis);
        return;
    }

    const unsigned listed = min(meta[t * 8U + 3U], select_cand_cap);
    const uint32_t *gkey = cand_key_all + t * select_cand_cap;
    uint32_t *gpos = cand_pos_all + t * select_cand_cap;
    for (unsigned i = threadIdx.x; i < listed; i += select_threads) {
        s.p.cand_key[i] = gkey[i];
        s.p.cand_pos[i] = gpos[i];
    }
    __syncthreads();

    if (shift == 21U) {
        radix_pass_lds(s.p.cand_key, listed, radix11_bins, 10U, ~0U << 21U, s.p.hist, prefix, need);
    }
    radix_pass_lds(s.p.cand_key, listed, radix10_bins, 0U, ~0U << 10U, s.p.hist, prefix, need);

    unsigned n_gt = 0U;
    unsigned n_tie = 0U;
    sel_finish_partition(s.p.cand_key, s.p.cand_pos, listed, prefix, top_k, vis, gpos, n_gt, n_tie);
    const unsigned want_ties = top_k > n_gt ? top_k - n_gt : 0U;
    sel_finish_pick_ties(s.sort_buf, gpos, n_tie, n_gt, want_ties, vis);
    sel_finish_sort_vis(s.sort_buf, vis, top_k);
}

struct split_sparse_lds {
    split_lds base;
    uint32_t pos[tile];
};

__device__ void score_tile_sparse(const uint16_t *k, const uint16_t *v, const uint32_t *pos,
                                  uint32_t n, uint32_t heads, uint32_t dim, float scale,
                                  const float (&query)[heads_max][per_lane], split_lds &s)
{
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const uint32_t pieces = dim / per_lane;
    for (uint32_t i = threadIdx.x; i < n * pieces; i += threads) {
        const uint32_t r = i / pieces;
        const uint32_t c = i % pieces;
        s.v[r][c] = *reinterpret_cast<const uint4 *>(v + static_cast<size_t>(pos[r]) * dim +
                                                     size_t{per_lane} * c);
    }
    for (uint32_t j = w; j < n; j += waves_per_group) {
        float key[per_lane] = {};
        if (lane < pieces) {
            unpack(*reinterpret_cast<const uint4 *>(k + static_cast<size_t>(pos[j]) * dim +
                                                    size_t{per_lane} * lane),
                   key);
        }
        float dots[heads_max];
#pragma unroll
        for (unsigned h = 0; h < heads_max; h++) {
            float d = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < per_lane; i++) {
                d = fmaf(query[h][i], key[i], d);
            }
            dots[h] = d;
        }
        const float dot = heads_sum(dots, lane);
        const unsigned h = lane / 2;
        if (lane % 2 == 0 && h < heads) {
            s.scores[h][j] = dot * scale;
        }
    }
}

__global__ __launch_bounds__(threads) void attention_split_sparse_kernel(
    const float *q, const uint16_t *k, const uint16_t *v, const uint32_t *visible, uint32_t seen,
    uint32_t top_k, uint32_t runs_cap, uint32_t heads, uint32_t dim, float scale, float *part)
{
    __shared__ split_sparse_lds s;
    const uint32_t token = blockIdx.y;
    const uint32_t count = min(seen + token, top_k);
    const split sp = split_of(count);
    if (blockIdx.x >= sp.runs) {
        return;
    }
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const bool live = lane < dim / per_lane;
    float query[heads_max][per_lane];
    load_query(q + static_cast<size_t>(token) * heads * dim, heads, dim, lane, live, query);
    head_sum sums[2];
    const uint32_t *vis = visible + static_cast<size_t>(token) * top_k;
    const uint32_t first = blockIdx.x * sp.per;
    const uint32_t end = min(first + sp.per, sp.tiles);
    for (uint32_t t = first; t < end; t++) {
        const uint32_t p0 = t * tile;
        const uint32_t n = min(tile, count - p0);
        if (threadIdx.x < n) {
            s.pos[threadIdx.x] = vis[p0 + threadIdx.x];
        }
        __syncthreads();
        score_tile_sparse(k, v, s.pos, n, heads, dim, scale, query, s.base);
        __syncthreads();
        sum_tile(s.base, n, heads, live, sums);
        __syncthreads();
    }
    const size_t part_row = (static_cast<size_t>(token) * runs_cap + blockIdx.x) * heads;
#pragma unroll
    for (unsigned a = 0; a < 2; a++) {
        const unsigned h = w + a * waves_per_group;
        if (h < heads) {
            sums[a].write(part + (part_row + h) * (dim + 2), dim, lane, live);
        }
    }
}

__global__ __launch_bounds__(threads) void attention_merge_sparse_kernel(
    const float *part, uint32_t seen, uint32_t top_k, uint32_t runs_cap, uint32_t dim, float *out)
{
    const uint32_t heads = gridDim.x;
    const uint32_t token = blockIdx.y;
    const uint32_t count = min(seen + token, top_k);
    const split sp = split_of(count);
    const size_t stride = static_cast<size_t>(heads) * (dim + 2);
    const float *at =
        part + (static_cast<size_t>(token) * runs_cap * heads + blockIdx.x) * (dim + 2);
    float most = -INFINITY;
    for (uint32_t r = 0; r < sp.runs; r++) {
        most = fmaxf(most, at[r * stride + dim]);
    }
    if (threadIdx.x >= dim) {
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint32_t r = 0; r < sp.runs; r++) {
        const float *run = at + r * stride;
        const float factor = expf(run[dim] - most);
        total = fmaf(factor, run[dim + 1], total);
        acc = fmaf(factor, run[threadIdx.x], acc);
    }
    out[(static_cast<size_t>(token) * heads + blockIdx.x) * dim + threadIdx.x] = acc / total;
}

struct tree_ancestors {
    uint8_t chain[RF_BATCH_MAX][RF_BATCH_MAX];
    uint8_t depth[RF_BATCH_MAX];
    uint8_t mask[RF_BATCH_MAX];
    uint8_t first;
};

bool build_tree_ancestors(const rf_nemochonk_tree *tree, uint32_t tokens, tree_ancestors &out,
                          uint32_t &max_depth)
{
    if (tree == nullptr || tokens == 0 || tokens > RF_BATCH_MAX || tree->first >= RF_BATCH_MAX ||
        static_cast<uint32_t>(tree->first) + tokens > RF_BATCH_MAX || tree->parent[0] != -1) {
        return false;
    }
    const uint32_t total = static_cast<uint32_t>(tree->first) + tokens;
    out = {};
    out.first = tree->first;
    max_depth = 0;
    for (uint32_t t = 0; t < total; t++) {
        const int8_t p = tree->parent[t];
        if (t == 0) {
            out.depth[0] = 0;
            out.chain[0][0] = 0;
            out.mask[0] = 1U;
            continue;
        }
        if (p < 0 || static_cast<uint32_t>(p) >= t) {
            return false;
        }
        const uint32_t pu = static_cast<uint8_t>(p);
        const uint8_t pd = out.depth[pu];
        out.depth[t] = static_cast<uint8_t>(pd + 1U);
        for (uint8_t d = 0; d <= pd; d++) {
            out.chain[t][d] = out.chain[pu][d];
        }
        out.chain[t][pd + 1U] = static_cast<uint8_t>(t);
        out.mask[t] = static_cast<uint8_t>(out.mask[pu] | (1U << t));
        if (t >= tree->first && out.depth[t] > max_depth) {
            max_depth = out.depth[t];
        }
    }
    return true;
}

__global__ __launch_bounds__(threads) void attention_split_tree_kernel(
    const float *q, const uint16_t *k, const uint16_t *v, uint32_t seen, uint32_t heads,
    uint32_t dim, float scale, tree_ancestors anc, float *part)
{
    __shared__ split_sparse_lds s;
    const uint32_t token = blockIdx.y;
    const uint32_t node = static_cast<uint32_t>(anc.first) + token;
    const uint32_t ctx_len = seen - 1U;
    const uint32_t depth = anc.depth[node];
    const uint32_t n_vis = seen + depth;
    const split sp = split_of(n_vis);
    if (blockIdx.x >= sp.runs) {
        return;
    }
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const bool live = lane < dim / per_lane;
    float query[heads_max][per_lane];
    load_query(q + static_cast<size_t>(token) * heads * dim, heads, dim, lane, live, query);
    head_sum sums[2];
    const uint32_t first = blockIdx.x * sp.per;
    const uint32_t end = min(first + sp.per, sp.tiles);
    for (uint32_t t = first; t < end; t++) {
        const uint32_t p0 = t * tile;
        const uint32_t n = min(tile, n_vis - p0);
        if (p0 + n <= ctx_len) {
            score_tile(k, v, p0, n, heads, dim, scale, query, s.base);
        } else {
            if (threadIdx.x < n) {
                const uint32_t vp = p0 + threadIdx.x;
                s.pos[threadIdx.x] = vp < ctx_len ? vp : ctx_len + anc.chain[node][vp - ctx_len];
            }
            __syncthreads();
            score_tile_sparse(k, v, s.pos, n, heads, dim, scale, query, s.base);
        }
        __syncthreads();
        sum_tile(s.base, n, heads, live, sums);
        __syncthreads();
    }
    const size_t part_row =
        (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS + blockIdx.x) * heads;
#pragma unroll
    for (unsigned a = 0; a < 2; a++) {
        const unsigned h = w + a * waves_per_group;
        if (h < heads) {
            sums[a].write(part + (part_row + h) * (dim + 2), dim, lane, live);
        }
    }
}

__global__ __launch_bounds__(threads) void attention_merge_tree_kernel(const float *part,
                                                                       uint32_t seen, uint32_t dim,
                                                                       tree_ancestors anc,
                                                                       float *out)
{
    const uint32_t heads = gridDim.x;
    const uint32_t token = blockIdx.y;
    const uint32_t node = static_cast<uint32_t>(anc.first) + token;
    const split sp = split_of(seen + anc.depth[node]);
    const size_t stride = static_cast<size_t>(heads) * (dim + 2);
    const float *at =
        part + (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS * heads + blockIdx.x) *
                   (dim + 2);
    float most = -INFINITY;
    for (uint32_t r = 0; r < sp.runs; r++) {
        most = fmaxf(most, at[r * stride + dim]);
    }
    if (threadIdx.x >= dim) {
        return;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint32_t r = 0; r < sp.runs; r++) {
        const float *run = at + r * stride;
        const float factor = expf(run[dim] - most);
        total = fmaf(factor, run[dim + 1], total);
        acc = fmaf(factor, run[threadIdx.x], acc);
    }
    out[(static_cast<size_t>(token) * heads + blockIdx.x) * dim + threadIdx.x] = acc / total;
}

__device__ bool tree_key_visible(size_t p, size_t ctx_len, size_t max_vis, uint8_t mask)
{
    if (p < ctx_len) {
        return true;
    }
    return p < max_vis && ((static_cast<unsigned>(mask) >> (p - ctx_len)) & 1U) != 0U;
}

template <bool Int8>
__device__ void idx_wmma_store_tree_4tok(float *scores, size_t score_stride, size_t ctx_len,
                                         size_t max_vis, const tree_ancestors &anc, uint32_t t0,
                                         uint32_t t_count, uint32_t dt_base, size_t p_out, float ks,
                                         const float sc[4])
{
    const uint32_t dt_lim = min(4U, t_count - dt_base);
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        if (i < dt_lim) {
            const uint32_t tok = t0 + dt_base + i;
            const uint32_t node = static_cast<uint32_t>(anc.first) + tok;
            const float val = Int8 ? sc[i] * ks : sc[i];
            scores[static_cast<size_t>(tok) * score_stride + p_out] =
                tree_key_visible(p_out, ctx_len, max_vis, anc.mask[node]) ? val : -INFINITY;
        }
    }
}

template <bool Int8>
__global__ __launch_bounds__(idx_wmma_threads) void index_score_tree_wmma_kernel(
    const float *q, const void *keys, const float *key_scales, const void *pfx_keys,
    const float *pfx_scales, uint32_t prefix_len, const float *weights, uint32_t positions,
    uint32_t tokens, tree_ancestors anc, float scale, size_t score_stride, float *scores)
{
    __shared__ idx_wmma_lds s;
    const uint32_t t0 = blockIdx.y * idx_wmma_t_tile;
    const uint32_t t_count = min(idx_wmma_t_tile, tokens - t0);
    idx_wmma_load_q(q, weights, t0, t_count, scale, s);
    __syncthreads();

    const unsigned kw = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane >> 4U;
    const unsigned col = lane & 15U;
    const size_t wg_p0 = static_cast<size_t>(blockIdx.x) * idx_wmma_k_tile;
    const size_t ctx_len = static_cast<size_t>(positions) - 1U;
    const size_t max_vis = ctx_len + anc.first + tokens;
    const unsigned m_tiles = (t_count + 3U) / 4U;

    for (unsigned step = 0; step < idx_wmma_k_iters; step++) {
        const size_t p_step = wg_p0 + static_cast<size_t>(step) * idx_wmma_k_step;
        if (p_step >= score_stride) {
            return;
        }
        const size_t p_out = p_step + static_cast<size_t>(kw) * 16U + col;
        const bool write_lane = half == 0U && p_out < score_stride;
        if (p_step >= max_vis) {
            if (write_lane) {
                idx_wmma_write_neg_inf(scores, score_stride, t0, t_count, p_out);
            }
            continue;
        }
        const bool in_pfx = prefix_len > 0U && p_step < prefix_len;
        const void *step_keys = in_pfx ? pfx_keys : keys;
        const float *step_scales = in_pfx ? pfx_scales : key_scales;
        const size_t step_off = in_pfx ? 0U : prefix_len;
        __syncthreads();
        idx_wmma_load_k_any<Int8>(step_keys, p_step - step_off, max_vis - step_off, s.k);
        __syncthreads();

        const float ks =
            (Int8 && write_lane && p_out < max_vis) ? step_scales[p_out - step_off] : 1.0f;
        for (unsigned mt = 0; mt < m_tiles; mt++) {
            const float8 d = idx_wmma_dot_tile(s, mt * 16U, kw, col);
            float sc[4];
            idx_wmma_reduce_4tok(d, s.w + static_cast<size_t>(mt) * 4U, half, sc);
            if (write_lane) {
                idx_wmma_store_tree_4tok<Int8>(scores, score_stride, ctx_len, max_vis, anc, t0,
                                               t_count, mt * 4U, p_out, ks, sc);
            }
        }
    }
}

template <bool Int8>
__global__ __launch_bounds__(idx_threads) void index_score_tree_kernel(
    const float *q, const void *keys, const float *key_scales, const void *pfx_keys,
    const float *pfx_scales, uint32_t prefix_len, const float *weights, uint32_t positions,
    uint32_t heads, uint32_t dim, uint32_t tokens, tree_ancestors anc, float scale,
    size_t score_stride, float *scores)
{
    __shared__ float qs[idx_t_tile][idx_q_max];
    __shared__ float ws[idx_t_tile][RF_NEMOCHONK_INDEXER_HEADS_MAX];

    const uint32_t t0 = blockIdx.y * idx_t_tile;
    const uint32_t t_count = min(idx_t_tile, tokens - t0);
    idx_scalar_load_q(q, weights, t0, t_count, heads, dim, scale, qs, ws);

    const unsigned key_in_step = threadIdx.x / idx_lanes_per_key;
    const unsigned lane16 = threadIdx.x % idx_lanes_per_key;
    const size_t base_p = static_cast<size_t>(blockIdx.x) * idx_keys_per_group + key_in_step;
    const size_t ctx_len = static_cast<size_t>(positions) - 1U;
    const size_t max_vis = ctx_len + anc.first + tokens;
    const unsigned words = dim / 8;
    const bool fast4 = heads == 4 && dim == 128;

    for (unsigned step = 0; step < idx_key_steps; step++) {
        const size_t p = base_p + static_cast<size_t>(step) * idx_keys_per_step;
        if (p >= score_stride) {
            return;
        }
        float kv[8] = {};
        const float ks = idx_scalar_load_split_k<Int8>(
            keys, key_scales, pfx_keys, pfx_scales, prefix_len, p, max_vis, dim, words, lane16, kv);
        for (uint32_t dt = 0; dt < t_count; dt++) {
            const uint32_t tok = t0 + dt;
            const uint32_t node = static_cast<uint32_t>(anc.first) + tok;
            const bool vis = tree_key_visible(p, ctx_len, max_vis, anc.mask[node]);
            const float raw_score =
                vis ? index_score_eval(qs[dt], ws[dt], kv, heads, dim, words, lane16, fast4)
                    : -INFINITY;
            const float score = (Int8 && vis) ? raw_score * ks : raw_score;
            if (lane16 == 0) {
                scores[static_cast<size_t>(tok) * score_stride + p] = score;
            }
        }
    }
}

// --- WMMA Split-K LDS-Q MQA decode/batch & Q4/split-slab prefill -----------------------------

constexpr unsigned wmma_kv_tile = 16U;
constexpr unsigned wmma_dec_waves = 4U; // 4 waves = 128 threads, 64 dims (4 D-tiles) per wave
constexpr unsigned wmma_dec_threads = wmma_dec_waves * wave;
constexpr unsigned wmma_sparse_splits =
    32U;                              // 64 keys/split at top_k=2048 -> 32 WGs (128 waves) T=1
constexpr unsigned wmma_sc_row = 18U; // padded scores stride (bank-conflict-free)

__host__ __device__ split split_of_wmma(uint32_t count, uint32_t limit)
{
    const uint32_t tiles = (count + wmma_kv_tile - 1U) / wmma_kv_tile;
    const uint32_t per = (tiles + limit - 1U) / limit;
    return {tiles, per, (tiles + per - 1U) / per};
}

template <bool Q4>
__device__ inline const uint8_t *kv_row_ptr(const rf_nemochonk_kv_view &kv, bool is_v, uint32_t pos)
{
    const bool in_pfx = kv.prefix_len > 0U && pos < kv.prefix_len;
    const void *pfx_ptr = is_v ? kv.prefix_v : kv.prefix_k;
    const void *tail_ptr = is_v ? kv.v : kv.k;
    const void *base = in_pfx ? pfx_ptr : tail_ptr;
    const uint32_t slot = in_pfx ? pos : pos - kv.prefix_len;
    constexpr size_t stride =
        Q4 ? static_cast<size_t>(RF_NEMOCHONK_KV_Q4_ROW_BYTES) : size_t{flash_dim} * 2U;
    return static_cast<const uint8_t *>(base) + static_cast<size_t>(slot) * stride;
}

__device__ inline void unpack_q4_8(const uint8_t *row_ptr, unsigned blk8, half4 &lo4, half4 &hi4)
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

// 4-wave D-split LDS layout: 8,448 + 12,672 = 21,120 B (20.6 KiB -> 3 WGs/CU = 12 waves/CU).
struct wmma_split_lds {
    _Float16 q[16][row]; // 8,448 B
    union {
        _Float16 k[wmma_kv_tile][row];             // 8,448 B
        float sc[wmma_dec_waves][16][wmma_sc_row]; // 4,608 B
        _Float16 v[8][33][v_row];                  // 12,672 B
    };
};

constexpr float k_log2e = 1.4426950408889634f;
__device__ __forceinline__ float fast_expf(float x)
{
    return exp2f(x * k_log2e);
}

__device__ __forceinline__ void wmma_split_load_q(const float *qt, _Float16 dst[16][row])
{
    for (unsigned i = threadIdx.x; i < 16U * (flash_dim / 4U); i += wmma_dec_threads) {
        const unsigned h = i / (flash_dim / 4U);
        const unsigned c = 4U * (i % (flash_dim / 4U));
        const float4 x =
            *reinterpret_cast<const float4 *>(qt + static_cast<size_t>(h) * flash_dim + c);
        *reinterpret_cast<half4 *>(&dst[h][c]) =
            half4{static_cast<_Float16>(x.x), static_cast<_Float16>(x.y),
                  static_cast<_Float16>(x.z), static_cast<_Float16>(x.w)};
    }
}

__device__ __forceinline__ void unpack_q4_group32_to_k(uint4 kw, _Float16 sc_h, _Float16 *dst)
{
    const half2 sc{sc_h, sc_h};
    constexpr half2 bias{1032.0f16, 1032.0f16};
    const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
    for (unsigned u = 0U; u < 4U; u++) {
        const uint32_t lo = words[u] & 0x0F0F0F0FU;
        const uint32_t hi = (words[u] >> 4U) & 0x0F0F0F0FU;
        const half2 h0 = (plus_1024(lo, 0) - bias) * sc;
        const half2 h1 = (plus_1024(lo, 1) - bias) * sc;
        const half2 h2 = (plus_1024(hi, 0) - bias) * sc;
        const half2 h3 = (plus_1024(hi, 1) - bias) * sc;
        *reinterpret_cast<half4 *>(dst + static_cast<size_t>(u) * 8U) =
            half4{h0.x, h0.y, h1.x, h1.y};
        *reinterpret_cast<half4 *>(dst + static_cast<size_t>(u) * 8U + 4U) =
            half4{h2.x, h2.y, h3.x, h3.y};
    }
}

__device__ __forceinline__ void unpack_q4_group32_to_v(uint4 vw, _Float16 sc_h, unsigned row_idx,
                                                       _Float16 (&v_grp)[33][v_row])
{
    const half2 sc{sc_h, sc_h};
    constexpr half2 bias{1032.0f16, 1032.0f16};
    const uint32_t words[4] = {vw.x, vw.y, vw.z, vw.w};
#pragma unroll
    for (unsigned u = 0U; u < 4U; u++) {
        const uint32_t lo = words[u] & 0x0F0F0F0FU;
        const uint32_t hi = (words[u] >> 4U) & 0x0F0F0F0FU;
        const half2 h0 = (plus_1024(lo, 0) - bias) * sc;
        const half2 h1 = (plus_1024(lo, 1) - bias) * sc;
        const half2 h2 = (plus_1024(hi, 0) - bias) * sc;
        const half2 h3 = (plus_1024(hi, 1) - bias) * sc;
        v_grp[u * 8U + 0U][row_idx] = h0.x;
        v_grp[u * 8U + 1U][row_idx] = h0.y;
        v_grp[u * 8U + 2U][row_idx] = h1.x;
        v_grp[u * 8U + 3U][row_idx] = h1.y;
        v_grp[u * 8U + 4U][row_idx] = h2.x;
        v_grp[u * 8U + 5U][row_idx] = h2.y;
        v_grp[u * 8U + 6U][row_idx] = h3.x;
        v_grp[u * 8U + 7U][row_idx] = h3.y;
    }
}

// Each wave owns 4 D-tiles (64 dims -> only 32 VGPRs for acc!).
class wmma_split_state
{
  public:
    __device__ __forceinline__ half16 weigh(const float (&l)[8], unsigned half)
    {
        float block_max = -INFINITY;
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            block_max = fmaxf(block_max, l[i]);
        }
        block_max = fmaxf(block_max, __shfl_xor(block_max, 16, wave));
        const float m_new = fmaxf(m, block_max);
        const float factor = m > -INFINITY ? fast_expf(m - m_new) : 0.0f;
        m = m_new;
        sum *= factor;
#pragma unroll
        for (unsigned b = 0U; b < 4U; b++) {
            acc[b] *= factor;
        }
        half16 pf = {};
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const float p = l[i] > -INFINITY ? fast_expf(l[i] - m) : 0.0f;
            sum += p;
            const float other = __shfl_xor(p, 16, wave);
            pf[2U * i] = static_cast<_Float16>(half == 0U ? p : other);
            pf[2U * i + 1U] = static_cast<_Float16>(half == 0U ? other : p);
        }
        return pf;
    }

    __device__ __forceinline__ void mma_v_slice(unsigned w, unsigned h_lane, const half16 &pf,
                                                const _Float16 (&v_lds)[8][33][v_row])
    {
#pragma unroll
        for (unsigned b = 0U; b < 4U; b++) {
            const unsigned g = 2U * w + (b >> 1U);
            const unsigned r = (b & 1U) * 16U + h_lane;
            const half16 vf = b_vec128(&v_lds[g][r][0]);
            acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
        }
    }

    __device__ __forceinline__ void write_part(float *part, size_t part_row, unsigned w,
                                               unsigned lane) const
    {
        const unsigned h = lane % 16U;
        const unsigned half = lane / 16U;
        const float total = sum + __shfl_xor(sum, 16, wave);
        float *dst = part + (part_row + h) * (flash_dim + 2U);
#pragma unroll
        for (unsigned b = 0U; b < 4U; b++) {
            const unsigned d0 = (4U * w + b) * 16U;
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                dst[d0 + 2U * i + half] = acc[b][i];
            }
        }
        if (w == 0U && half == 0U) {
            dst[flash_dim] = m;
            dst[flash_dim + 1U] = total;
        }
    }

    __device__ __forceinline__ void write_out(float *out, uint32_t token, unsigned w,
                                              unsigned lane) const
    {
        const unsigned h = lane % 16U;
        const unsigned half = lane / 16U;
        const float total = sum + __shfl_xor(sum, 16, wave);
        const float inv = 1.0f / total;
        float *dst = out + (static_cast<size_t>(token) * 16U + h) * flash_dim;
#pragma unroll
        for (unsigned b = 0U; b < 4U; b++) {
            const unsigned d0 = (4U * w + b) * 16U;
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                dst[d0 + 2U * i + half] = acc[b][i] * inv;
            }
        }
    }

  private:
    float8 acc[4] = {};
    float m = -INFINITY;
    float sum = 0.0f;
};

template <bool Q4> struct wmma_v_reg {
    uint4 f0;
    uint4 f1;
    uint4 f2;
    uint4 f3;
};

template <> struct wmma_v_reg<true> {
    uint4 q4;
    _Float16 sc;
};

template <bool Q4>
__device__ __forceinline__ wmma_v_reg<Q4>
wmma_load_kv_regs(const rf_nemochonk_kv_view &kv, uint32_t pos, bool live, unsigned r_idx,
                  unsigned grp, _Float16 (&k_lds)[wmma_kv_tile][row])
{
    const size_t grp_off = static_cast<size_t>(grp) * 32U;
    if constexpr (Q4) {
        uint4 k_q4 = {0x88888888U, 0x88888888U, 0x88888888U, 0x88888888U};
        _Float16 k_sc = static_cast<_Float16>(0.0f);
        wmma_v_reg<true> vr = {{0x88888888U, 0x88888888U, 0x88888888U, 0x88888888U},
                               static_cast<_Float16>(0.0f)};
        if (live) {
            const uint8_t *kp = kv_row_ptr<true>(kv, false, pos);
            const uint8_t *vp = kv_row_ptr<true>(kv, true, pos);
            k_q4 = reinterpret_cast<const uint4 *>(kp)[grp];
            k_sc = reinterpret_cast<const _Float16 *>(kp + 128U)[grp];
            vr.q4 = reinterpret_cast<const uint4 *>(vp)[grp];
            vr.sc = reinterpret_cast<const _Float16 *>(vp + 128U)[grp];
        }
        unpack_q4_group32_to_k(k_q4, k_sc, &k_lds[r_idx][grp_off]);
        return vr;
    } else {
        uint4 kf0 = {};
        uint4 kf1 = {};
        uint4 kf2 = {};
        uint4 kf3 = {};
        wmma_v_reg<false> vr = {};
        if (live) {
            const auto *kp = reinterpret_cast<const uint4 *>(kv_row_ptr<false>(kv, false, pos));
            const auto *vp = reinterpret_cast<const uint4 *>(kv_row_ptr<false>(kv, true, pos));
            const size_t v_off = static_cast<size_t>(grp) * 4U;
            kf0 = kp[v_off + 0U];
            kf1 = kp[v_off + 1U];
            kf2 = kp[v_off + 2U];
            kf3 = kp[v_off + 3U];
            vr.f0 = vp[v_off + 0U];
            vr.f1 = vp[v_off + 1U];
            vr.f2 = vp[v_off + 2U];
            vr.f3 = vp[v_off + 3U];
        }
        *reinterpret_cast<uint4 *>(&k_lds[r_idx][grp_off + 0U]) = kf0;
        *reinterpret_cast<uint4 *>(&k_lds[r_idx][grp_off + 8U]) = kf1;
        *reinterpret_cast<uint4 *>(&k_lds[r_idx][grp_off + 16U]) = kf2;
        *reinterpret_cast<uint4 *>(&k_lds[r_idx][grp_off + 24U]) = kf3;
        return vr;
    }
}

template <bool Q4>
__device__ __forceinline__ void wmma_split_tile_step(const rf_nemochonk_kv_view &kv, uint32_t pos,
                                                     uint32_t n, float scale, unsigned w,
                                                     unsigned half, unsigned h_lane,
                                                     wmma_split_lds &s, wmma_split_state &st)
{
    const unsigned r_idx = (threadIdx.x / 8U) % wmma_kv_tile; // 0..15 (key in tile)
    const unsigned grp = threadIdx.x % 8U;                    // 0..7 (32-dim group)
    const bool live = r_idx < n;

    // Issue both K and V loads upfront (128 threads -> all 16 keys + values in flight at once).
    const wmma_v_reg<Q4> vr = wmma_load_kv_regs<Q4>(kv, pos, live, r_idx, grp, s.k);
    __syncthreads(); // barrier 1: s.k ready (and s.q ready on iter 0)

    // Each wave computes 1/4 of QK^T (4 WMMAs over its 64 dims).
    float8 sc_w = {};
#pragma unroll
    for (unsigned c = 0U; c < 4U; c++) {
        const unsigned col = (4U * w + c) * 16U;
        const half16 kf = b_vec128(&s.k[h_lane][col]);
        const half16 qf = b_vec128(&s.q[h_lane][col]);
        sc_w = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc_w);
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0U; i < 8U; i++) {
        s.sc[w][h_lane][2U * i + half] = sc_w[i];
    }
    __syncthreads();

    float l[8];
#pragma unroll
    for (unsigned i = 0U; i < 8U; i++) {
        const unsigned k_idx = 2U * i + half;
        const float dot = s.sc[0][h_lane][k_idx] + s.sc[1][h_lane][k_idx] + s.sc[2][h_lane][k_idx] +
                          s.sc[3][h_lane][k_idx];
        l[i] = k_idx < n ? dot * scale : -INFINITY;
    }
    const half16 pf = st.weigh(l, half);
    __syncthreads();

    // Unpack V (already in registers!) into bank-conflict-free s.v[grp][0..31][r_idx].
    if constexpr (Q4) {
        unpack_q4_group32_to_v(vr.q4, vr.sc, r_idx, s.v[grp]);
    } else {
        const auto store_u4 = [&](unsigned base, uint4 vw) {
            const half2 p0 = __builtin_bit_cast(half2, vw.x);
            const half2 p1 = __builtin_bit_cast(half2, vw.y);
            const half2 p2 = __builtin_bit_cast(half2, vw.z);
            const half2 p3 = __builtin_bit_cast(half2, vw.w);
            s.v[grp][base + 0U][r_idx] = p0.x;
            s.v[grp][base + 1U][r_idx] = p0.y;
            s.v[grp][base + 2U][r_idx] = p1.x;
            s.v[grp][base + 3U][r_idx] = p1.y;
            s.v[grp][base + 4U][r_idx] = p2.x;
            s.v[grp][base + 5U][r_idx] = p2.y;
            s.v[grp][base + 6U][r_idx] = p3.x;
            s.v[grp][base + 7U][r_idx] = p3.y;
        };
        store_u4(0U, vr.f0);
        store_u4(8U, vr.f1);
        store_u4(16U, vr.f2);
        store_u4(24U, vr.f3);
    }
    __syncthreads(); // barrier 3: s.v ready AND all waves done reading s.sc

    st.mma_v_slice(w, h_lane, pf, s.v);
    __syncthreads(); // barrier 4: all waves done reading s.v before next iter overwrites s.k
}

template <int Mode>
__device__ uint32_t wmma_token_count(uint32_t seen, uint32_t top_k, uint32_t token,
                                     const tree_ancestors &anc)
{
    if constexpr (Mode == 1) {
        return min(seen + token, top_k);
    } else if constexpr (Mode == 2) {
        return seen + anc.depth[static_cast<uint32_t>(anc.first) + token];
    } else {
        return seen + token;
    }
}

template <int Mode>
__device__ uint32_t wmma_pos_for_lane(uint32_t p0, uint32_t n, unsigned idx, const uint32_t *vis,
                                      uint32_t ctx_len, uint32_t node, const tree_ancestors &anc)
{
    if (idx >= n) {
        return 0U;
    }
    if constexpr (Mode == 1) {
        return vis[p0 + idx];
    } else if constexpr (Mode == 2) {
        const uint32_t vp = p0 + idx;
        return vp < ctx_len ? vp : ctx_len + anc.chain[node][vp - ctx_len];
    } else {
        return p0 + idx;
    }
}

// Mode 0 = dense causal, Mode 1 = sparse DSA, Mode 2 = dense tree.
template <bool Q4, int Mode>
__global__ __launch_bounds__(wmma_dec_threads) void attention_split_wmma_kernel(
    const float *q, rf_nemochonk_kv_view kv, const uint32_t *visible, uint32_t seen, uint32_t top_k,
    float scale, tree_ancestors anc, float *part)
{
    __shared__ wmma_split_lds s;
    const uint32_t token = blockIdx.y;
    const uint32_t count = wmma_token_count<Mode>(seen, top_k, token, anc);
    constexpr uint32_t limit = Mode == 1 ? wmma_sparse_splits : RF_NEMOCHONK_ATTENTION_SPLITS;
    const split sp = split_of_wmma(count, limit);
    if (blockIdx.x >= sp.runs) {
        return;
    }
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16U;
    const unsigned h_lane = lane % 16U;
    wmma_split_load_q(q + static_cast<size_t>(token) * 16U * flash_dim, s.q);

    const uint32_t *vis = Mode == 1 ? visible + static_cast<size_t>(token) * top_k : nullptr;
    const uint32_t node = Mode == 2 ? static_cast<uint32_t>(anc.first) + token : 0U;
    const uint32_t ctx_len = Mode == 2 ? seen - 1U : 0U;
    wmma_split_state st;
    const uint32_t first = blockIdx.x * sp.per;
    const uint32_t end = min(first + sp.per, sp.tiles);
    const unsigned r_idx = threadIdx.x / 8U;
    for (uint32_t t = first; t < end; t++) {
        const uint32_t p0 = t * wmma_kv_tile;
        const uint32_t n = min(wmma_kv_tile, count - p0);
        const uint32_t pos = wmma_pos_for_lane<Mode>(p0, n, r_idx, vis, ctx_len, node, anc);
        wmma_split_tile_step<Q4>(kv, pos, n, scale, w, half, h_lane, s, st);
    }
    const size_t part_row =
        (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS + blockIdx.x) * 16U;
    st.write_part(part, part_row, w, lane);
}

template <int Mode>
__global__ __launch_bounds__(threads) void attention_merge_wmma_kernel(
    const float *part, uint32_t seen, uint32_t top_k, tree_ancestors anc, float *out)
{
    const uint32_t token = blockIdx.y;
    const uint32_t count = wmma_token_count<Mode>(seen, top_k, token, anc);
    constexpr uint32_t limit = Mode == 1 ? wmma_sparse_splits : RF_NEMOCHONK_ATTENTION_SPLITS;
    const split sp = split_of_wmma(count, limit);
    const size_t stride = size_t{16} * (flash_dim + 2U);
    const float *at =
        part + (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS * 16U + blockIdx.x) *
                   (flash_dim + 2U);
    float most = -INFINITY;
    for (uint32_t r = 0U; r < sp.runs; r++) {
        most = fmaxf(most, at[r * stride + flash_dim]);
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint32_t r = 0U; r < sp.runs; r++) {
        const float *run = at + r * stride;
        const float factor = expf(run[flash_dim] - most);
        total = fmaf(factor, run[flash_dim + 1U], total);
        acc = fmaf(factor, run[threadIdx.x], acc);
    }
    out[(static_cast<size_t>(token) * 16U + blockIdx.x) * flash_dim + threadIdx.x] = acc / total;
}

template <bool Q4>
__device__ void load_keys_kv(const rf_nemochonk_kv_view &kv, uint32_t first, uint32_t last,
                             flash_lds &s)
{
    constexpr unsigned pieces = flash_dim / 8U;
    for (unsigned i = threadIdx.x; i < tile_keys * pieces; i += flash_threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        if (first + r <= last) {
            const uint8_t *kp = kv_row_ptr<Q4>(kv, false, first + r);
            const uint8_t *vp = kv_row_ptr<Q4>(kv, true, first + r);
            if constexpr (Q4) {
                half4 klo = {};
                half4 khi = {};
                unpack_q4_8(kp, c, klo, khi);
                *reinterpret_cast<half4 *>(&s.k[r][size_t{8} * c]) = klo;
                *reinterpret_cast<half4 *>(&s.k[r][size_t{8} * c + 4U]) = khi;
                half4 vlo = {};
                half4 vhi = {};
                unpack_q4_8(vp, c, vlo, vhi);
                s.v[8U * c + 0U][r] = vlo.x;
                s.v[8U * c + 1U][r] = vlo.y;
                s.v[8U * c + 2U][r] = vlo.z;
                s.v[8U * c + 3U][r] = vlo.w;
                s.v[8U * c + 4U][r] = vhi.x;
                s.v[8U * c + 5U][r] = vhi.y;
                s.v[8U * c + 6U][r] = vhi.z;
                s.v[8U * c + 7U][r] = vhi.w;
            } else {
                *reinterpret_cast<uint4 *>(&s.k[r][size_t{8} * c]) =
                    reinterpret_cast<const uint4 *>(kp)[c];
                const uint4 vw = reinterpret_cast<const uint4 *>(vp)[c];
                const auto *vh = reinterpret_cast<const _Float16 *>(&vw);
#pragma unroll
                for (unsigned j = 0U; j < 8U; j++) {
                    s.v[8U * c + j][r] = vh[j];
                }
            }
        } else {
            *reinterpret_cast<uint4 *>(&s.k[r][size_t{8} * c]) = uint4{};
#pragma unroll
            for (unsigned j = 0U; j < 8U; j++) {
                s.v[8U * c + j][r] = static_cast<_Float16>(0.0f);
            }
        }
    }
}

template <bool Q4>
__global__ __launch_bounds__(flash_threads) void attention_prefill_kv_kernel(
    const float *q, rf_nemochonk_kv_view kv, uint32_t seen, uint32_t tokens, float scale,
    float *out)
{
    __shared__ flash_lds s;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16U;
    const unsigned head = blockIdx.x * heads_a_group + w;
    const uint32_t t0 = blockIdx.y * 16U;
    const uint32_t last_t = min(t0 + 15U, tokens - 1U);
    const uint32_t t = min(t0 + lane % 16U, last_t);
    const uint32_t pos = seen - 1U + t;
    const uint32_t tile_last = seen - 1U + last_t;
    load_queries(q, 16U, head, t0, tokens, s.q[w]);
    softmax_sum o;
    for (uint32_t first = 0U; first <= tile_last; first += tile_keys) {
        __syncthreads();
        load_keys_kv<Q4>(kv, first, tile_last, s);
        __syncthreads();
        float8 sc = {};
#pragma unroll
        for (unsigned c = 0U; c < flash_dim / 16U; c++) {
            const half16 kf = *reinterpret_cast<const half16 *>(&s.k[lane % 16U][size_t{16} * c]);
            const half16 qf =
                *reinterpret_cast<const half16 *>(&s.q[w][lane % 16U][size_t{16} * c]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc);
        }
        float l[8];
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            l[i] = first + 2U * i + half <= pos ? sc[i] * scale : -INFINITY;
        }
        o.add(l, half, lane, s.v);
    }
    o.write(out, static_cast<size_t>(t) * 16U + head, t0 + lane % 16U < tokens, half);
}

// 4-wave D-split sparse prefill LDS: 8,448 + 4,608 + 12,672 = 25,728 B (5 WGs/WGP = 100 WGs on
// GPU). Separate sc[][] avoids aliasing k/v, cutting 1 barrier per 16-key tile while issuing all 16
// scattered K and V rows in parallel across the 128 threads.
struct sparse_dsplit_lds {
    _Float16 q[16][row];                       // 8,448 B
    float sc[wmma_dec_waves][16][wmma_sc_row]; // 4,608 B
    union {
        _Float16 k[wmma_kv_tile][row]; // 8,448 B
        _Float16 v[8][33][v_row];      // 12,672 B
    };
};

template <bool Q4>
__device__ __forceinline__ void wmma_store_v_lds(const wmma_v_reg<Q4> &vr, unsigned r_idx,
                                                 unsigned grp, _Float16 (&v_lds)[8][33][v_row])
{
    if constexpr (Q4) {
        unpack_q4_group32_to_v(vr.q4, vr.sc, r_idx, v_lds[grp]);
    } else {
        const auto store_u4 = [&](unsigned base, uint4 vw) {
            const half2 p0 = __builtin_bit_cast(half2, vw.x);
            const half2 p1 = __builtin_bit_cast(half2, vw.y);
            const half2 p2 = __builtin_bit_cast(half2, vw.z);
            const half2 p3 = __builtin_bit_cast(half2, vw.w);
            v_lds[grp][base + 0U][r_idx] = p0.x;
            v_lds[grp][base + 1U][r_idx] = p0.y;
            v_lds[grp][base + 2U][r_idx] = p1.x;
            v_lds[grp][base + 3U][r_idx] = p1.y;
            v_lds[grp][base + 4U][r_idx] = p2.x;
            v_lds[grp][base + 5U][r_idx] = p2.y;
            v_lds[grp][base + 6U][r_idx] = p3.x;
            v_lds[grp][base + 7U][r_idx] = p3.y;
        };
        store_u4(0U, vr.f0);
        store_u4(8U, vr.f1);
        store_u4(16U, vr.f2);
        store_u4(24U, vr.f3);
    }
}

template <bool Q4>
__global__ __launch_bounds__(wmma_dec_threads) void attention_sparse_prefill_kv_kernel(
    const float *q, rf_nemochonk_kv_view kv, const uint32_t *visible, uint32_t seen, uint32_t top_k,
    float scale, float *out)
{
    __shared__ sparse_dsplit_lds s;
    const uint32_t token = blockIdx.x;
    const uint32_t count = min(seen + token, top_k);
    const unsigned w = (threadIdx.x / wave) % wmma_dec_waves;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16U;
    const unsigned h_lane = lane % 16U;
    const unsigned r_idx = (threadIdx.x / 8U) % wmma_kv_tile;
    const unsigned grp = threadIdx.x % 8U;

    wmma_split_load_q(q + static_cast<size_t>(token) * 16U * flash_dim, s.q);

    const uint32_t *vis = visible + static_cast<size_t>(token) * top_k;
    wmma_split_state st;
    for (uint32_t p0 = 0U; p0 < count; p0 += wmma_kv_tile) {
        const uint32_t n = min(wmma_kv_tile, count - p0);
        const bool live = r_idx < n;
        const uint32_t pos = live ? vis[p0 + r_idx] : 0U;
        const wmma_v_reg<Q4> vr = wmma_load_kv_regs<Q4>(kv, pos, live, r_idx, grp, s.k);
        __syncthreads();

        float8 sc_w = {};
#pragma unroll
        for (unsigned c = 0U; c < 4U; c++) {
            const unsigned col = (4U * w + c) * 16U;
            const half16 kf = b_vec128(&s.k[h_lane][col]);
            const half16 qf = b_vec128(&s.q[h_lane][col]);
            sc_w = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc_w);
        }
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            s.sc[w][h_lane][2U * i + half] = sc_w[i];
        }
        __syncthreads();

        float l[8];
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned k_idx = 2U * i + half;
            const float dot = (s.sc[0][h_lane][k_idx] + s.sc[1][h_lane][k_idx]) +
                              (s.sc[2][h_lane][k_idx] + s.sc[3][h_lane][k_idx]);
            l[i] = k_idx < n ? dot * scale : -INFINITY;
        }
        const half16 pf = st.weigh(l, half);
        wmma_store_v_lds<Q4>(vr, r_idx, grp, s.v);
        __syncthreads();

        st.mma_v_slice(w, h_lane, pf, s.v);
        if (p0 + wmma_kv_tile < count) {
            __syncthreads();
        }
    }
    st.write_out(out, token, w, lane);
}

bool kv_view_valid(const rf_nemochonk_kv_view &kv)
{
    if (kv.k == nullptr || kv.v == nullptr || !aligned(kv.k) || !aligned(kv.v)) {
        return false;
    }
    if (kv.prefix_len > 0U &&
        (kv.prefix_k == nullptr || kv.prefix_v == nullptr || !aligned(kv.prefix_k) ||
         !aligned(kv.prefix_v) || kv.prefix_len % tile != 0U)) {
        return false;
    }
    return true;
}

template <int Mode>
void launch_attention_wmma_mode(const rf_nemochonk_attention_wmma_args &a, uint32_t runs,
                                const tree_ancestors &anc, hipStream_t stream)
{
    if (a.kv.q4) {
        attention_split_wmma_kernel<true, Mode>
            <<<dim3(runs, a.tokens), wmma_dec_threads, 0, stream>>>(
                a.q, a.kv, a.visible, a.positions, a.top_k, a.scale, anc, a.scratch);
    } else {
        attention_split_wmma_kernel<false, Mode>
            <<<dim3(runs, a.tokens), wmma_dec_threads, 0, stream>>>(
                a.q, a.kv, a.visible, a.positions, a.top_k, a.scale, anc, a.scratch);
    }
    attention_merge_wmma_kernel<Mode>
        <<<dim3(16U, a.tokens), threads, 0, stream>>>(a.scratch, a.positions, a.top_k, anc, a.out);
}

} // namespace

extern "C" hipError_t rf_nemochonk_attention(const float *q, const uint16_t *k, const uint16_t *v,
                                             uint32_t positions, uint32_t heads, uint32_t dim,
                                             uint32_t tokens, float scale, float *scratch,
                                             float *out, hipStream_t stream)
{
    if (dim > dim_max || dim == 0 || dim % per_lane != 0 || heads > heads_max || positions == 0 ||
        !aligned(q) || !aligned(k) || !aligned(v)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || tokens == 0) {
        return hipSuccess;
    }
    const uint32_t runs = split_of(positions + tokens - 1).runs; // the last token's, the most
    attention_split_kernel<<<dim3(runs, tokens), threads, 0, stream>>>(q, k, v, positions, heads,
                                                                       dim, scale, scratch);
    attention_merge_kernel<<<dim3(heads, tokens), threads, 0, stream>>>(scratch, positions, dim,
                                                                        out);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_attention_prefill(const float *q, const uint16_t *k,
                                                     const uint16_t *v, uint32_t positions,
                                                     uint32_t heads, uint32_t dim, uint32_t tokens,
                                                     float scale, float *out, hipStream_t stream)
{
    if (positions == 0 || dim != flash_dim || heads == 0 || heads % heads_a_group != 0 ||
        !aligned(q) || !aligned(k) || !aligned(v)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(heads / heads_a_group, (tokens + 15) / 16);
    attention_prefill_kernel<<<grid, flash_threads, 0, stream>>>(q, k, v, positions, heads, tokens,
                                                                 scale, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_indexer_score(const float *q, const void *keys,
                                                 const float *key_scales, const float *weights,
                                                 uint32_t positions, uint32_t heads, uint32_t dim,
                                                 uint32_t tokens, float scale, size_t score_stride,
                                                 float *scores, hipStream_t stream)
{
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX || dim == 0 ||
        dim > RF_NEMOCHONK_INDEXER_DIM_MAX || dim % 8 != 0 || keys == nullptr || !aligned(keys)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    if (heads == 4U && dim == idx_wmma_dim && aligned(q)) {
        const dim3 grid(groups_for(score_stride, idx_wmma_k_tile),
                        groups_for(tokens, idx_wmma_t_tile));
        if (key_scales != nullptr) {
            index_score_wmma_kernel<true><<<grid, idx_wmma_threads, 0, stream>>>(
                q, keys, key_scales, nullptr, nullptr, 0U, weights, positions, tokens, scale,
                score_stride, scores);
        } else {
            index_score_wmma_kernel<false><<<grid, idx_wmma_threads, 0, stream>>>(
                q, keys, nullptr, nullptr, nullptr, 0U, weights, positions, tokens, scale,
                score_stride, scores);
        }
        return hipGetLastError();
    }
    const dim3 grid(groups_for(score_stride, idx_keys_per_group), groups_for(tokens, idx_t_tile));
    if (key_scales != nullptr) {
        index_score_kernel<true><<<grid, idx_threads, 0, stream>>>(
            q, keys, key_scales, nullptr, nullptr, 0U, weights, positions, heads, dim, tokens,
            scale, score_stride, scores);
    } else {
        index_score_kernel<false><<<grid, idx_threads, 0, stream>>>(
            q, keys, nullptr, nullptr, nullptr, 0U, weights, positions, heads, dim, tokens, scale,
            score_stride, scores);
    }
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_indexer_score_prefill(const float *q, const void *keys, const float *key_scales,
                                   const float *weights, uint32_t positions, uint32_t heads,
                                   uint32_t dim, uint32_t tokens, float scale, size_t score_stride,
                                   float *scores, hipStream_t stream)
{
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX ||
        dim != idx_pre_dim || keys == nullptr || !aligned(keys) || !aligned(q)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(score_stride, idx_pre_k_tile), groups_for(tokens, idx_pre_t_tile));
    if (key_scales != nullptr) {
        index_score_prefill_kernel<true><<<grid, idx_pre_threads, 0, stream>>>(
            q, keys, key_scales, nullptr, nullptr, 0U, weights, positions, heads, tokens, scale,
            score_stride, scores);
    } else {
        index_score_prefill_kernel<false><<<grid, idx_pre_threads, 0, stream>>>(
            q, keys, nullptr, nullptr, nullptr, 0U, weights, positions, heads, tokens, scale,
            score_stride, scores);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_indexer_select(const float *scores, uint32_t positions,
                                                  uint32_t top_k, uint32_t tokens,
                                                  size_t score_stride, uint32_t *visible,
                                                  hipStream_t stream)
{
    if (positions == 0 || top_k == 0) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    launch_index_select_single_wg(scores, positions, top_k, tokens, score_stride, visible, stream);
    return hipGetLastError();
}

extern "C" size_t rf_nemochonk_indexer_select_scratch_bytes(uint32_t max_tokens)
{
    const uint32_t capped = max_tokens > sel_fast_max_tokens ? sel_fast_max_tokens : max_tokens;
    const size_t per_tok = (radix11_bins + 8U + 2U * select_cand_cap) * sizeof(uint32_t);
    return static_cast<size_t>(capped) * per_tok;
}

extern "C" hipError_t rf_nemochonk_indexer_select_fast(const float *scores, uint32_t positions,
                                                       uint32_t top_k, uint32_t tokens,
                                                       size_t score_stride, void *scratch,
                                                       uint32_t *visible, hipStream_t stream)
{
    if (positions == 0 || top_k == 0) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    if (scratch == nullptr || tokens > sel_fast_max_tokens || positions < sel_fast_min_pos ||
        top_k > select_cand_cap) {
        launch_index_select_single_wg(scores, positions, top_k, tokens, score_stride, visible,
                                      stream);
        return hipGetLastError();
    }
    const sel_fast_ptrs sp = sel_fast_layout(scratch, tokens);
    const hipError_t zerr = hipMemsetAsync(
        sp.hist, 0, static_cast<size_t>(tokens) * radix11_bins * sizeof(uint32_t), stream);
    if (zerr != hipSuccess) {
        return zerr;
    }
    unsigned splits = 40U / tokens;
    if (splits < 4U) {
        splits = 4U;
    } else if (splits > 32U) {
        splits = 32U;
    }
    index_select_hist_kernel<<<dim3(splits, tokens), sel_fast_threads, 0, stream>>>(
        scores, positions, top_k, score_stride, sp.hist);
    index_select_cut_kernel<<<tokens, select_threads, 0, stream>>>(positions, top_k, sp.hist,
                                                                   sp.meta);
    index_select_hist2_kernel<<<dim3(splits, tokens), sel_fast_threads, 0, stream>>>(
        scores, positions, top_k, score_stride, sp.meta, sp.hist);
    index_select_cut2_kernel<<<tokens, select_threads, 0, stream>>>(positions, top_k, sp.hist,
                                                                    sp.meta);
    index_select_compact_kernel<<<dim3(splits, tokens), sel_fast_threads, 0, stream>>>(
        scores, positions, top_k, score_stride, sp.meta, sp.cand_key, sp.cand_pos);
    index_select_finish_kernel<<<tokens, select_threads, 0, stream>>>(
        scores, positions, top_k, score_stride, sp.meta, sp.cand_key, sp.cand_pos, visible);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_attention_sparse(const float *q, const uint16_t *k,
                                                    const uint16_t *v, const uint32_t *visible,
                                                    uint32_t positions, uint32_t top_k,
                                                    uint32_t heads, uint32_t dim, uint32_t tokens,
                                                    float scale, float *scratch, float *out,
                                                    hipStream_t stream)
{
    if (dim > dim_max || dim == 0 || dim % per_lane != 0 || heads > heads_max || positions == 0 ||
        top_k == 0 || !aligned(q) || !aligned(k) || !aligned(v)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || tokens == 0) {
        return hipSuccess;
    }
    const uint32_t runs_cap = rf_nemochonk_attention_sparse_runs(top_k);
    const uint32_t max_pos = positions + tokens - 1;
    const uint32_t max_count = max_pos < top_k ? max_pos : top_k;
    const uint32_t runs = split_of(max_count).runs;
    attention_split_sparse_kernel<<<dim3(runs, tokens), threads, 0, stream>>>(
        q, k, v, visible, positions, top_k, runs_cap, heads, dim, scale, scratch);
    attention_merge_sparse_kernel<<<dim3(heads, tokens), threads, 0, stream>>>(
        scratch, positions, top_k, runs_cap, dim, out);
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_attention_sparse_prefill(const float *q, const uint16_t *k, const uint16_t *v,
                                      const uint32_t *visible, uint32_t positions, uint32_t top_k,
                                      uint32_t heads, uint32_t dim, uint32_t tokens, float scale,
                                      float *out, hipStream_t stream)
{
    if (heads != 16 || dim != flash_dim || positions == 0 || top_k == 0 || !aligned(q) ||
        !aligned(k) || !aligned(v)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    rf_nemochonk_kv_view kv = {};
    kv.k = k;
    kv.v = v;
    kv.q4 = false;
    attention_sparse_prefill_kv_kernel<false>
        <<<tokens, wmma_dec_threads, 0, stream>>>(q, kv, visible, positions, top_k, scale, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_attention_tree(const float *q, const uint16_t *k,
                                                  const uint16_t *v, uint32_t positions,
                                                  uint32_t heads, uint32_t dim, uint32_t tokens,
                                                  const struct rf_nemochonk_tree *tree, float scale,
                                                  float *scratch, float *out, hipStream_t stream)
{
    if (tokens == 0) {
        return hipSuccess;
    }
    tree_ancestors anc = {};
    uint32_t max_depth = 0;
    if (dim > dim_max || dim == 0 || dim % per_lane != 0 || heads > heads_max || positions == 0 ||
        !aligned(q) || !aligned(k) || !aligned(v) ||
        !build_tree_ancestors(tree, tokens, anc, max_depth)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0) {
        return hipSuccess;
    }
    const uint32_t runs = split_of(positions + max_depth).runs;
    attention_split_tree_kernel<<<dim3(runs, tokens), threads, 0, stream>>>(
        q, k, v, positions, heads, dim, scale, anc, scratch);
    attention_merge_tree_kernel<<<dim3(heads, tokens), threads, 0, stream>>>(scratch, positions,
                                                                             dim, anc, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_kv_store(const struct rf_nemochonk_kv_store_args *args,
                                            hipStream_t stream)
{
    const bool has_f16 = args != nullptr && args->idx_dst != nullptr;
    const bool has_i8 = args != nullptr && args->idx_i8_dst != nullptr;
    const bool has_kv_f16 = args != nullptr && args->k_dst != nullptr && args->v_dst != nullptr;
    const bool has_kv_q4 =
        args != nullptr && args->k_q4_dst != nullptr && args->v_q4_dst != nullptr;
    if (args == nullptr || args->k == nullptr || args->v == nullptr || args->idx_k == nullptr ||
        (!has_kv_f16 && !has_kv_q4) || (has_kv_q4 && args->dim != flash_dim) ||
        (!has_f16 && !has_i8) || (has_i8 && args->idx_scale_dst == nullptr) || args->dim == 0U ||
        args->dim > threads || args->idx_dim == 0U || args->idx_dim > threads) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U) {
        return hipSuccess;
    }
    kv_store_kernel<<<args->tokens, threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_indexer_score_tree(const float *q, const void *keys, const float *key_scales,
                                const float *weights, uint32_t positions, uint32_t heads,
                                uint32_t dim, uint32_t tokens, const struct rf_nemochonk_tree *tree,
                                float scale, size_t score_stride, float *scores, hipStream_t stream)
{
    if (tokens == 0) {
        return hipSuccess;
    }
    tree_ancestors anc = {};
    uint32_t max_depth = 0;
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX || dim == 0 ||
        dim > RF_NEMOCHONK_INDEXER_DIM_MAX || dim % 8 != 0 || keys == nullptr || !aligned(keys) ||
        !build_tree_ancestors(tree, tokens, anc, max_depth)) {
        return hipErrorInvalidValue;
    }
    if (score_stride < static_cast<size_t>(positions) + tree->first + tokens - 1) {
        return hipErrorInvalidValue;
    }
    if (heads == 4U && dim == idx_wmma_dim && aligned(q)) {
        const dim3 grid(groups_for(score_stride, idx_wmma_k_tile),
                        groups_for(tokens, idx_wmma_t_tile));
        if (key_scales != nullptr) {
            index_score_tree_wmma_kernel<true><<<grid, idx_wmma_threads, 0, stream>>>(
                q, keys, key_scales, nullptr, nullptr, 0U, weights, positions, tokens, anc, scale,
                score_stride, scores);
        } else {
            index_score_tree_wmma_kernel<false><<<grid, idx_wmma_threads, 0, stream>>>(
                q, keys, nullptr, nullptr, nullptr, 0U, weights, positions, tokens, anc, scale,
                score_stride, scores);
        }
        return hipGetLastError();
    }
    const dim3 grid(groups_for(score_stride, idx_keys_per_group), groups_for(tokens, idx_t_tile));
    if (key_scales != nullptr) {
        index_score_tree_kernel<true><<<grid, idx_threads, 0, stream>>>(
            q, keys, key_scales, nullptr, nullptr, 0U, weights, positions, heads, dim, tokens, anc,
            scale, score_stride, scores);
    } else {
        index_score_tree_kernel<false><<<grid, idx_threads, 0, stream>>>(
            q, keys, nullptr, nullptr, nullptr, 0U, weights, positions, heads, dim, tokens, anc,
            scale, score_stride, scores);
    }
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_attention_wmma(const struct rf_nemochonk_attention_wmma_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->scratch == nullptr || args->out == nullptr ||
        args->positions == 0U || !aligned(args->q) || !kv_view_valid(args->kv)) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U) {
        return hipSuccess;
    }
    if (args->tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    tree_ancestors anc = {};
    if (args->visible != nullptr) {
        if (args->top_k == 0U) {
            return hipErrorInvalidValue;
        }
        const uint32_t max_pos = args->positions + args->tokens - 1U;
        const uint32_t max_count = max_pos < args->top_k ? max_pos : args->top_k;
        const uint32_t runs = split_of_wmma(max_count, wmma_sparse_splits).runs;
        launch_attention_wmma_mode<1>(*args, runs, anc, stream);
        return hipGetLastError();
    }
    if (args->tree != nullptr) {
        uint32_t max_depth = 0U;
        if (!build_tree_ancestors(args->tree, args->tokens, anc, max_depth)) {
            return hipErrorInvalidValue;
        }
        const uint32_t runs =
            split_of_wmma(args->positions + max_depth, RF_NEMOCHONK_ATTENTION_SPLITS).runs;
        launch_attention_wmma_mode<2>(*args, runs, anc, stream);
        return hipGetLastError();
    }
    const uint32_t runs =
        split_of_wmma(args->positions + args->tokens - 1U, RF_NEMOCHONK_ATTENTION_SPLITS).runs;
    launch_attention_wmma_mode<0>(*args, runs, anc, stream);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_attention_prefill_kv(const float *q,
                                                        const struct rf_nemochonk_kv_view *kv,
                                                        const uint32_t *visible, uint32_t positions,
                                                        uint32_t top_k, uint32_t tokens,
                                                        float scale, float *out, hipStream_t stream)
{
    if (q == nullptr || kv == nullptr || out == nullptr || positions == 0U || !aligned(q) ||
        !kv_view_valid(*kv) || (visible != nullptr && top_k == 0U)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0U) {
        return hipSuccess;
    }
    if (visible != nullptr) {
        if (kv->q4) {
            attention_sparse_prefill_kv_kernel<true><<<tokens, wmma_dec_threads, 0, stream>>>(
                q, *kv, visible, positions, top_k, scale, out);
        } else {
            attention_sparse_prefill_kv_kernel<false><<<tokens, wmma_dec_threads, 0, stream>>>(
                q, *kv, visible, positions, top_k, scale, out);
        }
        return hipGetLastError();
    }
    const dim3 grid(16U / heads_a_group, (tokens + 15U) / 16U);
    if (kv->q4) {
        attention_prefill_kv_kernel<true>
            <<<grid, flash_threads, 0, stream>>>(q, *kv, positions, tokens, scale, out);
    } else {
        attention_prefill_kv_kernel<false>
            <<<grid, flash_threads, 0, stream>>>(q, *kv, positions, tokens, scale, out);
    }
    return hipGetLastError();
}

namespace
{

hipError_t launch_idx_prefill(const rf_nemochonk_indexer_score_args &a, hipStream_t stream)
{
    const rf_nemochonk_idx_view &k = a.keys;
    if (a.tree != nullptr || a.dim != idx_pre_dim || !aligned(a.q) ||
        a.score_stride < static_cast<size_t>(a.positions) + a.tokens - 1U) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(a.score_stride, idx_pre_k_tile),
                    groups_for(a.tokens, idx_pre_t_tile));
    if (k.scales != nullptr) {
        index_score_prefill_kernel<true><<<grid, idx_pre_threads, 0, stream>>>(
            a.q, k.keys, k.scales, k.prefix_keys, k.prefix_scales, k.prefix_len, a.weights,
            a.positions, a.heads, a.tokens, a.scale, a.score_stride, a.scores);
    } else {
        index_score_prefill_kernel<false><<<grid, idx_pre_threads, 0, stream>>>(
            a.q, k.keys, nullptr, k.prefix_keys, nullptr, k.prefix_len, a.weights, a.positions,
            a.heads, a.tokens, a.scale, a.score_stride, a.scores);
    }
    return hipGetLastError();
}

hipError_t launch_idx_tree(const rf_nemochonk_indexer_score_args &a, hipStream_t stream)
{
    const rf_nemochonk_idx_view &k = a.keys;
    tree_ancestors anc = {};
    uint32_t max_depth = 0U;
    if (!build_tree_ancestors(a.tree, a.tokens, anc, max_depth) ||
        a.score_stride < static_cast<size_t>(a.positions) + a.tree->first + a.tokens - 1U) {
        return hipErrorInvalidValue;
    }
    if (a.heads == 4U && a.dim == idx_wmma_dim && aligned(a.q)) {
        const dim3 grid(groups_for(a.score_stride, idx_wmma_k_tile),
                        groups_for(a.tokens, idx_wmma_t_tile));
        if (k.scales != nullptr) {
            index_score_tree_wmma_kernel<true><<<grid, idx_wmma_threads, 0, stream>>>(
                a.q, k.keys, k.scales, k.prefix_keys, k.prefix_scales, k.prefix_len, a.weights,
                a.positions, a.tokens, anc, a.scale, a.score_stride, a.scores);
        } else {
            index_score_tree_wmma_kernel<false><<<grid, idx_wmma_threads, 0, stream>>>(
                a.q, k.keys, nullptr, k.prefix_keys, nullptr, k.prefix_len, a.weights, a.positions,
                a.tokens, anc, a.scale, a.score_stride, a.scores);
        }
        return hipGetLastError();
    }
    const dim3 grid(groups_for(a.score_stride, idx_keys_per_group),
                    groups_for(a.tokens, idx_t_tile));
    if (k.scales != nullptr) {
        index_score_tree_kernel<true><<<grid, idx_threads, 0, stream>>>(
            a.q, k.keys, k.scales, k.prefix_keys, k.prefix_scales, k.prefix_len, a.weights,
            a.positions, a.heads, a.dim, a.tokens, anc, a.scale, a.score_stride, a.scores);
    } else {
        index_score_tree_kernel<false><<<grid, idx_threads, 0, stream>>>(
            a.q, k.keys, nullptr, k.prefix_keys, nullptr, k.prefix_len, a.weights, a.positions,
            a.heads, a.dim, a.tokens, anc, a.scale, a.score_stride, a.scores);
    }
    return hipGetLastError();
}

hipError_t launch_idx_decode(const rf_nemochonk_indexer_score_args &a, hipStream_t stream)
{
    const rf_nemochonk_idx_view &k = a.keys;
    if (a.score_stride < static_cast<size_t>(a.positions) + a.tokens - 1U) {
        return hipErrorInvalidValue;
    }
    if (a.heads == 4U && a.dim == idx_wmma_dim && aligned(a.q)) {
        const dim3 grid(groups_for(a.score_stride, idx_wmma_k_tile),
                        groups_for(a.tokens, idx_wmma_t_tile));
        if (k.scales != nullptr) {
            index_score_wmma_kernel<true><<<grid, idx_wmma_threads, 0, stream>>>(
                a.q, k.keys, k.scales, k.prefix_keys, k.prefix_scales, k.prefix_len, a.weights,
                a.positions, a.tokens, a.scale, a.score_stride, a.scores);
        } else {
            index_score_wmma_kernel<false><<<grid, idx_wmma_threads, 0, stream>>>(
                a.q, k.keys, nullptr, k.prefix_keys, nullptr, k.prefix_len, a.weights, a.positions,
                a.tokens, a.scale, a.score_stride, a.scores);
        }
        return hipGetLastError();
    }
    const dim3 grid(groups_for(a.score_stride, idx_keys_per_group),
                    groups_for(a.tokens, idx_t_tile));
    if (k.scales != nullptr) {
        index_score_kernel<true><<<grid, idx_threads, 0, stream>>>(
            a.q, k.keys, k.scales, k.prefix_keys, k.prefix_scales, k.prefix_len, a.weights,
            a.positions, a.heads, a.dim, a.tokens, a.scale, a.score_stride, a.scores);
    } else {
        index_score_kernel<false><<<grid, idx_threads, 0, stream>>>(
            a.q, k.keys, nullptr, k.prefix_keys, nullptr, k.prefix_len, a.weights, a.positions,
            a.heads, a.dim, a.tokens, a.scale, a.score_stride, a.scores);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t
rf_nemochonk_indexer_score_view(const struct rf_nemochonk_indexer_score_args *args,
                                hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->weights == nullptr ||
        args->scores == nullptr || args->positions == 0U || args->heads == 0U ||
        args->heads > RF_NEMOCHONK_INDEXER_HEADS_MAX || args->dim == 0U ||
        args->dim > RF_NEMOCHONK_INDEXER_DIM_MAX || args->dim % 8U != 0U ||
        args->keys.keys == nullptr || !aligned(args->keys.keys)) {
        return hipErrorInvalidValue;
    }
    const struct rf_nemochonk_idx_view &k = args->keys;
    if (k.prefix_len > 0U &&
        (k.prefix_keys == nullptr || !aligned(k.prefix_keys) || k.prefix_len % tile != 0U ||
         (k.scales != nullptr && k.prefix_scales == nullptr))) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U) {
        return hipSuccess;
    }
    if (args->prefill) {
        return launch_idx_prefill(*args, stream);
    }
    if (args->tree != nullptr) {
        return launch_idx_tree(*args, stream);
    }
    return launch_idx_decode(*args, stream);
}

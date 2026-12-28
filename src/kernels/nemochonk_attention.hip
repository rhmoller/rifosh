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
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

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

__global__ __launch_bounds__(threads) void kv_store_kernel(rf_nemochonk_kv_store_args a)
{
    const size_t t = blockIdx.x;
    const unsigned i = threadIdx.x;
    if (i < a.dim) {
        const size_t src = t * 2U * a.dim + i;
        const size_t dst = t * a.dim + i;
        a.k_dst[dst] = float_to_half_bits(a.k[src]);
        a.v_dst[dst] = float_to_half_bits(a.v[src]);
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
    if (in_idx) {
        float r = d * scale;
        if (a.idx_norm != nullptr) {
            r *= a.idx_norm[i];
        }
        if (a.idx_bias != nullptr) {
            r += a.idx_bias[i];
        }
        a.idx_dst[idx_at + i] = float_to_half_bits(r);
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

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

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
    __device__ void add(const float (&l)[8], unsigned half, unsigned lane,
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
    __device__ void write(float *out, size_t at, bool live, unsigned half) const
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

    __device__ void store_heads(float (&dst)[4][flash_dim], unsigned h0, unsigned lane) const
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
constexpr unsigned idx_t_tile = 4;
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

// Workgroup (key_block, token_tile): scores up to idx_t_tile tokens against idx_keys_per_group
// keys (idx_key_steps x 16 keys); 16 consecutive lanes cooperate on each key row so f16 key
// loads are 100% coalesced and qs stays hot in LDS across all 64 keys.
__global__ __launch_bounds__(idx_threads) void index_score_kernel(
    const float *q, const uint16_t *keys, const float *weights, uint32_t positions, uint32_t heads,
    uint32_t dim, uint32_t tokens, float scale, size_t score_stride, float *scores)
{
    __shared__ float qs[idx_t_tile][idx_q_max];
    __shared__ float ws[idx_t_tile][RF_NEMOCHONK_INDEXER_HEADS_MAX];

    const uint32_t t0 = blockIdx.y * idx_t_tile;
    const uint32_t t_count = min(idx_t_tile, tokens - t0);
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
        if (p < max_vis && lane16 < words) {
            const uint4 raw = reinterpret_cast<const uint4 *>(keys + p * dim)[lane16];
            unpack(raw, kv);
        }
        for (uint32_t dt = 0; dt < t_count; dt++) {
            const size_t n_vis = static_cast<size_t>(positions) + t0 + dt;
            float score = -INFINITY;
            if (p < n_vis) {
                score = fast4 ? index_score_4h128(qs[dt], ws[dt], kv, lane16)
                              : index_score_heads(qs[dt], ws[dt], kv, heads, dim, words, lane16);
            }
            if (lane16 == 0) {
                scores[static_cast<size_t>(t0 + dt) * score_stride + p] = score;
            }
        }
    }
}

constexpr unsigned idx_pre_waves = 4;
constexpr unsigned idx_pre_threads = idx_pre_waves * wave;
constexpr unsigned idx_pre_t_waves = 2;                   // 2 waves along tokens = 32 tokens/WG
constexpr unsigned idx_pre_k_waves = 2;                   // 2 waves along keys = 32 keys/iter
constexpr unsigned idx_pre_t_tile = idx_pre_t_waves * 16; // 32 tokens per WG
constexpr unsigned idx_pre_k_step = idx_pre_k_waves * 16; // 32 keys per loop iteration
constexpr unsigned idx_pre_k_iters = 8;                   // 256 keys per WG (Q loaded once)
constexpr unsigned idx_pre_k_tile = idx_pre_k_step * idx_pre_k_iters;
constexpr unsigned idx_pre_dim = RF_NEMOCHONK_INDEXER_DIM_MAX;
constexpr unsigned idx_pre_row = idx_pre_dim + 8; // halves; padding spreads LDS banks
constexpr unsigned idx_pre_heads_lds = 4;         // all 4 NemoChonk indexer heads resident in LDS

struct idx_pre_lds {
    _Float16 q[idx_pre_heads_lds][idx_pre_t_tile][idx_pre_row]; // 4 * 32 * 136 * 2 = 34,816 B
    _Float16 k[idx_pre_k_step][idx_pre_row];                    // 32 * 136 * 2 = 8,704 B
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

__device__ void idx_pre_load_k_step(const uint16_t *keys, size_t p_step, size_t max_vis,
                                    _Float16 dst[idx_pre_k_step][idx_pre_row])
{
    constexpr unsigned k_pieces = idx_pre_dim / 8; // 16 uint4s per key row
    for (unsigned i = threadIdx.x; i < idx_pre_k_step * k_pieces; i += idx_pre_threads) {
        const unsigned r = i / k_pieces;
        const unsigned c = i % k_pieces;
        const size_t p = p_step + r;
        const uint4 kp =
            p < max_vis ? *reinterpret_cast<const uint4 *>(keys + p * idx_pre_dim + size_t{8} * c)
                        : uint4{};
        *reinterpret_cast<uint4 *>(&dst[r][size_t{8} * c]) = kp;
    }
}

__device__ float8 idx_pre_wmma_head(const _Float16 q_lds[idx_pre_t_tile][idx_pre_row],
                                    const _Float16 k_lds[idx_pre_k_step][idx_pre_row], unsigned tw,
                                    unsigned kw, unsigned col)
{
    float8 d = {};
#pragma unroll 2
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

__device__ void idx_pre_write_step(float *scores, size_t score_stride, uint32_t positions,
                                   uint32_t t_base, uint32_t tokens, unsigned half, size_t p_out,
                                   const float (&sum)[8])
{
    if (p_out >= score_stride) {
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const uint32_t t = t_base + 2 * i + half;
        if (t < tokens) {
            const size_t n_vis = static_cast<size_t>(positions) + t;
            scores[static_cast<size_t>(t) * score_stride + p_out] =
                p_out < n_vis ? sum[i] : -INFINITY;
        }
    }
}

__device__ void idx_pre_overflow_heads(const float *q, const float *weights, uint32_t wg_t0,
                                       uint32_t t_base, uint32_t tokens, uint32_t heads,
                                       unsigned q_heads_in_lds, float scale, unsigned tw,
                                       unsigned kw, unsigned half, unsigned col, idx_pre_lds &s,
                                       float (&sum)[8])
{
    for (uint32_t h = q_heads_in_lds; h < heads; h++) {
        __syncthreads();
        idx_pre_load_q_head(q, wg_t0, tokens, heads, h, s.q[0]);
        __syncthreads();
        const float8 d = idx_pre_wmma_head(s.q[0], s.k, tw, kw, col);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const uint32_t t = t_base + 2 * i + half;
            const float wt =
                t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.0f;
            sum[i] = fmaf(fmaxf(d[i], 0.0f), wt, sum[i]);
        }
    }
}

// Prefill WMMA lightning indexer: 4 waves arranged 2x2 (32 tokens x 32 keys/iter) looping over
// 256 keys per WG. For heads <= 4 (NemoChonk uses 4), all heads of Q stay resident in LDS across
// all 8 key tiles (8x fewer Q loads and F32->F16 casts). Output writes are 100% coalesced.
__global__ __launch_bounds__(idx_pre_threads) void index_score_prefill_kernel(
    const float *q, const uint16_t *keys, const float *weights, uint32_t positions, uint32_t heads,
    uint32_t tokens, float scale, size_t score_stride, float *scores)
{
    __shared__ idx_pre_lds s;
    const unsigned w = threadIdx.x / wave;
    const unsigned tw = w / idx_pre_k_waves; // 0..1 (token tile of 16)
    const unsigned kw = w % idx_pre_k_waves; // 0..1 (key tile of 16)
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

    const unsigned q_heads_in_lds = heads < idx_pre_heads_lds ? heads : idx_pre_heads_lds;
    for (unsigned h = 0; h < q_heads_in_lds; h++) {
        idx_pre_load_q_head(q, wg_t0, tokens, heads, h, s.q[h]);
        if (threadIdx.x < idx_pre_t_tile) {
            const uint32_t t = wg_t0 + threadIdx.x;
            s.w[h][threadIdx.x] =
                t < tokens ? weights[static_cast<size_t>(t) * heads + h] * scale : 0.0f;
        }
    }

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
        idx_pre_load_k_step(keys, p_step, max_vis, s.k);
        __syncthreads();

        float sum[8] = {};
#pragma unroll 1
        for (unsigned h = 0; h < q_heads_in_lds; h++) {
            const float8 d = idx_pre_wmma_head(s.q[h], s.k, tw, kw, col);
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                sum[i] = fmaf(fmaxf(d[i], 0.0f), s.w[h][tw * 16 + 2 * i + half], sum[i]);
            }
        }
        if (heads > q_heads_in_lds) {
            idx_pre_overflow_heads(q, weights, wg_t0, t_base, tokens, heads, q_heads_in_lds, scale,
                                   tw, kw, half, col, s, sum);
        }
        idx_pre_write_step(scores, score_stride, positions, t_base, tokens, half, p_out, sum);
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

__device__ unsigned select_compact_lds(const float *sc, unsigned n_kv, unsigned cut_hi,
                                       uint32_t *cand_key, uint32_t *cand_pos)
{
    unsigned listed = 0U;
    for (unsigned base = 0U; base < n_kv; base += select_threads) {
        const unsigned p = base + threadIdx.x;
        const unsigned key = p < n_kv ? score_key(sc[p]) : 0U;
        const bool keep = p < n_kv && (key >> 21U) >= cut_hi;
        unsigned cnt = 0U;
        const unsigned rank = rank_among(keep, cnt);
        if (keep) {
            cand_key[listed + rank] = key;
            cand_pos[listed + rank] = p;
        }
        listed += cnt;
    }
    __syncthreads();
    return listed;
}

__device__ void select_emit_lds(const uint32_t *cand_key, const uint32_t *cand_pos, unsigned listed,
                                unsigned prefix, unsigned need, uint32_t *vis)
{
    unsigned taken = 0U;
    unsigned out_n = 0U;
    for (unsigned base = 0U; base < listed; base += select_threads) {
        const unsigned i = base + threadIdx.x;
        const unsigned key = i < listed ? cand_key[i] : 0U;
        const bool tie = i < listed && key == prefix;
        unsigned ties = 0U;
        const unsigned tie_rank = rank_among(tie, ties);
        const bool picked = i < listed && (key > prefix || (tie && taken + tie_rank < need));
        taken += ties;
        unsigned picked_n = 0U;
        const unsigned out_rank = rank_among(picked, picked_n);
        if (picked) {
            vis[out_n + out_rank] = cand_pos[i];
        }
        out_n += picked_n;
    }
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

// Workgroup per token: 11-bit Pass 0 over VRAM narrows to a single 11-bit bucket; when all
// candidates >= that bucket fit in LDS (<= select_cand_cap, the common case), Pass 1 compacts
// them into LDS in ascending order and finishes the remaining 21 bits + output emit in LDS
// (only 2 VRAM passes instead of 5). Falls back to 3-pass DRAM radix + emit for degenerate ties.
__global__ __launch_bounds__(select_threads) void index_select_kernel(
    const float *scores, uint32_t positions, uint32_t top_k, size_t score_stride, uint32_t *visible)
{
    __shared__ unsigned hist[radix11_bins];
    __shared__ uint32_t cand_key[select_cand_cap];
    __shared__ uint32_t cand_pos[select_cand_cap];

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
    unsigned prefix = 0U;
    unsigned need = top_k;
    unsigned total_ge = 0U;
    radix_pass_dram(sc, n_kv, radix11_bins, 21U, 0U, hist, prefix, need, total_ge);

    if (total_ge <= select_cand_cap) {
        const unsigned listed = select_compact_lds(sc, n_kv, prefix >> 21U, cand_key, cand_pos);
        radix_pass_lds(cand_key, listed, radix11_bins, 10U, ~0U << 21U, hist, prefix, need);
        radix_pass_lds(cand_key, listed, radix10_bins, 0U, ~0U << 10U, hist, prefix, need);
        select_emit_lds(cand_key, cand_pos, listed, prefix, need, vis);
        return;
    }

    // Fallback when > select_cand_cap elements share or exceed the top-11-bit threshold.
    unsigned ignored = 0U;
    radix_pass_dram(sc, n_kv, radix11_bins, 10U, ~0U << 21U, hist, prefix, need, ignored);
    radix_pass_dram(sc, n_kv, radix10_bins, 0U, ~0U << 10U, hist, prefix, need, ignored);
    select_emit_dram(sc, n_kv, prefix, need, vis);
}

__device__ uint32_t lane_u32(uint32_t x, uint32_t lane)
{
    return __builtin_bit_cast(
        uint32_t, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), static_cast<int>(lane)));
}

struct sparse_pre_lds {
    _Float16 q[16][row]; // 16 query heads x 264 halves = 8,448 B
    union {
        union {
            _Float16 k[tile_keys][row];   // 8,448 B
            _Float16 v[flash_dim][v_row]; // 12,288 B
        } kv[heads_a_group];              // 49,152 B
        struct {
            float acc[heads_a_group][4][flash_dim]; // 16,384 B
            float m[heads_a_group][16];             // 256 B
            float sum[heads_a_group][16];           // 256 B
        } merge;
    };
};

__device__ void sparse_pre_load_q(const float *qt, _Float16 dst[16][row])
{
    for (unsigned i = threadIdx.x; i < 16 * (flash_dim / 4); i += flash_threads) {
        const unsigned h = i / (flash_dim / 4);
        const unsigned c = 4 * (i % (flash_dim / 4));
        const float4 x =
            *reinterpret_cast<const float4 *>(qt + static_cast<size_t>(h) * flash_dim + c);
        dst[h][c] = static_cast<_Float16>(x.x);
        dst[h][c + 1] = static_cast<_Float16>(x.y);
        dst[h][c + 2] = static_cast<_Float16>(x.z);
        dst[h][c + 3] = static_cast<_Float16>(x.w);
    }
    __syncthreads();
}

__device__ void sparse_pre_tile(const uint16_t *k, const uint16_t *v, const uint32_t *vis,
                                uint32_t p0, uint32_t n, float scale, unsigned lane, unsigned half,
                                unsigned h_lane, const _Float16 (&q_lds)[16][row],
                                _Float16 (&k_lds)[tile_keys][row],
                                _Float16 (&v_lds)[flash_dim][v_row], softmax_sum &o)
{
    const uint32_t pos_lane = lane < n ? vis[p0 + lane] : 0U;
    for (uint32_t r = 0; r < tile_keys; r++) {
        const uint32_t pos = r < n ? lane_u32(pos_lane, r) : 0U;
        const uint4 kp = r < n ? *reinterpret_cast<const uint4 *>(
                                     k + static_cast<size_t>(pos) * flash_dim + size_t{8} * lane)
                               : uint4{};
        *reinterpret_cast<uint4 *>(&k_lds[r][size_t{8} * lane]) = kp;
    }
    float8 sc = {};
#pragma unroll
    for (unsigned c = 0; c < flash_dim / 16; c++) {
        const half16 kf = *reinterpret_cast<const half16 *>(&k_lds[h_lane][size_t{16} * c]);
        const half16 qf = *reinterpret_cast<const half16 *>(&q_lds[h_lane][size_t{16} * c]);
        sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, sc);
        if ((c & 1U) == 1U) {
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    float l[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        l[i] = 2 * i + half < n ? sc[i] * scale : -INFINITY;
    }
    for (uint32_t r = 0; r < tile_keys; r++) {
        const uint32_t pos = r < n ? lane_u32(pos_lane, r) : 0U;
        const uint4 vp = r < n ? *reinterpret_cast<const uint4 *>(
                                     v + static_cast<size_t>(pos) * flash_dim + size_t{8} * lane)
                               : uint4{};
        const auto *vh = reinterpret_cast<const _Float16 *>(&vp);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            v_lds[size_t{8} * lane + j][r] = vh[j];
        }
    }
    o.add(l, half, lane, v_lds);
}

__device__ void sparse_pre_merge(const softmax_sum &o, sparse_pre_lds &s, unsigned w, unsigned lane,
                                 unsigned half, unsigned h_lane, float *ot)
{
    __syncthreads();
    const float w_sum = o.row_sum();
    if (half == 0) {
        s.merge.m[w][h_lane] = o.row_max();
        s.merge.sum[w][h_lane] = w_sum;
    }
    __syncthreads();

    for (unsigned h0 = 0; h0 < 16; h0 += 4) {
        o.store_heads(s.merge.acc[w], h0, lane);
        __syncthreads();
        for (unsigned idx = threadIdx.x; idx < 4 * flash_dim; idx += flash_threads) {
            const unsigned hd = idx / flash_dim;
            const unsigned d = idx % flash_dim;
            const unsigned h = h0 + hd;
            float most = -INFINITY;
#pragma unroll
            for (unsigned ww = 0; ww < heads_a_group; ww++) {
                most = fmaxf(most, s.merge.m[ww][h]);
            }
            float total = 0.0f;
            float acc = 0.0f;
#pragma unroll
            for (unsigned ww = 0; ww < heads_a_group; ww++) {
                const float mw = s.merge.m[ww][h];
                const float f = mw > -INFINITY ? expf(mw - most) : 0.0f;
                total = fmaf(f, s.merge.sum[ww][h], total);
                acc = fmaf(f, s.merge.acc[ww][hd][d], acc);
            }
            ot[static_cast<size_t>(h) * flash_dim + d] = acc / total;
        }
        __syncthreads();
    }
}

// Prefill WMMA sparse MQA attention: 1 WG (4 waves = 128 threads) per token. All 16 heads of Q
// sit in LDS; each wave independently processes 1/4 of the selected keys in 16-key tiles (0
// workgroup barriers in the main loop), then the 4 waves merge their online softmax states.
__global__ __launch_bounds__(flash_threads) void attention_sparse_prefill_kernel(
    const float *q, const uint16_t *k, const uint16_t *v, const uint32_t *visible, uint32_t seen,
    uint32_t top_k, float scale, float *out)
{
    __shared__ sparse_pre_lds s;
    const uint32_t token = blockIdx.x;
    const uint32_t count = min(seen + token, top_k);
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned h_lane = lane % 16;

    sparse_pre_load_q(q + static_cast<size_t>(token) * 16 * flash_dim, s.q);

    const uint32_t *vis = visible + static_cast<size_t>(token) * top_k;
    softmax_sum o;
    for (uint32_t p0 = w * tile_keys; p0 < count; p0 += heads_a_group * tile_keys) {
        const uint32_t n = min(tile_keys, count - p0);
        sparse_pre_tile(k, v, vis, p0, n, scale, lane, half, h_lane, s.q, s.kv[w].k, s.kv[w].v, o);
    }

    if (count <= tile_keys) {
        if (w == 0) {
            o.write(out, static_cast<size_t>(token) * 16 + h_lane, true, half);
        }
        return;
    }

    sparse_pre_merge(o, s, w, lane, half, h_lane,
                     out + static_cast<size_t>(token) * 16 * flash_dim);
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

__device__ float index_score_eval(const float *qt, const float *wt, const float kv[8],
                                  uint32_t heads, uint32_t dim, unsigned words, unsigned lane16,
                                  bool fast4)
{
    return fast4 ? index_score_4h128(qt, wt, kv, lane16)
                 : index_score_heads(qt, wt, kv, heads, dim, words, lane16);
}

__global__ __launch_bounds__(idx_threads) void index_score_tree_kernel(
    const float *q, const uint16_t *keys, const float *weights, uint32_t positions, uint32_t heads,
    uint32_t dim, uint32_t tokens, tree_ancestors anc, float scale, size_t score_stride,
    float *scores)
{
    __shared__ float qs[idx_t_tile][idx_q_max];
    __shared__ float ws[idx_t_tile][RF_NEMOCHONK_INDEXER_HEADS_MAX];

    const uint32_t t0 = blockIdx.y * idx_t_tile;
    const uint32_t t_count = min(idx_t_tile, tokens - t0);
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
        if (p < max_vis && lane16 < words) {
            const uint4 raw = reinterpret_cast<const uint4 *>(keys + p * dim)[lane16];
            unpack(raw, kv);
        }
        for (uint32_t dt = 0; dt < t_count; dt++) {
            const uint32_t tok = t0 + dt;
            const uint32_t node = static_cast<uint32_t>(anc.first) + tok;
            const float score =
                tree_key_visible(p, ctx_len, max_vis, anc.mask[node])
                    ? index_score_eval(qs[dt], ws[dt], kv, heads, dim, words, lane16, fast4)
                    : -INFINITY;
            if (lane16 == 0) {
                scores[static_cast<size_t>(tok) * score_stride + p] = score;
            }
        }
    }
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

extern "C" hipError_t rf_nemochonk_indexer_score(const float *q, const uint16_t *keys,
                                                 const float *weights, uint32_t positions,
                                                 uint32_t heads, uint32_t dim, uint32_t tokens,
                                                 float scale, size_t score_stride, float *scores,
                                                 hipStream_t stream)
{
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX || dim == 0 ||
        dim > RF_NEMOCHONK_INDEXER_DIM_MAX || dim % 8 != 0 || !aligned(keys)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(score_stride, idx_keys_per_group), groups_for(tokens, idx_t_tile));
    index_score_kernel<<<grid, idx_threads, 0, stream>>>(q, keys, weights, positions, heads, dim,
                                                         tokens, scale, score_stride, scores);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_indexer_score_prefill(const float *q, const uint16_t *keys,
                                                         const float *weights, uint32_t positions,
                                                         uint32_t heads, uint32_t dim,
                                                         uint32_t tokens, float scale,
                                                         size_t score_stride, float *scores,
                                                         hipStream_t stream)
{
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX ||
        dim != idx_pre_dim || !aligned(keys) || !aligned(q)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    if (score_stride < static_cast<size_t>(positions) + tokens - 1) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(score_stride, idx_pre_k_tile), groups_for(tokens, idx_pre_t_tile));
    index_score_prefill_kernel<<<grid, idx_pre_threads, 0, stream>>>(
        q, keys, weights, positions, heads, tokens, scale, score_stride, scores);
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
    index_select_kernel<<<tokens, select_threads, 0, stream>>>(scores, positions, top_k,
                                                               score_stride, visible);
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
    attention_sparse_prefill_kernel<<<tokens, flash_threads, 0, stream>>>(
        q, k, v, visible, positions, top_k, scale, out);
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
    if (args == nullptr || args->k == nullptr || args->v == nullptr || args->idx_k == nullptr ||
        args->k_dst == nullptr || args->v_dst == nullptr || args->idx_dst == nullptr ||
        args->dim == 0U || args->dim > threads || args->idx_dim == 0U || args->idx_dim > threads) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U) {
        return hipSuccess;
    }
    kv_store_kernel<<<args->tokens, threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_indexer_score_tree(const float *q, const uint16_t *keys,
                                                      const float *weights, uint32_t positions,
                                                      uint32_t heads, uint32_t dim, uint32_t tokens,
                                                      const struct rf_nemochonk_tree *tree,
                                                      float scale, size_t score_stride,
                                                      float *scores, hipStream_t stream)
{
    if (tokens == 0) {
        return hipSuccess;
    }
    tree_ancestors anc = {};
    uint32_t max_depth = 0;
    if (positions == 0 || heads == 0 || heads > RF_NEMOCHONK_INDEXER_HEADS_MAX || dim == 0 ||
        dim > RF_NEMOCHONK_INDEXER_DIM_MAX || dim % 8 != 0 || !aligned(keys) ||
        !build_tree_ancestors(tree, tokens, anc, max_depth)) {
        return hipErrorInvalidValue;
    }
    if (score_stride < static_cast<size_t>(positions) + tree->first + tokens - 1) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(groups_for(score_stride, idx_keys_per_group), groups_for(tokens, idx_t_tile));
    index_score_tree_kernel<<<grid, idx_threads, 0, stream>>>(
        q, keys, weights, positions, heads, dim, tokens, anc, scale, score_stride, scores);
    return hipGetLastError();
}

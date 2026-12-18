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
    const size_t row =
        (static_cast<size_t>(token) * RF_NEMOCHONK_ATTENTION_SPLITS + blockIdx.x) * heads;
#pragma unroll
    for (unsigned a = 0; a < 2; a++) {
        const unsigned h = w + a * waves_per_group;
        if (h < heads) {
            sums[a].write(part + (row + h) * (dim + 2), dim, lane, live);
        }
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

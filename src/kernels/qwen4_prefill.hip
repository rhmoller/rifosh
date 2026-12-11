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
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::wave;

constexpr unsigned dim = RF_QWEN4_PREFILL_HEAD_DIM;
constexpr unsigned dim_blocks = dim / 16;
constexpr unsigned group = RF_QWEN4_PREFILL_GROUP; // query heads per KV head
constexpr unsigned halves = 2;                     // of the dims, a wave each
constexpr unsigned half_blocks = dim_blocks / halves;
constexpr unsigned tile_tokens = 16;
constexpr unsigned waves = group * halves;
constexpr unsigned threads = waves * wave;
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

// K and V of keys first .. first + tile_keys - 1 (those up to last) into LDS.
__device__ void load_tile(const rf_qwen4_prefill_attention_args &a, unsigned g, uint32_t first,
                          uint32_t last, _Float16 (&k)[tile_keys][k_row], _Float16 (&v)[dim][v_row])
{
    constexpr unsigned pieces = dim / 8; // 16-byte pieces of a row
    const size_t row_width = static_cast<size_t>(a.kv_heads) * dim;
    for (unsigned i = threadIdx.x; i < tile_keys * pieces; i += threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        uint4 kp = {};
        uint4 vp = {};
        if (first + r <= last) {
            const size_t at =
                (first + r) * row_width + static_cast<size_t>(g) * dim + size_t{8} * c;
            kp = *reinterpret_cast<const uint4 *>(a.k_cache + at);
            vp = *reinterpret_cast<const uint4 *>(a.v_cache + at);
        }
        *reinterpret_cast<uint4 *>(&k[r][size_t{8} * c]) = kp;
        const auto *vh = reinterpret_cast<const _Float16 *>(&vp);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            v[8 * c + j][r] = vh[j];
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

__global__
__launch_bounds__(threads) void attention_prefill_kernel(rf_qwen4_prefill_attention_args a)
{
    __shared__ _Float16 k[tile_keys][k_row];
    __shared__ _Float16 v[dim][v_row];
    __shared__ float8 part[waves][wave]; // each wave's S over its dims

    const visibility vis(a);
    const unsigned g = blockIdx.x;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const unsigned head = g * group + w / halves;
    const unsigned b0 = half_blocks * (w % halves); // the wave's dims from 16 b0 on
    const uint32_t t0 = blockIdx.y * tile_tokens;
    const uint32_t t = t0 + lane % 16; // the lane's query
    const uint32_t last_t = min(t0 + tile_tokens, a.tokens) - 1;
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
            threadIdx.x < tile_tokens * blocks &&
            vis.sees_any(t0 + threadIdx.x / blocks, j0 + pool * (threadIdx.x % blocks), pool);
        // also: the last tile's K, V and S are read
        if (__syncthreads_or(static_cast<int>(seen)) == 0) {
            continue;
        }
        load_tile(a, g, j0, last, k, v);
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
        const uint16_t *key = a.keys + static_cast<size_t>(min(b0 + col, n_last - 1)) * idx_dim;
        float8 s = {};
#pragma unroll
        for (unsigned c = 0; c < idx_dim / 16; c++) {
            const half16 kf = *reinterpret_cast<const half16 *>(key + size_t{16} * c);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q[c], s);
        }
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            float score = fmaxf(s[i], 0.0f) * a.weight;
            score += __shfl_xor(score, 1, wave);
            score += __shfl_xor(score, 2, wave);
            const uint32_t b = b0 + 2 * i + half;
            if (col % idx_heads == 0 && t < a.tokens && b < n_vis) {
                a.score[t * a.score_stride + b] = score;
            }
        }
    }
}

// --- The router ------------------------------------------------------------------------------
//
// y = W x for F32 W of rows x k and its extra row (row `rows`), as rf_qwen4_router (not its
// bits): a workgroup takes 64 rows x 64 tokens through LDS 16 k at a time, a thread 4 rows
// (r, r + 16, ..) x 4 tokens.

constexpr unsigned gemm_rows_each = 4;   // rows a thread
constexpr unsigned gemm_tokens_each = 4; // tokens a thread
constexpr unsigned gemm_rows = 16 * gemm_rows_each;
constexpr unsigned gemm_tokens = 16 * gemm_tokens_each;
constexpr unsigned gemm_k = 16;
constexpr unsigned gemm_threads = 256;

struct router_args {
    const float *w;
    uint32_t rows;
    const float *extra;
    uint32_t k;
    const float *x;
    uint32_t tokens;
    float *y;
    float *extra_y;
};

// Row r of the product's rows + 1 (the extra last), or null past them.
__device__ const float *router_row(const router_args &a, uint32_t r)
{
    if (r < a.rows) {
        return a.w + static_cast<size_t>(r) * a.k;
    }
    return r == a.rows ? a.extra : nullptr;
}

// A chunk of 16 k of the tile's rows (or tokens) in LDS, [k][row].
template <unsigned N> using chunk = float[gemm_k][N + 4];

// The thread's 4 values of k (from 4 (threadIdx.x % 4)) of row (or token) threadIdx.x / 4.
template <unsigned N> __device__ void store_chunk(chunk<N> &c, float4 v)
{
    const unsigned at = threadIdx.x / 4;
    const unsigned k = 4 * (threadIdx.x % 4);
    if (at < N) {
        c[k][at] = v.x;
        c[k + 1][at] = v.y;
        c[k + 2][at] = v.z;
        c[k + 3][at] = v.w;
    }
}

// The thread's rows (tr + 16 i) x tokens (tt + 16 j), summed over k.
class router_sums
{
  public:
    __device__ void add(const chunk<gemm_rows> &ws, const chunk<gemm_tokens> &xs)
    {
        const unsigned tr = threadIdx.x % 16;
        const unsigned tt = threadIdx.x / 16;
#pragma unroll
        for (unsigned kk = 0; kk < gemm_k; kk++) {
            float wr[gemm_rows_each];
            float xt[gemm_tokens_each];
#pragma unroll
            for (unsigned i = 0; i < gemm_rows_each; i++) {
                wr[i] = ws[kk][tr + 16 * i];
            }
#pragma unroll
            for (unsigned j = 0; j < gemm_tokens_each; j++) {
                xt[j] = xs[kk][tt + 16 * j];
            }
#pragma unroll
            for (unsigned i = 0; i < gemm_rows_each; i++) {
#pragma unroll
                for (unsigned j = 0; j < gemm_tokens_each; j++) {
                    acc[i][j] = fmaf(wr[i], xt[j], acc[i][j]);
                }
            }
        }
    }

    __device__ void write(const router_args &a, uint32_t r0, uint32_t t0) const
    {
        const unsigned tr = threadIdx.x % 16;
        const unsigned tt = threadIdx.x / 16;
#pragma unroll
        for (unsigned i = 0; i < gemm_rows_each; i++) {
#pragma unroll
            for (unsigned j = 0; j < gemm_tokens_each; j++) {
                write_one(a, r0 + tr + 16 * i, t0 + tt + 16 * j, acc[i][j]);
            }
        }
    }

  private:
    __device__ static void write_one(const router_args &a, uint32_t r, uint32_t t, float v)
    {
        if (t >= a.tokens || r > a.rows) {
            return;
        }
        if (r < a.rows) {
            a.y[static_cast<size_t>(t) * a.rows + r] = v;
        } else {
            a.extra_y[t] = v;
        }
    }

    float acc[gemm_rows_each][gemm_tokens_each] = {};
};

__global__ __launch_bounds__(gemm_threads) void router_prefill_kernel(router_args a)
{
    __shared__ chunk<gemm_rows> ws;
    __shared__ chunk<gemm_tokens> xs;
    const uint32_t r0 = blockIdx.x * gemm_rows;
    const uint32_t t0 = blockIdx.y * gemm_tokens;
    // the thread's loads: row (or token) threadIdx.x / 4, k 4 (threadIdx.x % 4) .. + 3
    const unsigned load_at = threadIdx.x / 4;
    const unsigned load_k = 4 * (threadIdx.x % 4);
    const float *w_row = load_at < gemm_rows ? router_row(a, r0 + load_at) : nullptr;
    const float *x_row = load_at < gemm_tokens && t0 + load_at < a.tokens
                             ? a.x + static_cast<size_t>(t0 + load_at) * a.k
                             : nullptr;
    // the chunk of k from k0, loaded a chunk ahead
    const auto load = [&](const float *row, uint32_t k0) {
        return row != nullptr ? *reinterpret_cast<const float4 *>(row + k0 + load_k) : float4{};
    };
    float4 w_next = load(w_row, 0);
    float4 x_next = load(x_row, 0);
    router_sums sums;
    for (uint32_t k0 = 0; k0 < a.k; k0 += gemm_k) {
        const float4 wv = w_next;
        const float4 xv = x_next;
        __syncthreads(); // the last chunk is read
        store_chunk<gemm_rows>(ws, wv);
        store_chunk<gemm_tokens>(xs, xv);
        __syncthreads();
        // the next chunk's loads go out here, after the barriers (whose fences wait for every
        // load), and arrive during this chunk's products
        if (k0 + gemm_k < a.k) {
            w_next = load(w_row, k0 + gemm_k);
            x_next = load(x_row, k0 + gemm_k);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // the loads stay here
        sums.add(ws, xs);
    }
    sums.write(a, r0, t0);
}

} // namespace

extern "C" hipError_t rf_qwen4_router_prefill(const float *router, uint32_t rows,
                                              const float *shared_router, uint32_t k,
                                              const float *x, uint32_t tokens, float *logits,
                                              float *shared_logit, hipStream_t stream)
{
    const auto aligned = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (router == nullptr || shared_router == nullptr || x == nullptr || logits == nullptr ||
        shared_logit == nullptr || k == 0 || k % gemm_k != 0 || !aligned(router) ||
        !aligned(shared_router) || !aligned(x)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    const router_args a = {router, rows, shared_router, k, x, tokens, logits, shared_logit};
    const dim3 grid((rows + 1 + gemm_rows - 1) / gemm_rows,
                    (tokens + gemm_tokens - 1) / gemm_tokens);
    router_prefill_kernel<<<grid, gemm_threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_attention_prefill(const rf_qwen4_prefill_attention_args *args,
                                                 hipStream_t stream)
{
    const rf_qwen4_prefill_attention_args &a = *args;
    if (a.q == nullptr || a.k_cache == nullptr || a.v_cache == nullptr || a.out == nullptr ||
        a.kv_heads == 0 || a.heads != group * a.kv_heads ||
        (a.pick != nullptr && a.pick_stride < (static_cast<size_t>(a.pos) + a.tokens) / pool)) {
        return hipErrorInvalidValue;
    }
    if (a.tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(a.kv_heads, (a.tokens + tile_tokens - 1) / tile_tokens);
    attention_prefill_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_score_prefill(const rf_qwen4_index_args *args,
                                                   hipStream_t stream)
{
    const rf_qwen4_index_args &a = *args;
    if (a.q == nullptr || a.keys == nullptr || a.score == nullptr || a.heads != idx_heads ||
        a.dim != idx_dim || a.score_stride < (static_cast<size_t>(a.pos) + a.tokens) / pool) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_last = (a.pos + a.tokens) / pool;
    if (a.tokens == 0 || n_last == 0) {
        return hipSuccess;
    }
    const dim3 grid((n_last + idx_blocks - 1) / idx_blocks,
                    (a.tokens + idx_tokens - 1) / idx_tokens);
    index_score_prefill_kernel<<<grid, idx_threads, 0, stream>>>(a);
    return hipGetLastError();
}

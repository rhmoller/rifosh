// Attention of a prefill batch on the 16x16x16 f16 matrix instructions (rf_ops.h,
// rf_inkling_attention_prefill): rf_inkling_attention's result with q and the softmax weights
// rounded to f16 on the way into the products (f32 sums), ~1e-3 relative. For prefill only: it is
// not batch invariant.
//
// A workgroup takes KV head g and `tile_tokens` query tokens: wave w the tokens
// 16 (w / 3) .. 16 (w / 3) + 15 of query head 3 g + w % 3. It walks the keys those tokens see
// in tiles of `tile_keys`, K into LDS as [key][dim] and V as [dim][key]. Per 16 keys a wave
// computes S^T = K Q^T (lane l: query l % 16, keys 2 v + l / 16), then O^T += V^T P^T: in
// that layout a lane holds one query's scores, so the row max and sum take one shuffle with
// lane l ^ 16, and P^T's B fragment (lane l % 16: query l % 16, its 16 keys) another 8. The
// running max starts at 0, the sink's zero logit, which the sum gets as exp(-m) at the end.

#include "prim/math.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::sigmoid;
using rf_device::wave;

constexpr unsigned dim = RF_INKLING_HEAD_DIM;
constexpr unsigned group = 3; // query heads per KV head
constexpr unsigned tile_tokens = 32;
constexpr unsigned token_blocks = tile_tokens / 16;
constexpr unsigned waves = group * token_blocks;
constexpr unsigned threads = waves * wave;
constexpr unsigned tile_keys = 64;
constexpr unsigned key_blocks = tile_keys / 16;
constexpr unsigned k_row = dim + 8;       // halves; padding spreads LDS banks
constexpr unsigned v_row = tile_keys + 8; // halves
constexpr unsigned max_rel = 16;          // RF_INKLING_REL

// out * sigmoid(gate), rounded to f32 (for gated16: prim/math.h)
__device__ float gate_value(float out, float gate)
{
    return rf_round::f32_rounded(out * sigmoid(gate));
}

__device__ size_t key_row(const rf_inkling_attention_args &a, uint32_t pos)
{
    return a.ring > 0 ? pos % a.ring : pos;
}

// K and V of keys first .. first + tile_keys - 1 (those up to last) into LDS.
__device__ void load_tile(const rf_inkling_attention_args &a, unsigned g, uint32_t first,
                          uint32_t last, _Float16 (&k)[tile_keys][k_row], _Float16 (&v)[dim][v_row])
{
    constexpr unsigned pieces = dim / 8; // 16-byte pieces of a row
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    for (unsigned i = threadIdx.x; i < tile_keys * pieces; i += threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        uint4 kp = {};
        uint4 vp = {};
        if (first + r <= last) {
            const size_t at =
                key_row(a, first + r) * row_width + static_cast<size_t>(g) * dim + size_t{8} * c;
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

// One lane's query: its token, position and inputs. Q goes in as B fragments of Q^T.
class lane_query
{
  public:
    __device__ lane_query(const rf_inkling_attention_args &a, uint32_t t, uint32_t queries,
                          unsigned head)
        : q{}, at_(static_cast<size_t>(t < queries ? t : 0) * a.n_head + head),
          pos(a.n_keys - 1 + t), sink(a.sink[at_]), rel{}, live_(t < queries)
    {
        const float *qp = a.q + at_ * dim;
#pragma unroll
        for (unsigned c = 0; c < dim / 16; c++) {
#pragma unroll
            for (unsigned i = 0; i < 16; i++) {
                q[c][i] = static_cast<_Float16>(qp[size_t{16} * c + i]);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < max_rel; r++) {
            rel[r] = r < a.n_rel ? a.rel[at_ * a.n_rel + r] : 0.0f;
        }
    }

    // The logit of key j from its score q.k, or -inf where the query does not see it.
    __device__ float logit(const rf_inkling_attention_args &a, uint32_t j, float score) const
    {
        const uint32_t d = pos - j;
        const bool seen = live_ && j <= pos && (a.window == 0 || d < a.window);
        float bias = 0.0f;
        if (seen && d < a.extent) {
            const float *rb = a.rel_bias + static_cast<size_t>(d) * a.n_rel;
#pragma unroll
            for (unsigned r = 0; r < max_rel; r++) {
                bias += (r < a.n_rel ? rb[r] : 0.0f) * rel[r];
            }
        }
        return seen ? score * a.scale + (bias - sink) : -INFINITY;
    }

    [[nodiscard]] __device__ const half16 &fragment(unsigned c) const
    {
        return q[c];
    }
    [[nodiscard]] __device__ bool live() const
    {
        return live_;
    }
    [[nodiscard]] __device__ size_t at() const
    {
        return at_;
    } // (t, head) of q, rel, out

  private:
    half16 q[dim / 16];
    size_t at_;
    uint32_t pos; // query t is key n_keys - 1 + t
    float sink;
    float rel[max_rel];
    bool live_;
};

// The online softmax of a lane's query over its keys, and O^T (lane: dims 16 b + 2 i + l / 16).
class softmax_sum
{
  public:
    // Keys j0 + 2 i + half (i = 0..7) with logits l; partner lane l ^ 16 has the others. V^T
    // of the 16 keys from LDS column kb.
    __device__ void add(const float (&l)[8], unsigned half, unsigned lane,
                        const _Float16 (&v)[dim][v_row], unsigned kb)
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
        for (unsigned b = 0; b < dim / 16; b++) {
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
        for (unsigned b = 0; b < dim / 16; b++) {
            const half16 vf =
                *reinterpret_cast<const half16 *>(&v[size_t{16} * b + lane % 16][size_t{16} * kb]);
            acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
        }
    }

    __device__ void write(const rf_inkling_attention_args &a, const lane_query &q,
                          unsigned half) const
    {
        const float total = sum + __shfl_xor(sum, 16, wave) + expf(-m);
        if (!q.live()) {
            return;
        }
#pragma unroll
        for (unsigned b = 0; b < dim / 16; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                const size_t at = q.at() * dim + size_t{16} * b + size_t{2} * i + half;
                const float o = acc[b][i] / total;
                if (a.out != nullptr) {
                    a.out[at] = o;
                }
                if (a.gate == nullptr) {
                    continue;
                }
                const float gated = gate_value(o, a.gate[at]);
                if (a.gated16 != nullptr) {
                    reinterpret_cast<_Float16 *>(a.gated16)[at] = static_cast<_Float16>(gated);
                } else {
                    a.gated[at] = gated;
                }
            }
        }
    }

  private:
    float8 acc[dim / 16] = {};
    float m = 0.0f; // the sink's zero logit
    float sum = 0.0f;
};

// The oldest key token t sees.
__device__ uint32_t oldest_key(const rf_inkling_attention_args &a, uint32_t t)
{
    return a.window > 0 && a.n_keys - 1 + t >= a.window ? a.n_keys + t - a.window : 0;
}

__global__ __launch_bounds__(threads) void attention_prefill_kernel(rf_inkling_attention_args a,
                                                                    uint32_t queries)
{
    __shared__ _Float16 k[tile_keys][k_row];
    __shared__ _Float16 v[dim][v_row];

    const unsigned g = blockIdx.x;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const uint32_t t0 = blockIdx.y * tile_tokens;
    const uint32_t wave_t0 = t0 + 16 * (w / group);
    const lane_query q(a, wave_t0 + lane % 16, queries, g * group + w % group);
    const uint32_t wave_lo = oldest_key(a, wave_t0);
    const uint32_t wave_last = a.n_keys - 1 + min(wave_t0 + 15, queries - 1);
    const uint32_t tile_last = a.n_keys - 1 + min(t0 + tile_tokens - 1, queries - 1);
    softmax_sum out;
    for (uint32_t first = oldest_key(a, t0) / 16 * 16; first <= tile_last; first += tile_keys) {
        __syncthreads(); // the last tile's readers are done
        load_tile(a, g, first, tile_last, k, v);
        __syncthreads();
#pragma unroll 1
        for (unsigned kb = 0; kb < key_blocks; kb++) {
            const uint32_t j0 = first + 16 * kb;
            if (j0 > wave_last || j0 + 15 < wave_lo) {
                continue; // no query of this wave sees these keys
            }
            // S^T = K Q^T; lane: keys j0 + 2 i + half
            float8 s = {};
#pragma unroll
            for (unsigned c = 0; c < dim / 16; c++) {
                const half16 kf = *reinterpret_cast<const half16 *>(
                    &k[size_t{16} * kb + lane % 16][size_t{16} * c]);
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q.fragment(c), s);
            }
            float l[8];
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                l[i] = q.logit(a, j0 + 2 * i + half, s[i]);
            }
            out.add(l, half, lane, v, kb);
        }
    }
    out.write(a, q, half);
}

} // namespace

extern "C" hipError_t rf_inkling_attention_prefill(const rf_inkling_attention_args *args,
                                                   hipStream_t stream)
{
    const rf_inkling_attention_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.n_keys == 0 || queries > RF_TOKENS_MAX ||
        a.n_keys + queries - 1 > RF_INKLING_ATTENTION_MAX_KEYS || a.n_head_kv == 0 ||
        a.n_head != group * a.n_head_kv || a.n_rel > max_rel || a.scores != nullptr ||
        (a.out == nullptr && a.gate == nullptr) || (a.gated16 != nullptr && a.gate == nullptr) ||
        (a.ring > 0 && (a.window == 0 || a.ring < a.window + queries - 1))) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(a.n_head_kv, (queries + tile_tokens - 1) / tile_tokens);
    attention_prefill_kernel<<<grid, threads, 0, stream>>>(a, queries);
    return hipGetLastError();
}

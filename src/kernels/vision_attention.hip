// Non-causal multi-head flash attention for vision encoders (rf_vision_ops.h,
// rf_vision_attention) on the 16x16x16 f16 matrix instructions (WMMA, f32 sums).
//
// A workgroup takes one head and `tile_tokens` (16 * QBlocks * Waves) query tokens: each wave
// holds QBlocks tiles of 16 queries in registers (as B fragments of Q^T) and walks all keys
// 0 .. tokens - 1 in tiles of `tile_keys`, staging K into LDS as [key][dim] and V as
// [dim][key] (with an 8-half XOR column swizzle to avoid LDS write bank conflicts). Per 16 keys
// a wave computes S^T = K Q^T (lane l: query l % 16, keys 2 i + l / 16), updates its online
// softmax in base 2 (exp2f on scaled logits), and accumulates O^T += V^T P^T.
// Supports head dims 64, 80 (72 padded to 80) and 128.

#include "prim/math.h"
#include "rf_vision_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

using rf_device::wave;

constexpr float log2e = 1.4426950408889634074f;
constexpr unsigned grid_max = 65535;

// 8-half (16-byte) XOR swizzle on the key column of V in LDS (TileKeys = 64): spreads
// consecutive 8-element chunks of a row across all 8 4-bank groups during the transposed write
// while keeping every 8-half read 16-byte aligned and conflict-free.
__device__ unsigned v_swizzle(unsigned dim_row, unsigned key_col)
{
    return key_col ^ (((dim_row >> 3) & 7U) << 3);
}

// K and V of keys first .. first + TileKeys - 1 (masked to zero past tokens) into LDS.
template <unsigned Dim, unsigned Threads, unsigned TileKeys, unsigned KRow, unsigned VRow>
__device__ void load_kv_tile(const _Float16 *k_base, const _Float16 *v_base, uint32_t tokens,
                             size_t row_width, unsigned head, uint32_t first,
                             _Float16 (&ks)[TileKeys][KRow], _Float16 (&vs)[Dim][VRow])
{
    constexpr unsigned pieces = Dim / 8; // 16-byte pieces per row
    const size_t head_off = static_cast<size_t>(head) * Dim;
    for (unsigned i = threadIdx.x; i < TileKeys * pieces; i += Threads) {
        const unsigned r = i / pieces;
        const unsigned c = i % pieces;
        uint4 kp = {};
        uint4 vp = {};
        if (first + r < tokens) {
            const size_t at = (static_cast<size_t>(first) + r) * row_width + head_off +
                              static_cast<size_t>(8) * c;
            kp = *reinterpret_cast<const uint4 *>(k_base + at);
            vp = *reinterpret_cast<const uint4 *>(v_base + at);
        }
        *reinterpret_cast<uint4 *>(&ks[r][static_cast<size_t>(8) * c]) = kp;
        const auto *vh = reinterpret_cast<const _Float16 *>(&vp);
        const unsigned r_swz = v_swizzle(8 * c, r);
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            vs[8 * c + j][r_swz] = vh[j];
        }
    }
}

// One lane's query: B fragments of Q^T for token t, head `head`.
template <unsigned Dim> class lane_query
{
  public:
    __device__ lane_query(const _Float16 *q_base, uint32_t t, uint32_t tokens, uint32_t heads,
                          unsigned head)
        : q{}, at_((static_cast<size_t>(t < tokens ? t : 0) * heads + head) * Dim),
          live_(t < tokens)
    {
        if (live_) {
            const _Float16 *qp = q_base + at_;
#pragma unroll
            for (unsigned c = 0; c < Dim / 16; c++) {
                q[c] = *reinterpret_cast<const half16 *>(qp + static_cast<size_t>(16) * c);
            }
        }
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
    }

  private:
    half16 q[Dim / 16];
    size_t at_;
    bool live_;
};

// Loads 16 halves of V^T for output dim row `row` and key block `kb` from swizzled LDS.
template <unsigned Dim, unsigned VRow>
__device__ half16 load_v_fragment(const _Float16 (&vs)[Dim][VRow], unsigned row, unsigned kb)
{
    const unsigned col_lo = v_swizzle(row, 16 * kb);
    const unsigned col_hi = v_swizzle(row, 16 * kb + 8);
    const uint4 lo = *reinterpret_cast<const uint4 *>(&vs[row][col_lo]);
    const uint4 hi = *reinterpret_cast<const uint4 *>(&vs[row][col_hi]);
    const auto *l = reinterpret_cast<const _Float16 *>(&lo);
    const auto *h = reinterpret_cast<const _Float16 *>(&hi);
    half16 vf = {};
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        vf[i] = l[i];
        vf[8 + i] = h[i];
    }
    return vf;
}

// Online softmax (base 2) and O^T accumulator for one lane's query.
template <unsigned Dim> class softmax_acc
{
  public:
    __device__ half16 prepare_p(const float (&l)[8], unsigned half)
    {
        float block_max = l[0];
#pragma unroll
        for (unsigned i = 1; i < 8; i++) {
            block_max = fmaxf(block_max, l[i]);
        }
        block_max = fmaxf(block_max, __shfl_xor(block_max, 16, wave));
        const float m_new = fmaxf(m, block_max);
        const float factor = m == -INFINITY ? 0.0f : exp2f(m - m_new);
        m = m_new;
        sum *= factor;
#pragma unroll
        for (unsigned b = 0; b < Dim / 16; b++) {
            acc[b] *= factor;
        }
        half16 pf = {};
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const float p = exp2f(l[i] - m); // 0 where masked (-inf)
            sum += p;
            const float other = __shfl_xor(p, 16, wave);
            pf[2 * i] = static_cast<_Float16>(half == 0 ? p : other);
            pf[2 * i + 1] = static_cast<_Float16>(half == 0 ? other : p);
        }
        return pf;
    }

    __device__ void mma_v(unsigned b, const half16 &vf, const half16 &pf)
    {
        acc[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, acc[b]);
    }

    __device__ void write(const rf_vision_attention_args &a, const lane_query<Dim> &q,
                          unsigned half) const
    {
        const float inv = 1.0f / (sum + __shfl_xor(sum, 16, wave));
        if (!q.live()) {
            return;
        }
        auto *out16 = reinterpret_cast<_Float16 *>(a.out16);
#pragma unroll
        for (unsigned b = 0; b < Dim / 16; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                const size_t idx =
                    q.at() + static_cast<size_t>(16) * b + static_cast<size_t>(2) * i + half;
                const float o = acc[b][i] * inv;
                if (a.out != nullptr) {
                    a.out[idx] = o;
                }
                if (out16 != nullptr) {
                    out16[idx] = static_cast<_Float16>(o);
                }
            }
        }
    }

  private:
    float8 acc[Dim / 16] = {};
    float m = -INFINITY;
    float sum = 0.0f;
};

template <unsigned Dim, unsigned QBlocks, unsigned TileKeys, unsigned KRow, unsigned VRow>
__device__ void step_key_block(const _Float16 (&ks)[TileKeys][KRow],
                               const _Float16 (&vs)[Dim][VRow], const lane_query<Dim> &q0,
                               const lane_query<Dim> &q1, uint32_t j0, uint32_t tokens,
                               float scale_log2, unsigned half, unsigned lane, unsigned kb,
                               softmax_acc<Dim> (&out)[QBlocks])
{
    float8 s[QBlocks] = {};
#pragma unroll
    for (unsigned c = 0; c < Dim / 16; c++) {
        const half16 kf = *reinterpret_cast<const half16 *>(
            &ks[static_cast<size_t>(16) * kb + lane % 16][static_cast<size_t>(16) * c]);
        s[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q0.fragment(c), s[0]);
        if constexpr (QBlocks > 1) {
            s[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, q1.fragment(c), s[1]);
        }
        if ((c & 1U) == 1U) {
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    half16 pf[QBlocks];
    const bool full = j0 + 16 <= tokens;
#pragma unroll
    for (unsigned qb = 0; qb < QBlocks; qb++) {
        float l[8];
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const uint32_t j = j0 + 2 * i + half;
            l[i] = (full || j < tokens) ? s[qb][i] * scale_log2 : -INFINITY;
        }
        pf[qb] = out[qb].prepare_p(l, half);
    }
#pragma unroll
    for (unsigned b = 0; b < Dim / 16; b++) {
        const half16 vf = load_v_fragment(vs, 16 * b + lane % 16, kb);
#pragma unroll
        for (unsigned qb = 0; qb < QBlocks; qb++) {
            out[qb].mma_v(b, vf, pf[qb]);
        }
        if ((b & 1U) == 1U) {
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <unsigned Dim, unsigned Waves, unsigned QBlocks, unsigned TileKeys>
__global__ __launch_bounds__(Waves *wave) void vision_attention_kernel(rf_vision_attention_args a,
                                                                       float scale_log2)
{
    constexpr unsigned threads = Waves * wave;
    constexpr unsigned tile_tokens = 16 * QBlocks * Waves;
    constexpr unsigned key_blocks = TileKeys / 16;
    constexpr unsigned k_row = Dim + 8;      // halves; +8 avoids LDS bank conflicts
    constexpr unsigned v_row = TileKeys + 8; // halves

    __shared__ __attribute__((aligned(32))) _Float16 ks[TileKeys][k_row];
    __shared__ __attribute__((aligned(32))) _Float16 vs[Dim][v_row];

    const unsigned head = blockIdx.x;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned half = lane / 16;
    const size_t row_width = static_cast<size_t>(a.heads) * Dim;
    const auto *q16 = reinterpret_cast<const _Float16 *>(a.q16);
    const auto *k16 = reinterpret_cast<const _Float16 *>(a.k16);
    const auto *v16 = reinterpret_cast<const _Float16 *>(a.v16);

    const uint32_t wave_t0 = blockIdx.y * tile_tokens + 16 * QBlocks * w;
    const lane_query<Dim> q0(q16, wave_t0 + lane % 16, a.tokens, a.heads, head);
    const lane_query<Dim> q1(q16, wave_t0 + (QBlocks > 1 ? 16U : 0U) + lane % 16, a.tokens, a.heads,
                             head);
    softmax_acc<Dim> out[QBlocks];

    for (uint32_t first = 0; first < a.tokens; first += TileKeys) {
        __syncthreads();
        load_kv_tile<Dim, threads, TileKeys, k_row, v_row>(k16, v16, a.tokens, row_width, head,
                                                           first, ks, vs);
        __syncthreads();
#pragma unroll 1
        for (unsigned kb = 0; kb < key_blocks; kb++) {
            const uint32_t j0 = first + 16 * kb;
            if (j0 >= a.tokens) {
                break;
            }
            step_key_block<Dim, QBlocks, TileKeys, k_row, v_row>(ks, vs, q0, q1, j0, a.tokens,
                                                                 scale_log2, half, lane, kb, out);
        }
    }
    out[0].write(a, q0, half);
    if constexpr (QBlocks > 1) {
        out[1].write(a, q1, half);
    }
}

template <unsigned Dim, unsigned Waves, unsigned QBlocks, unsigned TileKeys>
hipError_t launch_vision_attention(const rf_vision_attention_args &a, hipStream_t stream)
{
    constexpr unsigned tile_tokens = 16 * QBlocks * Waves;
    const uint32_t y_blocks = (a.tokens + tile_tokens - 1) / tile_tokens;
    if (a.heads > grid_max || y_blocks > grid_max) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(a.heads, y_blocks);
    vision_attention_kernel<Dim, Waves, QBlocks, TileKeys>
        <<<grid, Waves * wave, 0, stream>>>(a, a.scale * log2e);
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_vision_attention(const struct rf_vision_attention_args *args,
                                          hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const rf_vision_attention_args &a = *args;
    if (a.q16 == nullptr || a.k16 == nullptr || a.v16 == nullptr || a.tokens == 0 || a.heads == 0 ||
        (a.out == nullptr && a.out16 == nullptr) || !aligned16(a.q16) || !aligned16(a.k16) ||
        !aligned16(a.v16)) {
        return hipErrorInvalidValue;
    }
    switch (a.dim) {
    case 64:
        return launch_vision_attention<64, 8, 2, 64>(a, stream);
    case 80:
        return launch_vision_attention<80, 8, 2, 64>(a, stream);
    case 96:
        return launch_vision_attention<96, 8, 1, 64>(a, stream);
    case 128:
        return launch_vision_attention<128, 8, 1, 64>(a, stream);
    default:
        return hipErrorInvalidValue;
    }
}

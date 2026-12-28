// Chunkwise parallel WY-WMMA prefill for NemoChonk's 3-step Gated Delta Rule
// (rf_nemochonk_delta_prefill_wy in rf_nemochonk_ops.h).
//
// Splits tokens into chunks of CT = 16 tokens (M = 48 micro-steps) and processes tiles of up to
// TILE_CHUNKS = 16 chunks (256 tokens, ~13.3 MiB scratch fitting inside Strix Halo's 32 MiB MALL):
//   Stage 1 (delta_wy_prep_kernel, grid = (heads, n_chunks)):
//     All heads of chunk c run together, sharing the chunk's slice of `mixed` in L2. Computes
//     L2-normalized Q/K, strictly lower-triangular L, causal intra-chunk A, block-16 WMMA
//     inversion T = (I + L)^{-1}, W = T (B exp(G) K), U = T (B V), transposed K_tilde_t,
//     decayed Q_sc, and chunk decay exp(g_end).
//   Stage 2 (delta_wy_scan_kernel, grid = (heads, 2)):
//     Keeps each head's 128 x 32 state tile in F32 registers across chunks, updating via F16 WMMA:
//       D = U - W S,  O = (Q_sc S + A D) / sqrt(D),  S = decay * S + K_tilde_t @ D.

#include "prim/math.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using float8 = float __attribute__((ext_vector_type(8)));

constexpr unsigned wy_wave = rf_device::wave;
constexpr unsigned wy_dim = RF_NEMOCHONK_DELTA_DIM;     // 128
constexpr unsigned wy_val = RF_NEMOCHONK_DELTA_VALUE;   // 64
constexpr unsigned wy_steps = RF_NEMOCHONK_DELTA_STEPS; // 3
constexpr unsigned wy_ct = 16;
constexpr unsigned wy_m = wy_ct * wy_steps; // 48
constexpr unsigned wy_tile_chunks = 16;     // 256 tokens/tile (~13.3 MiB for 24 heads)
constexpr unsigned wy_threads = 128;        // 4 waves
constexpr unsigned wy_kp = wy_dim + 8;      // padded stride to avoid LDS bank conflicts
constexpr unsigned wy_mp = wy_m + 8;

static_assert(wy_dim == 128U && wy_val == 64U && wy_steps == 3U && wy_wave == 32U);

struct wy_bufs {
    _Float16 *w;         // [tile_chunks * heads][M][D]
    _Float16 *u;         // [tile_chunks * heads][M][V]
    _Float16 *k_tilde_t; // [tile_chunks * heads][D][M]
    _Float16 *q_sc;      // [tile_chunks * heads][CT][D]
    _Float16 *a_mat;     // [tile_chunks * heads][CT][M]
    float *decay;        // [tile_chunks * heads]
};

constexpr size_t align256(size_t n)
{
    return (n + 255U) & ~size_t{255U};
}

size_t wy_layout(uint32_t heads, void *scratch, wy_bufs *out)
{
    const size_t max_c = static_cast<size_t>(wy_tile_chunks) * heads;
    size_t off = 0U;
    auto *base = static_cast<uint8_t *>(scratch);
    const auto take = [&](size_t bytes) -> void * {
        off = align256(off);
        void *p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    wy_bufs b = {};
    b.w = static_cast<_Float16 *>(take(max_c * wy_m * wy_dim * sizeof(_Float16)));
    b.u = static_cast<_Float16 *>(take(max_c * wy_m * wy_val * sizeof(_Float16)));
    b.k_tilde_t = static_cast<_Float16 *>(take(max_c * wy_dim * wy_m * sizeof(_Float16)));
    b.q_sc = static_cast<_Float16 *>(take(max_c * wy_ct * wy_dim * sizeof(_Float16)));
    b.a_mat = static_cast<_Float16 *>(take(max_c * wy_ct * wy_m * sizeof(_Float16)));
    b.decay = static_cast<float *>(take(max_c * sizeof(float)));
    if (out != nullptr) {
        *out = b;
    }
    return align256(off);
}

__device__ __forceinline__ float wy_softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float wy_wave_sum(float v)
{
#pragma unroll
    for (unsigned off = 16U; off > 0U; off >>= 1) {
        v += __shfl_xor(v, static_cast<int>(off), static_cast<int>(wy_wave));
    }
    return v;
}

__device__ __forceinline__ void wy_l2_norm_f16(const float *__restrict__ src, unsigned lane,
                                               float eps, float unit, _Float16 *__restrict__ dst)
{
    const float4 v = *reinterpret_cast<const float4 *>(src + static_cast<size_t>(lane) * 4U);
    float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
    sq = wy_wave_sum(sq);
    const float sc = unit / sqrtf(sq * (1.0f / static_cast<float>(wy_dim)) + eps);
    *reinterpret_cast<half4 *>(dst + static_cast<size_t>(lane) * 4U) =
        half4{static_cast<_Float16>(v.x * sc), static_cast<_Float16>(v.y * sc),
              static_cast<_Float16>(v.z * sc), static_cast<_Float16>(v.w * sc)};
}

struct wy_prep_lds {
    union {
        struct {
            _Float16 k[wy_m][wy_kp];  // 13,056 B
            _Float16 q[wy_ct][wy_kp]; //  4,352 B
            float l[wy_m][wy_m];      //  9,216 B
        } p1;                         // 26,624 B
        struct {
            _Float16 k_t[wy_dim][wy_mp]; // 14,336 B
            _Float16 v_t[wy_val][wy_mp]; //  7,168 B
        } p2;                            // 21,504 B
    } u;
    _Float16 t[wy_m][wy_mp]; // 5,376 B
    float g[wy_m];           //   192 B
    float b[wy_m];           //   192 B
};
static_assert(sizeof(wy_prep_lds) <= 32768U);

__device__ __forceinline__ void wy_zero_token_slot(wy_prep_lds &s, unsigned tok, unsigned lane)
{
    const size_t col = static_cast<size_t>(lane) * 4U;
    *reinterpret_cast<half4 *>(&s.u.p1.q[tok][col]) = half4{};
#pragma unroll
    for (unsigned st = 0U; st < wy_steps; st++) {
        const unsigned u = tok * wy_steps + st;
        *reinterpret_cast<half4 *>(&s.u.p1.k[u][col]) = half4{};
        if (lane == 0U) {
            s.b[u] = 0.0f;
            s.g[u] = 0.0f;
        }
    }
}

__device__ __forceinline__ void
wy_load_qk_and_gates(wy_prep_lds &s, const float *__restrict__ mixed,
                     const float *__restrict__ alpha, const float *__restrict__ beta,
                     size_t gate_token, uint32_t heads, unsigned h, uint32_t t0, uint32_t tn,
                     float dt_b, float ah, unsigned w, unsigned lane)
{
    const size_t head_dim = static_cast<size_t>(heads) * wy_dim;
    const size_t values_off = head_dim * (1U + wy_steps);
    const size_t mixed_token = values_off + static_cast<size_t>(heads) * wy_steps * wy_val;
    const float eps = 1e-6f / static_cast<float>(wy_dim);
    const float unit = 1.0f / sqrtf(static_cast<float>(wy_dim));

    for (unsigned tok = w; tok < wy_ct; tok += 4U) {
        if (tok >= tn) {
            wy_zero_token_slot(s, tok, lane);
            continue;
        }
        const float *mt = mixed + static_cast<size_t>(t0 + tok) * mixed_token;
        wy_l2_norm_f16(mt + static_cast<size_t>(h) * wy_dim, lane, eps, unit, s.u.p1.q[tok]);
        const size_t g_at = static_cast<size_t>(t0 + tok) * gate_token;
#pragma unroll
        for (unsigned st = 0U; st < wy_steps; st++) {
            const unsigned u = tok * wy_steps + st;
            wy_l2_norm_f16(mt + (1U + st) * head_dim + static_cast<size_t>(h) * wy_dim, lane, eps,
                           unit, s.u.p1.k[u]);
            if (lane == 0U) {
                s.b[u] = rf_device::sigmoid(beta[g_at + static_cast<size_t>(st) * heads + h]);
                s.g[u] = (st == 0U) ? (wy_softplus(alpha[g_at + h] + dt_b) * ah) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float acc = 0.0f;
        for (unsigned u = 0U; u < wy_m; u++) {
            acc += s.g[u];
            s.g[u] = acc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_compute_la_and_qsc(wy_prep_lds &s, uint32_t tn, uint32_t m_eff,
                                                      size_t chunk_id, const wy_bufs &bufs,
                                                      unsigned w, unsigned lane, unsigned hh,
                                                      unsigned l16)
{
    constexpr uint8_t l_bm[6] = {0, 1, 1, 2, 2, 2};
    constexpr uint8_t l_bn[6] = {0, 0, 1, 0, 1, 2};
    for (unsigned ti = w; ti < 6U; ti += 4U) {
        const unsigned bm = l_bm[ti];
        const unsigned bn = l_bn[ti];
        float8 acc = {};
#pragma nounroll
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.u.p1.k[bm * 16U + l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.k[bn * 16U + l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        const unsigned col = bn * 16U + l16;
        const float gj = s.g[col];
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = bm * 16U + 2U * i + hh;
            s.u.p1.l[row][col] =
                (row > col && row < m_eff) ? (acc[i] * s.b[row] * expf(s.g[row] - gj)) : 0.0f;
        }
    }

    if (w < 3U) {
        const unsigned bn = w;
        float8 acc = {};
#pragma nounroll
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.k[bn * 16U + l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        const unsigned col = bn * 16U + l16;
        const float gj = s.g[col];
        _Float16 *a_dst = bufs.a_mat + chunk_id * wy_ct * wy_m;
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            const unsigned u_end = row * wy_steps + (wy_steps - 1U);
            a_dst[static_cast<size_t>(row) * wy_m + col] = static_cast<_Float16>(
                (row < tn && col <= u_end) ? (acc[i] * expf(s.g[u_end] - gj)) : 0.0f);
        }
    }
    __syncthreads();

    _Float16 *q_dst = bufs.q_sc + chunk_id * wy_ct * wy_dim;
    const size_t l4 = static_cast<size_t>(lane) * 4U;
    for (unsigned tok = w; tok < wy_ct; tok += 4U) {
        const float dec = (tok < tn) ? expf(s.g[tok * wy_steps + (wy_steps - 1U)]) : 0.0f;
        const half4 qv = *reinterpret_cast<const half4 *>(&s.u.p1.q[tok][l4]);
        *reinterpret_cast<half4 *>(q_dst + static_cast<size_t>(tok) * wy_dim + l4) =
            half4{static_cast<_Float16>(static_cast<float>(qv[0]) * dec),
                  static_cast<_Float16>(static_cast<float>(qv[1]) * dec),
                  static_cast<_Float16>(static_cast<float>(qv[2]) * dec),
                  static_cast<_Float16>(static_cast<float>(qv[3]) * dec)};
    }
    for (unsigned u = w; u < wy_m; u += 4U) {
        if (lane < 12U) {
            *reinterpret_cast<half4 *>(&s.t[u][l4]) = half4{};
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_invert_diag(wy_prep_lds &s, unsigned w, unsigned lane,
                                               unsigned l16)
{
    if (w < 3U) {
        const unsigned b0 = w * 16U;
        const unsigned j = l16;
        float t_col[16];
#pragma unroll
        for (unsigned r = 0U; r < 16U; r++) {
            t_col[r] = (r == j) ? 1.0f : 0.0f;
        }
        for (unsigned r = 1U; r < 16U; r++) {
            if (j < r) {
                float sum = s.u.p1.l[b0 + r][b0 + j];
                for (unsigned m = j + 1U; m < r; m++) {
                    sum = fmaf(s.u.p1.l[b0 + r][b0 + m], t_col[m], sum);
                }
                t_col[r] = -sum;
            }
        }
        if (lane < 16U) {
#pragma unroll
            for (unsigned r = 0U; r < 16U; r++) {
                s.t[b0 + r][b0 + j] = static_cast<_Float16>(t_col[r]);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_stage_inv_blocks(wy_prep_lds &s, unsigned w, unsigned lane,
                                                    unsigned l16)
{
    if (w < 3U && lane < 16U) {
        const unsigned r = l16;
        const unsigned lm = (w == 0U) ? 16U : 32U;
        const unsigned ln = (w == 1U) ? 16U : 0U;
#pragma unroll
        for (unsigned j = 0U; j < 16U; j++) {
            s.u.p1.q[r][w * 16U + j] = static_cast<_Float16>(s.u.p1.l[lm + r][ln + j]);
        }
    }
    if (w == 3U && lane < 16U) {
        const unsigned r = l16;
#pragma unroll
        for (unsigned j = 0U; j < 16U; j++) {
            s.u.p1.q[r][48U + j] = s.t[j][r];
            s.u.p1.q[r][64U + j] = s.t[16U + j][16U + r];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_invert_offdiag(wy_prep_lds &s, unsigned w, unsigned hh,
                                                  unsigned l16)
{
    if (w < 3U) {
        const unsigned t_off = (w == 1U) ? 64U : 48U;
        const half16 a =
            *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][static_cast<size_t>(w) * 16U]);
        const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][t_off]);
        float8 acc = {};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            s.u.p1.q[l16][80U + w * 16U + 2U * i + hh] = static_cast<_Float16>(acc[i]);
        }
    }
    __syncthreads();

    if (w < 2U) {
        const unsigned tr0 = (w == 0U) ? 16U : 32U;
        const unsigned tc0 = (w == 0U) ? 0U : 16U;
        const half16 a = *reinterpret_cast<const half16 *>(&s.t[tr0 + l16][tr0]);
        const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][80U + w * 16U]);
        float8 acc = {};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const float val = -acc[i];
            s.t[tr0 + 2U * i + hh][tc0 + l16] = static_cast<_Float16>(val);
            if (w == 0U) {
                s.u.p1.q[l16][48U + 2U * i + hh] = static_cast<_Float16>(val);
            }
        }
    }
    __syncthreads();

    if (w == 0U) {
        const half16 a = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][16U]);
        const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][48U]);
        float8 acc = {};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const float prev = static_cast<float>(s.u.p1.q[l16][112U + 2U * i + hh]);
            s.u.p1.q[l16][112U + 2U * i + hh] = static_cast<_Float16>(prev + acc[i]);
        }
    }
    __syncthreads();

    if (w == 0U) {
        const half16 a = *reinterpret_cast<const half16 *>(&s.t[32U + l16][32U]);
        const half16 b = *reinterpret_cast<const half16 *>(&s.u.p1.q[l16][112U]);
        float8 acc = {};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            s.t[32U + 2U * i + hh][l16] = static_cast<_Float16>(-acc[i]);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_transpose_kv(wy_prep_lds &s, const float *__restrict__ mixed,
                                                uint32_t heads, unsigned h, uint32_t t0,
                                                uint32_t tn, uint32_t m_eff, float g_end,
                                                size_t chunk_id, const wy_bufs &bufs, unsigned w,
                                                unsigned lane)
{
    const size_t head_dim = static_cast<size_t>(heads) * wy_dim;
    const size_t values_off = head_dim * (1U + wy_steps);
    const size_t mixed_token = values_off + static_cast<size_t>(heads) * wy_steps * wy_val;

    _Float16 k_raw[wy_m];
    const unsigned my_col = threadIdx.x;
#pragma unroll
    for (unsigned u = 0U; u < wy_m; u++) {
        k_raw[u] = s.u.p1.k[u][my_col];
    }
    __syncthreads();

#pragma unroll
    for (unsigned u = 0U; u < wy_m; u += 4U) {
        half4 kt = {};
#pragma unroll
        for (unsigned j = 0U; j < 4U; j++) {
            const unsigned uj = u + j;
            const float sc = (uj < m_eff) ? expf(g_end - s.g[uj]) : 0.0f;
            kt[j] = static_cast<_Float16>(static_cast<float>(k_raw[uj]) * sc);
        }
        *reinterpret_cast<half4 *>(&s.u.p2.k_t[my_col][u]) = kt;
    }
    __syncthreads();

    _Float16 *kt_dst = bufs.k_tilde_t + chunk_id * wy_dim * wy_m;
    for (unsigned idx = threadIdx.x; idx < wy_dim * (wy_m / 4U); idx += wy_threads) {
        const unsigned col = idx / (wy_m / 4U);
        const unsigned u4 = (idx % (wy_m / 4U)) * 4U;
        *reinterpret_cast<half4 *>(kt_dst + static_cast<size_t>(col) * wy_m + u4) =
            *reinterpret_cast<const half4 *>(&s.u.p2.k_t[col][u4]);
    }
    __syncthreads();

#pragma unroll
    for (unsigned u = 0U; u < wy_m; u += 4U) {
        half4 kw = {};
#pragma unroll
        for (unsigned j = 0U; j < 4U; j++) {
            const unsigned uj = u + j;
            const float sc = (uj < m_eff) ? (s.b[uj] * expf(s.g[uj])) : 0.0f;
            kw[j] = static_cast<_Float16>(static_cast<float>(k_raw[uj]) * sc);
        }
        *reinterpret_cast<half4 *>(&s.u.p2.k_t[my_col][u]) = kw;
    }

    for (unsigned u = w; u < wy_m; u += 4U) {
        const unsigned tok = u / wy_steps;
        const unsigned st = u % wy_steps;
        if (tok < tn) {
            const float *mt = mixed + static_cast<size_t>(t0 + tok) * mixed_token;
            const float *vp = mt + values_off + (static_cast<size_t>(st) * heads + h) * wy_val;
            const float bv = s.b[u];
            const float2 v2 =
                *reinterpret_cast<const float2 *>(vp + static_cast<size_t>(lane) * 2U);
            s.u.p2.v_t[static_cast<size_t>(lane) * 2U][u] = static_cast<_Float16>(v2.x * bv);
            s.u.p2.v_t[static_cast<size_t>(lane) * 2U + 1U][u] = static_cast<_Float16>(v2.y * bv);
        } else {
            s.u.p2.v_t[static_cast<size_t>(lane) * 2U][u] = static_cast<_Float16>(0.0f);
            s.u.p2.v_t[static_cast<size_t>(lane) * 2U + 1U][u] = static_cast<_Float16>(0.0f);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_write_wu(const wy_prep_lds &s, size_t chunk_id,
                                            const wy_bufs &bufs, unsigned w, unsigned hh,
                                            unsigned l16)
{
    _Float16 *w_dst = bufs.w + chunk_id * wy_m * wy_dim;
    for (unsigned ti = w; ti < 24U; ti += 4U) {
        const unsigned bm = ti / 8U;
        const unsigned bn = ti % 8U;
        float8 acc = {};
        for (unsigned k0 = 0U; k0 <= bm * 16U; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.t[bm * 16U + l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.u.p2.k_t[bn * 16U + l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const size_t row = static_cast<size_t>(bm) * 16U + static_cast<size_t>(i) * 2U + hh;
            w_dst[row * wy_dim + static_cast<size_t>(bn) * 16U + l16] =
                static_cast<_Float16>(acc[i]);
        }
    }

    _Float16 *u_dst = bufs.u + chunk_id * wy_m * wy_val;
    for (unsigned ti = w; ti < 12U; ti += 4U) {
        const unsigned bm = ti / 4U;
        const unsigned bn = ti % 4U;
        float8 acc = {};
        for (unsigned k0 = 0U; k0 <= bm * 16U; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.t[bm * 16U + l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.u.p2.v_t[bn * 16U + l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const size_t row = static_cast<size_t>(bm) * 16U + static_cast<size_t>(i) * 2U + hh;
            u_dst[row * wy_val + static_cast<size_t>(bn) * 16U + l16] =
                static_cast<_Float16>(acc[i]);
        }
    }
}

__global__ __launch_bounds__(wy_threads) void delta_wy_prep_kernel(
    const float *__restrict__ mixed, const float *__restrict__ alpha,
    const float *__restrict__ beta, size_t gate_token, const float *__restrict__ dt_bias,
    const float *__restrict__ a_param, uint32_t heads, uint32_t t_base, uint32_t tokens_end,
    wy_bufs bufs)
{
    __shared__ wy_prep_lds s;
    const unsigned h = blockIdx.x;
    const unsigned c = blockIdx.y;
    const unsigned w = threadIdx.x / wy_wave;
    const unsigned lane = threadIdx.x % wy_wave;
    const unsigned hh = lane / 16U;
    const unsigned l16 = lane & 15U;

    const uint32_t t0 = t_base + c * wy_ct;
    const uint32_t tn = (t0 + wy_ct <= tokens_end) ? wy_ct : (tokens_end - t0);
    const uint32_t m_eff = tn * wy_steps;
    const size_t chunk_id = static_cast<size_t>(c) * heads + h;

    wy_load_qk_and_gates(s, mixed, alpha, beta, gate_token, heads, h, t0, tn, dt_bias[h],
                         a_param[h], w, lane);
    const float g_end = s.g[m_eff - 1U];
    if (threadIdx.x == 0U) {
        bufs.decay[chunk_id] = expf(g_end);
    }
    wy_compute_la_and_qsc(s, tn, m_eff, chunk_id, bufs, w, lane, hh, l16);
    wy_invert_diag(s, w, lane, l16);
    wy_stage_inv_blocks(s, w, lane, l16);
    wy_invert_offdiag(s, w, hh, l16);
    wy_transpose_kv(s, mixed, heads, h, t0, tn, m_eff, g_end, chunk_id, bufs, w, lane);
    wy_write_wu(s, chunk_id, bufs, w, hh, l16);
}

__device__ __forceinline__ float8 wy_scan_compute_d(unsigned v_base, size_t chunk_id,
                                                    const wy_bufs &bufs, _Float16 (&s_t)[32][wy_kp],
                                                    _Float16 (&d_t)[32][wy_mp],
                                                    const float8 (&s_reg)[2][2], unsigned w,
                                                    unsigned hh, unsigned l16)
{
#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                s_t[vn * 16U + l16][w * 32U + km * 16U + 2U * i + hh] =
                    static_cast<_Float16>(s_reg[km][vn][i]);
            }
        }
    }
    __syncthreads();

    const _Float16 *w_src = bufs.w + chunk_id * wy_m * wy_dim;
    const _Float16 *u_src = bufs.u + chunk_id * wy_m * wy_val;
    const _Float16 *q_src = bufs.q_sc + chunk_id * wy_ct * wy_dim;

    float8 q_acc = {};
    if (w < 2U) {
        const unsigned bn = w;
#pragma unroll 4
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a =
                *reinterpret_cast<const half16 *>(&q_src[static_cast<size_t>(l16) * wy_dim + k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s_t[bn * 16U + l16][k0]);
            q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, q_acc);
        }
    }

    for (unsigned ti = w; ti < 6U; ti += 4U) {
        const unsigned bm = ti / 2U;
        const unsigned bn = ti % 2U;
        float8 acc = {};
#pragma unroll 4
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(
                &w_src[(static_cast<size_t>(bm) * 16U + l16) * wy_dim + k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s_t[bn * 16U + l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = bm * 16U + 2U * i + hh;
            const unsigned col = bn * 16U + l16;
            const float uv =
                static_cast<float>(u_src[static_cast<size_t>(row) * wy_val + v_base + col]);
            d_t[col][row] = static_cast<_Float16>(uv - acc[i]);
        }
    }
    __syncthreads();
    return q_acc;
}

__device__ __forceinline__ void wy_scan_update_os(uint32_t heads, unsigned h, unsigned v_base,
                                                  uint32_t t0, uint32_t tn, size_t chunk_id,
                                                  float unit, const wy_bufs &bufs,
                                                  const _Float16 (&d_t)[32][wy_mp], float8 q_acc,
                                                  float8 (&s_reg)[2][2], float *__restrict__ out,
                                                  unsigned w, unsigned hh, unsigned l16)
{
    const size_t out_token = static_cast<size_t>(heads) * wy_val;
    const _Float16 *a_src = bufs.a_mat + chunk_id * wy_ct * wy_m;

    if (w < 2U) {
        const unsigned bn = w;
#pragma unroll
        for (unsigned m0 = 0U; m0 < wy_m; m0 += 16U) {
            const half16 a =
                *reinterpret_cast<const half16 *>(&a_src[static_cast<size_t>(l16) * wy_m + m0]);
            const half16 b = *reinterpret_cast<const half16 *>(&d_t[bn * 16U + l16][m0]);
            q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, q_acc);
        }
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            if (row < tn) {
                const unsigned col = v_base + bn * 16U + l16;
                out[static_cast<size_t>(t0 + row) * out_token + static_cast<size_t>(h) * wy_val +
                    col] = q_acc[i] * unit;
            }
        }
    }

    const _Float16 *kt_src = bufs.k_tilde_t + chunk_id * wy_dim * wy_m;
    const float dec = bufs.decay[chunk_id];
#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                s_reg[km][vn][i] *= dec;
            }
        }
    }
#pragma unroll
    for (unsigned m0 = 0U; m0 < wy_m; m0 += 16U) {
        const half16 b0 = *reinterpret_cast<const half16 *>(&d_t[l16][m0]);
        const half16 b1 = *reinterpret_cast<const half16 *>(&d_t[16U + l16][m0]);
#pragma unroll
        for (unsigned km = 0U; km < 2U; km++) {
            const unsigned k_col = w * 32U + km * 16U + l16;
            const half16 a =
                *reinterpret_cast<const half16 *>(&kt_src[static_cast<size_t>(k_col) * wy_m + m0]);
            s_reg[km][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s_reg[km][0]);
            s_reg[km][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, s_reg[km][1]);
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(wy_threads) void delta_wy_scan_kernel(
    uint32_t heads, uint32_t n_chunks, uint32_t t_base, uint32_t tokens_end, wy_bufs bufs,
    const float *__restrict__ state_in, float *__restrict__ state_out, float *__restrict__ out)
{
    __shared__ _Float16 s_t[32][wy_kp];
    __shared__ _Float16 d_t[32][wy_mp];

    const unsigned h = blockIdx.x;
    const unsigned v_base = blockIdx.y * 32U;
    const unsigned w = threadIdx.x / wy_wave;
    const unsigned lane = threadIdx.x % wy_wave;
    const unsigned hh = lane / 16U;
    const unsigned l16 = lane & 15U;

    const size_t state_h = static_cast<size_t>(h) * wy_dim * wy_val;
    float8 s_reg[2][2];
#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                const unsigned row = w * 32U + km * 16U + 2U * i + hh;
                const unsigned col = v_base + vn * 16U + l16;
                s_reg[km][vn][i] = state_in[state_h + static_cast<size_t>(row) * wy_val + col];
            }
        }
    }

    const float unit = 1.0f / sqrtf(static_cast<float>(wy_dim));
    for (uint32_t c = 0U; c < n_chunks; c++) {
        const size_t chunk_id = static_cast<size_t>(c) * heads + h;
        const uint32_t t0 = t_base + c * wy_ct;
        const uint32_t tn = (t0 + wy_ct <= tokens_end) ? wy_ct : (tokens_end - t0);
        const float8 q_acc = wy_scan_compute_d(v_base, chunk_id, bufs, s_t, d_t, s_reg, w, hh, l16);
        wy_scan_update_os(heads, h, v_base, t0, tn, chunk_id, unit, bufs, d_t, q_acc, s_reg, out, w,
                          hh, l16);
    }

#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                const unsigned row = w * 32U + km * 16U + 2U * i + hh;
                const unsigned col = v_base + vn * 16U + l16;
                state_out[state_h + static_cast<size_t>(row) * wy_val + col] = s_reg[km][vn][i];
            }
        }
    }
}

} // namespace

extern "C" size_t rf_nemochonk_delta_wy_scratch_bytes(uint32_t heads)
{
    return wy_layout(heads, nullptr, nullptr);
}

extern "C" hipError_t rf_nemochonk_delta_prefill_wy(const float *mixed, const float *alpha,
                                                    const float *beta, size_t gate_token,
                                                    const float *dt_bias, const float *a,
                                                    uint32_t heads, uint32_t tokens, rf_ring state,
                                                    void *scratch, float *out, hipStream_t stream)
{
    if (heads == 0U || tokens == 0U) {
        return hipSuccess;
    }
    if (mixed == nullptr || alpha == nullptr || beta == nullptr || dt_bias == nullptr ||
        a == nullptr || state.base == nullptr || scratch == nullptr || out == nullptr ||
        !aligned16(mixed) || !aligned16(scratch)) {
        return hipErrorInvalidValue;
    }
    wy_bufs bufs = {};
    (void)wy_layout(heads, scratch, &bufs);

    const uint32_t slots = state.slots > 0U ? state.slots : 1U;
    const float *state_start =
        state.base + (static_cast<size_t>(state.from) % slots) * state.stride;
    float *state_end =
        state.base + ((static_cast<size_t>(state.from) + tokens) % slots) * state.stride;

    const uint32_t tile_tokens = wy_tile_chunks * wy_ct;
    for (uint32_t t0 = 0U; t0 < tokens; t0 += tile_tokens) {
        const uint32_t tn = (tokens - t0) < tile_tokens ? (tokens - t0) : tile_tokens;
        const uint32_t nc = (tn + wy_ct - 1U) / wy_ct;
        delta_wy_prep_kernel<<<dim3(heads, nc), wy_threads, 0, stream>>>(
            mixed, alpha, beta, gate_token, dt_bias, a, heads, t0, t0 + tn, bufs);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
        const float *s_in = (t0 == 0U) ? state_start : state_end;
        delta_wy_scan_kernel<<<dim3(heads, 2U), wy_threads, 0, stream>>>(
            heads, nc, t0, t0 + tn, bufs, s_in, state_end, out);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
    }
    return hipSuccess;
}

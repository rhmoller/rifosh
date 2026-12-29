// Chunkwise parallel WY-WMMA prefill for Qwen4's Gated DeltaNet
// (rf_qwen4_delta_prefill_wy in rf_qwen4_ops.h).
//
// Splits tokens into chunks of CT = 16 tokens and processes tiles of up to TILE_CHUNKS = 16
// chunks (256 tokens, ~8.25 MiB scratch for 32 heads, fitting inside Strix Halo's 32 MiB MALL):
//   Stage 1 (qwen4_wy_prep_kernel, grid = (v_heads, n_chunks)):
//     Computes strictly lower-triangular L (16x16), causal intra-chunk A (16x16), triangular
//     inverse T = (I + L)^{-1}, W = T (B exp(G) K), U = T (B V), transposed K_tilde_t, decayed
//     Q_sc, and chunk decay exp(g_end).
//   Stage 2 (qwen4_wy_scan_kernel, grid = (v_heads, 4)):
//     Keeps each head's 128 x 32 state tile in F32 registers across chunks, updating via F16 WMMA:
//       D = U - W S,  O = (Q_sc S + A D) / sqrt(128),  S = decay * S + K_tilde_t @ D.

#include "qwen4_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using half16 = _Float16 __attribute__((ext_vector_type(16)));
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using float8 = float __attribute__((ext_vector_type(8)));

constexpr unsigned wy_dim = 128;
constexpr unsigned wy_ct = 16;
constexpr unsigned wy_tile_chunks = 16; // 256 tokens/tile (~8.25 MiB for 32 heads)
constexpr unsigned wy_threads = 128;    // 4 waves
constexpr unsigned wy_kp = wy_dim + 8;  // padded stride to avoid LDS bank conflicts
constexpr unsigned wy_mp = wy_ct + 8;

static_assert(wy_dim == 128U && wy_ct == 16U && wave == 32U);

struct wy_bufs {
    _Float16 *w;         // [tile_chunks * v_heads][CT][D]
    _Float16 *u;         // [tile_chunks * v_heads][CT][D]
    _Float16 *k_tilde_t; // [tile_chunks * v_heads][D][CT]
    _Float16 *q_sc;      // [tile_chunks * v_heads][CT][D]
    _Float16 *a_mat;     // [tile_chunks * v_heads][CT][CT]
    float *decay;        // [tile_chunks * v_heads]
};

constexpr size_t wy_align256(size_t n)
{
    return (n + 255U) & ~size_t{255U};
}

size_t wy_layout(uint32_t v_heads, void *scratch, wy_bufs *out)
{
    const size_t max_c = static_cast<size_t>(wy_tile_chunks) * v_heads;
    size_t off = 0U;
    auto *base = static_cast<uint8_t *>(scratch);
    const auto take = [&](size_t bytes) -> void * {
        off = wy_align256(off);
        void *p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    wy_bufs b = {};
    b.w = static_cast<_Float16 *>(take(max_c * wy_ct * wy_dim * sizeof(_Float16)));
    b.u = static_cast<_Float16 *>(take(max_c * wy_ct * wy_dim * sizeof(_Float16)));
    b.k_tilde_t = static_cast<_Float16 *>(take(max_c * wy_dim * wy_ct * sizeof(_Float16)));
    b.q_sc = static_cast<_Float16 *>(take(max_c * wy_ct * wy_dim * sizeof(_Float16)));
    b.a_mat = static_cast<_Float16 *>(take(max_c * wy_ct * wy_ct * sizeof(_Float16)));
    b.decay = static_cast<float *>(take(max_c * sizeof(float)));
    if (out != nullptr) {
        *out = b;
    }
    return wy_align256(off);
}

struct wy_prep_lds {
    _Float16 k[wy_ct][wy_kp];   //  4,352 B
    _Float16 q[wy_ct][wy_kp];   //  4,352 B
    _Float16 kt[wy_dim][wy_mp]; // 6,144 B
    _Float16 vt[wy_dim][wy_mp]; // 6,144 B
    float l[wy_ct][wy_ct];      // 1,024 B
    _Float16 t[wy_ct][wy_mp];   //   768 B
    float g[wy_ct];             //    64 B
    float b[wy_ct];             //    64 B
};
static_assert(sizeof(wy_prep_lds) <= 32768U);

__device__ __forceinline__ void wy_load_chunk(wy_prep_lds &s, const rf_qwen4_delta_args &a,
                                              unsigned h, unsigned kh, uint32_t t0, uint32_t tn,
                                              unsigned w, unsigned lane)
{
    const size_t col = static_cast<size_t>(lane) * 4U;
    for (unsigned tok = w; tok < wy_ct; tok += 4U) {
        if (tok < tn) {
            const size_t t_idx = static_cast<size_t>(t0) + tok;
            const float *qp = a.q + t_idx * a.qk_token + static_cast<size_t>(kh) * wy_dim + col;
            const float *kp = a.k + t_idx * a.qk_token + static_cast<size_t>(kh) * wy_dim + col;
            const float4 qv = *reinterpret_cast<const float4 *>(qp);
            const float4 kv = *reinterpret_cast<const float4 *>(kp);
            *reinterpret_cast<half4 *>(&s.q[tok][col]) =
                half4{static_cast<_Float16>(qv.x), static_cast<_Float16>(qv.y),
                      static_cast<_Float16>(qv.z), static_cast<_Float16>(qv.w)};
            *reinterpret_cast<half4 *>(&s.k[tok][col]) =
                half4{static_cast<_Float16>(kv.x), static_cast<_Float16>(kv.y),
                      static_cast<_Float16>(kv.z), static_cast<_Float16>(kv.w)};
            if (lane == 0U) {
                s.g[tok] = a.g[t_idx * a.v_heads + h];
                s.b[tok] = a.beta[t_idx * a.v_heads + h];
            }
        } else {
            *reinterpret_cast<half4 *>(&s.q[tok][col]) = half4{};
            *reinterpret_cast<half4 *>(&s.k[tok][col]) = half4{};
            if (lane == 0U) {
                s.g[tok] = 0.0f;
                s.b[tok] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0U) {
        float acc = 0.0f;
        for (unsigned u = 0U; u < wy_ct; u++) {
            acc += s.g[u];
            s.g[u] = acc;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_compute_la_qsc(wy_prep_lds &s, uint32_t tn, size_t chunk_id,
                                                  const wy_bufs &bufs, unsigned w, unsigned lane,
                                                  unsigned hh, unsigned l16)
{
    if (w == 0U) {
        float8 acc = {};
#pragma nounroll
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.k[l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.k[l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        const float gj = s.g[l16];
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            s.l[row][l16] =
                (row > l16 && row < tn) ? (acc[i] * s.b[row] * expf(s.g[row] - gj)) : 0.0f;
        }
    } else if (w == 1U) {
        float8 acc = {};
#pragma nounroll
        for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
            const half16 a = *reinterpret_cast<const half16 *>(&s.q[l16][k0]);
            const half16 b = *reinterpret_cast<const half16 *>(&s.k[l16][k0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        const float gj = s.g[l16];
        _Float16 *a_dst = bufs.a_mat + chunk_id * wy_ct * wy_ct;
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            a_dst[static_cast<size_t>(row) * wy_ct + l16] = static_cast<_Float16>(
                (row < tn && l16 <= row) ? (acc[i] * expf(s.g[row] - gj)) : 0.0f);
        }
    } else {
        _Float16 *q_dst = bufs.q_sc + chunk_id * wy_ct * wy_dim;
        const size_t l4 = static_cast<size_t>(lane) * 4U;
        for (unsigned tok = w - 2U; tok < wy_ct; tok += 2U) {
            const float dec = tok < tn ? expf(s.g[tok]) : 0.0f;
            const half4 qv = *reinterpret_cast<const half4 *>(&s.q[tok][l4]);
            *reinterpret_cast<half4 *>(q_dst + static_cast<size_t>(tok) * wy_dim + l4) =
                half4{static_cast<_Float16>(static_cast<float>(qv[0]) * dec),
                      static_cast<_Float16>(static_cast<float>(qv[1]) * dec),
                      static_cast<_Float16>(static_cast<float>(qv[2]) * dec),
                      static_cast<_Float16>(static_cast<float>(qv[3]) * dec)};
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void wy_invert_t(wy_prep_lds &s, unsigned w, unsigned lane, unsigned l16)
{
    if (w == 0U && lane < 16U) {
        const unsigned j = l16;
        float t_col[wy_ct];
#pragma unroll
        for (unsigned r = 0U; r < wy_ct; r++) {
            t_col[r] = (r == j) ? 1.0f : 0.0f;
        }
        for (unsigned r = 1U; r < wy_ct; r++) {
            if (j < r) {
                float sum = s.l[r][j];
                for (unsigned m = j + 1U; m < r; m++) {
                    sum = fmaf(s.l[r][m], t_col[m], sum);
                }
                t_col[r] = -sum;
            }
        }
#pragma unroll
        for (unsigned r = 0U; r < wy_ct; r++) {
            s.t[r][j] = static_cast<_Float16>(t_col[r]);
        }
    }
}

__device__ __forceinline__ void wy_stage_kv_and_write(wy_prep_lds &s, const rf_qwen4_delta_args &a,
                                                      unsigned h, uint32_t t0, uint32_t tn,
                                                      float g_end, size_t chunk_id,
                                                      const wy_bufs &bufs, unsigned w,
                                                      unsigned lane, unsigned hh, unsigned l16)
{
    const unsigned my_col = threadIdx.x;
    _Float16 *kt_dst = bufs.k_tilde_t + chunk_id * wy_dim * wy_ct;
#pragma unroll
    for (unsigned u = 0U; u < wy_ct; u += 4U) {
        half4 kt_out = {};
        half4 kw_out = {};
#pragma unroll
        for (unsigned j = 0U; j < 4U; j++) {
            const unsigned uj = u + j;
            const float kv = static_cast<float>(s.k[uj][my_col]);
            const float sc_tilde = uj < tn ? expf(g_end - s.g[uj]) : 0.0f;
            const float sc_w = uj < tn ? (s.b[uj] * expf(s.g[uj])) : 0.0f;
            kt_out[j] = static_cast<_Float16>(kv * sc_tilde);
            kw_out[j] = static_cast<_Float16>(kv * sc_w);
        }
        *reinterpret_cast<half4 *>(kt_dst + static_cast<size_t>(my_col) * wy_ct + u) = kt_out;
        *reinterpret_cast<half4 *>(&s.kt[my_col][u]) = kw_out;
    }

    const size_t l4 = static_cast<size_t>(lane) * 4U;
    for (unsigned tok = w; tok < wy_ct; tok += 4U) {
        if (tok < tn) {
            const size_t t_idx = static_cast<size_t>(t0) + tok;
            const float *vp = a.v + t_idx * a.v_token + static_cast<size_t>(h) * wy_dim + l4;
            const float4 vv = *reinterpret_cast<const float4 *>(vp);
            const float bv = s.b[tok];
            s.vt[l4 + 0U][tok] = static_cast<_Float16>(vv.x * bv);
            s.vt[l4 + 1U][tok] = static_cast<_Float16>(vv.y * bv);
            s.vt[l4 + 2U][tok] = static_cast<_Float16>(vv.z * bv);
            s.vt[l4 + 3U][tok] = static_cast<_Float16>(vv.w * bv);
        } else {
            s.vt[l4 + 0U][tok] = static_cast<_Float16>(0.0f);
            s.vt[l4 + 1U][tok] = static_cast<_Float16>(0.0f);
            s.vt[l4 + 2U][tok] = static_cast<_Float16>(0.0f);
            s.vt[l4 + 3U][tok] = static_cast<_Float16>(0.0f);
        }
    }
    __syncthreads();

    const half16 t_row = *reinterpret_cast<const half16 *>(&s.t[l16][0]);
    _Float16 *w_dst = bufs.w + chunk_id * wy_ct * wy_dim;
    _Float16 *u_dst = bufs.u + chunk_id * wy_ct * wy_dim;
    for (unsigned bn = w; bn < 8U; bn += 4U) {
        const half16 bk = *reinterpret_cast<const half16 *>(&s.kt[bn * 16U + l16][0]);
        const half16 bv = *reinterpret_cast<const half16 *>(&s.vt[bn * 16U + l16][0]);
        float8 acc_w = {};
        float8 acc_u = {};
        acc_w = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t_row, bk, acc_w);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t_row, bv, acc_u);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const size_t row = static_cast<size_t>(i) * 2U + hh;
            const size_t col = static_cast<size_t>(bn) * 16U + l16;
            w_dst[row * wy_dim + col] = static_cast<_Float16>(acc_w[i]);
            u_dst[row * wy_dim + col] = static_cast<_Float16>(acc_u[i]);
        }
    }
}

__global__ __launch_bounds__(wy_threads) void qwen4_wy_prep_kernel(rf_qwen4_delta_args a,
                                                                   uint32_t t_base,
                                                                   uint32_t tokens_end,
                                                                   wy_bufs bufs)
{
    __shared__ wy_prep_lds s;
    const unsigned h = blockIdx.x;
    const unsigned c = blockIdx.y;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned hh = lane / 16U;
    const unsigned l16 = lane & 15U;
    const unsigned kh = a.k_head_grouped ? (h / (a.v_heads / a.k_heads)) : (h % a.k_heads);

    const uint32_t t0 = t_base + c * wy_ct;
    const uint32_t tn = (t0 + wy_ct <= tokens_end) ? wy_ct : (tokens_end - t0);
    const size_t chunk_id = static_cast<size_t>(c) * a.v_heads + h;

    wy_load_chunk(s, a, h, kh, t0, tn, w, lane);
    const float g_end = s.g[tn - 1U];
    if (threadIdx.x == 0U) {
        bufs.decay[chunk_id] = expf(g_end);
    }
    wy_compute_la_qsc(s, tn, chunk_id, bufs, w, lane, hh, l16);
    wy_invert_t(s, w, lane, l16);
    wy_stage_kv_and_write(s, a, h, t0, tn, g_end, chunk_id, bufs, w, lane, hh, l16);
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

    const _Float16 *w_src = bufs.w + chunk_id * wy_ct * wy_dim;
    const _Float16 *u_src = bufs.u + chunk_id * wy_ct * wy_dim;
    const _Float16 *q_src = bufs.q_sc + chunk_id * wy_ct * wy_dim;

    float8 q_acc = {};
    const unsigned bn = w & 1U;
    const _Float16 *lhs = (w < 2U) ? q_src : w_src;
    float8 acc = {};
#pragma unroll 4
    for (unsigned k0 = 0U; k0 < wy_dim; k0 += 16U) {
        const half16 a =
            *reinterpret_cast<const half16 *>(&lhs[static_cast<size_t>(l16) * wy_dim + k0]);
        const half16 b = *reinterpret_cast<const half16 *>(&s_t[bn * 16U + l16][k0]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    if (w < 2U) {
        q_acc = acc;
    } else {
        const unsigned col = bn * 16U + l16;
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            const float uv =
                static_cast<float>(u_src[static_cast<size_t>(row) * wy_dim + v_base + col]);
            d_t[col][row] = static_cast<_Float16>(uv - acc[i]);
        }
    }
    __syncthreads();
    return q_acc;
}

__device__ __forceinline__ void wy_scan_update_os(uint32_t v_heads, unsigned h, unsigned v_base,
                                                  uint32_t t0, uint32_t tn, size_t chunk_id,
                                                  float unit, const wy_bufs &bufs,
                                                  const _Float16 (&d_t)[32][wy_mp], float8 q_acc,
                                                  float8 (&s_reg)[2][2], float *__restrict__ out,
                                                  unsigned w, unsigned hh, unsigned l16)
{
    const size_t out_token = static_cast<size_t>(v_heads) * wy_dim;
    const _Float16 *a_src = bufs.a_mat + chunk_id * wy_ct * wy_ct;

    if (w < 2U) {
        const unsigned bn = w;
        const half16 a =
            *reinterpret_cast<const half16 *>(&a_src[static_cast<size_t>(l16) * wy_ct]);
        const half16 b = *reinterpret_cast<const half16 *>(&d_t[bn * 16U + l16][0]);
        q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, q_acc);
#pragma unroll
        for (unsigned i = 0U; i < 8U; i++) {
            const unsigned row = 2U * i + hh;
            if (row < tn) {
                const unsigned col = v_base + bn * 16U + l16;
                out[static_cast<size_t>(t0 + row) * out_token + static_cast<size_t>(h) * wy_dim +
                    col] = q_acc[i] * unit;
            }
        }
    }

    const _Float16 *kt_src = bufs.k_tilde_t + chunk_id * wy_dim * wy_ct;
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
    const half16 b0 = *reinterpret_cast<const half16 *>(&d_t[l16][0]);
    const half16 b1 = *reinterpret_cast<const half16 *>(&d_t[16U + l16][0]);
#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
        const unsigned k_col = w * 32U + km * 16U + l16;
        const half16 a =
            *reinterpret_cast<const half16 *>(&kt_src[static_cast<size_t>(k_col) * wy_ct]);
        s_reg[km][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, s_reg[km][0]);
        s_reg[km][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, s_reg[km][1]);
    }
    __syncthreads();
}

__global__ __launch_bounds__(wy_threads) void qwen4_wy_scan_kernel(
    uint32_t v_heads, uint32_t n_chunks, uint32_t t_base, uint32_t tokens_end, wy_bufs bufs,
    const float *__restrict__ state_in, float *__restrict__ state_out, float *__restrict__ out)
{
    __shared__ _Float16 s_t[32][wy_kp];
    __shared__ _Float16 d_t[32][wy_mp];

    const unsigned h = blockIdx.x;
    const unsigned v_base = blockIdx.y * 32U;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned hh = lane / 16U;
    const unsigned l16 = lane & 15U;

    const size_t state_h = static_cast<size_t>(h) * wy_dim * wy_dim;
    float8 s_reg[2][2];
#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                const unsigned row = w * 32U + km * 16U + 2U * i + hh;
                const unsigned col = v_base + vn * 16U + l16;
                s_reg[km][vn][i] = state_in[state_h + static_cast<size_t>(row) * wy_dim + col];
            }
        }
    }

    const float unit = 1.0f / sqrtf(static_cast<float>(wy_dim));
    for (uint32_t c = 0U; c < n_chunks; c++) {
        const size_t chunk_id = static_cast<size_t>(c) * v_heads + h;
        const uint32_t t0 = t_base + c * wy_ct;
        const uint32_t tn = (t0 + wy_ct <= tokens_end) ? wy_ct : (tokens_end - t0);
        const float8 q_acc = wy_scan_compute_d(v_base, chunk_id, bufs, s_t, d_t, s_reg, w, hh, l16);
        wy_scan_update_os(v_heads, h, v_base, t0, tn, chunk_id, unit, bufs, d_t, q_acc, s_reg, out,
                          w, hh, l16);
    }

#pragma unroll
    for (unsigned km = 0U; km < 2U; km++) {
#pragma unroll
        for (unsigned vn = 0U; vn < 2U; vn++) {
#pragma unroll
            for (unsigned i = 0U; i < 8U; i++) {
                const unsigned row = w * 32U + km * 16U + 2U * i + hh;
                const unsigned col = v_base + vn * 16U + l16;
                state_out[state_h + static_cast<size_t>(row) * wy_dim + col] = s_reg[km][vn][i];
            }
        }
    }
}

} // namespace

extern "C" size_t rf_qwen4_delta_wy_scratch_bytes(uint32_t v_heads)
{
    return wy_layout(v_heads, nullptr, nullptr);
}

extern "C" hipError_t rf_qwen4_delta_prefill_wy(const struct rf_qwen4_delta_args *args,
                                                void *scratch, hipStream_t stream)
{
    if (args == nullptr || args->k_heads == 0U ||
        (args->k_head_grouped && args->v_heads % args->k_heads != 0U)) {
        return hipErrorInvalidValue;
    }
    if (args->v_heads == 0U || args->tokens == 0U) {
        return hipSuccess;
    }
    if (args->q == nullptr || args->k == nullptr || args->v == nullptr || args->g == nullptr ||
        args->beta == nullptr || args->state.base == nullptr || args->out == nullptr ||
        scratch == nullptr || !aligned16(args->q) || !aligned16(args->k) || !aligned16(args->v) ||
        !aligned16(scratch) || args->qk_token % 4U != 0U || args->v_token % 4U != 0U) {
        return hipErrorInvalidValue;
    }
    wy_bufs bufs = {};
    (void)wy_layout(args->v_heads, scratch, &bufs);

    const uint32_t slots = args->state.slots > 0U ? args->state.slots : 1U;
    const float *state_start =
        args->state.base + (static_cast<size_t>(args->state.from) % slots) * args->state.stride;
    float *state_end =
        args->state.base +
        ((static_cast<size_t>(args->state.from) + args->tokens) % slots) * args->state.stride;

    const uint32_t tile_tokens = wy_tile_chunks * wy_ct;
    for (uint32_t t0 = 0U; t0 < args->tokens; t0 += tile_tokens) {
        const uint32_t tn = (args->tokens - t0) < tile_tokens ? (args->tokens - t0) : tile_tokens;
        const uint32_t nc = (tn + wy_ct - 1U) / wy_ct;
        qwen4_wy_prep_kernel<<<dim3(args->v_heads, nc), wy_threads, 0, stream>>>(*args, t0, t0 + tn,
                                                                                 bufs);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
        const float *s_in = (t0 == 0U) ? state_start : state_end;
        qwen4_wy_scan_kernel<<<dim3(args->v_heads, 4U), wy_threads, 0, stream>>>(
            args->v_heads, nc, t0, t0 + tn, bufs, s_in, state_end, args->out);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return err;
        }
    }
    return hipSuccess;
}

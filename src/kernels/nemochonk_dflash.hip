// NemoChonk DFlash2 drafter kernels (rf_nemochonk_ops.h):
//  1. rf_nemochonk_dflash_qk_rope_kv: per-head RMSNorm + optional NeoX split-half RoPE (skipped
//     when rope_theta <= 0 for NoPE layer 4) + SWA f16 KV ring write (24Q / 8KV, d = 128).
//  2. rf_nemochonk_dflash_attention: non-causal block-diffusion 3:1 GQA attention over f16
//     context SWA ring + f32 draft block (WMMA Split-K or exact scalar f32 fallback).

#include "prim/math.h"
#include "prim/norm.h"
#include "prim/reduce.h"
#include "prim/wmma_blocks.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned df_heads = RF_NEMOCHONK_DF_HEADS;       // 24
constexpr unsigned df_kv_heads = RF_NEMOCHONK_DF_KV_HEADS; // 8
constexpr unsigned df_group = df_heads / df_kv_heads;      // 3
constexpr unsigned df_dim = RF_NEMOCHONK_DF_HEAD_DIM;      // 128
constexpr unsigned df_dim_tiles = df_dim / 16U;            // 8
constexpr unsigned df_kv_tile = 16U;
constexpr unsigned df_k_stride = df_dim + 8U;     // 136 halves (LDS bank padding)
constexpr unsigned df_v_stride = df_kv_tile + 8U; // 24 halves (LDS bank padding)
constexpr unsigned df_threads = 4U * wave;        // 128 (3 active WMMA waves + 1 loader helper)
constexpr float k_log2e = 1.4426950408889634f;

__device__ inline half16 b_vec128(const _Float16 *x)
{
    const half8 lo = *reinterpret_cast<const half8 *>(x);
    const half8 hi = *reinterpret_cast<const half8 *>(x + 8U);
    return half16{lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7],
                  hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]};
}

__device__ inline float fast_expf(float x)
{
    return exp2f(x * k_log2e);
}

__device__ inline half16 scores_to_p_frag(const float8 &s)
{
    uint32_t packed[4];
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const half2 h = {static_cast<_Float16>(s[2U * i]), static_cast<_Float16>(s[2U * i + 1U])};
        packed[i] = __builtin_bit_cast(uint32_t, h);
    }
    constexpr unsigned same_lo = 0x76543210U;
    constexpr unsigned same_hi = 0xFEDCBA98U;
    uint32_t other[4];
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        other[i] =
            __builtin_amdgcn_permlanex16(packed[i], packed[i], same_lo, same_hi, false, false);
    }
    const bool is_hi = (threadIdx.x % wave) >= 16U;
    half16 pf = {};
#pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const uint32_t lo_w = is_hi ? other[i] : packed[i];
        const uint32_t hi_w = is_hi ? packed[i] : other[i];
        const half2 h_even = __builtin_bit_cast(half2, lo_w);
        const half2 h_odd = __builtin_bit_cast(half2, hi_w);
        pf[4U * i + 0U] = h_even.x;
        pf[4U * i + 1U] = h_odd.x;
        pf[4U * i + 2U] = h_even.y;
        pf[4U * i + 3U] = h_odd.y;
    }
    return pf;
}

__device__ inline float cross_half_max(float v)
{
    const uint32_t bits = __builtin_bit_cast(uint32_t, v);
    const uint32_t obits =
        __builtin_amdgcn_permlanex16(bits, bits, 0x76543210U, 0xFEDCBA98U, false, false);
    return fmaxf(v, __builtin_bit_cast(float, obits));
}

__device__ inline float cross_half_sum(float v)
{
    const uint32_t bits = __builtin_bit_cast(uint32_t, v);
    const uint32_t obits =
        __builtin_amdgcn_permlanex16(bits, bits, 0x76543210U, 0xFEDCBA98U, false, false);
    return v + __builtin_bit_cast(float, obits);
}

// --- 1. QK-norm + optional NeoX split-half RoPE + SWA ring KV write --------------------------

__global__ __launch_bounds__(wave) void df_qk_rope_kv_kernel(rf_nemochonk_dflash_rope_args a)
{
    const uint32_t tok = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const uint32_t pos = a.pos0 + tok;
    const bool has_q = a.q != nullptr;
    const bool is_q = has_q && blk < df_heads;
    const uint32_t h = (has_q && !is_q) ? blk - df_heads : blk;

    const float *src = is_q ? a.q + (static_cast<size_t>(tok) * df_heads + h) * df_dim
                            : a.k + (static_cast<size_t>(tok) * df_kv_heads + h) * df_dim;
    const float *nw = is_q ? a.q_norm : a.k_norm;

    const unsigned p0 = lane;
    const unsigned p1 = lane + 32U;
    const float x0 = src[p0];
    const float x1 = src[p0 + 64U];
    const float x2 = src[p1];
    const float x3 = src[p1 + 64U];

    pair_sum sq[1] = {{}};
    sq[0] = add_square(sq[0], x0);
    sq[0] = add_square(sq[0], x1);
    sq[0] = add_square(sq[0], x2);
    sq[0] = add_square(sq[0], x3);
    wave_sum_each(sq);
    const float inv = rsqrtf(divide(sq[0], static_cast<float>(df_dim)) + a.eps);

    float y0 = x0 * inv * (nw != nullptr ? nw[p0] : 1.0f);
    float y1 = x1 * inv * (nw != nullptr ? nw[p0 + 64U] : 1.0f);
    float y2 = x2 * inv * (nw != nullptr ? nw[p1] : 1.0f);
    float y3 = x3 * inv * (nw != nullptr ? nw[p1 + 64U] : 1.0f);

    if (a.rope_theta > 0.0f) {
        const float p_f = static_cast<float>(pos);
        const float inv_d = -2.0f / static_cast<float>(df_dim);
        const float f0 = powf(a.rope_theta, static_cast<float>(p0) * inv_d);
        const float f1 = powf(a.rope_theta, static_cast<float>(p1) * inv_d);
        const float ang0 = p_f * f0;
        const float ang1 = p_f * f1;
        const float c0 = cosf(ang0);
        const float s0 = sinf(ang0);
        const float c1 = cosf(ang1);
        const float s1 = sinf(ang1);
        const float r0 = y0 * c0 - y1 * s0;
        const float r1 = y0 * s0 + y1 * c0;
        const float r2 = y2 * c1 - y3 * s1;
        const float r3 = y2 * s1 + y3 * c1;
        y0 = r0;
        y1 = r1;
        y2 = r2;
        y3 = r3;
    }

    if (is_q) {
        float *dst = a.q_out + (static_cast<size_t>(tok) * df_heads + h) * df_dim;
        dst[p0] = y0;
        dst[p0 + 64U] = y1;
        dst[p1] = y2;
        dst[p1 + 64U] = y3;
        return;
    }

    const size_t kbase = (static_cast<size_t>(tok) * df_kv_heads + h) * df_dim;
    if (a.k_out != nullptr) {
        float *dst = a.k_out + kbase;
        dst[p0] = y0;
        dst[p0 + 64U] = y1;
        dst[p1] = y2;
        dst[p1 + 64U] = y3;
    }
    if (a.k_cache != nullptr && a.v_cache != nullptr && a.v != nullptr && a.ring_cap > 0U) {
        const uint32_t slot = pos % a.ring_cap;
        const size_t cbase = (static_cast<size_t>(slot) * df_kv_heads + h) * df_dim;
        auto *kd = reinterpret_cast<_Float16 *>(a.k_cache) + cbase;
        kd[p0] = static_cast<_Float16>(y0);
        kd[p0 + 64U] = static_cast<_Float16>(y1);
        kd[p1] = static_cast<_Float16>(y2);
        kd[p1 + 64U] = static_cast<_Float16>(y3);

        const float *vs = a.v + kbase;
        auto *vd = reinterpret_cast<_Float16 *>(a.v_cache) + cbase;
        vd[p0] = static_cast<_Float16>(vs[p0]);
        vd[p0 + 64U] = static_cast<_Float16>(vs[p0 + 64U]);
        vd[p1] = static_cast<_Float16>(vs[p1]);
        vd[p1 + 64U] = static_cast<_Float16>(vs[p1 + 64U]);
    }
}

// --- 2. Non-causal block-diffusion 3:1 GQA attention (WMMA Split-K + scalar f32 fallback) ----

__device__ inline void load_kv_tile(const rf_nemochonk_dflash_attn_args &a, uint32_t kv_h,
                                    uint32_t p0, uint32_t p_total,
                                    _Float16 (&ks)[df_kv_tile][df_k_stride],
                                    _Float16 (&vs)[df_dim][df_v_stride])
{
    const unsigned row = threadIdx.x / 8U;         // 0..15
    const unsigned col = (threadIdx.x % 8U) * 16U; // 0, 16, ..., 112
    const uint32_t pos = p0 + row;
    if (pos < a.ctx_len) {
        const uint32_t slot = pos % a.ring_cap;
        const size_t off = (static_cast<size_t>(slot) * df_kv_heads + kv_h) * df_dim + col;
        const auto *kp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.k_ctx) + off);
        const auto *vp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(a.v_ctx) + off);
#pragma unroll
        for (unsigned j = 0; j < 4U; j++) {
            const half4 kv = kp[j];
            const half4 vv = vp[j];
            const unsigned c = col + 4U * j;
            *reinterpret_cast<half4 *>(&ks[row][c]) = kv;
            vs[c + 0U][row] = vv.x;
            vs[c + 1U][row] = vv.y;
            vs[c + 2U][row] = vv.z;
            vs[c + 3U][row] = vv.w;
        }
    } else if (pos < p_total) {
        const uint32_t bj = pos - a.ctx_len;
        const size_t off = (static_cast<size_t>(bj) * df_kv_heads + kv_h) * df_dim + col;
        const auto *kp = reinterpret_cast<const float4 *>(a.k_blk + off);
        const auto *vp = reinterpret_cast<const float4 *>(a.v_blk + off);
#pragma unroll
        for (unsigned j = 0; j < 4U; j++) {
            const float4 kf = kp[j];
            const float4 vf = vp[j];
            const unsigned c = col + 4U * j;
            *reinterpret_cast<half4 *>(&ks[row][c]) =
                half4{static_cast<_Float16>(kf.x), static_cast<_Float16>(kf.y),
                      static_cast<_Float16>(kf.z), static_cast<_Float16>(kf.w)};
            vs[c + 0U][row] = static_cast<_Float16>(vf.x);
            vs[c + 1U][row] = static_cast<_Float16>(vf.y);
            vs[c + 2U][row] = static_cast<_Float16>(vf.z);
            vs[c + 3U][row] = static_cast<_Float16>(vf.w);
        }
    } else {
#pragma unroll
        for (unsigned j = 0; j < 4U; j++) {
            const unsigned c = col + 4U * j;
            *reinterpret_cast<half4 *>(&ks[row][c]) = half4{};
            vs[c + 0U][row] = static_cast<_Float16>(0.0f);
            vs[c + 1U][row] = static_cast<_Float16>(0.0f);
            vs[c + 2U][row] = static_cast<_Float16>(0.0f);
            vs[c + 3U][row] = static_cast<_Float16>(0.0f);
        }
    }
}

__device__ inline void wmma_tile_step(const _Float16 (&ks)[df_kv_tile][df_k_stride],
                                      const _Float16 (&vs)[df_dim][df_v_stride],
                                      const half16 (&qf)[df_dim_tiles], unsigned lane, uint32_t p0,
                                      uint32_t q_min, uint32_t ctx_len, uint32_t p_total,
                                      float &most, float &tot, float8 (&out_acc)[df_dim_tiles])
{
    float8 s_acc = {};
#pragma unroll
    for (unsigned d = 0; d < df_dim_tiles; d++) {
        const half16 kf = b_vec128(&ks[lane % 16U][size_t{16} * d]);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[d], s_acc);
    }
    float lmax = -INFINITY;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        const uint32_t kp = p0 + 2U * v + lane / 16U;
        const bool vis = kp < ctx_len ? (kp >= q_min) : (kp < p_total);
        if (!vis) {
            s_acc[v] = -INFINITY;
        }
        lmax = fmaxf(lmax, s_acc[v]);
    }
    const float tile_max = cross_half_max(lmax);
    if (tile_max <= -INFINITY) {
        return;
    }
    const float next = fmaxf(most, tile_max);
    const float fac = most > -INFINITY ? fast_expf(most - next) : 0.0f;
    most = next;

    float lsum = 0.0f;
    float8 p_acc;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        const float pv = s_acc[v] > -INFINITY ? fast_expf(s_acc[v] - next) : 0.0f;
        p_acc[v] = pv;
        lsum += pv;
    }
    tot = tot * fac + cross_half_sum(lsum);

    const half16 pf = scores_to_p_frag(p_acc);
#pragma unroll
    for (unsigned d = 0; d < df_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            out_acc[d][v] *= fac;
        }
        const half16 vf = b_vec128(&vs[size_t{16} * d + lane % 16U][0]);
        out_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, out_acc[d]);
    }
}

__device__ inline void load_q_frags(const rf_nemochonk_dflash_attn_args &a, uint32_t my_tok,
                                    uint32_t h, half16 (&qf)[df_dim_tiles])
{
    if (my_tok >= a.block) {
        return;
    }
    const float *qp = a.q + (static_cast<size_t>(my_tok) * df_heads + h) * df_dim;
#pragma unroll
    for (unsigned d = 0; d < df_dim_tiles; d++) {
#pragma unroll
        for (unsigned i = 0; i < 16U; i++) {
            qf[d][i] = static_cast<_Float16>(qp[16U * d + i] * a.scale);
        }
    }
}

__device__ inline void store_output(const rf_nemochonk_dflash_attn_args &a, uint32_t my_tok,
                                    uint32_t h, uint32_t run, uint32_t splits, unsigned lane,
                                    float most, float tot, const float8 (&out_acc)[df_dim_tiles])
{
    if (my_tok >= a.block) {
        return;
    }
    if (splits == 1U) {
        const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
        float *op = a.out + (static_cast<size_t>(my_tok) * df_heads + h) * df_dim;
#pragma unroll
        for (unsigned d = 0; d < df_dim_tiles; d++) {
#pragma unroll
            for (unsigned v = 0; v < 8U; v++) {
                op[16U * d + 2U * v + lane / 16U] = out_acc[d][v] * inv;
            }
        }
        return;
    }
    const size_t base_s = (static_cast<size_t>(my_tok) * df_heads + h) * splits + run;
    if (lane < 16U) {
        a.part_m[base_s] = most;
        a.part_l[base_s] = tot;
    }
    float *op = a.part_o + base_s * df_dim;
#pragma unroll
    for (unsigned d = 0; d < df_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            op[16U * d + 2U * v + lane / 16U] = out_acc[d][v];
        }
    }
}

// Grid: (splits, 8 KV heads). Waves 0..2 cover all 48 queries (16 tokens x 3 Q heads); wave 3
// assists loading each KV tile into LDS and skips WMMA.
__global__ __launch_bounds__(df_threads) void df_wmma_split_kernel(rf_nemochonk_dflash_attn_args a,
                                                                   uint32_t split_base,
                                                                   uint32_t keys_per_split,
                                                                   uint32_t splits)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[df_kv_tile][df_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[df_dim][df_v_stride];

    const uint32_t run = blockIdx.x;
    const uint32_t kv_h = blockIdx.y;
    const unsigned wid = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned l16 = lane % 16U;

    const uint32_t q_idx = wid * 16U + l16;
    const uint32_t my_tok = q_idx / df_group;
    const uint32_t h = kv_h * df_group + (q_idx % df_group);
    const uint32_t p_total = a.ctx_len + a.block;
    const uint32_t q_pos = a.ctx_len + my_tok;
    const uint32_t q_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;

    const uint32_t split_p0 = split_base + run * keys_per_split;
    const uint32_t split_p1 = min(split_p0 + keys_per_split, p_total);
    const uint32_t n_tiles =
        (split_p1 > split_p0) ? (split_p1 - split_p0 + df_kv_tile - 1U) / df_kv_tile : 0U;

    half16 qf[df_dim_tiles] = {};
    if (wid < 3U) {
        load_q_frags(a, my_tok, h, qf);
    }

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[df_dim_tiles] = {};

    const uint32_t wave_tok0 = (wid * 16U) / df_group;
    const uint32_t wave_q_min = (a.window > 0U && a.ctx_len + wave_tok0 + 1U > a.window)
                                    ? (a.ctx_len + wave_tok0 + 1U - a.window)
                                    : 0U;

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = split_p0 + tile * df_kv_tile;
        __syncthreads();
        load_kv_tile(a, kv_h, p0, p_total, ks, vs);
        __syncthreads();

        if (wid >= 3U || wave_tok0 >= a.block) {
            continue;
        }
        if (p0 + df_kv_tile <= a.ctx_len && p0 + df_kv_tile - 1U < wave_q_min) {
            continue;
        }
        wmma_tile_step(ks, vs, qf, lane, p0, q_min, a.ctx_len, p_total, most, tot, out_acc);
    }

    if (wid < 3U) {
        store_output(a, my_tok, h, run, splits, lane, most, tot, out_acc);
    }
}

__global__ __launch_bounds__(df_dim) void df_wmma_merge_kernel(const float *__restrict__ part_o,
                                                               const float *__restrict__ part_m,
                                                               const float *__restrict__ part_l,
                                                               uint32_t splits,
                                                               float *__restrict__ out)
{
    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const unsigned i = threadIdx.x;
    const size_t base = (static_cast<size_t>(tok) * df_heads + h) * splits;
    float m = -INFINITY;
    for (uint32_t s = 0; s < splits; s++) {
        m = fmaxf(m, part_m[base + s]);
    }
    float l = 0.0f;
    float sum = 0.0f;
    for (uint32_t s = 0; s < splits; s++) {
        const float sm = part_m[base + s];
        const float w = sm > -INFINITY ? expf(sm - m) : 0.0f;
        l += part_l[base + s] * w;
        sum += part_o[(base + s) * df_dim + i] * w;
    }
    out[(static_cast<size_t>(tok) * df_heads + h) * df_dim + i] = l > 0.0f ? sum / l : 0.0f;
}

__global__ __launch_bounds__(wave) void df_attn_f32_kernel(rf_nemochonk_dflash_attn_args a)
{
    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const uint32_t kv_h = h / df_group;
    const uint32_t q_pos = a.ctx_len + tok;
    const uint32_t p_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;

    const float *qp = a.q + (static_cast<size_t>(tok) * df_heads + h) * df_dim;
    const float q0 = qp[lane + 0U] * a.scale;
    const float q1 = qp[lane + 32U] * a.scale;
    const float q2 = qp[lane + 64U] * a.scale;
    const float q3 = qp[lane + 96U] * a.scale;

    float most = -INFINITY;
    float tot = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;

    const auto *kc = reinterpret_cast<const _Float16 *>(a.k_ctx);
    const auto *vc = reinterpret_cast<const _Float16 *>(a.v_ctx);
    for (uint32_t p = p_min; p < a.ctx_len; p++) {
        const uint32_t slot = p % a.ring_cap;
        const size_t off = (static_cast<size_t>(slot) * df_kv_heads + kv_h) * df_dim;
        const float dot = wave_sum(q0 * static_cast<float>(kc[off + lane + 0U]) +
                                   q1 * static_cast<float>(kc[off + lane + 32U]) +
                                   q2 * static_cast<float>(kc[off + lane + 64U]) +
                                   q3 * static_cast<float>(kc[off + lane + 96U]));
        const float next = fmaxf(most, dot);
        const float fac = most > -INFINITY ? expf(most - next) : 0.0f;
        const float w = expf(dot - next);
        most = next;
        tot = tot * fac + w;
        o0 = o0 * fac + w * static_cast<float>(vc[off + lane + 0U]);
        o1 = o1 * fac + w * static_cast<float>(vc[off + lane + 32U]);
        o2 = o2 * fac + w * static_cast<float>(vc[off + lane + 64U]);
        o3 = o3 * fac + w * static_cast<float>(vc[off + lane + 96U]);
    }

    for (uint32_t j = 0; j < a.block; j++) {
        const size_t off = (static_cast<size_t>(j) * df_kv_heads + kv_h) * df_dim;
        const float dot = wave_sum(q0 * a.k_blk[off + lane + 0U] + q1 * a.k_blk[off + lane + 32U] +
                                   q2 * a.k_blk[off + lane + 64U] + q3 * a.k_blk[off + lane + 96U]);
        const float next = fmaxf(most, dot);
        const float fac = most > -INFINITY ? expf(most - next) : 0.0f;
        const float w = expf(dot - next);
        most = next;
        tot = tot * fac + w;
        o0 = o0 * fac + w * a.v_blk[off + lane + 0U];
        o1 = o1 * fac + w * a.v_blk[off + lane + 32U];
        o2 = o2 * fac + w * a.v_blk[off + lane + 64U];
        o3 = o3 * fac + w * a.v_blk[off + lane + 96U];
    }

    const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
    float *op = a.out + (static_cast<size_t>(tok) * df_heads + h) * df_dim;
    op[lane + 0U] = o0 * inv;
    op[lane + 32U] = o1 * inv;
    op[lane + 64U] = o2 * inv;
    op[lane + 96U] = o3 * inv;
}

} // namespace

extern "C" hipError_t rf_nemochonk_dflash_qk_rope_kv(const rf_nemochonk_dflash_rope_args *args,
                                                     hipStream_t stream)
{
    if (args == nullptr || args->k == nullptr || (args->q != nullptr && args->q_out == nullptr) ||
        (args->k_cache != nullptr &&
         (args->v_cache == nullptr || args->v == nullptr || args->ring_cap == 0U))) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U) {
        return hipSuccess;
    }
    const uint32_t blocks = args->q != nullptr ? (df_heads + df_kv_heads) : df_kv_heads;
    df_qk_rope_kv_kernel<<<dim3(blocks, args->tokens, 1), wave, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_dflash_attention(const rf_nemochonk_dflash_attn_args *args,
                                                    hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->k_blk == nullptr || args->v_blk == nullptr ||
        args->out == nullptr || args->block == 0U || args->block > 16U ||
        (args->ctx_len > 0U &&
         (args->k_ctx == nullptr || args->v_ctx == nullptr || args->ring_cap == 0U ||
          (args->window > 0U && args->ring_cap < args->window)))) {
        return hipErrorInvalidValue;
    }
    if (args->part_o != nullptr && args->part_m != nullptr && args->part_l != nullptr &&
        args->max_splits > 0U) {
        const uint32_t p_min = (args->window > 0U && args->ctx_len + 1U > args->window)
                                   ? (args->ctx_len + 1U - args->window)
                                   : 0U;
        const uint32_t p_total = args->ctx_len + args->block;
        const uint32_t span = p_total > p_min ? p_total - p_min : args->block;
        uint32_t kps = 256U;
        if (span <= 512U) {
            kps = 128U;
        }
        uint32_t splits = (span + kps - 1U) / kps;
        if (splits > args->max_splits) {
            kps = ((span + args->max_splits - 1U) / args->max_splits + df_kv_tile - 1U) &
                  ~(df_kv_tile - 1U);
            splits = (span + kps - 1U) / kps;
        }
        const dim3 split_grid(splits, df_kv_heads, 1);
        df_wmma_split_kernel<<<split_grid, df_threads, 0, stream>>>(*args, p_min, kps, splits);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess || splits == 1U) {
            return err;
        }
        const dim3 merge_grid(df_heads, args->block, 1);
        df_wmma_merge_kernel<<<merge_grid, df_dim, 0, stream>>>(args->part_o, args->part_m,
                                                                args->part_l, splits, args->out);
        return hipGetLastError();
    }
    const dim3 grid(df_heads, args->block, 1);
    df_attn_f32_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

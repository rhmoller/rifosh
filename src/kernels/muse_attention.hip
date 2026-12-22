// Muse Glimmer attention kernels (rf_muse_ops.h):
//  1. rf_muse_gqa_decode: WMMA Shared-KV Split-K 16:1 GQA (ToksPerWave = 1, T = 1..16,
//     bit-invariant across T = 1..16 via absolute-position split boundaries) for SWA & Global.
//  2. rf_muse_gqa_decode_f32: exact scalar f32 16:1 GQA for --llama-rounding / golden tracing.
//  3. rf_muse_gqa_prefill: causal WMMA flash attention for prefill (8 tokens x 16 Q heads per WG
//     sharing one KV tile load, zero scratch, SWA & Global).
//  4. rf_muse_dflash_attention: non-causal block-diffusion 4:1 GQA for DFlash-2 (32Q / 8KV).

#include "prim/math.h"
#include "prim/reduce.h"
#include "prim/wmma_blocks.h"
#include "rf_muse_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned gqa_dim = RF_MUSE_OP_HEAD_DIM; // 128
constexpr unsigned gqa_dim_tiles = gqa_dim / 16U; // 8
constexpr unsigned gqa_kv_tile = 16U;
constexpr unsigned gqa_kv_heads = RF_MUSE_OP_KV_HEADS;                 // 2
constexpr unsigned gqa_group = RF_MUSE_OP_HEADS / RF_MUSE_OP_KV_HEADS; // 16
constexpr unsigned gqa_k_stride = gqa_dim + 8U;                        // 136 halves (bank padding)
constexpr unsigned gqa_v_stride = gqa_kv_tile + 8U;                    // 24 halves (bank padding)

// Pack float8 scores across lanes (l, l ^ 16) into a 16-element half16 B-fragment for
// O = V[16 x 16] @ P[16 x 16]. Identical to exp_muse_round2.hip's verified scores_to_p_frag.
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

// Loads 16 KV positions [p0 .. p0 + 15] (clamped to [p_min_valid, p_max_valid]) into LDS.
__device__ inline void load_kv_tile(const uint16_t *k_cache, const uint16_t *v_cache, uint32_t kv_h,
                                    uint32_t p0, uint32_t p_max_valid, uint32_t ring_cap,
                                    _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                    _Float16 (&vs)[gqa_dim][gqa_v_stride])
{
    const unsigned row = threadIdx.x / 16U;        // 0..15 (key inside tile)
    const unsigned col = (threadIdx.x % 16U) * 8U; // 0, 8, ..., 120
    const uint32_t pos = p0 + row;
    if (pos <= p_max_valid) {
        const uint32_t slot = ring_cap > 0U ? pos % ring_cap : pos;
        const size_t off = (static_cast<size_t>(slot) * gqa_kv_heads + kv_h) * gqa_dim + col;
        const auto *kp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(k_cache) + off);
        const auto *vp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(v_cache) + off);
        const half4 k0 = kp[0];
        const half4 k1 = kp[1];
        const half4 v0 = vp[0];
        const half4 v1 = vp[1];
        *reinterpret_cast<half4 *>(&ks[row][col]) = k0;
        *reinterpret_cast<half4 *>(&ks[row][col + 4U]) = k1;
        vs[col + 0U][row] = v0.x;
        vs[col + 1U][row] = v0.y;
        vs[col + 2U][row] = v0.z;
        vs[col + 3U][row] = v0.w;
        vs[col + 4U][row] = v1.x;
        vs[col + 5U][row] = v1.y;
        vs[col + 6U][row] = v1.z;
        vs[col + 7U][row] = v1.w;
    } else {
        *reinterpret_cast<half4 *>(&ks[row][col]) = half4{};
        *reinterpret_cast<half4 *>(&ks[row][col + 4U]) = half4{};
#pragma unroll
        for (unsigned c = 0; c < 8U; c++) {
            vs[col + c][row] = static_cast<_Float16>(0.0f);
        }
    }
}

// --- 1. WMMA Shared-KV Split-K 16:1 GQA Decode (ToksPerWave = 1, T = 1..16) ------------------

// Grid: (splits, 2 * tok_groups) where tok_groups = ceil(tokens / 8) (1 for T<=8, 2 for T<=16).
// Each split `s` covers absolute positions [split_base + s * keys_per_split .. + keys_per_split).
__device__ inline void gqa16_wmma_tile_step(const _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                            const _Float16 (&vs)[gqa_dim][gqa_v_stride],
                                            const half16 (&qf)[gqa_dim_tiles], unsigned lane,
                                            uint32_t p0, uint32_t q_min, uint32_t q_pos,
                                            float &most, float &tot,
                                            float8 (&out_acc)[gqa_dim_tiles])
{
    float8 s_acc = {};
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
        const half16 kf = b_fragment(&ks[lane % 16U][size_t{16} * d]);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[d], s_acc);
    }
    float lmax = -INFINITY;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        const uint32_t kp = p0 + 2U * v + lane / 16U;
        if (kp > q_pos || kp < q_min) {
            s_acc[v] = -INFINITY;
        }
        lmax = fmaxf(lmax, s_acc[v]);
    }
    const float tile_max = cross_half_max(lmax);
    if (tile_max <= -INFINITY) {
        return;
    }
    const float next = fmaxf(most, tile_max);
    const float fac = most > -INFINITY ? expf(most - next) : 0.0f;
    most = next;

    float lsum = 0.0f;
    float8 p_acc;
#pragma unroll
    for (unsigned v = 0; v < 8U; v++) {
        const float pv = s_acc[v] > -INFINITY ? expf(s_acc[v] - next) : 0.0f;
        p_acc[v] = pv;
        lsum += pv;
    }
    tot = tot * fac + cross_half_sum(lsum);

    const half16 pf = scores_to_p_frag(p_acc);
    const bool partial_tile = (p0 + gqa_kv_tile - 1U > q_pos) || (p0 < q_min);
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            out_acc[d][v] *= fac;
        }
        half16 vf = b_fragment(&vs[size_t{16} * d + lane % 16U][0]);
        if (partial_tile) {
#pragma unroll
            for (unsigned j = 0; j < gqa_kv_tile; j++) {
                if (p0 + j > q_pos || p0 + j < q_min) {
                    vf[j] = static_cast<_Float16>(0.0f);
                }
            }
        }
        out_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, out_acc[d]);
    }
}

// Aligning split_base to a multiple of keys_per_split guarantees bit-for-bit identical reduction
// across T = 1..16.
__global__ __launch_bounds__(threads) void gqa16_wmma_split_kernel(rf_muse_gqa_decode_args a,
                                                                   uint32_t split_base,
                                                                   uint32_t splits)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[gqa_kv_tile][gqa_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[gqa_dim][gqa_v_stride];

    const uint32_t run = blockIdx.x;
    const uint32_t kv_h = blockIdx.y & 1U;
    const uint32_t tok_group = blockIdx.y >> 1U;
    const unsigned wid = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned qh = lane % 16U;

    const uint32_t my_tok = tok_group * 8U + wid;
    const uint32_t q_pos = a.pos0 + my_tok;
    const uint32_t q_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;
    const uint32_t p_max_batch = a.pos0 + a.tokens - 1U;

    const uint32_t split_p0 = split_base + run * a.keys_per_split;
    const uint32_t split_p1 = min(split_p0 + a.keys_per_split, p_max_batch + 1U);
    const uint32_t n_tiles =
        (split_p1 > split_p0) ? (split_p1 - split_p0 + gqa_kv_tile - 1U) / gqa_kv_tile : 0U;

    // Load this wave's token's 16 Q heads into registers once.
    half16 qf[gqa_dim_tiles] = {};
    if (my_tok < a.tokens) {
        const auto *qp =
            reinterpret_cast<const _Float16 *>(a.q16) +
            ((static_cast<size_t>(my_tok) * gqa_kv_heads + kv_h) * gqa_group + qh) * gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
            qf[d] = b_fragment(qp + size_t{16} * d);
        }
    }

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[gqa_dim_tiles] = {};

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = split_p0 + tile * gqa_kv_tile;
        __syncthreads();
        load_kv_tile(a.k_cache, a.v_cache, kv_h, p0, p_max_batch, a.ring_cap, ks, vs);
        __syncthreads();

        if (my_tok >= a.tokens || p0 > q_pos || p0 + gqa_kv_tile - 1U < q_min) {
            continue;
        }
        gqa16_wmma_tile_step(ks, vs, qf, lane, p0, q_min, q_pos, most, tot, out_acc);
    }

    if (my_tok < a.tokens) {
        const size_t base_s = (static_cast<size_t>(my_tok) * gqa_kv_heads + kv_h) * splits + run;
        if (lane < 16U) {
            a.part_m[base_s * gqa_group + qh] = most;
            a.part_l[base_s * gqa_group + qh] = tot;
        }
        float *op = a.part_o + (base_s * gqa_group + qh) * gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
            for (unsigned v = 0; v < 8U; v++) {
                op[16U * d + 2U * v + lane / 16U] = out_acc[d][v];
            }
        }
    }
}

__global__ __launch_bounds__(gqa_dim) void gqa16_wmma_merge_kernel(const float *__restrict__ part_o,
                                                                   const float *__restrict__ part_m,
                                                                   const float *__restrict__ part_l,
                                                                   uint32_t splits,
                                                                   float *__restrict__ out)
{
    const uint32_t kv_h = blockIdx.y & 1U;
    const uint32_t tok = blockIdx.y >> 1U;
    const unsigned h = blockIdx.x;
    const unsigned i = threadIdx.x;
    const size_t base = (static_cast<size_t>(tok) * gqa_kv_heads + kv_h) * splits;
    float m = -INFINITY;
    for (uint32_t s = 0; s < splits; s++) {
        m = fmaxf(m, part_m[(base + s) * gqa_group + h]);
    }
    float l = 0.0f;
    float sum = 0.0f;
    for (uint32_t s = 0; s < splits; s++) {
        const float sm = part_m[(base + s) * gqa_group + h];
        const float w = sm > -INFINITY ? expf(sm - m) : 0.0f;
        l += part_l[(base + s) * gqa_group + h] * w;
        sum += part_o[((base + s) * gqa_group + h) * gqa_dim + i] * w;
    }
    out[((static_cast<size_t>(tok) * gqa_kv_heads + kv_h) * gqa_group + h) * gqa_dim + i] =
        l > 0.0f ? sum / l : 0.0f;
}

// --- 2. Exact scalar f32 16:1 GQA Decode (for --llama-rounding / golden trace) ---------------

// One wave (32 threads, 4 elements/lane) per (token, head).
__global__ __launch_bounds__(wave) void gqa16_f32_kernel(rf_muse_gqa_f32_args a)
{
    const uint32_t h = blockIdx.x; // 0..31
    const uint32_t tok = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const uint32_t kv_h = h / gqa_group;
    const uint32_t q_pos = a.pos0 + tok;
    const uint32_t q_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;

    const float *qp = a.q + (static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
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

    const auto *kc = reinterpret_cast<const _Float16 *>(a.k_cache);
    const auto *vc = reinterpret_cast<const _Float16 *>(a.v_cache);
    for (uint32_t p = q_min; p <= q_pos; p++) {
        const uint32_t slot = a.ring_cap > 0U ? p % a.ring_cap : p;
        const size_t off = (static_cast<size_t>(slot) * gqa_kv_heads + kv_h) * gqa_dim;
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
    const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
    float *op = a.out + (static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
    op[lane + 0U] = o0 * inv;
    op[lane + 32U] = o1 * inv;
    op[lane + 64U] = o2 * inv;
    op[lane + 96U] = o3 * inv;
}

// --- 3. Causal WMMA Flash Attention for Prefill (8 tokens x 16 Q heads per WG) ---------------

// Grid: (ceil(tokens / 8), 2 KV heads). Zero scratch, no split-K merge.
__global__ __launch_bounds__(threads) void gqa16_wmma_prefill_kernel(rf_muse_gqa_prefill_args a)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[gqa_kv_tile][gqa_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[gqa_dim][gqa_v_stride];

    const uint32_t tok0 = blockIdx.x * 8U;
    const uint32_t kv_h = blockIdx.y;
    const unsigned wid = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned qh = lane % 16U;

    const uint32_t my_tok = tok0 + wid;
    const uint32_t q_pos = a.pos0 + my_tok;
    const uint32_t q_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;

    const uint32_t wg_p_min =
        (a.window > 0U && a.pos0 + tok0 + 1U > a.window) ? (a.pos0 + tok0 + 1U - a.window) : 0U;
    const uint32_t wg_p_max = a.pos0 + min(tok0 + 7U, a.tokens - 1U);
    const uint32_t p_start = (wg_p_min / gqa_kv_tile) * gqa_kv_tile;
    const uint32_t n_tiles = (wg_p_max - p_start) / gqa_kv_tile + 1U;

    half16 qf[gqa_dim_tiles] = {};
    if (my_tok < a.tokens) {
        const auto *qp =
            reinterpret_cast<const _Float16 *>(a.q16) +
            ((static_cast<size_t>(my_tok) * gqa_kv_heads + kv_h) * gqa_group + qh) * gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
            qf[d] = b_fragment(qp + size_t{16} * d);
        }
    }

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[gqa_dim_tiles] = {};

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = p_start + tile * gqa_kv_tile;
        __syncthreads();
        load_kv_tile(a.k_cache, a.v_cache, kv_h, p0, wg_p_max, a.ring_cap, ks, vs);
        __syncthreads();

        if (my_tok >= a.tokens || p0 > q_pos || p0 + gqa_kv_tile - 1U < q_min) {
            continue;
        }
        gqa16_wmma_tile_step(ks, vs, qf, lane, p0, q_min, q_pos, most, tot, out_acc);
    }

    if (my_tok < a.tokens) {
        const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
        float *op = a.out + ((static_cast<size_t>(my_tok) * gqa_kv_heads + kv_h) * gqa_group + qh) *
                                gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
            for (unsigned v = 0; v < 8U; v++) {
                op[16U * d + 2U * v + lane / 16U] = out_acc[d][v] * inv;
            }
        }
    }
}

// --- 4. DFlash-2 Non-Causal Block-Diffusion 4:1 GQA (32Q / 8KV, d = 128) ---------------------

__global__ __launch_bounds__(wave) void dflash_attn_kernel(rf_muse_dflash_attn_args a)
{
    const uint32_t h = blockIdx.x;   // 0..31
    const uint32_t tok = blockIdx.y; // 0..block-1
    const unsigned lane = threadIdx.x;
    const uint32_t kv_h = h / (RF_MUSE_OP_HEADS / RF_MUSE_OP_DFLASH_KV_HEADS);
    const uint32_t q_pos = a.ctx_len + tok;
    const uint32_t p_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;

    const float *qp = a.q + (static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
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

    // 1. Context KV cache (f16, ring addressed)
    const auto *kc = reinterpret_cast<const _Float16 *>(a.k_ctx);
    const auto *vc = reinterpret_cast<const _Float16 *>(a.v_ctx);
    for (uint32_t p = p_min; p < a.ctx_len; p++) {
        const uint32_t slot = p % a.ring_cap;
        const size_t off =
            (static_cast<size_t>(slot) * RF_MUSE_OP_DFLASH_KV_HEADS + kv_h) * gqa_dim;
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

    // 2. Current draft block K/V (f32, non-causal: every draft token sees every draft token)
    for (uint32_t j = 0; j < a.block; j++) {
        const size_t off = (static_cast<size_t>(j) * RF_MUSE_OP_DFLASH_KV_HEADS + kv_h) * gqa_dim;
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
    float *op = a.out + (static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
    op[lane + 0U] = o0 * inv;
    op[lane + 32U] = o1 * inv;
    op[lane + 64U] = o2 * inv;
    op[lane + 96U] = o3 * inv;
}

} // namespace

extern "C" hipError_t rf_muse_gqa_decode(const rf_muse_gqa_decode_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q16 == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->part_o == nullptr || args->part_m == nullptr ||
        args->part_l == nullptr || args->out == nullptr || args->tokens == 0 ||
        args->tokens > 16U || args->keys_per_split == 0 ||
        args->keys_per_split % gqa_kv_tile != 0 ||
        (args->window > 0U && args->ring_cap < args->window)) {
        return hipErrorInvalidValue;
    }
    const uint32_t p_min_batch = (args->window > 0U && args->pos0 + 1U > args->window)
                                     ? (args->pos0 + 1U - args->window)
                                     : 0U;
    const uint32_t p_max_batch = args->pos0 + args->tokens - 1U;
    const uint32_t split_base = (p_min_batch / args->keys_per_split) * args->keys_per_split;
    const uint32_t splits = (p_max_batch - split_base) / args->keys_per_split + 1U;
    const uint32_t tok_groups = (args->tokens + 7U) / 8U;

    const dim3 split_grid(splits, gqa_kv_heads * tok_groups, 1);
    gqa16_wmma_split_kernel<<<split_grid, threads, 0, stream>>>(*args, split_base, splits);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }
    const dim3 merge_grid(gqa_group, args->tokens * gqa_kv_heads, 1);
    gqa16_wmma_merge_kernel<<<merge_grid, gqa_dim, 0, stream>>>(args->part_o, args->part_m,
                                                                args->part_l, splits, args->out);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_gqa_decode_f32(const rf_muse_gqa_f32_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->out == nullptr || args->tokens == 0 ||
        args->tokens > 16U || (args->window > 0U && args->ring_cap < args->window)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(RF_MUSE_OP_HEADS, args->tokens, 1);
    gqa16_f32_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_gqa_prefill(const rf_muse_gqa_prefill_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q16 == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->out == nullptr || args->tokens == 0 ||
        (args->window > 0U && args->ring_cap < args->window)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((args->tokens + 7U) / 8U, gqa_kv_heads, 1);
    gqa16_wmma_prefill_kernel<<<grid, threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_dflash_attention(const rf_muse_dflash_attn_args *args,
                                               hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->k_blk == nullptr || args->v_blk == nullptr ||
        args->out == nullptr || args->block == 0 || args->block > 16U ||
        (args->ctx_len > 0U &&
         (args->k_ctx == nullptr || args->v_ctx == nullptr || args->ring_cap == 0 ||
          (args->window > 0U && args->ring_cap < args->window)))) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(RF_MUSE_OP_HEADS, args->block, 1);
    dflash_attn_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

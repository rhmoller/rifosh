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
constexpr float k_log2e = 1.4426950408889634f;

// 128-bit vectorized load of 16 contiguous _Float16 values (2 x half8 = ds_read_b128 /
// global_load_b128 instead of 16 scalar 16-bit loads). Caller guarantees 16-byte alignment.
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

// Loads 16 KV positions [p0 .. p0 + 15] (clamped to p_max_valid) into LDS.
// When prefix_len > 0 (always a multiple of 16), p0 < prefix_len selects the shared prefix slab
// uniformly across the whole tile; otherwise reads from the private tail at pos - prefix_len.
__device__ inline uint32_t kv_slot_index(uint32_t pos, uint32_t ring_cap, uint32_t prefix_len,
                                         bool in_pfx)
{
    if (ring_cap > 0U) {
        return pos % ring_cap;
    }
    return in_pfx ? pos : pos - prefix_len;
}

__device__ inline void load_kv_tile(const uint16_t *k_cache, const uint16_t *v_cache,
                                    const uint16_t *k_pfx, const uint16_t *v_pfx,
                                    uint32_t prefix_len, uint32_t kv_h, uint32_t p0,
                                    uint32_t p_max_valid, uint32_t ring_cap,
                                    _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                    _Float16 (&vs)[gqa_dim][gqa_v_stride])
{
    const unsigned row = threadIdx.x / 16U;        // 0..15 (key inside tile)
    const unsigned col = (threadIdx.x % 16U) * 8U; // 0, 8, ..., 120
    const uint32_t pos = p0 + row;
    if (pos <= p_max_valid) {
        const bool in_pfx = ring_cap == 0U && prefix_len > 0U && p0 < prefix_len;
        const uint16_t *k_src = in_pfx ? k_pfx : k_cache;
        const uint16_t *v_src = in_pfx ? v_pfx : v_cache;
        const uint32_t slot = kv_slot_index(pos, ring_cap, prefix_len, in_pfx);
        const size_t off = (static_cast<size_t>(slot) * gqa_kv_heads + kv_h) * gqa_dim + col;
        const auto *kp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(k_src) + off);
        const auto *vp =
            reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(v_src) + off);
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

// Loads 16 KV positions [p0 .. p0 + 15] (clamped to p_max_valid) from packed Q4 Global KV
// (72 bytes/head: 16 uint32s of 8 nibbles + 4 FP16 per-32 scales) into LDS as FP16.
__device__ inline void load_kv_tile_q4(const uint8_t *k_q4, const uint8_t *v_q4,
                                       const uint8_t *k_pfx_q4, const uint8_t *v_pfx_q4,
                                       uint32_t prefix_len, uint32_t kv_h, uint32_t p0,
                                       uint32_t p_max_valid, uint32_t ring_cap,
                                       _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                       _Float16 (&vs)[gqa_dim][gqa_v_stride])
{
    const unsigned row = threadIdx.x / 16U;  // 0..15 (key inside tile)
    const unsigned blk8 = threadIdx.x % 16U; // 0..15 (8-element chunk)
    const unsigned col = blk8 * 8U;          // 0, 8, ..., 120
    const unsigned grp = blk8 >> 2U;         // 0..3 (32-element scale group)
    const uint32_t pos = p0 + row;
    if (pos <= p_max_valid) {
        const bool in_pfx = ring_cap == 0U && prefix_len > 0U && p0 < prefix_len;
        const uint8_t *k_src = in_pfx ? k_pfx_q4 : k_q4;
        const uint8_t *v_src = in_pfx ? v_pfx_q4 : v_q4;
        const uint32_t slot = kv_slot_index(pos, ring_cap, prefix_len, in_pfx);
        const size_t h_off =
            (static_cast<size_t>(slot) * gqa_kv_heads + kv_h) * RF_MUSE_OP_KV_Q4_HEAD_BYTES;
        const uint8_t *kp = k_src + h_off;
        const uint8_t *vp = v_src + h_off;
        const uint32_t kw = reinterpret_cast<const uint32_t *>(kp)[blk8];
        const uint32_t vw = reinterpret_cast<const uint32_t *>(vp)[blk8];
        const _Float16 ksc_h = reinterpret_cast<const _Float16 *>(kp + 64U)[grp];
        const _Float16 vsc_h = reinterpret_cast<const _Float16 *>(vp + 64U)[grp];
        const half2 ksc{ksc_h, ksc_h};
        const half2 vsc{vsc_h, vsc_h};
        constexpr half2 bias{1032.0f16, 1032.0f16};

        const uint32_t klo = kw & 0x0F0F0F0FU;
        const uint32_t khi = (kw >> 4U) & 0x0F0F0F0FU;
        const half2 k0 = (plus_1024(klo, 0) - bias) * ksc;
        const half2 k1 = (plus_1024(klo, 1) - bias) * ksc;
        const half2 k2 = (plus_1024(khi, 0) - bias) * ksc;
        const half2 k3 = (plus_1024(khi, 1) - bias) * ksc;
        *reinterpret_cast<half4 *>(&ks[row][col]) = half4{k0.x, k0.y, k1.x, k1.y};
        *reinterpret_cast<half4 *>(&ks[row][col + 4U]) = half4{k2.x, k2.y, k3.x, k3.y};

        const uint32_t vlo = vw & 0x0F0F0F0FU;
        const uint32_t vhi = (vw >> 4U) & 0x0F0F0F0FU;
        const half2 v0 = (plus_1024(vlo, 0) - bias) * vsc;
        const half2 v1 = (plus_1024(vlo, 1) - bias) * vsc;
        const half2 v2 = (plus_1024(vhi, 0) - bias) * vsc;
        const half2 v3 = (plus_1024(vhi, 1) - bias) * vsc;
        vs[col + 0U][row] = v0.x;
        vs[col + 1U][row] = v0.y;
        vs[col + 2U][row] = v1.x;
        vs[col + 3U][row] = v1.y;
        vs[col + 4U][row] = v2.x;
        vs[col + 5U][row] = v2.y;
        vs[col + 6U][row] = v3.x;
        vs[col + 7U][row] = v3.y;
    } else {
        *reinterpret_cast<half4 *>(&ks[row][col]) = half4{};
        *reinterpret_cast<half4 *>(&ks[row][col + 4U]) = half4{};
#pragma unroll
        for (unsigned c = 0; c < 8U; c++) {
            vs[col + c][row] = static_cast<_Float16>(0.0f);
        }
    }
}

// --- 1. WMMA Shared-KV Split-K 16:1 GQA Decode (T = 1..8: 1 tok/wave; T = 9..16: 2 tok/wave) -

__device__ inline void gqa16_wmma_finish_scores(const _Float16 (&vs)[gqa_dim][gqa_v_stride],
                                                float8 s_acc, unsigned lane, uint32_t p0,
                                                uint32_t q_min, uint32_t q_pos, float &most,
                                                float &tot, float8 (&out_acc)[gqa_dim_tiles])
{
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
    const bool partial_tile = (p0 + gqa_kv_tile - 1U > q_pos) || (p0 < q_min);
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            out_acc[d][v] *= fac;
        }
        half16 vf = b_vec128(&vs[size_t{16} * d + lane % 16U][0]);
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
        const half16 kf = b_vec128(&ks[lane % 16U][size_t{16} * d]);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[d], s_acc);
    }
    gqa16_wmma_finish_scores(vs, s_acc, lane, p0, q_min, q_pos, most, tot, out_acc);
}

// Same WMMA tile step, loading Q fragments on the fly from L0-cached q16 (used for the second
// token of a 2-tok/wave 16-row WG to keep VGPRs well below 256 with 0 scratch).
__device__ inline void gqa16_wmma_tile_step_loadq(const _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                                  const _Float16 (&vs)[gqa_dim][gqa_v_stride],
                                                  const _Float16 *qp, unsigned lane, uint32_t p0,
                                                  uint32_t q_min, uint32_t q_pos, float &most,
                                                  float &tot, float8 (&out_acc)[gqa_dim_tiles])
{
    float8 s_acc = {};
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
        const half16 kf = b_vec128(&ks[lane % 16U][size_t{16} * d]);
        const half16 qf = b_vec128(qp + size_t{16} * d);
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf, s_acc);
    }
    gqa16_wmma_finish_scores(vs, s_acc, lane, p0, q_min, q_pos, most, tot, out_acc);
}

__device__ inline void store_gqa_split_part(const rf_muse_gqa_decode_args &a, uint32_t my_tok,
                                            uint32_t kv_h, uint32_t splits, uint32_t run,
                                            unsigned lane, unsigned qh, float most, float tot,
                                            const float8 (&out_acc)[gqa_dim_tiles])
{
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

// Aligning split_base to a multiple of keys_per_split guarantees bit-for-bit identical reduction
// across T = 1..16. Grid: (splits, 2) for T <= 8 (1 tok/wave).
template <bool Q4>
__global__ __launch_bounds__(threads) void gqa16_wmma_split_kernel(rf_muse_gqa_decode_args a,
                                                                   uint32_t split_base,
                                                                   uint32_t splits)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[gqa_kv_tile][gqa_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[gqa_dim][gqa_v_stride];

    const uint32_t run = blockIdx.x;
    const uint32_t kv_h = blockIdx.y;
    const unsigned wid = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned qh = lane % 16U;

    const uint32_t my_tok = wid;
    const uint32_t q_pos = a.pos0 + my_tok;
    const uint32_t q_min = (a.window > 0U && q_pos + 1U > a.window) ? (q_pos + 1U - a.window) : 0U;
    const uint32_t p_max_batch = a.pos0 + a.tokens - 1U;

    const uint32_t split_p0 = split_base + run * a.keys_per_split;
    const uint32_t split_p1 = min(split_p0 + a.keys_per_split, p_max_batch + 1U);
    const uint32_t n_tiles =
        (split_p1 > split_p0) ? (split_p1 - split_p0 + gqa_kv_tile - 1U) / gqa_kv_tile : 0U;

    half16 qf[gqa_dim_tiles] = {};
    if (my_tok < a.tokens) {
        const auto *qp =
            reinterpret_cast<const _Float16 *>(a.q16) +
            ((static_cast<size_t>(my_tok) * gqa_kv_heads + kv_h) * gqa_group + qh) * gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
            qf[d] = b_vec128(qp + size_t{16} * d);
        }
    }

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[gqa_dim_tiles] = {};

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = split_p0 + tile * gqa_kv_tile;
        __syncthreads();
        if constexpr (Q4) {
            load_kv_tile_q4(a.k_cache_q4, a.v_cache_q4, a.k_pfx_q4, a.v_pfx_q4, a.prefix_len, kv_h,
                            p0, p_max_batch, a.ring_cap, ks, vs);
        } else {
            load_kv_tile(a.k_cache, a.v_cache, a.k_pfx, a.v_pfx, a.prefix_len, kv_h, p0,
                         p_max_batch, a.ring_cap, ks, vs);
        }
        __syncthreads();

        if (my_tok >= a.tokens || p0 > q_pos || p0 + gqa_kv_tile - 1U < q_min) {
            continue;
        }
        gqa16_wmma_tile_step(ks, vs, qf, lane, p0, q_min, q_pos, most, tot, out_acc);
    }

    if (my_tok < a.tokens) {
        store_gqa_split_part(a, my_tok, kv_h, splits, run, lane, qh, most, tot, out_acc);
    }
}

// 16-row LDS-shared Split-K GQA (T = 9..16, 2 tokens per wave): every KV tile is read ONCE from
// DRAM for all 16 tokens, streaming Q fragments from L0/L2 cache via 128-bit loads to keep
// VGPRs well below 192 (high occupancy and zero scratch across all presets).
template <bool Q4>
__global__ __launch_bounds__(threads) void gqa16_wmma_split16_kernel(rf_muse_gqa_decode_args a,
                                                                     uint32_t split_base,
                                                                     uint32_t splits)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[gqa_kv_tile][gqa_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[gqa_dim][gqa_v_stride];

    const uint32_t run = blockIdx.x;
    const uint32_t kv_h = blockIdx.y;
    const unsigned wid = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned qh = lane % 16U;

    const uint32_t tok0 = wid;
    const uint32_t tok1 = wid + 8U;
    const uint32_t q_pos0 = a.pos0 + tok0;
    const uint32_t q_pos1 = a.pos0 + tok1;
    const uint32_t q_min0 =
        (a.window > 0U && q_pos0 + 1U > a.window) ? (q_pos0 + 1U - a.window) : 0U;
    const uint32_t q_min1 =
        (a.window > 0U && q_pos1 + 1U > a.window) ? (q_pos1 + 1U - a.window) : 0U;
    const uint32_t p_max_batch = a.pos0 + a.tokens - 1U;

    const uint32_t split_p0 = split_base + run * a.keys_per_split;
    const uint32_t split_p1 = min(split_p0 + a.keys_per_split, p_max_batch + 1U);
    const uint32_t n_tiles =
        (split_p1 > split_p0) ? (split_p1 - split_p0 + gqa_kv_tile - 1U) / gqa_kv_tile : 0U;

    const auto *q_base = reinterpret_cast<const _Float16 *>(a.q16);
    const _Float16 *qp0 =
        q_base + ((static_cast<size_t>(tok0) * gqa_kv_heads + kv_h) * gqa_group + qh) * gqa_dim;
    const _Float16 *qp1 =
        q_base + ((static_cast<size_t>(tok1) * gqa_kv_heads + kv_h) * gqa_group + qh) * gqa_dim;

    float most0 = -INFINITY;
    float tot0 = 0.0f;
    float8 out_acc0[gqa_dim_tiles] = {};
    float most1 = -INFINITY;
    float tot1 = 0.0f;
    float8 out_acc1[gqa_dim_tiles] = {};

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = split_p0 + tile * gqa_kv_tile;
        __syncthreads();
        if constexpr (Q4) {
            load_kv_tile_q4(a.k_cache_q4, a.v_cache_q4, a.k_pfx_q4, a.v_pfx_q4, a.prefix_len, kv_h,
                            p0, p_max_batch, a.ring_cap, ks, vs);
        } else {
            load_kv_tile(a.k_cache, a.v_cache, a.k_pfx, a.v_pfx, a.prefix_len, kv_h, p0,
                         p_max_batch, a.ring_cap, ks, vs);
        }
        __syncthreads();

        if (p0 <= q_pos0 && p0 + gqa_kv_tile - 1U >= q_min0) {
            gqa16_wmma_tile_step_loadq(ks, vs, qp0, lane, p0, q_min0, q_pos0, most0, tot0,
                                       out_acc0);
        }
        if (tok1 < a.tokens && p0 <= q_pos1 && p0 + gqa_kv_tile - 1U >= q_min1) {
            gqa16_wmma_tile_step_loadq(ks, vs, qp1, lane, p0, q_min1, q_pos1, most1, tot1,
                                       out_acc1);
        }
    }

    store_gqa_split_part(a, tok0, kv_h, splits, run, lane, qh, most0, tot0, out_acc0);
    if (tok1 < a.tokens) {
        store_gqa_split_part(a, tok1, kv_h, splits, run, lane, qh, most1, tot1, out_acc1);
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

    const auto *kc_tail = reinterpret_cast<const _Float16 *>(a.k_cache);
    const auto *vc_tail = reinterpret_cast<const _Float16 *>(a.v_cache);
    const auto *kc_pfx = reinterpret_cast<const _Float16 *>(a.k_pfx);
    const auto *vc_pfx = reinterpret_cast<const _Float16 *>(a.v_pfx);
    for (uint32_t p = q_min; p <= q_pos; p++) {
        const bool in_pfx = a.ring_cap == 0U && a.prefix_len > 0U && p < a.prefix_len;
        const _Float16 *kc = in_pfx ? kc_pfx : kc_tail;
        const _Float16 *vc = in_pfx ? vc_pfx : vc_tail;
        const uint32_t slot = kv_slot_index(p, a.ring_cap, a.prefix_len, in_pfx);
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
template <bool Q4>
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
            qf[d] = b_vec128(qp + size_t{16} * d);
        }
    }

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[gqa_dim_tiles] = {};

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = p_start + tile * gqa_kv_tile;
        __syncthreads();
        if constexpr (Q4) {
            load_kv_tile_q4(a.k_cache_q4, a.v_cache_q4, a.k_pfx_q4, a.v_pfx_q4, a.prefix_len, kv_h,
                            p0, wg_p_max, a.ring_cap, ks, vs);
        } else {
            load_kv_tile(a.k_cache, a.v_cache, a.k_pfx, a.v_pfx, a.prefix_len, kv_h, p0, wg_p_max,
                         a.ring_cap, ks, vs);
        }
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

constexpr unsigned df_kv_heads = RF_MUSE_OP_DFLASH_KV_HEADS;  // 8
constexpr unsigned df_group = RF_MUSE_OP_HEADS / df_kv_heads; // 4
constexpr unsigned df_threads = 4U * wave;                    // 128 (4 waves x 16 queries = 64)

__device__ inline void load_dflash_kv_tile(const rf_muse_dflash_attn_args &a, uint32_t kv_h,
                                           uint32_t p0, uint32_t p_total,
                                           _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                           _Float16 (&vs)[gqa_dim][gqa_v_stride])
{
    const unsigned row = threadIdx.x / 8U;         // 0..15 (key inside tile)
    const unsigned col = (threadIdx.x % 8U) * 16U; // 0, 16, ..., 112
    const uint32_t pos = p0 + row;
    if (pos < a.ctx_len) {
        const uint32_t slot = pos % a.ring_cap;
        const size_t off = (static_cast<size_t>(slot) * df_kv_heads + kv_h) * gqa_dim + col;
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
        const size_t off = (static_cast<size_t>(bj) * df_kv_heads + kv_h) * gqa_dim + col;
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

__device__ inline void dflash_wmma_tile_step(const _Float16 (&ks)[gqa_kv_tile][gqa_k_stride],
                                             const _Float16 (&vs)[gqa_dim][gqa_v_stride],
                                             const half16 (&qf)[gqa_dim_tiles], unsigned lane,
                                             uint32_t p0, uint32_t q_min, uint32_t ctx_len,
                                             uint32_t p_total, float &most, float &tot,
                                             float8 (&out_acc)[gqa_dim_tiles])
{
    float8 s_acc = {};
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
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
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            out_acc[d][v] *= fac;
        }
        const half16 vf = b_vec128(&vs[size_t{16} * d + lane % 16U][0]);
        out_acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, out_acc[d]);
    }
}

__device__ inline void dflash_load_q_frags(const rf_muse_dflash_attn_args &a, uint32_t my_tok,
                                           uint32_t h, half16 (&qf)[gqa_dim_tiles])
{
    if (my_tok >= a.block) {
        return;
    }
    const float *qp = a.q + (static_cast<size_t>(my_tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
        for (unsigned i = 0; i < 16U; i++) {
            qf[d][i] = static_cast<_Float16>(qp[16U * d + i] * a.scale);
        }
    }
}

__device__ inline void dflash_store_output(const rf_muse_dflash_attn_args &a, uint32_t my_tok,
                                           uint32_t h, uint32_t run, uint32_t splits, unsigned lane,
                                           float most, float tot,
                                           const float8 (&out_acc)[gqa_dim_tiles])
{
    if (my_tok >= a.block) {
        return;
    }
    if (splits == 1U) {
        const float inv = tot > 0.0f ? 1.0f / tot : 0.0f;
        float *op = a.out + (static_cast<size_t>(my_tok) * RF_MUSE_OP_HEADS + h) * gqa_dim;
#pragma unroll
        for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
            for (unsigned v = 0; v < 8U; v++) {
                op[16U * d + 2U * v + lane / 16U] = out_acc[d][v] * inv;
            }
        }
        return;
    }
    const size_t base_s = (static_cast<size_t>(my_tok) * RF_MUSE_OP_HEADS + h) * splits + run;
    if (lane < 16U) {
        a.part_m[base_s] = most;
        a.part_l[base_s] = tot;
    }
    float *op = a.part_o + base_s * gqa_dim;
#pragma unroll
    for (unsigned d = 0; d < gqa_dim_tiles; d++) {
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            op[16U * d + 2U * v + lane / 16U] = out_acc[d][v];
        }
    }
}

// Grid: (splits, 8 KV heads). 4 waves/WG handle all 64 queries (16 tokens x 4 Q heads) sharing
// one KV tile load from DRAM into LDS.
__global__ __launch_bounds__(df_threads) void dflash_wmma_split_kernel(rf_muse_dflash_attn_args a,
                                                                       uint32_t split_base,
                                                                       uint32_t keys_per_split,
                                                                       uint32_t splits)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[gqa_kv_tile][gqa_k_stride];
    __shared__ __attribute__((aligned(16))) _Float16 vs[gqa_dim][gqa_v_stride];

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
        (split_p1 > split_p0) ? (split_p1 - split_p0 + gqa_kv_tile - 1U) / gqa_kv_tile : 0U;

    half16 qf[gqa_dim_tiles] = {};
    dflash_load_q_frags(a, my_tok, h, qf);

    float most = -INFINITY;
    float tot = 0.0f;
    float8 out_acc[gqa_dim_tiles] = {};

    const uint32_t wave_tok0 = wid * 4U;
    const uint32_t wave_q_min = (a.window > 0U && a.ctx_len + wave_tok0 + 1U > a.window)
                                    ? (a.ctx_len + wave_tok0 + 1U - a.window)
                                    : 0U;

    for (uint32_t tile = 0; tile < n_tiles; tile++) {
        const uint32_t p0 = split_p0 + tile * gqa_kv_tile;
        __syncthreads();
        load_dflash_kv_tile(a, kv_h, p0, p_total, ks, vs);
        __syncthreads();

        if (wave_tok0 >= a.block) {
            continue;
        }
        if (p0 + gqa_kv_tile <= a.ctx_len && p0 + gqa_kv_tile - 1U < wave_q_min) {
            continue;
        }
        dflash_wmma_tile_step(ks, vs, qf, lane, p0, q_min, a.ctx_len, p_total, most, tot, out_acc);
    }

    dflash_store_output(a, my_tok, h, run, splits, lane, most, tot, out_acc);
}

__global__ __launch_bounds__(gqa_dim) void dflash_wmma_merge_kernel(
    const float *__restrict__ part_o, const float *__restrict__ part_m,
    const float *__restrict__ part_l, uint32_t splits, float *__restrict__ out)
{
    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const unsigned i = threadIdx.x;
    const size_t base = (static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * splits;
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
        sum += part_o[(base + s) * gqa_dim + i] * w;
    }
    out[(static_cast<size_t>(tok) * RF_MUSE_OP_HEADS + h) * gqa_dim + i] =
        l > 0.0f ? sum / l : 0.0f;
}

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

bool valid_prefix_kv(uint32_t prefix_len, uint32_t ring_cap, bool use_q4, const void *kp,
                     const void *vp, const void *kp_q4, const void *vp_q4)
{
    if (prefix_len == 0U) {
        return true;
    }
    if (ring_cap > 0U || prefix_len % gqa_kv_tile != 0U) {
        return false;
    }
    return use_q4 ? (kp_q4 != nullptr && vp_q4 != nullptr) : (kp != nullptr && vp != nullptr);
}

} // namespace

extern "C" hipError_t rf_muse_gqa_decode(const rf_muse_gqa_decode_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q16 == nullptr || args->part_o == nullptr ||
        args->part_m == nullptr || args->part_l == nullptr || args->out == nullptr ||
        args->tokens == 0 || args->tokens > 16U || args->keys_per_split == 0 ||
        args->keys_per_split % gqa_kv_tile != 0 ||
        (args->window > 0U && args->ring_cap < args->window)) {
        return hipErrorInvalidValue;
    }
    const bool use_q4 = args->k_cache_q4 != nullptr && args->v_cache_q4 != nullptr;
    const bool use_f16 = args->k_cache != nullptr && args->v_cache != nullptr;
    if (!use_q4 && !use_f16) {
        return hipErrorInvalidValue;
    }
    if (!valid_prefix_kv(args->prefix_len, args->ring_cap, use_q4, args->k_pfx, args->v_pfx,
                         args->k_pfx_q4, args->v_pfx_q4)) {
        return hipErrorInvalidValue;
    }
    const uint32_t p_min_batch = (args->window > 0U && args->pos0 + 1U > args->window)
                                     ? (args->pos0 + 1U - args->window)
                                     : 0U;
    const uint32_t p_max_batch = args->pos0 + args->tokens - 1U;
    const uint32_t split_base = (p_min_batch / args->keys_per_split) * args->keys_per_split;
    const uint32_t splits = (p_max_batch - split_base) / args->keys_per_split + 1U;

    const dim3 split_grid(splits, gqa_kv_heads, 1);
    if (args->tokens <= 8U) {
        if (use_q4) {
            gqa16_wmma_split_kernel<true>
                <<<split_grid, threads, 0, stream>>>(*args, split_base, splits);
        } else {
            gqa16_wmma_split_kernel<false>
                <<<split_grid, threads, 0, stream>>>(*args, split_base, splits);
        }
    } else if (use_q4) {
        gqa16_wmma_split16_kernel<true>
            <<<split_grid, threads, 0, stream>>>(*args, split_base, splits);
    } else {
        gqa16_wmma_split16_kernel<false>
            <<<split_grid, threads, 0, stream>>>(*args, split_base, splits);
    }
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
        args->tokens > 16U || (args->window > 0U && args->ring_cap < args->window) ||
        (args->prefix_len > 0U &&
         (args->ring_cap > 0U || args->k_pfx == nullptr || args->v_pfx == nullptr))) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(RF_MUSE_OP_HEADS, args->tokens, 1);
    gqa16_f32_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_gqa_prefill(const rf_muse_gqa_prefill_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q16 == nullptr || args->out == nullptr || args->tokens == 0 ||
        (args->window > 0U && args->ring_cap < args->window)) {
        return hipErrorInvalidValue;
    }
    const bool use_q4 = args->k_cache_q4 != nullptr && args->v_cache_q4 != nullptr;
    const bool use_f16 = args->k_cache != nullptr && args->v_cache != nullptr;
    if (!use_q4 && !use_f16) {
        return hipErrorInvalidValue;
    }
    if (!valid_prefix_kv(args->prefix_len, args->ring_cap, use_q4, args->k_pfx, args->v_pfx,
                         args->k_pfx_q4, args->v_pfx_q4)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((args->tokens + 7U) / 8U, gqa_kv_heads, 1);
    if (use_q4) {
        gqa16_wmma_prefill_kernel<true><<<grid, threads, 0, stream>>>(*args);
    } else {
        gqa16_wmma_prefill_kernel<false><<<grid, threads, 0, stream>>>(*args);
    }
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
            kps = ((span + args->max_splits - 1U) / args->max_splits + gqa_kv_tile - 1U) &
                  ~(gqa_kv_tile - 1U);
            splits = (span + kps - 1U) / kps;
        }
        const dim3 split_grid(splits, df_kv_heads, 1);
        dflash_wmma_split_kernel<<<split_grid, df_threads, 0, stream>>>(*args, p_min, kps, splits);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess || splits == 1U) {
            return err;
        }
        const dim3 merge_grid(RF_MUSE_OP_HEADS, args->block, 1);
        dflash_wmma_merge_kernel<<<merge_grid, gqa_dim, 0, stream>>>(
            args->part_o, args->part_m, args->part_l, splits, args->out);
        return hipGetLastError();
    }
    const dim3 grid(RF_MUSE_OP_HEADS, args->block, 1);
    dflash_attn_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

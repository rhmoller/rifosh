// Muse Glimmer elementwise, norm, RoPE, attention-gate and logit kernels (rf_muse_ops.h).

#include "prim/math.h"
#include "prim/norm.h"
#include "prim/reduce.h"
#include "rf_muse_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned hd = RF_MUSE_OP_HEAD_DIM;             // 128
constexpr unsigned n_q = RF_MUSE_OP_HEADS;               // 32
constexpr unsigned n_kv = RF_MUSE_OP_KV_HEADS;           // 2
constexpr unsigned n_df_kv = RF_MUSE_OP_DFLASH_KV_HEADS; // 8

// --- 1. QK-norm + interleaved NORM RoPE + KV cache write (32Q / 2KV, d = 128) ----------------

__device__ inline uint32_t quant_q4_nibble(float v, float inv_sc)
{
    const float q = fminf(fmaxf(rintf(v * inv_sc), -7.0f), 7.0f);
    return static_cast<uint32_t>(static_cast<int32_t>(q) + 8);
}

// Quantizes 128 contiguous elements (4 per lane across 32 lanes) into 72 bytes:
// 16 uint32s of 8 nibbles (bytes 0..63) + 4 FP16 per-32 scales (bytes 64..71).
__device__ inline void store_q4_head(float v0, float v1, float v2, float v3, unsigned lane,
                                     uint8_t *dst)
{
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    m = fmaxf(m, __shfl_xor(m, 1, wave));
    m = fmaxf(m, __shfl_xor(m, 2, wave));
    m = fmaxf(m, __shfl_xor(m, 4, wave));
    const _Float16 sc_h = static_cast<_Float16>(m * (1.0f / 7.0f));
    const float sc_f = static_cast<float>(sc_h);
    const float inv = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
    const uint32_t low4 = quant_q4_nibble(v0, inv) | (quant_q4_nibble(v1, inv) << 8U) |
                          (quant_q4_nibble(v2, inv) << 16U) | (quant_q4_nibble(v3, inv) << 24U);
    const uint32_t peer = __shfl_xor(low4, 1, wave);
    if ((lane & 1U) == 0U) {
        reinterpret_cast<uint32_t *>(dst)[lane >> 1U] = low4 | (peer << 4U);
    }
    if ((lane & 7U) == 0U) {
        reinterpret_cast<_Float16 *>(dst + 64U)[lane >> 3U] = sc_h;
    }
}

// One wave (32 threads) per head: each thread handles 4 elements = 2 adjacent pairs
// (2*p, 2*p+1) for interleaved LLAMA_ROPE_TYPE_NORM!
// Grid: (n_q + n_kv, tokens): blocks 0..31 handle Q heads, blocks 32..33 handle K/V heads.
__global__ __launch_bounds__(wave) void qk_norm_rope_kernel(rf_muse_qk_rope_args a)
{
    const uint32_t tok = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const unsigned lane =
        threadIdx.x; // 0..31 -> 2 pairs per lane: pair0 = 2*lane, pair1 = 2*lane+1
    const uint32_t pos = a.pos0 + tok;
    const bool is_q = blk < n_q;
    const uint32_t h = is_q ? blk : blk - n_q;

    const float *src = is_q ? a.q + (static_cast<size_t>(tok) * n_q + h) * hd
                            : a.k + (static_cast<size_t>(tok) * n_kv + h) * hd;
    const float *nw = is_q ? a.q_norm : a.k_norm;

    // Load 4 elements = 2 rotation pairs:
    //   NORM (GGUF) or Global NoPE (rope_theta <= 0): contiguous 4*lane + 0..3
    //   NeoX (HF SWA): split-half pairs (2*lane, 2*lane+64) and (2*lane+1, 2*lane+65)
    const bool split_half = a.neox_rope && a.rope_theta > 0.0f;
    const unsigned i0 = split_half ? 2U * lane : 4U * lane;
    const unsigned i1 = split_half ? 2U * lane + 64U : 4U * lane + 1U;
    const unsigned i2 = split_half ? 2U * lane + 1U : 4U * lane + 2U;
    const unsigned i3 = split_half ? 2U * lane + 65U : 4U * lane + 3U;
    const float x0 = src[i0];
    const float x1 = src[i1];
    const float x2 = src[i2];
    const float x3 = src[i3];

    pair_sum sq[1] = {{}};
    sq[0] = add_square(sq[0], x0);
    sq[0] = add_square(sq[0], x1);
    sq[0] = add_square(sq[0], x2);
    sq[0] = add_square(sq[0], x3);
    wave_sum_each(sq);
    const float inv = rsqrtf(divide(sq[0], static_cast<float>(hd)) + a.eps);

    float y0 = x0 * inv * nw[i0];
    float y1 = x1 * inv * nw[i1];
    float y2 = x2 * inv * nw[i2];
    float y3 = x3 * inv * nw[i3];

    if (a.rope_theta > 0.0f) {
        const float p_f = static_cast<float>(pos);
        const float inv_d = -2.0f / static_cast<float>(hd);
        const float f0 = powf(a.rope_theta, static_cast<float>(2U * lane) * inv_d);
        const float f1 = powf(a.rope_theta, static_cast<float>(2U * lane + 1U) * inv_d);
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
        const size_t base = (static_cast<size_t>(tok) * n_q + h) * hd;
        if (a.q_f32 != nullptr) {
            a.q_f32[base + i0] = y0;
            a.q_f32[base + i1] = y1;
            a.q_f32[base + i2] = y2;
            a.q_f32[base + i3] = y3;
        }
        if (a.q16 != nullptr) {
            auto *dst16 = reinterpret_cast<_Float16 *>(a.q16) + base;
            dst16[i0] = static_cast<_Float16>(y0 * a.attn_scale);
            dst16[i1] = static_cast<_Float16>(y1 * a.attn_scale);
            dst16[i2] = static_cast<_Float16>(y2 * a.attn_scale);
            dst16[i3] = static_cast<_Float16>(y3 * a.attn_scale);
        }
    } else {
        const size_t kbase = (static_cast<size_t>(tok) * n_kv + h) * hd;
        if (a.k_f32 != nullptr) {
            a.k_f32[kbase + i0] = y0;
            a.k_f32[kbase + i1] = y1;
            a.k_f32[kbase + i2] = y2;
            a.k_f32[kbase + i3] = y3;
        }
        const uint32_t slot = a.ring_cap > 0U ? pos % a.ring_cap : pos - a.kv_offset;
        const float *vs = a.v + kbase;
        if (a.k_cache_q4 != nullptr) {
            const size_t qbase =
                (static_cast<size_t>(slot) * n_kv + h) * RF_MUSE_OP_KV_Q4_HEAD_BYTES;
            store_q4_head(y0, y1, y2, y3, lane, a.k_cache_q4 + qbase);
            store_q4_head(vs[i0], vs[i1], vs[i2], vs[i3], lane, a.v_cache_q4 + qbase);
        } else {
            const size_t cbase = (static_cast<size_t>(slot) * n_kv + h) * hd;
            auto *kd = reinterpret_cast<_Float16 *>(a.k_cache) + cbase;
            kd[i0] = static_cast<_Float16>(y0);
            kd[i1] = static_cast<_Float16>(y1);
            kd[i2] = static_cast<_Float16>(y2);
            kd[i3] = static_cast<_Float16>(y3);

            auto *vd = reinterpret_cast<_Float16 *>(a.v_cache) + cbase;
            vd[i0] = static_cast<_Float16>(vs[i0]);
            vd[i1] = static_cast<_Float16>(vs[i1]);
            vd[i2] = static_cast<_Float16>(vs[i2]);
            vd[i3] = static_cast<_Float16>(vs[i3]);
        }
    }
}

// --- 2. Attention output gate: attn_out * sigmoid(gate) --------------------------------------

__global__ __launch_bounds__(threads) void attn_gate_kernel(const float *__restrict__ attn_out,
                                                            const float *__restrict__ gate,
                                                            uint32_t n, float *__restrict__ y,
                                                            uint16_t *__restrict__ y16)
{
    const uint32_t i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float g = gate[i];
    const float val = attn_out[i] / (1.0f + expf(-g));
    if (y != nullptr) {
        y[i] = val;
    }
    if (y16 != nullptr) {
        reinterpret_cast<_Float16 *>(y16)[i] = static_cast<_Float16>(val);
    }
}

// --- 3. Fused post_norm(1e-8) + resid_add + optional next pre_norm(eps) -> f32 / f16 ---------

// 2-pass streaming with pair_sum: works for any n > 0 with zero scratch and ~18 us at N=6656.
// One workgroup (256 threads) per token.
__global__ __launch_bounds__(threads) void post_add_pre_norm_kernel(rf_muse_post_pre_args a)
{
    const uint32_t tok = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const size_t base = static_cast<size_t>(tok) * a.n;
    const float *sub = a.sub_out + base;
    float *res = a.resid + base;

    // Pass 1: RMS of sub_out (post_norm_eps = 1e-8f)
    pair_sum sq1[1] = {{}};
    for (uint32_t i = tid; i < a.n; i += threads) {
        sq1[0] = add_square(sq1[0], sub[i]);
    }
    group_sum_each(sq1);
    const float inv1 = rsqrtf(divide(sq1[0], static_cast<float>(a.n)) + a.post_eps);

    // Pass 2: apply post_norm, add to resid, accumulate RMS of updated resid
    float *post_o = a.post_out != nullptr ? a.post_out + base : nullptr;
    pair_sum sq2[1] = {{}};
    for (uint32_t i = tid; i < a.n; i += threads) {
        const float p = sub[i] * inv1 * a.post_norm_w[i];
        if (post_o != nullptr) {
            post_o[i] = p;
        }
        const float r = res[i] + p;
        res[i] = r;
        if (a.next_pre_w != nullptr) {
            sq2[0] = add_square(sq2[0], r);
        }
    }
    if (a.next_pre_w == nullptr) {
        return;
    }

    // Pass 3: apply next pre_norm (pre_eps) -> pre_out / pre_out16
    group_sum_each(sq2);
    const float inv2 = rsqrtf(divide(sq2[0], static_cast<float>(a.n)) + a.pre_eps);
    float *pre_o = a.pre_out != nullptr ? a.pre_out + base : nullptr;
    auto *pre_o16 =
        a.pre_out16 != nullptr ? reinterpret_cast<_Float16 *>(a.pre_out16) + base : nullptr;
    for (uint32_t i = tid; i < a.n; i += threads) {
        const float v = res[i] * inv2 * a.next_pre_w[i];
        if (pre_o != nullptr) {
            pre_o[i] = v;
        }
        if (pre_o16 != nullptr) {
            pre_o16[i] = static_cast<_Float16>(v);
        }
    }
}

// --- 4. Logit scaling + optional tanh softcap ------------------------------------------------

__global__ __launch_bounds__(threads) void logit_scale_cap_kernel(float *__restrict__ logits,
                                                                  size_t n, float scale,
                                                                  float softcap)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = logits[i] * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    logits[i] = v;
}

// --- 5. DFlash-2 QK-norm + NeoX RoPE + SWA KV cache write (32Q / 8KV, d = 128) ---------------

// One wave (32 threads) per head: each lane handles 2 NeoX pairs:
//   pair 0: (lane, lane + 64)       with freq idx = lane
//   pair 1: (lane + 32, lane + 96)  with freq idx = lane + 32
__global__ __launch_bounds__(wave) void dflash_qk_rope_kv_kernel(rf_muse_dflash_rope_args a)
{
    const uint32_t tok = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const uint32_t pos = a.pos0 + tok;
    const bool has_q = a.q != nullptr;
    const bool is_q = has_q && blk < n_q;
    const uint32_t h = (has_q && !is_q) ? blk - n_q : blk;

    const float *src = is_q ? a.q + (static_cast<size_t>(tok) * n_q + h) * hd
                            : a.k + (static_cast<size_t>(tok) * n_df_kv + h) * hd;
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
    const float inv = rsqrtf(divide(sq[0], static_cast<float>(hd)) + a.eps);

    float y0 = x0 * inv * (nw != nullptr ? nw[p0] : 1.0f);
    float y1 = x1 * inv * (nw != nullptr ? nw[p0 + 64U] : 1.0f);
    float y2 = x2 * inv * (nw != nullptr ? nw[p1] : 1.0f);
    float y3 = x3 * inv * (nw != nullptr ? nw[p1 + 64U] : 1.0f);

    if (a.rope_theta > 0.0f) {
        const float p_f = static_cast<float>(pos);
        const float inv_d = -2.0f / static_cast<float>(hd);
        const float f0 = powf(a.rope_theta, static_cast<float>(p0) * inv_d);
        const float f1 = powf(a.rope_theta, static_cast<float>(p1) * inv_d);
        const float c0 = cosf(p_f * f0);
        const float s0 = sinf(p_f * f0);
        const float c1 = cosf(p_f * f1);
        const float s1 = sinf(p_f * f1);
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
        float *dst = a.q_out + (static_cast<size_t>(tok) * n_q + h) * hd;
        dst[p0] = y0;
        dst[p0 + 64U] = y1;
        dst[p1] = y2;
        dst[p1 + 64U] = y3;
    } else {
        if (a.k_out != nullptr) {
            float *dst = a.k_out + (static_cast<size_t>(tok) * n_df_kv + h) * hd;
            dst[p0] = y0;
            dst[p0 + 64U] = y1;
            dst[p1] = y2;
            dst[p1 + 64U] = y3;
        }
        if (a.k_cache != nullptr) {
            const uint32_t slot = pos % a.ring_cap;
            const size_t coff = (static_cast<size_t>(slot) * n_df_kv + h) * hd;
            auto *kd = reinterpret_cast<_Float16 *>(a.k_cache) + coff;
            kd[p0] = static_cast<_Float16>(y0);
            kd[p0 + 64U] = static_cast<_Float16>(y1);
            kd[p1] = static_cast<_Float16>(y2);
            kd[p1 + 64U] = static_cast<_Float16>(y3);
            if (a.v != nullptr && a.v_cache != nullptr) {
                const float *vs = a.v + (static_cast<size_t>(tok) * n_df_kv + h) * hd;
                auto *vd = reinterpret_cast<_Float16 *>(a.v_cache) + coff;
                vd[p0] = static_cast<_Float16>(vs[p0]);
                vd[p0 + 64U] = static_cast<_Float16>(vs[p0 + 64U]);
                vd[p1] = static_cast<_Float16>(vs[p1]);
                vd[p1 + 64U] = static_cast<_Float16>(vs[p1 + 64U]);
            }
        }
    }
}

} // namespace

extern "C" hipError_t rf_muse_qk_norm_rope(const rf_muse_qk_rope_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->k == nullptr || args->v == nullptr ||
        args->q_norm == nullptr || args->k_norm == nullptr ||
        (args->q16 == nullptr && args->q_f32 == nullptr) || args->tokens == 0) {
        return hipErrorInvalidValue;
    }
    const bool has_f16 = args->k_cache != nullptr && args->v_cache != nullptr;
    const bool has_q4 =
        args->k_cache_q4 != nullptr && args->v_cache_q4 != nullptr && args->rope_theta <= 0.0f;
    if (!has_f16 && !has_q4) {
        return hipErrorInvalidValue;
    }
    if (args->ring_cap == 0U && args->kv_offset > args->pos0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(n_q + n_kv, args->tokens, 1);
    qk_norm_rope_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_attn_gate(const float *attn_out, const float *gate, uint32_t n,
                                        float *y, uint16_t *y16, hipStream_t stream)
{
    if (attn_out == nullptr || gate == nullptr || (y == nullptr && y16 == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    attn_gate_kernel<<<groups_for(n, threads), threads, 0, stream>>>(attn_out, gate, n, y, y16);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_post_add_pre_norm(const rf_muse_post_pre_args *args,
                                                hipStream_t stream)
{
    if (args == nullptr || args->resid == nullptr || args->sub_out == nullptr ||
        args->post_norm_w == nullptr || args->n == 0 ||
        (args->next_pre_w != nullptr && args->pre_out == nullptr && args->pre_out16 == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0) {
        return hipSuccess;
    }
    post_add_pre_norm_kernel<<<args->tokens, threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_logit_scale_cap(float *logits, size_t n, float scale, float softcap,
                                              hipStream_t stream)
{
    if (logits == nullptr) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    const uint32_t blocks = static_cast<uint32_t>((n + threads - 1U) / threads);
    logit_scale_cap_kernel<<<blocks, threads, 0, stream>>>(logits, n, scale, softcap);
    return hipGetLastError();
}

extern "C" hipError_t rf_muse_dflash_qk_rope_kv(const rf_muse_dflash_rope_args *args,
                                                hipStream_t stream)
{
    if (args == nullptr || args->k == nullptr || args->tokens == 0 ||
        (args->q != nullptr && args->q_out == nullptr) ||
        (args->k_cache != nullptr && args->ring_cap == 0) ||
        (args->k_cache == nullptr && args->k_out == nullptr)) {
        return hipErrorInvalidValue;
    }
    const uint32_t heads = args->q != nullptr ? n_q + n_df_kv : n_df_kv;
    const dim3 grid(heads, args->tokens, 1);
    dflash_qk_rope_kv_kernel<<<grid, wave, 0, stream>>>(*args);
    return hipGetLastError();
}

namespace
{
__global__ __launch_bounds__(256) void gather_rows_kernel(const float *__restrict__ src,
                                                          const float *__restrict__ add,
                                                          const int32_t *__restrict__ idx,
                                                          uint32_t cols, float *__restrict__ out)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256U + threadIdx.x;
    if (c >= cols) {
        return;
    }
    const size_t sr = static_cast<size_t>(idx[r]);
    float v = src[sr * cols + c];
    if (add != nullptr) {
        v += add[sr * cols + c];
    }
    out[static_cast<size_t>(r) * cols + c] = v;
}
} // namespace

extern "C" hipError_t rf_muse_gather_rows(const float *src, const float *add, const int32_t *idx,
                                          uint32_t rows, uint32_t cols, float *out,
                                          hipStream_t stream)
{
    if (src == nullptr || idx == nullptr || out == nullptr || rows == 0 || cols == 0) {
        return hipErrorInvalidValue;
    }
    const dim3 grid((cols + 255U) / 256U, rows, 1);
    gather_rows_kernel<<<grid, 256U, 0, stream>>>(src, add, idx, cols, out);
    return hipGetLastError();
}

namespace
{
__global__ __launch_bounds__(256) void pool_2x2_kernel(const float *__restrict__ src,
                                                       uint32_t grid_w, uint32_t dim,
                                                       float *__restrict__ out)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * 256U + threadIdx.x;
    if (c >= dim) {
        return;
    }
    const uint32_t pw = grid_w / 2U;
    const uint32_t py = r / pw;
    const uint32_t px = r % pw;
    const size_t y0 = static_cast<size_t>(py) * 2U;
    const size_t x0 = static_cast<size_t>(px) * 2U;
    const float s = src[(y0 * grid_w + x0) * dim + c] + src[(y0 * grid_w + (x0 + 1U)) * dim + c] +
                    src[((y0 + 1U) * grid_w + x0) * dim + c] +
                    src[((y0 + 1U) * grid_w + (x0 + 1U)) * dim + c];
    out[static_cast<size_t>(r) * dim + c] = s * 0.25f;
}
} // namespace

extern "C" hipError_t rf_muse_pool_2x2(const float *src, uint32_t grid_w, uint32_t grid_h,
                                       uint32_t dim, float *out, hipStream_t stream)
{
    if (src == nullptr || out == nullptr || grid_w == 0 || grid_h == 0 || (grid_w & 1U) != 0 ||
        (grid_h & 1U) != 0 || dim == 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t out_rows = (grid_w / 2U) * (grid_h / 2U);
    const dim3 grid((dim + 255U) / 256U, out_rows, 1);
    pool_2x2_kernel<<<grid, 256U, 0, stream>>>(src, grid_w, dim, out);
    return hipGetLastError();
}

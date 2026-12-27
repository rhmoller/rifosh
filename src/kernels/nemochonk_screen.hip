// RaBitQ 1+2-bit Walsh-Hadamard rotated LM-head screen for NemoChonk (k == 3072, Q6_K or Q8_0
// weights). Precomputes rotated 1-bit + 2-bit codes once on load (~203 MiB for 262,144 rows), then
// screens 1..RF_BATCH_MAX tokens in ~0.48 ms and computes bit-identical exact Q6_K / Q8_0 logits
// (matching rf_matvec_q6_k_tokens / rf_matvec_q8_0_tokens) for every row within `margin` of each
// token's peak.

#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned scr_threads = 256;
constexpr unsigned scr_waves = scr_threads / wave;
constexpr unsigned scr_cols = 3072;
constexpr unsigned scr_words = scr_cols / 32; // 96 uint32 words per row
constexpr unsigned scr_steps = scr_words / 4; // 24 uint4 steps per row
constexpr unsigned scr_planes = 5;
constexpr int scr_input_max = (1 << (scr_planes - 1)) - 1; // 15
constexpr unsigned scr_shard_blocks = 4;
constexpr unsigned scr_exact_blocks = 256;

// 8.3256 sigma => exp(-z^2 / 2) = 2^-50 per row and input.
constexpr float scr_sigmas = 8.3256f;
constexpr float scr_rounding = 2e-5f;
constexpr float scr_step = 0.996f;

constexpr unsigned q6k_block_bytes = 210;
constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;

__device__ inline uint32_t float_key(float f)
{
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}

__device__ inline float unkey_float(uint32_t k)
{
    return __uint_as_float((k & 0x80000000U) != 0U ? (k & 0x7FFFFFFFU) : ~k);
}

__device__ inline uint32_t hash_word(unsigned r, unsigned i)
{
    uint32_t h = (r * scr_cols + i + 1U) * 0x9E3779B9U;
    h ^= h >> 16;
    h *= 0x85EBCA6BU;
    h ^= h >> 13;
    h *= 0xC2B2AE35U;
    h ^= h >> 16;
    return h;
}

__device__ inline float flip_sign(float v, unsigned r, unsigned i)
{
    const uint32_t sign = hash_word(r, i) & 0x80000000U;
    return __uint_as_float(__float_as_uint(v) ^ sign);
}

__device__ inline int dither_input(float v, unsigned i)
{
    const float u = static_cast<float>(hash_word(2U, i) >> 8) * 0x1p-24f;
    return min(static_cast<int>(floorf(v + u)), scr_input_max);
}

__device__ inline int plane_weight(unsigned b)
{
    return b == scr_planes - 1U ? -(1 << b) : (1 << b);
}

__device__ inline float dequant_q6_k_elem(const uint8_t *row_ptr, unsigned j)
{
    const unsigned b = j >> 8;
    const unsigned r = j & 255U;
    const unsigned half = r >> 7;
    const unsigned q_idx = (r & 127U) >> 5;
    const unsigned l = r & 31U;
    const unsigned is = l >> 4;
    const uint8_t *blk = row_ptr + static_cast<size_t>(b) * q6k_block_bytes;
    const uint8_t *ql = blk + static_cast<size_t>(half) * 64U;
    const uint8_t *qh = blk + 128U + static_cast<size_t>(half) * 32U;
    const auto *sc = reinterpret_cast<const int8_t *>(blk + 192U) + static_cast<size_t>(half) * 8U;
    const float d = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk + 208U));
    const unsigned qh_byte = qh[l];
    unsigned low = 0;
    unsigned hi = 0;
    unsigned sc_idx = is;
    if (q_idx == 0U) {
        low = ql[l] & 0xFU;
        hi = qh_byte & 3U;
    } else if (q_idx == 1U) {
        low = ql[l + 32U] & 0xFU;
        hi = (qh_byte >> 2) & 3U;
        sc_idx = is + 2U;
    } else if (q_idx == 2U) {
        low = ql[l] >> 4;
        hi = (qh_byte >> 4) & 3U;
        sc_idx = is + 4U;
    } else {
        low = ql[l + 32U] >> 4;
        hi = (qh_byte >> 6) & 3U;
        sc_idx = is + 6U;
    }
    const int q = static_cast<int>(low | (hi << 4)) - 32;
    return d * static_cast<float>(sc[sc_idx]) * static_cast<float>(q);
}

__device__ inline float dequant_q8_0_elem(const uint8_t *row_ptr, unsigned j)
{
    const unsigned b = j >> 5;
    const unsigned off = j & 31U;
    const uint8_t *blk = row_ptr + static_cast<size_t>(b) * q8_bytes;
    const float d = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
    const auto q = static_cast<int8_t>(blk[2U + off]);
    return d * static_cast<float>(q);
}

template <class Load>
__device__ __forceinline__ void wht_stage_step(float (&a)[scr_cols], unsigned round, int p,
                                               unsigned tid, Load &load)
{
    constexpr unsigned points = 1024;
    constexpr unsigned thirds = scr_cols / points;
    const unsigned shift = static_cast<unsigned>(p) * 2U;
    const unsigned low_mask = (1U << shift) - 1U;
    const unsigned base_at = ((tid >> shift) << (shift + 2U)) | (tid & low_mask);
    float v[thirds][4];
#pragma unroll
    for (unsigned c = 0; c < thirds; c++) {
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned j = c * points + (base_at | (i << shift));
            if (p == 4) {
                const float raw = round == 0 ? load(j) : a[(j % thirds) * points + j / thirds];
                v[c][i] = flip_sign(raw, round, j);
            } else {
                v[c][i] = a[j];
            }
        }
    }
    if (p == 4 && round > 0) {
        __syncthreads();
    }
#pragma unroll
    for (unsigned c = 0; c < thirds; c++) {
        const float s0 = v[c][0] + v[c][1];
        const float d0 = v[c][0] - v[c][1];
        const float s1 = v[c][2] + v[c][3];
        const float d1 = v[c][2] - v[c][3];
        a[c * points + (base_at | (0U << shift))] = 0.5f * (s0 + s1);
        a[c * points + (base_at | (1U << shift))] = 0.5f * (d0 + d1);
        a[c * points + (base_at | (2U << shift))] = 0.5f * (s0 - s1);
        a[c * points + (base_at | (3U << shift))] = 0.5f * (d0 - d1);
    }
    __syncthreads();
}

// Orthonormal two-round 1024-point Walsh-Hadamard transform on 3072 elements in LDS.
template <class Load> __device__ __forceinline__ void wht_rotate(float (&a)[scr_cols], Load load)
{
    const unsigned tid = threadIdx.x;
#pragma unroll
    for (unsigned round = 0; round < 2; round++) {
#pragma unroll
        for (int p = 4; p >= 0; p--) {
            wht_stage_step(a, round, p, tid, load);
        }
    }
}

__device__ inline void block_sum2(float x, float y, float part[scr_waves][2], float out[2])
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    x = wave_sum(x);
    y = wave_sum(y);
    if (lane == 0) {
        part[w][0] = x;
        part[w][1] = y;
    }
    __syncthreads();
    out[0] = 0.0f;
    out[1] = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < scr_waves; i++) {
        out[0] += part[i][0];
        out[1] += part[i][1];
    }
    __syncthreads();
}

__device__ __forceinline__ void screen_pack_bits(const float (&a)[scr_cols], uint32_t row,
                                                 unsigned tid, float step,
                                                 uint32_t *__restrict__ first,
                                                 uint32_t *__restrict__ second)
{
    if (tid >= scr_words) {
        return;
    }
    uint32_t b1 = 0;
    uint32_t b0 = 0;
#pragma unroll 4
    for (unsigned i = 0; i < 32; i++) {
        const float val = a[32U * tid + i];
        const uint32_t up = val >= 0.0f ? 1U : 0U;
        const uint32_t far = fabsf(val) >= step ? 1U : 0U;
        b1 |= up << i;
        b0 |= (far == up ? 1U : 0U) << i;
    }
    const size_t blk = row / scr_threads;
    first[((blk * scr_steps + tid / 4U) * scr_threads + row % scr_threads) * 4U + tid % 4U] = b1;
    second[static_cast<size_t>(row) * scr_words + tid] = b0;
}

__device__ __forceinline__ void screen_store_scales(uint32_t row, const float s[2],
                                                    const float t[2], float2 *__restrict__ scales,
                                                    uint32_t *__restrict__ peaks)
{
    const bool some = s[0] > 0.0f;
    const float f1 = some ? s[0] / s[1] : 0.0f;
    const float f2 = some ? s[0] / t[0] : 0.0f;
    scales[row] = make_float2(f1, f2);
    if (some) {
        const float n = sqrtf(s[0]);
        const float e1 = fmaxf(static_cast<float>(scr_cols) - s[0] / (f1 * f1), 0.0f);
        const float e2 = fmaxf(t[1] - s[0] / (f2 * f2), 0.0f);
        atomicMax(&peaks[0], __float_as_uint(sqrtf(e1)));
        atomicMax(&peaks[1], __float_as_uint(sqrtf(e2)));
        atomicMax(&peaks[2], __float_as_uint(n / f1));
        atomicMax(&peaks[3], __float_as_uint(n / f2));
    }
    if (!(s[0] < 1e30f) || (some && s[0] < 1e-30f)) {
        atomicMax(&peaks[0], 0x7F800000U);
    }
}

template <bool is_q6_k>
__global__ __launch_bounds__(scr_threads) void screen_build_kernel(
    const uint8_t *__restrict__ weights, uint32_t *__restrict__ first,
    uint32_t *__restrict__ second, float2 *__restrict__ scales, uint32_t *__restrict__ peaks)
{
    __shared__ float a[scr_cols];
    __shared__ float part[scr_waves][2];
    const uint32_t row = blockIdx.x;
    const unsigned tid = threadIdx.x;
    constexpr size_t row_bytes = is_q6_k ? static_cast<size_t>(scr_cols / 256) * q6k_block_bytes
                                         : static_cast<size_t>(scr_cols / q8_block) * q8_bytes;
    const uint8_t *row_ptr = weights + static_cast<size_t>(row) * row_bytes;

    wht_rotate(a, [&](unsigned j) {
        return is_q6_k ? dequant_q6_k_elem(row_ptr, j) : dequant_q8_0_elem(row_ptr, j);
    });

    float sq = 0.0f;
    float l1 = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < scr_cols; i += scr_threads) {
        sq = fmaf(a[i], a[i], sq);
        l1 += fabsf(a[i]);
    }
    float s[2];
    block_sum2(sq, l1, part, s);

    const float step = scr_step * sqrtf(s[0] / static_cast<float>(scr_cols));
    float dot = 0.0f;
    float codes = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < scr_cols; i += scr_threads) {
        const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
        dot = fmaf(m, fabsf(a[i]), dot);
        codes += m * m;
    }
    float t[2];
    block_sum2(dot, codes, part, t);

    screen_pack_bits(a, row, tid, step, first, second);
    if (tid == 0) {
        screen_store_scales(row, s, t, scales, peaks);
    }
}

struct screen_query {
    uint32_t planes[scr_steps][scr_planes][4];
    float delta;
    int sum;
    float add[2];
};

struct screen_scratch {
    screen_query query[RF_BATCH_MAX];
    uint32_t lmax[RF_BATCH_MAX];
    int32_t count;
    int32_t pad[15];
};

static_assert(sizeof(screen_scratch) <= 32768U);

__global__
__launch_bounds__(scr_threads) void screen_prepare_kernel(const float *__restrict__ x, float4 slack,
                                                          screen_scratch *__restrict__ sc)
{
    __shared__ float a[scr_cols];
    __shared__ float part[scr_waves][2];
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % wave;
    const unsigned w = tid / wave;
    const float *in = x + static_cast<size_t>(t) * scr_cols;

    wht_rotate(a, [&](unsigned j) { return in[j]; });

    float top = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < scr_cols; i += scr_threads) {
        top = fmaxf(top, fabsf(a[i]));
    }
    for (unsigned o = 16; o > 0; o >>= 1) {
        top = fmaxf(top, __shfl_xor(top, static_cast<int>(o), static_cast<int>(wave)));
    }
    if (lane == 0) {
        part[w][0] = top;
    }
    __syncthreads();
    top = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < scr_waves; i++) {
        top = fmaxf(top, part[i][0]);
    }
    __syncthreads();

    const float delta = top / static_cast<float>(scr_input_max);
    const float inv = delta > 0.0f ? 1.0f / delta : 0.0f;
    int sum = 0;
    float sq = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < scr_cols; i += scr_threads) {
        sum += dither_input(a[i] * inv, i);
        sq = fmaf(a[i], a[i], sq);
    }
    for (unsigned o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor(sum, static_cast<int>(o), static_cast<int>(wave));
    }
    sq = wave_sum(sq);
    if (lane == 0) {
        part[w][0] = __int_as_float(sum);
        part[w][1] = sq;
    }
    __syncthreads();

    screen_query &q = sc->query[t];
    if (tid < scr_words) {
        uint32_t pl[scr_planes] = {};
#pragma unroll 4
        for (unsigned i = 0; i < 32; i++) {
            const int kv = dither_input(a[32U * tid + i] * inv, 32U * tid + i);
            const auto ku = static_cast<uint32_t>(kv);
#pragma unroll
            for (unsigned b = 0; b < scr_planes; b++) {
                pl[b] |= ((ku >> b) & 1U) << i;
            }
        }
#pragma unroll
        for (unsigned b = 0; b < scr_planes; b++) {
            q.planes[tid / 4U][b][tid % 4U] = pl[b];
        }
    }
    if (tid == 0) {
        int tot_sum = 0;
        float tot_sq = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < scr_waves; i++) {
            tot_sum += __float_as_int(part[i][0]);
            tot_sq += part[i][1];
        }
        const float norm = sqrtf(tot_sq);
        q.delta = delta;
        q.sum = tot_sum;
        const auto bound_add = [&](float err, float scaled) {
            const float code = err * norm / sqrtf(static_cast<float>(scr_cols - 1U));
            const float inp = 0.5f * delta * sqrtf(err * err + scaled * scaled);
            return scr_sigmas * sqrtf(code * code + inp * inp) + scr_rounding * scaled * norm;
        };
        q.add[0] = bound_add(slack.x, slack.z);
        q.add[1] = bound_add(slack.y, slack.w);
        sc->lmax[t] = float_key(-INFINITY);
        if (t == 0) {
            sc->count = 0;
        }
    }
}

__device__ __forceinline__ int count_bits(uint32_t x, uint32_t plane, int n)
{
    uint32_t both;
    const auto sp = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(plane)));
    asm("v_and_b32_e32 %1, %2, %3\n\tv_bcnt_u32_b32 %0, %1, %0"
        : "+v"(n), "=&v"(both)
        : "s"(sp), "v"(x));
    return n;
}

template <unsigned T, unsigned Chunk>
__device__ __forceinline__ void screen_pass1_chunk(const uint4 *__restrict__ at, unsigned from,
                                                   const screen_scratch *__restrict__ sc,
                                                   int (&cnt)[T][scr_planes])
{
    uint4 c[Chunk];
#pragma unroll
    for (unsigned j = 0; j < Chunk; j++) {
        c[j] = at[static_cast<size_t>(from + j) * scr_threads];
    }
#pragma unroll
    for (unsigned j = 0; j < Chunk; j++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const uint32_t (*pl)[4] = sc->query[t].planes[from + j];
#pragma unroll
            for (unsigned b = 0; b < scr_planes; b++) {
                int n = cnt[t][b];
                n = count_bits(c[j].x, pl[b][0], n);
                n = count_bits(c[j].y, pl[b][1], n);
                n = count_bits(c[j].z, pl[b][2], n);
                n = count_bits(c[j].w, pl[b][3], n);
                cnt[t][b] = n;
            }
        }
    }
}

__device__ __forceinline__ float2 screen_wave_argmax(float v, unsigned vi)
{
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, static_cast<int>(o), static_cast<int>(wave));
        const unsigned oi = __shfl_xor(vi, static_cast<int>(o), static_cast<int>(wave));
        if (ov > v || (ov == v && oi < vi)) {
            v = ov;
            vi = oi;
        }
    }
    return make_float2(v, __int_as_float(static_cast<int>(vi)));
}

template <unsigned T>
__global__ __launch_bounds__(scr_threads) void screen_pass1_kernel(
    const uint4 *__restrict__ first, const float2 *__restrict__ scales, float *__restrict__ logits,
    uint32_t rows, const screen_scratch *__restrict__ sc, int2 *__restrict__ best)
{
    __shared__ float2 top[scr_waves][T];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const uint32_t row = blockIdx.x * scr_threads + threadIdx.x;
    const uint4 *at =
        first + static_cast<size_t>(blockIdx.x) * scr_steps * scr_threads + threadIdx.x;
    const float f = scales[row].x;

    constexpr unsigned chunk = T <= 3 ? 12U : 8U;
    static_assert(scr_steps % chunk == 0U);
    int cnt[T][scr_planes] = {};
#pragma nounroll
    for (unsigned from = 0; from < scr_steps; from += chunk) {
        screen_pass1_chunk<T, chunk>(at, from, sc, cnt);
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        int s = -sc->query[t].sum;
#pragma unroll
        for (unsigned b = 0; b < scr_planes; b++) {
            s += 2 * plane_weight(b) * cnt[t][b];
        }
        const float dot = sc->query[t].delta * static_cast<float>(s);
        logits[static_cast<size_t>(t) * rows + row] = f * (dot + sc->query[t].add[0]);
        const float2 best_w = screen_wave_argmax(f * dot, row);
        if (lane == 0) {
            top[w][t] = best_w;
        }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        const unsigned t = threadIdx.x;
        float2 v = top[0][t];
        for (unsigned i = 1; i < scr_waves; i++) {
            if (top[i][t].x > v.x) {
                v = top[i][t];
            }
        }
        best[static_cast<size_t>(t) * gridDim.x + blockIdx.x] =
            make_int2(__float_as_int(v.x), __float_as_int(v.y));
    }
}

// Bit-identical to matvec_q6_k_kernel<1, false> (src/kernels/ops.hip).
__device__ inline float exact_logit_q6_k(const uint8_t *__restrict__ weights, uint32_t row,
                                         const float *__restrict__ x, unsigned lane)
{
    constexpr uint32_t blocks = scr_cols / 256U;
    q6_k_global *blk[1];
    q6_k_rows_start<1>(weights, row, row + 1U, blocks, blk);
    const float *in = x;
    float acc[1][1] = {};
    for (uint32_t b = 0; b < blocks; b++) {
        float d[1];
        q6_k_scales_d<1>(blk, d);
#pragma unroll
        for (unsigned n = 0; n < 2; n++) {
            int q[1][4];
            q6_k_scales *sc[1];
            sc[0] = q6_k_half(blk[0], n, lane, q[0]);
            q6_k_half_dots<1, 1>(d, q, sc, in, scr_cols, n, lane, acc);
        }
        q6_k_next<1>(blk);
        in += 256U;
    }
    return wave_sum(acc[0][0]);
}

// Bit-identical to q8_0_group<1> (src/kernels/ops.hip).
__device__ inline float exact_logit_q8_0(const uint8_t *__restrict__ weights, uint32_t row,
                                         const float *__restrict__ x, unsigned lane)
{
    constexpr uint32_t blocks = scr_cols / q8_block;
    const uint8_t *wr = weights + static_cast<size_t>(row) * blocks * q8_bytes;
    const unsigned sub = lane % 8U;
    float acc = 0.0f;
    for (uint32_t b = lane / 8U; b < blocks; b += 4U) {
        const uint8_t *blk = wr + static_cast<size_t>(b) * q8_bytes;
        const float d = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
        const auto *qs =
            reinterpret_cast<const uint16_t *>(blk + 2U + static_cast<size_t>(4) * sub);
        const uint16_t q01 = qs[0];
        const uint16_t q23 = qs[1];
        const auto w0 = static_cast<float>(static_cast<int8_t>(q01 & 0xFFU));
        const auto w1 = static_cast<float>(static_cast<int8_t>(q01 >> 8));
        const auto w2 = static_cast<float>(static_cast<int8_t>(q23 & 0xFFU));
        const auto w3 = static_cast<float>(static_cast<int8_t>(q23 >> 8));
        const size_t e = static_cast<size_t>(b) * q8_block + static_cast<size_t>(4) * sub;
        const float4 xv = *reinterpret_cast<const float4 *>(x + e);
        acc += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
    }
    return wave_sum(acc);
}

template <bool is_q6_k>
__device__ inline float exact_logit(const uint8_t *__restrict__ weights, uint32_t row,
                                    const float *__restrict__ x, unsigned lane)
{
    return is_q6_k ? exact_logit_q6_k(weights, row, x, lane)
                   : exact_logit_q8_0(weights, row, x, lane);
}

template <bool is_q6_k>
__global__ __launch_bounds__(scr_threads) void screen_peak_kernel(
    const uint8_t *__restrict__ weights, const float *__restrict__ x, const int2 *__restrict__ best,
    uint32_t blocks, screen_scratch *__restrict__ sc)
{
    const unsigned t = blockIdx.y;
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const uint32_t shard = blockIdx.x * scr_waves + w;
    const uint32_t b0 = shard * scr_shard_blocks;
    if (b0 >= blocks) {
        return;
    }
    int2 e = make_int2(__float_as_int(-INFINITY), -1);
    if (b0 + lane < blocks && lane < scr_shard_blocks) {
        e = best[static_cast<size_t>(t) * blocks + b0 + lane];
    }
    float v = e.y >= 0 ? __int_as_float(e.x) : -INFINITY;
    int vi = e.y;
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, static_cast<int>(o), static_cast<int>(wave));
        const int oi = __shfl_xor(vi, static_cast<int>(o), static_cast<int>(wave));
        if (oi >= 0 && (vi < 0 || ov > v || (ov == v && oi < vi))) {
            v = ov;
            vi = oi;
        }
    }
    if (vi < 0) {
        return;
    }
    const float exact = exact_logit<is_q6_k>(weights, static_cast<uint32_t>(vi),
                                             x + static_cast<size_t>(t) * scr_cols, lane);
    if (lane == 0 && !isnan(exact)) {
        atomicMax(&sc->lmax[t], float_key(exact));
    }
}

__device__ inline float pruned_sentinel(float thresh, float margin)
{
    return (margin < 0.0f && isfinite(thresh)) ? fminf(-1e30f, thresh - 100.0f) : -INFINITY;
}

__global__ __launch_bounds__(scr_threads) void screen_select_kernel(uint32_t rows,
                                                                    float *__restrict__ logits,
                                                                    screen_scratch *__restrict__ sc,
                                                                    int32_t *__restrict__ list,
                                                                    float margin)
{
    const unsigned lane = threadIdx.x % wave;
    const uint32_t i = blockIdx.x * scr_threads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const float thresh = unkey_float(sc->lmax[t]) + margin;
    float *p = logits + static_cast<size_t>(t) * rows + i;
    const bool keep = i < rows && *p >= thresh;
    if (i < rows && !keep) {
        *p = pruned_sentinel(thresh, margin);
    }
    const uint64_t mask = static_cast<uint64_t>(__ballot(keep)) & 0xFFFFFFFFULL;
    if (mask == 0ULL) {
        return;
    }
    int32_t at = 0;
    if (lane == 0) {
        at = atomicAdd(&sc->count, static_cast<int32_t>(__popcll(mask)));
    }
    at = __builtin_amdgcn_readfirstlane(__shfl(at, 0, static_cast<int>(wave)));
    if (keep) {
        const uint64_t below = mask & ((1ULL << lane) - 1ULL);
        list[at + static_cast<int32_t>(__popcll(below))] = static_cast<int32_t>(t * rows + i);
    }
}

template <bool is_q6_k>
__global__ __launch_bounds__(scr_threads) void screen_exact_kernel(
    const uint8_t *__restrict__ weights, uint32_t rows, const uint32_t *__restrict__ second,
    const float2 *__restrict__ scales, const float *__restrict__ x, float *__restrict__ logits,
    const screen_scratch *__restrict__ sc, const int32_t *__restrict__ list, float margin)
{
    constexpr unsigned lane_words = scr_words / wave; // 3
    const unsigned lane = threadIdx.x % wave;
    const unsigned total_waves = gridDim.x * scr_waves;
    const int32_t m = sc->count;
    int32_t held = -1;
    uint32_t pl[lane_words][scr_planes];

    for (int32_t j = static_cast<int32_t>(blockIdx.x * scr_waves + threadIdx.x / wave); j < m;
         j += static_cast<int32_t>(total_waves)) {
        const auto code = static_cast<uint32_t>(list[j]);
        const uint32_t t = code / rows;
        const uint32_t row = code % rows;
        const screen_query &q = sc->query[t];
        if (static_cast<int32_t>(t) != held) {
#pragma unroll
            for (unsigned i = 0; i < lane_words; i++) {
                const unsigned w = lane + wave * i;
#pragma unroll
                for (unsigned b = 0; b < scr_planes; b++) {
                    pl[i][b] = q.planes[w / 4U][b][w % 4U];
                }
            }
            held = static_cast<int32_t>(t);
        }
        int s = 0;
        const uint32_t *bits = second + static_cast<size_t>(row) * scr_words;
#pragma unroll
        for (unsigned i = 0; i < lane_words; i++) {
            const uint32_t c = bits[lane + wave * i];
#pragma unroll
            for (unsigned b = 0; b < scr_planes; b++) {
                s += plane_weight(b) * static_cast<int>(__popc(c & pl[i][b]));
            }
        }
        for (unsigned o = 16; o > 0; o >>= 1) {
            s += __shfl_xor(s, static_cast<int>(o), static_cast<int>(wave));
        }
        s = 2 * s - q.sum;
        float *out = logits + static_cast<size_t>(t) * rows + row;
        const float2 f = scales[row];
        const float one = f.x > 0.0f ? *out / f.x - q.add[0] : 0.0f;
        const float bound = f.y * (2.0f * one + q.delta * static_cast<float>(s) + q.add[1]);
        const float thresh = unkey_float(sc->lmax[t]) + margin;
        float v = pruned_sentinel(thresh, margin);
        if (__builtin_amdgcn_readfirstlane(bound >= thresh ? 1 : 0) != 0) {
            v = exact_logit<is_q6_k>(weights, row, x + static_cast<size_t>(t) * scr_cols, lane);
        }
        if (lane == 0) {
            *out = v;
        }
    }
}

template <unsigned T>
void launch_pass1(const uint4 *first, const float2 *scales, float *logits, uint32_t rows,
                  const screen_scratch *sc, int2 *best, uint32_t blocks, hipStream_t stream)
{
    screen_pass1_kernel<T>
        <<<blocks, scr_threads, 0, stream>>>(first, scales, logits, rows, sc, best);
}

void dispatch_pass1(uint32_t tokens, const uint4 *first, const float2 *scales, float *logits,
                    uint32_t rows, const screen_scratch *sc, int2 *best, uint32_t blocks,
                    hipStream_t stream)
{
    switch (tokens) {
    case 1:
        launch_pass1<1>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 2:
        launch_pass1<2>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 3:
        launch_pass1<3>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 4:
        launch_pass1<4>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 5:
        launch_pass1<5>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 6:
        launch_pass1<6>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    case 7:
        launch_pass1<7>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    default:
        launch_pass1<8>(first, scales, logits, rows, sc, best, blocks, stream);
        break;
    }
}

} // namespace

extern "C" hipError_t rf_nemochonk_screen_build(enum rf_qtype type, const uint8_t *weights,
                                                uint32_t rows, uint32_t k, void *storage,
                                                struct rf_nemochonk_screen *out, hipStream_t stream)
{
    if (weights == nullptr || storage == nullptr || out == nullptr || k != scr_cols || rows == 0 ||
        rows % scr_threads != 0 || (type != RF_Q6_K && type != RF_Q8_0)) {
        return hipErrorInvalidValue;
    }
    const size_t n = rows;
    auto *first = static_cast<uint32_t *>(storage);
    auto *second = first + n * scr_words;
    auto *scales = reinterpret_cast<float2 *>(second + n * scr_words);

    uint32_t *peaks = nullptr;
    hipError_t err = hipMalloc(reinterpret_cast<void **>(&peaks), 4U * sizeof(uint32_t));
    if (err != hipSuccess) {
        return err;
    }
    err = hipMemsetAsync(peaks, 0, 4U * sizeof(uint32_t), stream);
    if (err == hipSuccess) {
        if (type == RF_Q6_K) {
            screen_build_kernel<true>
                <<<rows, scr_threads, 0, stream>>>(weights, first, second, scales, peaks);
        } else {
            screen_build_kernel<false>
                <<<rows, scr_threads, 0, stream>>>(weights, first, second, scales, peaks);
        }
        err = hipGetLastError();
    }
    float host_peaks[4] = {};
    if (err == hipSuccess) {
        err = hipMemcpyAsync(host_peaks, peaks, sizeof host_peaks, hipMemcpyDeviceToHost, stream);
    }
    if (err == hipSuccess) {
        err = hipStreamSynchronize(stream);
    }
    (void)hipFree(peaks);
    if (err != hipSuccess) {
        return err;
    }
    if (!std::isfinite(host_peaks[0])) {
        *out = {};
        return hipErrorInvalidValue;
    }
    out->first = first;
    out->second = second;
    out->scales = reinterpret_cast<const float *>(scales);
    for (int i = 0; i < 4; i++) {
        out->slack[i] = host_peaks[i];
    }
    out->rows = rows;
    out->k = k;
    return hipSuccess;
}

extern "C" hipError_t rf_nemochonk_screen_head(enum rf_qtype type, const uint8_t *weights,
                                               const struct rf_nemochonk_screen *screen,
                                               const float *x, uint32_t tokens, float margin,
                                               void *scratch, float *logits, hipStream_t stream)
{
    if (weights == nullptr || screen == nullptr || screen->first == nullptr ||
        screen->second == nullptr || screen->scales == nullptr || x == nullptr ||
        scratch == nullptr || logits == nullptr || screen->k != scr_cols || screen->rows == 0 ||
        screen->rows % scr_threads != 0 || tokens == 0 || tokens > RF_BATCH_MAX ||
        !std::isfinite(margin) || (type != RF_Q6_K && type != RF_Q8_0) ||
        reinterpret_cast<uintptr_t>(x) % 16U != 0U) {
        return hipErrorInvalidValue;
    }
    auto *sc = static_cast<screen_scratch *>(scratch);
    auto *list = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(scratch) + 32768U);
    auto *best = reinterpret_cast<int2 *>(list + static_cast<size_t>(screen->rows) * RF_BATCH_MAX);
    const uint32_t blocks = screen->rows / scr_threads;
    const float4 slack =
        make_float4(screen->slack[0], screen->slack[1], screen->slack[2], screen->slack[3]);
    const auto *first4 = reinterpret_cast<const uint4 *>(screen->first);
    const auto *scales2 = reinterpret_cast<const float2 *>(screen->scales);

    screen_prepare_kernel<<<tokens, scr_threads, 0, stream>>>(x, slack, sc);
    dispatch_pass1(tokens, first4, scales2, logits, screen->rows, sc, best, blocks, stream);

    const uint32_t shards = groups_for(blocks, scr_shard_blocks);
    const dim3 peak_grid(groups_for(shards, scr_waves), tokens);
    if (type == RF_Q6_K) {
        screen_peak_kernel<true>
            <<<peak_grid, scr_threads, 0, stream>>>(weights, x, best, blocks, sc);
    } else {
        screen_peak_kernel<false>
            <<<peak_grid, scr_threads, 0, stream>>>(weights, x, best, blocks, sc);
    }
    screen_select_kernel<<<dim3(blocks, tokens), scr_threads, 0, stream>>>(screen->rows, logits, sc,
                                                                           list, margin);
    if (type == RF_Q6_K) {
        screen_exact_kernel<true><<<scr_exact_blocks, scr_threads, 0, stream>>>(
            weights, screen->rows, screen->second, scales2, x, logits, sc, list, margin);
    } else {
        screen_exact_kernel<false><<<scr_exact_blocks, scr_threads, 0, stream>>>(
            weights, screen->rows, screen->second, scales2, x, logits, sc, list, margin);
    }
    return hipGetLastError();
}

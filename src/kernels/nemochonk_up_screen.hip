// RaBitQ 1+2-bit Walsh-Hadamard pre-ReLU^2 screen for NemoChonk's MXFP4 routed up_exps
// (k == 768, rows a multiple of 256).
//
// Pass 1 streams a 128-bit coalesced 1-bit rotated sketch over all rows (skipping ~60% of rows
// immediately and compacting survivors via one workgroup-level atomic). Pass 2 refines survivors
// with a 2-bit code and evaluates exact raw MXFP4 + clamped ReLU^2 only on the ~15% of rows whose
// upper bound exceeds `tau`, with zero LDS so CU occupancy stays maximal across T = 1..RF_BATCH_MAX
// while `x` and `hdr->query` stay hot in the 32 KB per-CU L0 vector cache. Grouped speculative
// verify (T = 2..RF_BATCH_MAX) shares Pass 1 reads across all picks hitting the same expert and
// emits consecutive items per expert so L2 absorbs Pass 2 reuse, producing 0-ULP bit-identical
// outputs to T = 1.

#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_kernels.h"
#include "rf_nemochonk_ops.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned up_k = 768;
constexpr unsigned up_blocks = up_k / 32U;   // 24
constexpr unsigned up_words = up_k / 32U;    // 24 uint32s = 768 bits
constexpr unsigned up_steps = up_words / 4U; // 6 uint4 steps
constexpr unsigned up_mxfp4_bytes = 17;
constexpr unsigned up_row_bytes = up_blocks * up_mxfp4_bytes; // 408 (multiple of 8)
constexpr unsigned up_row_u32 = up_row_bytes / 4U;            // 102
constexpr unsigned scr_threads = 256;
constexpr unsigned scr_waves = scr_threads / wave; // 8
constexpr unsigned scr_planes = 4; // symmetric 4-bit quantization in [-7..+7] (+7 offset)
constexpr float scr_step = 0.9957f;
constexpr size_t up_header_bytes = 8192U;

struct up_scales {
    uint16_t f1;
    uint16_t f2;
    uint16_t e1;
    uint16_t e2;
};

struct up_query {
    uint32_t planes[up_steps][scr_planes][4];
    float delta;
    int sum;
    float norm;
    uint32_t pad;
};

struct up_scratch_header {
    up_query query[RF_NEMOCHONK_BATCH_MAX];
    uint32_t count1;
    uint32_t pad[15];
};

static_assert(sizeof(up_scratch_header) <= up_header_bytes);

struct q1_item {
    uint32_t pick;
    uint32_t row;
    uint32_t exp_i;
    int32_t s1;
};

static_assert(sizeof(q1_item) == 16U);

__device__ __forceinline__ float flip_sign(float x, unsigned round, unsigned j)
{
    const uint32_t h = (round * 0x9E3779B9U + j * 0x85EBCA6BU) * 0xC2B2AE35U;
    return (h >> 31) != 0U ? -x : x;
}

__device__ __forceinline__ float dot_i8x4(uint32_t b4, float4 x)
{
    float s = static_cast<float>(static_cast<int8_t>(b4 & 0xFFU)) * x.x;
    s = fmaf(static_cast<float>(static_cast<int8_t>((b4 >> 8) & 0xFFU)), x.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>((b4 >> 16) & 0xFFU)), x.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(b4 >> 24)), x.w, s);
    return s;
}

__device__ __forceinline__ float reduce8(float v)
{
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
}

__device__ __forceinline__ int reduce8_i(int v)
{
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    return v;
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

__device__ __forceinline__ float clamped_relu2(float v, float limit, float inv_limit)
{
    if (v <= 0.0f) {
        return 0.0f;
    }
    const float c = limit * tanhf(v * inv_limit);
    return c * c;
}

template <class Load>
__device__ __forceinline__ void wht768_stage(float (&a)[up_k], unsigned round, int p, unsigned tid,
                                             Load &load)
{
    constexpr unsigned points = 256;
    constexpr unsigned thirds = 3;
    const unsigned shift = static_cast<unsigned>(p) * 2U;
    const unsigned low_mask = (1U << shift) - 1U;
    const unsigned base_at = ((tid >> shift) << (shift + 2U)) | (tid & low_mask);
    float v[thirds][4];
#pragma unroll
    for (unsigned c = 0; c < thirds; c++) {
#pragma unroll
        for (unsigned i = 0; i < 4U; i++) {
            const unsigned j = c * points + (base_at | (i << shift));
            if (p == 3) {
                const float raw = round == 0 ? load(j) : a[(j % thirds) * points + j / thirds];
                v[c][i] = flip_sign(raw, round, j);
            } else {
                v[c][i] = a[j];
            }
        }
    }
    if (p == 3 && round > 0) {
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

// Orthonormal two-round 3x256 Walsh-Hadamard transform on 768 elements using 64 threads.
template <class Load> __device__ __forceinline__ void wht_768(float (&a)[up_k], Load load)
{
    const unsigned tid = threadIdx.x;
#pragma unroll
    for (unsigned round = 0; round < 2; round++) {
#pragma unroll
        for (int p = 3; p >= 0; p--) {
            wht768_stage(a, round, p, tid, load);
        }
    }
}

__device__ __forceinline__ float dequant_mxfp4_elem(const uint8_t *row_ptr, unsigned j)
{
    const uint8_t *blk = row_ptr + static_cast<size_t>(j / 32U) * up_mxfp4_bytes;
    const unsigned off = j % 32U;
    const uint8_t q = blk[1U + (off & 15U)];
    const uint32_t d = rf_pairs::e2m1_doubled_bytes(off < 16U ? (q & 0x0FU) : (q >> 4));
    return rf_pairs::e8m0_half(blk[0]) * static_cast<float>(static_cast<int8_t>(d & 0xFFU));
}

__device__ __forceinline__ void sum2_64(float x, float y, float part[2][2], float out[2])
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    x = wave_sum(x);
    y = wave_sum(y);
    if (lane == 0U) {
        part[w][0] = x;
        part[w][1] = y;
    }
    __syncthreads();
    out[0] = part[0][0] + part[1][0];
    out[1] = part[0][1] + part[1][1];
    __syncthreads();
}

__device__ __forceinline__ void build_pack_bits(const float (&a)[up_k], uint32_t row, unsigned tid,
                                                float step, uint32_t *__restrict__ e_first,
                                                uint32_t *__restrict__ e_second)
{
    if (tid >= up_words) {
        return;
    }
    uint32_t b1 = 0U;
    uint32_t b0 = 0U;
#pragma unroll 4
    for (unsigned i = 0; i < 32U; i++) {
        const float val = a[32U * tid + i];
        const uint32_t up = val >= 0.0f ? 1U : 0U;
        const uint32_t far = fabsf(val) >= step ? 1U : 0U;
        b1 |= up << i;
        b0 |= (far == up ? 1U : 0U) << i;
    }
    const size_t blk = row / scr_threads;
    e_first[((blk * up_steps + tid / 4U) * scr_threads + row % scr_threads) * 4U + tid % 4U] = b1;
    e_second[static_cast<size_t>(row) * up_words + tid] = b0;
}

__global__ __launch_bounds__(64) void up_screen_build_kernel(const uint8_t *__restrict__ raw,
                                                             size_t expert_stride, uint32_t rows,
                                                             uint32_t *__restrict__ first,
                                                             uint32_t *__restrict__ second,
                                                             up_scales *__restrict__ scales)
{
    __shared__ uint32_t raw_lds[up_row_u32];
    __shared__ float a[up_k];
    __shared__ float part[2][2];
    const uint32_t row = blockIdx.x;
    const uint32_t exp_i = blockIdx.y;
    const unsigned tid = threadIdx.x;
    const uint8_t *row_ptr =
        raw + static_cast<size_t>(exp_i) * expert_stride + static_cast<size_t>(row) * up_row_bytes;

    for (unsigned i = tid; i < up_row_u32; i += 64U) {
        uint32_t word;
        __builtin_memcpy(&word, row_ptr + static_cast<size_t>(i) * 4U, 4);
        raw_lds[i] = word;
    }
    __syncthreads();
    const auto *row_s = reinterpret_cast<const uint8_t *>(raw_lds);
    wht_768(a, [&](unsigned j) { return dequant_mxfp4_elem(row_s, j); });

    float sq = 0.0f;
    float l1 = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < up_k; i += 64U) {
        sq = fmaf(a[i], a[i], sq);
        l1 += fabsf(a[i]);
    }
    float s[2];
    sum2_64(sq, l1, part, s);

    const float step = scr_step * sqrtf(s[0] / static_cast<float>(up_k));
    float dot2 = 0.0f;
    float codes2 = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < up_k; i += 64U) {
        const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
        dot2 = fmaf(m, fabsf(a[i]), dot2);
        codes2 += m * m;
    }
    float t[2];
    sum2_64(dot2, codes2, part, t);

    const size_t exp_words = static_cast<size_t>(exp_i) * rows * up_words;
    build_pack_bits(a, row, tid, step, first + exp_words, second + exp_words);
    if (tid == 0U) {
        const bool some = s[0] > 0.0f;
        const float f1 = some ? s[0] / s[1] : 0.0f;
        const float f2 = some ? s[0] / t[0] : 0.0f;
        const float inv_s = 1.0f / sqrtf(static_cast<float>(up_k - 1U));
        const float e1 =
            some ? sqrtf(fmaxf(f1 * f1 * static_cast<float>(up_k) - s[0], 0.0f)) * inv_s : 0.0f;
        const float e2 = some ? sqrtf(fmaxf(f2 * f2 * t[1] - s[0], 0.0f)) * inv_s : 0.0f;
        scales[static_cast<size_t>(exp_i) * rows + row] = {
            float_to_half_bits(f1), float_to_half_bits(f2), float_to_half_bits(e1),
            float_to_half_bits(e2)};
    }
}

__device__ __forceinline__ int quant_q4(float v)
{
    const int q = __float2int_rn(v);
    if (q < -7) {
        return 0;
    }
    return q > 7 ? 14 : q + 7;
}

__global__ __launch_bounds__(64) void up_prepare_kernel(const float *__restrict__ x,
                                                        up_scratch_header *__restrict__ hdr)
{
    __shared__ float a[up_k];
    __shared__ float part[2][2];
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % wave;
    const unsigned w = tid / wave;
    const float *in = x + static_cast<size_t>(t) * up_k;

    wht_768(a, [&](unsigned j) { return in[j]; });

    float top = 0.0f;
    float sq = 0.0f;
#pragma unroll
    for (unsigned i = tid; i < up_k; i += 64U) {
        top = fmaxf(top, fabsf(a[i]));
        sq = fmaf(a[i], a[i], sq);
    }
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        top = fmaxf(top, __shfl_xor(top, static_cast<int>(o), static_cast<int>(wave)));
    }
    sq = wave_sum(sq);
    if (lane == 0U) {
        part[w][0] = top;
        part[w][1] = sq;
    }
    __syncthreads();
    const float delta = fmaxf(part[0][0], part[1][0]) / 7.0f;
    const float inv = delta > 0.0f ? 1.0f / delta : 0.0f;

    int qsum = 0;
#pragma unroll
    for (unsigned i = tid; i < up_k; i += 64U) {
        qsum += quant_q4(a[i] * inv) - 7;
    }
#pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) {
        qsum += __shfl_xor(qsum, static_cast<int>(o), static_cast<int>(wave));
    }
    if (lane == 0U) {
        part[w][0] = __int_as_float(qsum);
    }
    __syncthreads();

    up_query &q = hdr->query[t];
    if (tid < up_words) {
        uint32_t pl[scr_planes] = {};
#pragma unroll 4
        for (unsigned i = 0; i < 32U; i++) {
            const auto qu = static_cast<uint32_t>(quant_q4(a[32U * tid + i] * inv));
#pragma unroll
            for (unsigned b = 0; b < scr_planes; b++) {
                pl[b] |= ((qu >> b) & 1U) << i;
            }
        }
#pragma unroll
        for (unsigned b = 0; b < scr_planes; b++) {
            q.planes[tid / 4U][b][tid % 4U] = pl[b];
        }
    }
    if (tid == 0U) {
        q.delta = delta;
        q.sum = __float_as_int(part[0][0]) + __float_as_int(part[1][0]);
        q.norm = sqrtf(part[0][1] + part[1][1]);
        if (t == 0U) {
            hdr->count1 = 0U;
        }
    }
}

__device__ __forceinline__ int pass1_score(const uint4 (&c)[up_steps], int pop_c, const up_query &q)
{
    int cnt[scr_planes] = {};
#pragma unroll
    for (unsigned j = 0; j < up_steps; j++) {
        const uint32_t (*pl)[4] = q.planes[j];
#pragma unroll
        for (unsigned b = 0; b < scr_planes; b++) {
            int n = cnt[b];
            n = count_bits(c[j].x, pl[b][0], n);
            n = count_bits(c[j].y, pl[b][1], n);
            n = count_bits(c[j].z, pl[b][2], n);
            n = count_bits(c[j].w, pl[b][3], n);
            cnt[b] = n;
        }
    }
    return -14 * pop_c - q.sum + 2 * (cnt[0] + 2 * cnt[1] + 4 * cnt[2] + 8 * cnt[3]);
}

__device__ __forceinline__ void emit_wg_survivors(bool keep, uint32_t pick, uint32_t row,
                                                  uint32_t exp_i, int32_t s1,
                                                  uint32_t wg_cnt[scr_waves], uint32_t &wg_base,
                                                  q1_item *__restrict__ q1,
                                                  uint32_t *__restrict__ q1_cnt)
{
    const unsigned tid = threadIdx.x;
    const unsigned w = tid / wave;
    const unsigned lane = tid % wave;
    const uint32_t mask = static_cast<uint32_t>(__builtin_amdgcn_ballot_w32(keep));
    if (lane == 0U) {
        wg_cnt[w] = static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();
    if (tid == 0U) {
        uint32_t tot = 0U;
#pragma unroll
        for (unsigned i = 0; i < scr_waves; i++) {
            const uint32_t n = wg_cnt[i];
            wg_cnt[i] = tot;
            tot += n;
        }
        wg_base = tot > 0U ? atomicAdd(q1_cnt, tot) : 0U;
    }
    __syncthreads();
    if (keep) {
        const uint32_t off = static_cast<uint32_t>(__popc(mask & ((1U << lane) - 1U)));
        q1[wg_base + wg_cnt[w] + off] = {pick, row, exp_i, s1};
    }
    __syncthreads();
}

__global__ __launch_bounds__(scr_threads) void up_pass1_single_kernel(
    const uint4 *__restrict__ first, const up_scales *__restrict__ scales, uint32_t rows,
    const int32_t *__restrict__ ids, const up_scratch_header *__restrict__ hdr, float z1, float tau,
    q1_item *__restrict__ q1, uint32_t *__restrict__ q1_cnt, float *__restrict__ y)
{
    __shared__ uint32_t wg_cnt[scr_waves];
    __shared__ uint32_t wg_base;
    const uint32_t pick = blockIdx.y;
    const auto exp_i = static_cast<uint32_t>(ids[pick]);
    const uint32_t row = blockIdx.x * scr_threads + threadIdx.x;
    const size_t blk_count = rows / scr_threads;
    const uint4 *at =
        first + (static_cast<size_t>(exp_i) * blk_count + blockIdx.x) * up_steps * scr_threads +
        threadIdx.x;
    const up_scales sc = scales[static_cast<size_t>(exp_i) * rows + row];
    const float f1 = half_bits_to_float(sc.f1);
    const float e1 = half_bits_to_float(sc.e1);

    uint4 c[up_steps];
    int pop_c = 0;
#pragma unroll
    for (unsigned j = 0; j < up_steps; j++) {
        c[j] = at[static_cast<size_t>(j) * scr_threads];
        pop_c +=
            static_cast<int>(__popc(c[j].x) + __popc(c[j].y) + __popc(c[j].z) + __popc(c[j].w));
    }
    const up_query &q = hdr->query[0];
    const int s1 = pass1_score(c, pop_c, q);
    const float est1 = f1 * q.delta * static_cast<float>(s1);
    const bool keep = (est1 + z1 * e1 * q.norm) > tau;
    if (!keep) {
        y[static_cast<size_t>(pick) * rows + row] = 0.0f;
    }
    emit_wg_survivors(keep, pick, row, exp_i, s1, wg_cnt, wg_base, q1, q1_cnt);
}

// Grouped Pass 1: shares the 1-bit `first` + `scales` load across all picks hitting one expert.
__global__ __launch_bounds__(scr_threads) void up_pass1_grouped_kernel(
    const uint4 *__restrict__ first, const up_scales *__restrict__ scales, uint32_t rows,
    uint32_t n_used, const rf_moe_groups *__restrict__ groups,
    const up_scratch_header *__restrict__ hdr, float z1, float tau, q1_item *__restrict__ q1,
    uint32_t *__restrict__ q1_cnt, float *__restrict__ y)
{
    __shared__ uint32_t wg_cnt[scr_waves];
    __shared__ uint32_t wg_base;
    const uint32_t g = blockIdx.y;
    if (g >= groups->count) {
        return;
    }
    const auto exp_i = static_cast<uint32_t>(groups->expert[g]);
    const uint32_t row = blockIdx.x * scr_threads + threadIdx.x;
    const size_t blk_count = rows / scr_threads;
    const uint4 *at =
        first + (static_cast<size_t>(exp_i) * blk_count + blockIdx.x) * up_steps * scr_threads +
        threadIdx.x;
    const up_scales sc = scales[static_cast<size_t>(exp_i) * rows + row];
    const float f1 = half_bits_to_float(sc.f1);
    const float e1 = half_bits_to_float(sc.e1);

    uint4 c[up_steps];
    int pop_c = 0;
#pragma unroll
    for (unsigned j = 0; j < up_steps; j++) {
        c[j] = at[static_cast<size_t>(j) * scr_threads];
        pop_c +=
            static_cast<int>(__popc(c[j].x) + __popc(c[j].y) + __popc(c[j].z) + __popc(c[j].w));
    }

    uint64_t rem = groups->members[g];
    while (rem != 0ULL) {
        const auto pick = static_cast<uint32_t>(__builtin_ctzll(rem));
        rem &= rem - 1ULL;
        const uint32_t tok = pick / n_used;
        const up_query &q = hdr->query[tok];
        const int s1 = pass1_score(c, pop_c, q);
        const float est1 = f1 * q.delta * static_cast<float>(s1);
        const bool keep = (est1 + z1 * e1 * q.norm) > tau;
        if (!keep) {
            y[static_cast<size_t>(pick) * rows + row] = 0.0f;
        }
        emit_wg_survivors(keep, pick, row, exp_i, s1, wg_cnt, wg_base, q1, q1_cnt);
    }
}

// Wide grouped Pass 1: shares the 1-bit `first` + `scales` load across up to 160 picks (T=1..16).
__global__ __launch_bounds__(scr_threads) void up_pass1_wide_kernel(
    const uint4 *__restrict__ first, const up_scales *__restrict__ scales, uint32_t rows,
    uint32_t n_used, const rf_nemochonk_moe_groups *__restrict__ groups,
    const up_scratch_header *__restrict__ hdr, float z1, float tau, q1_item *__restrict__ q1,
    uint32_t *__restrict__ q1_cnt, float *__restrict__ y)
{
    __shared__ uint32_t wg_cnt[scr_waves];
    __shared__ uint32_t wg_base;
    const uint32_t g = blockIdx.y;
    if (g >= groups->count) {
        return;
    }
    const auto exp_i = static_cast<uint32_t>(groups->expert[g]);
    const uint32_t row = blockIdx.x * scr_threads + threadIdx.x;
    const size_t blk_count = rows / scr_threads;
    const uint4 *at =
        first + (static_cast<size_t>(exp_i) * blk_count + blockIdx.x) * up_steps * scr_threads +
        threadIdx.x;
    const up_scales sc = scales[static_cast<size_t>(exp_i) * rows + row];
    const float f1 = half_bits_to_float(sc.f1);
    const float e1 = half_bits_to_float(sc.e1);

    uint4 c[up_steps];
    int pop_c = 0;
#pragma unroll
    for (unsigned j = 0; j < up_steps; j++) {
        c[j] = at[static_cast<size_t>(j) * scr_threads];
        pop_c +=
            static_cast<int>(__popc(c[j].x) + __popc(c[j].y) + __popc(c[j].z) + __popc(c[j].w));
    }

    for (unsigned w = 0U; w < 3U; w++) {
        uint64_t rem = groups->members[g][w];
        while (rem != 0ULL) {
            const uint32_t pick = w * 64U + static_cast<uint32_t>(__builtin_ctzll(rem));
            rem &= rem - 1ULL;
            const uint32_t tok = pick / n_used;
            const up_query &q = hdr->query[tok];
            const int s1 = pass1_score(c, pop_c, q);
            const float est1 = f1 * q.delta * static_cast<float>(s1);
            const bool keep = (est1 + z1 * e1 * q.norm) > tau;
            if (!keep) {
                y[static_cast<size_t>(pick) * rows + row] = 0.0f;
            }
            emit_wg_survivors(keep, pick, row, exp_i, s1, wg_cnt, wg_base, q1, q1_cnt);
        }
    }
}

__device__ __forceinline__ int refine_2bit_row(const uint32_t *b0p, const up_query &q, unsigned sub)
{
    int s0 = 0;
#pragma unroll
    for (unsigned bi = 0; bi < 3U; bi++) {
        const uint32_t w = sub + 8U * bi;
        const uint32_t word = b0p[w];
        const uint32_t step = w / 4U;
        const uint32_t lane4 = w % 4U;
        const int c0 = static_cast<int>(__popc(word & q.planes[step][0][lane4]));
        const int c1 = static_cast<int>(__popc(word & q.planes[step][1][lane4]));
        const int c2 = static_cast<int>(__popc(word & q.planes[step][2][lane4]));
        const int c3 = static_cast<int>(__popc(word & q.planes[step][3][lane4]));
        s0 += 2 * (c0 + 2 * c1 + 4 * c2 + 8 * c3) - 14 * static_cast<int>(__popc(word));
    }
    return reduce8_i(s0);
}

__device__ __forceinline__ float exact_mxfp4_row(const uint8_t *rp, const float4 *x4, unsigned sub)
{
    float acc = 0.0f;
#pragma nounroll
    for (unsigned bi = 0; bi < 3U; bi++) {
        const uint32_t b = sub + 8U * bi;
        const uint8_t *blk = rp + static_cast<size_t>(b) * up_mxfp4_bytes;
        const float dsc = rf_pairs::e8m0_half(blk[0]);
        float s = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 4U; j++) {
            uint32_t v;
            __builtin_memcpy(&v, blk + 1U + static_cast<size_t>(4U * j), 4);
            s += dot_i8x4(rf_pairs::e2m1_doubled_bytes(v), x4[8U * b + j]);
            s += dot_i8x4(rf_pairs::e2m1_doubled_bytes(v >> 4), x4[8U * b + 4U + j]);
        }
        acc = fmaf(dsc, s, acc);
    }
    return reduce8(acc);
}

// Unified zero-LDS fused Pass 2 (2-bit refine + exact raw MXFP4 + clamped ReLU^2) for
// T = 1..RF_BATCH_MAX. Zero LDS keeps full CU wave occupancy; `x` (3..24 KB) and `hdr->query`
// (0.4..3 KB) stay hot in the per-CU L0/L1 cache.
__global__ __launch_bounds__(256) void up_pass2_fused_kernel(
    const uint32_t *__restrict__ second, const up_scales *__restrict__ scales,
    const uint8_t *__restrict__ raw, size_t expert_stride, uint32_t rows, uint32_t n_used,
    const float *__restrict__ x, const up_scratch_header *__restrict__ hdr,
    const q1_item *__restrict__ q1, float z2, float tau, float limit, float inv_limit,
    float *__restrict__ y)
{
    const auto *x4 = reinterpret_cast<const float4 *>(x);
    const uint32_t total = hdr->count1;
    const unsigned tid = threadIdx.x;
    const unsigned sub = tid % 8U;
    const unsigned row_in_wg = tid / 8U;
    for (uint32_t idx = blockIdx.x * 32U + row_in_wg; idx < total; idx += gridDim.x * 32U) {
        const q1_item item = q1[idx];
        const uint32_t tok = item.pick / n_used;
        const up_query &q = hdr->query[tok];
        const uint32_t *b0p =
            second + (static_cast<size_t>(item.exp_i) * rows + item.row) * up_words;
        const int s0 = refine_2bit_row(b0p, q, sub);
        const up_scales sc = scales[static_cast<size_t>(item.exp_i) * rows + item.row];
        const float est2 =
            half_bits_to_float(sc.f2) * q.delta * static_cast<float>(2 * item.s1 + s0 - q.sum);
        if ((est2 + z2 * half_bits_to_float(sc.e2) * q.norm) <= tau) {
            if (sub == 0U) {
                y[static_cast<size_t>(item.pick) * rows + item.row] = 0.0f;
            }
            continue;
        }
        const uint8_t *rp = raw + static_cast<size_t>(item.exp_i) * expert_stride +
                            static_cast<size_t>(item.row) * up_row_bytes;
        const float exact = exact_mxfp4_row(rp, x4 + static_cast<size_t>(tok) * (up_k / 4U), sub);
        if (sub == 0U) {
            y[static_cast<size_t>(item.pick) * rows + item.row] =
                clamped_relu2(exact, limit, inv_limit);
        }
    }
}

bool valid_args_limits(const rf_nemochonk_up_screen_args *a, uint32_t max_tokens,
                       uint32_t max_picks)
{
    if (a == nullptr || a->raw == nullptr || a->screen == nullptr || a->screen->first == nullptr ||
        a->screen->second == nullptr || a->screen->scales == nullptr || a->x == nullptr ||
        a->scratch == nullptr || a->y == nullptr || a->screen->k != up_k || a->screen->rows == 0 ||
        a->screen->rows > 65535U || a->screen->rows % scr_threads != 0 || a->screen->experts == 0 ||
        a->screen->experts > 65535U || a->tokens == 0 || a->tokens > max_tokens || a->n_used == 0 ||
        a->tokens * a->n_used > max_picks || !(a->relu_limit > 0.0f) || std::isnan(a->z1) ||
        std::isnan(a->z2) || std::isnan(a->tau)) {
        return false;
    }
    const size_t min_stride = static_cast<size_t>(a->screen->rows) * up_row_bytes;
    return a->expert_stride >= min_stride && reinterpret_cast<uintptr_t>(a->x) % 16U == 0U;
}

bool valid_args(const rf_nemochonk_up_screen_args *a)
{
    return valid_args_limits(a, RF_BATCH_MAX, RF_MOE_MAX_PICKS);
}

} // namespace

extern "C" hipError_t rf_nemochonk_up_screen_build(const uint8_t *raw, size_t expert_stride,
                                                   uint32_t experts, uint32_t rows, uint32_t k,
                                                   void *storage,
                                                   struct rf_nemochonk_up_screen *out,
                                                   hipStream_t stream)
{
    if (raw == nullptr || storage == nullptr || out == nullptr || experts == 0 ||
        experts > 65535U || rows == 0 || rows > 65535U || rows % scr_threads != 0 || k != up_k) {
        return hipErrorInvalidValue;
    }
    const size_t min_stride = static_cast<size_t>(rows) * up_row_bytes;
    if (expert_stride < min_stride) {
        return hipErrorInvalidValue;
    }
    const size_t align_mask = 255U;
    const size_t plane_bytes =
        (static_cast<size_t>(experts) * rows * up_words * sizeof(uint32_t) + align_mask) &
        ~align_mask;
    auto *base = static_cast<uint8_t *>(storage);
    auto *first = reinterpret_cast<uint32_t *>(base);
    auto *second = reinterpret_cast<uint32_t *>(base + plane_bytes);
    auto *scales = reinterpret_cast<up_scales *>(base + 2U * plane_bytes);

    const dim3 grid(rows, experts);
    up_screen_build_kernel<<<grid, 64U, 0, stream>>>(raw, expert_stride, rows, first, second,
                                                     scales);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }
    out->first = first;
    out->second = second;
    out->scales = reinterpret_cast<const uint16_t *>(scales);
    out->experts = experts;
    out->rows = rows;
    out->k = k;
    return hipSuccess;
}

extern "C" hipError_t rf_nemochonk_moe_up_screened(const struct rf_nemochonk_up_screen_args *args,
                                                   const int32_t *ids, hipStream_t stream)
{
    if (!valid_args(args) || ids == nullptr || args->tokens != 1U) {
        return hipErrorInvalidValue;
    }
    auto *hdr = static_cast<up_scratch_header *>(args->scratch);
    auto *q1 = reinterpret_cast<q1_item *>(static_cast<uint8_t *>(args->scratch) + up_header_bytes);
    const auto *first4 = reinterpret_cast<const uint4 *>(args->screen->first);
    const auto *scales = reinterpret_cast<const up_scales *>(args->screen->scales);
    const uint32_t rows = args->screen->rows;

    up_prepare_kernel<<<1U, 64U, 0, stream>>>(args->x, hdr);
    const dim3 g1(rows / scr_threads, args->n_used);
    up_pass1_single_kernel<<<g1, scr_threads, 0, stream>>>(first4, scales, rows, ids, hdr, args->z1,
                                                           args->tau, q1, &hdr->count1, args->y);
    up_pass2_fused_kernel<<<160U, 256U, 0, stream>>>(
        args->screen->second, scales, args->raw, args->expert_stride, rows, args->n_used, args->x,
        hdr, q1, args->z2, args->tau, args->relu_limit, 1.0f / args->relu_limit, args->y);
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_moe_up_screened_grouped(const struct rf_nemochonk_up_screen_args *args,
                                     const struct rf_moe_groups *groups, hipStream_t stream)
{
    if (!valid_args(args) || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    auto *hdr = static_cast<up_scratch_header *>(args->scratch);
    auto *q1 = reinterpret_cast<q1_item *>(static_cast<uint8_t *>(args->scratch) + up_header_bytes);
    const auto *first4 = reinterpret_cast<const uint4 *>(args->screen->first);
    const auto *scales = reinterpret_cast<const up_scales *>(args->screen->scales);
    const uint32_t rows = args->screen->rows;
    const uint32_t n_picks = args->tokens * args->n_used;

    up_prepare_kernel<<<args->tokens, 64U, 0, stream>>>(args->x, hdr);
    const dim3 g1(rows / scr_threads, n_picks);
    up_pass1_grouped_kernel<<<g1, scr_threads, 0, stream>>>(first4, scales, rows, args->n_used,
                                                            groups, hdr, args->z1, args->tau, q1,
                                                            &hdr->count1, args->y);
    const uint32_t g2 = args->tokens <= 2U ? 160U : 320U;
    up_pass2_fused_kernel<<<g2, 256U, 0, stream>>>(
        args->screen->second, scales, args->raw, args->expert_stride, rows, args->n_used, args->x,
        hdr, q1, args->z2, args->tau, args->relu_limit, 1.0f / args->relu_limit, args->y);
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_moe_up_screened_wide(const struct rf_nemochonk_up_screen_args *args,
                                  const struct rf_nemochonk_moe_groups *groups, hipStream_t stream)
{
    if (!valid_args_limits(args, RF_NEMOCHONK_BATCH_MAX, RF_NEMOCHONK_MOE_MAX_PICKS) ||
        groups == nullptr) {
        return hipErrorInvalidValue;
    }
    auto *hdr = static_cast<up_scratch_header *>(args->scratch);
    auto *q1 = reinterpret_cast<q1_item *>(static_cast<uint8_t *>(args->scratch) + up_header_bytes);
    const auto *first4 = reinterpret_cast<const uint4 *>(args->screen->first);
    const auto *scales = reinterpret_cast<const up_scales *>(args->screen->scales);
    const uint32_t rows = args->screen->rows;
    const uint32_t n_picks = args->tokens * args->n_used;

    up_prepare_kernel<<<args->tokens, 64U, 0, stream>>>(args->x, hdr);
    const dim3 g1(rows / scr_threads, n_picks);
    up_pass1_wide_kernel<<<g1, scr_threads, 0, stream>>>(first4, scales, rows, args->n_used, groups,
                                                         hdr, args->z1, args->tau, q1, &hdr->count1,
                                                         args->y);
    uint32_t g2 = 480U;
    if (args->tokens <= 2U) {
        g2 = 160U;
    } else if (args->tokens <= 8U) {
        g2 = 320U;
    }
    up_pass2_fused_kernel<<<g2, 256U, 0, stream>>>(
        args->screen->second, scales, args->raw, args->expert_stride, rows, args->n_used, args->x,
        hdr, q1, args->z2, args->tau, args->relu_limit, 1.0f / args->relu_limit, args->y);
    return hipGetLastError();
}

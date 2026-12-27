// Full-vocabulary 1,536-column 1-bit sign shortlist + exact GatherGemv for NemoChonk's MTP
// draft head (k == 3072, Q6_K or Q8_0 output weights). Covers all 262,144 vocabulary tokens in
// ~0.28 ms (for both single-row chain and beam-2 Tree-MTP frontiers) with ~51 MiB of sign codes.

#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace
{

constexpr unsigned sign_dims = RF_NEMOCHONK_SIGN_DIMS; // 1536
constexpr unsigned sign_words = sign_dims / 32U;       // 48
constexpr unsigned sign_groups = sign_dims / 4U;       // 384
constexpr unsigned sign_threads = 1024;
constexpr unsigned sign_waves = sign_threads / wave;    // 32
constexpr unsigned sign_chunk_rows = 2U * sign_threads; // 2048
constexpr unsigned build_threads = 256;
constexpr unsigned build_waves = build_threads / wave; // 8
constexpr unsigned q6k_block_bytes = 210;
constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;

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

template <bool is_q6_k>
__global__ __launch_bounds__(build_threads) void column_energy_kernel(
    const uint8_t *__restrict__ weights, uint32_t rows, uint32_t k, float *__restrict__ energy)
{
    const uint32_t col = blockIdx.x * build_threads + threadIdx.x;
    if (col >= k) {
        return;
    }
    const size_t row_bytes = is_q6_k ? static_cast<size_t>(k / 256U) * q6k_block_bytes
                                     : static_cast<size_t>(k / q8_block) * q8_bytes;
    float e = 0.0f;
    for (uint32_t row = 0; row < rows; row += 16U) {
        const uint8_t *rp = weights + static_cast<size_t>(row) * row_bytes;
        const float v = is_q6_k ? dequant_q6_k_elem(rp, col) : dequant_q8_0_elem(rp, col);
        e = fmaf(v, v, e);
    }
    energy[col] = e;
}

template <bool is_q6_k>
__global__ __launch_bounds__(build_threads) void build_sign_kernel(
    const uint8_t *__restrict__ weights, uint32_t rows, uint32_t k,
    const int32_t *__restrict__ dims, uint32_t *__restrict__ bits, float *__restrict__ scale)
{
    const unsigned lane = threadIdx.x % wave;
    const uint32_t row = blockIdx.x * build_waves + threadIdx.x / wave;
    if (row >= rows) {
        return;
    }
    const size_t row_bytes = is_q6_k ? static_cast<size_t>(k / 256U) * q6k_block_bytes
                                     : static_cast<size_t>(k / q8_block) * q8_bytes;
    const uint8_t *rp = weights + static_cast<size_t>(row) * row_bytes;
    float sum = 0.0f;
    for (unsigned w = lane; w < sign_words; w += wave) {
        uint32_t word = 0U;
        float a = 0.0f;
        for (unsigned i = 0; i < 32U; i++) {
            const auto col = static_cast<unsigned>(dims[w * 32U + i]);
            const float v = is_q6_k ? dequant_q6_k_elem(rp, col) : dequant_q8_0_elem(rp, col);
            word |= (v >= 0.0f ? 1U : 0U) << i;
            a += fabsf(v);
        }
        bits[static_cast<size_t>(w) * rows + row] = word;
        sum += a;
    }
    sum = wave_sum(sum);
    if (lane == 0U) {
        scale[row] = sum / static_cast<float>(sign_dims);
    }
}

__device__ inline void select_chunk_top(float v0, float v1, int32_t r0, int32_t r1, int32_t base,
                                        int32_t n, uint32_t k_per_chunk, float s_v[sign_waves],
                                        int32_t s_i[sign_waves], int32_t &s_pick, int32_t *out_ids)
{
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % wave;
    const unsigned w = tid / wave;
    for (uint32_t r = 0; r < k_per_chunk; r++) {
        float bv = v0;
        int32_t bi = r0;
        if (v1 > bv || (v1 == bv && r1 < bi)) {
            bv = v1;
            bi = r1;
        }
#pragma unroll
        for (unsigned off = wave / 2U; off > 0U; off /= 2U) {
            const float ov = __shfl_xor(bv, static_cast<int>(off), static_cast<int>(wave));
            const int32_t oi = __shfl_xor(bi, static_cast<int>(off), static_cast<int>(wave));
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0U) {
            s_v[w] = bv;
            s_i[w] = bi;
        }
        __syncthreads();
        if (w == 0U) {
            bv = s_v[lane];
            bi = s_i[lane];
#pragma unroll
            for (unsigned off = wave / 2U; off > 0U; off /= 2U) {
                const float ov = __shfl_xor(bv, static_cast<int>(off), static_cast<int>(wave));
                const int32_t oi = __shfl_xor(bi, static_cast<int>(off), static_cast<int>(wave));
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0U) {
                const int32_t pick = bi < n ? bi : base;
                out_ids[r] = pick;
                s_pick = pick;
            }
        }
        __syncthreads();
        const int32_t pick = s_pick;
        if (r0 == pick) {
            v0 = -INFINITY;
        }
        if (r1 == pick) {
            v1 = -INFINITY;
        }
    }
}

// Persistent 1-bit sign scoring and per-chunk top-k selection for Rows (1 or 2) inputs.
// When Rows == 2 (Tree-MTP beam-2 frontier), reads the 50 MiB sign matrix only once for both rows.
template <unsigned Rows>
__global__ __launch_bounds__(sign_threads, 1) void sign_scores_chunk_top_kernel(
    const uint32_t *__restrict__ bits, const float *__restrict__ scale,
    const int32_t *__restrict__ dims, uint32_t rows, uint32_t k, const float *__restrict__ x,
    uint32_t k_per_chunk, uint32_t shortlist_m, int32_t *__restrict__ ids)
{
    __shared__ float lut[Rows][sign_groups * 16U];
    __shared__ float s_v[sign_waves];
    __shared__ int32_t s_i[sign_waves];
    __shared__ int32_t s_pick;

    const unsigned tid = threadIdx.x;
    for (unsigned e = tid; e < sign_groups * 16U; e += sign_threads) {
        const unsigned g = e / 16U;
        const unsigned v = e % 16U;
        const int4 c = reinterpret_cast<const int4 *>(dims)[g];
#pragma unroll
        for (unsigned row_i = 0; row_i < Rows; row_i++) {
            const float *xr = x + static_cast<size_t>(row_i) * k;
            float t = (v & 1U) != 0U ? xr[c.x] : -xr[c.x];
            t += (v & 2U) != 0U ? xr[c.y] : -xr[c.y];
            t += (v & 4U) != 0U ? xr[c.z] : -xr[c.z];
            t += (v & 8U) != 0U ? xr[c.w] : -xr[c.w];
            lut[row_i][e] = t;
        }
    }
    __syncthreads();

    const uint32_t num_chunks = (rows + sign_chunk_rows - 1U) / sign_chunk_rows;
    for (uint32_t chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const uint32_t base = chunk * sign_chunk_rows;
        const uint32_t r0 = base + 2U * tid;
        const uint32_t r1 = r0 + 1U;
        const bool valid0 = r0 < rows;
        const bool valid1 = r1 < rows;
        float acc0[Rows] = {};
        float acc1[Rows] = {};
#pragma unroll 4
        for (unsigned w = 0; w < sign_words; w++) {
            const size_t woff = static_cast<size_t>(w) * rows;
            const uint2 p2 = valid1 ? *reinterpret_cast<const uint2 *>(bits + woff + r0)
                                    : make_uint2(valid0 ? bits[woff + r0] : 0U, 0U);
            const uint32_t word0 = p2.x;
            const uint32_t word1 = p2.y;
#pragma unroll
            for (unsigned row_i = 0; row_i < Rows; row_i++) {
                const float *l = lut[row_i] + static_cast<size_t>(w) * 8U * 16U;
#pragma unroll
                for (unsigned j = 0; j < 8U; j++) {
                    acc0[row_i] += l[j * 16U + ((word0 >> (4U * j)) & 15U)];
                    acc1[row_i] += l[j * 16U + ((word1 >> (4U * j)) & 15U)];
                }
            }
        }
        const float sc0 = valid0 ? scale[r0] : 0.0f;
        const float sc1 = valid1 ? scale[r1] : 0.0f;
#pragma unroll
        for (unsigned row_i = 0; row_i < Rows; row_i++) {
            float v0 = valid0 ? sc0 * acc0[row_i] : -INFINITY;
            float v1 = valid1 ? sc1 * acc1[row_i] : -INFINITY;
            if (isnan(v0)) {
                v0 = -INFINITY;
            }
            if (isnan(v1)) {
                v1 = -INFINITY;
            }
            select_chunk_top(v0, v1, static_cast<int32_t>(r0), static_cast<int32_t>(r1),
                             static_cast<int32_t>(base), static_cast<int32_t>(rows), k_per_chunk,
                             s_v, s_i, s_pick,
                             ids + static_cast<size_t>(row_i) * shortlist_m +
                                 static_cast<size_t>(chunk) * k_per_chunk);
        }
    }
}

__device__ inline float exact_logit_q6_k(const uint8_t *__restrict__ weights, uint32_t row,
                                         uint32_t k, const float *__restrict__ x, unsigned lane)
{
    const uint32_t blocks = k / 256U;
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
            q6_k_half_dots<1, 1>(d, q, sc, in, k, n, lane, acc);
        }
        q6_k_next<1>(blk);
        in += 256U;
    }
    return wave_sum(acc[0][0]);
}

__device__ inline float exact_logit_q8_0(const uint8_t *__restrict__ weights, uint32_t row,
                                         uint32_t k, const float *__restrict__ x, unsigned lane)
{
    const uint32_t blocks = k / q8_block;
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
__global__ __launch_bounds__(build_threads) void gather_gemv_kernel(
    const uint8_t *__restrict__ weights, uint32_t k, const int32_t *__restrict__ ids,
    uint32_t shortlist_m, const float *__restrict__ x, float *__restrict__ logits)
{
    const unsigned lane = threadIdx.x % wave;
    const uint32_t j = blockIdx.x * build_waves + threadIdx.x / wave;
    if (j >= shortlist_m) {
        return;
    }
    const uint32_t row_i = blockIdx.y;
    const auto vocab_row = static_cast<uint32_t>(ids[static_cast<size_t>(row_i) * shortlist_m + j]);
    const float *xr = x + static_cast<size_t>(row_i) * k;
    const float val = is_q6_k ? exact_logit_q6_k(weights, vocab_row, k, xr, lane)
                              : exact_logit_q8_0(weights, vocab_row, k, xr, lane);
    if (lane == 0U) {
        logits[static_cast<size_t>(row_i) * shortlist_m + j] = val;
    }
}

__global__ __launch_bounds__(sign_threads) void shortlist_pick_kernel(
    const float *__restrict__ logits, const int32_t *__restrict__ ids, uint32_t m,
    int32_t *__restrict__ out_token, float *__restrict__ out_prob)
{
    __shared__ float s_v[sign_waves];
    __shared__ int32_t s_id[sign_waves];
    __shared__ float s_sum[sign_waves];
    const uint32_t row_i = blockIdx.x;
    const float *lr = logits + static_cast<size_t>(row_i) * m;
    const int32_t *ir = ids + static_cast<size_t>(row_i) * m;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % wave;
    const unsigned w = tid / wave;

    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (uint32_t i = tid; i < m; i += sign_threads) {
        const float v = lr[i];
        const int32_t id = ir[i];
        if (!isnan(v) && (v > bv || (v == bv && id < bid))) {
            bv = v;
            bid = id;
        }
    }
#pragma unroll
    for (unsigned off = wave / 2U; off > 0U; off /= 2U) {
        const float ov = __shfl_xor(bv, static_cast<int>(off), static_cast<int>(wave));
        const int32_t oid = __shfl_xor(bid, static_cast<int>(off), static_cast<int>(wave));
        if (ov > bv || (ov == bv && oid < bid)) {
            bv = ov;
            bid = oid;
        }
    }
    if (lane == 0U) {
        s_v[w] = bv;
        s_id[w] = bid;
    }
    __syncthreads();
    bv = s_v[0];
    bid = s_id[0];
    for (unsigned wi = 1; wi < sign_waves; wi++) {
        if (s_v[wi] > bv || (s_v[wi] == bv && s_id[wi] < bid)) {
            bv = s_v[wi];
            bid = s_id[wi];
        }
    }
    float sum = 0.0f;
    for (uint32_t i = tid; i < m; i += sign_threads) {
        const float v = lr[i];
        if (!isnan(v)) {
            sum += expf(v - bv);
        }
    }
    sum = wave_sum(sum);
    if (lane == 0U) {
        s_sum[w] = sum;
    }
    __syncthreads();
    if (tid == 0U) {
        float total = 0.0f;
        for (unsigned wi = 0; wi < sign_waves; wi++) {
            total += s_sum[wi];
        }
        out_token[row_i] = bid < INT32_MAX ? bid : -1;
        out_prob[row_i] = total > 0.0f ? 1.0f / total : 0.0f;
    }
}

// Selects the exact top-`top_k` (vocab_id, logit) pairs from up to 2048 shortlist logits.
__global__ __launch_bounds__(sign_threads) void shortlist_topk_kernel(
    const float *__restrict__ logits, const int32_t *__restrict__ ids, uint32_t m, uint32_t top_k,
    int32_t *__restrict__ out_ids, float *__restrict__ out_vals)
{
    __shared__ float s_v[sign_waves];
    __shared__ int32_t s_id[sign_waves];
    __shared__ int32_t s_pick_id;
    const uint32_t row_i = blockIdx.x;
    const float *lr = logits + static_cast<size_t>(row_i) * m;
    const int32_t *ir = ids + static_cast<size_t>(row_i) * m;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % wave;
    const unsigned w = tid / wave;

    const uint32_t i0 = tid;
    const uint32_t i1 = tid + sign_threads;
    float v0 = i0 < m && !isnan(lr[i0]) ? lr[i0] : -INFINITY;
    int32_t id0 = i0 < m ? ir[i0] : INT32_MAX;
    float v1 = i1 < m && !isnan(lr[i1]) ? lr[i1] : -INFINITY;
    int32_t id1 = i1 < m ? ir[i1] : INT32_MAX;

    for (uint32_t r = 0; r < top_k; r++) {
        float bv = v0;
        int32_t bid = id0;
        if (v1 > bv || (v1 == bv && id1 < bid)) {
            bv = v1;
            bid = id1;
        }
#pragma unroll
        for (unsigned off = wave / 2U; off > 0U; off /= 2U) {
            const float ov = __shfl_xor(bv, static_cast<int>(off), static_cast<int>(wave));
            const int32_t oid = __shfl_xor(bid, static_cast<int>(off), static_cast<int>(wave));
            if (ov > bv || (ov == bv && oid < bid)) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0U) {
            s_v[w] = bv;
            s_id[w] = bid;
        }
        __syncthreads();
        if (w == 0U) {
            bv = s_v[lane];
            bid = s_id[lane];
#pragma unroll
            for (unsigned off = wave / 2U; off > 0U; off /= 2U) {
                const float ov = __shfl_xor(bv, static_cast<int>(off), static_cast<int>(wave));
                const int32_t oid = __shfl_xor(bid, static_cast<int>(off), static_cast<int>(wave));
                if (ov > bv || (ov == bv && oid < bid)) {
                    bv = ov;
                    bid = oid;
                }
            }
            if (lane == 0U) {
                out_ids[static_cast<size_t>(row_i) * top_k + r] = bid < INT32_MAX ? bid : -1;
                out_vals[static_cast<size_t>(row_i) * top_k + r] = bv;
                s_pick_id = bid;
            }
        }
        __syncthreads();
        const int32_t pick = s_pick_id;
        if (id0 == pick) {
            v0 = -INFINITY;
            id0 = INT32_MAX;
        }
        if (id1 == pick) {
            v1 = -INFINITY;
            id1 = INT32_MAX;
        }
    }
}

uint32_t shortlist_k_per_chunk(uint32_t rows)
{
    const uint32_t chunks = groups_for(rows, sign_chunk_rows);
    const uint32_t cap = RF_NEMOCHONK_SIGN_SHORTLIST_MAX / chunks < 64U
                             ? RF_NEMOCHONK_SIGN_SHORTLIST_MAX / chunks
                             : 64U;
    const uint32_t per = cap < rows / chunks ? cap : rows / chunks;
    return per > 1U ? per : 1U;
}

struct col_energy {
    int32_t col;
    float energy;
};

int cmp_energy_desc(const void *pa, const void *pb)
{
    const auto *a = static_cast<const col_energy *>(pa);
    const auto *b = static_cast<const col_energy *>(pb);
    if (a->energy != b->energy) {
        return a->energy < b->energy ? 1 : -1;
    }
    return (a->col > b->col) - (a->col < b->col);
}

int cmp_int32_asc(const void *pa, const void *pb)
{
    const int32_t a = *static_cast<const int32_t *>(pa);
    const int32_t b = *static_cast<const int32_t *>(pb);
    return (a > b) - (a < b);
}

} // namespace

extern "C" hipError_t rf_nemochonk_sign_head_build(enum rf_qtype type, const uint8_t *weights,
                                                   uint32_t rows, uint32_t k, void *storage,
                                                   struct rf_nemochonk_sign_head *out,
                                                   hipStream_t stream)
{
    if (weights == nullptr || storage == nullptr || out == nullptr || rows == 0 || rows % 2U != 0 ||
        k < sign_dims || (type != RF_Q6_K && type != RF_Q8_0) ||
        (type == RF_Q6_K && k % 256U != 0) || (type == RF_Q8_0 && k % q8_block != 0)) {
        return hipErrorInvalidValue;
    }
    const size_t align_mask = 255U;
    const size_t dims_bytes =
        (static_cast<size_t>(sign_dims) * sizeof(int32_t) + align_mask) & ~align_mask;
    const size_t bits_bytes =
        (static_cast<size_t>(sign_words) * rows * sizeof(uint32_t) + align_mask) & ~align_mask;
    auto *base = static_cast<uint8_t *>(storage);
    auto *d_dims = reinterpret_cast<int32_t *>(base);
    auto *d_bits = reinterpret_cast<uint32_t *>(base + dims_bytes);
    auto *d_scale = reinterpret_cast<float *>(base + dims_bytes + bits_bytes);

    float *d_energy = nullptr;
    hipError_t err = hipMalloc(reinterpret_cast<void **>(&d_energy), static_cast<size_t>(k) * 4U);
    if (err != hipSuccess) {
        return err;
    }
    const uint32_t col_blocks = groups_for(k, build_threads);
    if (type == RF_Q6_K) {
        column_energy_kernel<true>
            <<<col_blocks, build_threads, 0, stream>>>(weights, rows, k, d_energy);
    } else {
        column_energy_kernel<false>
            <<<col_blocks, build_threads, 0, stream>>>(weights, rows, k, d_energy);
    }
    err = hipGetLastError();
    auto *energy = static_cast<float *>(std::malloc(static_cast<size_t>(k) * sizeof(float)));
    if (energy == nullptr) {
        (void)hipFree(d_energy);
        return hipErrorOutOfMemory;
    }
    if (err == hipSuccess) {
        err = hipMemcpyAsync(energy, d_energy, static_cast<size_t>(k) * sizeof(float),
                             hipMemcpyDeviceToHost, stream);
    }
    if (err == hipSuccess) {
        err = hipStreamSynchronize(stream);
    }
    (void)hipFree(d_energy);
    if (err != hipSuccess) {
        std::free(energy);
        return err;
    }

    auto *items =
        static_cast<col_energy *>(std::malloc(static_cast<size_t>(k) * sizeof(col_energy)));
    auto *order =
        static_cast<int32_t *>(std::malloc(static_cast<size_t>(sign_dims) * sizeof(int32_t)));
    if (items == nullptr || order == nullptr) {
        std::free(order);
        std::free(items);
        std::free(energy);
        return hipErrorOutOfMemory;
    }
    for (uint32_t i = 0; i < k; i++) {
        items[i] = {static_cast<int32_t>(i), energy[i]};
    }
    std::qsort(items, k, sizeof *items, cmp_energy_desc);
    for (uint32_t i = 0; i < sign_dims; i++) {
        order[i] = items[i].col;
    }
    std::free(items);
    std::qsort(order, sign_dims, sizeof *order, cmp_int32_asc);
    err = hipMemcpyAsync(d_dims, order, static_cast<size_t>(sign_dims) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream);
    if (err == hipSuccess) {
        const uint32_t row_blocks = groups_for(rows, build_waves);
        if (type == RF_Q6_K) {
            build_sign_kernel<true><<<row_blocks, build_threads, 0, stream>>>(
                weights, rows, k, d_dims, d_bits, d_scale);
        } else {
            build_sign_kernel<false><<<row_blocks, build_threads, 0, stream>>>(
                weights, rows, k, d_dims, d_bits, d_scale);
        }
        err = hipGetLastError();
    }
    if (err == hipSuccess) {
        err = hipStreamSynchronize(stream);
    }
    std::free(order);
    std::free(energy);
    if (err != hipSuccess) {
        return err;
    }
    out->dims = d_dims;
    out->bits = d_bits;
    out->scale = d_scale;
    out->rows = rows;
    out->k = k;
    return hipSuccess;
}

extern "C" hipError_t rf_nemochonk_sign_shortlist_head(enum rf_qtype type, const uint8_t *weights,
                                                       const struct rf_nemochonk_sign_head *head,
                                                       const float *x, uint32_t out_rows,
                                                       uint32_t top_k, void *scratch,
                                                       int32_t *out_ids, float *out_vals,
                                                       hipStream_t stream)
{
    if (weights == nullptr || head == nullptr || head->dims == nullptr || head->bits == nullptr ||
        head->scale == nullptr || x == nullptr || scratch == nullptr || out_ids == nullptr ||
        out_vals == nullptr || head->rows == 0 || head->rows % 2U != 0 || head->k < sign_dims ||
        out_rows == 0 || out_rows > 2U || top_k == 0 || top_k > 32U ||
        (type != RF_Q6_K && type != RF_Q8_0) || reinterpret_cast<uintptr_t>(x) % 16U != 0U) {
        return hipErrorInvalidValue;
    }
    const uint32_t chunks = groups_for(head->rows, sign_chunk_rows);
    const uint32_t k_per_chunk = shortlist_k_per_chunk(head->rows);
    const uint32_t shortlist_m = chunks * k_per_chunk;
    if (shortlist_m < top_k || shortlist_m > RF_NEMOCHONK_SIGN_SHORTLIST_MAX) {
        return hipErrorInvalidValue;
    }

    auto *s_ids = static_cast<int32_t *>(scratch);
    auto *s_logits = reinterpret_cast<float *>(s_ids + static_cast<size_t>(2U) *
                                                           RF_NEMOCHONK_SIGN_SHORTLIST_MAX);

    // Balanced persistent grid: at most 40 WGPs, dividing chunks evenly (128 -> 32 blocks of 4).
    constexpr uint32_t wgps = 40;
    const uint32_t per = groups_for(chunks, wgps);
    const uint32_t grid = groups_for(chunks, per);
    if (out_rows == 1U) {
        sign_scores_chunk_top_kernel<1>
            <<<grid, sign_threads, 0, stream>>>(head->bits, head->scale, head->dims, head->rows,
                                                head->k, x, k_per_chunk, shortlist_m, s_ids);
    } else {
        sign_scores_chunk_top_kernel<2>
            <<<grid, sign_threads, 0, stream>>>(head->bits, head->scale, head->dims, head->rows,
                                                head->k, x, k_per_chunk, shortlist_m, s_ids);
    }

    const dim3 ggrid(groups_for(shortlist_m, build_waves), out_rows);
    if (type == RF_Q6_K) {
        gather_gemv_kernel<true><<<ggrid, build_threads, 0, stream>>>(weights, head->k, s_ids,
                                                                      shortlist_m, x, s_logits);
    } else {
        gather_gemv_kernel<false><<<ggrid, build_threads, 0, stream>>>(weights, head->k, s_ids,
                                                                       shortlist_m, x, s_logits);
    }

    if (top_k == 1U) {
        shortlist_pick_kernel<<<out_rows, sign_threads, 0, stream>>>(s_logits, s_ids, shortlist_m,
                                                                     out_ids, out_vals);
    } else {
        shortlist_topk_kernel<<<out_rows, sign_threads, 0, stream>>>(s_logits, s_ids, shortlist_m,
                                                                     top_k, out_ids, out_vals);
    }
    return hipGetLastError();
}

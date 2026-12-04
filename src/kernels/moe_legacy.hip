// Mixture-of-experts matrix-vector products with Q8_0 and Q5_0 weights (see rf_kernels.h,
// rf_quant.h), ggml's "legacy" 32-weight formats, used by the stock model's ffn_down_exps.
//
// Their blocks (34 and 22 bytes) are only 2-byte aligned, but a pair of blocks (68 and 44
// bytes, 64 weights) is a whole number of 4-byte words, so the unit of work is a pair. In a
// pair, block B's fields are word-aligned; block A's sit 2 bytes off and are realigned with
// one funnel shift per word.
//
// An expert's rows are contiguous, so a tile of rows is one contiguous run of pairs. Thread t
// of a workgroup takes pairs t, t + 256, ... of the tile: neighbouring lanes read neighbouring
// pairs, and the workgroup streams the tile front to back. Each pair's partial dot product
// goes to LDS; after a barrier one thread per row adds its row's partials in order, so the
// result does not depend on scheduling.
//
// Measured with bench_moe (down, decode shape, ROCm clang, 2026-12-03), rows per workgroup
// against effective bandwidth over all 48 visits, launch gaps included; means of 1 to 6 runs
// of 50 or 100 tokens, so differences under about 1 GB/s are noise:
//   8: 203.5   16: 205.1   24: 203.0   32: 204.1   64: 202.6   128: 200.1   256: 201.6 GB/s
// 16 beat 64 in each of three alternating runs, by 2.6 to 4.3 GB/s.
// The kernels alone run at 231.5 GB/s (Q8_0) and 220.6 GB/s (Q5_0) with 16 rows, 90 VGPRs,
// no scratch, 16 waves per SIMD.

#include "rf_kernels.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned threads = 256;
constexpr unsigned pair_weights = 64;
constexpr size_t max_partials = size_t{64} * 1024 / sizeof(float); // the LDS of one workgroup
// Rows per workgroup. At the model's k = 1152 that is 288 pairs, 5.6 KiB of LDS partials.
constexpr size_t tile_rows_wanted = 16;
// Rows per workgroup of moe_matvec_sum, which covers every selected expert: at k = 1152 and
// 8 experts, 19.0 KiB of LDS. 4, 8, 16 and 32 rows all ran within 2 GB/s of each other
// (bench_moe down_sum, 2026-12-04); 32 was ahead in both runs.
constexpr size_t sum_tile_rows_wanted = 32;

__device__ float half_to_float(uint32_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

// The 4 bytes that start 2 bytes into lo: the high half of lo, then the low half of hi.
__device__ uint32_t shift16(uint32_t lo, uint32_t hi)
{
    return (lo >> 16) | (hi << 16);
}

__device__ float signed_byte(uint32_t v, unsigned byte)
{
    return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(v >> (8 * byte))));
}

// Sum of the 4 signed bytes of v times x.
__device__ float dot_i8x4(uint32_t v, float4 x)
{
    return signed_byte(v, 0) * x.x + signed_byte(v, 1) * x.y + signed_byte(v, 2) * x.z +
           signed_byte(v, 3) * x.w;
}

struct q8_0_pair {
    static constexpr unsigned words = 17; // 68 bytes

    // w: the pair; x: its 64 inputs.
    __device__ static float dot(const uint32_t *w, const float4 *x)
    {
        // Block A: d in bytes 0-1, quants in bytes 2-33. Block B: d in 34-35, quants in 36-67.
        float a = 0.0f;
        float b = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            a += dot_i8x4(shift16(w[j], w[j + 1]), x[j]);
            b += dot_i8x4(w[9 + j], x[8 + j]);
        }
        return half_to_float(w[0]) * a + half_to_float(w[8] >> 16) * b;
    }
};

// d * sum_i (q_i - 16) * x_i for one Q5_0 block: h holds the fifth bits, qs the 16 nibble
// bytes, x the block's 32 inputs.
__device__ float q5_0_block(uint32_t d_bits, uint32_t h, const uint32_t qs[4], const float4 *x)
{
    float dot = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const uint32_t v = qs[j];
        const uint32_t h_low = h >> (4 * j);       // fifth bits of weights 4j .. 4j+3
        const uint32_t h_high = h >> (16 + 4 * j); // and of weights 16+4j .. 16+4j+3
        const float4 xl = x[j];
        const float4 xh = x[4 + j];
        const float lo[4] = {xl.x, xl.y, xl.z, xl.w};
        const float hi[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
        for (unsigned t = 0; t < 4; t++) {
            const uint32_t q_low = ((v >> (8 * t)) & 15U) | ((h_low >> t) & 1U) << 4;
            const uint32_t q_high = ((v >> (8 * t + 4)) & 15U) | ((h_high >> t) & 1U) << 4;
            dot += static_cast<float>(q_low) * lo[t] + static_cast<float>(q_high) * hi[t];
            sum += lo[t] + hi[t];
        }
    }
    return half_to_float(d_bits) * (dot - 16.0f * sum);
}

struct q5_0_pair {
    static constexpr unsigned words = 11; // 44 bytes

    __device__ static float dot(const uint32_t *w, const float4 *x)
    {
        // Block A: d 0-1, qh 2-5, qs 6-21. Block B: d 22-23, qh 24-27, qs 28-43.
        const uint32_t qs_a[4] = {shift16(w[1], w[2]), shift16(w[2], w[3]), shift16(w[3], w[4]),
                                  shift16(w[4], w[5])};
        const uint32_t qs_b[4] = {w[7], w[8], w[9], w[10]};
        return q5_0_block(w[0], shift16(w[0], w[1]), qs_a, x) +
               q5_0_block(w[5] >> 16, w[6], qs_b, x + 8);
    }
};

// The workgroup's dynamic LDS; declared once, for both kernels.
__device__ float *dynamic_lds()
{
    extern __shared__ float dynamic_shared[];
    return dynamic_shared;
}

// pairs_fixed > 0 fixes the pairs per row at compile time (18: the model's k = 1152); 0 takes
// pairs_per_row at run time. Dynamic LDS: tile_rows * pairs per row floats.
template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_matvec_pairs(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const int32_t *ids, const float *x, size_t x_stride, float *y)
{
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned selected = blockIdx.y;
    const unsigned first_row = blockIdx.x * tile_rows;
    const unsigned tile = min(tile_rows, rows - first_row);
    const unsigned count = tile * pairs;

    const auto expert = static_cast<size_t>(ids[selected]);
    const size_t first_pair = static_cast<size_t>(first_row) * pairs;
    const auto *tile_words = reinterpret_cast<const uint32_t *>(weights + expert * expert_stride) +
                             first_pair * Pair::words;
    const auto *input = reinterpret_cast<const float4 *>(x + selected * x_stride);

    for (unsigned i = threadIdx.x; i < count; i += threads) {
        const uint32_t *p = tile_words + static_cast<size_t>(i) * Pair::words;
        uint32_t w[Pair::words];
#pragma unroll
        for (unsigned j = 0; j < Pair::words; j++) {
            w[j] = p[j];
        }
        const unsigned pair = i % pairs;
        partial[i] = Pair::dot(w, input + static_cast<size_t>(pair) * (pair_weights / 4));
    }
    __syncthreads();

    for (unsigned r = threadIdx.x; r < tile; r += threads) {
        float sum = 0.0f;
        for (unsigned q = 0; q < pairs; q++) {
            sum += partial[r * pairs + q];
        }
        y[static_cast<size_t>(selected) * rows + first_row + r] = sum;
    }
}

// The down projection with the router-weighted sum on its output. One workgroup takes a tile
// of rows for every selected expert:
//   1. the tile's pairs of all experts, expert after expert, streamed as in moe_matvec_pairs,
//      partial dot products to LDS;
//   2. one thread per (expert, row) adds its row's partials in order and scales the sum by
//      the expert's router weight;
//   3. one thread per row adds the n_ids weighted values in order of expert, as llama.cpp
//      adds its ffn_moe_weighted views.
// Dynamic LDS: n_ids * tile_rows * (pairs + 1) floats.
template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_matvec_sum(const uint8_t *weights,
                                                          size_t expert_stride, uint32_t rows,
                                                          uint32_t pairs_per_row,
                                                          uint32_t tile_rows, const int32_t *ids,
                                                          const float *expert_weights,
                                                          uint32_t n_ids, const float *x, float *y)
{
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned k = pairs * pair_weights;
    // token blockIdx.y: its own experts, weights, inputs and output row
    const size_t token = blockIdx.y;
    ids += token * n_ids;
    expert_weights += token * n_ids;
    x += token * n_ids * k;
    y += token * rows;
    const unsigned first_row = blockIdx.x * tile_rows;
    const unsigned tile = min(tile_rows, rows - first_row);
    const unsigned per_expert = tile * pairs;
    float *weighted = partial + static_cast<size_t>(n_ids) * tile_rows * pairs;

    const size_t first_pair = static_cast<size_t>(first_row) * pairs;
    for (unsigned i = threadIdx.x; i < n_ids * per_expert; i += threads) {
        const unsigned e = i / per_expert;
        const unsigned local = i - e * per_expert;
        const auto expert = static_cast<size_t>(ids[e]);
        const uint32_t *p = reinterpret_cast<const uint32_t *>(weights + expert * expert_stride) +
                            (first_pair + local) * Pair::words;
        uint32_t w[Pair::words];
#pragma unroll
        for (unsigned j = 0; j < Pair::words; j++) {
            w[j] = p[j];
        }
        const unsigned pair = local % pairs;
        const auto *input = reinterpret_cast<const float4 *>(x + static_cast<size_t>(e) * k);
        partial[i] = Pair::dot(w, input + static_cast<size_t>(pair) * (pair_weights / 4));
    }
    __syncthreads();

    for (unsigned t = threadIdx.x; t < n_ids * tile; t += threads) {
        const unsigned e = t / tile;
        const unsigned r = t - e * tile;
        const float *row =
            partial + static_cast<size_t>(e) * per_expert + static_cast<size_t>(r) * pairs;
        float sum = 0.0f;
        for (unsigned q = 0; q < pairs; q++) {
            sum += row[q];
        }
        weighted[t] = sum * expert_weights[e];
    }
    __syncthreads();

    for (unsigned r = threadIdx.x; r < tile; r += threads) {
        float sum = weighted[r];
        for (unsigned e = 1; e < n_ids; e++) {
            sum += weighted[e * tile + r];
        }
        y[first_row + r] = sum;
    }
}

// rf_moe_matvec_*_grouped: workgroup (tile, u) takes group u's expert and its picks in chunks
// of up to group_chunk, each pair loaded once per chunk and its dot product taken with each
// pick's input; then one thread per (pick, row) adds the row's partials in order, as
// moe_matvec_sum does. Dynamic LDS: group_chunk * tile_rows * pairs floats.
constexpr unsigned group_chunk = 4;

// The next up to group_chunk picks of a group (lowest first), taken out of `left`; their count.
__device__ unsigned next_picks(uint64_t &left, unsigned (&pick)[group_chunk])
{
    unsigned m = 0;
#pragma unroll
    for (unsigned i = 0; i < group_chunk; i++) {
        pick[i] = left != 0 ? static_cast<unsigned>(__builtin_ctzll(left)) : 0;
        m += left != 0 ? 1 : 0;
        left &= left - 1;
    }
    return m;
}

// Every pair of a tile against each of m picks' inputs, into partial[c * count + i].
template <typename Pair>
__device__ void tile_partials(const uint32_t *tile_words, unsigned count, unsigned pairs,
                              unsigned k, const float *x, const unsigned (&pick)[group_chunk],
                              unsigned m, float *partial)
{
    for (unsigned i = threadIdx.x; i < count; i += threads) {
        const uint32_t *p = tile_words + static_cast<size_t>(i) * Pair::words;
        uint32_t w[Pair::words];
#pragma unroll
        for (unsigned j = 0; j < Pair::words; j++) {
            w[j] = p[j];
        }
        const unsigned pair = i % pairs;
#pragma unroll
        for (unsigned c = 0; c < group_chunk; c++) {
            if (c < m) {
                const auto *input =
                    reinterpret_cast<const float4 *>(x + static_cast<size_t>(pick[c]) * k +
                                                     static_cast<size_t>(pair) * pair_weights);
                partial[c * count + i] = Pair::dot(w, input);
            }
        }
    }
}

// Each (pick, row) of the tile: its partials added in order, into pick's output row.
__device__ void tile_sums(const float *partial, unsigned count, unsigned pairs, unsigned tile,
                          const unsigned (&pick)[group_chunk], unsigned m, uint32_t rows,
                          unsigned first_row, float *y)
{
    for (unsigned t = threadIdx.x; t < m * tile; t += threads) {
        const unsigned c = t / tile;
        const unsigned r = t - c * tile;
        const float *row =
            partial + static_cast<size_t>(c) * count + static_cast<size_t>(r) * pairs;
        float sum = 0.0f;
        for (unsigned q = 0; q < pairs; q++) {
            sum += row[q];
        }
        unsigned p = pick[0];
#pragma unroll
        for (unsigned i = 1; i < group_chunk; i++) {
            p = c == i ? pick[i] : p;
        }
        y[static_cast<size_t>(p) * rows + first_row + r] = sum;
    }
}

template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_pairs_grouped(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const rf_moe_groups *groups, const float *x, float *y)
{
    const unsigned u = blockIdx.y;
    if (u >= groups->count) {
        return;
    }
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned k = pairs * pair_weights;
    const unsigned first_row = blockIdx.x * tile_rows;
    const unsigned tile = min(tile_rows, rows - first_row);
    const unsigned count = tile * pairs;
    const auto expert = static_cast<size_t>(groups->expert[u]);
    const auto *tile_words = reinterpret_cast<const uint32_t *>(weights + expert * expert_stride) +
                             static_cast<size_t>(first_row) * pairs * Pair::words;

    uint64_t left = groups->members[u];
    while (left != 0) {
        unsigned pick[group_chunk];
        const unsigned m = next_picks(left, pick);
        tile_partials<Pair>(tile_words, count, pairs, k, x, pick, m, partial);
        __syncthreads();
        tile_sums(partial, count, pairs, tile, pick, m, rows, first_row, y);
        __syncthreads();
    }
}

// rf_moe_weighted_sum: one thread per (token, row).
__global__ void weighted_sum_kernel(const float *y, const float *expert_weights, uint32_t n_used,
                                    uint32_t rows, uint32_t tokens, float *out)
{
    // As moe_matvec_sum: each product rounded (it goes through LDS there), then added in order.
#pragma clang fp contract(off)
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * tokens) {
        return;
    }
    const size_t t = i / rows;
    const size_t r = i - t * rows;
    const float *w = expert_weights + t * n_used;
    const float *pick = y + t * n_used * rows + r;
    float sum = pick[0] * w[0];
    for (unsigned j = 1; j < n_used; j++) {
        sum += pick[static_cast<size_t>(j) * rows] * w[j];
    }
    out[i] = sum;
}

bool aligned(const void *p, uintptr_t alignment)
{
    return reinterpret_cast<uintptr_t>(p) % alignment == 0;
}

template <typename Pair>
hipError_t launch(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                  const int32_t *ids, uint32_t n_ids, const float *x, size_t x_stride, float *y,
                  hipStream_t stream)
{
    if (k == 0 || k % pair_weights != 0 || k / pair_weights > max_partials ||
        !aligned(weights, 4) || expert_stride % 4 != 0 || !aligned(x, 16) || x_stride % 4 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const uint32_t pairs = k / pair_weights;
    const auto tile_rows =
        static_cast<uint32_t>(std::min<size_t>(tile_rows_wanted, max_partials / pairs));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, n_ids);
    const size_t lds = static_cast<size_t>(tile_rows) * pairs * sizeof(float);

    if (pairs == 18) { // k = 1152, the model's expert feed-forward width
        moe_matvec_pairs<Pair, 18><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, pairs, tile_rows, ids, x, x_stride, y);
    } else {
        moe_matvec_pairs<Pair, 0><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, pairs, tile_rows, ids, x, x_stride, y);
    }
    return hipGetLastError();
}

template <typename Pair>
hipError_t launch_sum(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                      const int32_t *ids, const float *expert_weights, uint32_t n_ids,
                      uint32_t tokens, const float *x, float *y, hipStream_t stream)
{
    if (k == 0 || k % pair_weights != 0 || !aligned(weights, 4) || expert_stride % 4 != 0 ||
        !aligned(x, 16) || !aligned(expert_weights, 4)) {
        return hipErrorInvalidValue;
    }
    const size_t pairs = k / pair_weights;
    const size_t per_row = static_cast<size_t>(n_ids) * (pairs + 1); // partials + weighted
    if (per_row > max_partials) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0 || tokens > 64) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const auto tile_rows =
        static_cast<uint32_t>(std::min(sum_tile_rows_wanted, max_partials / per_row));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, tokens);
    const size_t lds = tile_rows * per_row * sizeof(float);

    if (pairs == 18) { // k = 1152, the model's expert feed-forward width
        moe_matvec_sum<Pair, 18><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, static_cast<uint32_t>(pairs), tile_rows, ids,
            expert_weights, n_ids, x, y);
    } else {
        moe_matvec_sum<Pair, 0><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, static_cast<uint32_t>(pairs), tile_rows, ids,
            expert_weights, n_ids, x, y);
    }
    return hipGetLastError();
}

} // namespace

namespace
{

template <typename Pair>
hipError_t launch_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                          const rf_moe_groups *groups, uint32_t n_picks, const float *x, float *y,
                          hipStream_t stream)
{
    if (k == 0 || k % pair_weights != 0 || !aligned(weights, 4) || expert_stride % 4 != 0 ||
        !aligned(x, 16) || n_picks > RF_MOE_MAX_PICKS || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    const size_t pairs = k / pair_weights;
    if (pairs * group_chunk > max_partials) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const auto tile_rows =
        static_cast<uint32_t>(std::min(tile_rows_wanted, max_partials / (pairs * group_chunk)));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, n_picks);
    const size_t lds = size_t{group_chunk} * tile_rows * pairs * sizeof(float);
    if (pairs == 18) {
        moe_pairs_grouped<Pair, 18><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, static_cast<uint32_t>(pairs), tile_rows, groups, x, y);
    } else {
        moe_pairs_grouped<Pair, 0><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, static_cast<uint32_t>(pairs), tile_rows, groups, x, y);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_moe_matvec_q8_0_grouped(const uint8_t *weights, size_t expert_stride,
                                                 uint32_t rows, uint32_t k,
                                                 const rf_moe_groups *groups, uint32_t n_picks,
                                                 const float *x, float *y, hipStream_t stream)
{
    return launch_grouped<q8_0_pair>(weights, expert_stride, rows, k, groups, n_picks, x, y,
                                     stream);
}

extern "C" hipError_t rf_moe_matvec_q5_0_grouped(const uint8_t *weights, size_t expert_stride,
                                                 uint32_t rows, uint32_t k,
                                                 const rf_moe_groups *groups, uint32_t n_picks,
                                                 const float *x, float *y, hipStream_t stream)
{
    return launch_grouped<q5_0_pair>(weights, expert_stride, rows, k, groups, n_picks, x, y,
                                     stream);
}

extern "C" hipError_t rf_moe_weighted_sum(const float *y, const float *expert_weights,
                                          uint32_t n_used, uint32_t rows, uint32_t tokens,
                                          float *out, hipStream_t stream)
{
    if (n_used == 0 || tokens > RF_TOKENS_MAX) {
        return hipErrorInvalidValue;
    }
    const size_t n = static_cast<size_t>(rows) * tokens;
    if (n == 0) {
        return hipSuccess;
    }
    weighted_sum_kernel<<<static_cast<uint32_t>((n + threads - 1) / threads), threads, 0, stream>>>(
        y, expert_weights, n_used, rows, tokens, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_matvec_sum_q8_0(const uint8_t *weights, size_t expert_stride,
                                             uint32_t rows, uint32_t k, const int32_t *ids,
                                             const float *expert_weights, uint32_t n_ids,
                                             const float *x, float *y, hipStream_t stream)
{
    return launch_sum<q8_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids, 1, x,
                                 y, stream);
}

extern "C" hipError_t rf_moe_matvec_sum_q8_0_tokens(const uint8_t *weights, size_t expert_stride,
                                                    uint32_t rows, uint32_t k, const int32_t *ids,
                                                    const float *expert_weights, uint32_t n_ids,
                                                    uint32_t tokens, const float *x, float *y,
                                                    hipStream_t stream)
{
    return launch_sum<q8_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids,
                                 tokens, x, y, stream);
}

extern "C" hipError_t rf_moe_matvec_sum_q5_0(const uint8_t *weights, size_t expert_stride,
                                             uint32_t rows, uint32_t k, const int32_t *ids,
                                             const float *expert_weights, uint32_t n_ids,
                                             const float *x, float *y, hipStream_t stream)
{
    return launch_sum<q5_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids, 1, x,
                                 y, stream);
}

extern "C" hipError_t rf_moe_matvec_sum_q5_0_tokens(const uint8_t *weights, size_t expert_stride,
                                                    uint32_t rows, uint32_t k, const int32_t *ids,
                                                    const float *expert_weights, uint32_t n_ids,
                                                    uint32_t tokens, const float *x, float *y,
                                                    hipStream_t stream)
{
    return launch_sum<q5_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids,
                                 tokens, x, y, stream);
}

extern "C" hipError_t rf_moe_matvec_q8_0(const uint8_t *weights, size_t expert_stride,
                                         uint32_t rows, uint32_t k, const int32_t *ids,
                                         uint32_t n_ids, const float *x, size_t x_stride, float *y,
                                         hipStream_t stream)
{
    return launch<q8_0_pair>(weights, expert_stride, rows, k, ids, n_ids, x, x_stride, y, stream);
}

extern "C" hipError_t rf_moe_matvec_q5_0(const uint8_t *weights, size_t expert_stride,
                                         uint32_t rows, uint32_t k, const int32_t *ids,
                                         uint32_t n_ids, const float *x, size_t x_stride, float *y,
                                         hipStream_t stream)
{
    return launch<q5_0_pair>(weights, expert_stride, rows, k, ids, n_ids, x, x_stride, y, stream);
}

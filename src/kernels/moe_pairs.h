#ifndef RF_KERNELS_MOE_PAIRS_H
#define RF_KERNELS_MOE_PAIRS_H

// The device code of the Q8_0 and Q5_0 expert products (moe_legacy.hip, where the layout is
// described), shared with the fused decode kernel (moe_decode.hip). Each kernel's work is a
// function of its workgroup's coordinates (bx, by), as in moe_q4_k.h.

#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_pairs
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

inline __device__ float half_to_float(uint32_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

// The 4 bytes that start 2 bytes into lo: the high half of lo, then the low half of hi.
inline __device__ uint32_t shift16(uint32_t lo, uint32_t hi)
{
    return (lo >> 16) | (hi << 16);
}

inline __device__ float signed_byte(uint32_t v, unsigned byte)
{
    return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(v >> (8 * byte))));
}

// Sum of the 4 signed bytes of v times x.
inline __device__ float dot_i8x4(uint32_t v, float4 x)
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
inline __device__ float q5_0_block(uint32_t d_bits, uint32_t h, const uint32_t qs[4],
                                   const float4 *x)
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
inline __device__ float *dynamic_lds()
{
    extern __shared__ float dynamic_shared[];
    return dynamic_shared;
}

// pairs_fixed > 0 fixes the pairs per row at compile time (18: the model's k = 1152); 0 takes
// pairs_per_row at run time. Dynamic LDS: tile_rows * pairs per row floats.
template <typename Pair, unsigned pairs_fixed>
__device__ void moe_matvec_pairs_body(unsigned bx, unsigned by, const uint8_t *weights,
                                      size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
                                      uint32_t tile_rows, const int32_t *ids, const float *x,
                                      size_t x_stride, float *y)
{
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned selected = by;
    const unsigned first_row = bx * tile_rows;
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
// Dynamic LDS: n_ids * tile_rows * (pairs + 1) floats. Before each step of step 1 the whole
// workgroup calls ready(e) with the last expert the step reads (rf_moe_decode waits there
// for that expert's inputs); in steps of the workgroup's size, so that it calls together.
struct always_ready {
    __device__ void operator()(unsigned /*expert*/) const
    {
    }
};

template <typename Pair, unsigned pairs_fixed, typename Ready = always_ready>
__device__ void moe_matvec_sum_body(unsigned bx, unsigned by, const uint8_t *weights,
                                    size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
                                    uint32_t tile_rows, const int32_t *ids,
                                    const float *expert_weights, uint32_t n_ids, const float *x,
                                    float *y, Ready ready = {})
{
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned k = pairs * pair_weights;
    // token by: its own experts, weights, inputs and output row
    const size_t token = by;
    ids += token * n_ids;
    expert_weights += token * n_ids;
    x += token * n_ids * k;
    y += token * rows;
    const unsigned first_row = bx * tile_rows;
    const unsigned tile = min(tile_rows, rows - first_row);
    const unsigned per_expert = tile * pairs;
    float *weighted = partial + static_cast<size_t>(n_ids) * tile_rows * pairs;

    const size_t first_pair = static_cast<size_t>(first_row) * pairs;
    const unsigned count = n_ids * per_expert;
    for (unsigned step = 0; step < count; step += threads) {
        ready(min(n_ids - 1, (step + threads - 1) / per_expert));
        const unsigned i = step + threadIdx.x;
        if (i >= count) {
            break;
        }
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
inline __device__ unsigned next_picks(uint64_t &left, unsigned (&pick)[group_chunk])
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
inline __device__ void tile_sums(const float *partial, unsigned count, unsigned pairs,
                                 unsigned tile, const unsigned (&pick)[group_chunk], unsigned m,
                                 uint32_t rows, unsigned first_row, float *y)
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
__device__ void moe_pairs_grouped_body(unsigned bx, unsigned by, const uint8_t *weights,
                                       size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
                                       uint32_t tile_rows, const rf_moe_groups *groups,
                                       const float *x, float *y)
{
    const unsigned u = by;
    if (u >= groups->count) {
        return;
    }
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned k = pairs * pair_weights;
    const unsigned first_row = bx * tile_rows;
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

} // namespace rf_pairs

#endif

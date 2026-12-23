#ifndef RF_KERNELS_MOE_PAIRS_H
#define RF_KERNELS_MOE_PAIRS_H

// The device code of the Q8_0, Q5_0 and MXFP4 expert products (moe_legacy.hip, where the
// layout is described), shared with the fused decode kernel (inkling_moe_decode.hip). Each
// kernel's work is a function of its workgroup's coordinates (bx, by), as in moe_q4_k.h. The
// unit of work, a "pair", is any Pair of quant_blocks.h: Pair::words words holding
// Pair::weights weights (two Q8_0 or Q5_0 blocks, or four MXFP4 blocks).

#include "moe_groups.h"
#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_pairs
{

// Whether neighbouring threads of the down + sum and the grouped kernels take one unit of
// neighbouring rows (by row), where they take neighbouring units of a row otherwise: by row,
// their inputs are one. MXFP4's (Pair::units_by_row) rows of more than 8 units go by row:
//   down + sum, NemoChonk's latent down (32 units a row): 167.7 GB/s along the rows, 175.7
//   with the partials' padding below, 201.5 by row; 2 or 4 units of a row to neighbouring
//   threads within 1 GB/s of it, 8 195.2 (bench_nemochonk moe_down_sum, 2026-12-18);
//   grouped, a batch of 4: 164.7 along, 179.6 by row for both up and down, 189.7 by row for
//   the down only (bench_nemochonk moe_batch4): the up's rows are 6 units, and its kernel
//   for one token lost 188 to 169 by row.
// Inkling's Q8_0 and Q5_0 rows (18 units) lost 0.6-1.8% by row in the down + sum: not they.
template <typename Pair> __host__ __device__ constexpr bool by_row(unsigned pairs)
{
    return Pair::units_by_row && pairs > 8;
}

// The partials of a tile's rows, `stride` floats apart: by row, a row's a float apart from the
// next row's, so that a wave's writes of one unit of neighbouring rows, and the sums' reads,
// fall in different banks.
template <typename Pair> __host__ __device__ constexpr unsigned partial_stride(unsigned pairs)
{
    return by_row<Pair>(pairs) ? pairs + 1 : pairs;
}

constexpr size_t max_partials = size_t{64} * 1024 / sizeof(float); // the LDS of one workgroup
// Rows per workgroup. At the model's k = 1152 that is 288 pairs, 5.6 KiB of LDS partials.
constexpr size_t tile_rows_wanted = 16;
// Rows per workgroup of moe_matvec_sum, which covers every selected expert: at k = 1152 and
// 8 experts, 19.0 KiB of LDS. 4, 8, 16 and 32 rows all ran within 2 GB/s of each other
// (bench_moe down_sum, 2026-12-04); 32 was ahead in both runs.
constexpr size_t sum_tile_rows_wanted = 32;
// The workgroups moe_matvec_sum wants at least: the GPU's 40 compute units.
constexpr size_t min_workgroups = 40;

// The workgroup's dynamic LDS; declared once, for both kernels.
inline __device__ float *dynamic_lds()
{
    extern __shared__ float dynamic_shared[];
    return dynamic_shared;
}

struct identity_act {
    __device__ float operator()(float x) const
    {
        return x;
    }
};

class relu2_act
{
  public:
    __host__ __device__ explicit relu2_act(float lim) : limit(lim)
    {
    }

    __host__ __device__ float get_limit() const
    {
        return limit;
    }

    __device__ float operator()(float x) const
    {
#pragma clang fp contract(off)
        float y = tanhf(x * (1.0f / limit)) * limit;
        y = y > 0.0f ? y : 0.0f;
        return y * y;
    }

  private:
    float limit;
};

// pairs_fixed > 0 fixes the pairs per row at compile time (18: the model's k = 1152); 0 takes
// pairs_per_row at run time. Dynamic LDS: tile_rows * pairs per row floats.
template <typename Pair, unsigned pairs_fixed, typename Act = identity_act>
__device__ void moe_matvec_pairs_body(unsigned bx, unsigned by, const uint8_t *weights,
                                      size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
                                      uint32_t tile_rows, const int32_t *ids, const float *x,
                                      size_t x_stride, float *y, Act act = {})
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
        partial[i] = Pair::dot(w, input + static_cast<size_t>(pair) * (Pair::weights / 4));
    }
    __syncthreads();

    for (unsigned r = threadIdx.x; r < tile; r += threads) {
        float sum = 0.0f;
        for (unsigned q = 0; q < pairs; q++) {
            sum += partial[r * pairs + q];
        }
        y[static_cast<size_t>(selected) * rows + first_row + r] = act(sum);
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
// workgroup calls ready(e) with the last expert the step reads (a launch that makes the inputs
// in an earlier phase waits there for that expert's); in steps of the workgroup's size, so that
// it calls together.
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
    const unsigned k = pairs * Pair::weights;
    // token by: its own experts, weights, inputs and output row
    const size_t token = by;
    ids += token * n_ids;
    expert_weights += token * n_ids;
    x += token * n_ids * k;
    y += token * rows;
    const unsigned first_row = bx * tile_rows;
    const unsigned tile = min(tile_rows, rows - first_row);
    const unsigned per_expert = tile * pairs;
    const unsigned stride = partial_stride<Pair>(pairs);
    const unsigned span = tile * stride;
    float *weighted = partial + static_cast<size_t>(n_ids) * tile_rows * stride;

    const size_t first_pair = static_cast<size_t>(first_row) * pairs;
    const unsigned count = n_ids * per_expert;
    for (unsigned step = 0; step < count; step += threads) {
        ready(min(n_ids - 1, (step + threads - 1) / per_expert));
        const unsigned i = step + threadIdx.x;
        if (i >= count) {
            break;
        }
        const unsigned e = i / per_expert;
        // the unit's place in its expert's tile (row * pairs + unit), and its partial's
        unsigned local = i - e * per_expert;
        unsigned slot = i;
        unsigned unit = 0;
        if (by_row<Pair>(pairs)) {
            unit = local / tile;
            const unsigned r = local - unit * tile;
            local = r * pairs + unit;
            slot = e * span + r * stride + unit;
        }
        const auto expert = static_cast<size_t>(ids[e]);
        const uint32_t *p = reinterpret_cast<const uint32_t *>(weights + expert * expert_stride) +
                            (first_pair + local) * Pair::words;
        uint32_t w[Pair::words];
#pragma unroll
        for (unsigned j = 0; j < Pair::words; j++) {
            w[j] = p[j];
        }
        const unsigned pair = by_row<Pair>(pairs) ? unit : local % pairs;
        const auto *input = reinterpret_cast<const float4 *>(x + static_cast<size_t>(e) * k);
        partial[slot] = Pair::dot(w, input + static_cast<size_t>(pair) * (Pair::weights / 4));
    }
    __syncthreads();

    for (unsigned t = threadIdx.x; t < n_ids * tile; t += threads) {
        const unsigned e = t / tile;
        const unsigned r = t - e * tile;
        const float *row =
            partial + static_cast<size_t>(e) * span + static_cast<size_t>(r) * stride;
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
using rf_groups::group_chunk;
using rf_groups::next_picks;

// Where a pick's input is: its own, k floats a pick (the down projection's) ...
struct own_inputs {};

inline __device__ const float *pick_input(own_inputs /*inputs*/, const float *x, unsigned pick,
                                          unsigned k)
{
    return x + static_cast<size_t>(pick) * k;
}

// ... or its token's, pick / n_used, x_stride floats a token (an up projection's).
struct token_inputs {
    uint32_t n_used;
    size_t x_stride;
};

inline __device__ const float *pick_input(token_inputs inputs, const float *x, unsigned pick,
                                          unsigned /*k*/)
{
    return x + (pick / inputs.n_used) * inputs.x_stride;
}

// Every pair of a tile against each of m picks' inputs, into partial[c * span + row * stride +
// unit] (span a tile's rows, partial_stride apart), by row or along the rows (by_row).
template <typename Pair, typename Inputs>
__device__ void tile_partials(const uint32_t *tile_words, unsigned count, unsigned pairs,
                              unsigned tile, unsigned k, const float *x, Inputs inputs,
                              const unsigned (&pick)[group_chunk], unsigned m, float *partial)
{
    for (unsigned i = threadIdx.x; i < count; i += threads) {
        unsigned local = i; // the unit's place in the tile, row * pairs + unit
        unsigned slot = i;  // its partial's, for the first pick
        unsigned unit = 0;
        unsigned span = count;
        if (by_row<Pair>(pairs)) {
            unit = i / tile;
            const unsigned r = i - unit * tile;
            local = r * pairs + unit;
            slot = r * (pairs + 1) + unit;
            span = tile * (pairs + 1);
        }
        const uint32_t *p = tile_words + static_cast<size_t>(local) * Pair::words;
        uint32_t w[Pair::words];
#pragma unroll
        for (unsigned j = 0; j < Pair::words; j++) {
            w[j] = p[j];
        }
        const unsigned pair = by_row<Pair>(pairs) ? unit : i % pairs;
#pragma unroll
        for (unsigned c = 0; c < group_chunk; c++) {
            if (c < m) {
                const auto *input = reinterpret_cast<const float4 *>(
                    pick_input(inputs, x, pick[c], k) + static_cast<size_t>(pair) * Pair::weights);
                partial[c * span + slot] = Pair::dot(w, input);
            }
        }
    }
}

// Each (pick, row) of the tile: its partials added in order, into pick's output row.
template <typename Act = identity_act>
inline __device__ void tile_sums(const float *partial, unsigned span, unsigned stride,
                                 unsigned pairs, unsigned tile, const unsigned (&pick)[group_chunk],
                                 unsigned m, uint32_t rows, unsigned first_row, float *y,
                                 Act act = {})
{
    for (unsigned t = threadIdx.x; t < m * tile; t += threads) {
        const unsigned c = t / tile;
        const unsigned r = t - c * tile;
        const float *row =
            partial + static_cast<size_t>(c) * span + static_cast<size_t>(r) * stride;
        float sum = 0.0f;
        for (unsigned q = 0; q < pairs; q++) {
            sum += row[q];
        }
        unsigned p = pick[0];
#pragma unroll
        for (unsigned i = 1; i < group_chunk; i++) {
            p = c == i ? pick[i] : p;
        }
        y[static_cast<size_t>(p) * rows + first_row + r] = act(sum);
    }
}

template <typename Pair, unsigned pairs_fixed, typename Inputs = own_inputs,
          typename Act = identity_act>
__device__ void moe_pairs_grouped_body(unsigned bx, unsigned by, const uint8_t *weights,
                                       size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
                                       uint32_t tile_rows, const rf_moe_groups *groups,
                                       const float *x, float *y, Inputs inputs = {}, Act act = {})
{
    const unsigned u = by;
    if (u >= groups->count) {
        return;
    }
    float *partial = dynamic_lds();
    const unsigned pairs = pairs_fixed > 0 ? pairs_fixed : pairs_per_row;
    const unsigned k = pairs * Pair::weights;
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
        tile_partials<Pair>(tile_words, count, pairs, tile, k, x, inputs, pick, m, partial);
        __syncthreads();
        const unsigned stride = partial_stride<Pair>(pairs);
        tile_sums(partial, tile * stride, stride, pairs, tile, pick, m, rows, first_row, y, act);
        __syncthreads();
    }
}

} // namespace rf_pairs

#endif

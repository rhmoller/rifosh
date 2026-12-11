#ifndef RF_KERNELS_MOE_Q4_K_H
#define RF_KERNELS_MOE_Q4_K_H

// The device code of the Q4_K expert products (moe_q4_k.hip, where the layout is described),
// shared with the fused decode kernel (inkling_moe_decode.hip). Each kernel's work is a function of
// its workgroup's coordinates (bx, by), so that another kernel can run it as one of its
// phases with the same bits.

#include "moe_groups.h"
#include "prim/math.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_q4k
{

constexpr unsigned wave_size = rf_device::wave;
constexpr unsigned lanes_per_row = 8;
constexpr unsigned rows_per_workgroup = threads / lanes_per_row;

// SITU constants; the reciprocals are rounded to float on the host, as ggml_scale's are.
struct situ_params {
    float beta;
    float inv_beta;
    float linear_beta;
    float inv_linear_beta;
};

// rf_situ (rf_moe.h), in the same float operations and order.
inline __device__ float situ(float gate, float up, situ_params p)
{
    const float act = tanhf(gate * p.inv_beta) * p.beta * (1.0f / (1.0f + expf(-gate)));
    const float u = p.linear_beta > 0.0f ? tanhf(up * p.inv_linear_beta) * p.linear_beta : up;
    return act * u;
}

// row_blocks_fixed > 0 fixes the blocks per row at compile time (the model's 9), unrolled by
// 3; 0 takes row_blocks at run time. with_situ pairs gate and up rows (see the top) and writes
// rows / 2 SITU values per expert instead of rows sums.
template <unsigned row_blocks_fixed, bool with_situ>
__device__ void moe_matvec_q4_k_body(unsigned bx, unsigned by, const uint8_t *weights,
                                     size_t expert_stride, uint32_t rows, uint32_t row_blocks,
                                     const int32_t *ids, const float *x, size_t x_stride,
                                     uint32_t ids_per_x, situ_params sp, float *y)
{
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned group = bx * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned half = rows / 2;
    const unsigned row = with_situ ? (group % 2) * half + group / 2 : group;
    const unsigned selected = by;
    const unsigned blocks = row_blocks_fixed > 0 ? row_blocks_fixed : row_blocks;

    // Lanes past the last row stay to the end: the shuffles below need every lane of a row
    // group (and with SITU of its partner), and a row group is either all in range or all
    // out; paired groups are in range together.
    float acc = 0.0f;
    if (group < rows) {
        const auto expert = static_cast<size_t>(ids[selected]);
        const uint8_t *row_weights =
            weights + expert * expert_stride + static_cast<size_t>(row) * blocks * block_bytes;
        const float *input = x + (selected / ids_per_x) * x_stride;
        if constexpr (row_blocks_fixed > 0) {
#pragma unroll 3
            for (unsigned b = 0; b < row_blocks_fixed; b++) {
                acc += block_partial(row_weights, input, sub);
                row_weights += block_bytes;
                input += block_weights;
            }
        } else {
            for (unsigned b = 0; b < blocks; b++) {
                acc += block_partial(row_weights, input, sub);
                row_weights += block_bytes;
                input += block_weights;
            }
        }
    }

    for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(offset), static_cast<int>(lanes_per_row));
    }
    if constexpr (with_situ) {
        const float up =
            __shfl_xor(acc, static_cast<int>(lanes_per_row), static_cast<int>(wave_size));
        if (group < rows && sub == 0 && group % 2 == 0) {
            y[static_cast<size_t>(selected) * half + group / 2] = situ(acc, up, sp);
        }
    } else if (group < rows && sub == 0) {
        y[static_cast<size_t>(selected) * rows + row] = acc;
    }
}

// rf_moe_matvec_situ_q4_k_grouped: workgroup row u takes group u's expert, and its picks in
// chunks of up to group_chunk: each lane loads its share of a block once and takes its dot
// product with each pick's input, in the one-token order. Chunks after the first read the
// rows again, from cache.
using rf_groups::group_chunk;
using rf_groups::next_picks;

// A row's blocks against each of m picks' inputs (pick / n_used is the pick's token).
inline __device__ void chunk_dots(const uint8_t *row_weights, unsigned blocks, const float *x,
                                  size_t x_stride, uint32_t n_used,
                                  const unsigned (&pick)[group_chunk], unsigned m, unsigned sub,
                                  float (&acc)[group_chunk])
{
    const float *input[group_chunk];
#pragma unroll
    for (unsigned i = 0; i < group_chunk; i++) {
        input[i] = x + (pick[i] / n_used) * x_stride;
    }
    for (unsigned b = 0; b < blocks; b++) {
        const block_load l = load_block(row_weights, sub);
#pragma unroll
        for (unsigned i = 0; i < group_chunk; i++) {
            if (i < m) {
                acc[i] += block_dot(l, input[i], sub);
            }
            input[i] += block_weights;
        }
        row_weights += block_bytes;
    }
}

template <unsigned row_blocks_fixed>
__device__ void moe_situ_q4_k_grouped_body(unsigned bx, unsigned by, const uint8_t *weights,
                                           size_t expert_stride, uint32_t rows, uint32_t row_blocks,
                                           const rf_moe_groups *groups, uint32_t n_used,
                                           const float *x, size_t x_stride, situ_params sp,
                                           float *y)
{
    const unsigned u = by;
    if (u >= groups->count) {
        return;
    }
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned group = bx * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned half = rows / 2;
    const unsigned row = (group % 2) * half + group / 2;
    const unsigned blocks = row_blocks_fixed > 0 ? row_blocks_fixed : row_blocks;
    const auto expert = static_cast<size_t>(groups->expert[u]);
    const uint8_t *first_block =
        weights + expert * expert_stride + static_cast<size_t>(row) * blocks * block_bytes;

    uint64_t left = groups->members[u];
    while (left != 0) {
        unsigned pick[group_chunk];
        const unsigned m = next_picks(left, pick);
        float acc[group_chunk] = {};
        if (group < rows) {
            chunk_dots(first_block, blocks, x, x_stride, n_used, pick, m, sub, acc);
        }
#pragma unroll
        for (unsigned i = 0; i < group_chunk; i++) {
            float a = acc[i];
            for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
                a += __shfl_xor(a, static_cast<int>(offset), static_cast<int>(lanes_per_row));
            }
            const float up =
                __shfl_xor(a, static_cast<int>(lanes_per_row), static_cast<int>(wave_size));
            if (i < m && group < rows && sub == 0 && group % 2 == 0) {
                y[static_cast<size_t>(pick[i]) * half + group / 2] = situ(a, up, sp);
            }
        }
    }
}

// Each of a chunk's m picks' input sums of 16 (chunk_sum), into sums[i * chunks + c], once for
// the workgroup.
inline __device__ void chunk_input_sums(const float *x, size_t x_stride, uint32_t n_used,
                                        const unsigned (&pick)[group_chunk], unsigned m,
                                        unsigned chunks, float *sums)
{
    __syncthreads(); // the last chunk's sums are used up
    for (unsigned i = threadIdx.x; i < m * chunks; i += threads) {
        const unsigned p = i / chunks;
        const unsigned at = (i % chunks) * 16;
        sums[i] = chunk_sum(x + (pick[p] / n_used) * x_stride + at);
    }
    __syncthreads();
}

// chunk_dots for R rows from one read of each pick's input, with the sums given.
template <unsigned R>
inline __device__ void
chunk_dots_rows(const uint8_t *const (&first_block)[R], unsigned blocks, const float *x,
                size_t x_stride, uint32_t n_used, const unsigned (&pick)[group_chunk], unsigned m,
                unsigned sub, const float *sums, float (&acc)[R][group_chunk])
{
    const unsigned chunks = blocks * 16;
    const unsigned lane_chunk = 4 * (sub / 2) + sub % 2; // x + 64 * group + pos, in 16s
    const float *input[group_chunk];
#pragma unroll
    for (unsigned i = 0; i < group_chunk; i++) {
        input[i] = x + (pick[i] / n_used) * x_stride;
    }
    const uint8_t *row_weights[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        row_weights[r] = first_block[r];
    }
    for (unsigned b = 0; b < blocks; b++) {
        block_load l[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            l[r] = load_block(row_weights[r], sub);
            row_weights[r] += block_bytes;
        }
#pragma unroll
        for (unsigned i = 0; i < group_chunk; i++) {
            if (i < m) {
                const unsigned at = i * chunks + b * 16 + lane_chunk;
                float out[R];
                block_dot_rows<R>(l, input[i], sub, sums[at], sums[at + 2], out);
#pragma unroll
                for (unsigned r = 0; r < R; r++) {
                    acc[r][i] += out[r];
                }
            }
            input[i] += block_weights;
        }
    }
}

// Row group `group`'s sums of a chunk's picks, reduced over its 8 lanes; the even group of each
// SITU pair writes situ(gate, up) for each pick.
inline __device__ void write_situ(const float (&acc)[group_chunk], unsigned group, uint32_t rows,
                                  const unsigned (&pick)[group_chunk], unsigned m, unsigned sub,
                                  situ_params sp, float *y)
{
    const unsigned half = rows / 2;
#pragma unroll
    for (unsigned i = 0; i < group_chunk; i++) {
        float a = acc[i];
        for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
            a += __shfl_xor(a, static_cast<int>(offset), static_cast<int>(lanes_per_row));
        }
        const float up =
            __shfl_xor(a, static_cast<int>(lanes_per_row), static_cast<int>(wave_size));
        if (i < m && group < rows && sub == 0 && group % 2 == 0) {
            y[static_cast<size_t>(pick[i]) * half + group / 2] = situ(a, up, sp);
        }
    }
}

// moe_situ_q4_k_grouped_body with each group of 8 lanes computing R row groups
// (rows_per_workgroup apart, so a wave's weight loads stay consecutive rows; a group and its
// SITU partner stay 8 lanes apart) from one read of each pick's input, and each chunk's input
// sums computed once per workgroup into LDS (sums: group_chunk * blocks * 16 floats). Same
// bits. bx counts workgroups of R * rows_per_workgroup row groups.
template <unsigned row_blocks_fixed, unsigned R>
__device__ void moe_situ_q4_k_grouped_rows_body(unsigned bx, unsigned by, const uint8_t *weights,
                                                size_t expert_stride, uint32_t rows,
                                                uint32_t row_blocks, const rf_moe_groups *groups,
                                                uint32_t n_used, const float *x, size_t x_stride,
                                                situ_params sp, float *y, float *sums)
{
    const unsigned u = by;
    if (u >= groups->count) {
        return;
    }
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned first = bx * rows_per_workgroup * R + threadIdx.x / lanes_per_row;
    const unsigned half = rows / 2;
    const unsigned blocks = row_blocks_fixed > 0 ? row_blocks_fixed : row_blocks;
    const auto expert = static_cast<size_t>(groups->expert[u]);
    const uint8_t *first_block[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        // a row group past the end reads the last pair's row and writes nothing
        const unsigned wanted = first + r * rows_per_workgroup;
        const unsigned group = wanted < rows ? wanted : rows - 2 + (first % 2);
        const unsigned row = (group % 2) * half + group / 2;
        first_block[r] =
            weights + expert * expert_stride + static_cast<size_t>(row) * blocks * block_bytes;
    }

    uint64_t left = groups->members[u];
    while (left != 0) {
        unsigned pick[group_chunk];
        const unsigned m = next_picks(left, pick);
        chunk_input_sums(x, x_stride, n_used, pick, m, blocks * 16, sums);
        float acc[R][group_chunk] = {};
        chunk_dots_rows<R>(first_block, blocks, x, x_stride, n_used, pick, m, sub, sums, acc);
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            write_situ(acc[r], first + r * rows_per_workgroup, rows, pick, m, sub, sp, y);
        }
    }
}

} // namespace rf_q4k

#endif

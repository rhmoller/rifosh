#ifndef RF_KERNELS_MOE_Q4_K_H
#define RF_KERNELS_MOE_Q4_K_H

// The device code of the Q4_K expert products (moe_q4_k.hip, where the layout is described),
// shared with the fused decode kernel (inkling_moe_decode.hip). Each kernel's work is a function of
// its workgroup's coordinates (bx, by), so that another kernel can run it as one of its
// phases with the same bits.

#include "device.h"
#include "moe_groups.h"
#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_q4k
{

constexpr unsigned block_bytes = 144;
constexpr unsigned block_weights = 256;
constexpr unsigned threads = 256;
constexpr unsigned wave_size = rf_device::wave;
constexpr unsigned lanes_per_row = 8;
constexpr unsigned rows_per_workgroup = threads / lanes_per_row;

using rf_device::half_to_float;

// The 6-bit scale and min of sub-block j (0..7) from the 12 packed bytes s0..s2 (rf_quant.h).
inline __device__ void scale_min(unsigned j, uint32_t s0, uint32_t s1, uint32_t s2, unsigned &sc,
                                 unsigned &m)
{
    const auto byte = [&](unsigned i) -> unsigned {
        uint32_t word = s2;
        if (i < 4) {
            word = s0;
        } else if (i < 8) {
            word = s1;
        }
        return (word >> (8 * (i % 4))) & 0xFFU;
    };
    if (j < 4) {
        sc = byte(j) & 63U;
        m = byte(j + 4) & 63U;
    } else {
        sc = (byte(j + 4) & 15U) | ((byte(j - 4) >> 6) << 4);
        m = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
    }
}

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

// A lane's 16 bytes of a block, and the block's header.
struct block_load {
    uint4 header;
    uint4 q;
};

inline __device__ block_load load_block(const uint8_t *block, unsigned sub)
{
    const unsigned group = sub / 2;
    const unsigned pos = (sub % 2) * 16;
    return {*reinterpret_cast<const uint4 *>(block),
            *reinterpret_cast<const uint4 *>(block + size_t{16 + 32 * group + pos})};
}

// One lane's share (32 weights) of a block's dot product with x, which points at the block's
// first input. sub is the lane's index within its row, 0..7.
inline __device__ float block_dot(const block_load &l, const float *x, unsigned sub)
{
    const uint4 header = l.header;
    const unsigned group = sub / 2;      // 64-weight group, 0..3
    const unsigned pos = (sub % 2) * 16; // first of this lane's 16 bytes within the group
    const uint32_t words[4] = {l.q.x, l.q.y, l.q.z, l.q.w};
    const auto *x_low = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos});
    const auto *x_high = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos + 32});

    float dot_low = 0.0f;
    float dot_high = 0.0f;
    float sum_low = 0.0f;
    float sum_high = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = x_low[w];
        const float4 b = x_high[w];
        const uint32_t v = words[w];
        dot_low += static_cast<float>(v & 15U) * a.x + static_cast<float>((v >> 8) & 15U) * a.y +
                   static_cast<float>((v >> 16) & 15U) * a.z +
                   static_cast<float>((v >> 24) & 15U) * a.w;
        dot_high += static_cast<float>((v >> 4) & 15U) * b.x +
                    static_cast<float>((v >> 12) & 15U) * b.y +
                    static_cast<float>((v >> 20) & 15U) * b.z + static_cast<float>(v >> 28) * b.w;
        sum_low += (a.x + a.y) + (a.z + a.w);
        sum_high += (b.x + b.y) + (b.z + b.w);
    }

    unsigned sc_low = 0;
    unsigned m_low = 0;
    unsigned sc_high = 0;
    unsigned m_high = 0;
    scale_min(2 * group, header.y, header.z, header.w, sc_low, m_low);
    scale_min(2 * group + 1, header.y, header.z, header.w, sc_high, m_high);
    const float d = half_to_float(header.x);
    const float dmin = half_to_float(header.x >> 16);
    return d * (static_cast<float>(sc_low) * dot_low + static_cast<float>(sc_high) * dot_high) -
           dmin * (static_cast<float>(m_low) * sum_low + static_cast<float>(m_high) * sum_high);
}

// The sum of the 16 inputs from x on, as block_dot adds them up (x 16-byte aligned).
inline __device__ float chunk_sum(const float *x)
{
    const auto *v = reinterpret_cast<const float4 *>(x);
    float sum = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = v[w];
        sum += (a.x + a.y) + (a.z + a.w);
    }
    return sum;
}

// block_dot for R rows (their loads in l) against the same x, which is read once, with the
// lane's two input sums given (chunk_sum of x + 64 * group + pos and of 32 further on): out[r]
// is block_dot(l[r], x, sub), bit for bit (the same expressions).
template <unsigned R>
inline __device__ void block_dot_rows(const block_load (&l)[R], const float *x, unsigned sub,
                                      float sum_low, float sum_high, float (&out)[R])
{
    const unsigned group = sub / 2;
    const unsigned pos = (sub % 2) * 16;
    const auto *x_low = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos});
    const auto *x_high = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos + 32});

    float dot_low[R] = {};
    float dot_high[R] = {};
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = x_low[w];
        const float4 b = x_high[w];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const uint32_t words[4] = {l[r].q.x, l[r].q.y, l[r].q.z, l[r].q.w};
            const uint32_t v = words[w];
            dot_low[r] += static_cast<float>(v & 15U) * a.x +
                          static_cast<float>((v >> 8) & 15U) * a.y +
                          static_cast<float>((v >> 16) & 15U) * a.z +
                          static_cast<float>((v >> 24) & 15U) * a.w;
            dot_high[r] += static_cast<float>((v >> 4) & 15U) * b.x +
                           static_cast<float>((v >> 12) & 15U) * b.y +
                           static_cast<float>((v >> 20) & 15U) * b.z +
                           static_cast<float>(v >> 28) * b.w;
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint4 header = l[r].header;
        unsigned sc_low = 0;
        unsigned m_low = 0;
        unsigned sc_high = 0;
        unsigned m_high = 0;
        scale_min(2 * group, header.y, header.z, header.w, sc_low, m_low);
        scale_min(2 * group + 1, header.y, header.z, header.w, sc_high, m_high);
        const float d = half_to_float(header.x);
        const float dmin = half_to_float(header.x >> 16);
        out[r] =
            d * (static_cast<float>(sc_low) * dot_low[r] +
                 static_cast<float>(sc_high) * dot_high[r]) -
            dmin * (static_cast<float>(m_low) * sum_low + static_cast<float>(m_high) * sum_high);
    }
}

inline __device__ float block_partial(const uint8_t *block, const float *x, unsigned sub)
{
    return block_dot(load_block(block, sub), x, sub);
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

// For the launchers, each file its own (see ops_common.h).
namespace
{

// The current device's wave size, asked once per process.
[[maybe_unused]] int device_wave_size()
{
    static const int size = [] {
        int value = 0;
        return hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize, 0) == hipSuccess ? value
                                                                                          : 0;
    }();
    return size;
}

} // namespace

#endif

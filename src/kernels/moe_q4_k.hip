// Mixture-of-experts matrix-vector product with Q4_K weights (see rf_kernels.h, rf_quant.h).
//
// Eight lanes compute one output row, so a wave of 32 works on four rows and a workgroup of
// 256 threads on 32. For each Q4_K block of its row, a lane loads 16 of the block's 128 nibble
// bytes (32 weights: 16 from the low and 16 from the high half of a 64-weight group) in one
// 16-byte load, plus the block's 16-byte header (d, dmin, packed scales), which its 7 partners
// load from the same address. Per 32-weight sub-block the scale and min factor out:
//
//   sum_i (d*sc*q_i - dmin*m) * x_i = d*sc * sum_i q_i*x_i - dmin*m * sum_i x_i
//
// How this layout was chosen (bench_moe gate+up, decode shape, ROCm clang, 2026-12-03):
//   one wave per row, 4 bytes per lane, 9 blocks unrolled   178 GB/s  (134 VGPRs, 10 waves)
//   the same, not unrolled                                   199 GB/s  ( 36 VGPRs, 16 waves)
//   8 lanes per row, 16 bytes per lane, not unrolled         213 GB/s  ( 61 VGPRs, 16 waves)
//   8 lanes per row, 16 bytes per lane, unrolled by 3        215 GB/s  (139 VGPRs, 10 waves)
//   8 lanes per row, fully unrolled: 256 VGPRs and 516 bytes of scratch per lane, 84 GB/s.
// Giving each wave several consecutive rows instead lost bandwidth (181 -> 161 GB/s at 16).
//
// rf_moe_matvec_situ_q4_k runs the same kernel with row groups paired: group 2j computes gate
// row j and group 2j + 1 up row j (rows / 2 + j). One shuffle across 8 lanes brings up next to
// gate, and lane 0 of the even group writes situ(gate, up). Each workgroup still streams 32
// rows, now 16 consecutive gate rows and the 16 up rows that go with them.
//
// The kernel is compiled for wave32, the only wave size of gfx1151 (RDNA 3.5), so the
// launcher refuses a device that runs another size.

#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned block_bytes = 144;
constexpr unsigned block_weights = 256;
constexpr unsigned threads = 256;
constexpr unsigned wave_size = 32;
constexpr unsigned lanes_per_row = 8;
constexpr unsigned rows_per_workgroup = threads / lanes_per_row;

__device__ float half_to_float(uint32_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits)));
}

// The 6-bit scale and min of sub-block j (0..7) from the 12 packed bytes s0..s2 (rf_quant.h).
__device__ void scale_min(unsigned j, uint32_t s0, uint32_t s1, uint32_t s2, unsigned &sc,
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
__device__ float situ(float gate, float up, situ_params p)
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

__device__ block_load load_block(const uint8_t *block, unsigned sub)
{
    const unsigned group = sub / 2;
    const unsigned pos = (sub % 2) * 16;
    return {*reinterpret_cast<const uint4 *>(block),
            *reinterpret_cast<const uint4 *>(block + size_t{16 + 32 * group + pos})};
}

// One lane's share (32 weights) of a block's dot product with x, which points at the block's
// first input. sub is the lane's index within its row, 0..7.
__device__ float block_dot(const block_load &l, const float *x, unsigned sub)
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

__device__ float block_partial(const uint8_t *block, const float *x, unsigned sub)
{
    return block_dot(load_block(block, sub), x, sub);
}

// row_blocks_fixed > 0 fixes the blocks per row at compile time (the model's 9), unrolled by
// 3; 0 takes row_blocks at run time. with_situ pairs gate and up rows (see the top) and writes
// rows / 2 SITU values per expert instead of rows sums.
template <unsigned row_blocks_fixed, bool with_situ>
__global__
__launch_bounds__(threads) void moe_matvec_q4_k(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t row_blocks,
                                                const int32_t *ids, const float *x, size_t x_stride,
                                                uint32_t ids_per_x, situ_params sp, float *y)
{
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned group = blockIdx.x * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned half = rows / 2;
    const unsigned row = with_situ ? (group % 2) * half + group / 2 : group;
    const unsigned selected = blockIdx.y;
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

// A row's blocks against each of m picks' inputs (pick / n_used is the pick's token).
__device__ void chunk_dots(const uint8_t *row_weights, unsigned blocks, const float *x,
                           size_t x_stride, uint32_t n_used, const unsigned (&pick)[group_chunk],
                           unsigned m, unsigned sub, float (&acc)[group_chunk])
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
__global__ __launch_bounds__(threads) void moe_situ_q4_k_grouped(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t row_blocks,
    const rf_moe_groups *groups, uint32_t n_used, const float *x, size_t x_stride, situ_params sp,
    float *y)
{
    const unsigned u = blockIdx.y;
    if (u >= groups->count) {
        return;
    }
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned group = blockIdx.x * rows_per_workgroup + threadIdx.x / lanes_per_row;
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

// Several dense matrices in one launch (rf_matvec_q4_k_segments): workgroup g works on
// segment s where first_group[s] <= g < first_group[s + 1], with the plain kernel's layout.
struct segment_table {
    rf_q4_k_segment segment[RF_Q4_K_MAX_SEGMENTS];
    uint32_t first_group[RF_Q4_K_MAX_SEGMENTS + 1];
    uint32_t count;
};

// With T tokens each lane loads its share of a block once and takes its dot product with
// every token's input, each in the one-token order.
// The code shape matters: under -ffp-contract=fast, which multiplies fuse into adds follows
// it, and every T must give the bits of T = 1 (tests/gpu/test_batch.c). Moving the token
// loop into a helper broke that, so it stays in one piece.
template <unsigned row_blocks_fixed, unsigned T>
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
__global__ __launch_bounds__(threads) void segments_q4_k(segment_table table, uint32_t row_blocks)
{
    unsigned s = 0;
    while (s + 1 < table.count && blockIdx.x >= table.first_group[s + 1]) {
        s++;
    }
    const rf_q4_k_segment seg = table.segment[s];
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned row =
        (blockIdx.x - table.first_group[s]) * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned blocks = row_blocks_fixed > 0 ? row_blocks_fixed : row_blocks;

    float acc[T] = {};
    if (row < seg.rows) {
        const uint8_t *row_weights = seg.weights + static_cast<size_t>(row) * blocks * block_bytes;
        const float *input = seg.x;
        if constexpr (row_blocks_fixed > 0 && T == 1) {
            // as moe_matvec_q4_k: unrolled by 3 (a template value in the pragma is not)
#pragma unroll 3
            for (unsigned b = 0; b < row_blocks_fixed; b++) {
                acc[0] += block_partial(row_weights, input, sub);
                row_weights += block_bytes;
                input += block_weights;
            }
        } else if constexpr (row_blocks_fixed > 0) {
            for (unsigned b = 0; b < row_blocks_fixed; b++) {
                const block_load l = load_block(row_weights, sub);
#pragma unroll
                for (unsigned t = 0; t < T; t++) {
                    acc[t] += block_dot(l, input + t * seg.x_stride, sub);
                    if (t % 4 == 3) {
                        // keep the next tokens' input loads below: hoisted, 8 tokens' loads
                        // took 256 VGPRs and spilled to scratch
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                row_weights += block_bytes;
                input += block_weights;
            }
        } else {
            for (unsigned b = 0; b < blocks; b++) {
                const block_load l = load_block(row_weights, sub);
#pragma unroll
                for (unsigned t = 0; t < T; t++) {
                    acc[t] += block_dot(l, input + t * seg.x_stride, sub);
                    if (t % 4 == 3) {
                        // keep the next tokens' input loads below: hoisted, 8 tokens' loads
                        // took 256 VGPRs and spilled to scratch
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                row_weights += block_bytes;
                input += block_weights;
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
            acc[t] += __shfl_xor(acc[t], static_cast<int>(offset), static_cast<int>(lanes_per_row));
        }
        if (row < seg.rows && sub == 0) {
            seg.y[t * seg.y_stride + row] = acc[t];
        }
    }
}

bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// The current device's wave size, asked once per process.
int device_wave_size()
{
    static const int size = [] {
        int value = 0;
        return hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize, 0) == hipSuccess ? value
                                                                                          : 0;
    }();
    return size;
}

// Shared by both launchers; sp is used only with_situ.
template <bool with_situ>
hipError_t launch(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                  const int32_t *ids, uint32_t n_ids, const float *x, size_t x_stride,
                  uint32_t ids_per_x, situ_params sp, float *y, hipStream_t stream)
{
    if (k == 0 || k % block_weights != 0 || !aligned16(weights) || expert_stride % 16 != 0 ||
        !aligned16(x) || x_stride % 4 != 0 || ids_per_x == 0) {
        return hipErrorInvalidValue;
    }
    if (with_situ && (rows % 2 != 0 || !(sp.beta > 0.0f))) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    if (device_wave_size() != static_cast<int>(wave_size)) {
        return hipErrorInvalidDeviceFunction;
    }
    const dim3 grid((rows + rows_per_workgroup - 1) / rows_per_workgroup, n_ids);
    const uint32_t row_blocks = k / block_weights;

    if (row_blocks == 9) { // k = 2304, the model's hidden size
        moe_matvec_q4_k<9, with_situ><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, ids, x, x_stride, ids_per_x, sp, y);
    } else {
        moe_matvec_q4_k<0, with_situ><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, ids, x, x_stride, ids_per_x, sp, y);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_moe_matvec_q4_k(const uint8_t *weights, size_t expert_stride,
                                         uint32_t rows, uint32_t k, const int32_t *ids,
                                         uint32_t n_ids, const float *x, size_t x_stride, float *y,
                                         hipStream_t stream)
{
    return launch<false>(weights, expert_stride, rows, k, ids, n_ids, x, x_stride, 1, situ_params{},
                         y, stream);
}

extern "C" hipError_t rf_moe_matvec_situ_q4_k(const uint8_t *weights, size_t expert_stride,
                                              uint32_t rows, uint32_t k, const int32_t *ids,
                                              uint32_t n_ids, const float *x, size_t x_stride,
                                              float beta, float linear_beta, float *s,
                                              hipStream_t stream)
{
    // launch refuses beta <= 0 (and NaN); the reciprocal is only taken of a valid one.
    const situ_params sp = {beta, beta > 0.0f ? 1.0f / beta : 0.0f, linear_beta,
                            linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f};
    return launch<true>(weights, expert_stride, rows, k, ids, n_ids, x, x_stride, 1, sp, s, stream);
}

extern "C" hipError_t rf_moe_matvec_situ_q4_k_tokens(const uint8_t *weights, size_t expert_stride,
                                                     uint32_t rows, uint32_t k, const int32_t *ids,
                                                     uint32_t n_ids, uint32_t tokens,
                                                     const float *x, size_t x_stride, float beta,
                                                     float linear_beta, float *s,
                                                     hipStream_t stream)
{
    const situ_params sp = {beta, beta > 0.0f ? 1.0f / beta : 0.0f, linear_beta,
                            linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f};
    if (tokens == 0 || tokens > 64) {
        return hipErrorInvalidValue;
    }
    return launch<true>(weights, expert_stride, rows, k, ids, n_ids * tokens, x, x_stride, n_ids,
                        sp, s, stream);
}

namespace
{

template <unsigned T>
void segments_launch(const segment_table &table, uint32_t groups, uint32_t row_blocks,
                     hipStream_t stream)
{
    if (row_blocks == 9) {
        segments_q4_k<9, T><<<groups, threads, 0, stream>>>(table, row_blocks);
    } else {
        segments_q4_k<0, T><<<groups, threads, 0, stream>>>(table, row_blocks);
    }
}

} // namespace

extern "C" hipError_t rf_matvec_q4_k_segments_tokens(const struct rf_q4_k_segment *segments,
                                                     uint32_t count, uint32_t k, uint32_t tokens,
                                                     hipStream_t stream)
{
    if (count > RF_Q4_K_MAX_SEGMENTS || k == 0 || k % block_weights != 0 || tokens == 0 ||
        tokens > RF_Q4_K_MAX_TOKENS) {
        return hipErrorInvalidValue;
    }
    segment_table table = {};
    uint32_t groups = 0;
    for (uint32_t s = 0; s < count; s++) {
        rf_q4_k_segment seg = segments[s];
        if (seg.x_stride == 0) {
            seg.x_stride = k;
        }
        if (seg.y_stride == 0) {
            seg.y_stride = seg.rows;
        }
        if (!aligned16(seg.weights) || !aligned16(seg.x) || seg.x_stride % 4 != 0) {
            return hipErrorInvalidValue;
        }
        table.segment[table.count] = seg;
        table.first_group[table.count] = groups;
        table.count += seg.rows > 0 ? 1 : 0;
        groups += (seg.rows + rows_per_workgroup - 1) / rows_per_workgroup;
    }
    if (groups == 0) {
        return hipSuccess;
    }
    if (device_wave_size() != static_cast<int>(wave_size)) {
        return hipErrorInvalidDeviceFunction;
    }
    table.first_group[table.count] = groups;
    const uint32_t row_blocks = k / block_weights;
    static_assert(RF_Q4_K_MAX_TOKENS == 8);
    switch (tokens) {
    case 1:
        segments_launch<1>(table, groups, row_blocks, stream);
        break;
    case 2:
        segments_launch<2>(table, groups, row_blocks, stream);
        break;
    case 3:
        segments_launch<3>(table, groups, row_blocks, stream);
        break;
    case 4:
        segments_launch<4>(table, groups, row_blocks, stream);
        break;
    case 5:
        segments_launch<5>(table, groups, row_blocks, stream);
        break;
    case 6:
        segments_launch<6>(table, groups, row_blocks, stream);
        break;
    case 7:
        segments_launch<7>(table, groups, row_blocks, stream);
        break;
    default:
        segments_launch<8>(table, groups, row_blocks, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t
rf_moe_matvec_situ_q4_k_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                uint32_t k, const rf_moe_groups *groups, uint32_t n_picks,
                                uint32_t n_used, const float *x, size_t x_stride, float beta,
                                float linear_beta, float *s, hipStream_t stream)
{
    if (k == 0 || k % block_weights != 0 || !aligned16(weights) || expert_stride % 16 != 0 ||
        !aligned16(x) || x_stride % 4 != 0 || n_used == 0 || n_picks > RF_MOE_MAX_PICKS ||
        rows % 2 != 0 || !(beta > 0.0f) || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    if (device_wave_size() != static_cast<int>(wave_size)) {
        return hipErrorInvalidDeviceFunction;
    }
    const situ_params sp = {beta, 1.0f / beta, linear_beta,
                            linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f};
    const dim3 grid((rows + rows_per_workgroup - 1) / rows_per_workgroup, n_picks);
    const uint32_t row_blocks = k / block_weights;
    if (row_blocks == 9) {
        moe_situ_q4_k_grouped<9><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    } else {
        moe_situ_q4_k_grouped<0><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q4_k_segments(const struct rf_q4_k_segment *segments,
                                              uint32_t count, uint32_t k, hipStream_t stream)
{
    return rf_matvec_q4_k_segments_tokens(segments, count, k, 1, stream);
}

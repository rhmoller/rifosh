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

#include "moe_q4_k.h"
#include "rf_kernels.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using namespace rf_q4k;

template <unsigned row_blocks_fixed, bool with_situ>
__global__
__launch_bounds__(threads) void moe_matvec_q4_k(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t row_blocks,
                                                const int32_t *ids, const float *x, size_t x_stride,
                                                uint32_t ids_per_x, situ_params sp, float *y)
{
    moe_matvec_q4_k_body<row_blocks_fixed, with_situ>(blockIdx.x, blockIdx.y, weights,
                                                      expert_stride, rows, row_blocks, ids, x,
                                                      x_stride, ids_per_x, sp, y);
}

// R = 2 (moe_situ_q4_k_grouped_rows_body) from this many tokens on: with fewer, most
// experts hold one or two picks, where two rows gain nothing (n = 2: 26.79 -> 26.92 ms a
// batch), and from 4 on the experts that several tokens share gain (n = 8: 49.90 -> 48.93).
constexpr uint32_t grouped_rows_from = 4;

template <unsigned row_blocks_fixed, unsigned grouped_rows>
__global__ __launch_bounds__(threads) void moe_situ_q4_k_grouped(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t row_blocks,
    const rf_moe_groups *groups, uint32_t n_used, const float *x, size_t x_stride, situ_params sp,
    float *y)
{
    if constexpr (grouped_rows == 1) {
        moe_situ_q4_k_grouped_body<row_blocks_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride,
                                                     rows, row_blocks, groups, n_used, x, x_stride,
                                                     sp, y);
    } else {
        extern __shared__ float grouped_sums[];
        moe_situ_q4_k_grouped_rows_body<row_blocks_fixed, grouped_rows>(
            blockIdx.x, blockIdx.y, weights, expert_stride, rows, row_blocks, groups, n_used, x,
            x_stride, sp, y, grouped_sums);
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
// every token's input, each in the one-token order, so that every T gives the bits of T = 1
// (tests/gpu/test_batch.c).
//
// With T > 1 the input reads, not the weights, bound the kernel: a lane reads 4 bytes of x
// per weight per token, from the cache, for each of its workgroup's rows, and the cache
// delivers ~64 bytes a clock per CU. bench: 213 GB/s at T = 1, 142 at T = 4, 101 at T = 8
// (notes/2026-12-04-batch-segments.md). Two remedies, chosen per T by segment_plan:
//   rows    each group of 8 lanes computes this many rows (rows_per_workgroup apart, so a
//           wave's weight loads stay consecutive rows) from one read of x (block_dot_rows);
//   sums    each token's sums of 16 inputs (block_dot's sum_low and sum_high, the same for
//           every row) once per workgroup, in LDS: without them two rows' sums take the
//           registers that the second row was to save;
//   prefetch  the next block's weights are loaded before this block's tokens are computed;
//   barrier   a sched_barrier after this many tokens keeps the next tokens' input loads from
//           being hoisted (8 tokens' loads took 256 VGPRs and spilled).
// The register allocation, and so the speed, changes erratically with each choice; the table
// is the best measured for each T (bench in the note). {1, false, false, 4} is the original
// kernel. It stays in one piece: with the token loop in an inlined helper the bits hold, but
// the sched_barrier no longer keeps the loads back (256 VGPRs at T = 8, and scratch).
struct segment_plan {
    unsigned rows;
    bool sums;
    bool prefetch;
    unsigned barrier;
};

constexpr segment_plan segment_plans[RF_Q4_K_MAX_TOKENS + 1] = {
    {1, false, false, 4}, // (T = 0, unused)
    {1, false, false, 4}, // T = 1 has its own path
    {1, false, false, 4}, // T = 2: the original is best
    {2, true, true, 2},   // T = 3
    {2, true, true, 4},   // T = 4
    {2, true, false, 2},  // T = 5
    {2, true, false, 2},  // T = 6
    {2, true, false, 4},  // T = 7
    {2, true, false, 2},  // T = 8: barrier 4 is 3% faster but spills under clang 23
};

// One function on purpose: segment_plans were scanned on this shape, and the register
// allocation, so the speed, moves with it.
template <unsigned row_blocks_fixed, unsigned T>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): see above
__global__ __launch_bounds__(threads) void segments_q4_k(segment_table table, uint32_t row_blocks)
{
    unsigned s = 0;
    while (s + 1 < table.count && blockIdx.x >= table.first_group[s + 1]) {
        s++;
    }
    const rf_q4_k_segment seg = table.segment[s];
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned blocks = row_blocks_fixed > 0 ? row_blocks_fixed : row_blocks;
    const float *input = seg.x;

    if constexpr (T == 1) {
        const unsigned row =
            (blockIdx.x - table.first_group[s]) * rows_per_workgroup + threadIdx.x / lanes_per_row;
        float acc = 0.0f;
        if (row < seg.rows) {
            const uint8_t *row_weights =
                seg.weights + static_cast<size_t>(row) * blocks * block_bytes;
            if constexpr (row_blocks_fixed > 0) {
                // as moe_matvec_q4_k: unrolled by 3 (a template value in the pragma is not)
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
        if (row < seg.rows && sub == 0) {
            seg.y[row] = acc;
        }
    } else {
        constexpr segment_plan plan = segment_plans[T];
        constexpr unsigned lane_rows = plan.rows;
        const unsigned first =
            (blockIdx.x - table.first_group[s]) * rows_per_workgroup * lane_rows +
            threadIdx.x / lanes_per_row;
        // A row past the end reads the last row (so that every lane takes part in the
        // shuffles) and writes nothing.
        const uint8_t *row_weights[lane_rows];
#pragma unroll
        for (unsigned r = 0; r < lane_rows; r++) {
            const unsigned row = first + r * rows_per_workgroup;
            row_weights[r] =
                seg.weights +
                static_cast<size_t>(row < seg.rows ? row : seg.rows - 1) * blocks * block_bytes;
        }
        extern __shared__ float sums[]; // [T][blocks * 16] with plan.sums
        const unsigned chunks = blocks * 16;
        if constexpr (plan.sums) {
            for (unsigned i = threadIdx.x; i < T * chunks; i += threads) {
                const unsigned token = i / chunks;
                const unsigned at = (i % chunks) * 16;
                sums[i] = chunk_sum(input + token * seg.x_stride + at);
            }
            __syncthreads();
        }
        const unsigned lane_chunk = 4 * (sub / 2) + sub % 2; // x + 64 * group + pos, in 16s
        float acc[lane_rows][T] = {};
        block_load next[lane_rows];
        if constexpr (plan.prefetch) {
#pragma unroll
            for (unsigned r = 0; r < lane_rows; r++) {
                next[r] = load_block(row_weights[r], sub);
            }
        }
        for (unsigned b = 0; b < blocks; b++) {
            block_load l[lane_rows];
#pragma unroll
            for (unsigned r = 0; r < lane_rows; r++) {
                if constexpr (plan.prefetch) {
                    l[r] = next[r];
                    if (b + 1 < blocks) {
                        row_weights[r] += block_bytes;
                        next[r] = load_block(row_weights[r], sub);
                    }
                } else {
                    next[r] = load_block(row_weights[r], sub);
                    l[r] = next[r];
                    row_weights[r] += block_bytes;
                }
            }
#pragma unroll
            for (unsigned t = 0; t < T; t++) {
                const float *x_t = input + t * seg.x_stride;
                if constexpr (plan.sums) {
                    float out[lane_rows];
                    const unsigned at = t * chunks + b * 16 + lane_chunk;
                    const float *s_t = sums + at;
                    block_dot_rows<lane_rows>(l, x_t, sub, s_t[0], s_t[2], out);
#pragma unroll
                    for (unsigned r = 0; r < lane_rows; r++) {
                        acc[r][t] += out[r];
                    }
                } else {
#pragma unroll
                    for (unsigned r = 0; r < lane_rows; r++) {
                        acc[r][t] += block_dot(l[r], x_t, sub);
                    }
                }
                if (t % plan.barrier == plan.barrier - 1) {
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            input += block_weights;
        }
#pragma unroll
        for (unsigned r = 0; r < lane_rows; r++) {
            const unsigned row = first + r * rows_per_workgroup;
#pragma unroll
            for (unsigned t = 0; t < T; t++) {
                for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
                    acc[r][t] += __shfl_xor(acc[r][t], static_cast<int>(offset),
                                            static_cast<int>(lanes_per_row));
                }
                if (row < seg.rows && sub == 0) {
                    seg.y[t * seg.y_stride + row] = acc[r][t];
                }
            }
        }
    }
}

// Rows of a segment per workgroup with T tokens.
constexpr uint32_t segment_group_rows(uint32_t tokens)
{
    return rows_per_workgroup * (tokens > 1 ? segment_plans[tokens].rows : 1);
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
// rf_qwen4_gate_up_q4_k: row groups paired as with SITU, group 2j on gate row j and 2j + 1 on
// up row j, but of two tensors; workgroup row y the pick y, or past the picks the shared
// expert for token y - n_ids.
__global__ __launch_bounds__(threads) void qwen4_gate_up(rf_qwen4_gate_up_args a)
{
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned group = blockIdx.x * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned j = group / 2;
    const bool up = group % 2 != 0;
    const unsigned y = blockIdx.y;
    const bool shared = y >= a.n_ids;
    const unsigned blocks = a.k / block_weights;
    float acc = 0.0f;
    if (j < a.ff) {
        const uint8_t *weights = nullptr;
        const float *input = nullptr;
        if (shared) {
            weights = up ? a.shared_up : a.shared_gate;
            input = a.x + (y - a.n_ids) * a.x_stride;
        } else {
            weights = (up ? a.up : a.gate) + static_cast<size_t>(a.ids[y]) * a.expert_stride;
            input = a.x + (y / a.ids_per_x) * a.x_stride;
        }
        const uint8_t *row_weights = weights + static_cast<size_t>(j) * blocks * block_bytes;
        for (unsigned b = 0; b < blocks; b++) {
            acc += block_partial(row_weights, input, sub);
            row_weights += block_bytes;
            input += block_weights;
        }
    }
    for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(offset), static_cast<int>(lanes_per_row));
    }
    const float u = __shfl_xor(acc, static_cast<int>(lanes_per_row), static_cast<int>(wave_size));
    if (j < a.ff && sub == 0 && !up) {
        float *out = shared ? a.s_act + static_cast<size_t>(y - a.n_ids) * a.ff
                            : a.e_act + static_cast<size_t>(y) * a.ff;
        out[j] = acc / (1.0f + expf(-acc)) * u; // rf_qwen4_swiglu's silu(gate) * up
    }
}

// rf_qwen4_down_q4_k: moe_matvec_q4_k's rows (not paired), workgroup row y past the picks on
// the shared expert for token y - n_ids.
__global__ __launch_bounds__(threads) void qwen4_down(rf_qwen4_down_args a)
{
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned row = blockIdx.x * rows_per_workgroup + threadIdx.x / lanes_per_row;
    const unsigned y = blockIdx.y;
    const bool shared = y >= a.n_ids;
    const unsigned t = shared ? y - a.n_ids : y;
    const unsigned blocks = a.k / block_weights;
    float acc = 0.0f;
    if (row < a.rows) {
        const size_t row_at = static_cast<size_t>(row) * blocks * block_bytes;
        const uint8_t *row_weights =
            shared ? a.shared + row_at
                   : a.weights + static_cast<size_t>(a.ids[y]) * a.expert_stride + row_at;
        const float *input = (shared ? a.shared_x : a.x) + static_cast<size_t>(t) * a.k;
        for (unsigned b = 0; b < blocks; b++) {
            acc += block_partial(row_weights, input, sub);
            row_weights += block_bytes;
            input += block_weights;
        }
    }
    for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(offset), static_cast<int>(lanes_per_row));
    }
    if (row < a.rows && sub == 0) {
        (shared ? a.shared_y : a.y)[static_cast<size_t>(t) * a.rows + row] = acc;
    }
}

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

extern "C" hipError_t rf_moe_matvec_q4_k_tokens(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t k, const int32_t *ids,
                                                uint32_t n_ids, uint32_t tokens, const float *x,
                                                size_t x_stride, float *y, hipStream_t stream)
{
    if (tokens == 0 || tokens > 64) {
        return hipErrorInvalidValue;
    }
    return launch<false>(weights, expert_stride, rows, k, ids, n_ids * tokens, x, x_stride, n_ids,
                         situ_params{}, y, stream);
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
    const size_t lds = T > 1 && segment_plans[T].sums ? sizeof(float) * T * row_blocks * 16 : 0;
    if (row_blocks == 9) {
        segments_q4_k<9, T><<<groups, threads, lds, stream>>>(table, row_blocks);
    } else {
        segments_q4_k<0, T><<<groups, threads, lds, stream>>>(table, row_blocks);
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
        const uint32_t per_group = segment_group_rows(tokens);
        groups += (seg.rows + per_group - 1) / per_group;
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
    const uint32_t row_blocks = k / block_weights;
    const bool two = (n_picks + n_used - 1) / n_used >= grouped_rows_from;
    const uint32_t per_group = rows_per_workgroup * (two ? 2 : 1);
    const dim3 grid((rows + per_group - 1) / per_group, n_picks);
    const size_t lds = two ? sizeof(float) * group_chunk * row_blocks * 16 : 0;
    if (row_blocks == 9 && two) {
        moe_situ_q4_k_grouped<9, 2><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    } else if (row_blocks == 9) {
        moe_situ_q4_k_grouped<9, 1><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    } else if (two) {
        moe_situ_q4_k_grouped<0, 2><<<grid, threads, lds, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    } else {
        moe_situ_q4_k_grouped<0, 1><<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, row_blocks, groups, n_used, x, x_stride, sp, s);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q4_k_segments(const struct rf_q4_k_segment *segments,
                                              uint32_t count, uint32_t k, hipStream_t stream)
{
    return rf_matvec_q4_k_segments_tokens(segments, count, k, 1, stream);
}

extern "C" hipError_t rf_qwen4_gate_up_q4_k(const rf_qwen4_gate_up_args *args, hipStream_t stream)
{
    const rf_qwen4_gate_up_args &a = *args;
    const bool with_shared = a.shared_gate != nullptr;
    if (a.k == 0 || a.k % block_weights != 0 || !aligned16(a.gate) || !aligned16(a.up) ||
        a.expert_stride % 16 != 0 || !aligned16(a.x) || a.x_stride % 4 != 0 || a.ids_per_x == 0 ||
        (with_shared &&
         (!aligned16(a.shared_gate) || a.shared_up == nullptr || !aligned16(a.shared_up)))) {
        return hipErrorInvalidValue;
    }
    const uint32_t picks = a.n_ids + (with_shared ? a.tokens : 0);
    if (a.ff == 0 || picks == 0) {
        return hipSuccess;
    }
    if (device_wave_size() != static_cast<int>(wave_size)) {
        return hipErrorInvalidDeviceFunction;
    }
    const dim3 grid((2 * a.ff + rows_per_workgroup - 1) / rows_per_workgroup, picks);
    qwen4_gate_up<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_down_q4_k(const rf_qwen4_down_args *args, hipStream_t stream)
{
    const rf_qwen4_down_args &a = *args;
    if (a.k == 0 || a.k % block_weights != 0 || !aligned16(a.weights) ||
        a.expert_stride % 16 != 0 || !aligned16(a.shared) || a.shared == nullptr ||
        !aligned16(a.x) || !aligned16(a.shared_x)) {
        return hipErrorInvalidValue;
    }
    if (a.rows == 0 || a.n_ids + a.tokens == 0) {
        return hipSuccess;
    }
    if (device_wave_size() != static_cast<int>(wave_size)) {
        return hipErrorInvalidDeviceFunction;
    }
    const dim3 grid((a.rows + rows_per_workgroup - 1) / rows_per_workgroup, a.n_ids + a.tokens);
    qwen4_down<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

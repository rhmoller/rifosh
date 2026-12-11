// The Qwen4 experts' products with Q4_K weights (rf_qwen4_gate_up_q4_k and rf_qwen4_down_q4_k,
// rf_qwen4_ops.h): the picked experts and the shared one in one launch, on the rows and the
// block sums of moe_q4_k.hip (moe_q4_k.h).

#include "moe_q4_k.h"
#include "prim/math.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

using namespace rf_q4k;

// A lane's part of one row's product with its input: the row's blocks in order. blocks_fixed >
// 0 fixes their count at compile time (the model's 8 of a gate or up row, 2 of a down row),
// unrolled by row_unroll at most; 0 takes `blocks` at run time. The same sum either way.
constexpr unsigned gate_up_blocks = 8;
constexpr unsigned down_blocks = 2;
constexpr unsigned row_unroll = 4;

template <unsigned blocks_fixed>
__device__ float row_dot(const uint8_t *row_weights, const float *input, unsigned blocks,
                         unsigned sub)
{
    float acc = 0.0f;
    if constexpr (blocks_fixed > 0) {
#pragma unroll row_unroll
        for (unsigned b = 0; b < blocks_fixed; b++) {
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
    return acc;
}

// rf_qwen4_gate_up_q4_k: row groups paired as with SITU, group 2j on gate row j and 2j + 1 on
// up row j, but of two tensors; workgroup row y the pick y, or past the picks the shared
// expert for token y - n_ids.
template <unsigned blocks_fixed>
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
        acc = row_dot<blocks_fixed>(row_weights, input, blocks, sub);
    }
    for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(offset), static_cast<int>(lanes_per_row));
    }
    const float u = __shfl_xor(acc, static_cast<int>(lanes_per_row), static_cast<int>(wave_size));
    if (j < a.ff && sub == 0 && !up) {
        float *out = shared ? a.s_act + static_cast<size_t>(y - a.n_ids) * a.ff
                            : a.e_act + static_cast<size_t>(y) * a.ff;
        out[j] = acc / (1.0f + expf(-acc)) * u; // rf_silu_mul's silu(gate) * up
    }
}

// rf_qwen4_down_q4_k: moe_matvec_q4_k's rows (not paired), workgroup row y past the picks on
// the shared expert for token y - n_ids.
template <unsigned blocks_fixed>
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
        acc = row_dot<blocks_fixed>(row_weights, input, blocks, sub);
    }
    for (unsigned offset = lanes_per_row / 2; offset > 0; offset /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(offset), static_cast<int>(lanes_per_row));
    }
    if (row < a.rows && sub == 0) {
        (shared ? a.shared_y : a.y)[static_cast<size_t>(t) * a.rows + row] = acc;
    }
}

} // namespace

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
    if (a.k == gate_up_blocks * block_weights) {
        qwen4_gate_up<gate_up_blocks><<<grid, threads, 0, stream>>>(a);
    } else {
        qwen4_gate_up<0><<<grid, threads, 0, stream>>>(a);
    }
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
    if (a.k == down_blocks * block_weights) {
        qwen4_down<down_blocks><<<grid, threads, 0, stream>>>(a);
    } else {
        qwen4_down<0><<<grid, threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

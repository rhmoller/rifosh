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

#include "moe_pairs.h"
#include "rf_kernels.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

using namespace rf_pairs;

template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_matvec_pairs(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const int32_t *ids, const float *x, size_t x_stride, float *y)
{
    moe_matvec_pairs_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                             pairs_per_row, tile_rows, ids, x, x_stride, y);
}

template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_matvec_sum(const uint8_t *weights,
                                                          size_t expert_stride, uint32_t rows,
                                                          uint32_t pairs_per_row,
                                                          uint32_t tile_rows, const int32_t *ids,
                                                          const float *expert_weights,
                                                          uint32_t n_ids, const float *x, float *y)
{
    moe_matvec_sum_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                           pairs_per_row, tile_rows, ids, expert_weights, n_ids, x,
                                           y);
}

template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_pairs_grouped(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const rf_moe_groups *groups, const float *x, float *y)
{
    moe_pairs_grouped_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                              pairs_per_row, tile_rows, groups, x, y);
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
    // as many rows as give the workgroup's threads one pair each: 14 at k = 1152. 16 rows (288
    // pairs) left the second pass 32 threads, and bench_forward n = 8 ran 48.04 against 47.23
    // ms; 12, 13 and 7 rows, and two rows per thread (26 or 28 rows), were no faster
    // (notes/2026-12-04-batch-segments.md).
    const auto tile_rows = static_cast<uint32_t>(
        std::min(std::max<size_t>(1, threads / pairs), max_partials / (pairs * group_chunk)));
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

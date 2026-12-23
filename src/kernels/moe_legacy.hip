// Mixture-of-experts matrix-vector products with Q8_0 and Q5_0 weights (see rf_kernels.h,
// rf_quant.h), ggml's "legacy" 32-weight formats, used by the stock model's ffn_down_exps, and
// with MXFP4 weights, which take the same kernels.
//
// Their blocks (34 and 22 bytes) are only 2-byte aligned, but a pair of blocks (68 and 44
// bytes, 64 weights) is a whole number of 4-byte words, so the unit of work is a pair. In a
// pair, block B's fields are word-aligned; block A's sit 2 bytes off and are realigned with
// one funnel shift per word. MXFP4's 17-byte blocks are byte-aligned; four of them (68 bytes,
// 128 weights) are the unit, its "pair", realigned the same way.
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

#include "moe_groups.h"
#include "moe_pairs.h"
#include "prim/reduce.h"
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
__global__ __launch_bounds__(threads) void moe_matvec_pairs_relu2(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const int32_t *ids, const float *x, size_t x_stride, float limit, float *y)
{
    moe_matvec_pairs_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                             pairs_per_row, tile_rows, ids, x, x_stride, y,
                                             relu2_act{limit});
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

// The same with a token's input for its picks (token_inputs).
template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_pairs_grouped_tokens(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const rf_moe_groups *groups, const float *x, float *y, token_inputs inputs)
{
    moe_pairs_grouped_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                              pairs_per_row, tile_rows, groups, x, y, inputs);
}

template <typename Pair, unsigned pairs_fixed>
__global__ __launch_bounds__(threads) void moe_pairs_grouped_tokens_relu2(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t pairs_per_row,
    uint32_t tile_rows, const rf_moe_groups *groups, const float *x, float *y, token_inputs inputs,
    float limit)
{
    moe_pairs_grouped_body<Pair, pairs_fixed>(blockIdx.x, blockIdx.y, weights, expert_stride, rows,
                                              pairs_per_row, tile_rows, groups, x, y, inputs,
                                              relu2_act{limit});
}

// The grouped kernel for the picks' inputs, the pairs per row fixed or not.
template <typename Pair, unsigned pairs_fixed>
void launch_grouped_kernel(dim3 grid, size_t lds, hipStream_t stream, const uint8_t *weights,
                           size_t expert_stride, uint32_t rows, uint32_t pairs, uint32_t tile_rows,
                           const rf_moe_groups *groups, const float *x, float *y,
                           own_inputs /*inputs*/, identity_act /*act*/)
{
    moe_pairs_grouped<Pair, pairs_fixed><<<grid, threads, lds, stream>>>(
        weights, expert_stride, rows, pairs, tile_rows, groups, x, y);
}

template <typename Pair, unsigned pairs_fixed>
void launch_grouped_kernel(dim3 grid, size_t lds, hipStream_t stream, const uint8_t *weights,
                           size_t expert_stride, uint32_t rows, uint32_t pairs, uint32_t tile_rows,
                           const rf_moe_groups *groups, const float *x, float *y,
                           token_inputs inputs, identity_act /*act*/)
{
    moe_pairs_grouped_tokens<Pair, pairs_fixed><<<grid, threads, lds, stream>>>(
        weights, expert_stride, rows, pairs, tile_rows, groups, x, y, inputs);
}

template <typename Pair, unsigned pairs_fixed>
void launch_grouped_kernel(dim3 grid, size_t lds, hipStream_t stream, const uint8_t *weights,
                           size_t expert_stride, uint32_t rows, uint32_t pairs, uint32_t tile_rows,
                           const rf_moe_groups *groups, const float *x, float *y,
                           token_inputs inputs, relu2_act act)
{
    moe_pairs_grouped_tokens_relu2<Pair, pairs_fixed><<<grid, threads, lds, stream>>>(
        weights, expert_stride, rows, pairs, tile_rows, groups, x, y, inputs, act.get_limit());
}

// rf_moe_weighted_sum: one thread per (token, row).
__global__ void weighted_sum_kernel(const float *y, const float *expert_weights, uint32_t n_used,
                                    uint32_t rows, uint32_t tokens, float *out)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(rows) * tokens) {
        return;
    }
    const size_t t = i / rows;
    const size_t r = i - t * rows;
    out[i] = weighted_row(y + t * n_used * rows, expert_weights + t * n_used, n_used, rows, r);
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
    if (k == 0 || k % Pair::weights != 0 || k / Pair::weights > max_partials ||
        !aligned(weights, 4) || expert_stride % 4 != 0 || !aligned(x, 16) || x_stride % 4 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const uint32_t pairs = k / Pair::weights;
    // short rows (MXFP4's 6 units at k = 768) take more of them, a unit for every thread
    const auto tile_rows = static_cast<uint32_t>(std::min<size_t>(
        std::max<size_t>(tile_rows_wanted, threads / pairs), max_partials / pairs));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, n_ids);
    const size_t lds = static_cast<size_t>(tile_rows) * pairs * sizeof(float);

    if (Pair::fixed_pairs != 0 && pairs == Pair::fixed_pairs) {
        moe_matvec_pairs<Pair, Pair::fixed_pairs><<<grid, threads, lds, stream>>>(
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
                      const float *x, float *y, hipStream_t stream)
{
    if (k == 0 || k % Pair::weights != 0 || !aligned(weights, 4) || expert_stride % 4 != 0 ||
        !aligned(x, 16) || !aligned(expert_weights, 4)) {
        return hipErrorInvalidValue;
    }
    const size_t pairs = k / Pair::weights;
    // partials (partial_stride apart) + weighted
    const size_t per_row =
        static_cast<size_t>(n_ids) * (partial_stride<Pair>(static_cast<unsigned>(pairs)) + 1);
    if (per_row > max_partials) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    size_t wanted = sum_tile_rows_wanted;
    // fewer rows than give every compute unit a workgroup: halve the tile, down to 16. At 768
    // rows of 4096 MXFP4 (10 experts), 32 rows (24 workgroups) ran at 150 GB/s, 16 at 177, 8
    // at 172 (notes/2026-12-18-nemochonk-mxfp4.md).
    while (wanted > 16 && (rows + wanted - 1) / wanted < min_workgroups) {
        wanted /= 2;
    }
    const auto tile_rows = static_cast<uint32_t>(std::min(wanted, max_partials / per_row));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, 1); // y: the token, here the only one
    const size_t lds = tile_rows * per_row * sizeof(float);

    if (Pair::fixed_pairs != 0 && pairs == Pair::fixed_pairs) {
        moe_matvec_sum<Pair, Pair::fixed_pairs><<<grid, threads, lds, stream>>>(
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

template <typename Pair, typename Inputs = own_inputs, typename Act = identity_act>
hipError_t launch_grouped(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                          const rf_moe_groups *groups, uint32_t n_picks, const float *x, float *y,
                          hipStream_t stream, Inputs inputs = {}, Act act = {})
{
    if (k == 0 || k % Pair::weights != 0 || !aligned(weights, 4) || expert_stride % 4 != 0 ||
        !aligned(x, 16) || n_picks > RF_MOE_MAX_PICKS || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    const size_t pairs = k / Pair::weights;
    const size_t stride = partial_stride<Pair>(static_cast<unsigned>(pairs));
    if (stride * group_chunk > max_partials) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    // as many rows as give the workgroup's threads one pair each: 14 at k = 1152. For by_row
    // MXFP4 (k = 4096, pairs = 32), 32 rows aligns all 32 lanes of a wave onto one input segment
    // instead of straddling 4 segments at 8 rows.
    const size_t min_rows = by_row<Pair>(static_cast<unsigned>(pairs)) ? wave : 1;
    const auto tile_rows = static_cast<uint32_t>(std::min(
        std::max<size_t>(min_rows, threads / pairs), max_partials / (stride * group_chunk)));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, n_picks);
    const size_t lds = size_t{group_chunk} * tile_rows * stride * sizeof(float);
    if (Pair::fixed_pairs != 0 && pairs == Pair::fixed_pairs) {
        launch_grouped_kernel<Pair, Pair::fixed_pairs>(grid, lds, stream, weights, expert_stride,
                                                       rows, static_cast<uint32_t>(pairs),
                                                       tile_rows, groups, x, y, inputs, act);
    } else {
        launch_grouped_kernel<Pair, 0>(grid, lds, stream, weights, expert_stride, rows,
                                       static_cast<uint32_t>(pairs), tile_rows, groups, x, y,
                                       inputs, act);
    }
    return hipGetLastError();
}

// rf_moe_group: one workgroup, a thread a pick.
__global__ void group_kernel(const int32_t *ids, uint32_t n, rf_moe_groups *groups)
{
    rf_groups::group_picks(ids, n, groups);
}

} // namespace

extern "C" hipError_t rf_moe_group(const int32_t *ids, uint32_t n_picks, rf_moe_groups *groups,
                                   hipStream_t stream)
{
    if (n_picks > RF_MOE_MAX_PICKS || groups == nullptr) {
        return hipErrorInvalidValue;
    }
    group_kernel<<<1, RF_MOE_MAX_PICKS, 0, stream>>>(ids, n_picks, groups);
    return hipGetLastError();
}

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

extern "C" hipError_t rf_moe_matvec_mxfp4_grouped(const uint8_t *weights, size_t expert_stride,
                                                  uint32_t rows, uint32_t k,
                                                  const rf_moe_groups *groups, uint32_t n_picks,
                                                  uint32_t n_used, const float *x, size_t x_stride,
                                                  float *y, hipStream_t stream)
{
    if (n_used == 0 || x_stride % 4 != 0) {
        return hipErrorInvalidValue;
    }
    return launch_grouped<mxfp4_quad>(weights, expert_stride, rows, k, groups, n_picks, x, y,
                                      stream, token_inputs{n_used, x_stride});
}

extern "C" hipError_t rf_moe_matvec_mxfp4_grouped_relu2(const uint8_t *weights,
                                                        size_t expert_stride, uint32_t rows,
                                                        uint32_t k, const rf_moe_groups *groups,
                                                        uint32_t n_picks, uint32_t n_used,
                                                        const float *x, size_t x_stride,
                                                        float limit, float *y, hipStream_t stream)
{
    if (n_used == 0 || x_stride % 4 != 0 || !(limit > 0.0f)) {
        return hipErrorInvalidValue;
    }
    return launch_grouped<mxfp4_quad>(weights, expert_stride, rows, k, groups, n_picks, x, y,
                                      stream, token_inputs{n_used, x_stride}, relu2_act{limit});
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
    return launch_sum<q8_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids, x, y,
                                 stream);
}

extern "C" hipError_t rf_moe_matvec_sum_q5_0(const uint8_t *weights, size_t expert_stride,
                                             uint32_t rows, uint32_t k, const int32_t *ids,
                                             const float *expert_weights, uint32_t n_ids,
                                             const float *x, float *y, hipStream_t stream)
{
    return launch_sum<q5_0_pair>(weights, expert_stride, rows, k, ids, expert_weights, n_ids, x, y,
                                 stream);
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

extern "C" hipError_t rf_moe_matvec_mxfp4(const uint8_t *weights, size_t expert_stride,
                                          uint32_t rows, uint32_t k, const int32_t *ids,
                                          uint32_t n_ids, const float *x, size_t x_stride, float *y,
                                          hipStream_t stream)
{
    return launch<mxfp4_quad>(weights, expert_stride, rows, k, ids, n_ids, x, x_stride, y, stream);
}

extern "C" hipError_t rf_moe_matvec_mxfp4_relu2(const uint8_t *weights, size_t expert_stride,
                                                uint32_t rows, uint32_t k, const int32_t *ids,
                                                uint32_t n_ids, const float *x, size_t x_stride,
                                                float limit, float *y, hipStream_t stream)
{
    if (!(limit > 0.0f) || k == 0 || k % mxfp4_quad::weights != 0 ||
        k / mxfp4_quad::weights > max_partials || !aligned(weights, 4) || expert_stride % 4 != 0 ||
        !aligned(x, 16) || x_stride % 4 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const uint32_t pairs = k / mxfp4_quad::weights;
    const auto tile_rows = static_cast<uint32_t>(std::min<size_t>(
        std::max<size_t>(tile_rows_wanted, threads / pairs), max_partials / pairs));
    const dim3 grid((rows + tile_rows - 1) / tile_rows, n_ids);
    const size_t lds = static_cast<size_t>(tile_rows) * pairs * sizeof(float);
    moe_matvec_pairs_relu2<mxfp4_quad, 0><<<grid, threads, lds, stream>>>(
        weights, expert_stride, rows, pairs, tile_rows, ids, x, x_stride, limit, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_matvec_sum_mxfp4(const uint8_t *weights, size_t expert_stride,
                                              uint32_t rows, uint32_t k, const int32_t *ids,
                                              const float *expert_weights, uint32_t n_ids,
                                              const float *x, float *y, hipStream_t stream)
{
    return launch_sum<mxfp4_quad>(weights, expert_stride, rows, k, ids, expert_weights, n_ids, x, y,
                                  stream);
}

// The Qwen4 mixer's up product for prefill batches, on the matrix instruction
// (rf_qwen4_hc_up_gemm, rf_qwen4_ops.h), with the workgroup and the fragments of gemm.hip's
// dense kernel (prim/wmma_blocks.h).

#include "prim/math.h"
#include "prim/wmma_blocks.h"
#include "rf_kernels.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

// rf_qwen4_hc_up_gemm. Workgroup (column tile, token tile): 64 columns of the mix for 48
// tokens. A wave has 8 columns, 4 a group of 16 rows, row 2 v + p of a group being stream
// v % 4 of column 2 (v / 4) + p: a lane's 8 results a token (rows 2 v + lane / 16) are then
// the 4 streams' gates of 2 columns, and it mixes them without storing a gate. Each gate is
// gemm_kernel<bf16_block>'s sum for its row (stream * n + column) and each mixed value
// hc_pre_kernel's, with xn's values as hc_post_norm_kernel's norm_value computes them.
constexpr unsigned mix_streams = 4;
constexpr unsigned mix_group_cols = 16 / mix_streams;
constexpr unsigned mix_wave_cols = dense_groups * mix_group_cols;
constexpr unsigned mix_tile_cols = waves * mix_wave_cols;

__global__ __launch_bounds__(threads) void hc_up_gemm_kernel(rf_qwen4_hc_up_gemm_args a)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tokens][x_row];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row = lane % 16; // of a group: this lane's row of the A fragment
    const unsigned stream = row / 2 % mix_streams;
    const unsigned col0 = blockIdx.x * mix_tile_cols + threadIdx.x / wave * mix_wave_cols;
    const unsigned col = col0 + row / 8 * 2 + row % 2; // past n: a copy
    const size_t row_a = static_cast<size_t>(stream) * a.n + min(col, a.n - 1);
    const size_t row_b = static_cast<size_t>(stream) * a.n + min(col + mix_group_cols, a.n - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const auto *weights = reinterpret_cast<const uint8_t *>(a.weights);
    rf_q4_k_segment lo = {};
    lo.x16 = a.lo16;
    x_prefetch x;
    x.load(lo, block_weights, a.tokens, tok0, 0);
    x.store(a.tokens, tok0, xs);
    __syncthreads();
    float8 acc[dense_groups][token_tiles] = {};
    const bf16_block block_a(weights + row_a * bf16_block::bytes);
    const bf16_block block_b(weights + row_b * bf16_block::bytes);
    block_a.each2(block_b, [&](const half16 &a0, const half16 &a1, unsigned k0) {
#pragma unroll
        for (unsigned t = 0; t < token_tiles; t++) {
            const half16 bf = b_fragment(&xs[16 * t + lane % 16][k0]);
            acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
            acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
        }
    });
    const float inv_hc = 1.0f / static_cast<float>(mix_streams);
    // The gates of 16 tokens at a time go through LDS (x's, read by now), [token][stream]
    // [column], and thread i mixes 4 (token, column) of them, a wave 32 columns in a row.
    // Mixed in registers instead, the lanes' 144 loads spilled 708 bytes to scratch. The
    // loop stays a loop: unrolled, the later tiles' products were moved past the barriers,
    // their weights waiting in registers (264 bytes of scratch).
    static_assert(sizeof(float[16][mix_streams][mix_tile_cols]) <= sizeof xs);
    auto *gates = reinterpret_cast<float *>(&xs[0][0]);
#pragma clang loop unroll(disable)
    for (unsigned t = 0; t < token_tiles; t++) {
        float8 sums[dense_groups] = {acc[0][0], acc[1][0]}; // tile t's, chosen as values
#pragma unroll
        for (unsigned u = 1; u < token_tiles; u++) {
            if (t == u) {
                sums[0] = acc[0][u];
                sums[1] = acc[1][u];
            }
        }
        __syncthreads(); // x, or the tile before, is read
#pragma unroll
        for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
            for (unsigned v = 0; v < 8; v++) { // row 2 v + lane / 16 of the group
                const unsigned c = threadIdx.x / wave * mix_wave_cols + grp * mix_group_cols +
                                   v / mix_streams * 2 + lane / 16;
                gates[(lane % 16 * mix_streams + v % mix_streams) * mix_tile_cols + c] =
                    sums[grp][v];
            }
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < 16 * mix_tile_cols / threads; q++) {
            const unsigned at = threadIdx.x + q * threads;
            const unsigned tl = at / mix_tile_cols;
            const size_t token = tok0 + 16 * t + tl;
            const unsigned c = blockIdx.x * mix_tile_cols + at % mix_tile_cols;
            if (token >= a.tokens || c >= a.n) {
                continue;
            }
            float sum = 0.0f;
#pragma unroll
            for (unsigned s = 0; s < mix_streams; s++) {
                const size_t part = token * mix_streams + s;
                const float v = a.res[part * a.n + c];
                const float xn = v * a.scales[part] * a.norm[static_cast<size_t>(s) * a.n + c];
                const float gate =
                    gates[(tl * mix_streams + s) * mix_tile_cols + c % mix_tile_cols];
                sum += xn * rf_device::sigmoid(gate);
            }
            a.mixed[token * a.n + c] = inv_hc * sum;
        }
    }
}

} // namespace

extern "C" hipError_t rf_qwen4_hc_up_gemm(const rf_qwen4_hc_up_gemm_args *args, hipStream_t stream)
{
    const rf_qwen4_hc_up_gemm_args &a = *args;
    if (!aligned16(a.weights) || a.weights == nullptr || a.lo16 == nullptr || !aligned8(a.lo16) ||
        a.res == nullptr || a.scales == nullptr || a.norm == nullptr || a.mixed == nullptr) {
        return hipErrorInvalidValue;
    }
    if (a.n == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid((a.n + mix_tile_cols - 1) / mix_tile_cols,
                    (a.tokens + tile_tokens - 1) / tile_tokens);
    hc_up_gemm_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

// Matrix products for prefill batches (rf_kernels.h, rf_gemm_q4_k_segments): many tokens per
// weight read, on the 16x16x16 f16 matrix instructions of gfx1151 (WMMA, f32 sums).
//
// A wave computes 2 x 16 weight rows for 48 tokens: lane l % 16 dequantizes row l % 16 of a
// group straight into the A fragment (16 weights of k), lanes 16-31 the same again, as the
// instruction wants (the expert kernels instead decode half each and join). The
// workgroup's 48 tokens of x go through LDS as f16 a Q4_K block (256 of k) at a time; B
// fragment j holds token l % 16 of tile j. Results: lane l holds rows 2 v + l / 16
// (v = 0..7) of token l % 16.
//
// Weights and inputs are rounded to f16 on the way in, so the results differ from the
// matrix-vector kernels' (f32 throughout) by ~1e-3 relative: for prefill only, where batch
// invariance with decode is not needed.

#include "moe_q4_k.h"
#include "prim/math.h"
#include "prim/wmma_blocks.h"
#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

// The most tiles n_picks picks can make.
uint32_t moe_max_tiles(uint32_t n_picks)
{
    return (n_picks + RF_MOE_TILE - 1) / RF_MOE_TILE + RF_EXPERTS_SORT_MAX;
}

using rf_q4k::situ; // rf_situ, in the float operations and order of moe_q4_k.hip's
using rf_q4k::situ_params;

struct segment_table {
    rf_q4_k_segment seg[RF_Q4_K_MAX_SEGMENTS];
    uint32_t first_tile[RF_Q4_K_MAX_SEGMENTS + 1]; // workgroup row tiles of the segments
    uint32_t count;
    uint32_t k;
    uint32_t tokens;
    uint32_t splits; // of k, for one segment: workgroup z sums its part into partial z
    float *partial;  // splits x tokens x rows
};

// Workgroup (row tile, token tile): 256 rows of one segment for 48 tokens, two groups of 16
// rows a wave, so that each input fragment feeds both groups' products: 211 -> 200 ms a
// 2048-token prefill, each output's sum as before. Whole fragments, not joined: with one group
// joining doubled the input reads from LDS (the halves no longer read the same addresses) and
// lost, 212 -> 253 ms; with two it gained (193 ms) but moved the model against batches of 8
// from KLD mean 0.00162 / max 0.00697 to 0.00269 / 0.0254 (top-1 100% -> 95%), for 0.5%.
constexpr unsigned dense_tile_rows = 16 * dense_groups * waves;

__device__ void write_gemm_epilogue(const rf_q4_k_segment &s,
                                    const float8 (&acc)[dense_groups][token_tiles], unsigned row0,
                                    uint32_t tok0, uint32_t tokens, unsigned lane, size_t y_stride)
{
    auto *y16 = reinterpret_cast<_Float16 *>(s.y16);
#pragma unroll
    for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const unsigned r = row0 + 16 * grp + 2 * v + lane / 16;
            if (r >= s.rows) {
                continue;
            }
            const float b = s.bias != nullptr ? s.bias[r] : 0.0f;
#pragma unroll
            for (unsigned t = 0; t < token_tiles; t++) {
                const uint32_t token = tok0 + 16 * t + lane % 16;
                if (token >= tokens) {
                    continue;
                }
                const float val = acc[grp][t][v] + b;
                if (s.y != nullptr) {
                    s.y[token * y_stride + r] = val;
                }
                if (y16 != nullptr) {
                    y16[token * y_stride + r] = static_cast<_Float16>(val);
                }
            }
        }
    }
}

__device__ void write_gemm_plain(float *y, const float8 (&acc)[dense_groups][token_tiles],
                                 unsigned row0, uint32_t rows, uint32_t tok0, uint32_t tokens,
                                 unsigned lane, size_t y_stride)
{
#pragma unroll
    for (unsigned grp = 0; grp < dense_groups; grp++) {
#pragma unroll
        for (unsigned t = 0; t < token_tiles; t++) {
            const uint32_t token = tok0 + 16 * t + lane % 16;
#pragma unroll
            for (unsigned v = 0; v < 8; v++) {
                const unsigned r = row0 + 16 * grp + 2 * v + lane / 16;
                if (token < tokens && r < rows) {
                    y[token * y_stride + r] = acc[grp][t][v];
                }
            }
        }
    }
}

template <typename Block, bool Epilogue = false>
__global__ __launch_bounds__(threads) void gemm_kernel(segment_table table)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tokens][x_row];
    unsigned si = 0;
    while (si + 1 < table.count && blockIdx.x >= table.first_tile[si + 1]) {
        si++;
    }
    const rf_q4_k_segment &s = table.seg[si];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = (blockIdx.x - table.first_tile[si]) * dense_tile_rows +
                          threadIdx.x / wave * 16 * dense_groups;
    const unsigned row_a = min(row0 + lane % 16, s.rows - 1); // past the end: a copy
    const unsigned row_b = min(row0 + 16 + lane % 16, s.rows - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const uint32_t blocks = table.k / block_weights;
    const uint32_t b0 = blockIdx.z * (blocks / table.splits);
    const uint32_t b1 = blockIdx.z + 1 == table.splits ? blocks : b0 + blocks / table.splits;
    const uint8_t *w_a = s.weights + static_cast<size_t>(row_a) * blocks * Block::bytes;
    const uint8_t *w_b = s.weights + static_cast<size_t>(row_b) * blocks * Block::bytes;
    float8 acc[dense_groups][token_tiles] = {};
    x_prefetch next;
    next.load(s, table.k, table.tokens, tok0, b0);
    for (uint32_t b = b0; b < b1; b++) {
        __syncthreads(); // the last block's x is read
        next.store(table.tokens, tok0, xs);
        __syncthreads();
        next.load(s, table.k, table.tokens, tok0, min(b + 1, b1 - 1));
        if (Block::ragged && row0 >= s.rows) {
            continue; // a wave past the segment's rows only moves x
        }
        const Block block_a(w_a + static_cast<size_t>(b) * Block::bytes);
        const Block block_b(w_b + static_cast<size_t>(b) * Block::bytes);
        block_a.each2(block_b, [&](const half16 &a0, const half16 &a1, unsigned k0) {
#pragma unroll
            for (unsigned t = 0; t < token_tiles; t++) {
                const _Float16 *x = &xs[16 * t + lane % 16][k0];
                const half16 bf = b_fragment(x);
                acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
                acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
            }
        });
    }
    const bool split = table.splits > 1;
    const size_t y_stride = s.y_stride != 0 && !split ? s.y_stride : s.rows;
    if constexpr (Epilogue) {
        write_gemm_epilogue(s, acc, row0, tok0, table.tokens, lane, y_stride);
    } else {
        float *y =
            split ? table.partial + static_cast<size_t>(blockIdx.z) * table.tokens * s.rows : s.y;
        write_gemm_plain(y, acc, row0, s.rows, tok0, table.tokens, lane, y_stride);
    }
}

// Prefetch of up to 256 f16 inputs starting at b * 256, zeroing columns >= k (k a multiple of 16).
class x_prefetch_k16
{
  public:
    static constexpr unsigned per_thread = tile_tokens * block_weights / 4 / threads;
    static_assert(tile_tokens * block_weights / 4 % threads == 0);

    __device__ void load(const rf_q4_k_segment &s, uint32_t k, uint32_t tokens, uint32_t tok0,
                         uint32_t b)
    {
        const size_t stride = s.x_stride != 0 ? s.x_stride : k;
        const uint32_t k0 = b * block_weights;
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = min(tok0 + at / (block_weights / 4), tokens - 1);
            const unsigned c = 4 * (at % (block_weights / 4));
            if (k0 + c < k) {
                v[i] = *reinterpret_cast<const half4 *>(reinterpret_cast<const _Float16 *>(s.x16) +
                                                        t * stride + k0 + c);
            } else {
                v[i] = half4{};
            }
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }

    __device__ void store(uint32_t tokens, uint32_t tok0, _Float16 (&xs)[tile_tokens][x_row]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (block_weights / 4);
            const unsigned c = 4 * (at % (block_weights / 4));
            *reinterpret_cast<half4 *>(&xs[t][c]) = tok0 + t < tokens ? v[i] : half4{};
        }
    }

  private:
    half4 v[per_thread];
};

// BF16 GEMM for k a multiple of 16 that is not a multiple of 256 (Qwen4 ViT: k = 1152, 4304).
// Row stride is k * 2 bytes (multiple of 32 bytes, always 16-byte aligned).
template <bool Epilogue = false>
__global__ __launch_bounds__(threads) void gemm_bf16_k16_kernel(segment_table table)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[tile_tokens][x_row];
    const rf_q4_k_segment &s = table.seg[0];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = blockIdx.x * dense_tile_rows + threadIdx.x / wave * 16 * dense_groups;
    const unsigned row_a = min(row0 + lane % 16, s.rows - 1);
    const unsigned row_b = min(row0 + 16 + lane % 16, s.rows - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const uint32_t blocks = (table.k + block_weights - 1) / block_weights;
    const uint32_t b0 = blockIdx.z * (blocks / table.splits);
    const uint32_t b1 = blockIdx.z + 1 == table.splits ? blocks : b0 + blocks / table.splits;
    const size_t row_bytes = static_cast<size_t>(table.k) * 2;
    const uint8_t *w_a = s.weights + static_cast<size_t>(row_a) * row_bytes;
    const uint8_t *w_b = s.weights + static_cast<size_t>(row_b) * row_bytes;
    float8 acc[dense_groups][token_tiles] = {};
    x_prefetch_k16 next;
    next.load(s, table.k, table.tokens, tok0, b0);
    for (uint32_t b = b0; b < b1; b++) {
        __syncthreads();
        next.store(table.tokens, tok0, xs);
        __syncthreads();
        next.load(s, table.k, table.tokens, tok0, min(b + 1, b1 - 1));
        if (row0 >= s.rows) {
            continue;
        }
        const uint32_t k0 = b * block_weights;
        const uint32_t k_len = min(block_weights, table.k - k0);
        const bf16_block block_a(w_a + static_cast<size_t>(b) * bf16_block::bytes);
        const bf16_block block_b(w_b + static_cast<size_t>(b) * bf16_block::bytes);
        const auto run_frag = [&](const half16 &a0, const half16 &a1, unsigned sub_k) {
#pragma unroll
            for (unsigned t = 0; t < token_tiles; t++) {
                const _Float16 *x = &xs[16 * t + lane % 16][sub_k];
                const half16 bf = b_fragment(x);
                acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf, acc[0][t]);
                acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bf, acc[1][t]);
            }
        };
        block_a.each2_n(block_b, k_len / 16, run_frag);
    }
    const bool split = table.splits > 1;
    const size_t y_stride = s.y_stride != 0 && !split ? s.y_stride : s.rows;
    if constexpr (Epilogue) {
        write_gemm_epilogue(s, acc, row0, tok0, table.tokens, lane, y_stride);
    } else {
        float *y =
            split ? table.partial + static_cast<size_t>(blockIdx.z) * table.tokens * s.rows : s.y;
        write_gemm_plain(y, acc, row0, s.rows, tok0, table.tokens, lane, y_stride);
    }
}

// WMMA bf16 takes 16-bit integer vectors (<16 x i16>) across both clang 23 (tidy) and clang 24.
using bf16_16 = int16_t __attribute__((ext_vector_type(16)));
using bf16_4 = int16_t __attribute__((ext_vector_type(4)));

// Prefetch of up to 256 bf16 inputs starting at b * 256, zeroing columns >= k when K16.
template <bool K16> class x_prefetch_bf16
{
  public:
    static constexpr unsigned per_thread = tile_tokens * block_weights / 4 / threads;
    static_assert(tile_tokens * block_weights / 4 % threads == 0);

    __device__ void load(const rf_q4_k_segment &s, uint32_t k, uint32_t tokens, uint32_t tok0,
                         uint32_t b)
    {
        const size_t stride = s.x_stride != 0 ? s.x_stride : k;
        const uint32_t k0 = b * block_weights;
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = min(tok0 + at / (block_weights / 4), tokens - 1);
            const unsigned c = 4 * (at % (block_weights / 4));
            if (!K16 || k0 + c < k) {
                v[i] = *reinterpret_cast<const bf16_4 *>(reinterpret_cast<const int16_t *>(s.x16) +
                                                         t * stride + k0 + c);
            } else {
                v[i] = bf16_4{};
            }
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }

    __device__ void store(uint32_t tokens, uint32_t tok0, int16_t (&xs)[tile_tokens][x_row]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (block_weights / 4);
            const unsigned c = 4 * (at % (block_weights / 4));
            *reinterpret_cast<bf16_4 *>(&xs[t][c]) = tok0 + t < tokens ? v[i] : bf16_4{};
        }
    }

  private:
    bf16_4 v[per_thread];
};

// 256 BF16 weights read straight as native BF16 WMMA fragments (no f16 conversion).
class bf16_raw_block
{
  public:
    __device__ explicit bf16_raw_block(const uint8_t *block)
        : p(reinterpret_cast<const uint4 *>(block))
    {
    }

    template <typename F> __device__ void each2(const bf16_raw_block &other, F f) const
    {
#pragma unroll
        for (unsigned j = 0; j < 16; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    template <typename F>
    __device__ void each2_n(const bf16_raw_block &other, unsigned n_frags, F f) const
    {
        for (unsigned j = 0; j < n_frags; j++) {
            f(fragment(j), other.fragment(j), 16 * j);
        }
    }

    static constexpr unsigned bytes = 512;

  private:
    [[nodiscard]] __device__ bf16_16 fragment(unsigned j) const
    {
        struct raw32 {
            uint4 lo;
            uint4 hi;
        };
        const raw32 r = {p[size_t{2} * j], p[size_t{2} * j + 1]};
        return __builtin_bit_cast(bf16_16, r);
    }

    const uint4 *p;
};

__device__ bf16_16 bf16_b_fragment(const int16_t *x)
{
    bf16_16 b = {};
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        b[i] = x[i];
    }
    return b;
}

// Native BF16 WMMA GEMM: BF16 weights x BF16 inputs -> F32 sums (full FP32 exponent range so
// large activations like Pixtral layer-29 SwiGLU cannot overflow f16's 65504 ceiling).
template <bool K16, bool Epilogue = false>
__global__ __launch_bounds__(threads) void gemm_bf16_native_kernel(segment_table table)
{
    __shared__ __attribute__((aligned(16))) int16_t xs[tile_tokens][x_row];
    const rf_q4_k_segment &s = table.seg[0];
    const unsigned lane = threadIdx.x % wave;
    const unsigned row0 = blockIdx.x * dense_tile_rows + threadIdx.x / wave * 16 * dense_groups;
    const unsigned row_a = min(row0 + lane % 16, s.rows - 1);
    const unsigned row_b = min(row0 + 16 + lane % 16, s.rows - 1);
    const uint32_t tok0 = blockIdx.y * tile_tokens;
    const uint32_t blocks = (table.k + block_weights - 1) / block_weights;
    const uint32_t b0 = blockIdx.z * (blocks / table.splits);
    const uint32_t b1 = blockIdx.z + 1 == table.splits ? blocks : b0 + blocks / table.splits;
    const size_t row_bytes = static_cast<size_t>(table.k) * 2;
    const uint8_t *w_a = s.weights + static_cast<size_t>(row_a) * row_bytes;
    const uint8_t *w_b = s.weights + static_cast<size_t>(row_b) * row_bytes;
    float8 acc[dense_groups][token_tiles] = {};
    x_prefetch_bf16<K16> next;
    next.load(s, table.k, table.tokens, tok0, b0);
    for (uint32_t b = b0; b < b1; b++) {
        __syncthreads();
        next.store(table.tokens, tok0, xs);
        __syncthreads();
        next.load(s, table.k, table.tokens, tok0, min(b + 1, b1 - 1));
        if (row0 >= s.rows) {
            continue;
        }
        const uint32_t k0 = b * block_weights;
        const uint32_t k_len = min(block_weights, table.k - k0);
        const bf16_raw_block block_a(w_a + static_cast<size_t>(b) * bf16_raw_block::bytes);
        const bf16_raw_block block_b(w_b + static_cast<size_t>(b) * bf16_raw_block::bytes);
        const auto run_frag = [&](const bf16_16 &a0, const bf16_16 &a1, unsigned sub_k) {
#pragma unroll
            for (unsigned t = 0; t < token_tiles; t++) {
                const int16_t *x = &xs[16 * t + lane % 16][sub_k];
                const bf16_16 bf = bf16_b_fragment(x);
                acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bf, acc[0][t]);
                acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bf, acc[1][t]);
            }
        };
        if (!K16 || k_len == block_weights) {
            block_a.each2(block_b, run_frag);
        } else {
            block_a.each2_n(block_b, k_len / 16, run_frag);
        }
    }
    const bool split = table.splits > 1;
    const size_t y_stride = s.y_stride != 0 && !split ? s.y_stride : s.rows;
    if constexpr (Epilogue) {
        write_gemm_epilogue(s, acc, row0, tok0, table.tokens, lane, y_stride);
    } else {
        float *y =
            split ? table.partial + static_cast<size_t>(blockIdx.z) * table.tokens * s.rows : s.y;
        write_gemm_plain(y, acc, row0, s.rows, tok0, table.tokens, lane, y_stride);
    }
}

// y[t * y_stride + r] = the sum over z of partial[z][t][r] (plus optional bias[r]), z in order:
// thread a value, into y and/or y16.
__global__ __launch_bounds__(threads) void sum_splits_kernel(const float *partial, uint32_t splits,
                                                             uint32_t rows, uint32_t tokens,
                                                             const float *bias, float *y,
                                                             _Float16 *y16, size_t y_stride)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    const size_t n = static_cast<size_t>(rows) * tokens;
    if (i >= n) {
        return;
    }
    float sum = partial[i];
    for (uint32_t z = 1; z < splits; z++) {
        sum += partial[z * n + i];
    }
    const size_t r = i % rows;
    if (bias != nullptr) {
        sum += bias[r];
    }
    const size_t at = (i / rows) * y_stride + r;
    if (y != nullptr) {
        y[at] = sum;
    }
    if (y16 != nullptr) {
        y16[at] = static_cast<_Float16>(sum);
    }
}

// --- experts ----------------------------------------------------------------------------------

constexpr unsigned sort_threads = 1024;
static_assert(RF_EXPERTS_SORT_MAX <= sort_threads);
constexpr unsigned moe_tiles = RF_MOE_TILE / 16; // token tiles of a workgroup

// Ids equal to e among groups q0 .. q1 - 1 of 8.
__device__ uint32_t sort_count(const uint4 *id, uint32_t q0, uint32_t q1, unsigned e)
{
    uint32_t c = 0;
    for (uint32_t q = q0; q < q1; q++) {
        const uint4 v = id[q];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            c += (words[i] & 0xFFFFU) == e ? 1U : 0U;
            c += words[i] >> 16 == e ? 1U : 0U;
        }
    }
    return c;
}

// Each thread's count into its first position (expert by expert, segment by segment), and the
// tiles: one thread.
__device__ void sort_lay_out(uint32_t *count, unsigned segs, uint32_t n_experts,
                             rf_moe_sorted *sorted)
{
    uint32_t at = 0;
    uint32_t tiles = 0;
    for (unsigned x = 0; x < n_experts; x++) {
        const uint32_t first_pick = at;
        for (unsigned g = 0; g < segs; g++) {
            const uint32_t n = count[x * segs + g];
            count[x * segs + g] = at;
            at += n;
        }
        for (uint32_t first = first_pick; first < at; first += RF_MOE_TILE) {
            sorted->tile_expert[tiles] = x;
            sorted->tile_start[tiles] = first;
            sorted->tile_count[tiles] = min(uint32_t{RF_MOE_TILE}, at - first);
            tiles++;
        }
    }
    sorted->n_tiles = tiles;
}

constexpr uint32_t sort_lds_picks = 16384;

__device__ __forceinline__ void sort_load_chunk(const int32_t *ids, uint32_t n_picks, uint32_t base,
                                                uint32_t chunk_p, uint16_t *id16)
{
    for (uint32_t p = threadIdx.x; p < chunk_p; p += sort_threads) {
        const uint32_t gp = base + p;
        const int32_t ex = gp < n_picks ? ids[gp] : -1;
        id16[p] = static_cast<uint16_t>(ex >= 0 && ex < RF_EXPERTS_SORT_MAX ? ex : 0xFFFF);
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t sort_emit_chunk(const uint4 *id, uint32_t lo, uint32_t hi,
                                                    uint32_t cq0, unsigned e, uint32_t at,
                                                    rf_moe_sorted *sorted)
{
    for (uint32_t q = lo; q < hi; q++) {
        const uint32_t slot = q - cq0;
        if (slot >= sort_lds_picks / 8U) {
            break;
        }
        const uint4 v = id[slot];
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            if ((words[i / 2] >> (16 * (i % 2)) & 0xFFFFU) == e) {
                sorted->pick[at++] = 8U * q + i;
            }
        }
    }
    return at;
}

// One workgroup: expert e's picks are counted and then listed by `segs` threads, each over its
// own contiguous run of the picks, so that the result is in pick order whatever the timing.
// Processes picks in 16384-pick LDS tiles (32 KiB) so RF_MOE_SORT_MAX_PICKS scales to 40960.
__global__ __launch_bounds__(sort_threads) void moe_sort_kernel(const int32_t *ids,
                                                                uint32_t n_picks,
                                                                uint32_t n_experts,
                                                                rf_moe_sorted *sorted)
{
    __shared__ uint4 id[sort_lds_picks / 8];
    __shared__ uint32_t count[sort_threads];
    auto *id16 = reinterpret_cast<uint16_t *>(id);
    const uint32_t padded = (n_picks + 7U) / 8U * 8U;
    const unsigned segs = sort_threads / n_experts;
    const unsigned e = threadIdx.x / segs;
    const unsigned seg = threadIdx.x % segs;
    const uint32_t groups = padded / 8U;
    const uint32_t per_seg = (groups + segs - 1U) / segs;
    const uint32_t q0 = min(groups, seg * per_seg);
    const uint32_t q1 = e < n_experts ? min(groups, q0 + per_seg) : q0;

    uint32_t total = 0U;
    for (uint32_t base = 0; base < padded; base += sort_lds_picks) {
        const uint32_t chunk_p = min(sort_lds_picks, padded - base);
        sort_load_chunk(ids, n_picks, base, chunk_p, id16);
        const uint32_t cq0 = base / 8U;
        const uint32_t lo = max(q0, cq0);
        const uint32_t hi = min(q1, (base + chunk_p) / 8U);
        if (lo < hi) {
            total += sort_count(id, lo - cq0, hi - cq0, e);
        }
        __syncthreads();
    }
    count[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        sort_lay_out(count, segs, n_experts, sorted);
    }
    __syncthreads();
    uint32_t at = count[threadIdx.x];
    for (uint32_t base = 0; base < padded; base += sort_lds_picks) {
        const uint32_t chunk_p = min(sort_lds_picks, padded - base);
        sort_load_chunk(ids, n_picks, base, chunk_p, id16);
        const uint32_t cq0 = base / 8U;
        const uint32_t lo = max(q0, cq0);
        const uint32_t hi = min(q1, (base + chunk_p) / 8U);
        at = sort_emit_chunk(id, lo, hi, cq0, e, at, sorted);
        __syncthreads();
    }
}

// SITU constants; the reciprocals rounded to float on the host, as ggml_scale's are.
// A tile's picks' inputs (f16), `width` k values at a time, a block ahead in registers:
// load() issues the loads of the k values from k0 on, store() puts them into LDS (row t: pick
// t of the tile, zeros past its count). A pick's input is row pick / per_row of x. A pick past
// the count is pick 0's row (tile_picks), so the loads need no branch; a load that only some
// lanes made waited for each on its own. Issued after the barrier that follows store(), so
// that the barrier's wait for the loads (workgroup scope in WGP mode) does not take them in:
// they complete under the block's products. The gate+up kernel took 372 ms a 2048-token
// prefill with f32 loads in between its barriers, 308 with no loads at all; 358 with f32
// loads a block ahead, 333 with f16 (and Q5_0 / Q8_0 down 132 / 113 -> 123 / 98).

template <unsigned width> class pick_prefetch
{
  public:
    static constexpr unsigned per_thread = RF_MOE_TILE * width / 4 / threads;
    static_assert(RF_MOE_TILE * width / 4 % threads == 0);

    __device__ void load(const _Float16 *x, size_t x_stride, uint32_t per_row,
                         const uint32_t (&pick)[RF_MOE_TILE], uint32_t k0)
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (width / 4);
            const unsigned c = 4 * (at % (width / 4));
            v[i] = *reinterpret_cast<const half4 *>(x + (pick[t] / per_row) * x_stride + k0 + c);
        }
        // the loads stay here: the compiler otherwise moved them past the products, to just
        // before the barrier that waits for them (a compiler-only fence: no instruction)
        __atomic_signal_fence(__ATOMIC_SEQ_CST);
    }

    __device__ void store(uint32_t count, _Float16 (&xs)[RF_MOE_TILE][width + 8]) const
    {
#pragma unroll
        for (unsigned i = 0; i < per_thread; i++) {
            const unsigned at = threadIdx.x + i * threads;
            const unsigned t = at / (width / 4);
            const unsigned c = 4 * (at % (width / 4));
            *reinterpret_cast<half4 *>(&xs[t][c]) = t < count ? v[i] : half4{};
        }
    }

  private:
    half4 v[per_thread];
};

// The tile's picks and count, into LDS.
__device__ uint32_t tile_picks(const rf_moe_sorted *sorted, unsigned tile,
                               uint32_t (&pick)[RF_MOE_TILE])
{
    const uint32_t count = sorted->tile_count[tile];
    const uint32_t start = sorted->tile_start[tile];
    for (unsigned t = threadIdx.x; t < RF_MOE_TILE; t += threads) {
        pick[t] = t < count ? sorted->pick[start + t] : 0;
    }
    __syncthreads();
    return count;
}

// The activations of gate and up.
class situ_act
{
  public:
    explicit situ_act(situ_params params) : sp(params)
    {
    }

    __device__ float operator()(float gate, float up) const
    {
        return situ(gate, up, sp);
    }

  private:
    situ_params sp;
};

struct swiglu_act {
    __device__ float operator()(float gate, float up) const
    {
        return gate / (1.0f + expf(-gate)) * up;
    }
};

// Workgroup (column tile, pick tile): gate row j of the tile's expert and the up row up_offset
// bytes on (Inkling: row ff + j of the same matrix; Qwen4: row j of its own) for 128 j, so
// each lane has gate and up of the same j: s[pick * ff + j] = act(gate, up), as Out (float, or
// _Float16 for the down kernels).
template <typename Out, typename Act>
__global__ __launch_bounds__(threads) void moe_gemm_situ_q4_k_kernel(
    const uint8_t *weights, ptrdiff_t up_offset, size_t expert_stride, uint32_t ff, uint32_t k,
    const rf_moe_sorted *sorted, uint32_t n_used, const _Float16 *x, size_t x_stride, Act act,
    Out *s)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][block_weights + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned j0 = blockIdx.x * tile_rows + threadIdx.x / wave * 16;
    const unsigned j = min(j0 + lane % 16, ff - 1);
    const uint32_t blocks = k / block_weights;
    const uint8_t *expert = weights + sorted->tile_expert[blockIdx.y] * expert_stride;
    const uint8_t *gate_row = expert + static_cast<size_t>(j) * blocks * q4_k_block::bytes;
    const uint8_t *up_row = gate_row + up_offset;
    float8 gate[moe_tiles] = {};
    float8 up[moe_tiles] = {};
    pick_prefetch<block_weights> next;
    next.load(x, x_stride, n_used, pick, 0);
    for (uint32_t b = 0; b < blocks; b++) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, x_stride, n_used, pick, min(b + 1, blocks - 1) * block_weights);
        const q4_k_block g_block(gate_row + static_cast<size_t>(b) * q4_k_block::bytes);
        const q4_k_block u_block(up_row + static_cast<size_t>(b) * q4_k_block::bytes);
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
#pragma unroll
            for (unsigned h = 0; h < 2; h++) {
                half16 g_lo;
                half16 g_hi;
                half16 u_lo;
                half16 u_hi;
                g_block.joined_fragments(g, h, g_lo, g_hi);
                u_block.joined_fragments(g, h, u_lo, u_hi);
                const unsigned k_lo = 64 * g + 16 * h;
#pragma unroll
                for (unsigned t = 0; t < moe_tiles; t++) {
                    const _Float16 *xt = &xs[16 * t + lane % 16][0];
                    const half16 b_lo = b_joined(xt + k_lo);
                    const half16 b_hi = b_joined(xt + k_lo + 32);
                    gate[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(g_lo, b_lo, gate[t]);
                    gate[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(g_hi, b_hi, gate[t]);
                    up[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(u_lo, b_lo, up[t]);
                    up[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(u_hi, b_hi, up[t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < moe_tiles; t++) {
        const unsigned i = 16 * t + lane % 16;
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const unsigned r = j0 + 2 * v + lane / 16;
            if (i < count && r < ff) {
                s[static_cast<size_t>(pick[i]) * ff + r] =
                    static_cast<Out>(rf_round::f32_rounded(act(gate[t][v], up[t][v])));
            }
        }
    }
}

// Q8_0: 34-byte blocks, d then 32 signed bytes. Q5_0: 22-byte blocks, d, 4 bytes of fifth
// bits, 16 bytes of nibbles (weights i and i + 16 in byte i). A fragment: weights 16 h ..
// 16 h + 15 of a block, from its 2-byte aligned bytes, joined from halves (b_joined).
// groups: row groups of 16 a wave in moe_gemm_down_kernel (ms a 2048-token prefill, 1 / 2
// groups: Q8_0 113 / 133, Q5_0 146 / 132)
struct q8_0_format {
    static constexpr unsigned bytes = 34;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = true;

    __device__ static half16 fragment(const uint8_t *block, unsigned h)
    {
        const auto *p = reinterpret_cast<const uint16_t *>(block); // 2-byte aligned
        const half2 d = splat(half_to_float(p[0]));
        half8 a = {};
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned j = 2 * lane_half() + i;
            // weights q + 128 as unsigned bytes, then (1024 + q + 128) - 1152 = q, exactly
            const uint32_t word = (static_cast<uint32_t>(p[1 + 8 * h + 2 * j]) |
                                   static_cast<uint32_t>(p[2 + 8 * h + 2 * j]) << 16) ^
                                  0x80808080U;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 w = (plus_1024(word, pair) - half2{1152.0f16, 1152.0f16}) * d;
                a[4 * i + 2 * pair] = w.x;
                a[4 * i + 2 * pair + 1] = w.y;
            }
        }
        return join(a);
    }

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return fragment(row + static_cast<size_t>(m / 2) * bytes, m % 2);
    }
};

// MXFP4: 17-byte blocks, the E8M0 scale's byte, then 16 bytes of codes (weight j in the low
// nibble of byte j, weight 16 + j in its high nibble), byte-aligned. Half h of the fragment
// pair of a block: lane half l takes the codes of bytes 8 l .. 8 l + 7, low nibbles for weights
// 0..15, high for 16..31, looked up as twice their values (e2m1_doubled_bytes), then times
// 2^(e - 128) in f16 (exact for the codes; weights under f16's subnormals are lost).
struct mxfp4_format {
    static constexpr unsigned bytes = 17;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned groups = 2;
    static constexpr bool joined = true;

    __device__ static half16 fragment(const uint8_t *block, unsigned h)
    {
        uint32_t words[2];
        __builtin_memcpy(words, block + 1 + size_t{8} * lane_half(), sizeof words); // byte-aligned
        const half2 d = splat(rf_pairs::e8m0_half(block[0]));
        half8 a = {};
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const uint32_t codes = h == 0 ? words[i] : words[i] >> 4;
            // twice the values as unsigned bytes, then (1024 + v + 128) - 1152 = v, exactly
            const uint32_t doubled = rf_pairs::e2m1_doubled_bytes(codes) ^ 0x80808080U;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 w = (plus_1024(doubled, pair) - half2{1152.0f16, 1152.0f16}) * d;
                a[4 * i + 2 * pair] = w.x;
                a[4 * i + 2 * pair + 1] = w.y;
            }
        }
        return join(a);
    }

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return fragment(row + static_cast<size_t>(m / 2) * bytes, m % 2);
    }
};

struct q5_0_format {
    static constexpr unsigned bytes = 22;
    static constexpr unsigned block_weights = 32;
    static constexpr unsigned groups = 2;
    static constexpr bool joined = true;

    __device__ static half16 fragment(const uint8_t *block, unsigned h)
    {
        const auto *p = reinterpret_cast<const uint16_t *>(block); // 2-byte aligned
        const half2 d = splat(half_to_float(p[0]));
        const uint32_t high =
            (static_cast<uint32_t>(p[1]) | static_cast<uint32_t>(p[2]) << 16) >> (16 * h);
        half8 a = {};
#pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned j = 2 * lane_half() + i;
            const uint32_t word =
                static_cast<uint32_t>(p[3 + 2 * j]) | static_cast<uint32_t>(p[4 + 2 * j]) << 16;
            // bits 4 j .. 4 j + 3 of high to bit 4 of bytes 0..3
            const uint32_t spread = (((high >> (4 * j)) & 15U) * 0x00204081U & 0x01010101U) << 4;
            const uint32_t q = ((word >> (4 * h)) & 0x0F0F0F0FU) | spread; // 5-bit q per byte
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                // (1024 + q) - 1040 = q - 16, exactly
                const half2 w = (plus_1024(q, pair) - half2{1040.0f16, 1040.0f16}) * d;
                a[4 * i + 2 * pair] = w.x;
                a[4 * i + 2 * pair + 1] = w.y;
            }
        }
        return join(a);
    }

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return fragment(row + static_cast<size_t>(m / 2) * bytes, m % 2);
    }
};

// Q4_K for the down kernel: fragment m (weights 16 m .. 16 m + 15 of the row) of 256-weight
// blocks, joined from halves. Weights 64 g + 0..31 are the low nibbles of bytes 32 g ..
// 32 g + 31, 64 g + 32..63 the high ones; sub-block 2 g and 2 g + 1.
struct q4_k_format {
    static constexpr unsigned bytes = 144;
    static constexpr unsigned block_weights = 256;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = true;

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        const uint8_t *block = row + static_cast<size_t>(m / 16) * bytes;
        const unsigned w = m % 16;
        const unsigned g = w / 4;
        const unsigned high = (w % 4) / 2;
        const unsigned h = w % 2;
        const uint4 header = *reinterpret_cast<const uint4 *>(block);
        const uint32_t packed[3] = {header.y, header.z, header.w};
        uint8_t scales[12];
#pragma unroll
        for (unsigned i = 0; i < 12; i++) {
            scales[i] = static_cast<uint8_t>(packed[i / 4] >> (8 * (i % 4)));
        }
        float sc = 0.0f;
        float mn = 0.0f;
        scale_min(2 * g + high, scales, sc, mn);
        const half2 scale = splat(half_to_float(header.x) * sc);
        const half2 min = splat(half_to_float(header.x >> 16) * mn);
        const uint2 q = *reinterpret_cast<const uint2 *>(block + 16 +
                                                         size_t{32 * g + 16 * h + 8 * lane_half()});
        const uint32_t words[2] = {q.x, q.y};
        half8 a = {};
#pragma unroll
        for (unsigned j = 0; j < 2; j++) {
            const uint32_t nibbles = (words[j] >> (4 * high)) & 0x0F0F0F0FU;
#pragma unroll
            for (unsigned pair = 0; pair < 2; pair++) {
                const half2 v = scaled(plus_1024(nibbles, pair), scale, min);
                a[4 * j + 2 * pair] = v.x;
                a[4 * j + 2 * pair + 1] = v.y;
            }
        }
        return join(a);
    }
};

// Q6_K for the down kernel: fragment m whole (q6_k_block's), so with b_fragment's inputs.
struct q6_k_format {
    static constexpr unsigned bytes = 210;
    static constexpr unsigned block_weights = 256;
    static constexpr unsigned groups = 1;
    static constexpr bool joined = false;

    __device__ static half16 fragment_at(const uint8_t *row, unsigned m)
    {
        return q6_k_block(row + static_cast<size_t>(m / 16) * bytes).fragment(m % 16);
    }
};

constexpr unsigned down_width = 128; // k per LDS fill: 4 blocks of 32

// A row group's results: y[pick * rows + r] for rows r0 .. r0 + 15.
__device__ void write_picks(const float8 (&acc)[moe_tiles], unsigned r0, uint32_t rows,
                            const uint32_t *pick, uint32_t count, float *y)
{
    const unsigned lane = threadIdx.x % wave;
#pragma unroll
    for (unsigned t = 0; t < moe_tiles; t++) {
        const unsigned i = 16 * t + lane % 16;
#pragma unroll
        for (unsigned v = 0; v < 8; v++) {
            const unsigned out = r0 + 2 * v + lane / 16;
            if (i < count && out < rows) {
                y[static_cast<size_t>(pick[i]) * rows + out] = acc[t][v];
            }
        }
    }
}

// A pick's input: its own (one_input), or its token's, shared by per_row picks.
struct one_input {
    __device__ static constexpr uint32_t per_row()
    {
        return 1;
    }
};

class shared_input
{
  public:
    __host__ __device__ explicit shared_input(uint32_t per_row) : n(per_row)
    {
    }

    [[nodiscard]] __device__ uint32_t per_row() const
    {
        return n;
    }

  private:
    uint32_t n;
};

// Workgroup (row tile, pick tile): y[pick * rows + r] = row r of the tile's expert times the
// pick's input (x + pick / inputs.per_row() * k). A wave takes Groups groups of 16 rows, each
// input fragment feeding all of them. inputs goes last, so that one_input (empty) leaves the
// other arguments where they were before shared_input.
template <typename Format, unsigned Groups, typename Inputs>
__global__ __launch_bounds__(threads) void moe_gemm_down_kernel(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
    const rf_moe_sorted *sorted, const _Float16 *x, float *y, Inputs inputs)
{
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][down_width + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned r0 = blockIdx.x * tile_rows * Groups + threadIdx.x / wave * 16 * Groups;
    const uint32_t blocks = k / Format::block_weights;
    const uint8_t *row[Groups];
#pragma unroll
    for (unsigned grp = 0; grp < Groups; grp++) {
        const unsigned r = min(r0 + 16 * grp + lane % 16, rows - 1);
        row[grp] = weights + sorted->tile_expert[blockIdx.y] * expert_stride +
                   static_cast<size_t>(r) * blocks * Format::bytes;
    }
    float8 acc[Groups][moe_tiles] = {};
    pick_prefetch<down_width> next;
    next.load(x, k, inputs.per_row(), pick, 0);
    for (uint32_t k0 = 0; k0 < k; k0 += down_width) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, k, inputs.per_row(), pick, min(k0 + down_width, k - down_width));
#pragma unroll
        for (unsigned c = 0; c < down_width / 16; c++) {
            half16 a[Groups];
#pragma unroll
            for (unsigned grp = 0; grp < Groups; grp++) {
                a[grp] = Format::fragment_at(row[grp], (k0 + 16 * c) / 16);
            }
#pragma unroll
            for (unsigned t = 0; t < moe_tiles; t++) {
                const _Float16 *xt = &xs[16 * t + lane % 16][size_t{16} * c];
                const half16 b = Format::joined ? b_joined(xt) : b_fragment(xt);
#pragma unroll
                for (unsigned grp = 0; grp < Groups; grp++) {
                    acc[grp][t] =
                        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[grp], b, acc[grp][t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned grp = 0; grp < Groups; grp++) {
        write_picks(acc[grp], r0 + 16 * grp, rows, pick, count, y);
    }
}

// Paired MXFP4 MoE down GEMM: each expert stores qs[kb][16][rows] followed by ex[kb/4][rows][4].
// Produces the exact same fragments and sums as moe_gemm_down_kernel<mxfp4_format, 1, one_input>,
// with 16-lane coalesced reads across rows.
__device__ inline float clamped_relu2_val(float v, float limit, float inv_limit)
{
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    const float c = limit * tanhf(v * inv_limit);
    return c * c;
}

__device__ __forceinline__ void write_picks_relu2_f16(const float8 (&acc)[moe_tiles], unsigned gr0,
                                                      uint32_t rows, const uint32_t *pick,
                                                      uint32_t count, float limit, float inv_limit,
                                                      _Float16 *y16)
{
    const unsigned lane = threadIdx.x % wave;
#pragma unroll
    for (unsigned t = 0; t < moe_tiles; t++) {
        const unsigned i = 16U * t + lane % 16U;
#pragma unroll
        for (unsigned v = 0; v < 8U; v++) {
            const unsigned out = gr0 + 2U * v + lane / 16U;
            if (i < count && out < rows) {
                y16[static_cast<size_t>(pick[i]) * rows + out] =
                    static_cast<_Float16>(clamped_relu2_val(acc[t][v], limit, inv_limit));
            }
        }
    }
}

__device__ __forceinline__ half16 mxfp4_decode_half(const uint32_t (&words)[2], half2 d, unsigned h)
{
    half8 av = {};
#pragma unroll
    for (unsigned i = 0; i < 2U; i++) {
        const uint32_t codes = h == 0U ? words[i] : (words[i] >> 4U);
        const uint32_t doubled = rf_pairs::e2m1_doubled_bytes(codes) ^ 0x80808080U;
#pragma unroll
        for (unsigned pair = 0; pair < 2U; pair++) {
            const half2 wv = (plus_1024(doubled, pair) - half2{1152.0f16, 1152.0f16}) * d;
            av[4U * i + 2U * pair] = wv.x;
            av[4U * i + 2U * pair + 1U] = wv.y;
        }
    }
    return join(av);
}

__device__ __forceinline__ uint32_t paired_transpose_4x4_bytes(uint32_t x, unsigned q)
{
    const auto y =
        static_cast<uint32_t>(__shfl_xor(static_cast<int>(x), 2, static_cast<int>(wave)));
    const uint32_t z = (q & 2U) == 0U ? __builtin_amdgcn_perm(y, x, 0x05040100U)
                                      : __builtin_amdgcn_perm(x, y, 0x07060302U);
    const auto w =
        static_cast<uint32_t>(__shfl_xor(static_cast<int>(z), 1, static_cast<int>(wave)));
    return (q & 1U) == 0U ? __builtin_amdgcn_perm(w, z, 0x06020400U)
                          : __builtin_amdgcn_perm(z, w, 0x07030501U);
}

__device__ __forceinline__ void paired_transpose_8x8_bytes(uint32_t w0, uint32_t w1, unsigned q,
                                                           uint32_t (&words)[2])
{
    const uint32_t send = (q & 4U) == 0U ? w1 : w0;
    const auto recv =
        static_cast<uint32_t>(__shfl_xor(static_cast<int>(send), 4, static_cast<int>(wave)));
    const uint32_t a0 = (q & 4U) == 0U ? w0 : recv;
    const uint32_t a1 = (q & 4U) == 0U ? recv : w1;
    words[0] = paired_transpose_4x4_bytes(a0, q);
    words[1] = paired_transpose_4x4_bytes(a1, q);
}

__global__ __launch_bounds__(threads) void moe_gemm_mxfp4_relu2_f16_kernel(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
    const rf_moe_sorted *sorted, const _Float16 *x, float limit, float inv_limit, _Float16 *y16,
    shared_input inputs)
{
    constexpr unsigned groups = mxfp4_format::groups;
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][down_width + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned l = lane % 16U;
    const unsigned r0 = blockIdx.x * tile_rows * groups + threadIdx.x / wave * 16U * groups;
    const uint32_t blocks = k / mxfp4_format::block_weights;
    const uint8_t *row[groups];
#pragma unroll
    for (unsigned grp = 0; grp < groups; grp++) {
        const unsigned r = min(r0 + 16U * grp + l, rows - 1U);
        row[grp] = weights + sorted->tile_expert[blockIdx.y] * expert_stride +
                   static_cast<size_t>(r) * blocks * mxfp4_format::bytes;
    }
    float8 acc[groups][moe_tiles] = {};
    pick_prefetch<down_width> next;
    next.load(x, k, inputs.per_row(), pick, 0);
    for (uint32_t k0 = 0; k0 < k; k0 += down_width) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, k, inputs.per_row(), pick, min(k0 + down_width, k - down_width));
        const uint32_t b0 = k0 / mxfp4_format::block_weights;
#pragma unroll
        for (unsigned blk = 0; blk < down_width / mxfp4_format::block_weights; blk++) {
            uint32_t words[groups][2];
            half2 d[groups];
#pragma unroll
            for (unsigned grp = 0; grp < groups; grp++) {
                const uint8_t *bp = row[grp] + static_cast<size_t>(b0 + blk) * mxfp4_format::bytes;
                __builtin_memcpy(words[grp], bp + 1U + size_t{8} * lane_half(), sizeof words[grp]);
                d[grp] = splat(rf_pairs::e8m0_half(bp[0]));
            }
#pragma unroll
            for (unsigned h = 0; h < 2U; h++) {
                half16 a[groups];
#pragma unroll
                for (unsigned grp = 0; grp < groups; grp++) {
                    a[grp] = mxfp4_decode_half(words[grp], d[grp], h);
                }
#pragma unroll
                for (unsigned t = 0; t < moe_tiles; t++) {
                    const _Float16 *xt = &xs[16U * t + l][32U * blk + 16U * h];
                    const half16 b = b_joined(xt);
#pragma unroll
                    for (unsigned grp = 0; grp < groups; grp++) {
                        acc[grp][t] =
                            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[grp], b, acc[grp][t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned grp = 0; grp < groups; grp++) {
        write_picks_relu2_f16(acc[grp], r0 + 16U * grp, rows, pick, count, limit, inv_limit, y16);
    }
}

__device__ __forceinline__ half16 paired_mxfp4_fragment(const uint8_t *qs, const uint8_t *ex,
                                                        uint32_t rows, unsigned row, uint32_t b,
                                                        unsigned h, unsigned half_l)
{
    const uint8_t e_byte = ex[(static_cast<size_t>(b / 4U) * rows + row) * 4U + (b % 4U)];
    const half2 d = splat(rf_pairs::e8m0_half(e_byte));
    uint32_t words[2] = {};
    const size_t qbase =
        (static_cast<size_t>(b) * 16U + static_cast<size_t>(8U * half_l)) * rows + row;
#pragma unroll
    for (unsigned wi = 0; wi < 2U; wi++) {
        uint32_t w = 0U;
#pragma unroll
        for (unsigned bi = 0; bi < 4U; bi++) {
            w |= static_cast<uint32_t>(qs[qbase + static_cast<size_t>(4U * wi + bi) * rows])
                 << (8U * bi);
        }
        words[wi] = w;
    }
    half8 av = {};
#pragma unroll
    for (unsigned i = 0; i < 2U; i++) {
        const uint32_t codes = h == 0U ? words[i] : words[i] >> 4;
        const uint32_t doubled = rf_pairs::e2m1_doubled_bytes(codes) ^ 0x80808080U;
#pragma unroll
        for (unsigned pair = 0; pair < 2U; pair++) {
            const half2 wv = (plus_1024(doubled, pair) - half2{1152.0f16, 1152.0f16}) * d;
            av[4 * i + 2 * pair] = wv.x;
            av[4 * i + 2 * pair + 1] = wv.y;
        }
    }
    return join(av);
}

__global__ __launch_bounds__(threads) void moe_gemm_down_paired_kernel(const uint8_t *weights,
                                                                       size_t expert_stride,
                                                                       uint32_t rows, uint32_t k,
                                                                       const rf_moe_sorted *sorted,
                                                                       const _Float16 *x, float *y)
{
    constexpr unsigned groups = 2;
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][down_width + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned half_l = lane / 16U;
    const unsigned r0 = blockIdx.x * tile_rows * groups + threadIdx.x / wave * 16U * groups;
    unsigned r[groups];
#pragma unroll
    for (unsigned grp = 0; grp < groups; grp++) {
        r[grp] = min(r0 + 16U * grp + lane % 16U, rows - 1U);
    }
    const uint32_t blocks = k / 32U;
    const uint8_t *qs = weights + sorted->tile_expert[blockIdx.y] * expert_stride;
    const uint8_t *ex = qs + static_cast<size_t>(blocks) * 16U * rows;

    float8 acc[groups][moe_tiles] = {};
    pick_prefetch<down_width> next;
    next.load(x, k, 1, pick, 0);
    for (uint32_t k0 = 0; k0 < k; k0 += down_width) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, k, 1, pick, min(k0 + down_width, k - down_width));
#pragma unroll
        for (unsigned c = 0; c < down_width / 16U; c++) {
            const uint32_t m = (k0 + 16U * c) / 16U;
            const uint32_t b = m / 2U;
            const unsigned h = m % 2U;
            half16 a[groups];
#pragma unroll
            for (unsigned grp = 0; grp < groups; grp++) {
                a[grp] = paired_mxfp4_fragment(qs, ex, rows, r[grp], b, h, half_l);
            }
#pragma unroll
            for (unsigned t = 0; t < moe_tiles; t++) {
                const _Float16 *xt = &xs[16 * t + lane % 16U][size_t{16} * c];
                const half16 bfrag = b_joined(xt);
#pragma unroll
                for (unsigned grp = 0; grp < groups; grp++) {
                    acc[grp][t] =
                        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[grp], bfrag, acc[grp][t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned grp = 0; grp < groups; grp++) {
        write_picks(acc[grp], r0 + 16U * grp, rows, pick, count, y);
    }
}

template <unsigned Groups>
__device__ __forceinline__ void moe_down_fast_wmma_blk(
    const uint8_t *__restrict__ qs, uint32_t rows, uint32_t b0, unsigned blk, unsigned r0,
    unsigned half_l, unsigned l, unsigned q, unsigned c_off, const uint32_t (&ex4)[Groups],
    const _Float16 (&xs)[RF_MOE_TILE][down_width + 8], float8 (&acc)[Groups][moe_tiles])
{
    uint32_t words[Groups][2];
    half2 d[Groups];
#pragma unroll
    for (unsigned grp = 0; grp < Groups; grp++) {
        const size_t addr =
            (static_cast<size_t>(b0 + blk) * 16U + static_cast<size_t>(8U * half_l + q)) * rows +
            r0 + static_cast<size_t>(16U) * grp + c_off;
        const uint2 u = *reinterpret_cast<const uint2 *>(qs + addr);
        paired_transpose_8x8_bytes(u.x, u.y, q, words[grp]);
        d[grp] = splat(rf_pairs::e8m0_half(static_cast<uint8_t>(ex4[grp] >> (8U * blk))));
    }
#pragma unroll
    for (unsigned h = 0; h < 2U; h++) {
        half16 a[Groups];
#pragma unroll
        for (unsigned grp = 0; grp < Groups; grp++) {
            a[grp] = mxfp4_decode_half(words[grp], d[grp], h);
        }
#pragma unroll
        for (unsigned t = 0; t < moe_tiles; t++) {
            const half16 bfrag = b_joined(&xs[16U * t + l][32U * blk + 16U * h]);
#pragma unroll
            for (unsigned grp = 0; grp < Groups; grp++) {
                acc[grp][t] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[grp], bfrag, acc[grp][t]);
            }
        }
    }
}

// Fast coalesced pair-plane MXFP4 down GEMM when rows is a multiple of 256 and weights are 8-byte
// aligned: replaces 144 strided byte loads per 128-K step with 8 coalesced 64-bit loads + in-wave
// 8x8 byte butterfly transpose + 2 uint32 scale loads.
__global__ __launch_bounds__(threads) void moe_gemm_down_paired_fast_kernel(
    const uint8_t *__restrict__ weights, size_t expert_stride, uint32_t rows, uint32_t k,
    const rf_moe_sorted *__restrict__ sorted, const _Float16 *__restrict__ x, float *__restrict__ y)
{
    constexpr unsigned groups = 2;
    __shared__ __attribute__((aligned(16))) _Float16 xs[RF_MOE_TILE][down_width + 8];
    __shared__ uint32_t pick[RF_MOE_TILE];
    if (blockIdx.y >= sorted->n_tiles) {
        return;
    }
    const uint32_t count = tile_picks(sorted, blockIdx.y, pick);
    const unsigned lane = threadIdx.x % wave;
    const unsigned half_l = lane / 16U;
    const unsigned l = lane % 16U;
    const unsigned q = l & 7U;
    const unsigned c_off = (l >> 3U) * 8U;
    const unsigned r0 = blockIdx.x * tile_rows * groups + threadIdx.x / wave * 16U * groups;
    const uint32_t blocks = k / 32U;
    const uint8_t *qs = weights + sorted->tile_expert[blockIdx.y] * expert_stride;
    const uint8_t *ex = qs + static_cast<size_t>(blocks) * 16U * rows;

    float8 acc[groups][moe_tiles] = {};
    pick_prefetch<down_width> next;
    next.load(x, k, 1, pick, 0);
    for (uint32_t k0 = 0; k0 < k; k0 += down_width) {
        __syncthreads();
        next.store(count, xs);
        __syncthreads();
        next.load(x, k, 1, pick, min(k0 + down_width, k - down_width));
        const uint32_t b0 = k0 / 32U;
        uint32_t ex4[groups];
#pragma unroll
        for (unsigned grp = 0; grp < groups; grp++) {
            ex4[grp] =
                *reinterpret_cast<const uint32_t *>(ex + (static_cast<size_t>(b0 >> 2U) * rows +
                                                          r0 + static_cast<size_t>(16U) * grp + l) *
                                                             4U);
        }
#pragma unroll
        for (unsigned blk = 0; blk < 4U; blk++) {
            moe_down_fast_wmma_blk<groups>(qs, rows, b0, blk, r0, half_l, l, q, c_off, ex4, xs,
                                           acc);
        }
    }
#pragma unroll
    for (unsigned grp = 0; grp < groups; grp++) {
        write_picks(acc[grp], r0 + 16U * grp, rows, pick, count, y);
    }
}

// The alignment of an expert's weights a format needs: none for byte-aligned blocks (MXFP4's
// 17 bytes), 16 bytes for whole Q4_K blocks, 2 for the rest.
template <typename Format> constexpr unsigned stride_alignment()
{
    if (Format::bytes % 2 != 0) {
        return 1;
    }
    return Format::block_weights == 256 && Format::bytes % 16 == 0 ? 16 : 2;
}

// Shared: per_row may be more than 1 (a kernel more, for the formats that take it).
template <typename Format, bool Shared = false>
hipError_t launch_down(const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k,
                       const rf_moe_sorted *sorted, uint32_t n_picks, const uint16_t *x, float *y,
                       hipStream_t stream, uint32_t per_row = 1)
{
    const unsigned stride_align = stride_alignment<Format>();
    if (weights == nullptr || sorted == nullptr || x == nullptr || y == nullptr || per_row == 0 ||
        (!Shared && per_row != 1) || expert_stride % stride_align != 0 ||
        (Format::bytes % 16 == 0 && !aligned16(weights)) || k == 0 || k % down_width != 0 ||
        k % Format::block_weights != 0 || !aligned8(x) || n_picks > RF_MOE_SORT_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const unsigned rows_a_tile = tile_rows * Format::groups;
    const dim3 grid((rows + rows_a_tile - 1) / rows_a_tile, moe_max_tiles(n_picks));
    const auto *x16 = reinterpret_cast<const _Float16 *>(x);
    if constexpr (Shared) {
        if (per_row != 1) {
            moe_gemm_down_kernel<Format, Format::groups, shared_input>
                <<<grid, threads, 0, stream>>>(weights, expert_stride, rows, k, sorted, x16, y,
                                               shared_input(per_row));
            return hipGetLastError();
        }
    }
    moe_gemm_down_kernel<Format, Format::groups, one_input><<<grid, threads, 0, stream>>>(
        weights, expert_stride, rows, k, sorted, x16, y, one_input{});
    return hipGetLastError();
}

// y[r * y_stride + c] = x[r * x_stride + c] as f16: a thread 4 of them.
__global__ __launch_bounds__(threads) void to_f16_kernel(const float *x, size_t x_stride,
                                                         uint32_t n, _Float16 *y, size_t y_stride)
{
    const unsigned c = 4 * (blockIdx.x * threads + threadIdx.x);
    if (c >= n) {
        return;
    }
    const float4 v = *reinterpret_cast<const float4 *>(x + blockIdx.y * x_stride + c);
    *reinterpret_cast<half4 *>(y + blockIdx.y * y_stride + c) =
        half4{static_cast<_Float16>(v.x), static_cast<_Float16>(v.y), static_cast<_Float16>(v.z),
              static_cast<_Float16>(v.w)};
}

} // namespace

extern "C" hipError_t rf_moe_sort(const int32_t *ids, uint32_t n_picks, uint32_t n_experts,
                                  rf_moe_sorted *sorted, hipStream_t stream)
{
    if (ids == nullptr || sorted == nullptr || n_picks == 0 || n_picks > RF_MOE_SORT_MAX_PICKS ||
        n_experts == 0 || n_experts > RF_EXPERTS_SORT_MAX) {
        return hipErrorInvalidValue;
    }
    moe_sort_kernel<<<1, sort_threads, 0, stream>>>(ids, n_picks, n_experts, sorted);
    return hipGetLastError();
}

extern "C" hipError_t rf_to_f16(const float *x, size_t x_stride, uint32_t rows, uint32_t n,
                                uint16_t *y, size_t y_stride, hipStream_t stream)
{
    if (x == nullptr || y == nullptr || !aligned16(x) || !aligned8(y) || n % 4 != 0 ||
        x_stride % 4 != 0 || x_stride < n || y_stride % 4 != 0 || y_stride < n || rows > 65535) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    const dim3 grid((n / 4 + threads - 1) / threads, rows);
    to_f16_kernel<<<grid, threads, 0, stream>>>(x, x_stride, n, reinterpret_cast<_Float16 *>(y),
                                                y_stride);
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_situ_q4_k(const uint8_t *weights, size_t expert_stride,
                                            uint32_t ff, uint32_t k, const rf_moe_sorted *sorted,
                                            uint32_t n_picks, uint32_t n_used, const uint16_t *x,
                                            size_t x_stride, float beta, float linear_beta,
                                            float *s, uint16_t *s16, hipStream_t stream)
{
    if (weights == nullptr || sorted == nullptr || x == nullptr ||
        (s == nullptr) == (s16 == nullptr) || !aligned16(weights) || expert_stride % 16 != 0 ||
        k == 0 || k % block_weights != 0 || !aligned8(x) || x_stride % 4 != 0 || x_stride < k ||
        n_used == 0 || n_picks > RF_MOE_SORT_MAX_PICKS || !(beta > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (ff == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const situ_act act(situ_params{beta, 1.0f / beta, linear_beta,
                                   linear_beta > 0.0f ? 1.0f / linear_beta : 0.0f});
    const dim3 grid((ff + tile_rows - 1) / tile_rows, moe_max_tiles(n_picks));
    const auto *x16 = reinterpret_cast<const _Float16 *>(x);
    // up row j is row ff + j of the same matrix
    const auto up_offset = static_cast<ptrdiff_t>(ff) * (k / block_weights) * q4_k_block::bytes;
    if (s16 != nullptr) {
        moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
            weights, up_offset, expert_stride, ff, k, sorted, n_used, x16, x_stride, act,
            reinterpret_cast<_Float16 *>(s16));
    } else {
        moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
            weights, up_offset, expert_stride, ff, k, sorted, n_used, x16, x_stride, act, s);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_swiglu_q4_k(const uint8_t *gate, const uint8_t *up,
                                              size_t expert_stride, uint32_t ff, uint32_t k,
                                              const rf_moe_sorted *sorted, uint32_t n_picks,
                                              uint32_t n_used, const uint16_t *x, size_t x_stride,
                                              uint16_t *s16, hipStream_t stream)
{
    if (gate == nullptr || up == nullptr || sorted == nullptr || x == nullptr || s16 == nullptr ||
        !aligned16(gate) || !aligned16(up) || expert_stride % 16 != 0 || k == 0 ||
        k % block_weights != 0 || !aligned8(x) || x_stride % 4 != 0 || x_stride < k ||
        n_used == 0 || n_picks > RF_MOE_SORT_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (ff == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const dim3 grid((ff + tile_rows - 1) / tile_rows, moe_max_tiles(n_picks));
    moe_gemm_situ_q4_k_kernel<<<grid, threads, 0, stream>>>(
        gate, up - gate, expert_stride, ff, k, sorted, n_used,
        reinterpret_cast<const _Float16 *>(x), x_stride, swiglu_act{},
        reinterpret_cast<_Float16 *>(s16));
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_q8_0(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q8_0_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_mxfp4(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                        uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                        uint32_t per_row, const uint16_t *x, float *y,
                                        hipStream_t stream)
{
    return launch_down<mxfp4_format, true>(weights, expert_stride, rows, k, sorted, n_picks, x, y,
                                           stream, per_row);
}

extern "C" hipError_t rf_moe_gemm_mxfp4_relu2_f16(const uint8_t *weights, size_t expert_stride,
                                                  uint32_t rows, uint32_t k,
                                                  const rf_moe_sorted *sorted, uint32_t n_picks,
                                                  uint32_t per_row, const uint16_t *x, float limit,
                                                  uint16_t *y16, hipStream_t stream)
{
    if (weights == nullptr || sorted == nullptr || x == nullptr || y16 == nullptr || per_row == 0 ||
        k == 0 || k % down_width != 0 || !aligned8(x) || !aligned8(y16) ||
        n_picks > RF_MOE_SORT_MAX_PICKS || !(limit > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const unsigned rows_a_tile = tile_rows * mxfp4_format::groups;
    const dim3 grid((rows + rows_a_tile - 1U) / rows_a_tile, moe_max_tiles(n_picks));
    moe_gemm_mxfp4_relu2_f16_kernel<<<grid, threads, 0, stream>>>(
        weights, expert_stride, rows, k, sorted, reinterpret_cast<const _Float16 *>(x), limit,
        1.0f / limit, reinterpret_cast<_Float16 *>(y16), shared_input(per_row));
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_mxfp4_paired(const uint8_t *weights, size_t expert_stride,
                                               uint32_t rows, uint32_t k,
                                               const rf_moe_sorted *sorted, uint32_t n_picks,
                                               const uint16_t *x, float *y, hipStream_t stream)
{
    if (weights == nullptr || sorted == nullptr || x == nullptr || y == nullptr || k == 0 ||
        k % down_width != 0 || !aligned8(x) || n_picks > RF_MOE_SORT_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_picks == 0) {
        return hipSuccess;
    }
    const unsigned rows_a_tile = tile_rows * 2U;
    const dim3 grid((rows + rows_a_tile - 1U) / rows_a_tile, moe_max_tiles(n_picks));
    if (rows % rows_a_tile == 0U && aligned8(weights) && expert_stride % 8U == 0U) {
        moe_gemm_down_paired_fast_kernel<<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, k, sorted, reinterpret_cast<const _Float16 *>(x), y);
    } else {
        moe_gemm_down_paired_kernel<<<grid, threads, 0, stream>>>(
            weights, expert_stride, rows, k, sorted, reinterpret_cast<const _Float16 *>(x), y);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_moe_gemm_q5_0(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q5_0_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_q4_k(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q4_k_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

extern "C" hipError_t rf_moe_gemm_q6_k(const uint8_t *weights, size_t expert_stride, uint32_t rows,
                                       uint32_t k, const rf_moe_sorted *sorted, uint32_t n_picks,
                                       const uint16_t *x, float *y, hipStream_t stream)
{
    return launch_down<q6_k_format>(weights, expert_stride, rows, k, sorted, n_picks, x, y, stream);
}

namespace
{

template <bool AllowEpilogue>
bool valid_gemm_segment(const rf_q4_k_segment &s, uint32_t k, bool aligned_rows)
{
    const bool weights_aligned =
        aligned_rows ? aligned16(s.weights) : reinterpret_cast<uintptr_t>(s.weights) % 2 == 0;
    const bool has_out = AllowEpilogue ? (s.y != nullptr || s.y16 != nullptr) : s.y != nullptr;
    const bool has_epilogue = s.bias != nullptr || s.y16 != nullptr || s.x_bf16;
    return s.weights != nullptr && s.x16 != nullptr && has_out &&
           (AllowEpilogue || !has_epilogue) && weights_aligned && aligned8(s.x16) &&
           s.x_stride % 4 == 0 && (s.x_stride == 0 || s.x_stride >= k) &&
           (s.y_stride == 0 || s.y_stride >= s.rows);
}

template <typename Block, bool AllowEpilogue = false>
hipError_t launch_gemm(const rf_q4_k_segment *segments, uint32_t count, uint32_t k, uint32_t tokens,
                       bool aligned_rows, hipStream_t stream, uint32_t splits = 1,
                       float *partial = nullptr)
{
    if (segments == nullptr || count == 0 || count > RF_Q4_K_MAX_SEGMENTS || k == 0 ||
        k % block_weights != 0 || tokens == 0 || splits == 0 || splits > k / block_weights ||
        (splits > 1 && (count != 1 || partial == nullptr))) {
        return hipErrorInvalidValue;
    }
    segment_table table = {};
    table.count = count;
    table.k = k;
    table.tokens = tokens;
    table.splits = splits;
    table.partial = partial;
    uint32_t tiles = 0;
    bool epilogue = false;
    for (uint32_t i = 0; i < count; i++) {
        const rf_q4_k_segment &s = segments[i];
        if (!valid_gemm_segment<AllowEpilogue>(s, k, aligned_rows)) {
            return hipErrorInvalidValue;
        }
        epilogue = epilogue || s.bias != nullptr || s.y16 != nullptr;
        table.seg[i] = s;
        table.first_tile[i] = tiles;
        tiles += (s.rows + dense_tile_rows - 1) / dense_tile_rows;
    }
    table.first_tile[count] = tiles;
    if (tiles == 0) {
        return hipSuccess;
    }
    const dim3 grid(tiles, (tokens + tile_tokens - 1) / tile_tokens, splits);
    if constexpr (AllowEpilogue) {
        if (splits == 1 && epilogue) {
            gemm_kernel<Block, true><<<grid, threads, 0, stream>>>(table);
            return hipGetLastError();
        }
    }
    gemm_kernel<Block, false><<<grid, threads, 0, stream>>>(table);
    if (splits > 1) {
        const rf_q4_k_segment &s = segments[0];
        const size_t n = static_cast<size_t>(s.rows) * tokens;
        sum_splits_kernel<<<static_cast<uint32_t>((n + threads - 1) / threads), threads, 0,
                            stream>>>(partial, splits, s.rows, tokens, s.bias, s.y,
                                      reinterpret_cast<_Float16 *>(s.y16),
                                      s.y_stride != 0 ? s.y_stride : s.rows);
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_gemm_q4_k_segments(const rf_q4_k_segment *segments, uint32_t count,
                                            uint32_t k, uint32_t tokens, hipStream_t stream)
{
    return launch_gemm<q4_k_block>(segments, count, k, tokens, true, stream);
}

extern "C" hipError_t rf_gemm_q6_k(const rf_q4_k_segment *segment, uint32_t k, uint32_t tokens,
                                   hipStream_t stream)
{
    return launch_gemm<q6_k_block>(segment, 1, k, tokens, false, stream);
}

extern "C" hipError_t rf_gemm_q8_0(const rf_q4_k_segment *segment, uint32_t k, uint32_t tokens,
                                   hipStream_t stream)
{
    return launch_gemm<q8_0_block>(segment, 1, k, tokens, false, stream);
}

extern "C" hipError_t rf_gemm_bf16(const rf_q4_k_segment *segment, uint32_t k, uint32_t tokens,
                                   uint32_t splits, float *partial, hipStream_t stream)
{
    if (segment != nullptr && !segment->x_bf16 && k != 0 && k % block_weights == 0) {
        return launch_gemm<bf16_block, true>(segment, 1, k, tokens, true, stream, splits, partial);
    }
    if (segment == nullptr || k == 0 || k % 16 != 0 || tokens == 0 || splits == 0 ||
        splits > (k + block_weights - 1) / block_weights || (splits > 1 && partial == nullptr) ||
        !valid_gemm_segment<true>(*segment, k, true)) {
        return hipErrorInvalidValue;
    }
    const rf_q4_k_segment &s = *segment;
    const uint32_t tiles = (s.rows + dense_tile_rows - 1) / dense_tile_rows;
    if (tiles == 0) {
        return hipSuccess;
    }
    segment_table table = {};
    table.count = 1;
    table.k = k;
    table.tokens = tokens;
    table.splits = splits;
    table.partial = partial;
    table.seg[0] = s;
    table.first_tile[0] = 0;
    table.first_tile[1] = tiles;
    const bool epilogue = s.bias != nullptr || s.y16 != nullptr;
    const dim3 grid(tiles, (tokens + tile_tokens - 1) / tile_tokens, splits);
    if (s.x_bf16) {
        const bool k16 = k % block_weights != 0;
        if (splits == 1 && epilogue) {
            if (k16) {
                gemm_bf16_native_kernel<true, true><<<grid, threads, 0, stream>>>(table);
            } else {
                gemm_bf16_native_kernel<false, true><<<grid, threads, 0, stream>>>(table);
            }
            return hipGetLastError();
        }
        if (k16) {
            gemm_bf16_native_kernel<true, false><<<grid, threads, 0, stream>>>(table);
        } else {
            gemm_bf16_native_kernel<false, false><<<grid, threads, 0, stream>>>(table);
        }
    } else if (splits == 1 && epilogue) {
        gemm_bf16_k16_kernel<true><<<grid, threads, 0, stream>>>(table);
        return hipGetLastError();
    } else {
        gemm_bf16_k16_kernel<false><<<grid, threads, 0, stream>>>(table);
    }
    if (splits > 1) {
        const size_t n = static_cast<size_t>(s.rows) * tokens;
        sum_splits_kernel<<<static_cast<uint32_t>((n + threads - 1) / threads), threads, 0,
                            stream>>>(partial, splits, s.rows, tokens, s.bias, s.y,
                                      reinterpret_cast<_Float16 *>(s.y16),
                                      s.y_stride != 0 ? s.y_stride : s.rows);
    }
    return hipGetLastError();
}

// F32 products of many tokens (rf_kernels.h, rf_gemm_f32), for weights kept in f32 (routers):
// y = W x for F32 W of rows x k and, with Extra, an extra row (row `rows`, a router's shared
// one), the sums in f32 FMAs in order of k: a workgroup takes 64 rows x 64 tokens through LDS
// 16 k at a time, a thread 4 rows (r, r + 16, ..) x 4 tokens. Qwen4's router prefill kernel
// before, its instructions unchanged with Extra.

#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned f32_rows_each = 4;   // rows a thread
constexpr unsigned f32_tokens_each = 4; // tokens a thread
constexpr unsigned f32_rows = 16 * f32_rows_each;
constexpr unsigned f32_tokens = 16 * f32_tokens_each;
constexpr unsigned f32_k = 16;
constexpr unsigned threads = 256;

struct f32_gemm_args {
    const float *w;
    uint32_t rows;
    const float *extra;
    uint32_t k;
    const float *x;
    uint32_t tokens;
    float *y;
    float *extra_y;
};

// Row r of the product's rows + 1 (the extra last), or null past them.
__device__ const float *f32_gemm_row(const f32_gemm_args &a, uint32_t r)
{
    if (r < a.rows) {
        return a.w + static_cast<size_t>(r) * a.k;
    }
    return r == a.rows ? a.extra : nullptr;
}

// A chunk of 16 k of the tile's rows (or tokens) in LDS, [k][row].
template <unsigned N> using chunk = float[f32_k][N + 4];

// The thread's 4 values of k (from 4 (threadIdx.x % 4)) of row (or token) threadIdx.x / 4.
template <unsigned N> __device__ void store_chunk(chunk<N> &c, float4 v)
{
    const unsigned at = threadIdx.x / 4;
    const unsigned k = 4 * (threadIdx.x % 4);
    if (at < N) {
        c[k][at] = v.x;
        c[k + 1][at] = v.y;
        c[k + 2][at] = v.z;
        c[k + 3][at] = v.w;
    }
}

// The thread's rows (tr + 16 i) x tokens (tt + 16 j), summed over k.
template <bool Extra> class f32_gemm_sums
{
  public:
    __device__ void add(const chunk<f32_rows> &ws, const chunk<f32_tokens> &xs)
    {
        const unsigned tr = threadIdx.x % 16;
        const unsigned tt = threadIdx.x / 16;
#pragma unroll
        for (unsigned kk = 0; kk < f32_k; kk++) {
            float wr[f32_rows_each];
            float xt[f32_tokens_each];
#pragma unroll
            for (unsigned i = 0; i < f32_rows_each; i++) {
                wr[i] = ws[kk][tr + 16 * i];
            }
#pragma unroll
            for (unsigned j = 0; j < f32_tokens_each; j++) {
                xt[j] = xs[kk][tt + 16 * j];
            }
#pragma unroll
            for (unsigned i = 0; i < f32_rows_each; i++) {
#pragma unroll
                for (unsigned j = 0; j < f32_tokens_each; j++) {
                    acc[i][j] = fmaf(wr[i], xt[j], acc[i][j]);
                }
            }
        }
    }

    __device__ void write(const f32_gemm_args &a, uint32_t r0, uint32_t t0) const
    {
        const unsigned tr = threadIdx.x % 16;
        const unsigned tt = threadIdx.x / 16;
#pragma unroll
        for (unsigned i = 0; i < f32_rows_each; i++) {
#pragma unroll
            for (unsigned j = 0; j < f32_tokens_each; j++) {
                write_one(a, r0 + tr + 16 * i, t0 + tt + 16 * j, acc[i][j]);
            }
        }
    }

  private:
    __device__ static void write_one(const f32_gemm_args &a, uint32_t r, uint32_t t, float v)
    {
        if (t >= a.tokens || r > a.rows || (!Extra && r == a.rows)) {
            return;
        }
        if (r < a.rows) {
            a.y[static_cast<size_t>(t) * a.rows + r] = v;
        } else {
            a.extra_y[t] = v;
        }
    }

    float acc[f32_rows_each][f32_tokens_each] = {};
};

template <bool Extra> __global__ __launch_bounds__(threads) void f32_gemm_kernel(f32_gemm_args a)
{
    __shared__ chunk<f32_rows> ws;
    __shared__ chunk<f32_tokens> xs;
    const uint32_t r0 = blockIdx.x * f32_rows;
    const uint32_t t0 = blockIdx.y * f32_tokens;
    // the thread's loads: row (or token) threadIdx.x / 4, k 4 (threadIdx.x % 4) .. + 3
    const unsigned load_at = threadIdx.x / 4;
    const unsigned load_k = 4 * (threadIdx.x % 4);
    const float *w_row = load_at < f32_rows ? f32_gemm_row(a, r0 + load_at) : nullptr;
    const float *x_row = load_at < f32_tokens && t0 + load_at < a.tokens
                             ? a.x + static_cast<size_t>(t0 + load_at) * a.k
                             : nullptr;
    // the chunk of k from k0, loaded a chunk ahead
    const auto load = [&](const float *row, uint32_t k0) {
        return row != nullptr ? *reinterpret_cast<const float4 *>(row + k0 + load_k) : float4{};
    };
    float4 w_next = load(w_row, 0);
    float4 x_next = load(x_row, 0);
    f32_gemm_sums<Extra> sums;
    for (uint32_t k0 = 0; k0 < a.k; k0 += f32_k) {
        const float4 wv = w_next;
        const float4 xv = x_next;
        __syncthreads(); // the last chunk is read
        store_chunk<f32_rows>(ws, wv);
        store_chunk<f32_tokens>(xs, xv);
        __syncthreads();
        // the next chunk's loads go out here, after the barriers (whose fences wait for every
        // load), and arrive during this chunk's products
        if (k0 + f32_k < a.k) {
            w_next = load(w_row, k0 + f32_k);
            x_next = load(x_row, k0 + f32_k);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // the loads stay here
        sums.add(ws, xs);
    }
    sums.write(a, r0, t0);
}

} // namespace

extern "C" hipError_t rf_gemm_f32(const float *w, uint32_t rows, const float *extra, uint32_t k,
                                  const float *x, uint32_t tokens, float *y, float *extra_y,
                                  hipStream_t stream)
{
    const auto aligned = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (w == nullptr || x == nullptr || y == nullptr ||
        (extra == nullptr) != (extra_y == nullptr) || k == 0 || k % f32_k != 0 || !aligned(w) ||
        (extra != nullptr && !aligned(extra)) || !aligned(x)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    const f32_gemm_args a = {w, rows, extra, k, x, tokens, y, extra_y};
    if (extra != nullptr) {
        const dim3 grid((rows + 1 + f32_rows - 1) / f32_rows,
                        (tokens + f32_tokens - 1) / f32_tokens);
        f32_gemm_kernel<true><<<grid, threads, 0, stream>>>(a);
    } else {
        const dim3 grid((rows + f32_rows - 1) / f32_rows, (tokens + f32_tokens - 1) / f32_tokens);
        f32_gemm_kernel<false><<<grid, threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

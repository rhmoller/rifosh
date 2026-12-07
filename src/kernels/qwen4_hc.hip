// The Qwen4 hyper-connections (rf_qwen4_ops.h): the mixer's low-rank product, its fused
// norm and up product, the pre-mix and the post-combine.

#include "qwen4_common.h"
#include "rf_qwen4_ops.h"
#include "weighted_sum.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace
{

// --- Hyper-connections -----------------------------------------------------------------------

// Grid (values, token) here and below where a kernel takes y as the token.
__global__ void hc_low_kernel(const float *down, uint32_t rank, uint32_t n_inject, float inv_hc,
                              float *lo, float *inject)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    const float *d = down + t * (rank + n_inject);
    if (i < rank) {
        lo[t * rank + i] = silu(d[i] * inv_hc);
    } else if (i < rank + n_inject) {
        inject[t * n_inject + i - rank] = d[i] * inv_hc;
    }
}

__global__ void hc_pre_kernel(const float *xn, const float *gate, uint32_t n, uint32_t hc,
                              float scale, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const size_t at = static_cast<size_t>(blockIdx.y) * hc * n;
    float sum = 0.0f;
    for (unsigned s = 0; s < hc; s++) {
        const size_t here = at + static_cast<size_t>(s) * n + i;
        sum += xn[here] * sigmoid(gate[here]);
    }
    out[static_cast<size_t>(blockIdx.y) * n + i] = scale * sum;
}

__global__ void hc_post_kernel(const float *block, const float *inject, uint32_t n, uint32_t hc,
                               float *res)
{
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n * hc) {
        return;
    }
    const size_t t = blockIdx.y;
    const float w = sigmoid(inject[t * hc + at / n]) * 2.0f;
    float *r = res + t * hc * n;
    r[at] = block[t * n + at % n] * w + r[at];
}

// Workgroup (stream, token): hc_post_kernel's update of the stream's part of res, then
// norm_kernel's norm of it, each value as those kernels compute it. Halves: the norm as f16
// (as to_f16_kernel rounds it) and the stream's scale, not the norm itself.
template <bool Halves>
__global__ __launch_bounds__(threads) void hc_post_norm_kernel(rf_qwen4_hc_post_norm_args a)
{
    const unsigned s = blockIdx.x;
    const size_t t = blockIdx.y;
    float *r = a.res + (t * a.hc + s) * a.n;
    const float w = a.block != nullptr ? sigmoid(a.inject[t * a.hc + s]) * 2.0f : 0.0f;
    float v[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        v[j] = 0.0f;
        if (i < a.n && a.block != nullptr) {
            v[j] = a.block[t * a.n + i] * w + r[i];
            r[i] = v[j];
        } else if (i < a.n) {
            v[j] = r[i];
        }
    }
    const float *weight = a.weight + static_cast<size_t>(s) * a.n;
    if (!Halves) {
        norm_values(v, a.n, weight, a.eps, 1.0f, a.xn + (t * a.hc + s) * a.n);
        return;
    }
    const float scale = norm_scale(v, a.n, a.eps);
    if (threadIdx.x == 0) {
        a.scales[t * a.hc + s] = scale;
    }
    auto *out = reinterpret_cast<_Float16 *>(a.xn16) + (t * a.hc + s) * a.n;
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < a.n) {
            out[i] = static_cast<_Float16>(norm_value(v[j], scale, weight, 1.0f, nullptr, i));
        }
    }
}

// Workgroup per 2 columns c of the mixer's up product, a wave per (column, stream) row
// s * n + c: hc_low_kernel's lo (in LDS) and inject (workgroup 0), each row's dot as
// matvec_bf16_kernel computes it, then hc_pre_kernel's mixing of the column's 4 streams.
template <unsigned Tokens>
__global__ __launch_bounds__(threads) void hc_up_kernel(rf_qwen4_hc_up_args a)
{
    __shared__ float lo[Tokens][RF_QWEN4_HC_RANK_MAX];
    __shared__ float gates[Tokens][waves_per_group];
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned s = w % 4;
    const unsigned c = blockIdx.x * 2 + w / 4;
    const unsigned row = s * a.n + c;
    const uint32_t rows = a.hc * a.n;
    const auto *wr = reinterpret_cast<const uint4 *>(a.weights + static_cast<size_t>(row) * a.rank);
    // the row's first weights in flight while lo is made
    const uint4 first = lane < a.rank / 8 ? wr[lane] : uint4{};
    const float inv_hc = 1.0f / static_cast<float>(a.hc);
    const uint32_t down_n = a.rank + a.n_inject;
    for (unsigned i = threadIdx.x; i < Tokens * down_n; i += threads) {
        const unsigned t = i / down_n;
        const unsigned j = i % down_n;
        const float d = a.down[static_cast<size_t>(t) * down_n + j];
        if (j < a.rank) {
            lo[t][j] = silu(d * inv_hc);
        } else if (blockIdx.x == 0) {
            a.inject[static_cast<size_t>(t) * a.n_inject + j - a.rank] = d * inv_hc;
        }
    }
    __syncthreads();
    float acc[Tokens] = {};
    for (unsigned i = lane; i < a.rank / 8; i += wave) {
        const uint4 p = i == lane ? first : wr[i];
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (size_t t = 0; t < Tokens; t++) {
            const float *in = &lo[t][static_cast<size_t>(i) * 8];
#pragma unroll
            for (size_t j = 0; j < 4; j++) {
                acc[t] += bf16_to_float(static_cast<uint16_t>(words[j] & 0xFFFFU)) * in[2 * j];
                acc[t] += bf16_to_float(static_cast<uint16_t>(words[j] >> 16)) * in[2 * j + 1];
            }
        }
    }
#pragma unroll
    for (size_t t = 0; t < Tokens; t++) {
        const float sum = wave_sum(acc[t]);
        if (lane == 0) {
            a.gate[t * rows + row] = sum;
            gates[t][w] = sum;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2 * Tokens) {
        const unsigned t = threadIdx.x / 2;
        const unsigned col = threadIdx.x % 2;
        const size_t at = static_cast<size_t>(t) * a.hc * a.n;
        const unsigned i = blockIdx.x * 2 + col;
        float sum = 0.0f;
        for (unsigned st = 0; st < a.hc; st++) {
            sum += a.xn[at + static_cast<size_t>(st) * a.n + i] * sigmoid(gates[t][st + 4 * col]);
        }
        a.mixed[static_cast<size_t>(t) * a.n + i] = inv_hc * sum;
    }
}

template <unsigned... Counts>
void launch_hc_up(std::integer_sequence<unsigned, Counts...> /*counts*/,
                  const rf_qwen4_hc_up_args &a, hipStream_t stream)
{
    (void)((a.tokens == Counts + 1 &&
            (hc_up_kernel<Counts + 1><<<dim3(a.n / 2), threads, 0, stream>>>(a), true)) ||
           ...);
}

} // namespace

extern "C" hipError_t rf_qwen4_hc_low(const float *down, uint32_t rank, uint32_t n_inject,
                                      uint32_t hc, uint32_t tokens, float *lo, float *inject,
                                      hipStream_t stream)
{
    if (hc == 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t n = rank + n_inject;
    if (n == 0 || tokens == 0) {
        return hipSuccess;
    }
    hc_low_kernel<<<dim3(groups_of(n, threads), tokens), threads, 0, stream>>>(
        down, rank, n_inject, 1.0f / static_cast<float>(hc), lo, inject);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_post_norm(const rf_qwen4_hc_post_norm_args *args,
                                            hipStream_t stream)
{
    const rf_qwen4_hc_post_norm_args &a = *args;
    const bool halves = a.xn16 != nullptr;
    if (a.hc == 0 || a.n > norm_narrow_n || (a.xn != nullptr) == halves ||
        (halves && a.scales == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (a.n == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    if (halves) {
        hc_post_norm_kernel<true><<<dim3(a.hc, a.tokens), threads, 0, stream>>>(a);
    } else {
        hc_post_norm_kernel<false><<<dim3(a.hc, a.tokens), threads, 0, stream>>>(a);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_up(const rf_qwen4_hc_up_args *args, hipStream_t stream)
{
    const rf_qwen4_hc_up_args &a = *args;
    if (a.hc * 2 != waves_per_group || a.n % 2 != 0 || a.rank % 8 != 0 ||
        a.rank > RF_QWEN4_HC_RANK_MAX || a.tokens > tokens_max || !aligned16(a.weights)) {
        return hipErrorInvalidValue;
    }
    if (a.n == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    launch_hc_up(std::make_integer_sequence<unsigned, tokens_max>{}, a, stream);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_pre(const float *xn, const float *gate, uint32_t n, uint32_t hc,
                                      uint32_t tokens, float *out, hipStream_t stream)
{
    if (hc == 0) {
        return hipErrorInvalidValue;
    }
    if (n == 0 || tokens == 0) {
        return hipSuccess;
    }
    hc_pre_kernel<<<dim3(groups_of(n, threads), tokens), threads, 0, stream>>>(
        xn, gate, n, hc, 1.0f / static_cast<float>(hc), out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_post(const float *block, const float *inject, uint32_t n,
                                       uint32_t hc, uint32_t tokens, float *res, hipStream_t stream)
{
    if (n == 0 || hc == 0 || tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(groups_of(static_cast<size_t>(n) * hc, threads), tokens);
    hc_post_kernel<<<grid, threads, 0, stream>>>(block, inject, n, hc, res);
    return hipGetLastError();
}

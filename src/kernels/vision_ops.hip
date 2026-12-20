// Shared vision encoder kernels (rf_vision_ops.h) other than attention: padded patch im2col,
// RMSNorm and LayerNorm with optional f16 output, tanh/erf GELU, SwiGLU, layer scale and 2D
// RoPE.

#include "prim/math.h"
#include "prim/reduce.h"
#include "rf_ops.h"
#include "rf_vision_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned grid_max = 65535;
constexpr unsigned norm_per_thread = RF_NORM_MAX_N / threads;
static_assert(norm_per_thread * threads == RF_NORM_MAX_N);
constexpr float gelu_sqrt_2_over_pi = 0.79788456080286535588f;
constexpr float gelu_cubic_coeff = 0.044715f;
constexpr float gelu_inv_sqrt2 = 0.70710678118654752440f;

uint32_t groups_for(uint32_t n)
{
    return (n + threads - 1) / threads;
}

// --- Padded patch im2col ---------------------------------------------------------------------

// One workgroup per patch: copies 3 x patch x patch from planar CHW into f16, zero-padded to
// k_padded. When block_2x2 is true, row p is mapped to patch (ty*2+dy, tx*2+dx) in 2x2 block order.
template <bool block_2x2>
__global__ __launch_bounds__(threads) void im2col_f16_kernel(const float *chw, uint32_t width,
                                                             uint32_t height, uint32_t patch,
                                                             uint32_t k_padded, _Float16 *out16)
{
    const uint32_t nx = width / patch;
    const uint32_t p = blockIdx.x;
    uint32_t py = 0;
    uint32_t px = 0;
    if constexpr (block_2x2) {
        const uint32_t pw = nx / 2;
        const uint32_t blk = p / 4;
        const uint32_t sub = p % 4;
        py = (blk / pw) * 2 + (sub / 2);
        px = (blk % pw) * 2 + (sub & 1U);
    } else {
        py = p / nx;
        px = p % nx;
    }
    const uint32_t pp = patch * patch;
    const uint32_t k_real = 3 * pp;
    const size_t plane = static_cast<size_t>(width) * height;
    _Float16 *dst = out16 + static_cast<size_t>(p) * k_padded;
    for (uint32_t i = threadIdx.x; i < k_padded; i += threads) {
        _Float16 val = 0.0f16;
        if (i < k_real) {
            const uint32_t c = i / pp;
            const uint32_t rem = i % pp;
            const uint32_t dy = rem / patch;
            const uint32_t dx = rem % patch;
            const size_t y = static_cast<size_t>(py) * patch + dy;
            const size_t x = static_cast<size_t>(px) * patch + dx;
            val = static_cast<_Float16>(chw[c * plane + y * width + x]);
        }
        dst[i] = val;
    }
}

// Spatial 2x2 merge of (ny * nx) x dim f32 into ((ny / 2) * (nx / 2)) x (4 * dim) f16.
__global__ __launch_bounds__(threads) void merge_2x2_f16_kernel(const float *x, uint32_t nx,
                                                                uint32_t ny, uint32_t dim,
                                                                bool channel_first, _Float16 *out16)
{
    const uint32_t mx_n = nx / 2;
    const uint32_t my_n = ny / 2;
    const uint32_t out_cols = 4 * dim;
    const size_t total = static_cast<size_t>(mx_n) * my_n * out_cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t m = idx / out_cols;
    const uint32_t col = static_cast<uint32_t>(idx % out_cols);
    const uint32_t my = static_cast<uint32_t>(m / mx_n);
    const uint32_t mx = static_cast<uint32_t>(m % mx_n);
    uint32_t c = 0;
    uint32_t dy = 0;
    uint32_t dx = 0;
    if (channel_first) {
        c = col / 4;
        dy = (col / 2) & 1U;
        dx = col & 1U;
    } else {
        const uint32_t q = col / dim;
        c = col % dim;
        dy = q / 2;
        dx = q & 1U;
    }
    const size_t src_patch =
        (static_cast<size_t>(my) * 2 + dy) * nx + (static_cast<size_t>(mx) * 2 + dx);
    out16[idx] = static_cast<_Float16>(x[src_patch * dim + c]);
}

// --- Norms (arbitrary width, optional f16 output) --------------------------------------------

// Fast RMSNorm for n <= RF_NORM_MAX_N: row stays in registers, pair_sum for squares.
template <bool weighted>
__global__ __launch_bounds__(threads) void rms_norm_fast_kernel(const float *x, const float *weight,
                                                                uint32_t n, float eps, float *y,
                                                                uint16_t *y16)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    const float *row = x + at;
    float v[norm_per_thread];
    float w[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool in = i < n;
        v[j] = in ? row[i] : 0.0f;
        w[j] = weighted && in ? weight[i] : 1.0f;
    }
    pair_sum sq[1] = {};
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        sq[0] = add_square(sq[0], v[j]);
    }
    group_sum_each(sq);
    const float scale = 1.0f / sqrtf(divide(sq[0], static_cast<float>(n)) + eps);
    float *out = y != nullptr ? y + at : nullptr;
    uint16_t *out16 = y16 != nullptr ? y16 + at : nullptr;
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            const float s = v[j] * scale;
            const float r = weighted ? s * w[j] : s;
            if (out != nullptr) {
                out[i] = r;
            }
            if (out16 != nullptr) {
                out16[i] = half_bits_of(r);
            }
        }
    }
}

// General RMSNorm for rows wider than RF_NORM_MAX_N: two passes over the row, pair_sum.
__global__ __launch_bounds__(threads) void rms_norm_wide_kernel(const float *x, const float *weight,
                                                                uint32_t n, float eps, float *y,
                                                                uint16_t *y16)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    const float *row = x + at;
    pair_sum sq[1] = {};
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        sq[0] = add_square(sq[0], row[i]);
    }
    group_sum_each(sq);
    const float scale = 1.0f / sqrtf(divide(sq[0], static_cast<float>(n)) + eps);
    float *out = y != nullptr ? y + at : nullptr;
    uint16_t *out16 = y16 != nullptr ? y16 + at : nullptr;
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        float r = row[i] * scale;
        if (weight != nullptr) {
            r *= weight[i];
        }
        if (out != nullptr) {
            out[i] = r;
        }
        if (out16 != nullptr) {
            out16[i] = half_bits_of(r);
        }
    }
}

// Fast LayerNorm for n <= RF_NORM_MAX_N: row stays in registers, two-pass pair_sum for mean
// and centered variance.
__global__ __launch_bounds__(threads) void layer_norm_fast_kernel(const float *x,
                                                                  const float *weight,
                                                                  const float *bias, uint32_t n,
                                                                  float eps, float *y,
                                                                  uint16_t *y16)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    const float *row = x + at;
    float v[norm_per_thread];
    pair_sum sum[1] = {};
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool in = i < n;
        v[j] = in ? row[i] : 0.0f;
        sum[0] = add_term(sum[0], v[j]);
    }
    group_sum_each(sum);
    const float mean = divide(sum[0], static_cast<float>(n));
    pair_sum sq[1] = {};
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const float d = i < n ? v[j] - mean : 0.0f;
        v[j] = d;
        sq[0] = add_square(sq[0], d);
    }
    group_sum_each(sq);
    const float scale = 1.0f / sqrtf(divide(sq[0], static_cast<float>(n)) + eps);
    float *out = y != nullptr ? y + at : nullptr;
    uint16_t *out16 = y16 != nullptr ? y16 + at : nullptr;
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            float r = v[j] * scale;
            if (weight != nullptr) {
                r *= weight[i];
            }
            if (bias != nullptr) {
                r += bias[i];
            }
            if (out != nullptr) {
                out[i] = r;
            }
            if (out16 != nullptr) {
                out16[i] = half_bits_of(r);
            }
        }
    }
}

// General LayerNorm for rows wider than RF_NORM_MAX_N.
__global__ __launch_bounds__(threads) void layer_norm_wide_kernel(const float *x,
                                                                  const float *weight,
                                                                  const float *bias, uint32_t n,
                                                                  float eps, float *y,
                                                                  uint16_t *y16)
{
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    const float *row = x + at;
    pair_sum sum[1] = {};
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        sum[0] = add_term(sum[0], row[i]);
    }
    group_sum_each(sum);
    const float mean = divide(sum[0], static_cast<float>(n));
    pair_sum sq[1] = {};
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        sq[0] = add_square(sq[0], row[i] - mean);
    }
    group_sum_each(sq);
    const float scale = 1.0f / sqrtf(divide(sq[0], static_cast<float>(n)) + eps);
    float *out = y != nullptr ? y + at : nullptr;
    uint16_t *out16 = y16 != nullptr ? y16 + at : nullptr;
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        float r = (row[i] - mean) * scale;
        if (weight != nullptr) {
            r *= weight[i];
        }
        if (bias != nullptr) {
            r += bias[i];
        }
        if (out != nullptr) {
            out[i] = r;
        }
        if (out16 != nullptr) {
            out16[i] = half_bits_of(r);
        }
    }
}

// --- Elementwise activations and layer scale -------------------------------------------------

struct gelu_tanh_op {
    __device__ float operator()(float v) const
    {
        return 0.5f * v * (1.0f + tanhf(gelu_sqrt_2_over_pi * (v + gelu_cubic_coeff * v * v * v)));
    }
};

struct gelu_erf_op {
    __device__ float operator()(float v) const
    {
        return 0.5f * v * (1.0f + erff(v * gelu_inv_sqrt2));
    }
};

template <typename Op>
__global__ __launch_bounds__(threads) void unary_act_kernel(const float *x, uint32_t n, float *y,
                                                            _Float16 *y16, Op op)
{
    const uint32_t i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float r = op(x[i]);
    if (y != nullptr) {
        y[i] = r;
    }
    if (y16 != nullptr) {
        y16[i] = static_cast<_Float16>(r);
    }
}

__global__ __launch_bounds__(threads) void swiglu_kernel(const float *gate, const float *up,
                                                         uint32_t n, float *y, _Float16 *y16)
{
    const uint32_t i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float g = gate[i];
    const float r = (g / (1.0f + expf(-g))) * up[i];
    if (y != nullptr) {
        y[i] = r;
    }
    if (y16 != nullptr) {
        y16[i] = static_cast<_Float16>(r);
    }
}

__global__ __launch_bounds__(threads) void layer_scale_add_kernel(const float *resid,
                                                                  const float *x,
                                                                  const float *scale, uint32_t rows,
                                                                  uint32_t cols, float *out)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * cols;
    if (idx >= total) {
        return;
    }
    const uint32_t c = static_cast<uint32_t>(idx % cols);
    const float base = resid != nullptr ? resid[idx] : 0.0f;
    out[idx] = base + x[idx] * scale[c];
}

// --- 2D RoPE ---------------------------------------------------------------------------------

// One thread per adjacent pair across all (token, head) rows: dim / 2 pairs per head (the first
// dim / 4 rotated by pos_a, the second dim / 4 by pos_b with optional odd frequency shift).
__global__ __launch_bounds__(threads) void rope_2d_kernel(const float *x, const int32_t *pos_a,
                                                          const int32_t *pos_b, uint32_t tokens,
                                                          uint32_t heads, uint32_t dim,
                                                          float theta_scale, float freq_scale_odd,
                                                          float *y, _Float16 *y16)
{
    const size_t pair_idx = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    const uint32_t half_dim = dim / 2;
    const size_t total_pairs = static_cast<size_t>(tokens) * heads * half_dim;
    if (pair_idx >= total_pairs) {
        return;
    }
    const uint32_t pair_in_head = static_cast<uint32_t>(pair_idx % half_dim);
    const size_t row = pair_idx / half_dim;
    const size_t token = row / heads;
    const uint32_t quarter = half_dim / 2;
    const bool second = pair_in_head >= quarter;
    const uint32_t p = second ? pair_in_head - quarter : pair_in_head;
    const float pos = static_cast<float>(second ? pos_b[token] : pos_a[token]);
    const float inv_freq =
        powf(theta_scale, static_cast<float>(p)) * (second ? freq_scale_odd : 1.0f);
    const float angle = pos * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);
    const size_t base = row * dim + static_cast<size_t>(2) * pair_in_head;
    const float x0 = x[base];
    const float x1 = x[base + 1];
    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;
    if (y != nullptr) {
        y[base] = r0;
        y[base + 1] = r1;
    }
    if (y16 != nullptr) {
        y16[base] = static_cast<_Float16>(r0);
        y16[base + 1] = static_cast<_Float16>(r1);
    }
}

// Fused QKV unpack + 2D NeoX vision M-RoPE + dim->dim_pad f16 output (one thread per head dim_pad).
__global__ __launch_bounds__(threads) void qkv_rope_pad_f16_kernel(rf_vision_qkv_rope_pad_args a,
                                                                   float theta_scale)
{
    const size_t total = static_cast<size_t>(a.tokens) * a.heads * a.dim_pad;
    const size_t idx = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t d = static_cast<uint32_t>(idx % a.dim_pad);
    const size_t row = idx / a.dim_pad;
    const uint32_t token = static_cast<uint32_t>(row / a.heads);
    const uint32_t head = static_cast<uint32_t>(row % a.heads);
    auto *q16 = reinterpret_cast<_Float16 *>(a.q16);
    auto *k16 = reinterpret_cast<_Float16 *>(a.k16);
    auto *v16 = reinterpret_cast<_Float16 *>(a.v16);
    if (d >= a.dim) {
        q16[idx] = 0.0f16;
        k16[idx] = 0.0f16;
        v16[idx] = 0.0f16;
        return;
    }
    const size_t embd = static_cast<size_t>(a.heads) * a.dim;
    const float *base =
        a.qkv + static_cast<size_t>(token) * 3 * embd + static_cast<size_t>(head) * a.dim;
    v16[idx] = static_cast<_Float16>(base[2 * embd + d]);

    const uint32_t half = a.dim / 2;
    const uint32_t quarter = half / 2;
    const bool upper = d >= half;
    const uint32_t ic = upper ? d - half : d;
    const bool use_x = ic >= quarter;
    const uint32_t p = use_x ? ic - quarter : ic;
    float angle = static_cast<float>(use_x ? a.pos_x[token] : a.pos_y[token]);
    for (uint32_t step = 0; step < p; step++) {
        angle *= theta_scale;
    }
    const float c = cosf(angle);
    const float s = sinf(angle);

    const float q0 = base[ic];
    const float q1 = base[ic + half];
    q16[idx] = static_cast<_Float16>(upper ? q0 * s + q1 * c : q0 * c - q1 * s);

    const float k0 = base[embd + ic];
    const float k1 = base[embd + ic + half];
    k16[idx] = static_cast<_Float16>(upper ? k0 * s + k1 * c : k0 * c - k1 * s);
}

__global__ __launch_bounds__(threads) void unpad_f16_kernel(const uint16_t *src, uint32_t rows,
                                                            uint32_t dim_pad, uint32_t dim,
                                                            uint16_t *dst)
{
    const size_t total = static_cast<size_t>(rows) * dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t r = idx / dim;
    const uint32_t c = static_cast<uint32_t>(idx % dim);
    dst[idx] = src[r * dim_pad + c];
}

} // namespace

extern "C" hipError_t rf_vision_im2col_f16(const float *chw, uint32_t width, uint32_t height,
                                           uint32_t patch, uint32_t k_padded, uint16_t *out16,
                                           hipStream_t stream)
{
    if (chw == nullptr || out16 == nullptr || patch == 0 || width == 0 || height == 0 ||
        width % patch != 0 || height % patch != 0 || k_padded % 4 != 0 || !aligned8(out16)) {
        return hipErrorInvalidValue;
    }
    const size_t k_real = static_cast<size_t>(3) * patch * patch;
    if (k_padded < k_real) {
        return hipErrorInvalidValue;
    }
    const size_t n_patches = static_cast<size_t>(width / patch) * (height / patch);
    if (n_patches > grid_max) {
        return hipErrorInvalidValue;
    }
    im2col_f16_kernel<false><<<static_cast<uint32_t>(n_patches), threads, 0, stream>>>(
        chw, width, height, patch, k_padded, reinterpret_cast<_Float16 *>(out16));
    return hipGetLastError();
}

extern "C" hipError_t rf_vision_im2col_2x2_f16(const float *chw, uint32_t width, uint32_t height,
                                               uint32_t patch, uint32_t k_padded, uint16_t *out16,
                                               hipStream_t stream)
{
    if (chw == nullptr || out16 == nullptr || patch == 0 || width == 0 || height == 0 ||
        width % (2 * patch) != 0 || height % (2 * patch) != 0 || k_padded % 4 != 0 ||
        !aligned8(out16)) {
        return hipErrorInvalidValue;
    }
    const size_t k_real = static_cast<size_t>(3) * patch * patch;
    if (k_padded < k_real) {
        return hipErrorInvalidValue;
    }
    const size_t n_patches = static_cast<size_t>(width / patch) * (height / patch);
    if (n_patches > grid_max) {
        return hipErrorInvalidValue;
    }
    im2col_f16_kernel<true><<<static_cast<uint32_t>(n_patches), threads, 0, stream>>>(
        chw, width, height, patch, k_padded, reinterpret_cast<_Float16 *>(out16));
    return hipGetLastError();
}

extern "C" hipError_t rf_vision_merge_2x2_f16(const float *x, uint32_t nx, uint32_t ny,
                                              uint32_t dim, bool channel_first, uint16_t *out16,
                                              hipStream_t stream)
{
    if (x == nullptr || out16 == nullptr || nx == 0 || ny == 0 || nx % 2 != 0 || ny % 2 != 0 ||
        dim == 0) {
        return hipErrorInvalidValue;
    }
    const size_t total = static_cast<size_t>(nx / 2) * (ny / 2) * 4 * dim;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > UINT32_MAX) {
        return hipErrorInvalidValue;
    }
    merge_2x2_f16_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(
        x, nx, ny, dim, channel_first, reinterpret_cast<_Float16 *>(out16));
    return hipGetLastError();
}

extern "C" hipError_t rf_vision_rms_norm(const float *x, const float *weight, uint32_t rows,
                                         uint32_t n, float eps, float *y, uint16_t *y16,
                                         hipStream_t stream)
{
    if (x == nullptr || (y == nullptr && y16 == nullptr) || n == 0 || !(eps >= 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    if (n <= RF_NORM_MAX_N) {
        if (weight != nullptr) {
            rms_norm_fast_kernel<true><<<rows, threads, 0, stream>>>(x, weight, n, eps, y, y16);
        } else {
            rms_norm_fast_kernel<false><<<rows, threads, 0, stream>>>(x, nullptr, n, eps, y, y16);
        }
    } else {
        rms_norm_wide_kernel<<<rows, threads, 0, stream>>>(x, weight, n, eps, y, y16);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_layer_norm(const float *x, const float *weight, const float *bias,
                                    uint32_t rows, uint32_t n, float eps, float *y, uint16_t *y16,
                                    hipStream_t stream)
{
    if (x == nullptr || (y == nullptr && y16 == nullptr) || n == 0 || !(eps >= 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    if (n <= RF_NORM_MAX_N) {
        layer_norm_fast_kernel<<<rows, threads, 0, stream>>>(x, weight, bias, n, eps, y, y16);
    } else {
        layer_norm_wide_kernel<<<rows, threads, 0, stream>>>(x, weight, bias, n, eps, y, y16);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_gelu_tanh(const float *x, uint32_t n, float *y, uint16_t *y16,
                                   hipStream_t stream)
{
    if (x == nullptr || (y == nullptr && y16 == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    unary_act_kernel<<<groups_for(n), threads, 0, stream>>>(
        x, n, y, reinterpret_cast<_Float16 *>(y16), gelu_tanh_op{});
    return hipGetLastError();
}

extern "C" hipError_t rf_gelu_erf(const float *x, uint32_t n, float *y, uint16_t *y16,
                                  hipStream_t stream)
{
    if (x == nullptr || (y == nullptr && y16 == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    unary_act_kernel<<<groups_for(n), threads, 0, stream>>>(
        x, n, y, reinterpret_cast<_Float16 *>(y16), gelu_erf_op{});
    return hipGetLastError();
}

extern "C" hipError_t rf_swiglu(const float *gate, const float *up, uint32_t n, float *y,
                                uint16_t *y16, hipStream_t stream)
{
    if (gate == nullptr || up == nullptr || (y == nullptr && y16 == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    swiglu_kernel<<<groups_for(n), threads, 0, stream>>>(gate, up, n, y,
                                                         reinterpret_cast<_Float16 *>(y16));
    return hipGetLastError();
}

extern "C" hipError_t rf_layer_scale_add(const float *resid, const float *x, const float *scale,
                                         uint32_t rows, uint32_t cols, float *out,
                                         hipStream_t stream)
{
    if (x == nullptr || scale == nullptr || out == nullptr || cols == 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > UINT32_MAX) {
        return hipErrorInvalidValue;
    }
    layer_scale_add_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(resid, x, scale,
                                                                                  rows, cols, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_rope_2d(const float *x, const int32_t *pos_a, const int32_t *pos_b,
                                 uint32_t tokens, uint32_t heads, uint32_t dim, float theta,
                                 bool interleaved, float *y, uint16_t *y16, hipStream_t stream)
{
    if (x == nullptr || pos_a == nullptr || pos_b == nullptr || (y == nullptr && y16 == nullptr) ||
        heads == 0 || dim == 0 || dim % 4 != 0 || !(theta > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    const size_t total_pairs = static_cast<size_t>(tokens) * heads * (dim / 2);
    const size_t blocks = (total_pairs + threads - 1) / threads;
    if (blocks > UINT32_MAX) {
        return hipErrorInvalidValue;
    }
    const float theta_scale = powf(theta, -4.0f / static_cast<float>(dim));
    const float freq_scale_odd = interleaved ? powf(theta, -2.0f / static_cast<float>(dim)) : 1.0f;
    rope_2d_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(
        x, pos_a, pos_b, tokens, heads, dim, theta_scale, freq_scale_odd, y,
        reinterpret_cast<_Float16 *>(y16));
    return hipGetLastError();
}

extern "C" hipError_t rf_vision_qkv_rope_pad_f16(const rf_vision_qkv_rope_pad_args *args,
                                                 hipStream_t stream)
{
    if (args == nullptr || args->qkv == nullptr || args->pos_y == nullptr ||
        args->pos_x == nullptr || args->q16 == nullptr || args->k16 == nullptr ||
        args->v16 == nullptr || args->heads == 0 || args->dim == 0 || args->dim % 4 != 0 ||
        args->dim_pad < args->dim || !(args->theta > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0) {
        return hipSuccess;
    }
    const size_t total = static_cast<size_t>(args->tokens) * args->heads * args->dim_pad;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > UINT32_MAX) {
        return hipErrorInvalidValue;
    }
    const float theta_scale = powf(args->theta, -4.0f / static_cast<float>(args->dim));
    qkv_rope_pad_f16_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(*args,
                                                                                   theta_scale);
    return hipGetLastError();
}

extern "C" hipError_t rf_vision_unpad_f16(const uint16_t *src, uint32_t rows, uint32_t dim_pad,
                                          uint32_t dim, uint16_t *dst, hipStream_t stream)
{
    if (src == nullptr || dst == nullptr || dim == 0 || dim_pad < dim) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    const size_t total = static_cast<size_t>(rows) * dim;
    const size_t blocks = (total + threads - 1) / threads;
    if (blocks > UINT32_MAX) {
        return hipErrorInvalidValue;
    }
    unpad_f16_kernel<<<static_cast<uint32_t>(blocks), threads, 0, stream>>>(src, rows, dim_pad, dim,
                                                                            dst);
    return hipGetLastError();
}

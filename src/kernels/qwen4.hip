// The Qwen4 kernels (rf_qwen4_ops.h): the BF16 and Q6_K expert products, the norms, the
// hyper-connection mixer, the DeltaNet's convolution, gates and delta rule, rope, dense
// attention, the router and the PLE. Written for correctness and llama.cpp's rounding order
// first; speed comes later (notes/2026-12-05-qwen4.md, milestone 7).

#include "ops_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

static_assert(norm_per_thread * threads == RF_QWEN4_NORM_MAX_N);

__device__ float silu(float x)
{
    return x / (1.0f + expf(-x));
}

__device__ float bf16_to_float(uint16_t b)
{
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

// ggml_compute_fp32_to_bf16, back to f32.
__device__ float round_bf16(float x)
{
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        u = (u >> 16 | 64U) << 16;
    } else {
        u = (u + (0x7FFFU + ((u >> 16) & 1U))) >> 16 << 16;
    }
    return __builtin_bit_cast(float, u);
}

__device__ float half_at(const uint8_t *p)
{
    return half_bits_to_float(
        static_cast<uint16_t>(static_cast<unsigned>(p[0]) | static_cast<unsigned>(p[1]) << 8U));
}

// --- Norm ------------------------------------------------------------------------------------

__global__ __launch_bounds__(threads) void norm_kernel(const float *x, size_t x_stride,
                                                       const float *weight, size_t w_stride,
                                                       uint32_t n, float eps, float post, float *y,
                                                       size_t y_stride)
{
    const float *row = x + blockIdx.x * x_stride;
    const float *w = weight != nullptr ? weight + blockIdx.x * w_stride : nullptr;
    float *out = y + blockIdx.x * y_stride;
    float v[norm_per_thread];
    pair_sum squares[1] = {};
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        v[j] = i < n ? row[i] : 0.0f;
        squares[0] = add_square(squares[0], v[j]);
    }
    group_sum_each(squares); // every thread has read its values: out may be row
    const float scale = 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            float r = v[j] * scale;
            if (w != nullptr) {
                r = r * w[i];
            }
            if (post != 1.0f) {
                r = r * post;
            }
            out[i] = r;
        }
    }
}

// --- Products --------------------------------------------------------------------------------

// One wave per row, 8 weights a lane at a time.
__global__ __launch_bounds__(threads) void matvec_bf16_kernel(const uint16_t *weights,
                                                              uint32_t rows, uint32_t k,
                                                              const float *x, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const auto *w = reinterpret_cast<const uint4 *>(weights + static_cast<size_t>(row) * k);
    float acc = 0.0f;
    for (unsigned i = lane; i < k / 8; i += wave) {
        const uint4 p = w[i];
        const float *in = x + static_cast<size_t>(i) * 8;
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (size_t j = 0; j < 4; j++) {
            acc += bf16_to_float(static_cast<uint16_t>(words[j] & 0xFFFFU)) * in[2 * j];
            acc += bf16_to_float(static_cast<uint16_t>(words[j] >> 16)) * in[2 * j + 1];
        }
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// One wave per (row, selected expert): lane l takes weights l, l + 32, l + 64, l + 96 of each
// half block, as dequantize_row_q6_K lays them out.
__global__ __launch_bounds__(threads) void moe_matvec_q6_k_kernel(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k, const int32_t *ids,
    const float *x, size_t x_stride, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned s = blockIdx.y;
    if (row >= rows) {
        return;
    }
    const unsigned blocks = k / 256;
    const uint8_t *r = weights + static_cast<size_t>(ids[s]) * expert_stride +
                       static_cast<size_t>(row) * blocks * 210;
    const float *in = x + s * x_stride;
    float acc = 0.0f;
    for (size_t b = 0; b < blocks; b++) {
        const uint8_t *block = r + b * 210;
        const float d = half_at(block + 208);
        for (size_t half = 0; half < 2; half++) {
            const uint8_t *low = block + 64 * half;
            const uint8_t *high = block + 128 + 32 * half;
            const auto *sc = reinterpret_cast<const int8_t *>(block + 192 + 8 * half);
            const unsigned is = lane / 16;
            const unsigned a = low[lane];
            const unsigned c = low[lane + 32];
            const unsigned h = high[lane];
            const int w0 = static_cast<int>((a & 0xFU) | (h & 3U) << 4U) - 32;
            const int w1 = static_cast<int>((c & 0xFU) | (h >> 2U & 3U) << 4U) - 32;
            const int w2 = static_cast<int>((a >> 4U) | (h >> 4U & 3U) << 4U) - 32;
            const int w3 = static_cast<int>((c >> 4U) | (h >> 6U & 3U) << 4U) - 32;
            const float *xin = in + b * 256 + 128 * half + lane;
            acc += d * static_cast<float>(sc[is + 0]) * static_cast<float>(w0) * xin[0];
            acc += d * static_cast<float>(sc[is + 2]) * static_cast<float>(w1) * xin[32];
            acc += d * static_cast<float>(sc[is + 4]) * static_cast<float>(w2) * xin[64];
            acc += d * static_cast<float>(sc[is + 6]) * static_cast<float>(w3) * xin[96];
        }
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[static_cast<size_t>(s) * rows + row] = acc;
    }
}

__global__ void round_bf16_kernel(const float *x, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = round_bf16(x[i]);
    }
}

// --- Hyper-connections -----------------------------------------------------------------------

__global__ void hc_low_kernel(const float *down, uint32_t rank, uint32_t n_inject, float inv_hc,
                              float *lo, float *inject)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rank) {
        lo[i] = silu(down[i] * inv_hc);
    } else if (i < rank + n_inject) {
        inject[i - rank] = down[i] * inv_hc;
    }
}

__global__ void hc_pre_kernel(const float *xn, const float *gate, uint32_t n, uint32_t hc,
                              float scale, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float sum = 0.0f;
    for (unsigned s = 0; s < hc; s++) {
        sum += xn[s * n + i] * sigmoid(gate[s * n + i]);
    }
    out[i] = scale * sum;
}

__global__ void hc_post_kernel(const float *block, const float *inject, uint32_t n, uint32_t hc,
                               float *res)
{
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n * hc) {
        return;
    }
    const float w = sigmoid(inject[at / n]) * 2.0f;
    res[at] = block[at % n] * w + res[at];
}

// --- Gated DeltaNet --------------------------------------------------------------------------

__global__ void ssm_conv_kernel(const float *x, const float *weight, float *history,
                                uint32_t channels, float *out)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    float *h = history + static_cast<size_t>(c) * 3;
    const float *w = weight + static_cast<size_t>(c) * 4;
    const float window[4] = {h[0], h[1], h[2], x[c]};
    float sum = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        sum += window[j] * w[j];
    }
    out[c] = silu(sum);
    h[0] = window[1];
    h[1] = window[2];
    h[2] = window[3];
}

__device__ float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

__global__ void ssm_gates_kernel(const float *ba, const float *dt, const float *a, uint32_t heads,
                                 float *beta, float *g)
{
    const unsigned h = threadIdx.x;
    if (h < heads) {
        beta[h] = sigmoid(ba[h]);
        g[h] = softplus(ba[heads + h] + dt[h]) * a[h];
    }
}

constexpr unsigned delta_dim = 128;

// One workgroup per value head, thread j owns column j of the state (S[i][j] for every i):
// coalesced along j.
__global__ __launch_bounds__(delta_dim) void delta_kernel(const float *q, const float *k,
                                                          const float *v, const float *g,
                                                          const float *beta, uint32_t k_heads,
                                                          float *state, float *out)
{
    __shared__ float ks[delta_dim];
    __shared__ float qs[delta_dim];
    const unsigned h = blockIdx.x;
    const unsigned j = threadIdx.x;
    const unsigned kh = h % k_heads;
    ks[j] = k[kh * delta_dim + j];
    qs[j] = q[kh * delta_dim + j];
    __syncthreads();
    float *s = state + static_cast<size_t>(h) * delta_dim * delta_dim + j;
    const float decay = expf(g[h]);
    float sk = 0.0f;
    for (size_t i = 0; i < delta_dim; i++) {
        const float e = s[i * delta_dim] * decay;
        s[i * delta_dim] = e;
        sk += e * ks[i];
    }
    const float d = (v[h * delta_dim + j] - sk) * beta[h];
    float o = 0.0f;
    for (size_t i = 0; i < delta_dim; i++) {
        const float e = fmaf(ks[i], d, s[i * delta_dim]);
        s[i * delta_dim] = e;
        o += e * qs[i];
    }
    out[h * delta_dim + j] = o * (1.0f / sqrtf(static_cast<float>(delta_dim)));
}

// --- Attention -------------------------------------------------------------------------------

__global__ void mul_sigmoid_kernel(const float *a, const float *gate, size_t gate_stride,
                                   uint32_t rows, uint32_t n, float *out)
{
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= rows * n) {
        return;
    }
    const unsigned r = at / n;
    const unsigned i = at % n;
    out[at] = a[at] * sigmoid(gate[r * gate_stride + i]);
}

__global__ void rope_kernel(float *x, uint32_t head_dim, uint32_t dims, uint32_t pos,
                            float theta_scale)
{
    const unsigned i = threadIdx.x;
    const unsigned half = dims / 2;
    if (i >= half) {
        return;
    }
    float theta = static_cast<float>(pos);
    for (unsigned t = 0; t < i; t++) {
        theta *= theta_scale;
    }
    const float c = cosf(theta);
    const float s = sinf(theta);
    float *row = x + static_cast<size_t>(blockIdx.x) * head_dim;
    const float x0 = row[i];
    const float x1 = row[i + half];
    row[i] = x0 * c - x1 * s;
    row[i + half] = x0 * s + x1 * c;
}

__device__ float group_max(float v)
{
    __shared__ float partial[waves_per_group];
    v = wave_max(v);
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;
    }
    __syncthreads();
    float m = partial[0];
    for (unsigned i = 1; i < waves_per_group; i++) {
        m = fmaxf(m, partial[i]);
    }
    __syncthreads();
    return m;
}

__global__ __launch_bounds__(threads) void attention_kernel(const float *q, const uint16_t *k_cache,
                                                            const uint16_t *v_cache, uint32_t heads,
                                                            uint32_t kv_heads, uint32_t head_dim,
                                                            uint32_t n_kv, float scale,
                                                            float *scores, float *out)
{
    __shared__ float qs[threads];
    const unsigned h = blockIdx.x;
    const unsigned kvh = h / (heads / kv_heads);
    const size_t width = static_cast<size_t>(kv_heads) * head_dim;
    const size_t head_at = static_cast<size_t>(kvh) * head_dim;
    if (threadIdx.x < head_dim) {
        qs[threadIdx.x] = q[h * head_dim + threadIdx.x];
    }
    __syncthreads();
    float *sc = scores + static_cast<size_t>(h) * n_kv;
    float m = -INFINITY;
    for (unsigned p = threadIdx.x; p < n_kv; p += threads) {
        const uint16_t *kp = k_cache + p * width + head_at;
        float dot = 0.0f;
        for (unsigned d = 0; d < head_dim; d++) {
            dot += qs[d] * half_bits_to_float(kp[d]);
        }
        sc[p] = dot * scale;
        m = fmaxf(m, sc[p]);
    }
    m = group_max(m);
    float sum = 0.0f;
    for (unsigned p = threadIdx.x; p < n_kv; p += threads) {
        sc[p] = expf(sc[p] - m);
        sum += sc[p];
    }
    sum = group_sum(sum); // its barriers also make every score visible
    if (threadIdx.x < head_dim) {
        float o = 0.0f;
        for (unsigned p = 0; p < n_kv; p++) {
            o += sc[p] * half_bits_to_float(v_cache[p * width + head_at + threadIdx.x]);
        }
        out[h * head_dim + threadIdx.x] = o / sum;
    }
}

// --- MoE -------------------------------------------------------------------------------------

__global__ __launch_bounds__(threads) void route_kernel(const float *logits, uint32_t n_expert,
                                                        uint32_t n_used, float *probs, int32_t *ids,
                                                        float *weights)
{
    __shared__ float p[threads];
    const unsigned e = threadIdx.x;
    const float x = e < n_expert ? logits[e] : -INFINITY;
    const float m = group_max(x);
    const float ex = e < n_expert ? expf(x - m) : 0.0f;
    const double sum = group_sum(static_cast<double>(ex));
    const float inv = static_cast<float>(1.0 / sum);
    if (e < n_expert) {
        p[e] = ex * inv;
        probs[e] = p[e];
    }
    __syncthreads();
    if (e != 0) {
        return;
    }
    double total = 0.0;
    float picked[RF_QWEN4_ROUTE_MAX_USED];
    for (unsigned u = 0; u < n_used; u++) {
        unsigned best = 0;
        for (unsigned i = 1; i < n_expert; i++) {
            if (p[i] > p[best]) {
                best = i;
            }
        }
        ids[u] = static_cast<int32_t>(best);
        picked[u] = p[best];
        total += static_cast<double>(p[best]);
        p[best] = -INFINITY;
    }
    const float clamped = fmaxf(static_cast<float>(total), 6.103515625e-5f);
    for (unsigned u = 0; u < n_used; u++) {
        weights[u] = picked[u] / clamped;
    }
}

__global__ void swiglu_kernel(const float *gate, const float *up, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = silu(gate[i]) * up[i];
    }
}

__global__ void ffn_out_kernel(const float *moe, const float *shared, const float *shared_gate,
                               uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = moe[i] + shared[i] * sigmoid(shared_gate[0]);
    }
}

// --- PLE -------------------------------------------------------------------------------------

// One workgroup per stream.
__global__ __launch_bounds__(threads) void ple_gate_kernel(const float *key, const float *query,
                                                           const float *value, uint32_t n,
                                                           float *gate, float *gated)
{
    const unsigned s = blockIdx.x;
    const float *kk = key + static_cast<size_t>(s) * n;
    const float *qq = query + static_cast<size_t>(s) * n;
    double partial = 0.0;
    for (unsigned i = threadIdx.x; i < n; i += threads) {
        const float prod = kk[i] * qq[i];
        partial += static_cast<double>(prod);
    }
    const double dot = group_sum(partial);
    const float score = static_cast<float>(dot) * (1.0f / sqrtf(static_cast<float>(n)));
    float sign = 0.0f; // ggml_sgn
    if (score > 0.0f) {
        sign = 1.0f;
    } else if (score < 0.0f) {
        sign = -1.0f;
    }
    const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
    const float gs = sigmoid(sign * mag);
    if (threadIdx.x == 0) {
        gate[s] = gs;
    }
    for (unsigned i = threadIdx.x; i < n; i += threads) {
        gated[static_cast<size_t>(s) * n + i] = value[i] * gs;
    }
}

__global__ void ple_conv_kernel(const float *x, const uint16_t *weight, float *history,
                                const float *gated, uint32_t channels, bool round_inputs,
                                float *conv, float *res)
{
    constexpr unsigned taps = RF_QWEN4_PLE_TAPS;
    constexpr unsigned hist = RF_QWEN4_PLE_HIST;
    constexpr unsigned dilation = hist / (taps - 1);
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    float *h = history + static_cast<size_t>(c) * hist;
    float window[hist + 1];
    for (unsigned j = 0; j < hist; j++) {
        window[j] = h[j];
    }
    window[hist] = x[c];
    double sum = 0.0;
    for (unsigned t = 0; t < taps; t++) {
        const unsigned at = t * dilation;
        const float in = round_inputs ? round_bf16(window[at]) : window[at];
        sum += static_cast<double>(bf16_to_float(weight[c * taps + t]) * in);
    }
    const float out = silu(static_cast<float>(sum));
    conv[c] = out;
    res[c] = res[c] + (gated[c] + out);
    for (unsigned j = 0; j < hist; j++) {
        h[j] = window[j + 1];
    }
}

unsigned groups_of(size_t n, unsigned size)
{
    return static_cast<unsigned>((n + size - 1) / size);
}

} // namespace

extern "C" hipError_t rf_qwen4_norm(const float *x, size_t x_stride, const float *weight,
                                    size_t w_stride, uint32_t rows, uint32_t n, float eps,
                                    float post, float *y, size_t y_stride, hipStream_t stream)
{
    if (n > RF_QWEN4_NORM_MAX_N) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    norm_kernel<<<rows, threads, 0, stream>>>(x, x_stride, weight, w_stride, n, eps, post, y,
                                              y_stride);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_matvec_bf16(const uint16_t *weights, uint32_t rows, uint32_t k,
                                           const float *x, float *y, hipStream_t stream)
{
    if (k % 8 != 0 || !aligned16(weights)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_bf16_kernel<<<groups_of(rows, waves_per_group), threads, 0, stream>>>(weights, rows, k,
                                                                                 x, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_moe_matvec_q6_k(const uint8_t *weights, size_t expert_stride,
                                               uint32_t rows, uint32_t k, const int32_t *ids,
                                               uint32_t n_ids, const float *x, size_t x_stride,
                                               float *y, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const dim3 grid(groups_of(rows, waves_per_group), n_ids);
    moe_matvec_q6_k_kernel<<<grid, threads, 0, stream>>>(weights, expert_stride, rows, k, ids, x,
                                                         x_stride, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_round_bf16(const float *x, uint32_t n, float *out,
                                          hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    round_bf16_kernel<<<groups_of(n, threads), threads, 0, stream>>>(x, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_low(const float *down, uint32_t rank, uint32_t n_inject,
                                      uint32_t hc, float *lo, float *inject, hipStream_t stream)
{
    if (hc == 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t n = rank + n_inject;
    if (n == 0) {
        return hipSuccess;
    }
    hc_low_kernel<<<groups_of(n, threads), threads, 0, stream>>>(
        down, rank, n_inject, 1.0f / static_cast<float>(hc), lo, inject);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_pre(const float *xn, const float *gate, uint32_t n, uint32_t hc,
                                      float *out, hipStream_t stream)
{
    if (hc == 0) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    hc_pre_kernel<<<groups_of(n, threads), threads, 0, stream>>>(
        xn, gate, n, hc, 1.0f / static_cast<float>(hc), out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_hc_post(const float *block, const float *inject, uint32_t n,
                                       uint32_t hc, float *res, hipStream_t stream)
{
    if (n == 0 || hc == 0) {
        return hipSuccess;
    }
    hc_post_kernel<<<groups_of(static_cast<size_t>(n) * hc, threads), threads, 0, stream>>>(
        block, inject, n, hc, res);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ssm_conv(const float *x, const float *weight, float *history,
                                        uint32_t channels, float *out, hipStream_t stream)
{
    if (channels == 0) {
        return hipSuccess;
    }
    ssm_conv_kernel<<<groups_of(channels, threads), threads, 0, stream>>>(x, weight, history,
                                                                          channels, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ssm_gates(const float *ba, const float *dt, const float *a,
                                         uint32_t heads, float *beta, float *g, hipStream_t stream)
{
    if (heads > threads) {
        return hipErrorInvalidValue;
    }
    if (heads == 0) {
        return hipSuccess;
    }
    ssm_gates_kernel<<<1, threads, 0, stream>>>(ba, dt, a, heads, beta, g);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_delta(const float *q, const float *k, const float *v, const float *g,
                                     const float *beta, uint32_t k_heads, uint32_t v_heads,
                                     float *state, float *out, hipStream_t stream)
{
    if (k_heads == 0) {
        return hipErrorInvalidValue;
    }
    if (v_heads == 0) {
        return hipSuccess;
    }
    delta_kernel<<<v_heads, delta_dim, 0, stream>>>(q, k, v, g, beta, k_heads, state, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_mul_sigmoid(const float *a, const float *gate, size_t gate_stride,
                                           uint32_t rows, uint32_t n, float *out,
                                           hipStream_t stream)
{
    const size_t total = static_cast<size_t>(rows) * n;
    if (total == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<groups_of(total, threads), threads, 0, stream>>>(a, gate, gate_stride,
                                                                          rows, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_rope(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                                    uint32_t pos, float base, hipStream_t stream)
{
    if (dims % 2 != 0 || dims > head_dim || dims > 2 * threads) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dims == 0) {
        return hipSuccess;
    }
    // on the host, as ggml computes it (powf, then the cache by repeated products)
    const float theta_scale = powf(base, -2.0f / static_cast<float>(dims));
    rope_kernel<<<heads, threads, 0, stream>>>(x, head_dim, dims, pos, theta_scale);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_attention(const float *q, const uint16_t *k_cache,
                                         const uint16_t *v_cache, uint32_t heads, uint32_t kv_heads,
                                         uint32_t head_dim, uint32_t n_kv, float scale,
                                         float *scores, float *out, hipStream_t stream)
{
    if (head_dim > threads || kv_heads == 0 || heads % kv_heads != 0 || n_kv == 0) {
        return hipErrorInvalidValue;
    }
    if (heads == 0) {
        return hipSuccess;
    }
    attention_kernel<<<heads, threads, 0, stream>>>(q, k_cache, v_cache, heads, kv_heads, head_dim,
                                                    n_kv, scale, scores, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_route(const float *logits, uint32_t n_expert, uint32_t n_used,
                                     float *probs, int32_t *ids, float *weights, hipStream_t stream)
{
    if (n_expert == 0 || n_expert > threads || n_used == 0 || n_used > n_expert ||
        n_used > RF_QWEN4_ROUTE_MAX_USED) {
        return hipErrorInvalidValue;
    }
    route_kernel<<<1, threads, 0, stream>>>(logits, n_expert, n_used, probs, ids, weights);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_swiglu(const float *gate, const float *up, uint32_t n, float *out,
                                      hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    swiglu_kernel<<<groups_of(n, threads), threads, 0, stream>>>(gate, up, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ffn_out(const float *moe, const float *shared,
                                       const float *shared_gate, uint32_t n, float *out,
                                       hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    ffn_out_kernel<<<groups_of(n, threads), threads, 0, stream>>>(moe, shared, shared_gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ple_gate(const float *key, const float *query, const float *value,
                                        uint32_t n, uint32_t hc, float *gate, float *gated,
                                        hipStream_t stream)
{
    if (n == 0 || hc == 0) {
        return hipSuccess;
    }
    ple_gate_kernel<<<hc, threads, 0, stream>>>(key, query, value, n, gate, gated);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ple_conv(const float *x, const uint16_t *weight, float *history,
                                        const float *gated, uint32_t channels, bool round_inputs,
                                        float *conv, float *res, hipStream_t stream)
{
    if (channels == 0) {
        return hipSuccess;
    }
    ple_conv_kernel<<<groups_of(channels, threads), threads, 0, stream>>>(
        x, weight, history, gated, channels, round_inputs, conv, res);
    return hipGetLastError();
}

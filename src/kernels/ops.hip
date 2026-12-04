// The small kernels of a layer visit (rf_ops.h). Written for correctness and for llama.cpp's
// rounding order first; most move little data. The Q6_K and F32 matvecs read real weights
// (the output projection, the router, the loop controllers) and will want tuning later.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned wave = 32;
constexpr unsigned threads = 256;
constexpr unsigned waves_per_group = threads / wave;

__device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

__device__ double wave_sum(double v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

__device__ float wave_max(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave)));
    }
    return v;
}

// Sum over a workgroup of `threads` threads; every thread gets the result.
template <typename T> __device__ T group_sum(T v)
{
    __shared__ T partial[waves_per_group];
    v = wave_sum(v);
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;
    }
    __syncthreads();
    T total = 0;
    for (unsigned i = 0; i < waves_per_group; i++) {
        total += partial[i];
    }
    __syncthreads();
    return total;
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

__device__ float sigmoid(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

__device__ float half_bits_to_float(uint16_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

__device__ uint16_t float_to_half_bits(float x)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
}

unsigned groups_for(size_t n, unsigned per_group)
{
    return static_cast<unsigned>((n + per_group - 1) / per_group);
}

bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// --- RMS norm --------------------------------------------------------------------------------

// The 1 / sqrt(mean(x^2) + eps) of one row, as ggml_rms_norm computes it: float squares summed
// in double, the mean rounded to float.
__device__ float rms_scale(const float *x, uint32_t n, float eps)
{
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        sum += static_cast<double>(x[i] * x[i]);
    }
    sum = group_sum(sum);
    const auto mean = static_cast<float>(sum / static_cast<double>(n));
    return 1.0f / sqrtf(mean + eps);
}

__global__ __launch_bounds__(threads) void rms_norm_kernel(const float *x, const float *weight,
                                                           uint32_t n, float eps, float *y)
{
    const float *row = x + static_cast<size_t>(blockIdx.x) * n;
    float *out = y + static_cast<size_t>(blockIdx.x) * n;
    const float scale = rms_scale(row, n, eps);
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        const float v = row[i] * scale;
        out[i] = weight != nullptr ? v * weight[i] : v;
    }
}

// --- Dense matvecs ---------------------------------------------------------------------------

// One wave per row.
__global__ __launch_bounds__(threads) void matvec_f32_kernel(const float *weights, uint32_t rows,
                                                             uint32_t k, const float *x, float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const auto *w = reinterpret_cast<const float4 *>(weights + static_cast<size_t>(row) * k);
    const auto *in = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    for (unsigned i = lane; i < k / 4; i += wave) {
        const float4 a = w[i];
        const float4 b = in[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = wave_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

constexpr unsigned q6_k_block_bytes = 210;

// One wave per row; lane l takes, in each block, weights 128n + l + 32i for n = 0, 1 and
// i = 0..3: the four values one ql/qh byte pair encodes in each half (rf_quant.h).
__global__ __launch_bounds__(threads) void matvec_q6_k_kernel(const uint8_t *weights, uint32_t rows,
                                                              uint32_t blocks, const float *x,
                                                              float *y)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned l = threadIdx.x % wave;
    if (row >= rows) {
        return;
    }
    const uint8_t *block = weights + static_cast<size_t>(row) * blocks * q6_k_block_bytes;
    const float *in = x;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks; b++) {
        const auto d_bits =
            static_cast<uint16_t>(block[208] | static_cast<unsigned>(block[209]) << 8);
        const float d = half_bits_to_float(d_bits);
        const unsigned is = l / 16;
#pragma unroll
        for (unsigned n = 0; n < 2; n++) {
            const uint8_t *low = block + static_cast<size_t>(64 * n);
            const unsigned h = block[128 + 32 * n + l];
            const auto *sc =
                reinterpret_cast<const int8_t *>(block + 192 + static_cast<size_t>(8 * n));
            const unsigned lo0 = low[l];
            const unsigned lo1 = low[l + 32];
            const int q0 = static_cast<int>((lo0 & 15U) | (h & 3U) << 4) - 32;
            const int q1 = static_cast<int>((lo1 & 15U) | ((h >> 2) & 3U) << 4) - 32;
            const int q2 = static_cast<int>((lo0 >> 4) | ((h >> 4) & 3U) << 4) - 32;
            const int q3 = static_cast<int>((lo1 >> 4) | (h >> 6) << 4) - 32;
            const float *xs = in + static_cast<size_t>(128 * n + l);
            acc += d * static_cast<float>(sc[is]) * static_cast<float>(q0) * xs[0];
            acc += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q1) * xs[32];
            acc += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q2) * xs[64];
            acc += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q3) * xs[96];
        }
        block += q6_k_block_bytes;
        in += 256;
    }
    acc = wave_sum(acc);
    if (l == 0) {
        y[row] = acc;
    }
}

// --- Input rounding --------------------------------------------------------------------------

// One thread per Q8_K block of 256 (rf_quant.c round_q8_k).
__global__ void round_q8_k_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 256;
    float *o = out + static_cast<size_t>(b) * 256;
    float amax = 0.0f;
    float max = 0.0f;
    for (unsigned j = 0; j < 256; j++) {
        if (fabsf(in[j]) > amax) {
            amax = fabsf(in[j]);
            max = in[j];
        }
    }
    if (amax == 0.0f) {
        for (unsigned j = 0; j < 256; j++) {
            o[j] = 0.0f;
        }
        return;
    }
    const float iscale = -127.0f / max;
    const float scale = 1.0f / iscale;
    for (unsigned j = 0; j < 256; j++) {
        o[j] = scale * fminf(127.0f, rintf(iscale * in[j]));
    }
}

// One thread per Q8_0 block of 32, as x86 AVX computes it (rf_quant.c round_q8_0).
__global__ void round_q8_0_kernel(const float *x, uint32_t blocks, float *out)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    const float *in = x + static_cast<size_t>(b) * 32;
    float *o = out + static_cast<size_t>(b) * 32;
    float amax = 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        amax = fmaxf(amax, fabsf(in[j]));
    }
    const float scale = half_bits_to_float(float_to_half_bits(amax / 127.0f));
    const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (unsigned j = 0; j < 32; j++) {
        o[j] = scale * rintf(in[j] * inverse);
    }
}

// --- Depth mix -------------------------------------------------------------------------------

// One workgroup per query column. The normalized states are recomputed rather than stored:
// there are at most 8 of 2304 floats.
__global__ __launch_bounds__(threads) void mix_kernel(rf_mix_states states, const float *query,
                                                      uint32_t n, float eps, float scale,
                                                      float *out)
{
    const float *q = query + static_cast<size_t>(blockIdx.x) * n;
    float *o = out + static_cast<size_t>(blockIdx.x) * n;
    float norm[RF_MIX_MAX_STATES];
    float score[RF_MIX_MAX_STATES];
    for (uint32_t s = 0; s < states.count; s++) {
        norm[s] = rms_scale(states.state[s], n, eps);
        float dot = 0.0f;
        for (uint32_t i = threadIdx.x; i < n; i += threads) {
            dot += (states.state[s][i] * norm[s]) * q[i];
        }
        score[s] = group_sum(dot);
    }
    // ggml_soft_max_ext: scale, subtract the max, exp, divide by the sum.
    float m = -INFINITY;
    for (uint32_t s = 0; s < states.count; s++) {
        score[s] *= scale;
        m = fmaxf(m, score[s]);
    }
    double sum = 0.0;
    for (uint32_t s = 0; s < states.count; s++) {
        score[s] = expf(score[s] - m);
        sum += static_cast<double>(score[s]);
    }
    const auto inv = static_cast<float>(1.0 / sum);
    for (uint32_t s = 0; s < states.count; s++) {
        score[s] *= inv;
    }
    for (uint32_t i = threadIdx.x; i < n; i += threads) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < states.count; s++) {
            acc += (states.state[s][i] * norm[s]) * score[s];
        }
        o[i] = acc;
    }
}

// --- Elementwise -----------------------------------------------------------------------------

__global__ void loop_control_kernel(const float *cur, const float *message, const float *gain,
                                    const float *forget, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = cur[i];
        out[i] = (c - tanhf(forget[i]) * c) + tanhf(gain[i]) * message[i];
    }
}

__global__ void mul_sigmoid_kernel(const float *a, const float *gate, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * sigmoid(gate[i]);
    }
}

__global__ void add_kernel(const float *a, const float *b, uint32_t n, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void scale_kernel(const float *x, uint32_t n, float s, float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * s;
    }
}

__global__ void softcap_kernel(float *x, uint32_t n, float inv_cap, float cap)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = tanhf(x[i] * inv_cap) * cap;
    }
}

// --- Clip ------------------------------------------------------------------------------------

// One wave per head.
__global__ __launch_bounds__(threads) void clip_kernel(float *x, const float *scale, uint32_t heads,
                                                       uint32_t dim, float threshold, float tau)
{
    const unsigned head = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    if (head >= heads) {
        return;
    }
    float *row = x + static_cast<size_t>(head) * dim;
    const float *s = scale != nullptr ? scale + static_cast<size_t>(head) * dim : nullptr;
    double sum = 0.0;
    for (unsigned i = lane; i < dim; i += wave) {
        const float v = s != nullptr ? row[i] * s[i] : row[i];
        row[i] = v;
        sum += static_cast<double>(v * v);
    }
    sum = wave_sum(sum);
    // ggml_l2_norm: x * (1 / max(sqrt(sum), eps)), the root taken in float.
    const float inv = 1.0f / fmaxf(sqrtf(static_cast<float>(sum)), threshold);
    for (unsigned i = lane; i < dim; i += wave) {
        float v = row[i] * inv * threshold;
        if (tau != 1.0f) {
            v *= tau;
        }
        row[i] = v;
    }
}

// --- Short convolution -----------------------------------------------------------------------

__global__ void short_conv_kernel(const float *x, const float *weight, const float *taps,
                                  uint32_t per_head, float *history, uint32_t channels,
                                  float inv_scale, float *y)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    float *h = history + static_cast<size_t>(c) * 3;
    const float cur = x[c];
    const float w[4] = {h[0], h[1], h[2], cur};
    const float *k = weight + static_cast<size_t>(c) * 4;
    float s = 0.0f;
    for (unsigned j = 0; j < 4; j++) {
        s += w[j] * k[j];
    }
    if (taps != nullptr) {
        const float *t = taps + static_cast<size_t>(c / per_head) * 4;
        for (unsigned lag = 0; lag < 4; lag++) {
            s = s + w[3 - lag] * t[lag];
        }
    }
    h[0] = w[1];
    h[1] = w[2];
    h[2] = cur;
    y[c] = (cur + s) * inv_scale;
}

__global__ void store_kv_kernel(const float *k, const float *v, uint32_t width, uint16_t *k_row,
                                uint16_t *v_row)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        k_row[i] = float_to_half_bits(k[i]);
        v_row[i] = float_to_half_bits(v[i]);
    }
}

// --- Attention -------------------------------------------------------------------------------

// One workgroup per query head. Dynamic LDS: n_keys logits.
__global__ __launch_bounds__(threads) void attention_kernel(rf_attention_args a)
{
    extern __shared__ float key_logits[];
    __shared__ float q[RF_HEAD_DIM];
    __shared__ float rel[32];
    __shared__ float out_half[2][RF_HEAD_DIM];

    const unsigned h = blockIdx.x;
    const unsigned kv = h / (a.n_head / a.n_head_kv);
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * RF_HEAD_DIM;
    for (unsigned i = threadIdx.x; i < RF_HEAD_DIM; i += threads) {
        q[i] = a.q[static_cast<size_t>(h) * RF_HEAD_DIM + i];
    }
    // The launcher allows n_rel <= 32; the bound is repeated for the analyzer.
    for (unsigned i = threadIdx.x; i < a.n_rel && i < 32; i += threads) {
        rel[i] = a.rel[static_cast<size_t>(h) * a.n_rel + i];
    }
    __syncthreads();

    const float sink = a.sink[h];
    const unsigned pos = a.n_keys - 1;
    float m = 0.0f; // the zero sink logit takes part in the max
    for (unsigned j = threadIdx.x; j < a.n_keys; j += threads) {
        const unsigned d = pos - j;
        if (a.window > 0 && d >= a.window) {
            key_logits[j] = -INFINITY;
            continue;
        }
        float table = 0.0f;
        if (d < a.extent) {
            const float *b = a.rel_bias + static_cast<size_t>(d) * a.n_rel;
            for (unsigned r = 0; r < a.n_rel; r++) {
                table += b[r] * rel[r];
            }
        }
        const float bias = table - sink;
        const uint16_t *k = a.k_cache + j * row_width + static_cast<size_t>(kv) * RF_HEAD_DIM;
        float dot = 0.0f;
        for (unsigned i = 0; i < RF_HEAD_DIM; i++) {
            dot += half_bits_to_float(k[i]) * q[i];
        }
        const float l = dot * a.scale + bias;
        key_logits[j] = l;
        m = fmaxf(m, l);
    }
    m = group_max(m);
    float sum = 0.0f;
    for (unsigned j = threadIdx.x; j < a.n_keys; j += threads) {
        const float p = expf(key_logits[j] - m); // exp(-inf) = 0 for skipped keys
        key_logits[j] = p;
        sum += p;
    }
    sum = group_sum(sum) + expf(-m);

    // Threads 0..127 take the even keys, 128..255 the odd ones, one output dimension each.
    const unsigned dim = threadIdx.x % RF_HEAD_DIM;
    const unsigned part = threadIdx.x / RF_HEAD_DIM;
    float acc = 0.0f;
    for (unsigned j = part; j < a.n_keys; j += 2) {
        const float p = key_logits[j];
        if (p != 0.0f) {
            const uint16_t *v = a.v_cache + j * row_width + static_cast<size_t>(kv) * RF_HEAD_DIM;
            acc += p * half_bits_to_float(v[dim]);
        }
    }
    out_half[part][dim] = acc;
    __syncthreads();
    if (threadIdx.x < RF_HEAD_DIM) {
        a.out[static_cast<size_t>(h) * RF_HEAD_DIM + dim] =
            (out_half[0][dim] + out_half[1][dim]) / sum;
    }
}

// --- Router ----------------------------------------------------------------------------------

constexpr unsigned router_max_experts = 256;
constexpr unsigned router_max_used = 32;

__global__ __launch_bounds__(router_max_experts) void router_kernel(const float *logits,
                                                                    const float *bias,
                                                                    uint32_t n_expert,
                                                                    uint32_t n_used, float *probs,
                                                                    int32_t *ids, float *norm)
{
    __shared__ float selection[router_max_experts];
    __shared__ float chosen[router_max_used];
    const unsigned e = threadIdx.x;
    float p = 0.0f;
    if (e < n_expert) {
        p = sigmoid(logits[e]);
        selection[e] = bias != nullptr ? p + bias[e] : p;
        if (probs != nullptr) {
            probs[e] = p;
        }
    }
    __syncthreads();
    if (e < n_expert) {
        unsigned rank = 0;
        for (unsigned j = 0; j < n_expert; j++) {
            rank += selection[j] > selection[e] || (selection[j] == selection[e] && j < e);
        }
        if (rank < n_used) {
            ids[rank] = static_cast<int32_t>(e);
            chosen[rank] = p;
        }
    }
    __syncthreads();
    if (e == 0) {
        double total = 0.0; // ggml_sum_rows sums in double
        for (unsigned i = 0; i < n_used; i++) {
            total += static_cast<double>(chosen[i]);
        }
        const float sum = fmaxf(static_cast<float>(total), 6.103515625e-5f);
        for (unsigned i = 0; i < n_used; i++) {
            norm[i] = chosen[i] / sum;
        }
    }
}

} // namespace

extern "C" hipError_t rf_rms_norm(const float *x, const float *weight, uint32_t rows, uint32_t n,
                                  float eps, float *y, hipStream_t stream)
{
    if (rows == 0 || n == 0) {
        return hipSuccess;
    }
    rms_norm_kernel<<<rows, threads, 0, stream>>>(x, weight, n, eps, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_f32(const float *weights, uint32_t rows, uint32_t k, const float *x,
                                    float *y, hipStream_t stream)
{
    if (k % 4 != 0 || !aligned16(weights) || !aligned16(x)) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_f32_kernel<<<groups_for(rows, waves_per_group), threads, 0, stream>>>(weights, rows, k,
                                                                                 x, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_matvec_q6_k(const uint8_t *weights, uint32_t rows, uint32_t k,
                                     const float *x, float *y, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    matvec_q6_k_kernel<<<groups_for(rows, waves_per_group), threads, 0, stream>>>(weights, rows,
                                                                                  k / 256, x, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_round_input(enum rf_qtype weight_type, const float *x, uint32_t k,
                                     float *out, hipStream_t stream)
{
    uint32_t block = 0;
    if (weight_type == RF_Q4_K || weight_type == RF_Q6_K) {
        block = 256;
    } else if (weight_type == RF_Q8_0 || weight_type == RF_Q5_0) {
        block = 32;
    }
    if (block == 0 || k % block != 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = k / block;
    if (blocks == 0) {
        return hipSuccess;
    }
    if (block == 256) {
        round_q8_k_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    } else {
        round_q8_0_kernel<<<groups_for(blocks, 64), 64, 0, stream>>>(x, blocks, out);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_mix(rf_mix_states states, const float *query, uint32_t n_queries,
                             uint32_t n, float eps, float scale, float *out, hipStream_t stream)
{
    if (states.count == 0 || states.count > RF_MIX_MAX_STATES) {
        return hipErrorInvalidValue;
    }
    if (n_queries == 0 || n == 0) {
        return hipSuccess;
    }
    mix_kernel<<<n_queries, threads, 0, stream>>>(states, query, n, eps, scale, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_loop_control(const float *cur, const float *message, const float *gain,
                                      const float *forget, uint32_t n, float *out,
                                      hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    loop_control_kernel<<<groups_for(n, threads), threads, 0, stream>>>(cur, message, gain, forget,
                                                                        n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_clip(float *x, const float *scale, uint32_t heads, uint32_t dim,
                              float threshold, float tau, hipStream_t stream)
{
    if (!(threshold > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dim == 0) {
        return hipSuccess;
    }
    clip_kernel<<<groups_for(heads, waves_per_group), threads, 0, stream>>>(x, scale, heads, dim,
                                                                            threshold, tau);
    return hipGetLastError();
}

extern "C" hipError_t rf_short_conv(const float *x, const float *weight, const float *taps,
                                    uint32_t heads, float *history, uint32_t channels,
                                    float inv_scale, float *y, hipStream_t stream)
{
    if (taps != nullptr && (heads == 0 || channels % heads != 0)) {
        return hipErrorInvalidValue;
    }
    if (channels == 0) {
        return hipSuccess;
    }
    const uint32_t per_head = taps != nullptr ? channels / heads : 1;
    short_conv_kernel<<<groups_for(channels, threads), threads, 0, stream>>>(
        x, weight, taps, per_head, history, channels, inv_scale, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_store_kv(const float *k, const float *v, uint32_t width, uint16_t *k_cache,
                                  uint16_t *v_cache, uint32_t pos, hipStream_t stream)
{
    if (width == 0) {
        return hipSuccess;
    }
    const size_t offset = static_cast<size_t>(pos) * width;
    store_kv_kernel<<<groups_for(width, threads), threads, 0, stream>>>(
        k, v, width, k_cache + offset, v_cache + offset);
    return hipGetLastError();
}

extern "C" hipError_t rf_attention(const rf_attention_args *args, hipStream_t stream)
{
    const rf_attention_args &a = *args;
    if (a.n_keys == 0 || a.n_keys > RF_ATTENTION_MAX_KEYS || a.n_head == 0 || a.n_head_kv == 0 ||
        a.n_head % a.n_head_kv != 0 || a.n_rel > 32) {
        return hipErrorInvalidValue;
    }
    attention_kernel<<<a.n_head, threads, a.n_keys * sizeof(float), stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_mul_sigmoid(const float *a, const float *gate, uint32_t n, float *out,
                                     hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_add(const float *a, const float *b, uint32_t n, float *out,
                             hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    add_kernel<<<groups_for(n, threads), threads, 0, stream>>>(a, b, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_router(const float *logits, const float *bias, uint32_t n_expert,
                                uint32_t n_used, float *probs, int32_t *ids, float *norm,
                                hipStream_t stream)
{
    if (n_expert == 0 || n_expert > router_max_experts || n_used == 0 || n_used > router_max_used ||
        n_used > n_expert) {
        return hipErrorInvalidValue;
    }
    router_kernel<<<1, router_max_experts, 0, stream>>>(logits, bias, n_expert, n_used, probs, ids,
                                                        norm);
    return hipGetLastError();
}

extern "C" hipError_t rf_scale(const float *x, uint32_t n, float s, float *out, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    scale_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, s, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_softcap(float *x, uint32_t n, float cap, hipStream_t stream)
{
    if (!(cap > 0.0f)) {
        return hipErrorInvalidValue;
    }
    if (n == 0) {
        return hipSuccess;
    }
    softcap_kernel<<<groups_for(n, threads), threads, 0, stream>>>(x, n, 1.0f / cap, cap);
    return hipGetLastError();
}

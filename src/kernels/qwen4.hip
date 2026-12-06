// The Qwen4 kernels (rf_qwen4_ops.h): the BF16 and Q6_K expert products, the norms, the
// hyper-connection mixer, the DeltaNet's convolution, gates and delta rule, rope, dense
// attention, the router and the PLE. Written for correctness and llama.cpp's rounding order
// first; speed comes later (notes/2026-12-05-qwen4.md, milestone 7).

#include "ops_common.h"
#include "rf_qwen4_ops.h"
#include "weighted_sum.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace
{

// Rows up to norm_per_thread * threads (the streams' norms and the heads'); the drafter's norm of
// a whole residual, up to RF_QWEN4_NORM_MAX_N, holds more a thread.
constexpr unsigned norm_narrow_n = norm_per_thread * threads;
constexpr unsigned norm_wide_per_thread = 32;
static_assert(norm_wide_per_thread * threads == RF_QWEN4_NORM_MAX_N);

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

// --- Rings of states (rf_qwen4_ring) ----------------------------------------------------------

__device__ uint32_t ring_slots(const rf_qwen4_ring &r)
{
    return r.slots > 0 ? r.slots : 1;
}

// Slot k (taken modulo the slots), plus offset.
__device__ float *ring_at(const rf_qwen4_ring &r, size_t k, size_t offset)
{
    return r.base + (k % ring_slots(r)) * r.stride + offset;
}

// Whether the state after token t of a pass of `tokens` goes to its slot.
__device__ bool ring_keeps(const rf_qwen4_ring &r, size_t t, size_t tokens)
{
    return t + 1 == tokens || tokens < ring_slots(r);
}

// --- Norm ------------------------------------------------------------------------------------

// Workgroup (row, token).
// The RMS norm of one row's values, v[j] = row[threadIdx.x + j * threads] (0 past n), the
// workgroup's, into out (the same positions); w (n) may be null.
template <unsigned PerThread = norm_per_thread>
__device__ void norm_values(const float (&v)[PerThread], uint32_t n, const float *w, float eps,
                            float post, float *out)
{
    pair_sum squares[1] = {};
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        squares[0] = add_square(squares[0], v[j]);
    }
    group_sum_each(squares); // every thread has read its values: out may be row
    const float scale = 1.0f / sqrtf(divide(squares[0], static_cast<float>(n)) + eps);
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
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

template <unsigned PerThread>
__global__ __launch_bounds__(threads) void norm_kernel(rf_qwen4_norm_args a)
{
    const float *row = a.x + blockIdx.y * a.x_token + blockIdx.x * a.x_stride;
    const float *w = a.weight != nullptr ? a.weight + blockIdx.x * a.w_stride : nullptr;
    float *out = a.y + blockIdx.y * a.y_token + blockIdx.x * a.y_stride;
    float v[PerThread];
#pragma unroll
    for (unsigned j = 0; j < PerThread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        v[j] = i < a.n ? row[i] : 0.0f;
    }
    norm_values<PerThread>(v, a.n, w, a.eps, a.post, out);
}

// --- Products --------------------------------------------------------------------------------

constexpr unsigned tokens_max = RF_QWEN4_TOKENS_MAX;

// One wave per row, 8 weights a lane at a time, each of the Tokens sums in its own register
// (a template parameter: with a runtime count one token took 25 us a call, not 22).
template <unsigned Tokens>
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
    float acc[Tokens] = {};
    for (unsigned i = lane; i < k / 8; i += wave) {
        const uint4 p = w[i];
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
        for (size_t t = 0; t < Tokens; t++) {
            const float *in = x + t * k + static_cast<size_t>(i) * 8;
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
            y[t * rows + row] = sum;
        }
    }
}

// 8 weights of a row from chunk i (of 8), as floats.
__device__ void load8(const uint16_t *row, unsigned i, float (&w)[8])
{
    const uint4 p = reinterpret_cast<const uint4 *>(row)[i];
    const uint32_t words[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (size_t j = 0; j < 4; j++) {
        w[2 * j] = bf16_to_float(static_cast<uint16_t>(words[j] & 0xFFFFU));
        w[2 * j + 1] = bf16_to_float(static_cast<uint16_t>(words[j] >> 16));
    }
}

__device__ void load8(const float *row, unsigned i, float (&w)[8])
{
    const auto *p = reinterpret_cast<const float4 *>(row) + 2 * static_cast<size_t>(i);
    const float4 a = p[0];
    const float4 b = p[1];
    w[0] = a.x;
    w[1] = a.y;
    w[2] = a.z;
    w[3] = a.w;
    w[4] = b.x;
    w[5] = b.y;
    w[6] = b.z;
    w[7] = b.w;
}

// A workgroup per row, for few rows: thread i takes chunks of 8 weights i, i + 256, ...; each
// token's sum is reduced in its wave, then over the waves in order. If extra is not null,
// workgroup `rows` takes its one row, into extra_y + token.
template <typename W, unsigned Tokens>
__global__ __launch_bounds__(threads) void matvec_split_kernel(const W *weights, uint32_t rows,
                                                               uint32_t k, const float *x, float *y,
                                                               const W *extra, float *extra_y)
{
    __shared__ float partial[Tokens][waves_per_group];
    const unsigned row = blockIdx.x < rows ? blockIdx.x : 0;
    const W *w = blockIdx.x < rows ? weights + static_cast<size_t>(row) * k : extra;
    float acc[Tokens] = {};
    for (unsigned i = threadIdx.x; i < k / 8; i += threads) {
        float v[8];
        load8(w, i, v);
#pragma unroll
        for (size_t t = 0; t < Tokens; t++) {
            const float *in = x + t * k + static_cast<size_t>(i) * 8;
#pragma unroll
            for (size_t j = 0; j < 8; j++) {
                acc[t] += v[j] * in[j];
            }
        }
    }
#pragma unroll
    for (size_t t = 0; t < Tokens; t++) {
        const float sum = wave_sum(acc[t]);
        if (threadIdx.x % wave == 0) {
            partial[t][threadIdx.x / wave] = sum;
        }
    }
    __syncthreads();
    if (threadIdx.x < Tokens) {
        float sum = 0.0f;
        for (unsigned i = 0; i < waves_per_group; i++) {
            sum += partial[threadIdx.x][i];
        }
        if (blockIdx.x < rows) {
            y[static_cast<size_t>(threadIdx.x) * rows + row] = sum;
        } else {
            extra_y[threadIdx.x] = sum;
        }
    }
}

template <unsigned... Counts>
void launch_matvec_bf16(std::integer_sequence<unsigned, Counts...> /*counts*/, unsigned tokens,
                        dim3 grid, hipStream_t stream, const uint16_t *weights, uint32_t rows,
                        uint32_t k, const float *x, float *y)
{
    // the kernel of tokens = Counts + 1
    (void)((tokens == Counts + 1 &&
            (matvec_bf16_kernel<Counts + 1><<<grid, threads, 0, stream>>>(weights, rows, k, x, y),
             true)) ||
           ...);
}

template <typename W, unsigned... Counts>
void launch_matvec_split(std::integer_sequence<unsigned, Counts...> /*counts*/, unsigned tokens,
                         hipStream_t stream, const W *weights, uint32_t rows, uint32_t k,
                         const float *x, float *y, const W *extra = nullptr,
                         float *extra_y = nullptr)
{
    const dim3 grid(rows + (extra != nullptr ? 1 : 0));
    (void)((tokens == Counts + 1 &&
            (matvec_split_kernel<W, Counts + 1>
             <<<grid, threads, 0, stream>>>(weights, rows, k, x, y, extra, extra_y),
             true)) ||
           ...);
}

// One lane's part of a Q6_K row's dot product with in: lane l takes weights l, l + 32, l + 64,
// l + 96 of each half block, as dequantize_row_q6_K lays them out.
__device__ float q6_k_lane_dot(const uint8_t *r, const float *in, unsigned blocks, unsigned lane)
{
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
    return acc;
}

// One wave per (row, selected expert).
__global__ __launch_bounds__(threads) void moe_matvec_q6_k_kernel(
    const uint8_t *weights, size_t expert_stride, uint32_t rows, uint32_t k, const int32_t *ids,
    uint32_t ids_per_x, const float *x, size_t x_stride, float *y)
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
    const float *in = x + (s / ids_per_x) * x_stride;
    const float acc = wave_sum(q6_k_lane_dot(r, in, blocks, lane));
    if (lane == 0) {
        y[static_cast<size_t>(s) * rows + row] = acc;
    }
}

// rf_qwen4_down_q6_k: moe_matvec_q6_k_kernel's waves, workgroup row s past the picks on the
// shared expert for token s - n_ids.
__global__ __launch_bounds__(threads) void down_q6_k_kernel(rf_qwen4_down_args a)
{
    const unsigned row = blockIdx.x * waves_per_group + threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned s = blockIdx.y;
    if (row >= a.rows) {
        return;
    }
    const unsigned blocks = a.k / 256;
    const size_t row_at = static_cast<size_t>(row) * blocks * 210;
    const bool shared = s >= a.n_ids;
    const unsigned t = shared ? s - a.n_ids : s;
    const uint8_t *r = shared
                           ? a.shared + row_at
                           : a.weights + static_cast<size_t>(a.ids[s]) * a.expert_stride + row_at;
    const float *in = (shared ? a.shared_x : a.x) + static_cast<size_t>(t) * a.k;
    const float acc = wave_sum(q6_k_lane_dot(r, in, blocks, lane));
    if (lane == 0) {
        (shared ? a.shared_y : a.y)[static_cast<size_t>(t) * a.rows + row] = acc;
    }
}

__global__ void moe_out_kernel(const float *picks, const float *weights, uint32_t n_used,
                               const float *shared, const float *shared_gate, uint32_t n,
                               float *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t t = blockIdx.y;
    if (i < n) {
        const float moe = weighted_row(picks + t * n_used * n, weights + t * n_used, n_used, n, i);
        out[t * n + i] = moe + shared[t * n + i] * sigmoid(shared_gate[t]);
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
// norm_kernel's norm of it, each value as those kernels compute it.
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
    norm_values(v, a.n, a.weight + static_cast<size_t>(s) * a.n, a.eps, 1.0f,
                a.xn + (t * a.hc + s) * a.n);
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

// --- Gated DeltaNet --------------------------------------------------------------------------

__global__ void ssm_conv_kernel(const float *x, size_t x_token, const float *weight,
                                rf_qwen4_ring history, uint32_t channels, uint32_t tokens,
                                float *out)
{
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const size_t at = static_cast<size_t>(c) * 3;
    const float *h = ring_at(history, history.from, at);
    const float *w = weight + static_cast<size_t>(c) * 4;
    float window[4] = {h[0], h[1], h[2], 0.0f};
    for (size_t t = 0; t < tokens; t++) {
        window[3] = x[t * x_token + c];
        float sum = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            sum += window[j] * w[j];
        }
        out[t * channels + c] = silu(sum);
        window[0] = window[1];
        window[1] = window[2];
        window[2] = window[3];
        if (ring_keeps(history, t, tokens)) {
            float *kept = ring_at(history, history.from + 1 + t, at);
            kept[0] = window[0];
            kept[1] = window[1];
            kept[2] = window[2];
        }
    }
}

__device__ float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

__global__ void ssm_gates_kernel(const float *ba, const float *dt, const float *a, uint32_t heads,
                                 float *beta, float *g)
{
    const unsigned h = threadIdx.x;
    const size_t t = blockIdx.x;
    if (h < heads) {
        beta[t * heads + h] = sigmoid(ba[t * 2 * heads + h]);
        g[t * heads + h] = softplus(ba[t * 2 * heads + heads + h] + dt[h]) * a[h];
    }
}

constexpr unsigned delta_dim = 128;

// One workgroup per value head, thread j owns column j of the state (S[i][j] for every i):
// coalesced along j. The state stays in memory between the passes: in registers from the
// first token to the last it took 19.5 us a token, not 15.
// Thread j of head h's workgroup owns column j of the head's state. For a long pass it keeps
// the column in registers, loaded once and stored once (in memory it is read and written twice
// a token: 4.25 ms for 512 tokens, the state in L2); for a few tokens it works in memory (the
// registers' load and store took one token 15.0 -> 19.8 us). The same operations in the same
// order either way.
constexpr uint32_t delta_register_tokens = 8; // more tokens than this: in registers

template <bool Registers> class delta_column;

// In memory: token t reads its slot's column (previous) and writes the next slot's.
template <> class delta_column<false>
{
  public:
    __device__ delta_column(const rf_qwen4_ring &r, size_t offset) : ring(r), at(offset)
    {
    }
    __device__ void token(size_t t)
    {
        in = ring_at(ring, ring.from + t, at);
        out = ring_at(ring, ring.from + 1 + t, at);
    }
    __device__ float previous(size_t i) const
    {
        return in[i * delta_dim];
    }
    __device__ float &operator[](size_t i) const
    {
        return out[i * delta_dim];
    }
    __device__ void store(size_t /*tokens*/)
    {
    }

  private:
    rf_qwen4_ring ring;
    size_t at;
    const float *in = nullptr;
    float *out = nullptr;
};

// In registers: loaded from the pass's slot, stored once to the last token's.
template <> class delta_column<true>
{
  public:
    __device__ delta_column(const rf_qwen4_ring &r, size_t offset) : ring(r), at(offset)
    {
        const float *p = ring_at(ring, ring.from, at);
#pragma unroll
        for (size_t i = 0; i < delta_dim; i++) {
            s[i] = p[i * delta_dim];
        }
    }
    __device__ void token(size_t /*t*/)
    {
    }
    __device__ float previous(size_t i) const
    {
        return s[i];
    }
    __device__ float &operator[](size_t i)
    {
        return s[i];
    }
    __device__ void store(size_t tokens)
    {
        float *p = ring_at(ring, ring.from + tokens, at);
#pragma unroll
        for (size_t i = 0; i < delta_dim; i++) {
            p[i * delta_dim] = s[i];
        }
    }

  private:
    rf_qwen4_ring ring;
    size_t at;
    float s[delta_dim];
};

template <bool Registers>
__global__ __launch_bounds__(delta_dim) void delta_kernel(rf_qwen4_delta_args a)
{
    __shared__ float ks[delta_dim];
    __shared__ float qs[delta_dim];
    const size_t h = blockIdx.x;
    const size_t j = threadIdx.x;
    const size_t kh = h % a.k_heads;
    delta_column<Registers> s(a.state, h * delta_dim * delta_dim + j);
    // registers need constant indices; in memory 16 measured best (4: 22 us a call, 8: 15.5,
    // 16: 14.6, 32: 14.8; 1: 62)
    constexpr unsigned unroll = Registers ? delta_dim : 16;
    // a token's inputs, loaded a token ahead: waiting for them took most of a long pass
    struct inputs {
        float k, q, v, g, beta;
    };
    const auto load = [&](size_t t) {
        return inputs{a.k[t * a.qk_token + kh * delta_dim + j],
                      a.q[t * a.qk_token + kh * delta_dim + j],
                      a.v[t * a.v_token + h * delta_dim + j], a.g[t * a.v_heads + h],
                      a.beta[t * a.v_heads + h]};
    };
    inputs next = load(0);
    for (size_t t = 0; t < a.tokens; t++) {
        const inputs in = next;
        s.token(t);
        __syncthreads(); // the last token's ks and qs are read
        ks[j] = in.k;
        qs[j] = in.q;
        __syncthreads();
        // after the barriers, whose fences wait for every load
        if (t + 1 < a.tokens) {
            next = load(t + 1);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // the loads stay here
        const float decay = expf(in.g);
        float sk = 0.0f;
#pragma unroll unroll
        for (size_t i = 0; i < delta_dim; i++) {
            const float e = s.previous(i) * decay;
            s[i] = e;
            sk += e * ks[i];
        }
        const float d = (in.v - sk) * in.beta;
        // read ks again rather than keep the first loop's 128 values next to the column's 128
        // registers (52 bytes of scratch with them kept)
        asm volatile("" ::: "memory");
        float o = 0.0f;
#pragma unroll unroll
        for (size_t i = 0; i < delta_dim; i++) {
            const float e = fmaf(ks[i], d, s[i]);
            s[i] = e;
            o += e * qs[i];
        }
        a.out[(t * a.v_heads + h) * delta_dim + j] =
            o * (1.0f / sqrtf(static_cast<float>(delta_dim)));
    }
    s.store(a.tokens);
}

// --- Attention -------------------------------------------------------------------------------

__global__ void mul_sigmoid_kernel(const float *a, const float *gate, size_t gate_stride,
                                   size_t gate_token, uint32_t rows, uint32_t n, float *out)
{
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= rows * n) {
        return;
    }
    const size_t t = blockIdx.y;
    const size_t r = at / n;
    const size_t i = at % n;
    const size_t here = t * rows * n + at;
    out[here] = a[here] * sigmoid(gate[t * gate_token + r * gate_stride + i]);
}

// Workgroup (head, token).
__global__ void rope_kernel(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                            uint32_t pos, uint32_t pos_step, float theta_scale)
{
    const unsigned i = threadIdx.x;
    const unsigned half = dims / 2;
    if (i >= half) {
        return;
    }
    float theta = static_cast<float>(pos + blockIdx.y * pos_step);
    for (unsigned t = 0; t < i; t++) {
        theta *= theta_scale;
    }
    const float c = cosf(theta);
    const float s = sinf(theta);
    float *row = x + (static_cast<size_t>(blockIdx.y) * heads + blockIdx.x) * head_dim;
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

// Decode attention in spans: workgroup (kv head, span, token), a wave a query head of the kv
// head's group; the span's visible positions in tiles of a wave's width, keys through LDS
// (a lane a position), values from memory (a thread a dimension).
constexpr unsigned attn_span = RF_QWEN4_ATTENTION_LONG_SPAN; // the longest
constexpr unsigned attn_tile = wave;
constexpr unsigned attn_group_max = waves_per_group;
constexpr unsigned attn_dim_max = threads;
constexpr unsigned attn_row_words = attn_dim_max / 2 + 1; // a key row in LDS, padded
static_assert(attn_span == threads, "a thread a position when the span is listed");
static_assert(RF_QWEN4_ATTENTION_SHORT_SPAN <= attn_span);

// rf_qwen4_attention_span and _spans, on the device.
__host__ __device__ uint32_t attn_span_of(uint32_t n_kv)
{
    return n_kv <= RF_QWEN4_ATTENTION_SHORT_KV ? RF_QWEN4_ATTENTION_SHORT_SPAN
                                               : RF_QWEN4_ATTENTION_LONG_SPAN;
}

__host__ __device__ uint32_t attn_spans_of(uint32_t n_kv)
{
    const uint32_t span = attn_span_of(n_kv);
    return n_kv / span + (n_kv % span != 0 ? 1U : 0U);
}

struct attn_shared {
    float q[attn_group_max][attn_dim_max];
    uint32_t key[attn_tile][attn_row_words]; // f16 pairs
    float weight[attn_group_max][attn_tile];
    float rescale[attn_group_max];
    uint32_t visible[attn_span];
    uint32_t wave_count[waves_per_group];
    uint32_t count;
};

// Lists the positions token t sees of the span of `length` from first, in order, into
// sh.visible; their number in sh.count.
__device__ void attn_list(uint32_t first, uint32_t length, uint32_t n_kv, const uint8_t *pick,
                          attn_shared &sh)
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const uint32_t p = first + threadIdx.x;
    const uint32_t blocked = n_kv / RF_QWEN4_KPOOL * RF_QWEN4_KPOOL;
    const bool sees = threadIdx.x < length && p < n_kv &&
                      (pick == nullptr || p >= blocked || pick[p / RF_QWEN4_KPOOL] != 0);
    const uint32_t mask = static_cast<uint32_t>(__ballot(sees));
    if (lane == 0) {
        sh.wave_count[w] = static_cast<uint32_t>(__popc(mask));
    }
    __syncthreads();
    uint32_t before = 0;
    for (unsigned i = 0; i < w; i++) {
        before += sh.wave_count[i];
    }
    if (sees) {
        sh.visible[before + static_cast<uint32_t>(__popc(mask & ((1U << lane) - 1U)))] = p;
    }
    if (threadIdx.x == threads - 1) {
        sh.count = before + sh.wave_count[w];
    }
    __syncthreads();
}

// The keys of the tile's n positions from sh.visible[at] into LDS: every load issued before
// the first store, so that they wait together.
constexpr unsigned attn_key_loads = attn_tile * (attn_dim_max / 2) / threads;

__device__ void attn_load_keys(const rf_qwen4_attention_args &a, size_t width, size_t head_at,
                               uint32_t at, uint32_t n, attn_shared &sh)
{
    const unsigned words = a.head_dim / 2;
    uint32_t got[attn_key_loads];
#pragma unroll
    for (unsigned k = 0; k < attn_key_loads; k++) {
        const unsigned i = threadIdx.x + k * threads;
        const unsigned j = i / words;
        const uint32_t *row = reinterpret_cast<const uint32_t *>(
            a.k_cache + sh.visible[at + (j < n ? j : 0)] * width + head_at);
        got[k] = j < n ? row[i % words] : 0U;
    }
#pragma unroll
    for (unsigned k = 0; k < attn_key_loads; k++) {
        const unsigned i = threadIdx.x + k * threads;
        if (i / words < n) {
            sh.key[i / words][i % words] = got[k];
        }
    }
    __syncthreads();
}

// The tile's values into o (a thread a dimension d, o[g] head g's): rescaled, then the tile's
// weighted values added in position order; the values loaded first, all at once.
__device__ void attn_add_values(const rf_qwen4_attention_args &a, size_t width, size_t head_at,
                                uint32_t at, uint32_t n, unsigned group, const attn_shared &sh,
                                float (&o)[attn_group_max])
{
    const unsigned d = threadIdx.x;
    float v[attn_tile];
#pragma unroll
    for (unsigned j = 0; j < attn_tile; j++) {
        const uint32_t p = sh.visible[at + (j < n ? j : 0)];
        v[j] = j < n ? half_bits_to_float(a.v_cache[p * width + head_at + d]) : 0.0f;
    }
#pragma unroll
    for (unsigned g = 0; g < attn_group_max; g++) {
        if (g < group) {
            o[g] *= sh.rescale[g];
#pragma unroll
            for (unsigned j = 0; j < attn_tile; j++) {
                o[g] += sh.weight[g][j] * v[j]; // 0 past n
            }
        }
    }
}

// Head h's (this wave's) score of the tile's position j (this lane's), scaled.
__device__ float attn_score(const rf_qwen4_attention_args &a, unsigned h, unsigned j,
                            const attn_shared &sh)
{
    // four chains of sums (a word each of four), so that the products overlap
    float dot[4] = {};
    const unsigned words = a.head_dim / 2;
    for (unsigned w0 = 0; w0 < words; w0 += 4) {
#pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned word = w0 + k;
            const uint32_t pair = word < words ? sh.key[j][word] : 0U;
            const float lo = word < words ? sh.q[h][static_cast<size_t>(2) * word] : 0.0f;
            const float hi = word < words ? sh.q[h][static_cast<size_t>(2) * word + 1] : 0.0f;
            dot[k] += lo * half_bits_to_float(static_cast<uint16_t>(pair & 0xffffU));
            dot[k] += hi * half_bits_to_float(static_cast<uint16_t>(pair >> 16));
        }
    }
    return ((dot[0] + dot[1]) + (dot[2] + dot[3])) * a.scale;
}

// One head's running softmax over the span (wave-uniform).
struct attn_running {
    float max = -INFINITY;
    float sum = 0.0f;
};

// The group's queries of token t (group x head_dim from q) into LDS, every load issued before
// the first store.
__device__ void attn_load_queries(const float *q, unsigned n, unsigned head_dim, attn_shared &sh)
{
    constexpr unsigned loads = attn_group_max * attn_dim_max / threads;
    float got[loads];
#pragma unroll
    for (unsigned k = 0; k < loads; k++) {
        const unsigned i = threadIdx.x + k * threads;
        got[k] = i < n ? q[i] : 0.0f;
    }
#pragma unroll
    for (unsigned k = 0; k < loads; k++) {
        const unsigned i = threadIdx.x + k * threads;
        if (i < n) {
            sh.q[i / head_dim][i % head_dim] = got[k];
        }
    }
}

// The wave's head h: the tile's n scores (a lane a position), into its running softmax; the
// weights and the rescale of what came before into LDS.
__device__ void attn_tile_weights(const rf_qwen4_attention_args &a, unsigned h, uint32_t n,
                                  attn_running &run, attn_shared &sh)
{
    const unsigned lane = threadIdx.x % wave;
    const float s = lane < n ? attn_score(a, h, lane, sh) : -INFINITY;
    const float m = fmaxf(run.max, wave_max(s));
    const float rescale = expf(run.max - m);
    const float p = lane < n ? expf(s - m) : 0.0f;
    run.sum = run.sum * rescale + wave_sum(p);
    run.max = m;
    sh.weight[h][lane] = p;
    if (lane == 0) {
        sh.rescale[h] = rescale;
    }
}

// The span's part for each head g of the group, at part (rows of head_dim + 2 floats, a head's
// spans_max apart): its max and sum (from the head's wave), then its unnormalized output.
__device__ void attn_store(float *part, size_t spans_max, unsigned head_dim, unsigned group,
                           const attn_running &run, const float (&o)[attn_group_max])
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned h = threadIdx.x / wave;
    const size_t row = head_dim + 2;
    if (h < group && lane == 0) {
        float *ms = part + h * spans_max * row;
        ms[0] = run.max;
        ms[1] = run.sum;
    }
#pragma unroll
    for (unsigned g = 0; g < attn_group_max; g++) {
        if (g < group && threadIdx.x < head_dim) {
            part[g * spans_max * row + 2 + threadIdx.x] = o[g];
        }
    }
}

__global__ __launch_bounds__(threads) void attention_span_kernel(rf_qwen4_attention_args a,
                                                                 uint32_t spans_max)
{
    __shared__ attn_shared sh;
    const unsigned kvh = blockIdx.x;
    const unsigned span = blockIdx.y;
    const size_t t = blockIdx.z;
    const uint32_t n_kv = a.n_kv + static_cast<uint32_t>(t);
    const uint32_t length = attn_span_of(n_kv);
    if (span >= attn_spans_of(n_kv)) {
        return;
    }
    const unsigned group = a.heads / a.kv_heads;
    const unsigned h = threadIdx.x / wave; // the wave's head in the group
    const size_t width = static_cast<size_t>(a.kv_heads) * a.head_dim;
    const size_t head_at = static_cast<size_t>(kvh) * a.head_dim;
    const size_t first_head = t * a.heads + static_cast<size_t>(kvh) * group;
    attn_load_queries(a.q + first_head * a.head_dim, group * a.head_dim, a.head_dim, sh);
    const uint8_t *pick = a.pick != nullptr ? a.pick + t * a.pick_stride : nullptr;
    attn_list(span * length, length, n_kv, pick, sh);
    attn_running run;
    float o[attn_group_max] = {};
    for (uint32_t at = 0; at < sh.count; at += attn_tile) {
        const uint32_t n = sh.count - at < attn_tile ? sh.count - at : attn_tile;
        attn_load_keys(a, width, head_at, at, n, sh);
        if (h < group) {
            attn_tile_weights(a, h, n, run, sh);
        }
        __syncthreads();
        if (threadIdx.x < a.head_dim) {
            attn_add_values(a, width, head_at, at, n, group, sh, o);
        }
        __syncthreads();
    }
    attn_store(a.partial + (first_head * spans_max + span) * (a.head_dim + 2), spans_max,
               a.head_dim, group, run, o);
}

// Workgroup (head, token), a thread a dimension: the spans' parts merged in order.
__global__ __launch_bounds__(threads) void attention_combine_kernel(rf_qwen4_attention_args a,
                                                                    uint32_t spans_max)
{
    const unsigned h = blockIdx.x;
    const size_t t = blockIdx.y;
    const unsigned d = threadIdx.x;
    if (d >= a.head_dim) {
        return;
    }
    const uint32_t n_kv = a.n_kv + static_cast<uint32_t>(t);
    const uint32_t spans = attn_spans_of(n_kv);
    const size_t row = a.head_dim + 2;
    const float *part = a.partial + (t * a.heads + h) * spans_max * row;
    float m = -INFINITY;
    for (uint32_t s = 0; s < spans; s++) {
        const float *ms = part + s * row;
        if (ms[1] > 0.0f) {
            m = fmaxf(m, ms[0]);
        }
    }
    float sum = 0.0f;
    float o = 0.0f;
    for (uint32_t s = 0; s < spans; s++) {
        const float *ms = part + s * row;
        if (ms[1] > 0.0f) {
            const float c = expf(ms[0] - m);
            sum += ms[1] * c;
            o += ms[2 + d] * c;
        }
    }
    a.out[(t * a.heads + h) * a.head_dim + d] = o / sum;
}

// --- QSA indexer -----------------------------------------------------------------------------

__global__ void to_f16_kernel(const float *x, uint32_t n, uint16_t *out)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = float_to_half_bits(x[i]);
    }
}

// Workgroup per block, thread per value.
__global__ void pool_mean_kernel(const uint16_t *raw, uint32_t dim, uint32_t first, float *out)
{
    const size_t d = threadIdx.x;
    const size_t block = first + blockIdx.x;
    if (d >= dim) {
        return;
    }
    const uint16_t *rows = raw + block * RF_QWEN4_KPOOL * dim + d;
    float sum = half_bits_to_float(rows[0]);
    for (size_t k = 1; k < RF_QWEN4_KPOOL; k++) {
        sum = sum + half_bits_to_float(rows[k * dim]);
    }
    out[static_cast<size_t>(blockIdx.x) * dim + d] =
        sum * (1.0f / static_cast<float>(RF_QWEN4_KPOOL));
}

constexpr unsigned index_q_max = 1024;

// Workgroup (blocks, token), thread per block.
__global__ __launch_bounds__(threads) void index_score_kernel(rf_qwen4_index_args a)
{
    __shared__ float qs[index_q_max];
    const size_t t = blockIdx.y;
    const unsigned width = a.heads * a.dim;
    for (unsigned i = threadIdx.x; i < width; i += threads) {
        qs[i] = a.q[t * width + i];
    }
    __syncthreads();
    const size_t n_vis = (a.pos + t + 1) / RF_QWEN4_KPOOL;
    const size_t b = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (b >= n_vis) {
        return;
    }
    const uint16_t *key = a.keys + b * a.dim;
    float score = 0.0f;
    for (unsigned h = 0; h < a.heads; h++) {
        const float *qh = qs + static_cast<size_t>(h) * a.dim;
        float dot = 0.0f;
        for (unsigned d = 0; d < a.dim; d++) {
            dot += qh[d] * half_bits_to_float(key[d]);
        }
        score += fmaxf(dot, 0.0f) * a.weight;
    }
    a.score[t * a.score_stride + b] = score;
}

constexpr unsigned select_threads = 1024;
constexpr unsigned select_waves = select_threads / wave;

// Of the workgroup's flags (one a thread), how many come before this thread's; total: all.
__device__ unsigned rank_among(bool flag, unsigned &total)
{
    __shared__ unsigned wave_counts[select_waves];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const auto bits = static_cast<uint64_t>(__ballot(flag)) & 0xFFFFFFFFULL;
    if (lane == 0) {
        wave_counts[w] = __popcll(bits);
    }
    __syncthreads();
    unsigned before = 0;
    total = 0;
    for (unsigned i = 0; i < select_waves; i++) {
        before += i < w ? wave_counts[i] : 0U;
        total += wave_counts[i];
    }
    __syncthreads(); // wave_counts is read before the next call writes it
    return before + __popcll(bits & ((1ULL << lane) - 1ULL));
}

// One pass of the radix select over the n scores: of those whose bits match prefix under mask,
// the 8-bit digit at shift that holds the need-th largest. Updates prefix (with that digit)
// and need (how many of the new prefix are still to take).
__device__ void radix_pass(const float *sc, unsigned n, unsigned shift, unsigned mask,
                           unsigned &prefix, unsigned &need)
{
    __shared__ unsigned hist[256];
    __shared__ unsigned found[2];
    for (unsigned i = threadIdx.x; i < 256; i += select_threads) {
        hist[i] = 0;
    }
    __syncthreads();
    for (unsigned b = threadIdx.x; b < n; b += select_threads) {
        const unsigned key = __float_as_uint(sc[b]);
        if ((key & mask) == prefix) {
            atomicAdd(&hist[(key >> shift) & 255U], 1U);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned above = 0;
        unsigned digit = 255;
        while (digit > 0 && above + hist[digit] < need) {
            above += hist[digit];
            digit--;
        }
        found[0] = prefix | digit << shift;
        found[1] = need - above;
    }
    __syncthreads();
    prefix = found[0];
    need = found[1];
    __syncthreads(); // hist and found are read before the next pass writes them
}

// Workgroup per token: the top scores by a radix select on their bits (finite scores >= 0
// order as their bits do), 8 bits a pass from the top; then the ties at the cut by index.
__global__ __launch_bounds__(select_threads) void index_select_kernel(const float *score,
                                                                      uint32_t pos, uint32_t top,
                                                                      size_t stride, uint8_t *pick)
{
    const size_t t = blockIdx.x;
    const unsigned n = (pos + static_cast<unsigned>(t) + 1) / RF_QWEN4_KPOOL;
    const float *sc = score + t * stride;
    uint8_t *pk = pick + t * stride;
    if (n <= top) {
        for (unsigned b = threadIdx.x; b < n; b += select_threads) {
            pk[b] = 1;
        }
        return;
    }
    unsigned prefix = 0;
    unsigned need = top;
    for (unsigned pass = 0; pass < 4; pass++) {
        const unsigned shift = 24 - 8 * pass;
        radix_pass(sc, n, shift, pass == 0 ? 0U : ~0U << (shift + 8), prefix, need);
    }
    // prefix is the cut's score: take every score above it and the first `need` equal to it
    unsigned taken = 0;
    for (unsigned base = 0; base < n; base += select_threads) {
        const unsigned b = base + threadIdx.x;
        const unsigned key = b < n ? __float_as_uint(sc[b]) : 0U;
        const bool tie = b < n && key == prefix;
        unsigned ties = 0;
        const unsigned rank = rank_among(tie, ties);
        if (b < n) {
            pk[b] = key > prefix || (tie && taken + rank < need) ? 1 : 0;
        }
        taken += ties;
    }
}

// --- MoE -------------------------------------------------------------------------------------

// Workgroup per token.
// The largest key over the workgroup; every thread gets it.
__device__ uint64_t group_max_key(uint64_t v)
{
    __shared__ uint64_t partial[waves_per_group];
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        const uint64_t o = __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
        v = o > v ? o : v;
    }
    if (threadIdx.x % wave == 0) {
        partial[threadIdx.x / wave] = v;
    }
    __syncthreads();
    uint64_t m = partial[0];
    for (unsigned i = 1; i < waves_per_group; i++) {
        m = partial[i] > m ? partial[i] : m;
    }
    __syncthreads();
    return m;
}

// Workgroup per token: softmax over the experts, then the n_used most likely, each by a
// workgroup argmax: a probability (>= 0, so its bits order as it does) above the inverted
// expert index, so equal probabilities go to the lower expert, as a scan from 0 picks them.
__global__ __launch_bounds__(threads) void route_kernel(const float *logits, uint32_t n_expert,
                                                        uint32_t n_used, float *probs, int32_t *ids,
                                                        float *weights)
{
    const size_t t = blockIdx.x;
    const unsigned e = threadIdx.x;
    const float x = e < n_expert ? logits[t * n_expert + e] : -INFINITY;
    const float m = group_max(x);
    const float ex = e < n_expert ? expf(x - m) : 0.0f;
    const double sum = group_sum(static_cast<double>(ex));
    const float inv = static_cast<float>(1.0 / sum);
    const float p = ex * inv;
    if (e < n_expert) {
        probs[t * n_expert + e] = p;
    }
    // 0 for no expert: below every expert's key
    uint64_t key =
        e < n_expert ? static_cast<uint64_t>(__float_as_uint(p)) << 32U | (0xFFFFFFFFU - e) : 0;
    double total = 0.0;
    float picked[RF_QWEN4_ROUTE_MAX_USED];
    for (unsigned u = 0; u < n_used; u++) {
        const uint64_t best = group_max_key(key);
        const unsigned id = 0xFFFFFFFFU - static_cast<unsigned>(best & 0xFFFFFFFFU);
        picked[u] = __uint_as_float(static_cast<unsigned>(best >> 32U));
        total += static_cast<double>(picked[u]);
        key = id == e ? 0 : key;
        if (e == 0) {
            ids[t * n_used + u] = static_cast<int32_t>(id);
        }
    }
    const float clamped = fmaxf(static_cast<float>(total), 6.103515625e-5f);
    if (e < n_used) {
        float w = picked[0];
        for (unsigned u = 1; u < n_used; u++) {
            w = u == e ? picked[u] : w;
        }
        weights[t * n_used + e] = w / clamped;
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
    const size_t at = static_cast<size_t>(blockIdx.y) * n + i;
    if (i < n) {
        out[at] = moe[at] + shared[at] * sigmoid(shared_gate[blockIdx.y]);
    }
}

// --- PLE -------------------------------------------------------------------------------------

// Workgroup (stream, token).
__global__ __launch_bounds__(threads) void ple_gate_kernel(const float *key, const float *query,
                                                           const float *value, uint32_t n,
                                                           float *gate, float *gated)
{
    const unsigned s = blockIdx.x;
    const size_t t = blockIdx.y;
    const size_t at = (t * gridDim.x + s) * n;
    const float *kk = key + at;
    const float *qq = query + at;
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
        gate[t * gridDim.x + s] = gs;
    }
    for (unsigned i = threadIdx.x; i < n; i += threads) {
        gated[at + i] = value[t * n + i] * gs;
    }
}

__global__ void ple_conv_kernel(rf_qwen4_ple_conv_args a)
{
    constexpr unsigned taps = RF_QWEN4_PLE_TAPS;
    constexpr unsigned hist = RF_QWEN4_PLE_HIST;
    constexpr unsigned dilation = hist / (taps - 1);
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.channels) {
        return;
    }
    const size_t mine = static_cast<size_t>(c) * hist; // the channel's history in a slot
    const float *h = ring_at(a.history, a.history.from, mine);
    float w[taps];
#pragma unroll
    for (unsigned k = 0; k < taps; k++) {
        w[k] = bf16_to_float(a.weight[c * taps + k]);
    }
    float window[hist + 1];
#pragma unroll
    for (unsigned j = 0; j < hist; j++) {
        window[j] = h[j];
    }
    for (size_t t = 0; t < a.tokens; t++) {
        const size_t at = t * a.channels + c;
        window[hist] = a.x[at];
        double sum = 0.0;
#pragma unroll
        for (unsigned k = 0; k < taps; k++) {
            const unsigned tap = k * dilation;
            const float v = window[tap];
            const float in = a.round_inputs ? round_bf16(v) : v;
            sum += static_cast<double>(w[k] * in);
        }
        const float out = silu(static_cast<float>(sum));
        a.conv[at] = out;
        a.res[at] = a.res[at] + (a.gated[at] + out);
#pragma unroll
        for (unsigned j = 0; j < hist; j++) {
            window[j] = window[j + 1];
        }
        if (ring_keeps(a.history, t, a.tokens)) {
            float *kept = ring_at(a.history, a.history.from + 1 + t, mine);
#pragma unroll
            for (unsigned j = 0; j < hist; j++) {
                kept[j] = window[j];
            }
        }
    }
}

unsigned groups_of(size_t n, unsigned size)
{
    return static_cast<unsigned>((n + size - 1) / size);
}

// --- The drafter's pick ----------------------------------------------------------------------

constexpr unsigned top_threads = 1024;

// The largest logit seen (the first of equals), its index and the sum of exp(l - max) over the
// logits seen: kept online as the logits go by, merged across threads.
struct top_sum {
    float max;
    float sum; // 0: nothing seen
    uint32_t index;
};

__device__ top_sum merge(top_sum a, top_sum b)
{
    if (b.sum == 0.0f) {
        return a;
    }
    if (a.sum == 0.0f) {
        return b;
    }
    const bool b_first = b.max > a.max || (b.max == a.max && b.index < a.index);
    const top_sum &hi = b_first ? b : a;
    const top_sum &lo = b_first ? a : b;
    return top_sum{hi.max, hi.sum + lo.sum * expf(lo.max - hi.max), hi.index};
}

__global__ __launch_bounds__(top_threads) void top_prob_kernel(const float *logits, uint32_t n,
                                                               int32_t *pick, float *p)
{
    __shared__ top_sum part[top_threads];
    top_sum mine{0.0f, 0.0f, 0};
    for (uint32_t i = threadIdx.x; i < n; i += top_threads) {
        const float v = logits[i];
        if (!(v == v)) {
            continue; // NaN
        }
        mine = merge(mine, top_sum{v, 1.0f, i});
    }
    part[threadIdx.x] = mine;
    __syncthreads();
    for (unsigned half = top_threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            part[threadIdx.x] = merge(part[threadIdx.x], part[threadIdx.x + half]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *pick = part[0].sum > 0.0f ? static_cast<int32_t>(part[0].index) : -1;
        *p = part[0].sum > 0.0f ? 1.0f / part[0].sum : 0.0f;
    }
}

} // namespace

extern "C" hipError_t rf_qwen4_norm(const rf_qwen4_norm_args *args, hipStream_t stream)
{
    if (args->n > RF_QWEN4_NORM_MAX_N || args->x == nullptr || args->y == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args->rows == 0 || args->tokens == 0 || args->n == 0) {
        return hipSuccess;
    }
    const dim3 grid(args->rows, args->tokens);
    if (args->n > norm_narrow_n) {
        norm_kernel<norm_wide_per_thread><<<grid, threads, 0, stream>>>(*args);
    } else {
        norm_kernel<norm_per_thread><<<grid, threads, 0, stream>>>(*args);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_matvec_bf16(const uint16_t *weights, uint32_t rows, uint32_t k,
                                           const float *x, float *y, uint32_t tokens,
                                           hipStream_t stream)
{
    if (k % 8 != 0 || !aligned16(weights) || tokens > tokens_max) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || tokens == 0) {
        return hipSuccess;
    }
    if (rows < RF_QWEN4_SPLIT_ROWS) {
        launch_matvec_split(std::make_integer_sequence<unsigned, tokens_max>{}, tokens, stream,
                            weights, rows, k, x, y);
    } else {
        launch_matvec_bf16(std::make_integer_sequence<unsigned, tokens_max>{}, tokens,
                           dim3(groups_of(rows, waves_per_group)), stream, weights, rows, k, x, y);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_matvec_f32(const float *weights, uint32_t rows, uint32_t k,
                                          const float *x, float *y, uint32_t tokens,
                                          hipStream_t stream)
{
    if (k % 8 != 0 || !aligned16(weights) || tokens > tokens_max) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || tokens == 0) {
        return hipSuccess;
    }
    launch_matvec_split(std::make_integer_sequence<unsigned, tokens_max>{}, tokens, stream, weights,
                        rows, k, x, y);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_moe_matvec_q6_k(const uint8_t *weights, size_t expert_stride,
                                               uint32_t rows, uint32_t k, const int32_t *ids,
                                               uint32_t n_ids, uint32_t ids_per_x, const float *x,
                                               size_t x_stride, float *y, hipStream_t stream)
{
    if (k == 0 || k % 256 != 0 || ids_per_x == 0) {
        return hipErrorInvalidValue;
    }
    if (rows == 0 || n_ids == 0) {
        return hipSuccess;
    }
    const dim3 grid(groups_of(rows, waves_per_group), n_ids);
    moe_matvec_q6_k_kernel<<<grid, threads, 0, stream>>>(weights, expert_stride, rows, k, ids,
                                                         ids_per_x, x, x_stride, y);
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
    if (a.hc == 0 || a.n > norm_narrow_n) {
        return hipErrorInvalidValue;
    }
    if (a.n == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    hc_post_norm_kernel<<<dim3(a.hc, a.tokens), threads, 0, stream>>>(a);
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

extern "C" hipError_t rf_qwen4_ssm_conv(const float *x, size_t x_token, const float *weight,
                                        rf_qwen4_ring history, uint32_t channels, uint32_t tokens,
                                        float *out, hipStream_t stream)
{
    if (channels == 0 || tokens == 0) {
        return hipSuccess;
    }
    ssm_conv_kernel<<<groups_of(channels, threads), threads, 0, stream>>>(
        x, x_token, weight, history, channels, tokens, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ssm_gates(const float *ba, const float *dt, const float *a,
                                         uint32_t heads, uint32_t tokens, float *beta, float *g,
                                         hipStream_t stream)
{
    if (heads > threads) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || tokens == 0) {
        return hipSuccess;
    }
    ssm_gates_kernel<<<tokens, threads, 0, stream>>>(ba, dt, a, heads, beta, g);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_delta(const rf_qwen4_delta_args *args, hipStream_t stream)
{
    if (args->k_heads == 0) {
        return hipErrorInvalidValue;
    }
    if (args->v_heads == 0 || args->tokens == 0) {
        return hipSuccess;
    }
    // in memory every token's state goes to its slot, which needs more slots than tokens
    const uint32_t slots = args->state.slots > 0 ? args->state.slots : 1;
    if (args->tokens > delta_register_tokens || (slots > 1 && args->tokens >= slots)) {
        delta_kernel<true><<<args->v_heads, delta_dim, 0, stream>>>(*args);
    } else {
        delta_kernel<false><<<args->v_heads, delta_dim, 0, stream>>>(*args);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_mul_sigmoid(const float *a, const float *gate, size_t gate_stride,
                                           size_t gate_token, uint32_t rows, uint32_t n,
                                           uint32_t tokens, float *out, hipStream_t stream)
{
    const size_t total = static_cast<size_t>(rows) * n;
    if (total == 0 || tokens == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<dim3(groups_of(total, threads), tokens), threads, 0, stream>>>(
        a, gate, gate_stride, gate_token, rows, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_rope(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                                    uint32_t pos, uint32_t pos_step, uint32_t tokens, float base,
                                    hipStream_t stream)
{
    if (dims % 2 != 0 || dims > head_dim || dims > 2 * threads) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dims == 0 || tokens == 0) {
        return hipSuccess;
    }
    // on the host, as ggml computes it (powf, then the cache by repeated products)
    const float theta_scale = powf(base, -2.0f / static_cast<float>(dims));
    rope_kernel<<<dim3(heads, tokens), threads, 0, stream>>>(x, heads, head_dim, dims, pos,
                                                             pos_step, theta_scale);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_attention(const rf_qwen4_attention_args *args, hipStream_t stream)
{
    if (args->head_dim > attn_dim_max || args->head_dim % 2 != 0 || args->kv_heads == 0 ||
        args->heads % args->kv_heads != 0 || args->heads / args->kv_heads > attn_group_max ||
        args->n_kv == 0 || args->partial == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args->heads == 0 || args->tokens == 0) {
        return hipSuccess;
    }
    uint32_t spans_max = 0;
    for (uint32_t t = 0; t < args->tokens; t++) {
        const uint32_t spans = attn_spans_of(args->n_kv + t);
        spans_max = spans > spans_max ? spans : spans_max;
    }
    attention_span_kernel<<<dim3(args->kv_heads, spans_max, args->tokens), threads, 0, stream>>>(
        *args, spans_max);
    attention_combine_kernel<<<dim3(args->heads, args->tokens), threads, 0, stream>>>(*args,
                                                                                      spans_max);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_route(const float *logits, uint32_t n_expert, uint32_t n_used,
                                     uint32_t tokens, float *probs, int32_t *ids, float *weights,
                                     hipStream_t stream)
{
    if (n_expert == 0 || n_expert > threads || n_used == 0 || n_used > n_expert ||
        n_used > RF_QWEN4_ROUTE_MAX_USED) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    route_kernel<<<tokens, threads, 0, stream>>>(logits, n_expert, n_used, probs, ids, weights);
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
                                       const float *shared_gate, uint32_t n, uint32_t tokens,
                                       float *out, hipStream_t stream)
{
    if (n == 0 || tokens == 0) {
        return hipSuccess;
    }
    ffn_out_kernel<<<dim3(groups_of(n, threads), tokens), threads, 0, stream>>>(
        moe, shared, shared_gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ple_gate(const float *key, const float *query, const float *value,
                                        uint32_t n, uint32_t hc, uint32_t tokens, float *gate,
                                        float *gated, hipStream_t stream)
{
    if (n == 0 || hc == 0 || tokens == 0) {
        return hipSuccess;
    }
    ple_gate_kernel<<<dim3(hc, tokens), threads, 0, stream>>>(key, query, value, n, gate, gated);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_ple_conv(const rf_qwen4_ple_conv_args *args, hipStream_t stream)
{
    if (args->channels == 0 || args->tokens == 0) {
        return hipSuccess;
    }
    ple_conv_kernel<<<groups_of(args->channels, threads), threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_to_f16(const float *x, uint32_t n, uint16_t *out, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    to_f16_kernel<<<groups_of(n, threads), threads, 0, stream>>>(x, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_pool_mean(const uint16_t *raw, uint32_t dim, uint32_t first,
                                         uint32_t n_blocks, float *out, hipStream_t stream)
{
    if (dim > threads) {
        return hipErrorInvalidValue;
    }
    if (dim == 0 || n_blocks == 0) {
        return hipSuccess;
    }
    pool_mean_kernel<<<n_blocks, threads, 0, stream>>>(raw, dim, first, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_score(const rf_qwen4_index_args *args, hipStream_t stream)
{
    if (args->dim > threads || static_cast<size_t>(args->heads) * args->dim > index_q_max) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_vis = (args->pos + args->tokens) / RF_QWEN4_KPOOL; // the last token's
    if (args->tokens == 0 || n_vis == 0) {
        return hipSuccess;
    }
    index_score_kernel<<<dim3(groups_of(n_vis, threads), args->tokens), threads, 0, stream>>>(
        *args);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_select(const float *score, uint32_t pos, uint32_t tokens,
                                            uint32_t top, size_t stride, uint8_t *pick,
                                            hipStream_t stream)
{
    if (top == 0) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    index_select_kernel<<<tokens, select_threads, 0, stream>>>(score, pos, top, stride, pick);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_router(const float *router, uint32_t rows,
                                      const float *shared_router, uint32_t k, const float *x,
                                      uint32_t tokens, float *logits, float *shared_logit,
                                      hipStream_t stream)
{
    if (k % 8 != 0 || tokens > tokens_max || !aligned16(router) || !aligned16(shared_router) ||
        !aligned16(x) || rows == 0) {
        return hipErrorInvalidValue;
    }
    if (k == 0 || tokens == 0) {
        return hipSuccess;
    }
    launch_matvec_split(std::make_integer_sequence<unsigned, tokens_max>{}, tokens, stream, router,
                        rows, k, x, logits, shared_router, shared_logit);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_down_q6_k(const rf_qwen4_down_args *args, hipStream_t stream)
{
    const rf_qwen4_down_args &a = *args;
    if (a.k == 0 || a.k % 256 != 0 || a.shared == nullptr) {
        return hipErrorInvalidValue;
    }
    if (a.rows == 0 || a.n_ids + a.tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(groups_of(a.rows, waves_per_group), a.n_ids + a.tokens);
    down_q6_k_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_moe_out(const float *picks, const float *weights, uint32_t n_used,
                                       const float *shared, const float *shared_gate, uint32_t n,
                                       uint32_t tokens, float *out, hipStream_t stream)
{
    if (n_used == 0) {
        return hipErrorInvalidValue;
    }
    if (n == 0 || tokens == 0) {
        return hipSuccess;
    }
    moe_out_kernel<<<dim3(groups_of(n, threads), tokens), threads, 0, stream>>>(
        picks, weights, n_used, shared, shared_gate, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_top_prob(const float *logits, uint32_t n, int32_t *pick, float *p,
                                        hipStream_t stream)
{
    top_prob_kernel<<<1, top_threads, 0, stream>>>(logits, n, pick, p);
    return hipGetLastError();
}

// The Qwen4 kernels (rf_qwen4_ops.h) but the hyper-connections, DeltaNet and decode attention
// (qwen4_hc.hip, qwen4_deltanet.hip, qwen4_attention.hip): the norms, the BF16 and Q6_K
// products, the router and experts' sums, the PLE and the drafter's pick.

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

// --- Products --------------------------------------------------------------------------------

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

// --- The drafter's pick ----------------------------------------------------------------------

// rf_qwen4_top_prob: top_groups workgroups each take a stretch of the logits, a thread every
// threads-th of it, and leave their part; one more workgroup merges the parts.
constexpr unsigned top_groups = RF_QWEN4_TOP_PROB_SCRATCH / 3;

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

static_assert(sizeof(top_sum) == 3 * sizeof(float));

// The workgroup's threads' parts into one (part: one a thread, `count` of them a power of 2).
__device__ top_sum merge_all(top_sum *part, unsigned count)
{
    __syncthreads();
    for (unsigned half = count / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            part[threadIdx.x] = merge(part[threadIdx.x], part[threadIdx.x + half]);
        }
        __syncthreads();
    }
    return part[0];
}

__global__ __launch_bounds__(threads) void top_part_kernel(const float *logits, uint32_t n,
                                                           uint32_t stretch, top_sum *parts)
{
    __shared__ top_sum part[threads];
    const uint32_t from = blockIdx.x * stretch;
    const uint32_t to = from + stretch < n ? from + stretch : n;
    top_sum mine{0.0f, 0.0f, 0};
    for (uint32_t i = from + threadIdx.x; i < to; i += threads) {
        const float v = logits[i];
        if (!(v == v)) {
            continue; // NaN
        }
        mine = merge(mine, top_sum{v, 1.0f, i});
    }
    part[threadIdx.x] = mine;
    const top_sum all = merge_all(part, threads);
    if (threadIdx.x == 0) {
        parts[blockIdx.x] = all;
    }
}

__global__ __launch_bounds__(top_groups) void top_prob_kernel(const top_sum *parts, int32_t *pick,
                                                              float *p)
{
    __shared__ top_sum part[top_groups];
    part[threadIdx.x] = parts[threadIdx.x];
    const top_sum all = merge_all(part, top_groups);
    if (threadIdx.x == 0) {
        *pick = all.sum > 0.0f ? static_cast<int32_t>(all.index) : -1;
        *p = all.sum > 0.0f ? 1.0f / all.sum : 0.0f;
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
    const size_t rows = static_cast<size_t>(args->rows) * args->tokens;
    if (args->n <= threads && rows >= norm_rows_from) {
        norm_rows_kernel<<<groups_of(rows, waves_per_group), threads, 0, stream>>>(*args);
        return hipGetLastError();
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

namespace
{

// rf_qwen4_router for weights of either type: the same kernel but for how it loads them.
template <typename W>
hipError_t launch_router(const W *router, uint32_t rows, const W *shared_router, uint32_t k,
                         const float *x, uint32_t tokens, float *logits, float *shared_logit,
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

} // namespace

extern "C" hipError_t rf_qwen4_router(const float *router, uint32_t rows,
                                      const float *shared_router, uint32_t k, const float *x,
                                      uint32_t tokens, float *logits, float *shared_logit,
                                      hipStream_t stream)
{
    return launch_router(router, rows, shared_router, k, x, tokens, logits, shared_logit, stream);
}

extern "C" hipError_t rf_qwen4_router_bf16(const uint16_t *router, uint32_t rows,
                                           const uint16_t *shared_router, uint32_t k,
                                           const float *x, uint32_t tokens, float *logits,
                                           float *shared_logit, hipStream_t stream)
{
    return launch_router(router, rows, shared_router, k, x, tokens, logits, shared_logit, stream);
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

extern "C" hipError_t rf_qwen4_top_prob(const float *logits, uint32_t n, float *scratch,
                                        int32_t *pick, float *p, hipStream_t stream)
{
    static_assert((top_groups & (top_groups - 1)) == 0 && (threads & (threads - 1)) == 0);
    auto *parts = reinterpret_cast<top_sum *>(scratch);
    const uint32_t stretch = (n + top_groups - 1) / top_groups;
    top_part_kernel<<<top_groups, threads, 0, stream>>>(logits, n, stretch, parts);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    top_prob_kernel<<<1, top_groups, 0, stream>>>(parts, pick, p);
    return hipGetLastError();
}

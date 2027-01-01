// The NemoChonk kernels (rf_nemochonk_ops.h): the wide residual's read and write, GDP's
// convolution, delta rule and gated norm, the router and the FFNs' clamped ReLU^2 (attention
// is kernels/nemochonk_attention.hip). A launch runs a pass of one token or more; a token's
// arithmetic is the same in any pass.

#include "prim/math.h"
#include "prim/norm.h"
#include "prim/quant_blocks.h"
#include "prim/reduce.h"
#include "prim/ring.h"
#include "rf_nemochonk_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned streams = 3;

unsigned groups(uint32_t n)
{
    return (n + threads - 1) / threads;
}

// --- the wide residual -----------------------------------------------------------------------

// Value i of a read of the streams: its weighted sum, as ggml adds it.
__device__ float stream_sum(const float *in, const float *weights, size_t i)
{
#pragma clang fp contract(off)
    float sum = weights[0] * in[i * streams];
    for (unsigned s = 1; s < streams; s++) {
        sum = fmaf(weights[s], in[i * streams + s], sum);
    }
    return sum;
}

struct reads {
    rf_nemochonk_read read[RF_NEMOCHONK_READS_MAX];
};

// Workgroup (token, read): the read's sums of the token's n values, RMS-normed, as
// rms_norm_row has them (prim/norm.h).
__global__ __launch_bounds__(threads) void hc_read_norm_kernel(const float *in, uint32_t n,
                                                               float eps, reads r)
{
    const rf_nemochonk_read &read = r.read[blockIdx.y];
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    float v[norm_per_thread];
    float w[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool inside = i < n;
        v[j] = inside ? stream_sum(in, read.weights, at + i) : 0.0f;
        w[j] = inside ? read.norm[i] : 1.0f;
    }
    const float scale = norm_scale(v, n, eps);
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            read.y[at + i] = v[j] * scale * w[j];
        }
    }
}

__global__ __launch_bounds__(threads) void hc_read_norm_q3a_kernel(
    const float *__restrict__ in, uint32_t n, float eps, reads r,
    _Float16 __attribute__((ext_vector_type(2))) *__restrict__ xh, float *__restrict__ xsum)
{
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    __shared__ float xs_lds[4096];
    const rf_nemochonk_read &read = r.read[blockIdx.y];
    const size_t at = static_cast<size_t>(blockIdx.x) * n;
    float v[norm_per_thread];
    float w[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool inside = i < n;
        v[j] = inside ? stream_sum(in, read.weights, at + i) : 0.0f;
        w[j] = inside ? read.norm[i] : 1.0f;
    }
    const float scale = norm_scale(v, n, eps);
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < n) {
            const float out_v = v[j] * scale * w[j];
            read.y[at + i] = out_v;
            if (blockIdx.y == 0U) {
                xs_lds[i] = out_v;
            }
        }
    }
    if (blockIdx.y != 0U) {
        return;
    }
    __syncthreads();
    const uint32_t n_pairs = n >> 1;
    const h2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
    for (uint32_t pair = threadIdx.x; pair < n_pairs; pair += threads) {
        const h2 hv = {static_cast<_Float16>(xs_lds[static_cast<size_t>(pair) * 2U]),
                       static_cast<_Float16>(xs_lds[static_cast<size_t>(pair) * 2U + 1U])};
        xh[static_cast<size_t>(blockIdx.x) * n_pairs + pair] = hv;
        float xs = __builtin_amdgcn_fdot2(ones, hv, 0.0f, false);
        for (unsigned off = 8U; off > 0U; off >>= 1) {
            xs += __shfl_xor(xs, static_cast<int>(off), 16);
        }
        if ((pair & 15U) == 0U) {
            xsum[static_cast<size_t>(blockIdx.x) * (n >> 5) + (pair >> 4)] = xs;
        }
    }
}

__global__ void hc_write_kernel(float *io, const uint16_t *mix, const float *write,
                                const float *update, uint32_t n)
{
#pragma clang fp contract(off)
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    float s[streams];
    for (unsigned c = 0; c < streams; c++) {
        s[c] = io[i * streams + c];
    }
    for (unsigned r = 0; r < streams; r++) {
        double sum = 0.0;
        for (unsigned c = 0; c < streams; c++) {
            sum += static_cast<double>(half_bits_to_float(mix[r * streams + c]) * s[c]);
        }
        io[i * streams + r] = static_cast<float>(sum) + write[r] * update[i];
    }
}

// --- GDP -------------------------------------------------------------------------------------

constexpr unsigned conv_chunk = 64;

// Thread c: channel c, through a chunk of up to conv_chunk tokens in order. When WriteRing is
// true (single-chunk passes or rings with more slots than tokens), updates the ring per token;
// multi-chunk passes with tokens >= slots write the final history in conv_save_kernel so chunk 0
// never races on history.from.
template <bool WriteRing>
__global__ void conv_kernel(const float *x, const float *weight, rf_ring history, uint32_t channels,
                            uint32_t tokens, float *out)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const uint32_t t0 = blockIdx.y * conv_chunk;
    const uint32_t t1 = min(t0 + conv_chunk, tokens);
    const float *h = ring_at(history, history.from, c * 3);
    float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned j = 0; j < 3; j++) {
        static_assert(conv_chunk >= 3);
        w[j] = t0 > 0 ? x[static_cast<size_t>(t0 + j - 3) * channels + c] : h[j];
    }
    for (uint32_t t = t0; t < t1; t++) {
        const size_t at = static_cast<size_t>(t) * channels + c;
        w[3] = x[at];
        float sum = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            sum += weight[c * 4 + j] * w[j];
        }
        out[at] = silu(sum);
        w[0] = w[1];
        w[1] = w[2];
        w[2] = w[3];
        if constexpr (WriteRing) {
            if (ring_keeps(history, t, tokens)) {
                float *kept = ring_at(history, history.from + 1 + t, c * 3);
                kept[0] = w[0];
                kept[1] = w[1];
                kept[2] = w[2];
            }
        }
    }
}

// Writes the final 3-tap history after a multi-chunk conv pass (tokens > conv_chunk >= 3).
__global__ void conv_save_kernel(const float *x, rf_ring history, uint32_t channels,
                                 uint32_t tokens)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (c >= channels) {
        return;
    }
    float *kept = ring_at(history, history.from + tokens, c * 3);
    kept[0] = x[static_cast<size_t>(tokens - 3) * channels + c];
    kept[1] = x[static_cast<size_t>(tokens - 2) * channels + c];
    kept[2] = x[static_cast<size_t>(tokens - 1) * channels + c];
}

// Tree conv for up to RF_BATCH_MAX nodes in topological order: node t reads its parent's 3-tap
// history (history.from for root t=0, history.from + 1 + parent[t] for t > 0) and writes its own
// updated 3-tap history to history.from + 1 + t.
__global__ void conv_tree_kernel(const float *x, const float *weight, rf_ring history,
                                 uint32_t channels, uint32_t tokens, rf_nemochonk_tree tree,
                                 float *out)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float *h0 = ring_at(history, history.from, c * 3);
    float w[4] = {h0[0], h0[1], h0[2], 0.0f};
    int8_t prev_node = -1;
    for (uint32_t t = 0; t < tokens; t++) {
        const int8_t p = tree.parent[t];
        if (p != prev_node) {
            const float *hp =
                ring_at(history,
                        p < 0 ? history.from : history.from + 1U + static_cast<uint32_t>(p), c * 3);
            w[0] = hp[0];
            w[1] = hp[1];
            w[2] = hp[2];
        }
        const size_t at = static_cast<size_t>(t) * channels + c;
        w[3] = x[at];
        float sum = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            sum += weight[c * 4 + j] * w[j];
        }
        out[at] = silu(sum);
        w[0] = w[1];
        w[1] = w[2];
        w[2] = w[3];
        float *kept = ring_at(history, history.from + 1U + t, c * 3);
        kept[0] = w[0];
        kept[1] = w[1];
        kept[2] = w[2];
        prev_node = static_cast<int8_t>(t);
    }
}

__device__ float softplus(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

constexpr unsigned delta_dim = RF_NEMOCHONK_DELTA_DIM;
constexpr unsigned delta_value = RF_NEMOCHONK_DELTA_VALUE;
constexpr unsigned delta_steps = RF_NEMOCHONK_DELTA_STEPS;
// Workgroup (head h, column group g), thread (part p, lane c): column g * wave + c of the head's
// state, rows p * delta_rows to (p + 1) * delta_rows, kept in registers through the pass's
// tokens, three updates each. A wave is a part: its lanes read adjacent columns.
constexpr unsigned delta_parts = 4;
constexpr unsigned delta_rows = delta_dim / delta_parts;
constexpr unsigned delta_threads = delta_parts * wave;
static_assert(delta_threads == delta_dim && delta_value % wave == 0);

struct delta_lds {
    float qk[1 + delta_steps][delta_dim];
    pair_sum partial[delta_parts][1 + delta_steps];
    float sk_sums[delta_steps][delta_parts][wave];
    float o_sums[delta_parts][wave];
};

struct delta_in {
    float v[1 + delta_steps];
    float val[delta_steps];
    float beta[delta_steps];
    float alpha;
};

__device__ delta_in delta_load(const float *mixed, const float *alpha, const float *beta,
                               uint32_t heads, unsigned h, unsigned j)
{
    const unsigned i = threadIdx.x;
    const size_t head_dim = static_cast<size_t>(heads) * delta_dim;
    const size_t values = head_dim * (1 + delta_steps);
    delta_in in;
    in.v[0] = mixed[static_cast<size_t>(h) * delta_dim + i];
#pragma unroll
    for (unsigned s = 0; s < delta_steps; s++) {
        in.v[1 + s] = mixed[head_dim * (1 + s) + static_cast<size_t>(h) * delta_dim + i];
        in.val[s] = mixed[values + (static_cast<size_t>(s) * heads + h) * delta_value + j];
        in.beta[s] = beta[static_cast<size_t>(s) * heads + h];
    }
    in.alpha = alpha[h];
    return in;
}

// The vectors' L2 norms from prefetched values into LDS: thread i holds element i of each.
__device__ void delta_normalize(const float (&v)[1 + delta_steps], delta_lds &lds)
{
#pragma clang fp contract(off)
    const unsigned i = threadIdx.x;
    pair_sum sums[1 + delta_steps];
#pragma unroll
    for (unsigned s = 0; s < 1 + delta_steps; s++) {
        sums[s] = add_square(pair_sum{}, v[s]);
    }
    wave_sum_each(sums);
    if (i % wave == 0) {
#pragma unroll
        for (unsigned s = 0; s < 1 + delta_steps; s++) {
            lds.partial[i / wave][s] = sums[s];
        }
    }
    __syncthreads();
    const float eps = 1e-6f / static_cast<float>(delta_dim);
    const float unit = 1.0f / sqrtf(static_cast<float>(delta_dim));
#pragma unroll
    for (unsigned s = 0; s < 1 + delta_steps; s++) {
        pair_sum total{};
#pragma unroll
        for (unsigned p = 0; p < delta_parts; p++) {
            total = total + lds.partial[p][s];
        }
        const float scale = 1.0f / sqrtf(divide(total, static_cast<float>(delta_dim)) + eps);
        lds.qk[s][i] = v[s] * scale * unit;
    }
    __syncthreads();
}

// A column's sum over its rows into a dedicated LDS table (one barrier per reduction).
__device__ float delta_column_sum(float partial_sum, float (&sums)[delta_parts][wave])
{
    const unsigned c = threadIdx.x % wave;
    sums[threadIdx.x / wave][c] = partial_sum;
    __syncthreads();
    float sum = sums[0][c];
#pragma unroll
    for (unsigned p = 1; p < delta_parts; p++) {
        sum += sums[p][c];
    }
    return sum;
}

// One token's three updates of a thread's rows s of its column j, and its share of out.
__device__ void delta_token(const delta_in &in, const float *dt_bias, const float *a, unsigned j,
                            float (&s)[delta_rows], float *out, delta_lds &lds)
{
#pragma clang fp contract(off)
    const unsigned h = blockIdx.x;
    const unsigned p = threadIdx.x / wave;
    const float g = softplus(in.alpha + dt_bias[h]) * a[h];
    const float decay = expf(g);
#pragma unroll
    for (unsigned step = 0; step < delta_steps; step++) {
        const float *k = lds.qk[1 + step] + static_cast<size_t>(p) * delta_rows;
        float dot = 0.0f;
        if (step == 0) {
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                s[r] *= decay;
                dot = fmaf(s[r], k[r], dot);
            }
        } else {
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                dot = fmaf(s[r], k[r], dot);
            }
        }
        const float sum = delta_column_sum(dot, lds.sk_sums[step]);
        const float d = (in.val[step] - sum) * sigmoid(in.beta[step]);
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] = fmaf(k[r], d, s[r]);
        }
    }
    const float *q = lds.qk[0] + static_cast<size_t>(p) * delta_rows;
    float dot = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        dot = fmaf(s[r], q[r], dot);
    }
    const float sum = delta_column_sum(dot, lds.o_sums);
    if (p == 0) {
        out[static_cast<size_t>(h) * delta_value + j] =
            sum * (1.0f / sqrtf(static_cast<float>(delta_dim)));
    }
}

template <bool PerTokenKeep>
__global__ void __launch_bounds__(delta_threads)
    delta_kernel(const float *mixed, const float *alpha, const float *beta, size_t gate_token,
                 const float *dt_bias, const float *a, uint32_t heads, uint32_t tokens,
                 rf_ring state, float *out)
{
    __shared__ delta_lds lds;
    const unsigned h = blockIdx.x;
    const unsigned p = threadIdx.x / wave;
    const unsigned j = blockIdx.y * wave + threadIdx.x % wave;
    // the thread's rows of its column, in a slot
    const size_t column = static_cast<size_t>(h) * delta_dim * delta_value +
                          static_cast<size_t>(p) * delta_rows * delta_value + j;
    float s[delta_rows];
    const float *from = ring_at(state, state.from, column);
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        s[r] = from[static_cast<size_t>(r) * delta_value];
    }
    const size_t mixed_token =
        static_cast<size_t>(heads) * (delta_dim * (1 + delta_steps) + delta_steps * delta_value);
    const size_t out_token = static_cast<size_t>(heads) * delta_value;
    delta_in next = delta_load(mixed, alpha, beta, heads, h, j);
    for (uint32_t t = 0; t < tokens; t++) {
        const delta_in in = next;
        delta_normalize(in.v, lds);
        if (t + 1 < tokens) {
            next = delta_load(mixed + (t + 1) * mixed_token, alpha + (t + 1) * gate_token,
                              beta + (t + 1) * gate_token, heads, h, j);
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
        }
        delta_token(in, dt_bias, a, j, s, out + t * out_token, lds);
        if constexpr (PerTokenKeep) {
            float *kept = ring_at(state, state.from + 1 + t, column);
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                kept[static_cast<size_t>(r) * delta_value] = s[r];
            }
        }
    }
    if constexpr (!PerTokenKeep) {
        float *kept = ring_at(state, state.from + tokens, column);
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            kept[static_cast<size_t>(r) * delta_value] = s[r];
        }
    }
}

// Prefill GDP recurrence: 1 workgroup = 2 waves (64 threads) = 16 value columns, 4 lanes per
// value column (32 keys/lane in registers, matching delta_kernel's exact 4-part split and
// reduction order bit for bit!). Stages 8 tokens of normalized q/k/v in LDS (2 barriers per 8
// tokens instead of 48) and reduces every dot product across its 4 lanes via wave shuffles.
constexpr unsigned dp_stage = 8;
constexpr unsigned dp_cols_per_wave = 8;
constexpr unsigned dp_k_lanes = 4;
constexpr unsigned dp_k_per_lane = delta_dim / dp_k_lanes; // 32 (matches delta_rows)
constexpr unsigned dp_waves = 2;
constexpr unsigned dp_threads = dp_waves * wave;                // 64
constexpr unsigned dp_block_cols = dp_waves * dp_cols_per_wave; // 16
static_assert(dp_cols_per_wave * dp_k_lanes == wave && delta_value % dp_block_cols == 0 &&
              dp_k_per_lane == delta_rows);

struct delta_prefill_lds {
    float qk[dp_stage][1 + delta_steps][delta_dim];
    float val[dp_stage][delta_steps][dp_block_cols];
    float beta[dp_stage][delta_steps];
    float decay[dp_stage];
};

// Exact left-to-right 4-part sum matching delta_column_sum: ((p0 + p1) + p2) + p3.
__device__ __forceinline__ float dp_reduce4_exact(float v, unsigned lane)
{
    const int base = static_cast<int>(lane & ~3U);
    const float p0 = __shfl(v, base + 0, static_cast<int>(wave));
    const float p1 = __shfl(v, base + 1, static_cast<int>(wave));
    const float p2 = __shfl(v, base + 2, static_cast<int>(wave));
    const float p3 = __shfl(v, base + 3, static_cast<int>(wave));
    return ((p0 + p1) + p2) + p3;
}

__device__ __forceinline__ void dp_norm_vec(const float *__restrict__ src, unsigned lane, float eps,
                                            float unit, float *__restrict__ dst)
{
#pragma clang fp contract(off)
    float v[dp_k_lanes];
    pair_sum parts[dp_k_lanes];
#pragma unroll
    for (unsigned p = 0; p < dp_k_lanes; p++) {
        v[p] = src[p * wave + lane];
        parts[p] = add_square(pair_sum{}, v[p]);
    }
    wave_sum_each(parts);
    pair_sum total{};
#pragma unroll
    for (unsigned p = 0; p < dp_k_lanes; p++) {
        total = total + parts[p];
    }
    const float scale = 1.0f / sqrtf(divide(total, static_cast<float>(delta_dim)) + eps);
#pragma unroll
    for (unsigned p = 0; p < dp_k_lanes; p++) {
        dst[p * wave + lane] = v[p] * scale * unit;
    }
}

__device__ __forceinline__ void dp_stage_chunk(delta_prefill_lds &lds,
                                               const float *__restrict__ mixed,
                                               const float *__restrict__ alpha,
                                               const float *__restrict__ beta, size_t gate_token,
                                               uint32_t heads, unsigned h, unsigned col_base,
                                               uint32_t t0, uint32_t tn, float dt_b, float ah)
{
#pragma clang fp contract(off)
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const size_t head_dim = static_cast<size_t>(heads) * delta_dim;
    const size_t values_off = head_dim * (1 + delta_steps);
    const size_t mixed_token = values_off + static_cast<size_t>(heads) * delta_steps * delta_value;
    const float eps = 1e-6f / static_cast<float>(delta_dim);
    const float unit = 1.0f / sqrtf(static_cast<float>(delta_dim));

    for (uint32_t st = w; st < tn; st += dp_waves) {
        const float *mt = mixed + static_cast<size_t>(t0 + st) * mixed_token;
#pragma unroll
        for (unsigned vi = 0; vi < 1 + delta_steps; vi++) {
            const float *src = mt + vi * head_dim + static_cast<size_t>(h) * delta_dim;
            dp_norm_vec(src, lane, eps, unit, lds.qk[st][vi]);
        }
        if (lane < dp_block_cols) {
#pragma unroll
            for (unsigned step = 0; step < delta_steps; step++) {
                lds.val[st][step][lane] =
                    mt[values_off + (static_cast<size_t>(step) * heads + h) * delta_value +
                       col_base + lane];
            }
        }
        if (lane == 0U) {
            const size_t g_at = static_cast<size_t>(t0 + st) * gate_token;
            lds.decay[st] = expf(softplus(alpha[g_at + h] + dt_b) * ah);
#pragma unroll
            for (unsigned step = 0; step < delta_steps; step++) {
                lds.beta[st][step] = sigmoid(beta[g_at + static_cast<size_t>(step) * heads + h]);
            }
        }
    }
}

__device__ __forceinline__ float dp_step_token(const delta_prefill_lds &lds, uint32_t st,
                                               unsigned k0, unsigned col_local, unsigned lane,
                                               float (&s)[dp_k_per_lane])
{
#pragma clang fp contract(off)
    const float dec = lds.decay[st];
#pragma unroll
    for (unsigned step = 0; step < delta_steps; step++) {
        const float *kp = &lds.qk[st][1 + step][k0];
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < dp_k_per_lane; r++) {
            if (step == 0U) {
                s[r] *= dec;
            }
            dot = fmaf(s[r], kp[r], dot);
        }
        const float sum = dp_reduce4_exact(dot, lane);
        const float d = (lds.val[st][step][col_local] - sum) * lds.beta[st][step];
#pragma unroll
        for (unsigned r = 0; r < dp_k_per_lane; r++) {
            s[r] = fmaf(kp[r], d, s[r]);
        }
    }
    const float *qp = &lds.qk[st][0][k0];
    float odot = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < dp_k_per_lane; r++) {
        odot = fmaf(s[r], qp[r], odot);
    }
    return dp_reduce4_exact(odot, lane);
}

__global__ void __launch_bounds__(dp_threads)
    delta_prefill_kernel(const float *__restrict__ mixed, const float *__restrict__ alpha,
                         const float *__restrict__ beta, size_t gate_token,
                         const float *__restrict__ dt_bias, const float *__restrict__ a,
                         uint32_t heads, uint32_t tokens, rf_ring state, float *__restrict__ out)
{
#pragma clang fp contract(off)
    __shared__ delta_prefill_lds lds;
    const unsigned h = blockIdx.x;
    const unsigned col_base = blockIdx.y * dp_block_cols;
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const unsigned col_local = w * dp_cols_per_wave + lane / dp_k_lanes;
    const unsigned k_lane = lane % dp_k_lanes;
    const unsigned k0 = k_lane * dp_k_per_lane;
    const unsigned j = col_base + col_local;

    const size_t state_col = static_cast<size_t>(h) * delta_dim * delta_value +
                             static_cast<size_t>(k0) * delta_value + j;
    float s[dp_k_per_lane];
    const float *from = ring_at(state, state.from, state_col);
#pragma unroll
    for (unsigned r = 0; r < dp_k_per_lane; r++) {
        s[r] = from[static_cast<size_t>(r) * delta_value];
    }

    const size_t out_token = static_cast<size_t>(heads) * delta_value;
    const float unit = 1.0f / sqrtf(static_cast<float>(delta_dim));
    const float dt_b = dt_bias[h];
    const float ah = a[h];

    for (uint32_t t0 = 0; t0 < tokens; t0 += dp_stage) {
        const uint32_t tn = min(dp_stage, tokens - t0);
        dp_stage_chunk(lds, mixed, alpha, beta, gate_token, heads, h, col_base, t0, tn, dt_b, ah);
        __syncthreads();

        for (uint32_t st = 0; st < tn; st++) {
            const float osum = dp_step_token(lds, st, k0, col_local, lane, s);
            if (k_lane == 0U) {
                out[static_cast<size_t>(t0 + st) * out_token +
                    static_cast<size_t>(h) * delta_value + j] = osum * unit;
            }
        }
        __syncthreads();
    }
    float *kept = ring_at(state, state.from + tokens, state_col);
#pragma unroll
    for (unsigned r = 0; r < dp_k_per_lane; r++) {
        kept[static_cast<size_t>(r) * delta_value] = s[r];
    }
}

bool valid_tree(const rf_nemochonk_tree *tree, uint32_t tokens)
{
    if (tree == nullptr || tree->first != 0 || tokens == 0 || tokens > RF_BATCH_MAX ||
        tree->parent[0] != -1) {
        return false;
    }
    for (uint32_t t = 1; t < tokens; t++) {
        if (tree->parent[t] < 0 || static_cast<uint32_t>(tree->parent[t]) >= t) {
            return false;
        }
    }
    return true;
}

// Workgroup t heads + h: token t's head h.
__global__ void gate_norm_kernel(float *x, const float *gate, const float *weight, uint32_t heads,
                                 uint32_t dim, float eps)
{
#pragma clang fp contract(off)
    const unsigned d = threadIdx.x;
    const size_t at = static_cast<size_t>(blockIdx.x) * dim + d;
    const size_t w = static_cast<size_t>(blockIdx.x % heads) * dim + d;
    float y = 0.0f;
    pair_sum sum[1] = {};
    if (d < dim) {
        y = x[at] * silu(gate[at]);
        sum[0] = add_square(sum[0], y);
    }
    group_sum_each<1>(sum);
    const float scale = 1.0f / sqrtf(divide(sum[0], static_cast<float>(dim)) + eps);
    if (d < dim) {
        x[at] = y * scale * weight[w];
    }
}

// --- the router ------------------------------------------------------------------------------

// A selection value and its expert as one key: the larger value first, then the lower index.
__device__ __forceinline__ uint64_t route_key(float value, unsigned expert)
{
    return static_cast<uint64_t>(order_key(value)) << 32U | (0xFFFFFFFFU - expert);
}

__device__ __forceinline__ uint64_t wave_max_u64(uint64_t v)
{
    for (unsigned off = wave / 2U; off > 0U; off >>= 1) {
        const auto lo = static_cast<uint32_t>(v);
        const auto hi = static_cast<uint32_t>(v >> 32U);
        const auto olo = static_cast<uint32_t>(
            __shfl_xor(static_cast<int>(lo), static_cast<int>(off), static_cast<int>(wave)));
        const auto ohi = static_cast<uint32_t>(
            __shfl_xor(static_cast<int>(hi), static_cast<int>(off), static_cast<int>(wave)));
        const uint64_t other = (static_cast<uint64_t>(ohi) << 32U) | olo;
        v = other > v ? other : v;
    }
    return v;
}

__device__ __forceinline__ void route_write_weights(const float *probs, const int32_t *ids,
                                                    uint32_t used, float scale, float *weights)
{
#pragma clang fp contract(off)
    double sum = 0.0;
    for (uint32_t i = 0U; i < used; i++) {
        sum += static_cast<double>(probs[ids[i]]);
    }
    const float total = fmaxf(static_cast<float>(sum), 6.103515625e-5f);
    for (uint32_t i = 0U; i < used; i++) {
        weights[i] = probs[ids[i]] / total * scale;
    }
}

template <unsigned PerLane>
__device__ __forceinline__ void
route_wave_token(const float *logits, const float *bias, uint32_t experts, uint32_t used,
                 bool bias_on_logits, float scale, float *probs, int32_t *ids, float *weights,
                 int32_t *s_ids, unsigned lane)
{
    uint64_t keys[PerLane];
#pragma unroll
    for (unsigned n = 0U; n < PerLane; n++) {
        const unsigned e = n * wave + lane;
        keys[n] = 0ULL;
        if (e < experts) {
            const float p = sigmoid(logits[e]);
            probs[e] = p;
            keys[n] = route_key((bias_on_logits ? logits[e] : p) + bias[e], e);
        }
    }
    for (uint32_t i = 0U; i < used; i++) {
        uint64_t best = 0ULL;
#pragma unroll
        for (unsigned n = 0U; n < PerLane; n++) {
            best = keys[n] > best ? keys[n] : best;
        }
        best = wave_max_u64(best);
        const auto expert = static_cast<int32_t>(0xFFFFFFFFU - static_cast<uint32_t>(best));
        if (lane == 0U) {
            ids[i] = expert;
            if (s_ids != nullptr) {
                s_ids[i] = expert;
            }
        }
#pragma unroll
        for (unsigned n = 0U; n < PerLane; n++) {
            if (keys[n] == best) {
                keys[n] = 0ULL;
            }
        }
    }
    if (weights != nullptr && lane == 0U) {
        route_write_weights(probs, ids, used, scale, weights);
    }
}

// One wave per token: zero __syncthreads() barriers for all expert counts <= 1024.
template <unsigned PerLane>
__global__ __launch_bounds__(wave) void route_wave_kernel(const float *logits, const float *bias,
                                                          uint32_t experts, uint32_t used,
                                                          bool bias_on_logits, float scale,
                                                          float *probs, int32_t *ids,
                                                          float *weights)
{
    const size_t tok = blockIdx.x;
    route_wave_token<PerLane>(logits + tok * experts, bias, experts, used, bias_on_logits, scale,
                              probs + tok * experts, ids + tok * used,
                              weights != nullptr ? weights + tok * used : nullptr, nullptr,
                              threadIdx.x);
}

__device__ __forceinline__ void group_shared_ids(const int32_t *id, uint32_t n, uint64_t firsts[3],
                                                 rf_nemochonk_moe_groups *groups)
{
    const unsigned p = threadIdx.x;
    uint64_t same[3] = {0ULL, 0ULL, 0ULL};
    bool first = false;
    if (p < n) {
        const int32_t mine = id[p];
        for (uint32_t q = 0U; q < n; q++) {
            if (id[q] == mine) {
                same[q >> 6U] |= 1ULL << (q & 63U);
            }
        }
        const unsigned w = p >> 6U;
        const uint64_t below = (1ULL << (p & 63U)) - 1ULL;
        first = (same[w] & below) == 0ULL && (w == 0U || same[0] == 0ULL) &&
                (w < 2U || same[1] == 0ULL);
        if (first) {
            atomicOr(reinterpret_cast<unsigned long long *>(&firsts[w]), 1ULL << (p & 63U));
        }
    }
    __syncthreads();
    if (first) {
        const unsigned w = p >> 6U;
        const uint64_t below = (1ULL << (p & 63U)) - 1ULL;
        unsigned u = __popcll(firsts[w] & below);
        if (w >= 1U) {
            u += __popcll(firsts[0]);
        }
        if (w == 2U) {
            u += __popcll(firsts[1]);
        }
        groups->expert[u] = id[p];
        groups->members[u][0] = same[0];
        groups->members[u][1] = same[1];
        groups->members[u][2] = same[2];
    }
    if (p == 0U) {
        groups->count = __popcll(firsts[0]) + __popcll(firsts[1]) + __popcll(firsts[2]);
    }
}

template <unsigned PerLane>
__global__ __launch_bounds__(RF_NEMOCHONK_BATCH_MAX *wave) void route_group_kernel(
    const float *logits, const float *bias, uint32_t experts, uint32_t used, bool bias_on_logits,
    uint32_t tokens, float scale, float *probs, int32_t *ids, float *weights,
    rf_nemochonk_moe_groups *groups)
{
    __shared__ int32_t s_ids[RF_NEMOCHONK_MOE_MAX_PICKS];
    __shared__ uint64_t firsts[3];
    const unsigned tid = threadIdx.x;
    if (tid < 3U) {
        firsts[tid] = 0ULL;
    }
    const unsigned tok = tid / wave;
    const unsigned lane = tid % wave;
    if (tok < tokens) {
        route_wave_token<PerLane>(
            logits + static_cast<size_t>(tok) * experts, bias, experts, used, bias_on_logits, scale,
            probs + static_cast<size_t>(tok) * experts, ids + static_cast<size_t>(tok) * used,
            weights != nullptr ? weights + static_cast<size_t>(tok) * used : nullptr,
            s_ids + static_cast<size_t>(tok) * used, lane);
    }
    __syncthreads();
    group_shared_ids(s_ids, tokens * used, firsts, groups);
}

__global__ __launch_bounds__(threads) void moe_weighted_sum_norm_kernel(
    const float *__restrict__ picked, const float *__restrict__ expert_weights,
    const float *__restrict__ norm_weight, uint32_t n_used, uint32_t rows, float eps,
    float *__restrict__ out)
{
    const size_t t = blockIdx.x;
    const float *picks = picked + t * n_used * rows;
    const float *ew = expert_weights + t * n_used;
    float v[norm_per_thread];
    float w[norm_per_thread];
#pragma unroll
    for (unsigned j = 0U; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        const bool inside = i < rows;
        v[j] = inside ? weighted_row(picks, ew, n_used, rows, i) : 0.0f;
        w[j] = inside ? norm_weight[i] : 1.0f;
    }
    const float scale = norm_scale(v, rows, eps);
    float *dst = out + t * rows;
#pragma unroll
    for (unsigned j = 0U; j < norm_per_thread; j++) {
        const unsigned i = threadIdx.x + j * threads;
        if (i < rows) {
            dst[i] = v[j] * scale * w[j];
        }
    }
}

__device__ float clamped_relu2(float x, float limit)
{
#pragma clang fp contract(off)
    float y = tanhf(x * (1.0f / limit)) * limit;
    y = y > 0.0f ? y : 0.0f;
    return y * y;
}

__global__ void relu2_kernel(float *x, uint32_t n, float limit)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    x[i] = clamped_relu2(x[i], limit);
}

// --- Fused Q8_0 + ReLU^2 and MoE tail --------------------------------------------------------

constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;
constexpr unsigned q8_lanes_per_block = 8;
constexpr unsigned q8_waves = 4; // 128 threads/WG -> high occupancy across 3072/4096 rows
constexpr unsigned q8_threads = q8_waves * wave;
constexpr unsigned q8_relu2_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 2, 2, 2, 2, 2, 2, 2, 2};
constexpr unsigned q8_tail_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 4, 4, 4, 4, 3, 3, 3, 3};
template <unsigned T> constexpr unsigned q8_relu2_rows = q8_relu2_rows_by_tokens[T];
template <unsigned T> constexpr unsigned q8_tail_rows = q8_tail_rows_by_tokens[T];

template <unsigned T, unsigned R>
__device__ __forceinline__ void q8_0_accum(const uint8_t *__restrict__ w, uint32_t first,
                                           uint32_t rows, uint32_t k, const float *__restrict__ x,
                                           size_t x_stride, unsigned lane, float (&acc)[R][T])
{
    const uint32_t blocks = k / q8_block;
    const uint8_t *wr[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row = first + r * q8_waves < rows ? first + r * q8_waves : first;
        wr[r] = w + static_cast<size_t>(row) * blocks * q8_bytes;
    }
    const unsigned sub = lane % q8_lanes_per_block;
    for (uint32_t b = lane / q8_lanes_per_block; b < blocks; b += wave / q8_lanes_per_block) {
        float d[R];
        float wv[R][4];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const uint8_t *blk = wr[r] + static_cast<size_t>(b) * q8_bytes;
            d[r] = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
            const auto *qs =
                reinterpret_cast<const uint16_t *>(blk + 2 + static_cast<size_t>(4) * sub);
            const uint16_t q01 = qs[0];
            const uint16_t q23 = qs[1];
            wv[r][0] = static_cast<float>(static_cast<int8_t>(q01 & 0xFFU));
            wv[r][1] = static_cast<float>(static_cast<int8_t>(q01 >> 8));
            wv[r][2] = static_cast<float>(static_cast<int8_t>(q23 & 0xFFU));
            wv[r][3] = static_cast<float>(static_cast<int8_t>(q23 >> 8));
        }
        const size_t e = static_cast<size_t>(b) * q8_block + static_cast<size_t>(4) * sub;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + t * x_stride + e);
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                acc[r][t] +=
                    d[r] * (wv[r][0] * xv.x + wv[r][1] * xv.y + wv[r][2] * xv.z + wv[r][3] * xv.w);
            }
        }
    }
}

template <unsigned T>
__global__ __launch_bounds__(q8_threads) void q8_0_relu2_kernel(
    const uint8_t *__restrict__ w, uint32_t rows, uint32_t k, const float *__restrict__ x,
    size_t x_stride, float limit, float *__restrict__ y, size_t y_stride)
{
    constexpr unsigned rows_per_wave = q8_relu2_rows<T>;
    static_assert(rows_per_wave * T <= wave);
    const unsigned lane = threadIdx.x % wave;
    const uint32_t first = blockIdx.x * q8_waves * rows_per_wave + threadIdx.x / wave;
    if (first >= rows) {
        return;
    }
    float acc[rows_per_wave][T] = {};
    q8_0_accum<T, rows_per_wave>(w, first, rows, k, x, x_stride, lane, acc);
    float my_sum = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < rows_per_wave; r++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (lane == r * T + t) {
                my_sum = sum;
            }
        }
    }
    if (lane < rows_per_wave * T) {
        const unsigned r = lane / T;
        const unsigned t = lane % T;
        const uint32_t row = first + r * q8_waves;
        if (row < rows) {
            y[t * y_stride + row] = clamped_relu2(my_sum, limit);
        }
    }
}

__device__ void hc_write_one(float *io, const uint16_t *mix, const float *write, size_t idx,
                             float update)
{
#pragma clang fp contract(off)
    float s[streams];
    for (unsigned c = 0; c < streams; c++) {
        s[c] = io[idx * streams + c];
    }
    for (unsigned r = 0; r < streams; r++) {
        double sum = 0.0;
        for (unsigned c = 0; c < streams; c++) {
            sum += static_cast<double>(half_bits_to_float(mix[r * streams + c]) * s[c]);
        }
        io[idx * streams + r] = static_cast<float>(sum) + write[r] * update;
    }
}

template <unsigned T>
__global__ __launch_bounds__(q8_threads) void moe_tail_kernel(rf_nemochonk_moe_tail_args a)
{
    constexpr unsigned rows_per_wave = q8_tail_rows<T>;
    static_assert(rows_per_wave * T <= wave);
    const unsigned lane = threadIdx.x % wave;
    const uint32_t first = blockIdx.x * q8_waves * rows_per_wave + threadIdx.x / wave;
    if (first >= a.rows) {
        return;
    }
    float acc[rows_per_wave][T] = {};
    q8_0_accum<T, rows_per_wave>(a.down_w, first, a.rows, a.down_k, a.shared_x, a.down_k, lane,
                                 acc);
    float my_sd = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < rows_per_wave; r++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sd = wave_sum(acc[r][t]);
            if (lane == r * T + t) {
                my_sd = sd;
            }
            acc[r][t] = 0.0f;
        }
    }
    q8_0_accum<T, rows_per_wave>(a.latent_w, first, a.rows, a.latent_k, a.routed_x, a.latent_k,
                                 lane, acc);
    float my_sl = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < rows_per_wave; r++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sl = wave_sum(acc[r][t]);
            if (lane == r * T + t) {
                my_sl = sl;
            }
        }
    }
    if (lane < rows_per_wave * T) {
        const unsigned r = lane / T;
        const unsigned t = lane % T;
        const uint32_t row = first + r * q8_waves;
        if (row < a.rows) {
            const float update = my_sd + my_sl;
            const size_t idx = static_cast<size_t>(t) * a.rows + row;
            if (a.streams != nullptr) {
                hc_write_one(a.streams, a.hc_mix, a.hc_write, idx, update);
            } else {
                a.out[idx] = update;
            }
        }
    }
}

template <unsigned T>
void launch_q8_0_relu2(const uint8_t *w, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                       float limit, float *y, size_t y_stride, hipStream_t stream)
{
    q8_0_relu2_kernel<T><<<groups_for(rows, q8_waves * q8_relu2_rows<T>), q8_threads, 0, stream>>>(
        w, rows, k, x, x_stride, limit, y, y_stride);
}

template <unsigned T> void launch_moe_tail(const rf_nemochonk_moe_tail_args &a, hipStream_t stream)
{
    moe_tail_kernel<T>
        <<<groups_for(a.rows, q8_waves * q8_tail_rows<T>), q8_threads, 0, stream>>>(a);
}

// --- Fused Q4_K + ReLU^2 and hybrid Q4_K/Q8_0 MoE tail ---------------------------------------

constexpr unsigned q4k_lanes_per_row = 8;
constexpr unsigned q4k_rows_per_wg = threads / q4k_lanes_per_row; // 32 rows/WG
struct q4k_plan {
    unsigned rows;
    bool sums;
    unsigned barrier;
};
constexpr q4k_plan q4k_plans[RF_BATCH_MAX + 1] = {
    {1, false, 4}, // T = 0, unused
    {1, false, 4}, // T = 1
    {2, true, 2},  // T = 2
    {2, true, 2},  // T = 3
    {2, true, 4},  // T = 4
    {2, true, 4},  // T = 5
    {2, true, 4},  // T = 6
    {2, true, 4},  // T = 7
    {2, true, 8},  // T = 8
};

__device__ __forceinline__ float q4k_reduce8(float acc)
{
    for (unsigned off = q4k_lanes_per_row / 2; off > 0; off /= 2) {
        acc += __shfl_xor(acc, static_cast<int>(off), static_cast<int>(q4k_lanes_per_row));
    }
    return acc;
}

template <unsigned R, bool SUMS>
__device__ __forceinline__ void q4_k_dot_token(const rf_q4k::block_load (&l)[R], const float *x_t,
                                               unsigned sub, const float *s_t, float *acc_row,
                                               size_t stride)
{
    if constexpr (SUMS) {
        float out[R];
        rf_q4k::block_dot_rows<R>(l, x_t, sub, s_t[0], s_t[2], out);
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc_row[r * stride] += out[r];
        }
    } else {
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc_row[r * stride] += rf_q4k::block_dot(l[r], x_t, sub);
        }
    }
}

template <unsigned T, unsigned R, bool SUMS, unsigned BAR>
__device__ __forceinline__ void q4_k_accum(const uint8_t *__restrict__ w, uint32_t first,
                                           uint32_t rows, uint32_t blocks,
                                           const float *__restrict__ x, size_t x_stride,
                                           unsigned sub, float *sums, float (&acc)[R][T])
{
    const uint8_t *wr[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row =
            first + r * q4k_rows_per_wg < rows ? first + r * q4k_rows_per_wg : rows - 1U;
        wr[r] = w + static_cast<size_t>(row) * blocks * rf_q4k::block_bytes;
    }
    const unsigned chunks = blocks * 16U;
    if constexpr (SUMS) {
        for (unsigned i = threadIdx.x; i < T * chunks; i += threads) {
            const unsigned token = i / chunks;
            const unsigned at = (i % chunks) * 16U;
            sums[i] = rf_q4k::chunk_sum(x + token * x_stride + at);
        }
        __syncthreads();
    }
    const unsigned lane_chunk = 4U * (sub / 2U) + (sub % 2U);
    for (uint32_t b = 0; b < blocks; b++) {
        const size_t x_off = static_cast<size_t>(b) * rf_q4k::block_weights;
        rf_q4k::block_load l[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            l[r] = rf_q4k::load_block(wr[r], sub);
            wr[r] += rf_q4k::block_bytes;
        }
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float *x_t = x + t * x_stride + x_off;
            const float *s_t = SUMS ? (sums + static_cast<size_t>(t) * chunks +
                                       static_cast<size_t>(b) * 16U + lane_chunk)
                                    : nullptr;
            q4_k_dot_token<R, SUMS>(l, x_t, sub, s_t, &acc[0][t], T);
            if (t % BAR == BAR - 1U) {
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

template <unsigned T, unsigned R>
__device__ __forceinline__ void q8_0_accum8(const uint8_t *__restrict__ w, uint32_t first,
                                            uint32_t rows, uint32_t k, const float *__restrict__ x,
                                            size_t x_stride, unsigned sub, float (&acc)[R][T])
{
    const uint32_t blocks = k / q8_block;
    const uint8_t *wr[R];
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint32_t row =
            first + r * q4k_rows_per_wg < rows ? first + r * q4k_rows_per_wg : first;
        wr[r] = w + static_cast<size_t>(row) * blocks * q8_bytes;
    }
    for (uint32_t b = 0; b < blocks; b++) {
        float d[R];
        float wv[R][4];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const uint8_t *blk = wr[r] + static_cast<size_t>(b) * q8_bytes;
            d[r] = half_bits_to_float(*reinterpret_cast<const uint16_t *>(blk));
            const auto *qs =
                reinterpret_cast<const uint16_t *>(blk + 2 + static_cast<size_t>(4) * sub);
            const uint16_t q01 = qs[0];
            const uint16_t q23 = qs[1];
            wv[r][0] = static_cast<float>(static_cast<int8_t>(q01 & 0xFFU));
            wv[r][1] = static_cast<float>(static_cast<int8_t>(q01 >> 8));
            wv[r][2] = static_cast<float>(static_cast<int8_t>(q23 & 0xFFU));
            wv[r][3] = static_cast<float>(static_cast<int8_t>(q23 >> 8));
        }
        const size_t e = static_cast<size_t>(b) * q8_block + static_cast<size_t>(4) * sub;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float4 xv = *reinterpret_cast<const float4 *>(x + t * x_stride + e);
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                acc[r][t] +=
                    d[r] * (wv[r][0] * xv.x + wv[r][1] * xv.y + wv[r][2] * xv.z + wv[r][3] * xv.w);
            }
        }
    }
}

template <unsigned T>
__global__ __launch_bounds__(threads) void q4_k_relu2_kernel(const uint8_t *__restrict__ w,
                                                             uint32_t rows, uint32_t blocks,
                                                             const float *__restrict__ x,
                                                             size_t x_stride, float limit,
                                                             float *__restrict__ y, size_t y_stride)
{
    constexpr q4k_plan plan = q4k_plans[T];
    constexpr unsigned nr = plan.rows;
    extern __shared__ float q4k_relu2_sums[];
    const unsigned sub = threadIdx.x % q4k_lanes_per_row;
    const uint32_t first = blockIdx.x * q4k_rows_per_wg * nr + threadIdx.x / q4k_lanes_per_row;
    if constexpr (!plan.sums) {
        if (first >= rows) {
            return;
        }
    }
    float acc[nr][T] = {};
    q4_k_accum<T, nr, plan.sums, plan.barrier>(w, first, rows, blocks, x, x_stride, sub,
                                               q4k_relu2_sums, acc);
#pragma unroll
    for (unsigned r = 0; r < nr; r++) {
        const uint32_t row = first + r * q4k_rows_per_wg;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = q4k_reduce8(acc[r][t]);
            if (sub == 0 && row < rows) {
                y[t * y_stride + row] = clamped_relu2(sum, limit);
            }
        }
    }
}

__device__ __forceinline__ void moe_tail_store(const rf_nemochonk_moe_tail_args &a, uint32_t row,
                                               unsigned t, float update)
{
    const size_t idx = static_cast<size_t>(t) * a.rows + row;
    if (a.streams != nullptr) {
        hc_write_one(a.streams, a.hc_mix, a.hc_write, idx, update);
    } else {
        a.out[idx] = update;
    }
}

template <unsigned T, unsigned Nr, bool Spill>
__device__ __forceinline__ void moe_tail_stash_sd(float (&acc)[Nr][T], unsigned sub,
                                                  unsigned wg_row, float *sd_lds,
                                                  float (&sd)[Spill ? 1U : Nr][Spill ? 1U : T])
{
#pragma unroll
    for (unsigned r = 0; r < Nr; r++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float s = q4k_reduce8(acc[r][t]);
            if constexpr (Spill) {
                if (sub == 0) {
                    sd_lds[(r * q4k_rows_per_wg + wg_row) * T + t] = s;
                }
            } else {
                sd[r][t] = s;
            }
            acc[r][t] = 0.0f;
        }
    }
}

template <unsigned T>
__global__ __launch_bounds__(threads) void moe_tail_q4_k_kernel(rf_nemochonk_moe_tail_args a)
{
    constexpr q4k_plan plan = q4k_plans[T];
    constexpr unsigned nr = plan.rows;
    constexpr bool spill_sd = T >= 7U;
    extern __shared__ float q4k_tail_sums[];
    __shared__ float sd_lds[spill_sd ? q4k_rows_per_wg * nr * T : 1U];
    const unsigned sub = threadIdx.x % q4k_lanes_per_row;
    const unsigned wg_row = threadIdx.x / q4k_lanes_per_row;
    const uint32_t first = blockIdx.x * q4k_rows_per_wg * nr + wg_row;
    if constexpr (!plan.sums) {
        if (first >= a.rows) {
            return;
        }
    }
    float acc[nr][T] = {};
    q4_k_accum<T, nr, plan.sums, plan.barrier>(a.down_w, first, a.rows,
                                               a.down_k / rf_q4k::block_weights, a.shared_x,
                                               a.down_k, sub, q4k_tail_sums, acc);
    float sd[spill_sd ? 1U : nr][spill_sd ? 1U : T];
    moe_tail_stash_sd<T, nr, spill_sd>(acc, sub, wg_row, sd_lds, sd);
    q8_0_accum8<T, nr>(a.latent_w, first, a.rows, a.latent_k, a.routed_x, a.latent_k, sub, acc);
#pragma unroll
    for (unsigned r = 0; r < nr; r++) {
        const uint32_t row = first + r * q4k_rows_per_wg;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sl = q4k_reduce8(acc[r][t]);
            if (sub == 0 && row < a.rows) {
                const float sv =
                    spill_sd ? sd_lds[(r * q4k_rows_per_wg + wg_row) * T + t] : sd[r][t];
                moe_tail_store(a, row, t, sv + sl);
            }
        }
    }
}

template <unsigned T>
void launch_q4_k_relu2(const uint8_t *w, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                       float limit, float *y, size_t y_stride, hipStream_t stream)
{
    const uint32_t blocks = k / rf_q4k::block_weights;
    const size_t lds = q4k_plans[T].sums ? sizeof(float) * T * blocks * 16U : 0U;
    q4_k_relu2_kernel<T>
        <<<groups_for(rows, q4k_rows_per_wg * q4k_plans[T].rows), threads, lds, stream>>>(
            w, rows, blocks, x, x_stride, limit, y, y_stride);
}

template <unsigned T>
void launch_moe_tail_q4_k(const rf_nemochonk_moe_tail_args &a, hipStream_t stream)
{
    const uint32_t blocks = a.down_k / rf_q4k::block_weights;
    const size_t lds = q4k_plans[T].sums ? sizeof(float) * T * blocks * 16U : 0U;
    moe_tail_q4_k_kernel<T>
        <<<groups_for(a.rows, q4k_rows_per_wg * q4k_plans[T].rows), threads, lds, stream>>>(a);
}

} // namespace

extern "C" hipError_t rf_nemochonk_hc_read_norm(const float *streams_in, uint32_t n,
                                                uint32_t tokens, float eps,
                                                const struct rf_nemochonk_read *reads_in,
                                                uint32_t count, hipStream_t stream)
{
    if (n > RF_NORM_MAX_N || count == 0 || count > RF_NEMOCHONK_READS_MAX) {
        return hipErrorInvalidValue;
    }
    if (n == 0 || tokens == 0) {
        return hipSuccess;
    }
    reads r = {};
    for (uint32_t i = 0; i < count; i++) {
        r.read[i] = reads_in[i];
    }
    hc_read_norm_kernel<<<dim3(tokens, count), threads, 0, stream>>>(streams_in, n, eps, r);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_hc_write(float *io, const uint16_t *mix, const float *write,
                                            const float *update, uint32_t n, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    hc_write_kernel<<<groups(n), threads, 0, stream>>>(io, mix, write, update, n);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_hc_read_norm_q3a(const float *streams_in, uint32_t n,
                                                    uint32_t tokens, float eps,
                                                    const struct rf_nemochonk_read *reads_in,
                                                    uint32_t count, void *q3a_scratch,
                                                    hipStream_t stream)
{
    static_assert(RF_NORM_MAX_N <= 4096U);
    if (n > RF_NORM_MAX_N || (n % 256U) != 0U || count == 0U || count > RF_NEMOCHONK_READS_MAX ||
        tokens > RF_NEMOCHONK_BATCH_MAX || q3a_scratch == nullptr) {
        return hipErrorInvalidValue;
    }
    if (n == 0U || tokens == 0U) {
        return hipSuccess;
    }
    reads r = {};
    for (uint32_t i = 0U; i < count; i++) {
        r.read[i] = reads_in[i];
    }
    using h2 = _Float16 __attribute__((ext_vector_type(2)));
    const size_t xh_bytes =
        (static_cast<size_t>(tokens) * (n >> 1) * sizeof(h2) + 255U) & ~size_t{255};
    auto *xh = static_cast<h2 *>(q3a_scratch);
    auto *xsum = reinterpret_cast<float *>(static_cast<uint8_t *>(q3a_scratch) + xh_bytes);
    hc_read_norm_q3a_kernel<<<dim3(tokens, count), threads, 0, stream>>>(streams_in, n, eps, r, xh,
                                                                         xsum);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_conv(const float *x, const float *weight, rf_ring history,
                                        uint32_t channels, uint32_t tokens, float *out,
                                        hipStream_t stream)
{
    if (channels == 0 || tokens == 0) {
        return hipSuccess;
    }
    const uint32_t slots = history.slots > 0 ? history.slots : 1;
    const uint32_t chunks = groups_for(tokens, conv_chunk);
    const dim3 grid(groups(channels), chunks);
    if (chunks == 1 || tokens < slots) {
        conv_kernel<true><<<grid, threads, 0, stream>>>(x, weight, history, channels, tokens, out);
    } else {
        conv_kernel<false><<<grid, threads, 0, stream>>>(x, weight, history, channels, tokens, out);
        conv_save_kernel<<<groups(channels), threads, 0, stream>>>(x, history, channels, tokens);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_delta(const float *mixed, const float *alpha, const float *beta,
                                         size_t gate_token, const float *dt_bias, const float *a,
                                         uint32_t heads, uint32_t tokens, rf_ring state, float *out,
                                         hipStream_t stream)
{
    if (heads == 0 || tokens == 0) {
        return hipSuccess;
    }
    const uint32_t slots = state.slots > 0 ? state.slots : 1;
    if (tokens >= 32U && tokens >= slots) {
        const dim3 pgrid(heads, delta_value / dp_block_cols);
        delta_prefill_kernel<<<pgrid, dp_threads, 0, stream>>>(
            mixed, alpha, beta, gate_token, dt_bias, a, heads, tokens, state, out);
    } else if (tokens < slots) {
        const dim3 grid(heads, delta_value / wave);
        delta_kernel<true><<<grid, delta_threads, 0, stream>>>(
            mixed, alpha, beta, gate_token, dt_bias, a, heads, tokens, state, out);
    } else {
        const dim3 grid(heads, delta_value / wave);
        delta_kernel<false><<<grid, delta_threads, 0, stream>>>(
            mixed, alpha, beta, gate_token, dt_bias, a, heads, tokens, state, out);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_conv_tree(const float *x, const float *weight, rf_ring history,
                                             uint32_t channels, uint32_t tokens,
                                             const struct rf_nemochonk_tree *tree, float *out,
                                             hipStream_t stream)
{
    if (tokens == 0) {
        return hipSuccess;
    }
    if (!valid_tree(tree, tokens) || history.slots <= tokens) {
        return hipErrorInvalidValue;
    }
    if (channels == 0) {
        return hipSuccess;
    }
    conv_tree_kernel<<<groups(channels), threads, 0, stream>>>(x, weight, history, channels, tokens,
                                                               *tree, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_gate_norm(float *x, const float *gate, const float *weight,
                                             uint32_t heads, uint32_t dim, uint32_t tokens,
                                             float eps, hipStream_t stream)
{
    if (dim > RF_NEMOCHONK_GATE_DIM_MAX || dim == 0) {
        return hipErrorInvalidValue;
    }
    static_assert(RF_NEMOCHONK_GATE_DIM_MAX <= threads);
    if (heads == 0 || tokens == 0) {
        return hipSuccess;
    }
    gate_norm_kernel<<<heads * tokens, threads, 0, stream>>>(x, gate, weight, heads, dim, eps);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_route(const float *logits, const float *bias, uint32_t experts,
                                         uint32_t used, bool bias_on_logits, uint32_t tokens,
                                         float scale, float *probs, int32_t *ids, float *weights,
                                         hipStream_t stream)
{
    if (experts > RF_NEMOCHONK_ROUTE_EXPERTS_MAX || used > RF_NEMOCHONK_ROUTE_USED_MAX ||
        used > experts) {
        return hipErrorInvalidValue;
    }
    if (experts == 0 || tokens == 0) {
        return hipSuccess;
    }
    if (experts <= 512U) {
        route_wave_kernel<16><<<tokens, wave, 0, stream>>>(
            logits, bias, experts, used, bias_on_logits, scale, probs, ids, weights);
    } else {
        route_wave_kernel<32><<<tokens, wave, 0, stream>>>(
            logits, bias, experts, used, bias_on_logits, scale, probs, ids, weights);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_route_group(const float *logits, const float *bias,
                                               uint32_t experts, uint32_t used, bool bias_on_logits,
                                               uint32_t tokens, float scale, float *probs,
                                               int32_t *ids, float *weights,
                                               struct rf_nemochonk_moe_groups *groups,
                                               hipStream_t stream)
{
    if (groups == nullptr) {
        return rf_nemochonk_route(logits, bias, experts, used, bias_on_logits, tokens, scale, probs,
                                  ids, weights, stream);
    }
    if (experts > RF_NEMOCHONK_ROUTE_EXPERTS_MAX || used > RF_NEMOCHONK_ROUTE_USED_MAX ||
        used > experts || tokens == 0U || tokens > RF_NEMOCHONK_BATCH_MAX ||
        tokens * used > RF_NEMOCHONK_MOE_MAX_PICKS) {
        return hipErrorInvalidValue;
    }
    if (experts == 0U) {
        return hipSuccess;
    }
    const uint32_t block_threads = tokens * wave;
    if (experts <= 512U) {
        route_group_kernel<16><<<1, block_threads, 0, stream>>>(logits, bias, experts, used,
                                                                bias_on_logits, tokens, scale,
                                                                probs, ids, weights, groups);
    } else {
        route_group_kernel<32><<<1, block_threads, 0, stream>>>(logits, bias, experts, used,
                                                                bias_on_logits, tokens, scale,
                                                                probs, ids, weights, groups);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_moe_weighted_sum_norm(const float *picked,
                                                         const float *expert_weights,
                                                         const float *norm_weight, uint32_t n_used,
                                                         uint32_t rows, uint32_t tokens, float eps,
                                                         float *out, hipStream_t stream)
{
    if (picked == nullptr || expert_weights == nullptr || norm_weight == nullptr ||
        out == nullptr || n_used == 0U || rows > RF_NORM_MAX_N) {
        return hipErrorInvalidValue;
    }
    if (rows == 0U || tokens == 0U) {
        return hipSuccess;
    }
    moe_weighted_sum_norm_kernel<<<tokens, threads, 0, stream>>>(
        picked, expert_weights, norm_weight, n_used, rows, eps, out);
    return hipGetLastError();
}

namespace
{

struct dual_parent_map {
    uint8_t idx[RF_BATCH_MAX];
    bool active;
};

__global__ __launch_bounds__(threads) void dual_rms_norm_kernel(rf_nemochonk_dual_norm_args a,
                                                                dual_parent_map pmap)
{
    const uint32_t t = blockIdx.x;
    const size_t s0 = a.y0_stride != 0U ? a.y0_stride : a.n;
    const size_t s1 = a.y1_stride != 0U ? a.y1_stride : a.n;
    if (blockIdx.y == 0U) {
        rms_norm_row<true>(a.x0 + static_cast<size_t>(t) * a.n, a.w0, a.n, a.eps, a.y0 + t * s0);
    } else {
        const size_t src_t =
            pmap.active ? static_cast<size_t>(pmap.idx[t]) : static_cast<size_t>(t);
        rms_norm_row<true>(a.x1 + src_t * a.n, a.w1, a.n, a.eps, a.y1 + t * s1);
    }
}

} // namespace

extern "C" hipError_t rf_nemochonk_dual_rms_norm(const struct rf_nemochonk_dual_norm_args *args,
                                                 hipStream_t stream)
{
    if (args == nullptr || args->x0 == nullptr || args->w0 == nullptr || args->y0 == nullptr ||
        args->x1 == nullptr || args->w1 == nullptr || args->y1 == nullptr ||
        args->n > RF_NORM_MAX_N || args->rows > 65535U ||
        (args->y0_stride != 0U && args->y0_stride < args->n) ||
        (args->y1_stride != 0U && args->y1_stride < args->n)) {
        return hipErrorInvalidValue;
    }
    dual_parent_map pmap = {};
    if (args->tree1 != nullptr) {
        const uint32_t first = args->tree1->first;
        if (first == 0U || args->rows > RF_BATCH_MAX || first + args->rows > RF_BATCH_MAX) {
            return hipErrorInvalidValue;
        }
        pmap.active = true;
        for (uint32_t r = 0U; r < args->rows; r++) {
            const int8_t par = args->tree1->parent[first + r];
            if (par < 0 || static_cast<uint32_t>(par) >= first + r) {
                return hipErrorInvalidValue;
            }
            pmap.idx[r] = static_cast<uint8_t>(par);
        }
    }
    if (args->rows == 0U || args->n == 0U) {
        return hipSuccess;
    }
    dual_rms_norm_kernel<<<dim3(args->rows, 2U), threads, 0, stream>>>(*args, pmap);
    return hipGetLastError();
}

namespace
{

constexpr unsigned dg_col_groups = delta_value / wave;
constexpr unsigned dg_threads = dg_col_groups * delta_threads;
static_assert(dg_col_groups == 2U && dg_threads == 256U);

struct delta_gated_walk {
    uint8_t order[RF_NEMOCHONK_BATCH_MAX];
    int8_t parent[RF_BATCH_MAX];
    bool is_tree;
};

struct delta_gated_lds {
    float qk[1 + delta_steps][delta_dim];
    pair_sum partial[delta_parts][1 + delta_steps];
    float sk_sums[dg_col_groups][delta_parts][wave];
    float o_sums[dg_col_groups][delta_parts][wave];
    pair_sum gn_partial[dg_col_groups];
};

__device__ __forceinline__ delta_in dg_load(const float *mixed, const float *alpha,
                                            const float *beta, uint32_t heads, unsigned h,
                                            unsigned cg, unsigned local, unsigned j)
{
    const size_t head_dim = static_cast<size_t>(heads) * delta_dim;
    const size_t values = head_dim * (1 + delta_steps);
    delta_in in = {};
    if (cg == 0U) {
        in.v[0] = mixed[static_cast<size_t>(h) * delta_dim + local];
#pragma unroll
        for (unsigned s = 0; s < delta_steps; s++) {
            in.v[1 + s] = mixed[head_dim * (1 + s) + static_cast<size_t>(h) * delta_dim + local];
        }
    }
#pragma unroll
    for (unsigned s = 0; s < delta_steps; s++) {
        in.val[s] = mixed[values + (static_cast<size_t>(s) * heads + h) * delta_value + j];
        in.beta[s] = beta[static_cast<size_t>(s) * heads + h];
    }
    in.alpha = alpha[h];
    return in;
}

__device__ __forceinline__ void dg_normalize(const float (&v)[1 + delta_steps], unsigned cg,
                                             unsigned local, unsigned p, unsigned c,
                                             delta_gated_lds &lds)
{
#pragma clang fp contract(off)
    if (cg == 0U) {
        pair_sum sums[1 + delta_steps];
#pragma unroll
        for (unsigned s = 0; s < 1 + delta_steps; s++) {
            sums[s] = add_square(pair_sum{}, v[s]);
        }
        wave_sum_each(sums);
        if (c == 0U) {
#pragma unroll
            for (unsigned s = 0; s < 1 + delta_steps; s++) {
                lds.partial[p][s] = sums[s];
            }
        }
    }
    __syncthreads();
    if (cg == 0U) {
        const float eps = 1e-6f / static_cast<float>(delta_dim);
        const float unit = 1.0f / sqrtf(static_cast<float>(delta_dim));
#pragma unroll
        for (unsigned s = 0; s < 1 + delta_steps; s++) {
            pair_sum total{};
#pragma unroll
            for (unsigned part = 0; part < delta_parts; part++) {
                total = total + lds.partial[part][s];
            }
            const float scale = 1.0f / sqrtf(divide(total, static_cast<float>(delta_dim)) + eps);
            lds.qk[s][local] = v[s] * scale * unit;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float dg_column_sum(float partial_sum, unsigned cg, unsigned p,
                                               unsigned c,
                                               float (&sums)[dg_col_groups][delta_parts][wave])
{
#pragma clang fp contract(off)
    sums[cg][p][c] = partial_sum;
    __syncthreads();
    float sum = sums[cg][0][c];
#pragma unroll
    for (unsigned part = 1; part < delta_parts; part++) {
        sum += sums[cg][part][c];
    }
    return sum;
}

__device__ __forceinline__ void dg_write_log_header(float *log_t, float decay,
                                                    const delta_gated_lds &lds)
{
    const unsigned tid = threadIdx.x;
    if (tid == 0U) {
        log_t[0] = decay;
        log_t[1] = 0.0f;
        log_t[2] = 0.0f;
        log_t[3] = 0.0f;
    }
    const float *k_flat = &lds.qk[1][0];
    log_t[4U + tid] = k_flat[tid];
    if (tid < delta_dim) {
        log_t[4U + dg_threads + tid] = k_flat[dg_threads + tid];
    }
}

__device__ __forceinline__ void dg_token_gated(const rf_nemochonk_delta_gated_args &a,
                                               const delta_in &in, unsigned h, unsigned cg,
                                               unsigned p, unsigned c, unsigned j, uint32_t t,
                                               float (&s)[delta_rows], delta_gated_lds &lds)
{
#pragma clang fp contract(off)
    const float g = softplus(in.alpha + a.dt_bias[h]) * a.a[h];
    const float decay = expf(g);
    const bool log_tok = a.log_dst != nullptr && ((a.log_mask >> t) & 1U) != 0U;
    float *log_t =
        log_tok
            ? (a.log_dst + (static_cast<size_t>(t) * a.heads + h) * RF_NEMOCHONK_DELTA_LOG_STRIDE)
            : nullptr;
    if (log_tok) {
        dg_write_log_header(log_t, decay, lds);
    }
#pragma unroll
    for (unsigned step = 0; step < delta_steps; step++) {
        const float *k = lds.qk[1 + step] + static_cast<size_t>(p) * delta_rows;
        float dot = 0.0f;
        if (step == 0U) {
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                s[r] *= decay;
                dot = fmaf(s[r], k[r], dot);
            }
        } else {
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                dot = fmaf(s[r], k[r], dot);
            }
        }
        const float sum = dg_column_sum(dot, cg, p, c, lds.sk_sums);
        const float d = (in.val[step] - sum) * sigmoid(in.beta[step]);
        if (log_tok && p == 0U) {
            log_t[4U + delta_steps * delta_dim + step * delta_value + j] = d;
        }
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] = fmaf(k[r], d, s[r]);
        }
    }
    const float *q = lds.qk[0] + static_cast<size_t>(p) * delta_rows;
    float dot = 0.0f;
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        dot = fmaf(s[r], q[r], dot);
    }
    const float sum = dg_column_sum(dot, cg, p, c, lds.o_sums);
    const size_t out_token = static_cast<size_t>(a.heads) * delta_value;
    const size_t at = static_cast<size_t>(t) * out_token + static_cast<size_t>(h) * delta_value + j;
    float y = 0.0f;
    if (p == 0U) {
        const float x_val = sum * (1.0f / sqrtf(static_cast<float>(delta_dim)));
        y = x_val * silu(a.gate[at]);
        pair_sum ps[1] = {add_square(pair_sum{}, y)};
        wave_sum_each(ps);
        if (c == 0U) {
            lds.gn_partial[cg] = ps[0];
        }
    }
    __syncthreads();
    if (p == 0U) {
        const pair_sum total = (pair_sum{} + lds.gn_partial[0]) + lds.gn_partial[1];
        const float gn_scale =
            1.0f / sqrtf(divide(total, static_cast<float>(delta_value)) + a.norm_eps);
        a.out[at] = y * gn_scale * a.norm_weight[static_cast<size_t>(h) * delta_value + j];
    }
}

__global__ void __launch_bounds__(dg_threads)
    delta_gated_kernel(rf_nemochonk_delta_gated_args a, delta_gated_walk walk)
{
    __shared__ delta_gated_lds lds;
    const unsigned h = blockIdx.x;
    const unsigned cg = threadIdx.x / delta_threads;
    const unsigned local = threadIdx.x % delta_threads;
    const unsigned p = local / wave;
    const unsigned c = local % wave;
    const unsigned j = cg * wave + c;
    const size_t column = static_cast<size_t>(h) * delta_dim * delta_value +
                          static_cast<size_t>(p) * delta_rows * delta_value + j;
    float s[delta_rows];
    const float *from = ring_at(a.state, a.state.from, column);
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        s[r] = from[static_cast<size_t>(r) * delta_value];
    }
    const size_t mixed_token =
        static_cast<size_t>(a.heads) * (delta_dim * (1 + delta_steps) + delta_steps * delta_value);
    const uint32_t t0 = walk.order[0];
    delta_in next =
        dg_load(a.mixed + static_cast<size_t>(t0) * mixed_token,
                a.alpha + static_cast<size_t>(t0) * a.gate_token,
                a.beta + static_cast<size_t>(t0) * a.gate_token, a.heads, h, cg, local, j);
    int8_t prev_node = -1;
    for (uint32_t step = 0; step < a.tokens; step++) {
        const uint32_t t = walk.order[step];
        const delta_in in = next;
        dg_normalize(in.v, cg, local, p, c, lds);
        if (step + 1U < a.tokens) {
            const uint32_t nt = walk.order[step + 1U];
            next =
                dg_load(a.mixed + static_cast<size_t>(nt) * mixed_token,
                        a.alpha + static_cast<size_t>(nt) * a.gate_token,
                        a.beta + static_cast<size_t>(nt) * a.gate_token, a.heads, h, cg, local, j);
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
        }
        if (walk.is_tree) {
            const int8_t par = walk.parent[t];
            if (par != prev_node) {
                const float *src =
                    ring_at(a.state,
                            par < 0 ? a.state.from : a.state.from + 1U + static_cast<uint32_t>(par),
                            column);
#pragma unroll
                for (unsigned r = 0; r < delta_rows; r++) {
                    s[r] = src[static_cast<size_t>(r) * delta_value];
                }
            }
        }
        dg_token_gated(a, in, h, cg, p, c, j, t, s, lds);
        if (((a.write_state_mask >> t) & 1U) != 0U) {
            float *kept = ring_at(a.state, a.state.from + 1U + t, column);
#pragma unroll
            for (unsigned r = 0; r < delta_rows; r++) {
                kept[static_cast<size_t>(r) * delta_value] = s[r];
            }
        }
        prev_node = static_cast<int8_t>(t);
    }
}

__global__ void __launch_bounds__(delta_threads)
    delta_replay_kernel(rf_nemochonk_delta_replay_args a)
{
#pragma clang fp contract(off)
    __shared__ float k_lds[delta_steps][delta_dim];
    const unsigned h = blockIdx.x;
    const unsigned cg = blockIdx.y;
    const unsigned gl = blockIdx.z;
    const unsigned tid = threadIdx.x;
    const unsigned p = tid / wave;
    const unsigned j = cg * wave + tid % wave;
    const size_t column = static_cast<size_t>(h) * delta_dim * delta_value +
                          static_cast<size_t>(p) * delta_rows * delta_value + j;
    const size_t layer_off = a.layer_delta_offs[gl];
    const float *src =
        a.state_base + static_cast<size_t>(a.from_slot) * a.slot_stride + layer_off + column;
    float s[delta_rows];
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        s[r] = src[static_cast<size_t>(r) * delta_value];
    }
    const float *layer_log = a.log_base + static_cast<size_t>(gl) * a.layer_log_stride;
    for (uint32_t si = 0; si < a.n_steps; si++) {
        const uint32_t tok = a.step_tokens[si];
        const float *entry =
            layer_log + (static_cast<size_t>(tok) * a.heads + h) * RF_NEMOCHONK_DELTA_LOG_STRIDE;
        const float decay = entry[0];
#pragma unroll
        for (unsigned step = 0; step < delta_steps; step++) {
            k_lds[step][tid] = entry[4U + step * delta_dim + tid];
        }
        const float d0 = entry[4U + delta_steps * delta_dim + j];
        const float d1 = entry[4U + delta_steps * delta_dim + delta_value + j];
        const float d2 = entry[4U + delta_steps * delta_dim + 2U * delta_value + j];
        __syncthreads();
        const float *k0 = k_lds[0] + static_cast<size_t>(p) * delta_rows;
        const float *k1 = k_lds[1] + static_cast<size_t>(p) * delta_rows;
        const float *k2 = k_lds[2] + static_cast<size_t>(p) * delta_rows;
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] *= decay;
            s[r] = fmaf(k0[r], d0, s[r]);
        }
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] = fmaf(k1[r], d1, s[r]);
        }
#pragma unroll
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] = fmaf(k2[r], d2, s[r]);
        }
        __syncthreads();
    }
    float *dst = a.state_base + static_cast<size_t>(a.to_slot) * a.slot_stride + layer_off + column;
#pragma unroll
    for (unsigned r = 0; r < delta_rows; r++) {
        dst[static_cast<size_t>(r) * delta_value] = s[r];
    }
}

} // namespace

extern "C" hipError_t rf_nemochonk_delta_gated(const struct rf_nemochonk_delta_gated_args *args,
                                               hipStream_t stream)
{
    if (args == nullptr || args->tokens > RF_NEMOCHONK_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    if (args->tokens == 0U || args->heads == 0U) {
        return hipSuccess;
    }
    if (args->mixed == nullptr || args->alpha == nullptr || args->beta == nullptr ||
        args->dt_bias == nullptr || args->a == nullptr || args->gate == nullptr ||
        args->norm_weight == nullptr || args->state.base == nullptr || args->out == nullptr ||
        (args->log_mask != 0U && args->log_dst == nullptr)) {
        return hipErrorInvalidValue;
    }
    delta_gated_walk walk = {};
    if (args->tree != nullptr) {
        if (!valid_tree(args->tree, args->tokens) || args->state.slots <= args->tokens) {
            return hipErrorInvalidValue;
        }
        walk.is_tree = true;
        uint32_t needed = 0U;
        rf_nemochonk_tree_dfs_plan(args->tree, args->tokens, walk.order, &needed);
        if ((args->write_state_mask & (needed & ~1U)) != (needed & ~1U)) {
            return hipErrorInvalidValue;
        }
        for (uint32_t t = 0U; t < args->tokens; t++) {
            walk.parent[t] = args->tree->parent[t];
        }
    } else {
        for (uint32_t t = 0U; t < args->tokens; t++) {
            walk.order[t] = static_cast<uint8_t>(t);
        }
    }
    delta_gated_kernel<<<args->heads, dg_threads, 0, stream>>>(*args, walk);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_delta_replay(const struct rf_nemochonk_delta_replay_args *args,
                                                hipStream_t stream)
{
    if (args == nullptr || args->n_layers > RF_NEMOCHONK_DELTA_REPLAY_LAYERS_MAX ||
        args->n_steps > RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX) {
        return hipErrorInvalidValue;
    }
    if (args->n_layers == 0U || args->n_steps == 0U || args->heads == 0U) {
        return hipSuccess;
    }
    if (args->state_base == nullptr || args->log_base == nullptr) {
        return hipErrorInvalidValue;
    }
    for (uint32_t s = 0U; s < args->n_steps; s++) {
        if (args->step_tokens[s] >= RF_NEMOCHONK_DELTA_REPLAY_STEPS_MAX) {
            return hipErrorInvalidValue;
        }
    }
    const dim3 grid(args->heads, dg_col_groups, args->n_layers);
    delta_replay_kernel<<<grid, delta_threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_relu2(float *x, uint32_t n, float limit, hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    relu2_kernel<<<groups(n), threads, 0, stream>>>(x, n, limit);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_q8_0_relu2(const uint8_t *weights, uint32_t rows, uint32_t k,
                                              const float *x, size_t x_stride, float limit,
                                              float *y, size_t y_stride, uint32_t tokens,
                                              hipStream_t stream)
{
    if (weights == nullptr || x == nullptr || y == nullptr || rows == 0 || k == 0 ||
        k % q8_block != 0 || !(limit > 0.0f) || tokens == 0 || tokens > RF_BATCH_MAX ||
        !aligned16(x) || (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    switch (tokens) {
    case 1:
        launch_q8_0_relu2<1>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 2:
        launch_q8_0_relu2<2>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 3:
        launch_q8_0_relu2<3>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 4:
        launch_q8_0_relu2<4>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 5:
        launch_q8_0_relu2<5>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 6:
        launch_q8_0_relu2<6>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 7:
        launch_q8_0_relu2<7>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    default:
        launch_q8_0_relu2<8>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_moe_tail(const struct rf_nemochonk_moe_tail_args *a,
                                            hipStream_t stream)
{
    if (a == nullptr || a->down_w == nullptr || a->shared_x == nullptr || a->latent_w == nullptr ||
        a->routed_x == nullptr || a->rows == 0 || a->down_k == 0 || a->down_k % q8_block != 0 ||
        a->latent_k == 0 || a->latent_k % q8_block != 0 || a->tokens == 0 ||
        a->tokens > RF_BATCH_MAX || !aligned16(a->shared_x) || !aligned16(a->routed_x) ||
        (a->streams != nullptr ? (a->hc_mix == nullptr || a->hc_write == nullptr)
                               : a->out == nullptr)) {
        return hipErrorInvalidValue;
    }
    switch (a->tokens) {
    case 1:
        launch_moe_tail<1>(*a, stream);
        break;
    case 2:
        launch_moe_tail<2>(*a, stream);
        break;
    case 3:
        launch_moe_tail<3>(*a, stream);
        break;
    case 4:
        launch_moe_tail<4>(*a, stream);
        break;
    case 5:
        launch_moe_tail<5>(*a, stream);
        break;
    case 6:
        launch_moe_tail<6>(*a, stream);
        break;
    case 7:
        launch_moe_tail<7>(*a, stream);
        break;
    default:
        launch_moe_tail<8>(*a, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_q4_k_relu2(const uint8_t *weights, uint32_t rows, uint32_t k,
                                              const float *x, size_t x_stride, float limit,
                                              float *y, size_t y_stride, uint32_t tokens,
                                              hipStream_t stream)
{
    if (weights == nullptr || x == nullptr || y == nullptr || rows == 0 || k == 0 ||
        k % rf_q4k::block_weights != 0 || !(limit > 0.0f) || tokens == 0 || tokens > RF_BATCH_MAX ||
        !aligned16(x) || (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    switch (tokens) {
    case 1:
        launch_q4_k_relu2<1>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 2:
        launch_q4_k_relu2<2>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 3:
        launch_q4_k_relu2<3>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 4:
        launch_q4_k_relu2<4>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 5:
        launch_q4_k_relu2<5>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 6:
        launch_q4_k_relu2<6>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    case 7:
        launch_q4_k_relu2<7>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    default:
        launch_q4_k_relu2<8>(weights, rows, k, x, x_stride, limit, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_moe_tail_q4_k(const struct rf_nemochonk_moe_tail_args *a,
                                                 hipStream_t stream)
{
    if (a == nullptr || a->down_w == nullptr || a->shared_x == nullptr || a->latent_w == nullptr ||
        a->routed_x == nullptr || a->rows == 0 || a->down_k == 0 ||
        a->down_k % rf_q4k::block_weights != 0 || a->latent_k == 0 || a->latent_k % q8_block != 0 ||
        a->tokens == 0 || a->tokens > RF_BATCH_MAX || !aligned16(a->shared_x) ||
        !aligned16(a->routed_x) ||
        (a->streams != nullptr ? (a->hc_mix == nullptr || a->hc_write == nullptr)
                               : a->out == nullptr)) {
        return hipErrorInvalidValue;
    }
    switch (a->tokens) {
    case 1:
        launch_moe_tail_q4_k<1>(*a, stream);
        break;
    case 2:
        launch_moe_tail_q4_k<2>(*a, stream);
        break;
    case 3:
        launch_moe_tail_q4_k<3>(*a, stream);
        break;
    case 4:
        launch_moe_tail_q4_k<4>(*a, stream);
        break;
    case 5:
        launch_moe_tail_q4_k<5>(*a, stream);
        break;
    case 6:
        launch_moe_tail_q4_k<6>(*a, stream);
        break;
    case 7:
        launch_moe_tail_q4_k<7>(*a, stream);
        break;
    default:
        launch_moe_tail_q4_k<8>(*a, stream);
        break;
    }
    return hipGetLastError();
}

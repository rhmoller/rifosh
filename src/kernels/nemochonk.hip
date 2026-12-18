// The NemoChonk kernels (rf_nemochonk_ops.h): the wide residual's read and write, GDP's
// convolution, delta rule and gated norm, the router and the FFNs' clamped ReLU^2 (attention
// is kernels/nemochonk_attention.hip). A launch runs a pass of one token or more; a token's
// arithmetic is the same in any pass.

#include "prim/math.h"
#include "prim/norm.h"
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

// Thread c: channel c, through the pass's tokens in order, its history in registers.
__global__ void conv_kernel(const float *x, const float *weight, rf_ring history, uint32_t channels,
                            uint32_t tokens, float *out)
{
    const size_t c = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const float *h = ring_at(history, history.from, c * 3);
    float w[4] = {h[0], h[1], h[2], 0.0f};
    for (uint32_t t = 0; t < tokens; t++) {
        const size_t at = static_cast<size_t>(t) * channels + c;
        w[3] = x[at];
        float sum = 0.0f;
        for (unsigned j = 0; j < 4; j++) {
            sum += weight[c * 4 + j] * w[j];
        }
        out[at] = silu(sum);
        w[0] = w[1];
        w[1] = w[2];
        w[2] = w[3];
        if (ring_keeps(history, t, tokens)) {
            float *kept = ring_at(history, history.from + 1 + t, c * 3);
            kept[0] = w[0];
            kept[1] = w[1];
            kept[2] = w[2];
        }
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

// The vectors' L2 norms, and the head's normalized q and k into LDS: thread i holds element i
// of each (delta_threads == delta_dim).
__device__ void delta_normalize(const float *mixed, uint32_t heads, unsigned h,
                                float (&qk)[1 + delta_steps][delta_dim])
{
#pragma clang fp contract(off)
    __shared__ pair_sum partial[delta_parts][1 + delta_steps];
    const unsigned i = threadIdx.x;
    const size_t head_dim = static_cast<size_t>(heads) * delta_dim;
    float v[1 + delta_steps];
    pair_sum sums[1 + delta_steps];
    v[0] = mixed[h * delta_dim + i];
    for (unsigned s = 0; s < delta_steps; s++) {
        v[1 + s] = mixed[head_dim * (1 + s) + static_cast<size_t>(h) * delta_dim + i];
    }
    for (unsigned s = 0; s < 1 + delta_steps; s++) {
        sums[s] = add_square(pair_sum{}, v[s]);
    }
    wave_sum_each(sums);
    if (i % wave == 0) {
        for (unsigned s = 0; s < 1 + delta_steps; s++) {
            partial[i / wave][s] = sums[s];
        }
    }
    __syncthreads();
    const float eps = 1e-6f / static_cast<float>(delta_dim);
    const float unit = 1.0f / sqrtf(static_cast<float>(delta_dim));
    for (unsigned s = 0; s < 1 + delta_steps; s++) {
        pair_sum total{};
        for (unsigned p = 0; p < delta_parts; p++) {
            total = total + partial[p][s];
        }
        const float scale = 1.0f / sqrtf(divide(total, static_cast<float>(delta_dim)) + eps);
        qk[s][i] = v[s] * scale * unit;
    }
    __syncthreads();
}

// A column's sum over its rows: each part's, then the parts' in order.
__device__ float delta_column_sum(float partial_sum, float (&lds)[delta_parts][wave])
{
    const unsigned c = threadIdx.x % wave;
    lds[threadIdx.x / wave][c] = partial_sum;
    __syncthreads();
    float sum = lds[0][c];
    for (unsigned p = 1; p < delta_parts; p++) {
        sum += lds[p][c];
    }
    __syncthreads();
    return sum;
}

// One token's three updates of a thread's rows s of its column j, and its share of out.
__device__ void delta_token(const float *mixed, const float *alpha, const float *beta,
                            const float *dt_bias, const float *a, uint32_t heads, unsigned j,
                            float (&s)[delta_rows], float *out,
                            float (&qk)[1 + delta_steps][delta_dim],
                            float (&lds)[delta_parts][wave])
{
#pragma clang fp contract(off)
    const unsigned h = blockIdx.x;
    const unsigned p = threadIdx.x / wave;
    delta_normalize(mixed, heads, h, qk);
    const float g = softplus(alpha[h] + dt_bias[h]) * a[h];
    const size_t values = static_cast<size_t>(heads) * delta_dim * (1 + delta_steps);
    for (unsigned step = 0; step < delta_steps; step++) {
        if (step == 0) {
            const float decay = expf(g);
            for (unsigned r = 0; r < delta_rows; r++) {
                s[r] *= decay;
            }
        }
        const float *k = qk[1 + step] + static_cast<size_t>(p) * delta_rows;
        float dot = 0.0f;
        for (unsigned r = 0; r < delta_rows; r++) {
            dot = fmaf(s[r], k[r], dot);
        }
        const float sum = delta_column_sum(dot, lds);
        const float v = mixed[values + (static_cast<size_t>(step) * heads + h) * delta_value + j];
        const float d = (v - sum) * sigmoid(beta[step * heads + h]);
        for (unsigned r = 0; r < delta_rows; r++) {
            s[r] = fmaf(k[r], d, s[r]);
        }
    }
    const float *q = qk[0] + static_cast<size_t>(p) * delta_rows;
    float dot = 0.0f;
    for (unsigned r = 0; r < delta_rows; r++) {
        dot = fmaf(s[r], q[r], dot);
    }
    const float sum = delta_column_sum(dot, lds);
    if (p == 0) {
        out[static_cast<size_t>(h) * delta_value + j] =
            sum * (1.0f / sqrtf(static_cast<float>(delta_dim)));
    }
}

__global__ void __launch_bounds__(delta_threads)
    delta_kernel(const float *mixed, const float *alpha, const float *beta, size_t gate_token,
                 const float *dt_bias, const float *a, uint32_t heads, uint32_t tokens,
                 rf_ring state, float *out)
{
    __shared__ float qk[1 + delta_steps][delta_dim]; // q, then each step's k
    __shared__ float lds[delta_parts][wave];
    const unsigned h = blockIdx.x;
    const unsigned p = threadIdx.x / wave;
    const unsigned j = blockIdx.y * wave + threadIdx.x % wave;
    // the thread's rows of its column, in a slot
    const size_t column = static_cast<size_t>(h) * delta_dim * delta_value +
                          static_cast<size_t>(p) * delta_rows * delta_value + j;
    float s[delta_rows];
    const float *from = ring_at(state, state.from, column);
    for (unsigned r = 0; r < delta_rows; r++) {
        s[r] = from[static_cast<size_t>(r) * delta_value];
    }
    const size_t mixed_token =
        static_cast<size_t>(heads) * (delta_dim * (1 + delta_steps) + delta_steps * delta_value);
    const size_t out_token = static_cast<size_t>(heads) * delta_value;
    for (uint32_t t = 0; t < tokens; t++) {
        delta_token(mixed + t * mixed_token, alpha + t * gate_token, beta + t * gate_token, dt_bias,
                    a, heads, j, s, out + t * out_token, qk, lds);
        if (ring_keeps(state, t, tokens)) {
            float *kept = ring_at(state, state.from + 1 + t, column);
            for (unsigned r = 0; r < delta_rows; r++) {
                kept[static_cast<size_t>(r) * delta_value] = s[r];
            }
        }
    }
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

constexpr unsigned route_per_thread = RF_NEMOCHONK_ROUTE_EXPERTS_MAX / threads;
static_assert(RF_NEMOCHONK_ROUTE_EXPERTS_MAX % threads == 0);

// The largest key over the workgroup, in every thread.
__device__ uint64_t group_max_key(uint64_t key)
{
    __shared__ uint64_t keys[threads];
    keys[threadIdx.x] = key;
    __syncthreads();
    for (unsigned half = threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half && keys[threadIdx.x + half] > keys[threadIdx.x]) {
            keys[threadIdx.x] = keys[threadIdx.x + half];
        }
        __syncthreads();
    }
    const uint64_t most = keys[0];
    __syncthreads();
    return most;
}

// A selection value and its expert as one key: the larger value first, then the lower index.
__device__ uint64_t route_key(float value, unsigned expert)
{
    return static_cast<uint64_t>(order_key(value)) << 32U | (0xFFFFFFFFU - expert);
}

// Workgroup t: token t.
__global__ void route_kernel(const float *logits, const float *bias, uint32_t experts,
                             uint32_t used, bool bias_on_logits, float *probs, int32_t *ids)
{
    logits += static_cast<size_t>(blockIdx.x) * experts;
    probs += static_cast<size_t>(blockIdx.x) * experts;
    ids += static_cast<size_t>(blockIdx.x) * used;
    uint64_t keys[route_per_thread];
    for (unsigned n = 0; n < route_per_thread; n++) {
        const unsigned e = n * threads + threadIdx.x;
        keys[n] = 0; // below every expert's key
        if (e < experts) {
            const float p = sigmoid(logits[e]);
            probs[e] = p;
            keys[n] = route_key((bias_on_logits ? logits[e] : p) + bias[e], e);
        }
    }
    for (uint32_t i = 0; i < used; i++) {
        uint64_t best = 0;
        for (unsigned n = 0; n < route_per_thread; n++) {
            best = keys[n] > best ? keys[n] : best;
        }
        best = group_max_key(best);
        const unsigned expert = 0xFFFFFFFFU - static_cast<uint32_t>(best);
        if (threadIdx.x == 0) {
            ids[i] = static_cast<int32_t>(expert);
        }
        if (expert % threads == threadIdx.x) {
            keys[expert / threads] = 0;
        }
    }
}

// Thread t: token t.
__global__ void route_weights_kernel(const float *probs, uint32_t experts, const int32_t *ids,
                                     uint32_t used, uint32_t tokens, float scale, float *weights)
{
#pragma clang fp contract(off)
    const size_t t = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (t >= tokens) {
        return;
    }
    probs += t * experts;
    ids += t * used;
    weights += t * used;
    double sum = 0.0;
    for (uint32_t i = 0; i < used; i++) {
        sum += static_cast<double>(probs[ids[i]]);
    }
    const float total = fmaxf(static_cast<float>(sum), 6.103515625e-5f);
    for (uint32_t i = 0; i < used; i++) {
        weights[i] = probs[ids[i]] / total * scale;
    }
}

__global__ void relu2_kernel(float *x, uint32_t n, float limit)
{
#pragma clang fp contract(off)
    const size_t i = static_cast<size_t>(blockIdx.x) * threads + threadIdx.x;
    if (i >= n) {
        return;
    }
    float y = tanhf(x[i] * (1.0f / limit)) * limit;
    y = y > 0.0f ? y : 0.0f;
    x[i] = y * y;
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

extern "C" hipError_t rf_nemochonk_conv(const float *x, const float *weight, rf_ring history,
                                        uint32_t channels, uint32_t tokens, float *out,
                                        hipStream_t stream)
{
    if (channels == 0 || tokens == 0) {
        return hipSuccess;
    }
    conv_kernel<<<groups(channels), threads, 0, stream>>>(x, weight, history, channels, tokens,
                                                          out);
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
    const dim3 grid(heads, delta_value / wave);
    delta_kernel<<<grid, delta_threads, 0, stream>>>(mixed, alpha, beta, gate_token, dt_bias, a,
                                                     heads, tokens, state, out);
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
                                         float *probs, int32_t *ids, hipStream_t stream)
{
    if (experts > RF_NEMOCHONK_ROUTE_EXPERTS_MAX || used > RF_NEMOCHONK_ROUTE_USED_MAX ||
        used > experts) {
        return hipErrorInvalidValue;
    }
    if (experts == 0 || tokens == 0) {
        return hipSuccess;
    }
    route_kernel<<<tokens, threads, 0, stream>>>(logits, bias, experts, used, bias_on_logits, probs,
                                                 ids);
    return hipGetLastError();
}

extern "C" hipError_t rf_nemochonk_route_weights(const float *probs, uint32_t experts,
                                                 const int32_t *ids, uint32_t used, uint32_t tokens,
                                                 float scale, float *weights, hipStream_t stream)
{
    if (used > RF_NEMOCHONK_ROUTE_USED_MAX) {
        return hipErrorInvalidValue;
    }
    if (used == 0 || tokens == 0) {
        return hipSuccess;
    }
    route_weights_kernel<<<groups(tokens), threads, 0, stream>>>(probs, experts, ids, used, tokens,
                                                                 scale, weights);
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

// The Qwen4 Gated DeltaNet (rf_qwen4_ops.h): the short convolution, the gates and the
// delta rule over the recurrent state's ring.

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

// --- Gated DeltaNet --------------------------------------------------------------------------

// Workgroup (256 channels, ssm_chunk tokens): a token's output takes the three inputs before
// it and no output, so a pass's chunks run side by side, each from the inputs before its
// first token (the history's before the pass). One chunk went through 2048 tokens in 32
// workgroups, 1040 us.
constexpr unsigned ssm_chunk = 64;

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
    const size_t t0 = static_cast<size_t>(blockIdx.y) * ssm_chunk;
    const size_t t1 = min(t0 + ssm_chunk, static_cast<size_t>(tokens));
    float window[4] = {};
#pragma unroll
    for (size_t j = 0; j < 3; j++) { // input t0 - 3 + j: the first chunk's are the history
        static_assert(ssm_chunk >= 3);
        window[j] = t0 > 0 ? x[(t0 + j - 3) * x_token + c] : h[j];
    }
    for (size_t t = t0; t < t1; t++) {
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

// Thread (p, c) of workgroup (head h, column group g) owns rows p * delta_rows to (p + 1) *
// delta_rows of column g * delta_cols + c of the head's state (S[i][j]: a wave's lanes are
// adjacent columns, coalesced). The columns are independent; a column's two dots over its rows
// are a part's sums added in order of the part. Split so, 32 heads make 128 workgroups of 4
// waves, not 32 of 4 waves over the full column: 42 -> 21 us a decode token (measured), the
// state's 4.2 MB read and written at ~200 GB/s.
// For a long pass a thread keeps its rows in registers, loaded once and stored once; for a few
// tokens it works in memory, reading a token's slot and writing the next's. The same operations
// in the same order either way.
constexpr unsigned delta_cols = wave;                    // columns a workgroup
constexpr unsigned delta_parts = 4;                      // parts a column
constexpr unsigned delta_rows = delta_dim / delta_parts; // rows a part
constexpr unsigned delta_threads = delta_parts * delta_cols;
static_assert(delta_dim % delta_cols == 0 && delta_dim % delta_parts == 0);
constexpr uint32_t delta_register_tokens = 8; // more tokens than this: in registers

template <bool Registers> class delta_column;

// In memory: token t reads its slot's rows (previous) and writes the next slot's.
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
        for (size_t i = 0; i < delta_rows; i++) {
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
        for (size_t i = 0; i < delta_rows; i++) {
            p[i * delta_dim] = s[i];
        }
    }

  private:
    rf_qwen4_ring ring;
    size_t at;
    float s[delta_rows];
};

// The parts' sums of each column, added in order of the part (every part gets the same).
__device__ float delta_parts_sum(float (*sums)[delta_cols], float mine, unsigned p, unsigned c)
{
    sums[p][c] = mine;
    __syncthreads();
    float total = sums[0][c];
#pragma unroll
    for (unsigned q = 1; q < delta_parts; q++) {
        total += sums[q][c];
    }
    return total;
}

// Gates: g and beta are ssm_gates_kernel's of a.ba, computed here (a launch less a layer).
template <bool Registers, bool Gates>
__global__ __launch_bounds__(delta_threads) void delta_kernel(rf_qwen4_delta_args a)
{
    __shared__ float ks[delta_dim];
    __shared__ float qs[delta_dim];
    __shared__ float sk_sums[delta_parts][delta_cols];
    __shared__ float o_sums[delta_parts][delta_cols];
    const size_t h = blockIdx.x;
    const unsigned p = threadIdx.x / delta_cols;
    const unsigned c = threadIdx.x % delta_cols;
    const size_t j = static_cast<size_t>(blockIdx.y) * delta_cols + c; // the column
    const size_t i0 = static_cast<size_t>(p) * delta_rows;             // the part's first row
    const size_t kh = h % a.k_heads;
    delta_column<Registers> s(a.state, (h * delta_dim + i0) * delta_dim + j);
    // a token's inputs, loaded a token ahead: waiting for them took most of a long pass
    struct inputs {
        float k, q, v, g, beta;
    };
    const auto load = [&](size_t t) {
        float g = 0.0f;
        float beta = 0.0f;
        if (Gates) { // as ssm_gates_kernel
            beta = sigmoid(a.ba[t * 2 * a.v_heads + h]);
            g = softplus(a.ba[t * 2 * a.v_heads + a.v_heads + h] + a.dt[h]) * a.a[h];
        } else {
            g = a.g[t * a.v_heads + h];
            beta = a.beta[t * a.v_heads + h];
        }
        return inputs{a.k[t * a.qk_token + kh * delta_dim + i0 + c],
                      a.q[t * a.qk_token + kh * delta_dim + i0 + c],
                      a.v[t * a.v_token + h * delta_dim + j], g, beta};
    };
    static_assert(delta_rows == delta_cols, "a part's lanes load its rows' k and q");
    inputs next = load(0);
    for (size_t t = 0; t < a.tokens; t++) {
        const inputs in = next;
        s.token(t);
        __syncthreads(); // the last token's ks, qs and sums are read
        ks[i0 + c] = in.k;
        qs[i0 + c] = in.q;
        __syncthreads();
        // after the barriers, whose fences wait for every load
        if (t + 1 < a.tokens) {
            next = load(t + 1);
        }
        __atomic_signal_fence(__ATOMIC_SEQ_CST); // the loads stay here
        const float decay = expf(in.g);
        float sk = 0.0f;
#pragma unroll
        for (size_t i = 0; i < delta_rows; i++) {
            const float e = s.previous(i) * decay;
            s[i] = e;
            sk += e * ks[i0 + i];
        }
        const float d = (in.v - delta_parts_sum(sk_sums, sk, p, c)) * in.beta;
        float o = 0.0f;
#pragma unroll
        for (size_t i = 0; i < delta_rows; i++) {
            const float e = fmaf(ks[i0 + i], d, s[i]);
            s[i] = e;
            o += e * qs[i0 + i];
        }
        o = delta_parts_sum(o_sums, o, p, c);
        if (p == 0) {
            a.out[(t * a.v_heads + h) * delta_dim + j] =
                o * (1.0f / sqrtf(static_cast<float>(delta_dim)));
        }
    }
    s.store(a.tokens);
}

} // namespace

extern "C" hipError_t rf_qwen4_ssm_conv(const float *x, size_t x_token, const float *weight,
                                        rf_qwen4_ring history, uint32_t channels, uint32_t tokens,
                                        float *out, hipStream_t stream)
{
    if (channels == 0 || tokens == 0) {
        return hipSuccess;
    }
    const dim3 grid(groups_of(channels, threads), groups_of(tokens, ssm_chunk));
    ssm_conv_kernel<<<grid, threads, 0, stream>>>(x, x_token, weight, history, channels, tokens,
                                                  out);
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
    const dim3 grid(args->v_heads, delta_dim / delta_cols);
    const bool registers =
        args->tokens > delta_register_tokens || (slots > 1 && args->tokens >= slots);
    const bool gates = args->ba != nullptr;
    if (registers && gates) {
        delta_kernel<true, true><<<grid, delta_threads, 0, stream>>>(*args);
    } else if (registers) {
        delta_kernel<true, false><<<grid, delta_threads, 0, stream>>>(*args);
    } else if (gates) {
        delta_kernel<false, true><<<grid, delta_threads, 0, stream>>>(*args);
    } else {
        delta_kernel<false, false><<<grid, delta_threads, 0, stream>>>(*args);
    }
    return hipGetLastError();
}

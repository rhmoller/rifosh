// The DSpark drafter's own kernels (rf_draft_ops.h). First versions: correct and simple, with
// the weight reads laid out for bandwidth (whole rows per wave) but nothing tuned yet.
//
// Compiled for wave32 (gfx1151); every launch uses workgroups of whole waves.

#include "rf_draft_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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

__device__ float wave_max(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v = fmaxf(v, __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave)));
    }
    return v;
}

// Sum (or max) over the workgroup; every thread gets the result. `slots` is LDS of one float
// per wave; the call ends with a barrier, so slots can be reused right after.
template <bool is_max> __device__ float group_reduce(float v, float *slots)
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const unsigned n_waves = blockDim.x / wave;
    v = is_max ? wave_max(v) : wave_sum(v);
    if (lane == 0) {
        slots[w] = v;
    }
    __syncthreads();
    float r = slots[0];
    for (unsigned i = 1; i < n_waves; i++) {
        r = is_max ? fmaxf(r, slots[i]) : r + slots[i];
    }
    __syncthreads();
    return r;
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

__device__ float bf16_to_float(uint32_t bits)
{
    return __builtin_bit_cast(float, bits << 16);
}

unsigned groups_for(size_t n, unsigned per_group)
{
    return static_cast<unsigned>((n + per_group - 1) / per_group);
}

bool aligned16(const void *p)
{
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

// --- Q8_0 matvec ------------------------------------------------------------------------------

constexpr unsigned q8_block = 32;
constexpr unsigned q8_bytes = 34;
constexpr unsigned q8_lanes_per_block = 8; // 4 weights a lane

// Rows per wave by tokens (q8_0_rows): each of a wave's rows (waves_per_group apart, so a
// workgroup's waves still read consecutive rows) from one read of the inputs, each with the
// lane arithmetic of one row alone, so the same bits. With more tokens the input reads (4
// bytes per weight per token) bound the kernel. GB/s at T = 8 on the drafter's shapes (9216 x
// 2304, 2304 x 9216, 3072 x 2304, 2304 x 2304): R = 1 176 170 160 166; R = 2 188 186 150 176;
// R = 3 186 192 174 175; R = 4 128 95 99 93. R = 3 is also best or even from T = 2.
constexpr unsigned q8_0_rows_by_tokens[RF_BATCH_MAX + 1] = {1, 1, 3, 3, 3, 3, 3, 3, 3};
template <unsigned T> constexpr unsigned q8_0_rows = q8_0_rows_by_tokens[T];

// A wave per row (R rows): lane l takes weights 4 * (l % 8) .. + 3 of every fourth block from
// l / 8.
template <unsigned T>
__global__ __launch_bounds__(threads) void matvec_q8_0_kernel(const uint8_t *w, uint32_t rows,
                                                              uint32_t k, const float *x,
                                                              size_t x_stride, float *y,
                                                              size_t y_stride)
{
    constexpr unsigned wave_rows = q8_0_rows<T>;
    const unsigned lane = threadIdx.x % wave;
    const uint32_t first = blockIdx.x * waves_per_group * wave_rows + threadIdx.x / wave;
    if (first >= rows) {
        return;
    }
    const uint32_t blocks = k / q8_block;
    const uint8_t *wr[wave_rows];
#pragma unroll
    for (unsigned r = 0; r < wave_rows; r++) {
        // a row past the end reads the first and writes nothing
        const uint32_t row =
            first + r * waves_per_group < rows ? first + r * waves_per_group : first;
        wr[r] = w + static_cast<size_t>(row) * blocks * q8_bytes;
    }
    const unsigned sub = lane % q8_lanes_per_block;
    float acc[wave_rows][T] = {};
    for (uint32_t b = lane / q8_lanes_per_block; b < blocks; b += wave / q8_lanes_per_block) {
        float d[wave_rows];
        float wv[wave_rows][4];
#pragma unroll
        for (unsigned r = 0; r < wave_rows; r++) {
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
            for (unsigned r = 0; r < wave_rows; r++) {
                acc[r][t] +=
                    d[r] * (wv[r][0] * xv.x + wv[r][1] * xv.y + wv[r][2] * xv.z + wv[r][3] * xv.w);
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < wave_rows; r++) {
        const uint32_t row = first + r * waves_per_group;
#pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float sum = wave_sum(acc[r][t]);
            if (lane == 0 && row < rows) {
                y[t * y_stride + row] = sum;
            }
        }
    }
}

template <unsigned T>
void launch_q8_0(const uint8_t *w, uint32_t rows, uint32_t k, const float *x, size_t x_stride,
                 float *y, size_t y_stride, hipStream_t stream)
{
    matvec_q8_0_kernel<T><<<groups_for(rows, waves_per_group * q8_0_rows<T>), threads, 0, stream>>>(
        w, rows, k, x, x_stride, y, y_stride);
}

// --- heads: norm + rope -----------------------------------------------------------------------

constexpr unsigned head = RF_DRAFT_HEAD;
constexpr unsigned half_head = head / 2;

// One workgroup of 64 threads per (head, token); thread i holds elements i and i + 64, the
// pair NeoX RoPE rotates together.
__global__ __launch_bounds__(half_head) void heads_kernel(rf_draft_heads_args a)
{
    __shared__ float slots[half_head / wave];
    const unsigned h = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned i = threadIdx.x;
    const float *x = a.x + t * a.x_stride + static_cast<size_t>(h) * head;
    float v0 = x[i];
    float v1 = x[i + half_head];
    if (a.weight != nullptr) {
        const float ss = group_reduce<false>(v0 * v0 + v1 * v1, slots);
        const float scale = 1.0f / sqrtf(ss / static_cast<float>(head) + a.eps);
        v0 = v0 * scale * a.weight[i];
        v1 = v1 * scale * a.weight[i + half_head];
    }
    if (a.rope_base > 0.0f) {
        const float pos = static_cast<float>(a.pos0 + t);
        const float freq =
            powf(a.rope_base, -2.0f * static_cast<float>(i) / static_cast<float>(head));
        float s = 0.0f;
        float c = 0.0f;
        sincosf(pos * freq, &s, &c);
        const float r0 = v0 * c - v1 * s;
        const float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }
    if (a.out != nullptr) {
        float *o = a.out + t * a.out_stride + static_cast<size_t>(h) * head;
        o[i] = v0;
        o[i + half_head] = v1;
    }
    if (a.cache != nullptr) {
        uint16_t *c = a.cache + static_cast<size_t>(a.cache_pos0 + t) * a.heads * head +
                      static_cast<size_t>(h) * head;
        c[i] = float_to_half_bits(v0);
        c[i + half_head] = float_to_half_bits(v1);
    }
}

// --- attention --------------------------------------------------------------------------------

constexpr unsigned attention_chunk = RF_DRAFT_SPLIT; // keys a workgroup takes at a time
constexpr unsigned attention_partial = head + 2;     // the sums, then m, then l
constexpr unsigned attention_max_splits = 32;
constexpr unsigned attention_parts = threads / (head / 2); // threads per dimension pair
static_assert(attention_chunk == threads);

// Keys in a slice: the fewest whole chunks that make at most attention_max_splits slices.
uint32_t attention_per_split(uint32_t keys)
{
    const uint32_t chunks = (keys + attention_chunk - 1) / attention_chunk;
    return (chunks + attention_max_splits - 1) / attention_max_splits * attention_chunk;
}

// Slices of the keys; none empty.
uint32_t attention_splits(uint32_t keys)
{
    return (keys + attention_per_split(keys) - 1) / attention_per_split(keys);
}

// One workgroup per (KV head g, slice of the keys) and Q queries: the group = heads / heads_kv
// query heads of g for each token (query i is head g * group + i % group of token i / group;
// Q may round that count up, the extra queries are zero and not written). Keys go in chunks
// of 256 with a running max and sum per query (the usual online softmax):
//   1. thread j: the logits of key j for every query, from one read of its row;
//   2. a wave per query: the chunk's max, exp(logit - max), the sum;
//   3. thread (part, pair): dimensions 2 pair, 2 pair + 1 of every query, over keys
//      part, part + 4, ... (4 bytes of each value row a thread).
// One slice writes out; more leave (sums, m, l) for the combine.
// Dimensions d, d + 1 of query head h of token t: the output, or with several slices this
// slice's partial sums (and m, l with d = 0).
__device__ void write_attention(const rf_draft_attention_args &a, unsigned h, unsigned t,
                                unsigned d, float s0, float s1, float m, float l)
{
    if (gridDim.y == 1) {
        float *out = a.out + t * a.out_stride + static_cast<size_t>(h) * head + d;
        out[0] = s0 / l;
        out[1] = s1 / l;
        return;
    }
    float *partial = a.partials + ((static_cast<size_t>(blockIdx.y) * a.tokens + t) * a.heads + h) *
                                      attention_partial;
    partial[d] = s0;
    partial[d + 1] = s1;
    if (d == 0) {
        partial[head] = m;
        partial[head + 1] = l;
    }
}

// Phase 1 for key `key` (thread j of a chunk): its logits for every query, into column j of
// p (Q x attention_chunk), -inf past the chunk's n keys.
template <unsigned Q>
__device__ void draft_logits(const uint16_t *key, const float (&q)[Q][head], bool valid, float *p)
{
    float s[Q] = {};
    if (valid) {
        const auto *k = reinterpret_cast<const uint4 *>(key);
        for (unsigned c = 0; c < head / 8; c++) {
            const uint4 bits = k[c];
            const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
            float x[4][2];
#pragma unroll
            for (unsigned u = 0; u < 4; u++) {
                x[u][0] = half_bits_to_float(static_cast<uint16_t>(words[u]));
                x[u][1] = half_bits_to_float(static_cast<uint16_t>(words[u] >> 16));
            }
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
#pragma unroll
                for (unsigned e = 0; e < 8; e++) {
                    s[i] += q[i][8 * c + e] * x[e / 2][e % 2];
                }
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        p[i * attention_chunk + threadIdx.x] = valid ? s[i] : -INFINITY;
    }
}

// Phase 2, a wave per query: the chunk's logits become exp(logit - m) with m the running max,
// and state (m, l, correction) moves on.
template <unsigned Q> __device__ void draft_weights(float *p, float (&state)[3][Q])
{
    const unsigned lane = threadIdx.x % wave;
    for (unsigned i = threadIdx.x / wave; i < Q; i += waves_per_group) {
        float *row = p + static_cast<size_t>(i) * attention_chunk;
        float mx = -INFINITY;
        for (unsigned j = lane; j < attention_chunk; j += wave) {
            mx = fmaxf(mx, row[j]);
        }
        const float m = fmaxf(state[0][i], wave_max(mx));
        float sum = 0.0f;
        for (unsigned j = lane; j < attention_chunk; j += wave) {
            const float e = expf(row[j] - m);
            row[j] = e;
            sum += e;
        }
        sum = wave_sum(sum);
        if (lane == 0) {
            const float correction = expf(state[0][i] - m);
            state[1][i] = state[1][i] * correction + sum;
            state[2][i] = correction;
            state[0][i] = m;
        }
    }
}

// Phase 3, thread (part, pair): acc += weight times the value's dimensions 2 pair, 2 pair + 1,
// over the chunk's keys part, part + attention_parts, ...; values at v, rows `row` apart.
template <unsigned Q>
__device__ void draft_accumulate(const uint16_t *v, size_t row, uint32_t n, const float *p,
                                 const float (&correction)[Q], float (&acc)[Q][2])
{
    const unsigned part = threadIdx.x / (head / 2);
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        acc[i][0] *= correction[i];
        acc[i][1] *= correction[i];
    }
    for (uint32_t j = part; j < n; j += attention_parts) {
        const uint32_t bits = *reinterpret_cast<const uint32_t *>(v + j * row);
        const float v0 = half_bits_to_float(static_cast<uint16_t>(bits));
        const float v1 = half_bits_to_float(static_cast<uint16_t>(bits >> 16));
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            const float w = p[static_cast<size_t>(i) * attention_chunk + j];
            acc[i][0] += w * v0;
            acc[i][1] += w * v1;
        }
    }
}

// The 4 parts' sums added (0 + 2) + (1 + 3) into part 0's acc, through lds (Q x 2 x head
// floats). Ends with a barrier.
template <unsigned Q> __device__ void draft_add_parts(float *lds, float (&acc)[Q][2])
{
    static_assert(attention_parts == 4);
    const unsigned part = threadIdx.x / (head / 2);
    const unsigned d = 2 * (threadIdx.x % (head / 2));
    const unsigned slot = part & 1U;
    if (part >= 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            lds[(2 * i + slot) * head + d] = acc[i][0];
            lds[(2 * i + slot) * head + d + 1] = acc[i][1];
        }
    }
    __syncthreads();
    if (part < 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i][0] += lds[(2 * i + slot) * head + d];
            acc[i][1] += lds[(2 * i + slot) * head + d + 1];
        }
    }
    __syncthreads();
    if (part == 1) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            lds[2 * i * head + d] = acc[i][0];
            lds[2 * i * head + d + 1] = acc[i][1];
        }
    }
    __syncthreads();
    if (part == 0) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i][0] += lds[2 * i * head + d];
            acc[i][1] += lds[2 * i * head + d + 1];
        }
    }
}

// One workgroup per (KV head g, slice of per_split keys) and Q queries: the group = heads /
// heads_kv query heads of g for each token (query i is head g * group + i % group of token
// i / group; Q may round that count up, the extra queries are zero and not written). Keys
// go in chunks of 256 with a running max and sum per query (the usual online softmax):
//   1. thread j: the logits of key j for every query, from one read of its row;
//   2. a wave per query: the chunk's max, exp(logit - max), the sum;
//   3. thread (part, pair): dimensions 2 pair, 2 pair + 1 of every query, over keys
//      part, part + 4, ... (4 bytes of each value row a thread).
// One slice writes out; more leave (sums, m, l) for the combine.
template <unsigned Q>
__global__ __launch_bounds__(threads) void draft_attention_kernel(rf_draft_attention_args a,
                                                                  uint32_t per_split)
{
    static_assert(2 * head == attention_chunk); // lds holds the parts' sums at the end
    __shared__ float q[Q][head];
    __shared__ float lds[Q * attention_chunk]; // p: logits, then weights
    __shared__ float state[3][Q];              // m, l, the last chunk's correction
    const unsigned g = blockIdx.x;
    const unsigned group = a.heads / a.heads_kv;
    const unsigned queries = group * a.tokens;
    const size_t row = static_cast<size_t>(a.heads_kv) * head;
    const size_t at = static_cast<size_t>(g) * head;
    for (unsigned w = threadIdx.x; w < Q * head; w += threads) {
        const unsigned i = w / head;
        const size_t h = static_cast<size_t>(g) * group + i % group;
        q[i][w % head] =
            i < queries ? a.q[(i / group) * a.q_stride + h * head + w % head] * a.scale : 0.0f;
    }
    for (unsigned i = threadIdx.x; i < Q; i += threads) {
        state[0][i] = -INFINITY;
        state[1][i] = 0.0f;
    }
    const unsigned pair = threadIdx.x % (head / 2);
    float acc[Q][2] = {};
    const uint32_t lo = a.key_lo + blockIdx.y * per_split;
    const uint32_t hi = min(a.key_hi, lo + per_split);
    __syncthreads();
    for (uint32_t start = lo; start < hi; start += attention_chunk) {
        const uint32_t n = min(attention_chunk, hi - start);
        draft_logits<Q>(a.k_cache + (start + threadIdx.x) * row + at, q, threadIdx.x < n, lds);
        __syncthreads();
        draft_weights<Q>(lds, state);
        __syncthreads();
        draft_accumulate<Q>(a.v_cache + start * row + at + static_cast<size_t>(2 * pair), row, n,
                            lds, state[2], acc);
        __syncthreads();
    }
    draft_add_parts<Q>(lds, acc);
    if (threadIdx.x >= head / 2) {
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        if (i < queries) {
            write_attention(a, g * group + i % group, i / group, 2 * pair, acc[i][0], acc[i][1],
                            state[0][i], state[1][i]);
        }
    }
}

// Workgroup (h, t): the splits of query head h of token t added up.
__global__ __launch_bounds__(head) void draft_attention_combine_kernel(rf_draft_attention_args a,
                                                                       uint32_t splits)
{
    const unsigned h = blockIdx.x;
    const unsigned t = blockIdx.y;
    const unsigned d = threadIdx.x;
    const size_t stride = static_cast<size_t>(a.tokens) * a.heads * attention_partial;
    const float *first = a.partials + (static_cast<size_t>(t) * a.heads + h) * attention_partial;
    float m = -INFINITY;
    for (uint32_t s = 0; s < splits; s++) {
        m = fmaxf(m, first[s * stride + head]);
    }
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0; s < splits; s++) {
        const float *p = first + s * stride;
        const float scale = expf(p[head] - m);
        l += scale * p[head + 1];
        acc += scale * p[d];
    }
    a.out[t * a.out_stride + static_cast<size_t>(h) * head + d] = acc / l;
}

// --- small elementwise ------------------------------------------------------------------------

__global__ void silu_mul_kernel(const float *gate, const float *up, uint32_t n, float *out)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

constexpr unsigned max_mix = 8;

struct mix_weights {
    float w[max_mix];
};

__global__ void feature_mix_kernel(const float *x, uint32_t count, mix_weights mix, uint32_t n,
                                   float *out)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (e >= n) {
        return;
    }
    const float *xt = x + static_cast<size_t>(t) * count * n + e;
    float s = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < max_mix; i++) { // constant indexes: mix stays out of scratch
        if (i < count) {
            s += mix.w[i] * xt[static_cast<size_t>(i) * n];
        }
    }
    out[static_cast<size_t>(t) * n + e] = s;
}

// --- Markov head ------------------------------------------------------------------------------

constexpr unsigned rank = RF_DRAFT_RANK;

// Workgroup r computes rows r, rank + r and 2 rank + r of the joint projection, then channel
// r of the state. Thread i takes the input pairs 2i, 2i + 512, ...
__global__ __launch_bounds__(threads) void markov_step_kernel(rf_markov_step_args a)
{
    __shared__ float slots[waves_per_group];
    if (a.stop != nullptr && *a.stop != 0) {
        return;
    }
    const unsigned r = blockIdx.x;
    int32_t prev = *a.prev;
    if (prev < 0) {
        prev = 0;
    } else if (static_cast<uint32_t>(prev) >= a.vocab) {
        prev = static_cast<int32_t>(a.vocab - 1);
    }
    const uint16_t *w1 = a.w1 + static_cast<size_t>(prev) * rank;
    const uint32_t width = 2 * rank + 2 * a.n;
    const auto *rows0 =
        reinterpret_cast<const uint32_t *>(a.joint + static_cast<size_t>(r) * width);
    const auto *rows1 =
        reinterpret_cast<const uint32_t *>(a.joint + static_cast<size_t>(rank + r) * width);
    const auto *rows2 =
        reinterpret_cast<const uint32_t *>(a.joint + static_cast<size_t>(2 * rank + r) * width);
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    for (uint32_t e = 2 * threadIdx.x; e < width; e += 2 * blockDim.x) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        if (e < rank) {
            x0 = a.state_in[e];
            x1 = a.state_in[e + 1];
        } else if (e < 2 * rank) {
            const uint32_t pair = *reinterpret_cast<const uint32_t *>(w1 + (e - rank));
            x0 = bf16_to_float(pair & 0xFFFFU);
            x1 = bf16_to_float(pair >> 16);
        } else if (e < 2 * rank + a.n) {
            x0 = a.hidden[e - 2 * rank];
            x1 = a.hidden[e - 2 * rank + 1];
        } else {
            x0 = a.f_rnn[e - 2 * rank - a.n];
            x1 = a.f_rnn[e - 2 * rank - a.n + 1];
        }
        const uint32_t p0 = rows0[e / 2];
        const uint32_t p1 = rows1[e / 2];
        const uint32_t p2 = rows2[e / 2];
        s0 += x0 * bf16_to_float(p0 & 0xFFFFU) + x1 * bf16_to_float(p0 >> 16);
        s1 += x0 * bf16_to_float(p1 & 0xFFFFU) + x1 * bf16_to_float(p1 >> 16);
        s2 += x0 * bf16_to_float(p2 & 0xFFFFU) + x1 * bf16_to_float(p2 >> 16);
    }
    s0 = group_reduce<false>(s0, slots);
    s1 = group_reduce<false>(s1, slots);
    s2 = group_reduce<false>(s2, slots);
    if (threadIdx.x == 0) {
        const float gate = sigmoid(s0 + a.joint_bias[r]);
        const float cand = tanhf(s1 + a.joint_bias[rank + r]);
        a.state_out[r] = cand + gate * (a.state_in[r] - cand);
        a.markov[r] = tanhf(s2 + a.joint_bias[2 * rank + r]);
    }
}

constexpr unsigned logits_rows_per_wave = 16;

// One wave per row: lane l holds markov[8l .. 8l + 7] for every row it visits.
constexpr unsigned pick_group_rows = waves_per_group * logits_rows_per_wave;
constexpr unsigned pick_final_threads = 1024;

// A running softmax summary of some logits: the largest m (first at index i) and the sum of
// exp(l - m). s == 0 means no logits yet.
struct summary {
    float m;
    float s;
    uint32_t i;
};

__device__ summary combine(summary a, summary b)
{
    if (b.s == 0.0f) {
        return a;
    }
    if (a.s == 0.0f) {
        return b;
    }
    const float m = fmaxf(a.m, b.m);
    uint32_t i = a.i < b.i ? a.i : b.i; // a tie: the first
    if (a.m > b.m) {
        i = a.i;
    } else if (b.m > a.m) {
        i = b.i;
    }
    return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m), i};
}

__device__ summary wave_combine(summary v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        const summary o = {
            __shfl_xor(v.m, static_cast<int>(offset), static_cast<int>(wave)),
            __shfl_xor(v.s, static_cast<int>(offset), static_cast<int>(wave)),
            static_cast<uint32_t>(__shfl_xor(static_cast<int>(v.i), static_cast<int>(offset),
                                             static_cast<int>(wave)))};
        v = combine(v, o);
    }
    return v;
}

// Every wave's summary through LDS; thread 0 gets the workgroup's.
__device__ summary group_combine(summary v, summary *slots)
{
    v = wave_combine(v);
    if (threadIdx.x % wave == 0) {
        slots[threadIdx.x / wave] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned w = 1; w < blockDim.x / wave; w++) {
            v = combine(v, slots[w]);
        }
    }
    return v;
}

// Each wave takes logits_rows_per_wave rows: all their loads first (one 16-byte load per lane
// per row), then the dot products; lane j keeps row j's logit. One summary per workgroup.
__global__ __launch_bounds__(threads) void markov_pick_kernel(rf_markov_pick_args a)
{
    __shared__ summary slots[waves_per_group];
    if (a.stop != nullptr && *a.stop != 0) {
        return;
    }
    const unsigned lane = threadIdx.x % wave;
    float m[8];
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        m[i] = a.markov[8 * lane + i];
    }
    const uint32_t first =
        (blockIdx.x * waves_per_group + threadIdx.x / wave) * logits_rows_per_wave;
    uint4 bits[logits_rows_per_wave];
#pragma unroll
    for (unsigned j = 0; j < logits_rows_per_wave; j++) {
        bits[j] =
            first + j < a.rows
                ? *reinterpret_cast<const uint4 *>(a.w2 + static_cast<size_t>(first + j) * rank +
                                                   static_cast<size_t>(8) * lane)
                : uint4{0, 0, 0, 0};
    }
    // lane j's row: its bias and base, loaded with the weights
    const uint32_t mine_row = first + lane;
    const bool has_row = lane < logits_rows_per_wave && mine_row < a.rows;
    const float row_bias = has_row ? a.bias[mine_row] : 0.0f;
    const float row_base = has_row ? a.base[mine_row] : 0.0f;
    summary mine = {0.0f, 0.0f, 0};
#pragma unroll
    for (unsigned j = 0; j < logits_rows_per_wave; j++) {
        const uint32_t words[4] = {bits[j].x, bits[j].y, bits[j].z, bits[j].w};
        float s = 0.0f;
#pragma unroll
        for (unsigned u = 0; u < 4; u++) {
            const unsigned e = u + u;
            s += m[e] * bf16_to_float(words[u] & 0xFFFFU);
            s += m[e + 1] * bf16_to_float(words[u] >> 16);
        }
        s = wave_sum(s);
        const uint32_t r = first + j;
        if (lane == j && r < a.rows) {
            float l = (s + row_bias) + row_base;
            if (a.softcap > 0.0f) {
                l = a.softcap * tanhf(l / a.softcap);
            }
            mine = {l, 1.0f, r};
        }
    }
    const summary g = group_combine(mine, slots);
    if (threadIdx.x == 0) {
        float *mine_partial = a.partials + static_cast<size_t>(3) * blockIdx.x;
        mine_partial[0] = g.m;
        mine_partial[1] = g.s;
        mine_partial[2] = __builtin_bit_cast(float, g.i);
    }
}

// markov_pick_kernel on rf_markov_w2_quantize's rows (272 bytes each): a wave takes
// q8_rows_per_wave rows, two to a 16-byte load (lanes 0-15 the even row, 16-31 the odd one;
// lane l of a half the 16 quants from 16 (l % 16), in block (l % 16) / 2). An 8-byte load per
// lane and row, as BF16's layout would give, ran at 133 GB/s (408 us a step).
constexpr unsigned q8_rows_per_wave = 32;
constexpr unsigned q8_pick_group_rows = waves_per_group * q8_rows_per_wave;

__global__ __launch_bounds__(threads) void markov_pick_q8_kernel(rf_markov_pick_args a)
{
    __shared__ summary slots[waves_per_group];
    if (a.stop != nullptr && *a.stop != 0) {
        return;
    }
    const unsigned lane = threadIdx.x % wave;
    const unsigned part = lane % 16; // the lane's 16 values of a row
    const unsigned half = lane / 16; // the row of a pair
    float m[16];
#pragma unroll
    for (unsigned i = 0; i < 16; i++) {
        m[i] = a.markov[16 * part + i];
    }
    const uint32_t first = (blockIdx.x * waves_per_group + threadIdx.x / wave) * q8_rows_per_wave;
    constexpr unsigned loads = q8_rows_per_wave / 2;
    // Every load unconditional (rows past the end read row 0, then count as 0) and the scales
    // kept as bits until all are out: a load under `in ? ... : 0` was a branch, and each
    // branch waited for its scale before the next (16 round trips in series a wave).
    const auto *w2_q = a.w2_q;
    const auto *w2_d = a.w2_d;
    uint4 bits[loads];
    uint16_t scale_bits[loads];
#pragma unroll
    for (unsigned j = 0; j < loads; j++) {
        const size_t row = first + 2 * j + half;
        const size_t r = row < a.rows ? row : 0;
        bits[j] = *reinterpret_cast<const uint4 *>(w2_q + r * rank + size_t{16} * part);
        scale_bits[j] = w2_d[r * (rank / 32) + part / 2];
    }
    // lane j's row: its bias and base, loaded with the weights
    const uint32_t mine_row = first + lane;
    const bool has_row = mine_row < a.rows;
    const uint32_t mine_at = has_row ? mine_row : 0;
    const float bias_v = a.bias[mine_at];
    const float base_v = a.base[mine_at];
    const float row_bias = has_row ? bias_v : 0.0f;
    const float row_base = has_row ? base_v : 0.0f;
    float scale[loads];
#pragma unroll
    for (unsigned j = 0; j < loads; j++) {
        scale[j] = first + 2 * j + half < a.rows ? half_bits_to_float(scale_bits[j]) : 0.0f;
    }
    float mine_dot = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < loads; j++) {
        const uint32_t words[4] = {bits[j].x, bits[j].y, bits[j].z, bits[j].w};
        float s = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 16; i++) {
            const auto q = static_cast<int8_t>(static_cast<uint8_t>(words[i / 4] >> (8 * (i % 4))));
            s += m[i] * static_cast<float>(q);
        }
        s *= scale[j];
        for (unsigned offset = 8; offset > 0; offset /= 2) {
            s += __shfl_xor(s, static_cast<int>(offset), 16);
        }
        // every lane of half h holds row 2 j + h; lane 2 j + h takes it
        const float row_dot = __shfl(s, static_cast<int>((lane % 2) * 16), static_cast<int>(wave));
        if (lane / 2 == j) {
            mine_dot = row_dot;
        }
    }
    summary mine = {0.0f, 0.0f, 0};
    if (has_row) {
        float l = (mine_dot + row_bias) + row_base;
        if (a.softcap > 0.0f) {
            l = a.softcap * tanhf(l / a.softcap);
        }
        mine = {l, 1.0f, mine_row};
    }
    const summary g = group_combine(mine, slots);
    if (threadIdx.x == 0) {
        float *mine_partial = a.partials + static_cast<size_t>(3) * blockIdx.x;
        mine_partial[0] = g.m;
        mine_partial[1] = g.s;
        mine_partial[2] = __builtin_bit_cast(float, g.i);
    }
}

// One thread per Q8_0 block of 32 (rf_markov_w2_quantize).
__global__ void markov_w2_quantize_kernel(const uint16_t *w2, uint32_t blocks, int8_t *q,
                                          uint16_t *d)
{
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) {
        return;
    }
    float x[32];
    float amax = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 32; i++) {
        x[i] = bf16_to_float(w2[static_cast<size_t>(b) * 32 + i]);
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const float scale = amax / 127.0f;
    const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 32; i++) {
        q[static_cast<size_t>(b) * 32 + i] = static_cast<int8_t>(roundf(x[i] * inv));
    }
    d[b] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(scale));
}

__global__
__launch_bounds__(pick_final_threads) void markov_pick_final_kernel(rf_markov_pick_args a,
                                                                    uint32_t groups)
{
    __shared__ summary slots[pick_final_threads / wave];
    if (a.stop != nullptr && *a.stop != 0) {
        return;
    }
    summary v = {0.0f, 0.0f, 0};
    for (uint32_t g = threadIdx.x; g < groups; g += blockDim.x) {
        const float *partial = a.partials + static_cast<size_t>(3) * g;
        v = combine(v, {partial[0], partial[1], __builtin_bit_cast(uint32_t, partial[2])});
    }
    v = group_combine(v, slots);
    if (threadIdx.x == 0) {
        const float p = 1.0f / v.s;
        *a.pick = static_cast<int32_t>(v.i);
        *a.p = p;
        if (a.stop != nullptr && p < a.p_min) {
            *a.stop = a.step;
        }
    }
}

} // namespace

extern "C" hipError_t rf_matvec_q8_0_tokens(const uint8_t *weights, uint32_t rows, uint32_t k,
                                            const float *x, size_t x_stride, float *y,
                                            size_t y_stride, uint32_t tokens, hipStream_t stream)
{
    if (weights == nullptr || x == nullptr || y == nullptr || rows == 0 || k == 0 ||
        k % q8_block != 0 || tokens == 0 || tokens > RF_BATCH_MAX || !aligned16(x) ||
        (tokens > 1 && (x_stride < k || x_stride % 4 != 0 || y_stride < rows))) {
        return hipErrorInvalidValue;
    }
    switch (tokens) {
    case 1:
        launch_q8_0<1>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 2:
        launch_q8_0<2>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 3:
        launch_q8_0<3>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 4:
        launch_q8_0<4>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 5:
        launch_q8_0<5>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 6:
        launch_q8_0<6>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    case 7:
        launch_q8_0<7>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    default:
        launch_q8_0<8>(weights, rows, k, x, x_stride, y, y_stride, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_draft_heads(const rf_draft_heads_args *args, hipStream_t stream)
{
    if (args == nullptr || args->x == nullptr || args->heads == 0 || args->tokens == 0 ||
        args->tokens > RF_BATCH_MAX || (args->out == nullptr && args->cache == nullptr) ||
        args->rope_base < 0.0f ||
        (args->tokens > 1 &&
         (args->x_stride < static_cast<size_t>(args->heads) * head ||
          (args->out != nullptr && args->out_stride < static_cast<size_t>(args->heads) * head)))) {
        return hipErrorInvalidValue;
    }
    heads_kernel<<<dim3(args->heads, args->tokens), half_head, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_draft_attention(const rf_draft_attention_args *args, hipStream_t stream)
{
    if (args == nullptr || args->q == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->out == nullptr || args->heads == 0 ||
        args->heads_kv == 0 || args->heads % args->heads_kv != 0 || args->tokens == 0 ||
        args->tokens > RF_BATCH_MAX || args->key_hi <= args->key_lo ||
        args->key_hi - args->key_lo > RF_DRAFT_MAX_KEYS ||
        (args->tokens > 1 && (args->q_stride < static_cast<size_t>(args->heads) * head ||
                              args->out_stride < static_cast<size_t>(args->heads) * head))) {
        return hipErrorInvalidValue;
    }
    const uint32_t keys = args->key_hi - args->key_lo;
    const uint32_t splits = attention_splits(keys);
    const uint32_t per_split = attention_per_split(keys);
    const uint32_t queries = args->heads / args->heads_kv * args->tokens;
    if (queries > RF_DRAFT_MAX_QUERIES ||
        (splits > 1 &&
         (args->partials == nullptr ||
          args->partial_floats < rf_draft_attention_partials(args->heads, args->tokens, keys)))) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(args->heads_kv, splits);
    if (queries <= 3) {
        draft_attention_kernel<3><<<grid, threads, 0, stream>>>(*args, per_split);
    } else if (queries <= 6) {
        draft_attention_kernel<6><<<grid, threads, 0, stream>>>(*args, per_split);
    } else if (queries <= 12) {
        draft_attention_kernel<12><<<grid, threads, 0, stream>>>(*args, per_split);
    } else {
        draft_attention_kernel<RF_DRAFT_MAX_QUERIES>
            <<<grid, threads, 0, stream>>>(*args, per_split);
    }
    if (splits > 1) {
        draft_attention_combine_kernel<<<dim3(args->heads, args->tokens), head, 0, stream>>>(
            *args, splits);
    }
    return hipGetLastError();
}

extern "C" size_t rf_draft_attention_partials(uint32_t heads, uint32_t tokens, uint32_t keys)
{
    const size_t splits = attention_splits(keys);
    return splits * tokens * heads * attention_partial;
}

extern "C" hipError_t rf_silu_mul(const float *gate, const float *up, uint32_t n, float *out,
                                  hipStream_t stream)
{
    if (n == 0) {
        return hipSuccess;
    }
    if (gate == nullptr || up == nullptr || out == nullptr) {
        return hipErrorInvalidValue;
    }
    silu_mul_kernel<<<groups_for(n, threads), threads, 0, stream>>>(gate, up, n, out);
    return hipGetLastError();
}

extern "C" hipError_t rf_feature_mix(const float *x, uint32_t count, const float *mix, uint32_t n,
                                     uint32_t tokens, float *out, hipStream_t stream)
{
    if (x == nullptr || mix == nullptr || out == nullptr || count == 0 || count > max_mix ||
        n == 0 || tokens == 0 || tokens > RF_BATCH_MAX) {
        return hipErrorInvalidValue;
    }
    mix_weights w = {};
    for (uint32_t i = 0; i < count; i++) {
        w.w[i] = mix[i];
    }
    feature_mix_kernel<<<dim3(groups_for(n, threads), tokens), threads, 0, stream>>>(x, count, w, n,
                                                                                     out);
    return hipGetLastError();
}

extern "C" hipError_t rf_markov_step(const rf_markov_step_args *args, hipStream_t stream)
{
    if (args == nullptr || args->w1 == nullptr || args->vocab == 0 || args->prev == nullptr ||
        args->state_in == nullptr || args->hidden == nullptr || args->f_rnn == nullptr ||
        args->n == 0 || args->n % 2 != 0 || args->joint == nullptr || args->joint_bias == nullptr ||
        args->state_out == nullptr || args->markov == nullptr ||
        args->state_out == args->state_in) {
        return hipErrorInvalidValue;
    }
    markov_step_kernel<<<rank, threads, 0, stream>>>(*args);
    return hipGetLastError();
}

extern "C" hipError_t rf_markov_w2_quantize(const uint16_t *w2, uint32_t rows, int8_t *q,
                                            uint16_t *d, hipStream_t stream)
{
    if (w2 == nullptr || q == nullptr || d == nullptr || rows == 0) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks = rows * (rank / 32);
    markov_w2_quantize_kernel<<<groups_for(blocks, threads), threads, 0, stream>>>(w2, blocks, q,
                                                                                   d);
    return hipGetLastError();
}

extern "C" size_t rf_markov_pick_partials(uint32_t rows)
{
    return 3 * static_cast<size_t>(groups_for(rows, std::min(pick_group_rows, q8_pick_group_rows)));
}

extern "C" hipError_t rf_markov_pick(const rf_markov_pick_args *args, hipStream_t stream)
{
    const bool quantized = args != nullptr && args->w2 == nullptr && args->w2_q != nullptr &&
                           args->w2_d != nullptr && aligned16(args->w2_q);
    if (args == nullptr || (args->w2 == nullptr && !quantized) ||
        (args->w2 != nullptr && !aligned16(args->w2)) || args->bias == nullptr ||
        args->markov == nullptr || args->base == nullptr || args->partials == nullptr ||
        args->pick == nullptr || args->p == nullptr || args->rows == 0 ||
        (args->stop != nullptr && args->step <= 0)) {
        return hipErrorInvalidValue;
    }
    const unsigned groups =
        groups_for(args->rows, quantized ? q8_pick_group_rows : pick_group_rows);
    if (quantized) {
        markov_pick_q8_kernel<<<groups, threads, 0, stream>>>(*args);
    } else {
        markov_pick_kernel<<<groups, threads, 0, stream>>>(*args);
    }
    markov_pick_final_kernel<<<1, pick_final_threads, 0, stream>>>(*args, groups);
    return hipGetLastError();
}

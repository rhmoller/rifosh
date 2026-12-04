// The two-tier keys and values of global attention (rf_tier.h).

#include "rf_ops.h"
#include "rf_tier.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned wave = 32;
constexpr unsigned dim = RF_TIER_DIM;
constexpr unsigned group = 3; // query heads per KV head, as rf_attention
constexpr unsigned scan_keys = 256;
constexpr unsigned select_threads = 1024;
constexpr unsigned bins = 2048; // 11 bits of the order key a pass
constexpr float level_inner = 0.4528f;
constexpr float level_outer = 1.5104f;
constexpr float level_edge = 0.9816f; // between them, in units of the RMS
static_assert(sizeof(rf_tier_row) == 56);

// The random signs: dimension d is negated when bit d of these is set.
__constant__ uint32_t sign_bits[dim / 32] = {0x9E3779B9U, 0x7F4A7C15U, 0x85EBCA6BU, 0xC2B2AE35U};
constexpr uint32_t host_sign_bits[dim / 32] = {0x9E3779B9U, 0x7F4A7C15U, 0x85EBCA6BU, 0xC2B2AE35U};

__device__ float half_bits_to_float(uint16_t bits)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

__device__ uint32_t order_key(float score)
{
    const uint32_t u = __builtin_bit_cast(uint32_t, score);
    return (u >> 31) != 0 ? ~u : u | 0x80000000U;
}

__device__ float sign_of(unsigned d)
{
    return ((sign_bits[d / 32] >> (d % 32)) & 1U) != 0 ? -1.0f : 1.0f;
}

// The 2-bit code of x against the edge between the inner and outer levels, and its level.
__device__ uint32_t key_code(float x, float edge)
{
    if (x < 0.0f) {
        return x < -edge ? 0U : 1U;
    }
    return x < edge ? 2U : 3U;
}

__device__ float key_level(uint32_t code)
{
    // codes 1 and 2 are the inner levels, 0 and 3 the outer
    const float magnitude = ((code ^ (code >> 1)) & 1U) != 0 ? level_inner : level_outer;
    return code < 2U ? -magnitude : magnitude;
}

__device__ float wave_sum(float v)
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        v += __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
    }
    return v;
}

// rows of x[rows][dim] in LDS, signed already: the Walsh-Hadamard transform of each, with
// `count` threads, then / sqrt(dim). The butterflies go in the same order as rf_tier_rotate's.
template <unsigned rows> __device__ void hadamard(float (&x)[rows][dim], unsigned count)
{
    for (unsigned len = 1; len < dim; len *= 2) {
        for (unsigned w = threadIdx.x; w < rows * dim / 2; w += count) {
            const unsigned r = w / (dim / 2);
            const unsigned b = w % (dim / 2);
            const unsigned i = (b / len) * 2 * len + b % len;
            const float lo = x[r][i];
            const float hi = x[r][i + len];
            x[r][i] = lo + hi;
            x[r][i + len] = lo - hi;
        }
        __syncthreads();
    }
    const float norm = 1.0f / sqrtf(static_cast<float>(dim));
    for (unsigned w = threadIdx.x; w < rows * dim; w += count) {
        x[w / dim][w % dim] *= norm;
    }
    __syncthreads();
}

// --- store: workgroup (g, t), thread d ------------------------------------------------------

__global__ __launch_bounds__(dim) void store_kernel(const uint16_t *k_cache,
                                                    const uint16_t *v_cache, uint32_t rows,
                                                    uint32_t first_row, rf_tier_row *tier)
{
    __shared__ float x[2][dim];
    __shared__ float sums[2][dim / wave];
    const unsigned g = blockIdx.x;
    const unsigned d = threadIdx.x;
    const unsigned lane = d % wave;
    const size_t row = static_cast<size_t>(first_row) + blockIdx.y;
    const size_t at = (row * gridDim.x + g) * dim + d;
    x[0][d] = sign_of(d) * half_bits_to_float(k_cache[at]);
    x[1][d] = sign_of(d) * half_bits_to_float(v_cache[at]);
    __syncthreads();
    hadamard<2>(x, dim);
    rf_tier_row &out = tier[static_cast<size_t>(g) * rows + row];

    // the key: codes against the RMS, then the scale that fits them best (least squares)
    const float k = x[0][d];
    float s = wave_sum(k * k);
    if (lane == 0) {
        sums[0][d / wave] = s;
    }
    __syncthreads();
    s = 0.0f;
    for (unsigned i = 0; i < dim / wave; i++) {
        s += sums[0][i];
    }
    const float edge = level_edge * sqrtf(s / static_cast<float>(dim));
    const uint32_t code = key_code(k, edge);
    const float level = key_level(code);
    __syncthreads();
    float fit = wave_sum(k * level);
    float norm = wave_sum(level * level);
    if (lane == 0) {
        sums[0][d / wave] = fit;
        sums[1][d / wave] = norm;
    }
    uint32_t word = code << (2 * (d % 16));
    for (unsigned offset = 8; offset > 0; offset /= 2) {
        word |= __shfl_xor(word, static_cast<int>(offset), static_cast<int>(wave));
    }
    if (d % 16 == 0) {
        out.k[d / 16] = word;
    }

    // the value: signs, and the mean magnitude
    const float v = x[1][d];
    const uint64_t negative = __ballot(v < 0.0f);
    if (lane == 0) {
        out.v[d / wave] = static_cast<uint32_t>(negative);
    }
    const float magnitude = wave_sum(fabsf(v));
    __syncthreads();
    if (d == 0) {
        fit = 0.0f;
        norm = 0.0f;
        for (unsigned i = 0; i < dim / wave; i++) {
            fit += sums[0][i];
            norm += sums[1][i];
        }
        out.k_scale = fit / norm;
    }
    __syncthreads();
    if (lane == 0) {
        sums[0][d / wave] = magnitude;
    }
    __syncthreads();
    if (d == 0) {
        float m = 0.0f;
        for (unsigned i = 0; i < dim / wave; i++) {
            m += sums[0][i];
        }
        out.v_scale = m / static_cast<float>(dim);
    }
}

// --- scan: workgroup (g, chunk), thread per key ---------------------------------------------

template <unsigned T> __global__ __launch_bounds__(scan_keys) void scan_kernel(rf_tier_scan_args a)
{
    constexpr unsigned Q = group * T; // NOLINT(readability-identifier-naming)
    __shared__ float q[Q][dim];
    const unsigned g = blockIdx.x;
    for (unsigned w = threadIdx.x; w < Q * dim; w += scan_keys) {
        const unsigned i = w / dim;
        const unsigned d = w % dim;
        const size_t head =
            static_cast<size_t>(i / group) * a.n_head + static_cast<size_t>(g) * group + i % group;
        q[i][d] = sign_of(d) * a.q[head * dim + d];
    }
    __syncthreads();
    hadamard<Q>(q, scan_keys);

    const uint32_t key = blockIdx.y * scan_keys + threadIdx.x;
    const uint32_t end = a.n_keys + T - 1;
    if (key >= end) {
        return;
    }
    const rf_tier_row &row = a.tier[static_cast<size_t>(g) * a.rows + key];
    float dot[Q] = {};
    for (unsigned w = 0; w < dim / 16; w++) {
        const uint32_t word = row.k[w];
#pragma unroll
        for (unsigned e = 0; e < 16; e++) {
            const float x = key_level((word >> (2 * e)) & 3U);
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                dot[i] += q[i][16 * w + e] * x;
            }
        }
    }
    const float scale = row.k_scale * a.scale;
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const unsigned t = i / group;
        const size_t head =
            static_cast<size_t>(t) * a.n_head + static_cast<size_t>(g) * group + i % group;
        a.scores[head * a.stride + key] = key < a.n_keys + t ? dot[i] * scale : -INFINITY;
    }
}

// --- select: a workgroup per query ----------------------------------------------------------

// The bin, from the top, at which `count` keys have been passed, and in *above the keys in
// the bins above it: wave w sums bins 64 w to 64 w + 63, then the wave holding the bin finds
// it with a suffix sum across its lanes (2 bins a lane). Every thread calls it.
__device__ uint32_t find_bin(const uint32_t (&hist)[bins], uint32_t count, uint32_t *above)
{
    constexpr unsigned per_wave = bins / (select_threads / wave);
    static_assert(per_wave == 2 * wave);
    __shared__ uint32_t wave_total[select_threads / wave];
    __shared__ uint32_t found[2];
    const unsigned w = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const uint32_t lo_bin = hist[w * per_wave + 2 * lane];
    const uint32_t hi_bin = hist[w * per_wave + 2 * lane + 1];
    uint32_t total = lo_bin + hi_bin;
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        total += static_cast<uint32_t>(__shfl_xor(total, static_cast<int>(offset), wave));
    }
    if (lane == 0) {
        wave_total[w] = total;
    }
    if (threadIdx.x == 0) {
        found[0] = 0; // the bin, if count is never reached
        found[1] = 0;
    }
    __syncthreads();
    // every thread walks the 32 wave totals from the top (LDS broadcasts)
    uint32_t sum = 0;
    unsigned target = 0;
    for (unsigned v = select_threads / wave; v-- > 0;) {
        if (sum + wave_total[v] >= count) {
            target = v;
            break;
        }
        sum += wave_total[v];
    }
    if (w == target) {
        // keys in this wave's lanes above this one: a suffix sum
        uint32_t suffix = lo_bin + hi_bin;
        for (unsigned offset = 1; offset < wave; offset *= 2) {
            const uint32_t next = static_cast<uint32_t>(__shfl_down(suffix, offset, wave));
            suffix += lane + offset < wave ? next : 0U;
        }
        const uint32_t beyond = sum + suffix - lo_bin - hi_bin; // in the lanes above
        if (beyond < count && beyond + lo_bin + hi_bin >= count) {
            const bool upper = beyond + hi_bin >= count;
            found[0] = w * per_wave + 2 * lane + (upper ? 1U : 0U);
            found[1] = upper ? beyond : beyond + hi_bin;
        }
    }
    __syncthreads();
    *above = found[1];
    return found[0];
}

// The largest and smallest order keys of the candidates, over the workgroup.
__device__ void key_range(const float *scores, uint32_t candidates, uint32_t *hi, uint32_t *lo)
{
    __shared__ uint32_t parts[2][select_threads / wave];
    uint32_t h = 0;
    uint32_t l = 0xFFFFFFFFU;
    for (uint32_t j = threadIdx.x; j < candidates; j += select_threads) {
        const uint32_t key = order_key(scores[j]);
        h = max(h, key);
        l = min(l, key);
    }
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        h = max(h, static_cast<uint32_t>(__shfl_xor(h, static_cast<int>(offset), wave)));
        l = min(l, static_cast<uint32_t>(__shfl_xor(l, static_cast<int>(offset), wave)));
    }
    if (threadIdx.x % wave == 0) {
        parts[0][threadIdx.x / wave] = h;
        parts[1][threadIdx.x / wave] = l;
    }
    __syncthreads();
    h = 0;
    l = 0xFFFFFFFFU;
    for (unsigned i = 0; i < select_threads / wave; i++) {
        h = max(h, parts[0][i]);
        l = min(l, parts[1][i]);
    }
    *hi = h;
    *lo = l;
}

// Two radix passes of 11 bits from the highest bit in which the candidates differ (all of
// them share the bits above it), so the histograms spread out whatever the scores' range.
__global__ __launch_bounds__(select_threads) void select_kernel(rf_tier_select_args a)
{
    __shared__ uint32_t hist[bins];
    const unsigned query = blockIdx.x;
    const unsigned t = query / a.n_head;
    const uint32_t seen = a.n_keys + t;
    const uint32_t candidates = seen > a.recent ? seen - a.recent : 0;
    if (candidates <= a.top) {
        if (threadIdx.x == 0) {
            a.threshold[query] = 0;
        }
        return;
    }
    const float *scores = a.scores + static_cast<size_t>(query) * a.stride;
    uint32_t hi = 0;
    uint32_t lo = 0;
    key_range(scores, candidates, &hi, &lo);
    if (hi == lo) { // all alike: take them all
        if (threadIdx.x == 0) {
            a.threshold[query] = 0;
        }
        return;
    }
    const int top_bit = 31 - __clz(static_cast<int>(hi ^ lo)); // the highest differing bit
    const uint32_t width = static_cast<uint32_t>(top_bit) + 1;
    uint32_t prefix = width >= 32 ? 0U : hi >> width << width; // the bits all candidates share
    uint32_t need = a.top;
    uint32_t done = width; // bits below `done` are still open
    for (unsigned pass = 0; pass < 2 && done > 0; pass++) {
        const uint32_t take = done < 11 ? done : 11;
        const uint32_t shift = done - take;
        const uint32_t mask = (1U << take) - 1;
        for (unsigned b = threadIdx.x; b < bins; b += select_threads) {
            hist[b] = 0;
        }
        __syncthreads();
        for (uint32_t j = threadIdx.x; j < candidates; j += select_threads) {
            const uint32_t key = order_key(scores[j]);
            // the keys that agree with the prefix so far
            if (done >= 32 || key >> done == prefix >> done) {
                atomicAdd(&hist[(key >> shift) & mask], 1U);
            }
        }
        __syncthreads();
        uint32_t above = 0;
        const uint32_t b = find_bin(hist, need, &above);
        prefix |= b << shift;
        need -= above;
        done = shift;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        a.threshold[query] = prefix;
    }
}

} // namespace

extern "C" void rf_tier_rotate(float *x)
{
    for (unsigned d = 0; d < dim; d++) {
        if (((host_sign_bits[d / 32] >> (d % 32)) & 1U) != 0) {
            x[d] = -x[d];
        }
    }
    for (unsigned len = 1; len < dim; len *= 2) {
        for (unsigned b = 0; b < dim / 2; b++) {
            const unsigned i = (b / len) * 2 * len + b % len;
            const float lo = x[i];
            const float hi = x[i + len];
            x[i] = lo + hi;
            x[i + len] = lo - hi;
        }
    }
    const float norm = 1.0f / sqrtf(static_cast<float>(dim));
    for (unsigned d = 0; d < dim; d++) {
        x[d] *= norm;
    }
}

extern "C" hipError_t rf_tier_store(const uint16_t *k_cache, const uint16_t *v_cache,
                                    uint32_t n_head_kv, uint32_t rows, uint32_t first_row,
                                    uint32_t tokens, rf_tier_row *tier, hipStream_t stream)
{
    if (k_cache == nullptr || v_cache == nullptr || tier == nullptr || n_head_kv == 0 ||
        tokens == 0 || tokens > RF_TOKENS_MAX || first_row > rows || tokens > rows - first_row) {
        return hipErrorInvalidValue;
    }
    store_kernel<<<dim3(n_head_kv, tokens), dim, 0, stream>>>(k_cache, v_cache, rows, first_row,
                                                              tier);
    return hipGetLastError();
}

extern "C" hipError_t rf_tier_scan(const rf_tier_scan_args *args, hipStream_t stream)
{
    const rf_tier_scan_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.q == nullptr || a.tier == nullptr || a.scores == nullptr || a.n_keys == 0 ||
        queries > RF_BATCH_MAX || a.n_head_kv == 0 || a.n_head != group * a.n_head_kv ||
        a.stride < static_cast<size_t>(a.n_keys) + queries - 1 ||
        a.rows < static_cast<size_t>(a.n_keys) + queries - 1) {
        return hipErrorInvalidValue;
    }
    const uint32_t end = a.n_keys + queries - 1;
    const dim3 grid(a.n_head_kv, (end + scan_keys - 1) / scan_keys);
    switch (queries) {
    case 1:
        scan_kernel<1><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 2:
        scan_kernel<2><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 3:
        scan_kernel<3><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 4:
        scan_kernel<4><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 5:
        scan_kernel<5><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 6:
        scan_kernel<6><<<grid, scan_keys, 0, stream>>>(a);
        break;
    case 7:
        scan_kernel<7><<<grid, scan_keys, 0, stream>>>(a);
        break;
    default:
        scan_kernel<8><<<grid, scan_keys, 0, stream>>>(a);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_tier_select(const rf_tier_select_args *args, hipStream_t stream)
{
    const rf_tier_select_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.scores == nullptr || a.threshold == nullptr || a.n_keys == 0 || a.n_head == 0 ||
        queries > RF_BATCH_MAX || a.top == 0 ||
        a.stride < static_cast<size_t>(a.n_keys) + queries - 1) {
        return hipErrorInvalidValue;
    }
    select_kernel<<<queries * a.n_head, select_threads, 0, stream>>>(a);
    return hipGetLastError();
}

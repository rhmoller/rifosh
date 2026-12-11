// The two-tier keys and values of global attention (rf_inkling_tier.h).

#include "prim/math.h"
#include "prim/reduce.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_tier.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

using rf_device::half_bits_to_float;
using rf_device::order_key;
using rf_device::wave;
using rf_device::wave_sum;

constexpr unsigned dim = RF_INKLING_TIER_DIM;
constexpr unsigned group = 3; // query heads per KV head, as rf_inkling_attention
constexpr unsigned scan_keys = 256;
constexpr unsigned select_threads = 1024;
constexpr unsigned select_batch = 8; // score loads in flight a thread
constexpr unsigned bins = 2048;      // 11 bits of the order key a pass
constexpr float level_inner = 0.4528f;
constexpr float level_outer = 1.5104f;
constexpr float level_edge = 0.9816f; // between them, in units of the RMS

// The random signs: dimension d is negated when bit d of these is set.
__constant__ uint32_t sign_bits[dim / 32] = {0x9E3779B9U, 0x7F4A7C15U, 0x85EBCA6BU, 0xC2B2AE35U};
constexpr uint32_t host_sign_bits[dim / 32] = {0x9E3779B9U, 0x7F4A7C15U, 0x85EBCA6BU, 0xC2B2AE35U};

__device__ uint32_t sign_bit(uint32_t k) // rf_inkling_tier_sign_bit
{
    return 8 * (k / 16) + 16 * (k % 2) + (k % 16) / 2;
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

// rows of x[rows][dim] in LDS, signed already: the Walsh-Hadamard transform of each, with
// `count` threads, then / sqrt(dim). The butterflies go in the same order as
// rf_inkling_tier_rotate's.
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
                                                    uint32_t first_row, rf_inkling_tier tier)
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
    // word w of this row at plane w
    const size_t count = static_cast<size_t>(gridDim.x) * rows;
    uint32_t *key_out = tier.keys + static_cast<size_t>(g) * rows + row;
    const size_t sign_blocks = (rows + RF_INKLING_TIER_SIGN_KEYS - 1) / RF_INKLING_TIER_SIGN_KEYS;
    uint32_t *sign_word = tier.values + count +
                          (g * sign_blocks + row / RF_INKLING_TIER_SIGN_KEYS) * dim +
                          d; // dimension d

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
        key_out[(d / 16) * count] = word;
    }

    // the value: signs, and the mean magnitude
    const float v = x[1][d];
    // this row's bit of the word, set or cleared (each bit is one row's: any order gives the
    // same word)
    const uint32_t bit = 1U << sign_bit(static_cast<uint32_t>(row % RF_INKLING_TIER_SIGN_KEYS));
    if (v < 0.0f) {
        atomicOr(sign_word, bit);
    } else {
        atomicAnd(sign_word, ~bit);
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
        key_out[(dim / 16) * count] = __builtin_bit_cast(uint32_t, fit / norm);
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
        tier.values[static_cast<size_t>(g) * rows + row] =
            __builtin_bit_cast(uint32_t, m / static_cast<float>(dim));
    }
}

// --- scan: workgroup (g, chunk), thread per key; a table lookup a pair of codes -------------

template <unsigned T>
__global__ __launch_bounds__(scan_keys) void scan_kernel(rf_inkling_tier_scan_args a)
{
    constexpr unsigned Q = group * T; // NOLINT(readability-identifier-naming)
    __shared__ float q[Q][dim];
    // a token's tables: 16 floats a pair of dimensions, 16 banks, so that every lane's lookup
    // of a pair is conflict-free (lanes with the same nibble read the same word)
    __shared__ float table[group][dim / 2][16];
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
    const bool live = key < end; // the rest take part in the barriers
    const size_t count = static_cast<size_t>(a.n_head_kv) * a.rows;
    const uint32_t *row = a.tier.keys + static_cast<size_t>(g) * a.rows + (live ? key : 0);
    uint32_t words[dim / 16];
#pragma unroll
    for (unsigned w = 0; w < dim / 16; w++) {
        words[w] = row[w * count];
    }
    const float scale = __builtin_bit_cast(float, row[(dim / 16) * count]) * a.scale;
    for (unsigned t = 0; t < T; t++) {
        // token t's tables: entry [i][p][n] is query i's part of dimensions 2p and 2p + 1 for
        // the nibble n of their two codes
        __syncthreads();
        for (unsigned e = threadIdx.x; e < group * (dim / 2) * 16; e += scan_keys) {
            const unsigned i = e / ((dim / 2) * 16);
            const unsigned p = e / 16 % (dim / 2);
            const unsigned n = e % 16;
            const float (&qi)[dim] = q[group * t + i];
            const unsigned d = 2 * p;
            table[i][p][n] = qi[d] * key_level(n & 3U) + qi[d + 1] * key_level(n >> 2);
        }
        __syncthreads();
        if (!live) {
            continue;
        }
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            float dot = 0.0f;
#pragma unroll
            for (unsigned w = 0; w < dim / 16; w++) {
                float part = 0.0f;
#pragma unroll
                for (unsigned n = 0; n < 8; n++) {
                    part += table[i][8 * w + n][(words[w] >> (4 * n)) & 15U];
                }
                dot += part;
            }
            const size_t head =
                static_cast<size_t>(t) * a.n_head + static_cast<size_t>(g) * group + i;
            a.scores[head * a.stride + key] = key < a.n_keys + t ? dot * scale : -INFINITY;
        }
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

// scores[j] for j = j0 + select_threads k, k < select_batch, all loaded before any is used
// (one at a time, each load was waited for before the next); past `count`, the order key 0.
__device__ void load_keys(const float *scores, uint32_t j0, uint32_t count,
                          uint32_t (&keys)[select_batch])
{
    float x[select_batch];
#pragma unroll
    for (unsigned k = 0; k < select_batch; k++) {
        const uint32_t j = j0 + k * select_threads;
        x[k] = scores[j < count ? j : 0U];
    }
#pragma unroll
    for (unsigned k = 0; k < select_batch; k++) {
        keys[k] = j0 + k * select_threads < count ? order_key(x[k]) : 0U;
    }
}

// Adds each candidate that agrees with prefix above bit `done` to the bin of its bits
// shift .. shift + log2(mask + 1) - 1.
__device__ void count_bins(const float *scores, uint32_t candidates, uint32_t prefix, uint32_t done,
                           uint32_t shift, uint32_t mask, uint32_t (&hist)[bins])
{
    for (uint32_t j0 = threadIdx.x; j0 < candidates; j0 += select_batch * select_threads) {
        uint32_t keys[select_batch];
        load_keys(scores, j0, candidates, keys);
#pragma unroll
        for (unsigned k = 0; k < select_batch; k++) {
            const uint32_t key = keys[k];
            if (j0 + k * select_threads < candidates &&
                (done >= 32 || key >> done == prefix >> done)) {
                atomicAdd(&hist[(key >> shift) & mask], 1U);
            }
        }
    }
}

// The largest and smallest order keys of the candidates, over the workgroup.
__device__ void key_range(const float *scores, uint32_t candidates, uint32_t *hi, uint32_t *lo)
{
    __shared__ uint32_t parts[2][select_threads / wave];
    uint32_t h = 0;
    uint32_t l = 0xFFFFFFFFU;
    for (uint32_t j0 = threadIdx.x; j0 < candidates; j0 += select_batch * select_threads) {
        uint32_t keys[select_batch];
        load_keys(scores, j0, candidates, keys);
#pragma unroll
        for (unsigned k = 0; k < select_batch; k++) {
            if (j0 + k * select_threads < candidates) {
                h = max(h, keys[k]);
                l = min(l, keys[k]);
            }
        }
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
__global__ __launch_bounds__(select_threads) void select_kernel(rf_inkling_tier_select_args a)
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
        count_bins(scores, candidates, prefix, done, shift, mask, hist);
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

namespace
{

// --- tail: workgroup (g, chunk, t), then a combine per query head -----------------------------

constexpr unsigned tail_keys = 1024; // keys a workgroup
constexpr unsigned tail_threads = 256;
constexpr unsigned tail_waves = tail_threads / wave;
constexpr unsigned tail_per_thread = tail_keys / tail_threads;
constexpr unsigned tail_dim_blocks = dim / wave; // step 3: wave w takes 32 dimensions of a half
constexpr unsigned tail_half_blocks = tail_keys / 16 / 2;
constexpr unsigned tail_half_words = tail_half_blocks / 2;
static_assert(tail_waves == 2 * tail_dim_blocks);
static_assert(tail_keys % RF_INKLING_TIER_SIGN_KEYS == 0);
static_assert(tail_keys / 16 == 2 * wave); // the used blocks: a ballot of two words a lane
constexpr unsigned tail_max_chunks = (RF_INKLING_ATTENTION_MAX_KEYS + tail_keys - 1) / tail_keys;

using half2 = _Float16 __attribute__((ext_vector_type(2)));

constexpr float tail_cutoff = static_cast<float>(
    static_cast<int>(RF_INKLING_TIER_TAIL_CUTOFF)); // (1.4e-5 at 128K keys, top 1024)

// The score whose order key this is (order_key's inverse); NaN for 0.
__device__ float score_of_order(uint32_t key)
{
    return __builtin_bit_cast(float, (key >> 31) != 0 ? key & 0x7FFFFFFFU : ~key);
}

uint32_t tail_chunks(uint32_t keys)
{
    return (keys + tail_keys - 1) / tail_keys;
}

// The workgroup's max, or sum, of each head's v[i].
template <bool max> __device__ void group_reduce(float (&v)[group], float (&lds)[group][tail_waves])
{
    const unsigned w = threadIdx.x / wave;
#pragma unroll
    for (unsigned i = 0; i < group; i++) {
        for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
            const float o = __shfl_xor(v[i], static_cast<int>(offset), static_cast<int>(wave));
            v[i] = max ? fmaxf(v[i], o) : v[i] + o;
        }
        if (threadIdx.x % wave == 0) {
            lds[i][w] = v[i];
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < group; i++) {
        float r = lds[i][0];
        for (unsigned k = 1; k < tail_waves; k++) {
            r = max ? fmaxf(r, lds[i][k]) : r + lds[i][k];
        }
        v[i] = r;
    }
    __syncthreads();
}

// Workgroup (g, chunk, t): the tail of the group's 3 query heads over the chunk's keys.
// 1. thread k takes keys k, k + 256, ...: their logits for the 3 heads, and the max;
// 2. their weights times the values' scales (read once for the 3 heads), into LDS as f16;
// 3. wave w: dimensions 32 (w % 4) .. + 31 of sum_j weight_j sign_j over half w / 4 of the
//    keys, a pair of keys at a time (v_dot2_f32_f16, a head each); then the halves added.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): the three steps share registers
__global__ __launch_bounds__(tail_threads) void tail_chunk_kernel(rf_inkling_tier_tail_args a,
                                                                  uint32_t chunks)
{
    __shared__ _Float16 weight[group][tail_keys]; // exp(l - m) * v_scale
    __shared__ float second[group][dim];
    __shared__ float reduce[group][tail_waves];
    __shared__ uint32_t block_used[tail_keys / 16];
    const unsigned g = blockIdx.x;
    const uint32_t t = blockIdx.z;
    const size_t head0 = static_cast<size_t>(t) * a.n_head + static_cast<size_t>(g) * group;
    const uint32_t first = blockIdx.y * tail_keys;
    const size_t count = static_cast<size_t>(a.n_head_kv) * a.rows;
    // the tail: keys older than the newest `recent` that the select left out
    const uint32_t seen = a.n_keys + t;
    const uint32_t end = min(first + tail_keys, seen > a.recent ? seen - a.recent : 0U);

    // step 3's sign words first, straight to registers (their latency behind steps 1 and 2):
    // wave w's dimension d, of the 16 sign words (32 keys each) of its half of the keys
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const unsigned d = (w % tail_dim_blocks) * wave + lane;
    const unsigned half = w / tail_dim_blocks;
    const size_t sign_blocks = (a.rows + RF_INKLING_TIER_SIGN_KEYS - 1) / RF_INKLING_TIER_SIGN_KEYS;
    const uint32_t block0 = first / RF_INKLING_TIER_SIGN_KEYS + half * tail_half_words;
    const uint32_t *signs = a.tier.values + count + static_cast<size_t>(g) * sign_blocks * dim;
    uint32_t sign_words[tail_half_words];
#pragma unroll
    for (unsigned i = 0; i < tail_half_words; i++) {
        const uint32_t b = block0 + i;
        sign_words[i] = b * RF_INKLING_TIER_SIGN_KEYS < end ? signs[size_t{b} * dim + d] : 0U;
    }

    float l[group][tail_per_thread];
    float m[group];
#pragma unroll
    for (unsigned i = 0; i < group; i++) {
        const float *scores = a.scores + (head0 + i) * a.stride;
        const uint32_t threshold = a.threshold[head0 + i];
        const float cutoff = score_of_order(threshold) - tail_cutoff; // NaN for threshold 0
        const float sink = a.sink[head0 + i];
        m[i] = -INFINITY;
#pragma unroll
        for (unsigned k = 0; k < tail_per_thread; k++) {
            const uint32_t j = first + threadIdx.x + k * tail_threads;
            float x = -INFINITY;
            if (j < end) {
                const float score = scores[j];
                x = order_key(score) < threshold && score >= cutoff ? score - sink : -INFINITY;
            }
            l[i][k] = x;
            m[i] = fmaxf(m[i], x);
        }
    }
    group_reduce<true>(m, reduce);

    float sum[group] = {};
#pragma unroll
    for (unsigned k = 0; k < tail_per_thread; k++) {
        const unsigned jl = threadIdx.x + k * tail_threads;
        float e[group];
        bool used = false;
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            e[i] = l[i][k] == -INFINITY ? 0.0f : expf(l[i][k] - m[i]);
            sum[i] += e[i];
            used = used || e[i] > 0.0f;
        }
        // the value's scale, if some head takes the key (so it is below end)
        const float v_scale =
            used ? __builtin_bit_cast(float,
                                      a.tier.values[static_cast<size_t>(g) * a.rows + first + jl])
                 : 0.0f;
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            weight[i][jl] = static_cast<_Float16>(e[i] * v_scale);
        }
        // a wave's 32 keys are two blocks of 16: whether each has a key some head takes
        const uint64_t taken = __ballot(used);
        if (threadIdx.x % wave == 0) {
            block_used[jl / 16] = (taken & 0xFFFFU) != 0;
            block_used[jl / 16 + 1] = (taken & 0xFFFF0000U) != 0;
        }
    }
    group_reduce<false>(sum, reduce); // (its barriers also order the LDS writes above)

    // 3. wave w: dimensions 32 (w % 4) + lane, the chunk's keys of half w / 4; per pair of
    //    keys, their signs as two f16 +-1 and one dot product a head
    const uint64_t used = (__ballot(block_used[lane] != 0) & 0xFFFFFFFFU) |
                          (__ballot(block_used[lane + wave] != 0) << 32);
    const uint32_t blocks = (end > first ? end - first + 15 : 0U) / 16;
    float y[group] = {};
    // unrolled: sign_words is indexed by constants (registers)
#pragma unroll
    for (uint32_t ib = 0; ib < tail_half_blocks; ib++) {
        const uint32_t kb = half * tail_half_blocks + ib;
        if (kb >= blocks || ((used >> kb) & 1U) == 0) {
            continue; // past the keys, or no head takes these
        }
        // keys first + 16 kb .. + 15 (first a multiple of 32): half kb % 2 of a sign word,
        // even keys in bits 0-7, odd in 16-23
        const uint32_t c = (sign_words[ib / 2] >> (8 * (ib % 2))) & 0x00FF00FFU;
        half2 wp[group][8];
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            const auto *src = reinterpret_cast<const uint4 *>(&weight[i][size_t{16} * kb]);
            const uint4 lo = src[0];
            const uint4 hi = src[1];
            const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
            for (unsigned p = 0; p < 8; p++) {
                wp[i][p] = __builtin_bit_cast(half2, words[p]);
            }
        }
#pragma unroll
        for (unsigned p = 0; p < 8; p++) {
            const half2 sp =
                __builtin_bit_cast(half2, ((c << (15 - p)) & 0x80008000U) | 0x3C003C00U);
#pragma unroll
            for (unsigned i = 0; i < group; i++) {
                y[i] = __builtin_amdgcn_fdot2(wp[i][p], sp, y[i], false);
            }
        }
    }
    // the second half's sums onto the first's
    if (half == 1) {
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            second[i][d] = y[i];
        }
    }
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (unsigned i = 0; i < group; i++) {
            float *out = a.partials + ((head0 + i) * chunks + blockIdx.y) * RF_INKLING_TIER_TAIL;
            out[d] = y[i] + second[i][d];
            if (d == 0) {
                out[dim] = m[i];
                out[dim + 1] = sum[i];
            }
        }
    }
}

// The workgroup's (dim threads) max or sum of v.
template <bool max> __device__ float combine_reduce(float v, float (&lds)[dim / wave])
{
    for (unsigned offset = wave / 2; offset > 0; offset /= 2) {
        const float o = __shfl_xor(v, static_cast<int>(offset), static_cast<int>(wave));
        v = max ? fmaxf(v, o) : v + o;
    }
    __syncthreads();
    if (threadIdx.x % wave == 0) {
        lds[threadIdx.x / wave] = v;
    }
    __syncthreads();
    float r = lds[0];
    for (unsigned i = 1; i < dim / wave; i++) {
        r = max ? fmaxf(r, lds[i]) : r + lds[i];
    }
    return r;
}

// grid (n_head, queries), dim threads: the chunks' scales against the largest max (a thread
// per chunk), then the sums added up in chunk order, then rotated back.
__global__ __launch_bounds__(dim) void tail_combine_kernel(rf_inkling_tier_tail_args a,
                                                           uint32_t chunks)
{
    __shared__ float x[1][dim];
    __shared__ float scale[tail_max_chunks];
    __shared__ float reduce[dim / wave];
    const size_t head = static_cast<size_t>(blockIdx.y) * a.n_head + blockIdx.x;
    const unsigned d = threadIdx.x;
    const float *p = a.partials + head * chunks * RF_INKLING_TIER_TAIL;
    float m = -INFINITY;
    for (uint32_t c = d; c < chunks; c += dim) {
        const float2 ml =
            *reinterpret_cast<const float2 *>(p + size_t{c} * RF_INKLING_TIER_TAIL + dim);
        m = ml.y > 0.0f ? fmaxf(m, ml.x) : m;
    }
    m = combine_reduce<true>(m, reduce);
    float l = 0.0f;
    for (uint32_t c = d; c < chunks; c += dim) {
        const float2 ml =
            *reinterpret_cast<const float2 *>(p + size_t{c} * RF_INKLING_TIER_TAIL + dim);
        const float s = ml.y > 0.0f ? expf(ml.x - m) : 0.0f; // 0: an empty chunk
        scale[c] = s;
        l += s * ml.y;
    }
    l = combine_reduce<false>(l, reduce); // (its barriers order the scales)
    float acc = 0.0f;
#pragma unroll 8
    for (uint32_t c = 0; c < chunks; c++) {
        acc += scale[c] * p[size_t{c} * RF_INKLING_TIER_TAIL + d]; // an empty chunk's sums are 0
    }
    // x = s * (H y) / sqrt(dim): the store's rotation undone (H is its own inverse, up to dim)
    x[0][d] = acc;
    __syncthreads();
    hadamard<1>(x, dim);
    float *out = a.tail + head * RF_INKLING_TIER_TAIL;
    out[d] = sign_of(d) * x[0][d];
    if (d == 0) {
        out[dim] = m;
        out[dim + 1] = l;
    }
}

} // namespace

extern "C" void rf_inkling_tier_rotate(float *x)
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

extern "C" hipError_t rf_inkling_tier_store(const uint16_t *k_cache, const uint16_t *v_cache,
                                            uint32_t n_head_kv, uint32_t rows, uint32_t first_row,
                                            uint32_t tokens, rf_inkling_tier tier,
                                            hipStream_t stream)
{
    if (k_cache == nullptr || v_cache == nullptr || tier.keys == nullptr ||
        tier.values == nullptr || n_head_kv == 0 || tokens == 0 || tokens > RF_TOKENS_MAX ||
        first_row > rows || tokens > rows - first_row) {
        return hipErrorInvalidValue;
    }
    store_kernel<<<dim3(n_head_kv, tokens), dim, 0, stream>>>(k_cache, v_cache, rows, first_row,
                                                              tier);
    return hipGetLastError();
}

extern "C" hipError_t rf_inkling_tier_scan(const rf_inkling_tier_scan_args *args,
                                           hipStream_t stream)
{
    const rf_inkling_tier_scan_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.q == nullptr || a.tier.keys == nullptr || a.scores == nullptr || a.n_keys == 0 ||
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

extern "C" size_t rf_inkling_tier_tail_partials(uint32_t n_head, uint32_t max_keys,
                                                uint32_t queries)
{
    const uint32_t q = queries > 0 ? queries : 1;
    return static_cast<size_t>(q) * n_head * tail_chunks(max_keys + q - 1) * RF_INKLING_TIER_TAIL;
}

extern "C" hipError_t rf_inkling_tier_tail(const rf_inkling_tier_tail_args *args,
                                           hipStream_t stream)
{
    rf_inkling_tier_tail_args a = *args;
    a.n_queries = a.n_queries > 0 ? a.n_queries : 1;
    const uint32_t end = a.n_keys + a.n_queries - 1;
    if (a.scores == nullptr || a.threshold == nullptr || a.tier.values == nullptr ||
        a.sink == nullptr || a.partials == nullptr || a.tail == nullptr || a.n_keys == 0 ||
        a.n_queries > RF_BATCH_MAX || a.n_head_kv == 0 || a.n_head != group * a.n_head_kv ||
        a.stride < end || a.rows < end || end > RF_INKLING_ATTENTION_MAX_KEYS) {
        return hipErrorInvalidValue;
    }
    const uint32_t chunks = tail_chunks(end);
    tail_chunk_kernel<<<dim3(a.n_head_kv, chunks, a.n_queries), tail_threads, 0, stream>>>(a,
                                                                                           chunks);
    tail_combine_kernel<<<dim3(a.n_head, a.n_queries), dim, 0, stream>>>(a, chunks);
    return hipGetLastError();
}

extern "C" hipError_t rf_inkling_tier_select(const rf_inkling_tier_select_args *args,
                                             hipStream_t stream)
{
    const rf_inkling_tier_select_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.scores == nullptr || a.threshold == nullptr || a.n_keys == 0 || a.n_head == 0 ||
        queries > RF_BATCH_MAX || a.top == 0 ||
        a.stride < static_cast<size_t>(a.n_keys) + queries - 1) {
        return hipErrorInvalidValue;
    }
    select_kernel<<<queries * a.n_head, select_threads, 0, stream>>>(a);
    return hipGetLastError();
}

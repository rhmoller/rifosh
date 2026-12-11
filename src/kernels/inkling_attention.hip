// Decode and batch attention (rf_inkling_attention_prep, rf_inkling_attention): the attention
// inputs (norms, rope, the cache rows), attention over the cache in chunks with a combine, and the
// two-tier kernel that reads only the old keys a query takes.

#include "inkling_common.h"
#include "rf_inkling_ops.h"
#include "rf_inkling_tier.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

// --- Attention inputs ------------------------------------------------------------------------

// rf_inkling_attention_prep: one workgroup per head of each part, in the order q, k, v, rel.
// Each part runs the same device code as its own kernel did, so the results are the same bits.
// K or V head h of rf_inkling_attention_prep for every token: convolution, then clip (K) or
// rms_norm (V), then the f16 store. One piece, as the kernels it was:
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
__device__ void prep_kv_head(const rf_inkling_attention_prep_args &a, bool value, unsigned h)
{
    constexpr uint32_t dim = RF_INKLING_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    float *x = value ? a.v : a.k;
    const unsigned c = h * dim + threadIdx.x;
    if (threadIdx.x < dim) {
        conv_tokens(x, width, value ? a.v_conv : a.k_conv, value ? a.v_taps : a.k_taps,
                    static_cast<size_t>(a.heads_kv) * 4, dim, value ? a.v_history : a.k_history,
                    value ? a.v_backup : a.k_backup, c, a.conv_scale, a.tokens, x);
    }
    __syncthreads();
    if (value) {
        for (unsigned t = 0; t < a.tokens; t++) {
            float *head = x + t * width + static_cast<size_t>(h) * dim;
            rms_norm_row<false>(head, nullptr, dim, a.v_eps, head);
        }
    } else {
        // a wave per token
        for (unsigned t = threadIdx.x / wave; t < a.tokens; t += waves_per_group) {
            clip_row(x + t * width + static_cast<size_t>(h) * dim, nullptr, dim, threadIdx.x % wave,
                     a.qk_threshold, 1.0f);
        }
    }
    uint16_t *cache = value ? a.v_cache : a.k_cache;
    if (cache != nullptr) {
        __syncthreads();
        if (threadIdx.x < dim) {
            for (unsigned t = 0; t < a.tokens; t++) {
                const uint32_t row = a.ring > 0 ? (a.cache_pos + t) % a.ring : a.cache_pos + t;
                cache[row * width + c] = float_to_half_bits(x[t * width + c]);
            }
        }
    }
}

// rf_inkling_attention_prep: one workgroup per head of each part, in the order q, k, v, rel. Each
// part runs the same device code as its own kernel did, so the results are the same bits. tau[t]
// with constant indices only: indexing the by-value argument with a variable puts the whole
// argument struct in scratch memory (200 bytes a thread, written to DRAM on every launch; it cost
// ~1 ms a token).
__device__ float tau_of(const rf_inkling_attention_prep_args &a, unsigned t)
{
    float tau = 1.0f;
#pragma unroll
    for (unsigned i = 0; i < RF_BATCH_MAX; i++) {
        tau = i == t ? a.tau[i] : tau;
    }
    return tau;
}

// Out of place, tokens first .. end - 1 (rf_inkling_attention_prep's k_in, v_in): the convolution
// from the inputs, then prep_kv_head's clip or rms_norm and store, token by token.
// The f16 cache rows of tokens first .. end - 1, channel c, after the workgroup's prep.
__device__ void store_kv_chunk(const rf_inkling_attention_prep_args &a, bool value, unsigned c,
                               uint32_t first, uint32_t end)
{
    constexpr uint32_t dim = RF_INKLING_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    const float *x = value ? a.v : a.k;
    uint16_t *cache = value ? a.v_cache : a.k_cache;
    if (cache == nullptr) {
        return;
    }
    __syncthreads();
    if (threadIdx.x < dim) {
        for (uint32_t t = first; t < end; t++) {
            const uint32_t row = a.ring > 0 ? (a.cache_pos + t) % a.ring : a.cache_pos + t;
            cache[row * width + c] = float_to_half_bits(x[t * width + c]);
        }
    }
}

__device__ void prep_kv_head_out(const rf_inkling_attention_prep_args &a, bool value, unsigned h,
                                 uint32_t first, uint32_t end)
{
    constexpr uint32_t dim = RF_INKLING_HEAD_DIM;
    const size_t width = static_cast<size_t>(a.heads_kv) * dim;
    float *x = value ? a.v : a.k;
    const unsigned c = h * dim + threadIdx.x;
    if (threadIdx.x < dim) {
        conv_chunk(value ? a.v_in : a.k_in, width, value ? a.v_conv : a.k_conv,
                   value ? a.v_taps : a.k_taps, static_cast<size_t>(a.heads_kv) * 4, dim,
                   value ? a.v_history : a.k_history, c, a.conv_scale, first, end, a.tokens, x);
    }
    __syncthreads();
    if (value) {
        for (uint32_t t = first; t < end; t++) {
            float *head = x + t * width + static_cast<size_t>(h) * dim;
            rms_norm_row<false>(head, nullptr, dim, a.v_eps, head);
        }
    } else {
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            clip_row(x + t * width + static_cast<size_t>(h) * dim, nullptr, dim, threadIdx.x % wave,
                     a.qk_threshold, 1.0f);
        }
    }
    store_kv_chunk(a, value, c, first, end);
}

// grid (parts, chunks of RF_BATCH_MAX tokens: more than one only out of place)
__global__ __launch_bounds__(threads) void attention_prep_kernel(rf_inkling_attention_prep_args a)
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned b = blockIdx.x;
    constexpr uint32_t dim = RF_INKLING_HEAD_DIM;
    const uint32_t first = blockIdx.y * RF_BATCH_MAX;
    const uint32_t end = min(a.tokens, first + RF_BATCH_MAX);
    const auto tau = [&](uint32_t t) {
        return a.tau_tokens != nullptr ? a.tau_tokens[t] : tau_of(a, t);
    };
    if (b < a.heads) { // q: a wave per token
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            const size_t at = (static_cast<size_t>(t) * a.heads + b) * dim;
            clip_row(a.q + at, a.q_scale + static_cast<size_t>(b) * dim, dim, lane, a.qk_threshold,
                     tau(t));
        }
    } else if (b < a.heads + 2 * a.heads_kv) { // k, then v
        const unsigned h = b - a.heads;
        if (a.k_in != nullptr) {
            prep_kv_head_out(a, h >= a.heads_kv, h % a.heads_kv, first, end);
        } else {
            prep_kv_head(a, h >= a.heads_kv, h % a.heads_kv);
        }
    } else { // rel
        const unsigned h = b - a.heads - 2 * a.heads_kv;
        for (uint32_t t = first + threadIdx.x / wave; t < end; t += waves_per_group) {
            const size_t at = (static_cast<size_t>(t) * a.heads + h) * a.n_rel;
            clip_row(a.rel + at, a.rel_scale + static_cast<size_t>(h) * a.n_rel, a.n_rel, lane,
                     a.rel_threshold, tau(t));
        }
    }
}

// --- Attention -------------------------------------------------------------------------------

// Split by keys. Workgroup (g, s) takes KV head g and the RF_INKLING_ATTENTION_CHUNK keys of chunk
// lo_chunk + s, for every query that reads head g: its attention_group query heads for each of
// the T tokens, so the batch reads each key once. Per query and chunk it leaves the chunk's
// max logit m, the sum l of exp(logit - m) and the sum of exp(logit - m) v in the scratch; the
// last workgroup of head g to finish adds the chunks up in order, with the sink's zero logit.
// Which keys a token sees, the chunks they fall in and the order of every sum do not depend on
// the batch, so each token gets the bits it gets alone. (The phases are functions of their own:
// under -ffp-contract=on, a multiply fuses into an add only within one expression.)
constexpr unsigned attention_chunk = RF_INKLING_ATTENTION_CHUNK;
constexpr unsigned attention_group = 3;
constexpr unsigned attention_max_rel = 32;
// a chunk's partial: the sums, then m, then l, padded so that each partial is 16-byte aligned
constexpr unsigned attention_partial = RF_INKLING_HEAD_DIM + 4;
static_assert(attention_partial == RF_INKLING_TIER_TAIL);

// Loads a thread keeps in flight for a batch of that many tokens (`small` up to 2): the larger
// batches' sums take the registers (T = 5..8 spilled to scratch with 16).
constexpr unsigned unroll_for(unsigned batch, unsigned small)
{
    if (batch <= 2) {
        return small;
    }
    if (batch <= 3) {
        return 8;
    }
    return 4;
}
// the combine: thread (s, c) adds up dimensions 4c..4c+3 of the chunks whose index is s mod this
constexpr unsigned combine_slices = threads / (RF_INKLING_HEAD_DIM / 4);
static_assert(combine_slices * (RF_INKLING_HEAD_DIM / 4) == threads);
// the values' sums: thread (part, pair) takes dimensions 2 pair and 2 pair + 1 of the keys
// whose index is part mod value_parts
constexpr unsigned value_pairs = RF_INKLING_HEAD_DIM / 2;
constexpr unsigned value_parts = threads / value_pairs;
static_assert(value_parts == 4 && attention_chunk == 2 * RF_INKLING_HEAD_DIM);

struct attention_plan {
    uint32_t lo_chunk;
    uint32_t chunks;
    uint32_t first = 0; // the workgroups' first chunk (two-tier: the old keys' kernel did those)
};

__device__ size_t key_row(const rf_inkling_attention_args &a, uint32_t pos)
{
    return a.ring > 0 ? pos % a.ring : pos;
}

// Query i of the workgroup's KV head g (blockIdx.x): token i / attention_group's query head
// attention_group g + i % attention_group, as an index into the batch's heads.
__device__ size_t query_head(const rf_inkling_attention_args &a, unsigned i)
{
    return static_cast<size_t>(i / attention_group) * a.n_head +
           static_cast<size_t>(blockIdx.x) * attention_group + i % attention_group;
}

// Query i's partial for chunk c (of plan.chunks) in the scratch.
__device__ float *partial_of(const rf_inkling_attention_args &a, const attention_plan &plan,
                             unsigned i, uint32_t c)
{
    return a.scratch + (query_head(a, i) * plan.chunks + c) * attention_partial;
}

// A partial no key went into: the combine skips it.
__device__ void empty_partial(float *partial)
{
    partial[RF_INKLING_HEAD_DIM] = -INFINITY;
    partial[RF_INKLING_HEAD_DIM + 1] = 0.0f;
}

// The workgroup's queries into LDS: q, and each one's sink and (two-tier) threshold.
template <unsigned Q>
__device__ void load_queries(const rf_inkling_attention_args &a, float (&q)[Q][RF_INKLING_HEAD_DIM],
                             float (&sink)[Q], uint32_t (&threshold)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    for (unsigned i = threadIdx.x; i < Q * dim; i += threads) {
        q[i / dim][i % dim] = a.q[query_head(a, i / dim) * dim + i % dim];
    }
    if (threadIdx.x < Q) {
        const size_t head = query_head(a, threadIdx.x);
        sink[threadIdx.x] = a.sink[head];
        threshold[threadIdx.x] = a.scores != nullptr ? a.threshold[head] : 0;
    }
}

// key (RF_INKLING_HEAD_DIM halves) against every query: dot[i] += key . q[i], Unroll of the key's
// 16-byte pieces in flight.
template <unsigned Q, unsigned Unroll>
__device__ void key_dots(const uint4 *key, const float (&q)[Q][RF_INKLING_HEAD_DIM],
                         float (&dot)[Q])
{
#pragma unroll Unroll
    for (unsigned c = 0; c < RF_INKLING_HEAD_DIM / 8; c++) {
        const uint4 bits = key[c];
        const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
        float x[8];
#pragma unroll
        for (unsigned u = 0; u < 4; u++) {
            x[u + u] = half_bits_to_float(static_cast<uint16_t>(words[u]));
            x[u + u + 1] = half_bits_to_float(static_cast<uint16_t>(words[u] >> 16));
        }
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
#pragma unroll
            for (unsigned e = 0; e < 8; e++) {
                dot[i] += x[e] * q[i][8 * c + e];
            }
        }
    }
}

// The values' sums of thread (part, pair) added up across the parts as (0 + 2) + (1 + 3),
// through p (free by then): after, part 0's acc plus spilled(p)[i][0] is the total (added as
// it is written: added here, the batches of 4 and 5 tokens took more registers).
template <unsigned Q>
__device__ float (&spilled(float (&p)[Q][attention_chunk])) [Q][2][RF_INKLING_HEAD_DIM] {
    static_assert(sizeof(float[Q][2][RF_INKLING_HEAD_DIM]) == sizeof p);
    return *reinterpret_cast<float (*)[Q][2][RF_INKLING_HEAD_DIM]>(&p[0][0]);
}

template <unsigned Q>
__device__
    void add_parts(float2 (&acc)[Q], float (&p)[Q][attention_chunk], unsigned part, unsigned d0)
{
    float (&spill)[Q][2][RF_INKLING_HEAD_DIM] = spilled<Q>(p);
    if (part >= 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            spill[i][part & 1U][d0] = acc[i].x; // parts 2 and 3
            spill[i][part & 1U][d0 + 1] = acc[i].y;
        }
    }
    __syncthreads();
    if (part < 2) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i].x += spill[i][part][d0];
            acc[i].y += spill[i][part][d0 + 1];
        }
    }
    __syncthreads();
    if (part == 1) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            spill[i][0][d0] = acc[i].x;
            spill[i][0][d0 + 1] = acc[i].y;
        }
    }
    __syncthreads();
}

// Which queries see key pos: the batch's causal and window masks and, two-tier, a score at
// the query's threshold or above (past its `recent` newest). Whether any does.
template <unsigned Q>
__device__ bool seen_by(const rf_inkling_attention_args &a, uint32_t pos,
                        const uint32_t (&threshold)[Q], bool (&sees)[Q])
{
    bool used = false;
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const uint32_t n = a.n_keys + i / attention_group;
        sees[i] = pos < n && (a.window == 0 || n - 1 - pos < a.window);
        if (a.scores != nullptr && sees[i] && n - 1 - pos >= a.recent) {
            sees[i] = order_key(a.scores[query_head(a, i) * a.scores_stride + pos]) >= threshold[i];
        }
        used = used || sees[i];
    }
    return used;
}

// Query i's relative bias for distance d (d < a.extent): its weights rel[i] against the bias
// table's row d, from rel_row (Early, the rows loaded up front: row t is token t's) or memory.
template <unsigned Q, unsigned Rows>
__device__ float relative_bias(const rf_inkling_attention_args &a, unsigned i, uint32_t d,
                               bool rel_early, const float4 (&rel_row)[Rows][attention_max_rel / 4],
                               const float (&rel)[Q][attention_max_rel])
{
    const unsigned t = i / attention_group;
    float table = 0.0f;
    if (rel_early) {
        // past n_rel, rel[i][r] is 0 and the term adds an exact 0
#pragma unroll
        for (unsigned r4 = 0; r4 < attention_max_rel / 4; r4++) {
            const float4 b = rel_row[t < Rows ? t : 0][r4];
            table += b.x * rel[i][4 * r4];
            table += b.y * rel[i][4 * r4 + 1];
            table += b.z * rel[i][4 * r4 + 2];
            table += b.w * rel[i][4 * r4 + 3];
        }
    } else {
        const float *b = a.rel_bias + static_cast<size_t>(d) * a.n_rel;
        for (unsigned r = 0; r < a.n_rel && r < attention_max_rel; r++) {
            table += b[r] * rel[i][r];
        }
    }
    return table;
}

// Thread j's key against every query: the logits, or -inf where a query does not see it (or,
// two-tier, does not take it). Whether any query sees it.
template <unsigned T, unsigned Q, bool Early>
__device__ bool chunk_logits(const rf_inkling_attention_args &a, uint32_t pos,
                             const float (&q)[Q][RF_INKLING_HEAD_DIM],
                             const float (&rel)[Q][attention_max_rel], const float (&sink)[Q],
                             const uint32_t (&threshold)[Q], float (&logit)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    bool sees[Q];
    const bool used = seen_by<Q>(a, pos, threshold, sees);
    // Early (attention_kernel): each token's bias row (n_rel a multiple of 4, rows 16-byte
    // aligned) is loaded before the key, so the two loads' latencies overlap; after the dot,
    // the loads waited for the key's. (Elsewhere its registers cost more than it saved.)
    constexpr unsigned rel_rows = Early ? T : 1;
    const bool rel_early =
        Early && a.n_rel % 4 == 0 && (reinterpret_cast<uintptr_t>(a.rel_bias) & 15U) == 0;
    float4 rel_row[rel_rows][attention_max_rel / 4];
    if (rel_early) {
#pragma unroll
        for (unsigned t = 0; t < rel_rows; t++) {
            const uint32_t d = a.n_keys + t - 1 - pos;
            const size_t row = d < a.extent ? d : 0;
            const auto *b = reinterpret_cast<const float4 *>(a.rel_bias + row * a.n_rel);
#pragma unroll
            for (unsigned r4 = 0; r4 < attention_max_rel / 4; r4++) {
                rel_row[t][r4] = b[4 * r4 < a.n_rel ? r4 : 0];
            }
        }
    }
    float dot[Q] = {};
    if (used) {
        const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
        const auto *k = reinterpret_cast<const uint4 *>(a.k_cache + key_row(a, pos) * row_width +
                                                        static_cast<size_t>(blockIdx.x) * dim);
        key_dots<Q, unroll_for(T, dim / 8)>(k, q, dot);
    }
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        logit[i] = -INFINITY;
        if (sees[i]) {
            const uint32_t d = a.n_keys + i / attention_group - 1 - pos;
            const float table =
                d < a.extent ? relative_bias<Q, rel_rows>(a, i, d, rel_early, rel_row, rel) : 0.0f;
            const float bias = table - sink[i];
            logit[i] = dot[i] * a.scale + bias;
        }
    }
    return used;
}

// The last workgroup of KV head g: each query's chunks added up. Slice s of the threads takes
// the chunks whose absolute index (lo_chunk + c) is s mod combine_slices, in order; the slices
// are added in order after the sink. The order depends only on which chunks hold a query's
// keys, not on the batch, and chunks a query does not see (l = 0) are left out. A token's
// attention_group heads go together.
// Query i's (token i / attention_group, head of the workgroup's group i % attention_group)
// tier tail (rf_inkling_tier.h), or null.
__device__ const float *tail_of(const rf_inkling_attention_args &a, unsigned i)
{
    if (a.tail == nullptr) {
        return nullptr;
    }
    return a.tail + query_head(a, i) * attention_partial;
}

// Each query's largest chunk max (a wave a query), or the sink's 0 (exact, so in any order).
template <unsigned Q>
__device__ void combine_max(const rf_inkling_attention_args &a, const attention_plan &plan,
                            float (&max_of)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    const unsigned lane = threadIdx.x % wave;
    for (unsigned i = threadIdx.x / wave; i < Q; i += waves_per_group) {
        const float *chunk = partial_of(a, plan, i, 0);
        float m = 0.0f;
        for (uint32_t c = lane; c < plan.chunks; c += wave) {
            const float *p = chunk + static_cast<size_t>(c) * attention_partial;
            if (p[dim + 1] > 0.0f) {
                m = fmaxf(m, p[dim]);
            }
        }
        m = wave_max(m);
        if (lane == 0) {
            const float *tail = tail_of(a, i);
            max_of[i] = tail != nullptr && tail[dim + 1] > 0.0f ? fmaxf(m, tail[dim]) : m;
        }
    }
}

// Token t's slices added up in order after the sink, with the tier's tail, into out (and
// gated, with the gate).
template <unsigned Q>
__device__ void
combine_out(const rf_inkling_attention_args &a, unsigned t, const float (&max_of)[Q],
            const float4 (&slice_acc)[attention_group][combine_slices][RF_INKLING_HEAD_DIM / 4],
            const float (&slice_sum)[attention_group][combine_slices])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    for (unsigned w = threadIdx.x; w < attention_group * dim; w += threads) {
        const unsigned h = w / dim;
        const unsigned d = w % dim;
        const float m_h = max_of[t * attention_group + h];
        float total = expf(-m_h);
        float o = 0.0f;
        for (unsigned k = 0; k < combine_slices; k++) {
            total += slice_sum[h][k];
            o += reinterpret_cast<const float *>(slice_acc[h][k])[d];
        }
        const float *tail = tail_of(a, t * attention_group + h);
        if (tail != nullptr && tail[dim + 1] > 0.0f) { // the keys the tier left out
            const float scale = expf(tail[dim] - m_h);
            total += scale * tail[dim + 1];
            o += scale * tail[d];
        }
        o = o / total;
        const size_t at = query_head(a, t * attention_group + h) * dim + d;
        a.out[at] = o;
        if (a.gate != nullptr) {
            a.gated[at] = o * sigmoid(a.gate[at]); // as mul_sigmoid_kernel
        }
    }
}

template <unsigned Q>
__device__ void combine_chunks(const rf_inkling_attention_args &a, const attention_plan &plan)
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    __shared__ float max_of[Q];
    __shared__ float4 slice_acc[attention_group][combine_slices][dim / 4];
    __shared__ float slice_sum[attention_group][combine_slices];
    combine_max<Q>(a, plan, max_of);
    __syncthreads();

    const unsigned s = threadIdx.x / (dim / 4);
    const unsigned c4 = threadIdx.x % (dim / 4);
    const uint32_t c0 = (s + combine_slices - plan.lo_chunk % combine_slices) % combine_slices;
    for (unsigned t = 0; t < Q / attention_group; t++) {
        const float *chunk[attention_group];
        float m[attention_group];
        float4 acc[attention_group];
        float sum[attention_group];
#pragma unroll
        for (unsigned h = 0; h < attention_group; h++) {
            chunk[h] = partial_of(a, plan, t * attention_group + h, 0);
            m[h] = max_of[t * attention_group + h];
            acc[h] = float4{0.0f, 0.0f, 0.0f, 0.0f};
            sum[h] = 0.0f;
        }
#pragma unroll 2
        for (uint32_t c = c0; c < plan.chunks; c += combine_slices) {
#pragma unroll
            for (unsigned h = 0; h < attention_group; h++) {
                const float *p = chunk[h] + static_cast<size_t>(c) * attention_partial;
                const float2 ml = *reinterpret_cast<const float2 *>(p + dim);
                const float4 v = reinterpret_cast<const float4 *>(p)[c4];
                if (ml.y > 0.0f) {
                    const float scale = expf(ml.x - m[h]);
                    sum[h] += scale * ml.y;
                    acc[h].x += scale * v.x;
                    acc[h].y += scale * v.y;
                    acc[h].z += scale * v.z;
                    acc[h].w += scale * v.w;
                }
            }
        }
#pragma unroll
        for (unsigned h = 0; h < attention_group; h++) {
            slice_acc[h][s][c4] = acc[h];
            if (c4 == 0) {
                slice_sum[h][s] = sum[h];
            }
        }
        __syncthreads();
        combine_out<Q>(a, t, max_of, slice_acc, slice_sum);
        __syncthreads();
    }
}

// grid z > 1: workgroup z takes tokens z T .. z T + T - 1 of the batch, as if they came alone.
template <unsigned T>
__device__ rf_inkling_attention_args batch_slice(rf_inkling_attention_args a,
                                                 const attention_plan &plan)
{
    const uint32_t t0 = blockIdx.z * T;
    const size_t heads = static_cast<size_t>(t0) * a.n_head;
    a.n_keys += t0;
    a.q += heads * RF_INKLING_HEAD_DIM;
    a.rel += heads * a.n_rel;
    a.sink += heads;
    a.out += heads * RF_INKLING_HEAD_DIM;
    if (a.gate != nullptr) {
        a.gate += heads * RF_INKLING_HEAD_DIM;
        a.gated += heads * RF_INKLING_HEAD_DIM;
    }
    a.scratch += heads * plan.chunks * attention_partial;
    a.counters += static_cast<size_t>(blockIdx.z) * a.n_head_kv;
    if (a.scores != nullptr) {
        a.scores += heads * a.scores_stride;
        a.threshold += heads;
    }
    return a;
}

// Early (up to 2 tokens, not two-tier, many workgroups): phase 3's values, loaded before the
// keys so that their latency overlaps the keys' (after the barrier: vmcnt counts in order, and
// the wait for q would wait for them too). Thread (part, pair) takes 4 bytes of keys
// first + part + 4 k, or of the newest key for keys past it.
template <unsigned T, unsigned Keys>
__device__ void load_early_values(const rf_inkling_attention_args &a, uint32_t first,
                                  uint32_t (&v_bits)[Keys])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    const uint32_t newest = a.n_keys + T - 2; // the last token's own key
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    const uint16_t *v_head = a.v_cache + static_cast<size_t>(blockIdx.x) * dim +
                             2 * static_cast<size_t>(threadIdx.x % value_pairs);
    const size_t newest_row = key_row(a, newest);
    // a ring row steps by 1 a key and wraps at most once in a chunk, unless the ring is
    // shorter than one (a division per key was ~40 instructions)
    const uint32_t ring_first = a.ring > 0 ? first % a.ring : first;
    const bool ring_steps = a.ring == 0 || a.ring >= attention_chunk;
#pragma unroll
    for (unsigned k = 0; k < Keys; k++) {
        const uint32_t j = threadIdx.x / value_pairs + value_parts * k;
        uint32_t r = ring_first + j;
        if (!ring_steps) {
            r = (first + j) % a.ring;
        } else if (a.ring > 0 && r >= a.ring) {
            r -= a.ring;
        }
        const size_t row = r;
        v_bits[k] = *reinterpret_cast<const uint32_t *>(
            v_head + (first + j <= newest ? row : newest_row) * row_width);
    }
}

// The workgroup's queries into LDS: q, the relative-bias weights (0 past n_rel), and each
// query's sink and (two-tier) threshold. Written out as it is: with the index through
// query_head, or the sinks loaded first, the batches of 3 to 5 tokens ran out of registers
// (the same arithmetic, optimized in another order).
template <unsigned Q>
__device__ void load_inputs(const rf_inkling_attention_args &a, float (&q)[Q][RF_INKLING_HEAD_DIM],
                            float (&rel)[Q][attention_max_rel], float (&sink)[Q],
                            uint32_t (&threshold)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    const unsigned g = blockIdx.x;
    for (unsigned i = threadIdx.x; i < Q * dim; i += threads) {
        const unsigned qi = i / dim;
        const size_t head_at = static_cast<size_t>(qi / attention_group) * a.n_head +
                               static_cast<size_t>(g) * attention_group + qi % attention_group;
        q[qi][i % dim] = a.q[head_at * dim + i % dim];
    }
    for (unsigned i = threadIdx.x; i < Q * attention_max_rel; i += threads) {
        const unsigned qi = i / attention_max_rel;
        const unsigned r = i % attention_max_rel;
        const size_t head_at = static_cast<size_t>(qi / attention_group) * a.n_head +
                               static_cast<size_t>(g) * attention_group + qi % attention_group;
        rel[qi][r] = r < a.n_rel ? a.rel[head_at * a.n_rel + r] : 0.0f;
    }
    if (threadIdx.x < Q) {
        const size_t head = static_cast<size_t>(threadIdx.x / attention_group) * a.n_head +
                            static_cast<size_t>(g) * attention_group +
                            threadIdx.x % attention_group;
        sink[threadIdx.x] = a.sink[head];
        threshold[threadIdx.x] = a.scores != nullptr ? a.threshold[head] : 0;
    }
}

// 2. a wave per query: the chunk's max, and p = exp(logit - max) with its sum.
template <unsigned Q>
__device__ void chunk_softmax(float (&p)[Q][attention_chunk], float (&chunk_max)[Q],
                              float (&chunk_sum)[Q])
{
    const unsigned lane = threadIdx.x % wave;
    for (unsigned i = threadIdx.x / wave; i < Q; i += waves_per_group) {
        float m = -INFINITY;
        for (unsigned j = lane; j < attention_chunk; j += wave) {
            m = fmaxf(m, p[i][j]);
        }
        m = wave_max(m);
        float l = 0.0f;
        for (unsigned j = lane; j < attention_chunk; j += wave) {
            const float e = m == -INFINITY ? 0.0f : expf(p[i][j] - m);
            p[i][j] = e;
            l += e;
        }
        l = wave_sum(l);
        if (lane == 0) {
            chunk_max[i] = m;
            chunk_sum[i] = l;
        }
    }
}

// 3. thread (part, pair): dimensions 2 pair and 2 pair + 1 of p v over the keys j = part mod
//    4 (Early: v_bits are the first keys'). Keys no query uses read the last key written
//    instead (its row exists) and count as zero.
template <unsigned T, unsigned Q, bool Early, unsigned Keys>
__device__ void chunk_values(const rf_inkling_attention_args &a, uint32_t first,
                             const float (&p)[Q][attention_chunk],
                             const uint32_t (&used)[attention_chunk],
                             const uint32_t (&v_bits)[Keys], float2 (&acc)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    const unsigned pair = threadIdx.x % value_pairs;
    const unsigned part = threadIdx.x / value_pairs;
    const uint32_t newest = a.n_keys + T - 2; // the last token's own key
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        acc[i] = float2{0.0f, 0.0f};
    }
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    const uint16_t *v_head = a.v_cache + static_cast<size_t>(blockIdx.x) * dim + pair + pair;
    if constexpr (Early) {
#pragma unroll
        for (unsigned k = 0; k < Keys; k++) {
            const unsigned j = part + value_parts * k;
            const bool use = used[j] != 0;
            const uint32_t bits = v_bits[k];
            const float v0 = use ? half_bits_to_float(static_cast<uint16_t>(bits)) : 0.0f;
            const float v1 = use ? half_bits_to_float(static_cast<uint16_t>(bits >> 16)) : 0.0f;
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                acc[i].x += p[i][j] * v0;
                acc[i].y += p[i][j] * v1;
            }
        }
    }
    // fewer loads in flight for larger batches: their 2 Q sums take the registers
    constexpr unsigned unroll_v = unroll_for(T, 16);
#pragma unroll unroll_v
    for (unsigned j = Early ? attention_chunk : part; j < attention_chunk; j += value_parts) {
        const bool use = used[j] != 0;
        const uint32_t pos = use ? first + j : newest;
        const uint32_t bits =
            *reinterpret_cast<const uint32_t *>(v_head + key_row(a, pos) * row_width);
        const float v0 = use ? half_bits_to_float(static_cast<uint16_t>(bits)) : 0.0f;
        const float v1 = use ? half_bits_to_float(static_cast<uint16_t>(bits >> 16)) : 0.0f;
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            acc[i].x += p[i][j] * v0;
            acc[i].y += p[i][j] * v1;
        }
    }
}

// 4. whether this workgroup is the last of KV head g (blockIdx.x) to finish its chunk.
__device__ bool last_of_head(const rf_inkling_attention_args &a)
{
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(&a.counters[blockIdx.x], 1U) == gridDim.y - 1;
    }
    __syncthreads();
    return last;
}

template <unsigned T, bool Early = false>
__global__ __launch_bounds__(threads) void attention_kernel(rf_inkling_attention_args batch,
                                                            attention_plan plan)
{
    const rf_inkling_attention_args a = batch_slice<T>(batch, plan);
    constexpr unsigned Q = attention_group * T; // NOLINT(readability-identifier-naming)
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    __shared__ float q[Q][dim];
    __shared__ float rel[Q][attention_max_rel];
    __shared__ float sink[Q];
    __shared__ uint32_t threshold[Q];
    __shared__ float p[Q][attention_chunk];
    __shared__ uint32_t used[attention_chunk];

    const uint32_t chunk = plan.first + blockIdx.y;
    const uint32_t first = (plan.lo_chunk + chunk) * attention_chunk;
    load_inputs<Q>(a, q, rel, sink, threshold);
    __syncthreads();
    constexpr unsigned v_keys = Early ? attention_chunk / value_parts : 1;
    static_assert(!Early || T == 1);
    uint32_t v_bits[v_keys];
    if constexpr (Early) {
        load_early_values<T, v_keys>(a, first, v_bits);
    }

    // 1. thread j: the logits of key first + j
    {
        float logit[Q];
        used[threadIdx.x] =
            chunk_logits<T, Q, Early>(a, first + threadIdx.x, q, rel, sink, threshold, logit) ? 1
                                                                                              : 0;
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            p[i][threadIdx.x] = logit[i];
        }
    }
    // A chunk no query reads (most of them, two-tier) leaves an empty partial, as phases 2
    // and 3 would: the combine skips it.
    if (__syncthreads_or(static_cast<int>(used[threadIdx.x])) == 0) {
        if (threadIdx.x < Q) {
            empty_partial(partial_of(a, plan, threadIdx.x, chunk));
        }
    } else {
        __shared__ float chunk_max[Q];
        __shared__ float chunk_sum[Q];
        chunk_softmax<Q>(p, chunk_max, chunk_sum);
        __syncthreads();
        float2 acc[Q];
        chunk_values<T, Q, Early, v_keys>(a, first, p, used, v_bits, acc);
        __syncthreads(); // p is free: parts 2 and 3 leave their sums there
        const unsigned pair = threadIdx.x % value_pairs;
        const unsigned part = threadIdx.x / value_pairs;
        const unsigned d0 = pair + pair;
        add_parts<Q>(acc, p, part, d0);
        if (part == 0) {
            const float (&spill)[Q][2][dim] = spilled<Q>(p);
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                float *partial = partial_of(a, plan, i, chunk);
                partial[d0] = acc[i].x + spill[i][0][d0];
                partial[d0 + 1] = acc[i].y + spill[i][0][d0 + 1];
                if (pair == 0) {
                    partial[dim] = chunk_max[i];
                    partial[dim + 1] = chunk_sum[i];
                }
            }
        }
    }

    // 4. the last chunk of head g to finish adds them up
    if (!last_of_head(a)) {
        return;
    }
    __threadfence();
    combine_chunks<Q>(a, plan);
    if (threadIdx.x == 0) {
        a.counters[blockIdx.x] = 0;
    }
}

// --- Two-tier attention over the old keys ---------------------------------------------------

// The keys every query of the batch sees as old (past its newest `recent`) and no relative
// bias reaches: most of them left out, the rest scattered. Workgroup (g, r) takes chunks
// sparse_chunks r .. + sparse_chunks - 1 of them and leaves one partial per query in the
// first one's place (the others empty), for attention_kernel's combine:
// 1. the scores of all its keys at once, and a list of the keys some query takes, in order;
// 2. thread k: the logits of entry k (one dot product a query), the max of each query;
// 3. rounds of 256 entries: weights into LDS, then thread (part, pair) adds up the values of
//    the keys whose position is part mod 4, in order, as attention_kernel's phase 3.
// A key another query of the batch takes adds an exact 0 to a query's sums, in a place that
// changes no other term's order: each token gets the bits it gets alone.
constexpr unsigned sparse_chunks = 8;
constexpr unsigned sparse_keys = sparse_chunks * attention_chunk;
constexpr unsigned sparse_batch = 4; // value loads in flight together a thread

// The keys of a workgroup's range (positions base .. end - 1) that some query takes.
struct sparse_list {
    uint32_t list[sparse_keys];   // positions, in order
    uint32_t takers[sparse_keys]; // bit i: query i takes it
};

// 1. which queries take key base + 256 r + thread, every r at once, and the list of the keys
//    some query takes, in order. Its length.
template <unsigned Q>
__device__ uint32_t list_taken(const rf_inkling_attention_args &a, const uint32_t (&threshold)[Q],
                               uint32_t base, uint32_t end, sparse_list &s)
{
    __shared__ uint32_t counts[sparse_chunks][waves_per_group];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    uint32_t take[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        const uint32_t pos = base + r * attention_chunk + threadIdx.x;
        take[r] = 0;
        if (pos < end) {
#pragma unroll
            for (unsigned i = 0; i < Q; i++) {
                const bool taken =
                    order_key(a.scores[query_head(a, i) * a.scores_stride + pos]) >= threshold[i];
                take[r] |= (taken ? 1U : 0U) << i;
            }
        }
    }
    uint32_t ballots[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        ballots[r] = static_cast<uint32_t>(__ballot(take[r] != 0));
        if (lane == 0) {
            counts[r][w] = static_cast<uint32_t>(__popc(ballots[r]));
        }
    }
    __syncthreads();
    uint32_t n = 0; // entries before (r, w), then all of them
    uint32_t offset[sparse_chunks];
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        for (unsigned v = 0; v < waves_per_group; v++) {
            if (v == w) {
                offset[r] = n;
            }
            n += counts[r][v];
        }
    }
    const uint32_t below = (1U << lane) - 1U;
#pragma unroll
    for (unsigned r = 0; r < sparse_chunks; r++) {
        if (take[r] != 0) {
            const uint32_t k = offset[r] + static_cast<uint32_t>(__popc(ballots[r] & below));
            s.list[k] = base + r * attention_chunk + threadIdx.x;
            s.takers[k] = take[r];
        }
    }
    return n;
}

// 2. entry k's logits: -inf for the queries that do not take it.
template <unsigned T, unsigned Q>
__device__ void entry_logits(const rf_inkling_attention_args &a, const sparse_list &s, uint32_t k,
                             const float (&q)[Q][RF_INKLING_HEAD_DIM], const float (&sink)[Q],
                             float (&logit)[Q])
{
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    const uint32_t mask = s.takers[k];
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    const auto *key =
        reinterpret_cast<const uint4 *>(a.k_cache + static_cast<size_t>(s.list[k]) * row_width +
                                        static_cast<size_t>(blockIdx.x) * dim);
    float dot[Q] = {};
    // 16 (all of them) spilled
    constexpr unsigned unroll_k = unroll_for(T, dim / 8) < 8 ? unroll_for(T, dim / 8) : 8U;
    key_dots<Q, unroll_k>(key, q, dot);
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        logit[i] = ((mask >> i) & 1U) != 0 ? dot[i] * a.scale - sink[i] : -INFINITY;
    }
}

// The workgroup's largest of each thread's m[i], into range_max[i].
template <unsigned Q> __device__ void range_max_of(const float (&m)[Q], float (&range_max)[Q])
{
    __shared__ float reduce[Q][waves_per_group];
    const unsigned lane = threadIdx.x % wave;
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        const float mw = wave_max(m[i]);
        if (lane == 0) {
            reduce[i][threadIdx.x / wave] = mw;
        }
    }
    __syncthreads();
    if (threadIdx.x < Q) {
        float mq = -INFINITY;
        for (unsigned v = 0; v < waves_per_group; v++) {
            mq = fmaxf(mq, reduce[threadIdx.x][v]);
        }
        range_max[threadIdx.x] = mq;
    }
}

template <unsigned T>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): step 3's rounds stay inline (~5%)
__global__ __launch_bounds__(threads) void sparse_attention_kernel(rf_inkling_attention_args a,
                                                                   attention_plan plan,
                                                                   uint32_t old_chunks)
{
    constexpr unsigned Q = attention_group * T; // NOLINT(readability-identifier-naming)
    constexpr unsigned dim = RF_INKLING_HEAD_DIM;
    static_assert(Q <= 32);
    __shared__ float q[Q][dim];
    __shared__ float sink[Q];
    __shared__ uint32_t threshold[Q];
    __shared__ sparse_list s;
    __shared__ float p[Q][attention_chunk];
    __shared__ uint32_t class_bits[value_parts][waves_per_group];
    __shared__ float range_max[Q];
    __shared__ float part_sum[Q][value_parts];

    const unsigned lane = threadIdx.x % wave;
    const uint32_t c0 = blockIdx.y * sparse_chunks;
    const uint32_t c_end = min(c0 + sparse_chunks, old_chunks);
    load_queries<Q>(a, q, sink, threshold);
    __syncthreads();

    // 1. the keys some query takes
    const uint32_t n =
        list_taken<Q>(a, threshold, c0 * attention_chunk, c_end * attention_chunk, s);
    __syncthreads();

    // 2. the logits of entry k, and each query's max over the range
    float first_logit[Q]; // round 0's, kept for step 3
    float m[Q];
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        first_logit[i] = -INFINITY;
        m[i] = -INFINITY;
    }
    for (uint32_t k = threadIdx.x; k < n; k += threads) {
        float logit[Q];
        entry_logits<T, Q>(a, s, k, q, sink, logit);
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            m[i] = fmaxf(m[i], logit[i]);
            if (k == threadIdx.x) {
                first_logit[i] = logit[i];
            }
        }
    }
    range_max_of<Q>(m, range_max);

    // 3. rounds of 256 entries
    const unsigned pair = threadIdx.x % value_pairs;
    const unsigned part = threadIdx.x / value_pairs;
    const size_t row_width = static_cast<size_t>(a.n_head_kv) * dim;
    const uint16_t *v_head = a.v_cache + static_cast<size_t>(blockIdx.x) * dim + pair + pair;
    float2 acc[Q];
    float l[Q];
#pragma unroll
    for (unsigned i = 0; i < Q; i++) {
        acc[i] = float2{0.0f, 0.0f};
        l[i] = 0.0f;
    }
    for (uint32_t r0 = 0; r0 < n; r0 += threads) {
        const uint32_t k = r0 + threadIdx.x;
        const bool valid = k < n;
        float logit[Q];
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            logit[i] = first_logit[i];
        }
        if (r0 > 0 && valid) {
            entry_logits<T, Q>(a, s, k, q, sink, logit);
        }
        __syncthreads(); // range_max written; the last round's p and class_bits read
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            p[i][threadIdx.x] =
                valid && logit[i] != -INFINITY ? expf(logit[i] - range_max[i]) : 0.0f;
        }
        const uint32_t cls = valid ? s.list[k] % value_parts : value_parts;
#pragma unroll
        for (unsigned c = 0; c < value_parts; c++) {
            const auto bits = static_cast<uint32_t>(__ballot(cls == c));
            if (lane == 0) {
                class_bits[c][threadIdx.x / wave] = bits;
            }
        }
        __syncthreads();
        // this part's entries in order (class_bits[part], wave by wave), sparse_batch loads at
        // a time; a slot past the last reads entry r0 and adds p * 0, an exact 0. (Inline: as
        // a function of its own, the kernel took ~5% longer.)
        unsigned v = 0;
        uint32_t bits = class_bits[part][0];
        for (;;) {
            unsigned es[sparse_batch];
            bool ok[sparse_batch];
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                while (bits == 0 && v + 1 < waves_per_group) {
                    v++;
                    bits = class_bits[part][v];
                }
                ok[b] = bits != 0;
                es[b] = ok[b] ? wave * v + static_cast<unsigned>(__builtin_ctz(bits)) : 0U;
                bits &= bits - 1;
            }
            if (!ok[0]) {
                break;
            }
            uint32_t vb[sparse_batch];
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                vb[b] = *reinterpret_cast<const uint32_t *>(
                    v_head + static_cast<size_t>(s.list[r0 + es[b]]) * row_width);
            }
#pragma unroll
            for (unsigned b = 0; b < sparse_batch; b++) {
                const unsigned e = es[b];
                const float v0 = ok[b] ? half_bits_to_float(static_cast<uint16_t>(vb[b])) : 0.0f;
                const float v1 =
                    ok[b] ? half_bits_to_float(static_cast<uint16_t>(vb[b] >> 16)) : 0.0f;
#pragma unroll
                for (unsigned i = 0; i < Q; i++) {
                    const float pe = ok[b] ? p[i][e] : 0.0f;
                    acc[i].x += pe * v0;
                    acc[i].y += pe * v1;
                    l[i] += pe;
                }
            }
        }
    }
    __syncthreads(); // p is free: the parts' sums go there, added as (0 + 2) + (1 + 3)

    const unsigned d0 = pair + pair;
    if (pair == 0) {
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            part_sum[i][part] = l[i];
        }
    }
    add_parts<Q>(acc, p, part, d0);
    if (part == 0) {
        const float (&spill)[Q][2][dim] = spilled<Q>(p);
#pragma unroll
        for (unsigned i = 0; i < Q; i++) {
            float *partial = partial_of(a, plan, i, c0);
            partial[d0] = acc[i].x + spill[i][0][d0];
            partial[d0 + 1] = acc[i].y + spill[i][0][d0 + 1];
            if (pair == 0) {
                partial[dim] = range_max[i];
                partial[dim + 1] =
                    (part_sum[i][0] + part_sum[i][2]) + (part_sum[i][1] + part_sum[i][3]);
            }
        }
    }
    // the range's other chunks: empty
    for (unsigned e = threadIdx.x; e < Q * (c_end - c0 - 1); e += threads) {
        empty_partial(partial_of(a, plan, e % Q, c0 + 1 + e / Q));
    }
}

} // namespace

extern "C" hipError_t rf_inkling_attention_prep(const rf_inkling_attention_prep_args *args,
                                                hipStream_t stream)
{
    rf_inkling_attention_prep_args a = *args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    const bool out_of_place = a.k_in != nullptr;
    if (!(a.qk_threshold > 0.0f) || !(a.rel_threshold > 0.0f) || a.n_rel > RF_INKLING_HEAD_DIM ||
        a.heads == 0 || a.heads_kv == 0 || out_of_place != (a.v_in != nullptr) ||
        (out_of_place &&
         (a.k_in == a.k || a.v_in == a.v || a.k_backup != nullptr || a.v_backup != nullptr)) ||
        a.tokens > (out_of_place ? uint32_t{RF_TOKENS_MAX} : uint32_t{RF_BATCH_MAX}) ||
        (a.tokens > RF_BATCH_MAX && a.tau_tokens == nullptr)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(2 * (a.heads + a.heads_kv),
                    out_of_place ? groups_for(a.tokens, RF_BATCH_MAX) : 1);
    attention_prep_kernel<<<grid, threads, 0, stream>>>(a);
    return hipGetLastError();
}

namespace
{

uint32_t attention_chunks(uint32_t keys)
{
    return (keys + attention_chunk - 1) / attention_chunk;
}

} // namespace

extern "C" size_t rf_inkling_attention_scratch(uint32_t n_head, uint32_t max_keys, uint32_t queries)
{
    const uint32_t q = queries > 0 ? queries : 1;
    return static_cast<size_t>(q) * n_head * (attention_chunks(max_keys + q - 1) + 1) *
           attention_partial;
}

namespace
{

// Query t0 on of a, as the first of its own batch.
rf_inkling_attention_args attention_from(const rf_inkling_attention_args &a, uint32_t t0)
{
    rf_inkling_attention_args b = a;
    const size_t heads = static_cast<size_t>(t0) * a.n_head;
    b.n_keys += t0;
    b.q += heads * RF_INKLING_HEAD_DIM;
    b.rel += heads * a.n_rel;
    b.sink += heads;
    b.out += heads * RF_INKLING_HEAD_DIM;
    if (a.gate != nullptr) {
        b.gate += heads * RF_INKLING_HEAD_DIM;
        b.gated += heads * RF_INKLING_HEAD_DIM;
    }
    return b;
}

// The chunks from the first query's oldest key to the newest key of query `queries` - 1.
attention_plan plan_for(const rf_inkling_attention_args &a, uint32_t queries)
{
    const uint32_t lo = a.window > 0 && a.n_keys > a.window ? a.n_keys - a.window : 0;
    const uint32_t hi = a.n_keys + queries - 1;
    return {lo / attention_chunk, (hi - 1) / attention_chunk - lo / attention_chunk + 1};
}

bool plan_fits(const rf_inkling_attention_args &a, uint32_t queries, const attention_plan &plan)
{
    return static_cast<size_t>(queries) * a.n_head * plan.chunks * attention_partial <=
           a.scratch_floats;
}

constexpr unsigned early_groups = 128; // 3 per CU on gfx1151: a loss at 88, a gain from 128

// Up to RF_BATCH_MAX queries.
hipError_t attention_batch(const rf_inkling_attention_args &a, uint32_t queries, hipStream_t stream)
{
    attention_plan plan = plan_for(a, queries);
    if (!plan_fits(a, queries, plan)) {
        return hipErrorInvalidValue;
    }
    // One chunk makes one workgroup per KV head: then one per token too, each reading the keys
    // (cheaper than the single workgroup's latency: 55.1 against 57.9 ms for a batch of 8 at
    // position 64; splitting at 2 to 5 chunks was slower)
    const bool split = queries > 1 && plan.chunks == 1;
    if (split) {
        attention_kernel<1>
            <<<dim3(a.n_head_kv, plan.chunks, queries), threads, 0, stream>>>(a, plan);
        return hipGetLastError();
    }
    // two-tier: the old keys (before every query's newest `recent`, past the bias) on their own
    uint32_t old_chunks = 0;
    if (a.scores != nullptr && a.window == 0 && a.ring == 0) {
        const uint32_t reach = a.recent > a.extent ? a.recent : a.extent;
        old_chunks = a.n_keys > reach ? (a.n_keys - reach) / attention_chunk : 0;
    }
    if (old_chunks > 0) {
        const dim3 sparse_grid(a.n_head_kv, (old_chunks + sparse_chunks - 1) / sparse_chunks);
        switch (queries) {
        case 1:
            sparse_attention_kernel<1><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 2:
            sparse_attention_kernel<2><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 3:
            sparse_attention_kernel<3><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 4:
            sparse_attention_kernel<4><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 5:
            sparse_attention_kernel<5><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 6:
            sparse_attention_kernel<6><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        case 7:
            sparse_attention_kernel<7><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        default:
            sparse_attention_kernel<8><<<sparse_grid, threads, 0, stream>>>(a, plan, old_chunks);
            break;
        }
        plan.first = old_chunks;
    }
    const dim3 grid(a.n_head_kv, plan.chunks - plan.first);
    // Values loaded with the keys when the workgroups fill the GPU: at 30000 keys, 748 -> 660 us
    // a layer; with 8 to 40 workgroups slower (a guess: their latency chains are the limit).
    const bool early = a.scores == nullptr && grid.x * grid.y >= early_groups;
    switch (queries) {
    case 1:
        if (early) {
            attention_kernel<1, true><<<grid, threads, 0, stream>>>(a, plan);
        } else {
            attention_kernel<1><<<grid, threads, 0, stream>>>(a, plan);
        }
        break;
    case 2:
        attention_kernel<2><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 3:
        attention_kernel<3><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 4:
        attention_kernel<4><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 5:
        attention_kernel<5><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 6:
        attention_kernel<6><<<grid, threads, 0, stream>>>(a, plan);
        break;
    case 7:
        attention_kernel<7><<<grid, threads, 0, stream>>>(a, plan);
        break;
    default:
        attention_kernel<8><<<grid, threads, 0, stream>>>(a, plan);
        break;
    }
    return hipGetLastError();
}

} // namespace

extern "C" hipError_t rf_inkling_attention(const rf_inkling_attention_args *args,
                                           hipStream_t stream)
{
    const rf_inkling_attention_args &a = *args;
    const uint32_t queries = a.n_queries > 0 ? a.n_queries : 1;
    if (a.n_keys == 0 || queries > RF_TOKENS_MAX ||
        a.n_keys + queries - 1 > RF_INKLING_ATTENTION_MAX_KEYS || a.n_head_kv == 0 ||
        a.n_head != attention_group * a.n_head_kv || a.n_rel > attention_max_rel ||
        a.scratch == nullptr || a.counters == nullptr ||
        (a.scores != nullptr && (queries > RF_BATCH_MAX || a.threshold == nullptr ||
                                 a.scores_stride < a.n_keys + queries - 1)) ||
        (a.tail != nullptr && a.scores == nullptr) || a.out == nullptr || a.gated16 != nullptr ||
        (a.ring > 0 && (a.window == 0 || a.ring < a.window + queries - 1))) {
        return hipErrorInvalidValue;
    }
    if (queries <= RF_BATCH_MAX) {
        return attention_batch(a, queries, stream);
    }
    // Groups of RF_BATCH_MAX side by side (grid z), each as a batch of its own; as many to a
    // launch as the counters and scratch hold. Then the rest as a batch.
    const uint32_t full = queries / RF_BATCH_MAX * RF_BATCH_MAX;
    for (uint32_t t0 = 0; t0 < full;) {
        const rf_inkling_attention_args b = attention_from(a, t0);
        uint32_t groups = (full - t0) / RF_BATCH_MAX;
        groups =
            groups < RF_INKLING_ATTENTION_GROUPS ? groups : uint32_t{RF_INKLING_ATTENTION_GROUPS};
        attention_plan plan = plan_for(b, groups * RF_BATCH_MAX);
        while (groups > 1 && !plan_fits(b, groups * RF_BATCH_MAX, plan)) {
            groups--;
            plan = plan_for(b, groups * RF_BATCH_MAX);
        }
        if (!plan_fits(b, groups * RF_BATCH_MAX, plan)) {
            return hipErrorInvalidValue;
        }
        attention_kernel<RF_BATCH_MAX>
            <<<dim3(a.n_head_kv, plan.chunks, groups), threads, 0, stream>>>(b, plan);
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) {
            return e;
        }
        t0 += groups * RF_BATCH_MAX;
    }
    return full < queries ? attention_batch(attention_from(a, full), queries - full, stream)
                          : hipSuccess;
}

// The Qwen4 attention for decode passes (rf_qwen4_ops.h): rope, the output gate, attention in
// chunks of the positions a token sees, and QSA's indexer: pooled keys, scores and selection.
// The prefill pass's are in qwen4_prefill.hip.

#include "prim/wmma_blocks.h"
#include "qwen4_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace
{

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

// A head's row at position pos turned in place, by the workgroup's first dims / 2 threads.
__device__ void rope_row(float *row, uint32_t dims, uint32_t pos, float theta_scale)
{
    const unsigned i = threadIdx.x;
    const unsigned half = dims / 2;
    if (i >= half) {
        return;
    }
    float theta = static_cast<float>(pos);
    for (unsigned t = 0; t < i; t++) {
        theta *= theta_scale;
    }
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = row[i];
    const float x1 = row[i + half];
    row[i] = x0 * c - x1 * s;
    row[i + half] = x0 * s + x1 * c;
}

// 3D interleaved M-RoPE (GGML_ROPE_TYPE_IMROPE) on a head's row in place.
__device__ void mrope_row(float *row, uint32_t dims, rf_qwen4_mpos mp, uint32_t sec_y,
                          uint32_t sec_x, float theta_scale)
{
    const unsigned i = threadIdx.x;
    const unsigned half = dims / 2;
    if (i >= half) {
        return;
    }
    uint32_t pos = mp.t;
    if (i % 3 == 1 && i < 3 * sec_y) {
        pos = mp.y;
    } else if (i % 3 == 2 && i < 3 * sec_x) {
        pos = mp.x;
    }
    float theta = static_cast<float>(pos);
    for (unsigned t = 0; t < i; t++) {
        theta *= theta_scale;
    }
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = row[i];
    const float x1 = row[i + half];
    row[i] = x0 * c - x1 * s;
    row[i + half] = x0 * s + x1 * c;
}

// Workgroup (head, token).
__global__ void rope_kernel(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                            uint32_t pos, uint32_t pos_step, float theta_scale)
{
    rope_row(x + (static_cast<size_t>(blockIdx.y) * heads + blockIdx.x) * head_dim, dims,
             pos + blockIdx.y * pos_step, theta_scale);
}

__global__ void mrope_kernel(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                             const rf_qwen4_mpos *mpos, uint32_t sec_y, uint32_t sec_x,
                             float theta_scale)
{
    mrope_row(x + (static_cast<size_t>(blockIdx.y) * heads + blockIdx.x) * head_dim, dims,
              mpos[blockIdx.y], sec_y, sec_x, theta_scale);
}

__device__ inline uint32_t quant_q4_nibble(float v, float inv_scale)
{
    int q = static_cast<int>(rintf(v * inv_scale));
    if (q > 7) {
        q = 7;
    } else if (q < -7) {
        q = -7;
    }
    return static_cast<uint32_t>(q + 8);
}

// Packs a 256-dim row (8 waves x 32 lanes) into 144 B (128 B nibbles + 16 B fp16 scales).
__device__ inline void store_q4_head_256(float val, uint8_t *dst)
{
    const unsigned g = threadIdx.x / wave;
    const unsigned lane = threadIdx.x % wave;
    const float m = wave_max(fabsf(val));
    const _Float16 sc_h = static_cast<_Float16>(m * (1.0f / 7.0f));
    const float sc_f = static_cast<float>(sc_h);
    const float inv = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
    const uint32_t q = quant_q4_nibble(val, inv);
    const uint32_t q_hi = __shfl_xor(q, 4, wave);
    const uint32_t b0 = q | (q_hi << 4U);
    const uint32_t b1 = __shfl_xor(b0, 1, wave);
    const uint32_t b2 = __shfl_xor(b0, 2, wave);
    const uint32_t b3 = __shfl_xor(b1, 2, wave);
    if ((lane & 7U) == 0U) {
        reinterpret_cast<uint32_t *>(dst)[g * 4U + (lane >> 3U)] =
            b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
    }
    if (lane == 0U) {
        reinterpret_cast<_Float16 *>(dst + 128U)[g] = sc_h;
    }
}

__global__ __launch_bounds__(threads) void kv_store_q4_kernel(const float *k, const float *v,
                                                              uint32_t kv_heads, uint8_t *k_q4,
                                                              uint8_t *v_q4)
{
    const size_t t = blockIdx.y;
    const size_t h = blockIdx.x;
    const size_t row = t * kv_heads + h;
    const unsigned i = threadIdx.x;
    const size_t src = row * threads + i;
    const size_t dst = row * RF_QWEN4_KV_Q4_HEAD_BYTES;
    store_q4_head_256(k[src], k_q4 + dst);
    store_q4_head_256(v[src], v_q4 + dst);
}

// rf_qwen4_attention_prep. Workgroup (row, token), a thread a dimension: the query heads, then
// the key heads, then the value heads. A head's norm, its turn and its f16/q4 one after another,
// each as its own kernel computes it, from memory after a barrier.
__global__ __launch_bounds__(threads) void attention_prep_kernel(rf_qwen4_attention_prep_args a,
                                                                 float theta_scale)
{
    const size_t t = blockIdx.y;
    const unsigned b = blockIdx.x;
    const unsigned i = threadIdx.x;
    const size_t kv_token = static_cast<size_t>(a.kv_heads) * a.dim;
    if (b >= a.heads + a.kv_heads) {
        const size_t h = b - a.heads - a.kv_heads;
        const size_t at = t * kv_token + h * a.dim + i;
        const float val = i < a.dim ? a.v[at] : 0.0f;
        if (a.v_cache != nullptr && i < a.dim) {
            a.v_cache[at] = float_to_half_bits(val);
        }
        if (a.v_cache_q4 != nullptr) {
            const size_t qoff = (t * a.kv_heads + h) * RF_QWEN4_KV_Q4_HEAD_BYTES;
            store_q4_head_256(val, a.v_cache_q4 + qoff);
        }
        return;
    }
    const bool key = b >= a.heads;
    const size_t h = key ? b - a.heads : b;
    const float *row =
        key ? a.k + t * kv_token + h * a.dim : a.q_full + t * a.q_token + h * a.q_stride;
    float *out = key ? a.k + t * kv_token + h * a.dim : a.q + (t * a.heads + h) * a.dim;
    float v[norm_per_thread];
#pragma unroll
    for (unsigned j = 0; j < norm_per_thread; j++) {
        const unsigned at = i + j * threads;
        v[j] = at < a.dim ? row[at] : 0.0f;
    }
    norm_values(v, a.dim, key ? a.k_norm : a.q_norm, a.eps, 1.0f, out);
    __syncthreads();
    if (a.mpos != nullptr) {
        mrope_row(out, a.rope_dims, a.mpos[t], a.mrope_sec_y, a.mrope_sec_x, theta_scale);
    } else {
        rope_row(out, a.rope_dims, a.pos + static_cast<uint32_t>(t), theta_scale);
    }
    if (!key) {
        return;
    }
    __syncthreads();
    const float kval = i < a.dim ? out[i] : 0.0f;
    if (a.k_cache != nullptr && i < a.dim) {
        a.k_cache[t * kv_token + h * a.dim + i] = float_to_half_bits(kval);
    }
    if (a.k_cache_q4 != nullptr) {
        const size_t qoff = (t * a.kv_heads + h) * RF_QWEN4_KV_Q4_HEAD_BYTES;
        store_q4_head_256(kval, a.k_cache_q4 + qoff);
    }
}

// Decode attention in chunks of the positions a token sees: workgroup (kv head, chunk,
// token), a wave a query head of the kv head's group; the chunk's positions in tiles of a
// wave's width, keys through LDS (a lane a position), values from memory (a thread a
// dimension).
constexpr unsigned attn_chunk = RF_QWEN4_ATTENTION_CHUNK;
constexpr unsigned attn_tile = wave;
constexpr unsigned attn_group_max = waves_per_group;
constexpr unsigned attn_dim_max = threads;
constexpr unsigned attn_row_words = attn_dim_max / 2 + 1; // a key row in LDS, padded
static_assert(attn_chunk % attn_tile == 0 && attn_chunk <= threads);
constexpr size_t grid_y_max = 65535; // a grid's second dimension

// How many positions token t sees, and in how many chunks.
__device__ uint32_t attn_seen(const rf_qwen4_attention_args &a, size_t t)
{
    return a.visible != nullptr ? a.visible[t * a.visible_stride]
                                : a.n_kv + static_cast<uint32_t>(t);
}

__host__ __device__ uint32_t attn_chunks_of(uint32_t seen)
{
    return seen / attn_chunk + (seen % attn_chunk != 0 ? 1U : 0U);
}

struct attn_shared {
    float q[attn_group_max][attn_dim_max];
    uint32_t key[attn_tile][attn_row_words]; // f16 pairs
    float weight[attn_group_max][attn_tile];
    float rescale[attn_group_max];
    uint32_t at[attn_chunk]; // the chunk's positions
};

__device__ inline const uint16_t *kv_f16_head_ptr(const rf_qwen4_attention_args &a, bool is_v,
                                                  uint32_t pos, size_t width, size_t head_at)
{
    const bool in_pfx = a.prefix_len > 0U && pos < a.prefix_len;
    const void *pfx_ptr = is_v ? a.prefix_v : a.prefix_k;
    const void *tail_ptr = is_v ? a.v_cache : a.k_cache;
    const auto *base = static_cast<const uint16_t *>(in_pfx ? pfx_ptr : tail_ptr);
    const uint32_t slot = in_pfx ? pos : pos - a.prefix_len;
    return base + static_cast<size_t>(slot) * width + head_at;
}

__device__ inline const uint8_t *kv_q4_head_ptr(const rf_qwen4_attention_args &a, bool is_v,
                                                uint32_t pos, unsigned kvh)
{
    const bool in_pfx = a.prefix_len > 0U && pos < a.prefix_len;
    const void *pfx_ptr = is_v ? a.prefix_v : a.prefix_k;
    const void *tail_ptr = is_v ? a.v_cache_q4 : a.k_cache_q4;
    const auto *base = static_cast<const uint8_t *>(in_pfx ? pfx_ptr : tail_ptr);
    const uint32_t slot = in_pfx ? pos : pos - a.prefix_len;
    return base + (static_cast<size_t>(slot) * a.kv_heads + kvh) * RF_QWEN4_KV_Q4_HEAD_BYTES;
}

__device__ __forceinline__ void unpack_q4_group32_words(uint4 kw, _Float16 sc_h, uint32_t *dst16)
{
    const half2 sc{sc_h, sc_h};
    constexpr half2 bias{1032.0f16, 1032.0f16};
    const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
#pragma unroll
    for (unsigned u = 0U; u < 4U; u++) {
        const uint32_t lo = words[u] & 0x0F0F0F0FU;
        const uint32_t hi = (words[u] >> 4U) & 0x0F0F0F0FU;
        const half2 h0 = (plus_1024(lo, 0) - bias) * sc;
        const half2 h1 = (plus_1024(lo, 1) - bias) * sc;
        const half2 h2 = (plus_1024(hi, 0) - bias) * sc;
        const half2 h3 = (plus_1024(hi, 1) - bias) * sc;
        dst16[u * 4U + 0U] = __builtin_bit_cast(uint32_t, h0);
        dst16[u * 4U + 1U] = __builtin_bit_cast(uint32_t, h1);
        dst16[u * 4U + 2U] = __builtin_bit_cast(uint32_t, h2);
        dst16[u * 4U + 3U] = __builtin_bit_cast(uint32_t, h3);
    }
}

// The keys of the tile's n positions from sh.at[at] into LDS: every load issued before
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
        const uint32_t p = sh.at[at + (j < n ? j : 0)];
        const auto *row =
            reinterpret_cast<const uint32_t *>(kv_f16_head_ptr(a, false, p, width, head_at));
        // unconditional (the row is one the tile has), so that the loads go out together
        const uint32_t word = row[i % words];
        got[k] = j < n ? word : 0U;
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

// The words holding dimension d (this thread's) of the tile's values, each its own register
// and all loaded at once (f16 loads went two to a register, each waiting for the last: 32
// round trips a tile, ~10 us); issued before the keys', so that the two wait together.
__device__ void attn_load_values(const rf_qwen4_attention_args &a, size_t width, size_t head_at,
                                 uint32_t at, uint32_t n, const attn_shared &sh,
                                 uint32_t (&word)[attn_tile])
{
    const unsigned d = threadIdx.x < a.head_dim ? threadIdx.x : 0;
#pragma unroll
    for (unsigned j = 0; j < attn_tile; j++) {
        const uint32_t p = sh.at[at + (j < n ? j : 0)];
        word[j] =
            reinterpret_cast<const uint32_t *>(kv_f16_head_ptr(a, true, p, width, head_at))[d / 2];
    }
}

// Adds values unpacked in sh.key (reused as [tile][129] f16 pairs) into o.
__device__ void attn_add_values_lds(uint32_t n, unsigned group, const attn_shared &sh,
                                    float (&o)[attn_group_max])
{
    const unsigned w_idx = threadIdx.x / 2U;
    const unsigned shift = (threadIdx.x % 2U) * 16U;
    float v[attn_tile];
#pragma unroll
    for (unsigned j = 0; j < attn_tile; j++) {
        v[j] = j < n ? half_bits_to_float(static_cast<uint16_t>(sh.key[j][w_idx] >> shift)) : 0.0f;
    }
#pragma unroll
    for (unsigned g = 0; g < attn_group_max; g++) {
        if (g < group) {
            o[g] *= sh.rescale[g];
#pragma unroll
            for (unsigned j = 0; j < attn_tile; j++) {
                o[g] += sh.weight[g][j] * v[j];
            }
        }
    }
}

// The tile's values (attn_load_values' words) into o (a thread a dimension d, o[g] head g's):
// rescaled, then the tile's weighted values added in position order.
__device__ void attn_add_values(uint32_t n, unsigned group, const attn_shared &sh,
                                const uint32_t (&word)[attn_tile], float (&o)[attn_group_max])
{
    const unsigned shift = (threadIdx.x % 2) * 16;
    float v[attn_tile];
#pragma unroll
    for (unsigned j = 0; j < attn_tile; j++) {
        v[j] = j < n ? half_bits_to_float(static_cast<uint16_t>(word[j] >> shift)) : 0.0f;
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

// The chunk's part for each head g of the group, at part (rows of head_dim + 2 floats, a head's
// chunks_max apart): its max and sum (from the head's wave), then its unnormalized output.
__device__ void attn_store(float *part, size_t chunks_max, unsigned head_dim, unsigned group,
                           const attn_running &run, const float (&o)[attn_group_max])
{
    const unsigned lane = threadIdx.x % wave;
    const unsigned h = threadIdx.x / wave;
    const size_t row = head_dim + 2;
    if (h < group && lane == 0) {
        float *ms = part + h * chunks_max * row;
        ms[0] = run.max;
        ms[1] = run.sum;
    }
#pragma unroll
    for (unsigned g = 0; g < attn_group_max; g++) {
        if (g < group && threadIdx.x < head_dim) {
            part[g * chunks_max * row + 2 + threadIdx.x] = o[g];
        }
    }
}

template <bool Q4>
__global__ __launch_bounds__(threads) void attention_chunk_kernel(rf_qwen4_attention_args a,
                                                                  uint32_t chunks_max)
{
    __shared__ attn_shared sh;
    const unsigned kvh = blockIdx.x;
    const unsigned chunk = blockIdx.y;
    const size_t t = blockIdx.z;
    const uint32_t seen = attn_seen(a, t);
    const uint32_t first = chunk * attn_chunk;
    if (first >= seen) {
        return;
    }
    const uint32_t count = seen - first < attn_chunk ? seen - first : attn_chunk;
    const unsigned group = a.heads / a.kv_heads;
    const unsigned h = threadIdx.x / wave; // the wave's head in the group
    const size_t width = static_cast<size_t>(a.kv_heads) * a.head_dim;
    const size_t head_at = static_cast<size_t>(kvh) * a.head_dim;
    const size_t first_head = t * a.heads + static_cast<size_t>(kvh) * group;
    attn_load_queries(a.q + first_head * a.head_dim, group * a.head_dim, a.head_dim, sh);
    if (threadIdx.x < count) {
        sh.at[threadIdx.x] = a.visible != nullptr
                                 ? a.visible[t * a.visible_stride + 1 + first + threadIdx.x]
                                 : first + threadIdx.x;
    }
    __syncthreads();
    attn_running run;
    float o[attn_group_max] = {};
    for (uint32_t at = 0; at < count; at += attn_tile) {
        const uint32_t n = count - at < attn_tile ? count - at : attn_tile;
        if constexpr (Q4) {
            // 256 threads = 32 keys x 8 groups of 32 dims: load both K and V in parallel upfront.
            const unsigned j = (threadIdx.x / 8U) % attn_tile;
            const unsigned grp = threadIdx.x % 8U;
            const size_t grp_off = static_cast<size_t>(grp) * 16U;
            uint4 k_nib = {0x88888888U, 0x88888888U, 0x88888888U, 0x88888888U};
            _Float16 k_sc = static_cast<_Float16>(0.0f);
            uint4 v_nib = {0x88888888U, 0x88888888U, 0x88888888U, 0x88888888U};
            _Float16 v_sc = static_cast<_Float16>(0.0f);
            if (j < n) {
                const uint32_t p = sh.at[at + j];
                const uint8_t *kp = kv_q4_head_ptr(a, false, p, kvh);
                const uint8_t *vp = kv_q4_head_ptr(a, true, p, kvh);
                k_nib = reinterpret_cast<const uint4 *>(kp)[grp];
                k_sc = reinterpret_cast<const _Float16 *>(kp + 128U)[grp];
                v_nib = reinterpret_cast<const uint4 *>(vp)[grp];
                v_sc = reinterpret_cast<const _Float16 *>(vp + 128U)[grp];
            }
            unpack_q4_group32_words(k_nib, k_sc, &sh.key[j][grp_off]);
            __syncthreads();
            if (h < group) {
                attn_tile_weights(a, h, n, run, sh);
            }
            __syncthreads();
            unpack_q4_group32_words(v_nib, v_sc, &sh.key[j][grp_off]);
            __syncthreads();
            attn_add_values_lds(n, group, sh, o);
            __syncthreads();
        } else {
            uint32_t values[attn_tile];
            attn_load_values(a, width, head_at, at, n, sh, values);
            attn_load_keys(a, width, head_at, at, n, sh);
            if (h < group) {
                attn_tile_weights(a, h, n, run, sh);
            }
            __syncthreads();
            if (threadIdx.x < a.head_dim) {
                attn_add_values(n, group, sh, values, o);
            }
            __syncthreads();
        }
    }
    attn_store(a.partial + (first_head * chunks_max + chunk) * (a.head_dim + 2), chunks_max,
               a.head_dim, group, run, o);
}

// Workgroup (head, token), a thread a dimension: the chunks' parts merged in order. The
// chunks' maxima by a thread each, then their weights through LDS a round of `threads` at a
// time, so that the values' loads go out together (a chunk at a time they took 15 us for 65).
__global__ __launch_bounds__(threads) void attention_combine_kernel(rf_qwen4_attention_args a,
                                                                    uint32_t chunks_max)
{
    __shared__ float weight[threads];   // a chunk's e
    __shared__ float weighted[threads]; // and its sum times e
    const unsigned h = blockIdx.x;
    const size_t t = blockIdx.y;
    const unsigned d = threadIdx.x < a.head_dim ? threadIdx.x : 0;
    const uint32_t chunks = attn_chunks_of(attn_seen(a, t));
    const size_t row = a.head_dim + 2;
    const float *part = a.partial + (t * a.heads + h) * chunks_max * row;
    float m = -INFINITY;
    for (uint32_t c = threadIdx.x; c < chunks; c += threads) {
        const float *ms = part + c * row;
        m = ms[1] > 0.0f ? fmaxf(m, ms[0]) : m; // an empty part (sum 0) adds nothing
    }
    m = group_max(m);
    float sum = 0.0f;
    float o = 0.0f;
    for (uint32_t base = 0; base < chunks; base += threads) {
        const uint32_t c = base + threadIdx.x;
        if (c < chunks) {
            const float *ms = part + c * row;
            const float e = ms[1] > 0.0f ? expf(ms[0] - m) : 0.0f;
            weight[threadIdx.x] = e;
            weighted[threadIdx.x] = ms[1] * e;
        }
        __syncthreads();
        const uint32_t n = chunks - base < threads ? chunks - base : threads;
#pragma unroll 16
        for (uint32_t k = 0; k < n; k++) {
            sum += weighted[k];
            o += part[(base + k) * row + 2 + d] * weight[k];
        }
        __syncthreads();
    }
    if (threadIdx.x < a.head_dim) {
        float r = o / sum;
        if (a.gate != nullptr) { // as mul_sigmoid_kernel
            r = r * sigmoid(a.gate[t * a.gate_token + h * a.gate_stride + d]);
        }
        a.out[(t * a.heads + h) * a.head_dim + d] = r;
    }
}

// --- QSA indexer -----------------------------------------------------------------------------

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

// Workgroup per row (up to 256 dims): per-row symmetric INT8 quantization + FP32 scale.
__global__ __launch_bounds__(threads) void quantize_i8_kernel(const float *x, uint32_t dim,
                                                              int8_t *out, float *scales)
{
    const size_t row = blockIdx.x;
    const unsigned i = threadIdx.x;
    const float v = i < dim ? x[row * dim + i] : 0.0f;
    const float max_abs = group_max(fabsf(v));
    const float sc = max_abs * (1.0f / 127.0f);
    const float inv = max_abs > 0.0f ? 127.0f / max_abs : 0.0f;
    if (i < dim) {
        int q = static_cast<int>(rintf(v * inv));
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        out[row * dim + i] = static_cast<int8_t>(q);
    }
    if (i == 0U) {
        scales[row] = sc;
    }
}

constexpr unsigned index_q_max = 1024;
constexpr unsigned index_dim_max = 128;
constexpr unsigned index_words = index_dim_max / 8;     // a key row's 16-byte words, at most (F16)
constexpr unsigned index_i8_words = index_dim_max / 16; // 16-byte words for INT8 (half the bytes)
constexpr unsigned index_threads = 64;                  // 100 workgroups for 6400 blocks, not 25

__device__ inline float index_score_eval_i8(const float *qs, const rf_qwen4_index_args &a,
                                            bool in_pfx, size_t slot)
{
    const auto *base =
        static_cast<const int8_t *>(in_pfx ? a.prefix_keys : static_cast<const void *>(a.keys_i8));
    const float *sc_base = in_pfx ? a.prefix_key_scales : a.key_scales;
    const auto *row = reinterpret_cast<const uint4 *>(base + slot * a.dim);
    const unsigned words = a.dim / 16U;
    uint4 raw[index_i8_words];
#pragma unroll
    for (unsigned c = 0U; c < index_i8_words; c++) {
        raw[c] = row[c < words ? c : 0U];
    }
    const float ks = sc_base[slot] * a.weight;
    float score = 0.0f;
    for (unsigned h = 0U; h < a.heads; h++) {
        const float *qh = qs + static_cast<size_t>(h) * a.dim;
        float dot = 0.0f;
#pragma unroll
        for (unsigned c = 0U; c < index_i8_words; c++) {
            if (c < words) {
                const uint32_t ws[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
#pragma unroll
                for (unsigned w = 0U; w < 4U; w++) {
                    const uint32_t pack = ws[w];
                    dot = fmaf(qh[c * 16U + w * 4U + 0U],
                               static_cast<float>(static_cast<int8_t>(pack & 0xFFU)), dot);
                    dot = fmaf(qh[c * 16U + w * 4U + 1U],
                               static_cast<float>(static_cast<int8_t>((pack >> 8U) & 0xFFU)), dot);
                    dot = fmaf(qh[c * 16U + w * 4U + 2U],
                               static_cast<float>(static_cast<int8_t>((pack >> 16U) & 0xFFU)), dot);
                    dot = fmaf(qh[c * 16U + w * 4U + 3U],
                               static_cast<float>(static_cast<int8_t>(pack >> 24U)), dot);
                }
            }
        }
        score += fmaxf(dot, 0.0f) * ks;
    }
    return score;
}

__device__ inline float index_score_eval_f16(const float *qs, const rf_qwen4_index_args &a,
                                             bool in_pfx, size_t slot)
{
    const auto *base =
        static_cast<const uint16_t *>(in_pfx ? a.prefix_keys : static_cast<const void *>(a.keys));
    const auto *row = reinterpret_cast<const uint4 *>(base + slot * a.dim);
    const unsigned words = a.dim / 8;
    uint4 raw[index_words];
#pragma unroll
    for (unsigned c = 0; c < index_words; c++) {
        raw[c] = row[c < words ? c : 0]; // unconditional, so that the loads go out together
    }
    float score = 0.0f;
    for (unsigned h = 0; h < a.heads; h++) {
        const float *qh = qs + static_cast<size_t>(h) * a.dim;
        float dot = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < index_words; c++) {
            const uint32_t pairs[4] = {raw[c].x, raw[c].y, raw[c].z, raw[c].w};
#pragma unroll
            for (unsigned k = 0; c < words && k < 8; k++) {
                const auto half = static_cast<uint16_t>(pairs[k / 2] >> (16 * (k % 2)));
                dot += qh[c * 8 + k] * half_bits_to_float(half);
            }
        }
        score += fmaxf(dot, 0.0f) * a.weight;
    }
    return score;
}

// Workgroup (blocks, token), thread per block: its key row loaded at once, in 16-byte words
// (F16: 16 words, INT8: 8 words + 1 float scale), supporting optional shared prefix slabs.
template <bool Int8>
__global__ __launch_bounds__(index_threads) void index_score_kernel(rf_qwen4_index_args a)
{
    __shared__ float qs[index_q_max];
    const size_t t = blockIdx.y;
    const unsigned width = a.heads * a.dim;
    for (unsigned i = threadIdx.x; i < width; i += index_threads) {
        qs[i] = a.q[t * width + i];
    }
    __syncthreads();
    const size_t n_vis = (a.pos + t + 1) / RF_QWEN4_KPOOL;
    const size_t b = static_cast<size_t>(blockIdx.x) * index_threads + threadIdx.x;
    if (b >= n_vis) {
        return;
    }
    const bool in_pfx = a.prefix_blocks > 0U && b < a.prefix_blocks;
    const size_t slot = in_pfx ? b : b - a.prefix_blocks;
    if constexpr (Int8) {
        a.score[t * a.score_stride + b] = index_score_eval_i8(qs, a, in_pfx, slot);
    } else {
        a.score[t * a.score_stride + b] = index_score_eval_f16(qs, a, in_pfx, slot);
    }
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

constexpr unsigned radix_digits = 256;

// The inclusive sum of count over the threads up to this one, for the first radix_digits
// threads (the rest add nothing). Every thread calls it.
__device__ unsigned digits_scan(unsigned count)
{
    __shared__ unsigned totals[radix_digits / wave];
    const unsigned lane = threadIdx.x % wave;
    const unsigned w = threadIdx.x / wave;
    const bool digit = threadIdx.x < radix_digits;
    unsigned v = digit ? count : 0U;
    for (unsigned o = 1; o < wave; o *= 2) {
        const unsigned u = __shfl_up(v, o, static_cast<int>(wave));
        v += lane >= o ? u : 0U;
    }
    if (digit && lane == wave - 1) {
        totals[w] = v;
    }
    __syncthreads();
    for (unsigned i = 0; digit && i < w; i++) {
        v += totals[i];
    }
    return v;
}

// One pass of the radix select over the n scores: of those whose bits match prefix under mask,
// the 8-bit digit at shift that holds the need-th largest. Updates prefix (with that digit)
// and need (how many of the new prefix are still to take).
__device__ void radix_pass(const float *sc, unsigned n, unsigned shift, unsigned mask,
                           unsigned &prefix, unsigned &need)
{
    __shared__ unsigned hist[radix_digits];
    __shared__ unsigned found[2];
    for (unsigned i = threadIdx.x; i < radix_digits; i += select_threads) {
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
    // the highest digit whose count with those above it reaches need, else 0: thread i holds
    // digit 255 - i, the counts from 255 down summed in parallel (a thread walking them took
    // ~10 us a select)
    const unsigned digit = radix_digits - 1 - (threadIdx.x % radix_digits);
    const unsigned count = threadIdx.x < radix_digits ? hist[digit] : 0U;
    const unsigned with = digits_scan(count);
    const unsigned above = with - count;
    if (threadIdx.x < radix_digits &&
        ((with >= need && above < need) || (digit == 0 && with < need))) {
        found[0] = prefix | digit << shift;
        found[1] = need - above;
    }
    __syncthreads();
    prefix = found[0];
    need = found[1];
    __syncthreads(); // hist and found are read before the next pass writes them
}

// The positions of token t's incomplete block (n_kv of them seen, n complete blocks) after the
// `listed` blocks' in its list of visible positions, and the list's count.
__device__ void select_list_tail(uint32_t *vis, unsigned listed, unsigned n, unsigned n_kv)
{
    const unsigned blocked = n * RF_QWEN4_KPOOL;
    for (unsigned i = threadIdx.x; i < n_kv - blocked; i += select_threads) {
        vis[1 + listed * RF_QWEN4_KPOOL + i] = blocked + i;
    }
    if (threadIdx.x == 0) {
        vis[0] = listed * RF_QWEN4_KPOOL + n_kv - blocked;
    }
}

// Block b (one a thread) into the list of visible positions if picked, after the `listed`
// picked before this round; returns how many this round picked. Every thread calls it.
__device__ unsigned select_list(uint32_t *vis, unsigned listed, unsigned b, bool picked)
{
    unsigned total = 0;
    const unsigned rank = rank_among(picked, total);
    if (vis != nullptr && picked) {
        uint32_t *at = vis + 1 + static_cast<size_t>(listed + rank) * RF_QWEN4_KPOOL;
#pragma unroll
        for (unsigned k = 0; k < RF_QWEN4_KPOOL; k++) {
            at[k] = b * RF_QWEN4_KPOOL + k;
        }
    }
    return total;
}

// When a token keeps every one of its n blocks: each picked, and with vis every one of its
// n_kv positions listed.
__device__ void select_all(uint8_t *pk, uint32_t *vis, unsigned n, unsigned n_kv)
{
    for (unsigned b = threadIdx.x; b < n; b += select_threads) {
        pk[b] = 1;
    }
    if (vis == nullptr) {
        return;
    }
    for (unsigned p = threadIdx.x; p < n_kv; p += select_threads) {
        vis[1 + p] = p;
    }
    if (threadIdx.x == 0) {
        vis[0] = n_kv;
    }
}

// Workgroup per token: the top scores by a radix select on their bits (finite scores >= 0
// order as their bits do), 8 bits a pass from the top; then the ties at the cut by index.
// With vis, the picked blocks' positions and the incomplete block's in order.
__global__ __launch_bounds__(select_threads) void index_select_kernel(const float *score,
                                                                      uint32_t pos, uint32_t top,
                                                                      size_t stride, uint8_t *pick,
                                                                      uint32_t *visible,
                                                                      size_t visible_stride)
{
    const size_t t = blockIdx.x;
    const unsigned n_kv = pos + static_cast<unsigned>(t) + 1;
    const unsigned n = n_kv / RF_QWEN4_KPOOL;
    const float *sc = score + t * stride;
    uint8_t *pk = pick + t * stride;
    uint32_t *vis = visible != nullptr ? visible + t * visible_stride : nullptr;
    if (n <= top) {
        select_all(pk, vis, n, n_kv);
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
    unsigned listed = 0;
    for (unsigned base = 0; base < n; base += select_threads) {
        const unsigned b = base + threadIdx.x;
        const unsigned key = b < n ? __float_as_uint(sc[b]) : 0U;
        const bool tie = b < n && key == prefix;
        unsigned ties = 0;
        const unsigned rank = rank_among(tie, ties);
        const bool picked = b < n && (key > prefix || (tie && taken + rank < need));
        if (b < n) {
            pk[b] = picked ? 1 : 0;
        }
        taken += ties;
        if (vis != nullptr) {
            listed += select_list(vis, listed, b, picked);
        }
    }
    if (vis != nullptr) {
        select_list_tail(vis, listed, n, n_kv);
    }
}

} // namespace

extern "C" hipError_t rf_qwen4_mul_sigmoid(const float *a, const float *gate, size_t gate_stride,
                                           size_t gate_token, uint32_t rows, uint32_t n,
                                           uint32_t tokens, float *out, hipStream_t stream)
{
    const size_t total = static_cast<size_t>(rows) * n;
    if (total == 0 || tokens == 0) {
        return hipSuccess;
    }
    mul_sigmoid_kernel<<<dim3(groups_for(total, threads), tokens), threads, 0, stream>>>(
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

extern "C" hipError_t rf_qwen4_mrope(float *x, uint32_t heads, uint32_t head_dim, uint32_t dims,
                                     const rf_qwen4_mpos *mpos, uint32_t sec_y, uint32_t sec_x,
                                     uint32_t tokens, float base, hipStream_t stream)
{
    if (x == nullptr || mpos == nullptr || dims % 2 != 0 || dims > head_dim || dims > 2 * threads) {
        return hipErrorInvalidValue;
    }
    if (heads == 0 || dims == 0 || tokens == 0) {
        return hipSuccess;
    }
    const float theta_scale = powf(base, -2.0f / static_cast<float>(dims));
    mrope_kernel<<<dim3(heads, tokens), threads, 0, stream>>>(x, heads, head_dim, dims, mpos, sec_y,
                                                              sec_x, theta_scale);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_attention(const rf_qwen4_attention_args *args, hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const bool use_q4 = args->k_cache_q4 != nullptr || args->v_cache_q4 != nullptr;
    if (args->head_dim > attn_dim_max || args->head_dim % 2 != 0 || args->kv_heads == 0 ||
        args->heads % args->kv_heads != 0 || args->heads / args->kv_heads > attn_group_max ||
        args->n_kv == 0 || args->partial == nullptr ||
        (args->visible != nullptr && args->visible_stride == 0) ||
        (use_q4 && (args->k_cache_q4 == nullptr || args->v_cache_q4 == nullptr ||
                    args->head_dim != attn_dim_max)) ||
        (!use_q4 && (args->k_cache == nullptr || args->v_cache == nullptr)) ||
        (args->prefix_len > 0U && (args->prefix_k == nullptr || args->prefix_v == nullptr))) {
        return hipErrorInvalidValue;
    }
    if (args->heads == 0 || args->tokens == 0) {
        return hipSuccess;
    }
    const size_t chunks = (rf_qwen4_attention_keys(args) + attn_chunk - 1) / attn_chunk;
    if (chunks > grid_y_max) {
        return hipErrorInvalidValue;
    }
    const auto chunks_max = static_cast<uint32_t>(chunks);
    if (use_q4) {
        attention_chunk_kernel<true>
            <<<dim3(args->kv_heads, chunks_max, args->tokens), threads, 0, stream>>>(*args,
                                                                                     chunks_max);
    } else {
        attention_chunk_kernel<false>
            <<<dim3(args->kv_heads, chunks_max, args->tokens), threads, 0, stream>>>(*args,
                                                                                     chunks_max);
    }
    attention_combine_kernel<<<dim3(args->heads, args->tokens), threads, 0, stream>>>(*args,
                                                                                      chunks_max);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_attention_prep(const rf_qwen4_attention_prep_args *args,
                                              hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const rf_qwen4_attention_prep_args &a = *args;
    const bool has_f16 = a.k_cache != nullptr && a.v_cache != nullptr;
    const bool has_q4 = a.k_cache_q4 != nullptr && a.v_cache_q4 != nullptr;
    if (a.dim == 0 || a.dim > threads || a.rope_dims % 2 != 0 || a.rope_dims > a.dim ||
        a.heads == 0 || a.kv_heads == 0 || a.q_full == nullptr || a.q == nullptr ||
        a.k == nullptr || a.v == nullptr || (!has_f16 && !has_q4) ||
        (a.k_cache != nullptr) != (a.v_cache != nullptr) ||
        (a.k_cache_q4 != nullptr) != (a.v_cache_q4 != nullptr) || (has_q4 && a.dim != threads)) {
        return hipErrorInvalidValue;
    }
    if (a.tokens == 0) {
        return hipSuccess;
    }
    // as rf_qwen4_rope
    const float theta_scale = powf(a.rope_base, -2.0f / static_cast<float>(a.rope_dims));
    attention_prep_kernel<<<dim3(a.heads + 2 * a.kv_heads, a.tokens), threads, 0, stream>>>(
        a, theta_scale);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_kv_store_q4(const float *k, const float *v, uint32_t kv_heads,
                                           uint32_t tokens, uint8_t *k_q4, uint8_t *v_q4,
                                           hipStream_t stream)
{
    if (kv_heads == 0 || k == nullptr || v == nullptr || k_q4 == nullptr || v_q4 == nullptr) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    kv_store_q4_kernel<<<dim3(kv_heads, tokens), threads, 0, stream>>>(k, v, kv_heads, k_q4, v_q4);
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

extern "C" hipError_t rf_qwen4_quantize_i8(const float *x, uint32_t dim, uint32_t rows, int8_t *out,
                                           float *scales, hipStream_t stream)
{
    if (dim == 0 || dim > threads || x == nullptr || out == nullptr || scales == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    quantize_i8_kernel<<<rows, threads, 0, stream>>>(x, dim, out, scales);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_score(const rf_qwen4_index_args *args, hipStream_t stream)
{
    if (args == nullptr) {
        return hipErrorInvalidValue;
    }
    const bool use_i8 = args->keys_i8 != nullptr || args->key_scales != nullptr;
    if (args->dim > index_dim_max || args->dim % 8 != 0 ||
        static_cast<size_t>(args->heads) * args->dim > index_q_max ||
        (use_i8 &&
         (args->keys_i8 == nullptr || args->key_scales == nullptr || args->dim % 16U != 0U)) ||
        (!use_i8 && args->keys == nullptr) ||
        (args->prefix_blocks > 0U &&
         (args->prefix_keys == nullptr || (use_i8 && args->prefix_key_scales == nullptr)))) {
        return hipErrorInvalidValue;
    }
    const uint32_t n_vis = (args->pos + args->tokens) / RF_QWEN4_KPOOL; // the last token's
    if (args->tokens == 0 || n_vis == 0) {
        return hipSuccess;
    }
    if (use_i8) {
        index_score_kernel<true>
            <<<dim3(groups_for(n_vis, index_threads), args->tokens), index_threads, 0, stream>>>(
                *args);
    } else {
        index_score_kernel<false>
            <<<dim3(groups_for(n_vis, index_threads), args->tokens), index_threads, 0, stream>>>(
                *args);
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_index_select(const float *score, uint32_t pos, uint32_t tokens,
                                            uint32_t top, size_t stride, uint8_t *pick,
                                            uint32_t *visible, size_t visible_stride,
                                            hipStream_t stream)
{
    if (top == 0 || (visible != nullptr && visible_stride < rf_qwen4_index_visible_stride(top))) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    index_select_kernel<<<tokens, select_threads, 0, stream>>>(score, pos, top, stride, pick,
                                                               visible, visible_stride);
    return hipGetLastError();
}

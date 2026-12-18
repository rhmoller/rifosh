#ifndef RF_KERNELS_PRIM_QUANT_BLOCKS_H
#define RF_KERNELS_PRIM_QUANT_BLOCKS_H

// A block of quantized weights against its inputs, by format, for the kernels that take a
// row at a time: Q4_K by 8 lanes a row (rf_q4k), Q8_0 and Q5_0 by pairs of blocks (rf_pairs),
// Q6_K by a wave a row (the q6_k functions). The kernels on the matrix instruction have theirs
// in prim/wmma_blocks.h. The namespaces are as prim/math.h says.

#include "math.h"
#include "reduce.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace rf_q4k
{

constexpr unsigned block_bytes = 144;
constexpr unsigned block_weights = 256;

using rf_device::half_to_float;

// The 6-bit scale and min of sub-block j (0..7) from the 12 packed bytes s0..s2 (rf_quant.h).
inline __device__ void scale_min(unsigned j, uint32_t s0, uint32_t s1, uint32_t s2, unsigned &sc,
                                 unsigned &m)
{
    const auto byte = [&](unsigned i) -> unsigned {
        uint32_t word = s2;
        if (i < 4) {
            word = s0;
        } else if (i < 8) {
            word = s1;
        }
        return (word >> (8 * (i % 4))) & 0xFFU;
    };
    if (j < 4) {
        sc = byte(j) & 63U;
        m = byte(j + 4) & 63U;
    } else {
        sc = (byte(j + 4) & 15U) | ((byte(j - 4) >> 6) << 4);
        m = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4);
    }
}

// A lane's 16 bytes of a block, and the block's header.
struct block_load {
    uint4 header;
    uint4 q;
};

inline __device__ block_load load_block(const uint8_t *block, unsigned sub)
{
    const unsigned group = sub / 2;
    const unsigned pos = (sub % 2) * 16;
    return {*reinterpret_cast<const uint4 *>(block),
            *reinterpret_cast<const uint4 *>(block + size_t{16 + 32 * group + pos})};
}

// One lane's share (32 weights) of a block's dot product with x, which points at the block's
// first input. sub is the lane's index within its row, 0..7.
inline __device__ float block_dot(const block_load &l, const float *x, unsigned sub)
{
    const uint4 header = l.header;
    const unsigned group = sub / 2;      // 64-weight group, 0..3
    const unsigned pos = (sub % 2) * 16; // first of this lane's 16 bytes within the group
    const uint32_t words[4] = {l.q.x, l.q.y, l.q.z, l.q.w};
    const auto *x_low = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos});
    const auto *x_high = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos + 32});

    float dot_low = 0.0f;
    float dot_high = 0.0f;
    float sum_low = 0.0f;
    float sum_high = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = x_low[w];
        const float4 b = x_high[w];
        const uint32_t v = words[w];
        dot_low += static_cast<float>(v & 15U) * a.x + static_cast<float>((v >> 8) & 15U) * a.y +
                   static_cast<float>((v >> 16) & 15U) * a.z +
                   static_cast<float>((v >> 24) & 15U) * a.w;
        dot_high += static_cast<float>((v >> 4) & 15U) * b.x +
                    static_cast<float>((v >> 12) & 15U) * b.y +
                    static_cast<float>((v >> 20) & 15U) * b.z + static_cast<float>(v >> 28) * b.w;
        sum_low += (a.x + a.y) + (a.z + a.w);
        sum_high += (b.x + b.y) + (b.z + b.w);
    }

    unsigned sc_low = 0;
    unsigned m_low = 0;
    unsigned sc_high = 0;
    unsigned m_high = 0;
    scale_min(2 * group, header.y, header.z, header.w, sc_low, m_low);
    scale_min(2 * group + 1, header.y, header.z, header.w, sc_high, m_high);
    const float d = half_to_float(header.x);
    const float dmin = half_to_float(header.x >> 16);
    return d * (static_cast<float>(sc_low) * dot_low + static_cast<float>(sc_high) * dot_high) -
           dmin * (static_cast<float>(m_low) * sum_low + static_cast<float>(m_high) * sum_high);
}

// The sum of the 16 inputs from x on, as block_dot adds them up (x 16-byte aligned).
inline __device__ float chunk_sum(const float *x)
{
    const auto *v = reinterpret_cast<const float4 *>(x);
    float sum = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = v[w];
        sum += (a.x + a.y) + (a.z + a.w);
    }
    return sum;
}

// block_dot for R rows (their loads in l) against the same x, which is read once, with the
// lane's two input sums given (chunk_sum of x + 64 * group + pos and of 32 further on): out[r]
// is block_dot(l[r], x, sub), bit for bit (the same expressions).
template <unsigned R>
inline __device__ void block_dot_rows(const block_load (&l)[R], const float *x, unsigned sub,
                                      float sum_low, float sum_high, float (&out)[R])
{
    const unsigned group = sub / 2;
    const unsigned pos = (sub % 2) * 16;
    const auto *x_low = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos});
    const auto *x_high = reinterpret_cast<const float4 *>(x + size_t{64 * group + pos + 32});

    float dot_low[R] = {};
    float dot_high[R] = {};
#pragma unroll
    for (unsigned w = 0; w < 4; w++) {
        const float4 a = x_low[w];
        const float4 b = x_high[w];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const uint32_t words[4] = {l[r].q.x, l[r].q.y, l[r].q.z, l[r].q.w};
            const uint32_t v = words[w];
            dot_low[r] += static_cast<float>(v & 15U) * a.x +
                          static_cast<float>((v >> 8) & 15U) * a.y +
                          static_cast<float>((v >> 16) & 15U) * a.z +
                          static_cast<float>((v >> 24) & 15U) * a.w;
            dot_high[r] += static_cast<float>((v >> 4) & 15U) * b.x +
                           static_cast<float>((v >> 12) & 15U) * b.y +
                           static_cast<float>((v >> 20) & 15U) * b.z +
                           static_cast<float>(v >> 28) * b.w;
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const uint4 header = l[r].header;
        unsigned sc_low = 0;
        unsigned m_low = 0;
        unsigned sc_high = 0;
        unsigned m_high = 0;
        scale_min(2 * group, header.y, header.z, header.w, sc_low, m_low);
        scale_min(2 * group + 1, header.y, header.z, header.w, sc_high, m_high);
        const float d = half_to_float(header.x);
        const float dmin = half_to_float(header.x >> 16);
        out[r] =
            d * (static_cast<float>(sc_low) * dot_low[r] +
                 static_cast<float>(sc_high) * dot_high[r]) -
            dmin * (static_cast<float>(m_low) * sum_low + static_cast<float>(m_high) * sum_high);
    }
}

inline __device__ float block_partial(const uint8_t *block, const float *x, unsigned sub)
{
    return block_dot(load_block(block, sub), x, sub);
}

} // namespace rf_q4k

namespace rf_pairs
{

constexpr unsigned pair_weights = 64;

using rf_device::half_to_float;

// The 4 bytes that start 2 bytes into lo: the high half of lo, then the low half of hi.
inline __device__ uint32_t shift16(uint32_t lo, uint32_t hi)
{
    return (lo >> 16) | (hi << 16);
}

inline __device__ float signed_byte(uint32_t v, unsigned byte)
{
    return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(v >> (8 * byte))));
}

// Sum of the 4 signed bytes of v times x.
inline __device__ float dot_i8x4(uint32_t v, float4 x)
{
    return signed_byte(v, 0) * x.x + signed_byte(v, 1) * x.y + signed_byte(v, 2) * x.z +
           signed_byte(v, 3) * x.w;
}

struct q8_0_pair {
    static constexpr unsigned words = 17; // 68 bytes
    static constexpr unsigned weights = pair_weights;
    static constexpr unsigned fixed_pairs = 18; // compiled for k = 1152, the stock model's down
    // threads along a row's units in the down + sum and the grouped kernels (moe_pairs.h's
    // by_row)
    static constexpr bool units_by_row = false;

    // w: the pair; x: its 64 inputs.
    __device__ static float dot(const uint32_t *w, const float4 *x)
    {
        // Block A: d in bytes 0-1, quants in bytes 2-33. Block B: d in 34-35, quants in 36-67.
        float a = 0.0f;
        float b = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            a += dot_i8x4(shift16(w[j], w[j + 1]), x[j]);
            b += dot_i8x4(w[9 + j], x[8 + j]);
        }
        return half_to_float(w[0]) * a + half_to_float(w[8] >> 16) * b;
    }
};

// d * sum_i (q_i - 16) * x_i for one Q5_0 block: h holds the fifth bits, qs the 16 nibble
// bytes, x the block's 32 inputs.
inline __device__ float q5_0_block(uint32_t d_bits, uint32_t h, const uint32_t qs[4],
                                   const float4 *x)
{
    float dot = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const uint32_t v = qs[j];
        const uint32_t h_low = h >> (4 * j);       // fifth bits of weights 4j .. 4j+3
        const uint32_t h_high = h >> (16 + 4 * j); // and of weights 16+4j .. 16+4j+3
        const float4 xl = x[j];
        const float4 xh = x[4 + j];
        const float lo[4] = {xl.x, xl.y, xl.z, xl.w};
        const float hi[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
        for (unsigned t = 0; t < 4; t++) {
            const uint32_t q_low = ((v >> (8 * t)) & 15U) | ((h_low >> t) & 1U) << 4;
            const uint32_t q_high = ((v >> (8 * t + 4)) & 15U) | ((h_high >> t) & 1U) << 4;
            dot += static_cast<float>(q_low) * lo[t] + static_cast<float>(q_high) * hi[t];
            sum += lo[t] + hi[t];
        }
    }
    return half_to_float(d_bits) * (dot - 16.0f * sum);
}

struct q5_0_pair {
    static constexpr unsigned words = 11; // 44 bytes
    static constexpr unsigned weights = pair_weights;
    static constexpr unsigned fixed_pairs = 18;
    static constexpr bool units_by_row = false;

    __device__ static float dot(const uint32_t *w, const float4 *x)
    {
        // Block A: d 0-1, qh 2-5, qs 6-21. Block B: d 22-23, qh 24-27, qs 28-43.
        const uint32_t qs_a[4] = {shift16(w[1], w[2]), shift16(w[2], w[3]), shift16(w[3], w[4]),
                                  shift16(w[4], w[5])};
        const uint32_t qs_b[4] = {w[7], w[8], w[9], w[10]};
        return q5_0_block(w[0], shift16(w[0], w[1]), qs_a, x) +
               q5_0_block(w[5] >> 16, w[6], qs_b, x + 8);
    }
};

// The 4 bytes that start n bytes into w (n known at compile time).
inline __device__ uint32_t bytes_at(const uint32_t *w, unsigned n)
{
    const unsigned word = n / 4;
    const unsigned shift = 8 * (n % 4);
    return shift == 0 ? w[word] : (w[word] >> shift) | (w[word + 1] << (32 - shift));
}

// Twice the E2M1 values of the 4 nibbles v & 0x0F0F0F0F (rf_quant.h's MXFP4 table), as 4
// signed bytes: two byte permutes look the codes up in the table's positive and negative
// halves (registers, not memory: no table indexed by a variable), and bit 3 of each code picks
// between them, as ggml's HIP kernels do.
inline __device__ uint32_t e2m1_doubled_bytes(uint32_t v)
{
    constexpr uint32_t positive_low = 0x03020100U;  // codes 0-3: 0, 1, 2, 3
    constexpr uint32_t positive_high = 0x0C080604U; // codes 4-7: 4, 6, 8, 12
    constexpr uint32_t negative_low = 0xFDFEFF00U;  // codes 8-11: 0, -1, -2, -3
    constexpr uint32_t negative_high = 0xF4F8FAFCU; // codes 12-15: -4, -6, -8, -12
    const uint32_t index = v & 0x07070707U;
    const uint32_t positive = __builtin_amdgcn_perm(positive_high, positive_low, index);
    const uint32_t negative = __builtin_amdgcn_perm(negative_high, negative_low, index);
    const uint32_t sign = ((v >> 3) & 0x01010101U) * 0xFFU; // 0xFF where bit 3 is set
    return (negative & sign) | (positive & ~sign);
}

// The E8M0 scale of an MXFP4 block, halved as ggml's (the table holds twice the values):
// 2^(e - 128), subnormal for e < 2.
inline __device__ float e8m0_half(uint32_t e)
{
    return __uint_as_float(e < 2 ? 0x00200000U << e : (e - 1) << 23);
}

// Four MXFP4 blocks (17 bytes each: the scale's byte, then 16 bytes of codes, weight j in the
// low nibble of byte j and weight 16 + j in its high nibble): 68 bytes, as a Q8_0 pair.
struct mxfp4_quad {
    static constexpr unsigned words = 17;
    static constexpr unsigned weights = 128;
    static constexpr unsigned fixed_pairs = 0; // none: every k at run time
    // threads a unit of neighbouring rows where a row is long (moe_pairs.h's by_row)
    static constexpr bool units_by_row = true;

    // w: the quad; x: its 128 inputs.
    __device__ static float dot(const uint32_t *w, const float4 *x)
    {
        float total = 0.0f;
#pragma unroll
        for (unsigned b = 0; b < 4; b++) {
            const unsigned at = 17 * b;
            float low = 0.0f;
            float high = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const uint32_t v = bytes_at(w, at + 1 + 4 * j);
                low += dot_i8x4(e2m1_doubled_bytes(v), x[8 * b + j]);
                high += dot_i8x4(e2m1_doubled_bytes(v >> 4), x[8 * b + 4 + j]);
            }
            total += e8m0_half((w[at / 4] >> (8 * (at % 4))) & 0xFFU) * (low + high);
        }
        return total;
    }
};

} // namespace rf_pairs

namespace
{

constexpr unsigned q6_k_block_bytes = 210;

// The lane's four quants of half n of a Q6_K block (l + 32 i, i = 0..3, of its 128 weights);
// returns the half's 8 scales.
// Q6_K weights as global memory: with LDS in the kernel (the staged inputs), plain pointers to
// them became flat loads, which also wait on the LDS counter.
using q6_k_global = const __attribute__((address_space(1))) uint8_t;
using q6_k_scales = const __attribute__((address_space(1))) int8_t;

// Only a C-style cast converts to an address space (static_cast and reinterpret_cast refuse).
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wold-style-cast"
[[maybe_unused]] __device__ q6_k_global *q6_k_weights(const uint8_t *p)
{
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast,google-readability-casting): see above
    return (q6_k_global *)p;
}
#pragma clang diagnostic pop

[[maybe_unused]] __device__ q6_k_scales *q6_k_half(q6_k_global *block, unsigned n, unsigned l,
                                                   int (&q)[4])
{
    q6_k_global *low = block + size_t{64} * n;
    const unsigned h = block[128 + 32 * n + l];
    const unsigned lo0 = low[l];
    const unsigned lo1 = low[l + 32];
    q[0] = static_cast<int>((lo0 & 15U) | (h & 3U) << 4) - 32;
    q[1] = static_cast<int>((lo1 & 15U) | ((h >> 2) & 3U) << 4) - 32;
    q[2] = static_cast<int>((lo0 >> 4) | ((h >> 4) & 3U) << 4) - 32;
    q[3] = static_cast<int>((lo1 >> 4) | (h >> 6) << 4) - 32;
    return reinterpret_cast<q6_k_scales *>(block + 192 + size_t{8} * n);
}

// Half n of a block of R rows (scale d[r], quants q[r], scales sc[r]) applied to T tokens'
// inputs (in: the block's first input of token 0).
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots(const float (&d)[R], const int (&q)[R][4],
                               q6_k_scales *const (&sc)[R], const float *in, size_t x_stride,
                               unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float *xs = in + t * x_stride + static_cast<size_t>(128 * n + l);
        const float x0 = xs[0];
        const float x1 = xs[32];
        const float x2 = xs[64];
        const float x3 = xs[96];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x0;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x1;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x2;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x3;
        }
    }
}

// Half n of a block of R rows applied to T tokens, the inputs from LDS: xs[t][n][l] holds
// lane l's four inputs of half n (l + 32 i, i = 0..3) of token t. q6_k_half_dots' arithmetic.
template <unsigned T, unsigned R>
__device__ void q6_k_half_dots_staged(const float (&d)[R], const int (&q)[R][4],
                                      q6_k_scales *const (&sc)[R], const float4 (*xs)[2][wave],
                                      unsigned n, unsigned l, float (&acc)[R][T])
{
    const unsigned is = l / 16;
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const float4 x = xs[t][n][l];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            acc[r][t] += d[r] * static_cast<float>(sc[r][is]) * static_cast<float>(q[r][0]) * x.x;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 2]) * static_cast<float>(q[r][1]) * x.y;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 4]) * static_cast<float>(q[r][2]) * x.z;
            acc[r][t] +=
                d[r] * static_cast<float>(sc[r][is + 6]) * static_cast<float>(q[r][3]) * x.w;
        }
    }
}

// The wave's R rows' blocks: rows first, first + waves_per_group, ...; a row past the end
// reads row 0 (and writes nothing).
template <unsigned R>
__device__ void q6_k_rows_start(const uint8_t *weights, unsigned first, uint32_t rows,
                                uint32_t blocks, q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const unsigned row = first + r * waves_per_group < rows ? first + r * waves_per_group : 0;
        block[r] = q6_k_weights(weights) + static_cast<size_t>(row) * blocks * q6_k_block_bytes;
    }
}

// The rows' next blocks.
template <unsigned R> __device__ void q6_k_next(q6_k_global *(&block)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        block[r] += q6_k_block_bytes;
    }
}

// The blocks' scales d.
template <unsigned R> __device__ void q6_k_scales_d(q6_k_global *const (&block)[R], float (&d)[R])
{
#pragma unroll
    for (unsigned r = 0; r < R; r++) {
        const auto d_bits =
            static_cast<uint16_t>(block[r][208] | static_cast<unsigned>(block[r][209]) << 8);
        d[r] = half_bits_to_float(d_bits);
    }
}

} // namespace

#endif

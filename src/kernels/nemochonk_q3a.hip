// Asymmetric 3.50-bpw Q3_A quantization for NemoChonk GDP input projections (q, k, v, gate).
//
// Format: 112 bytes per 256-weight super-block (16-byte aligned, 3.50 bpw):
//   - Bytes   0..15: Q4_K-identical header (f16 d, f16 dmin, 12-byte packed 6-bit sc[8] and mn[8]).
//   - Bytes 16..111: 8 sub-blocks x 12 bytes (3 uint32_t: w0, w1, w2 per 32-weight sub-block).
//     Each word packs 5 even/odd weight pairs in lo16/hi16 (bits 0..14 and 16..30), and bit 15 /
//     bit 31 carry one bit-plane each of the 16th pair (weights 30 and 31).
//
// Unpacking uses IEEE FP16 1.0 + q/8.0 (0x3C00 | (q << 7)):
//   sum_i (eff_s * q_i - eff_m) * x_i = (8 * eff_s) * sum_i (p_i * x_i) - (8 * eff_s + eff_m) *
//   sum_i x_i
// with p_i = 1.0 + q_i/8.0 in [1.0, 1.875]. Inputs x are converted once per call to half2 plus
// per-sub-block float sums (q3a_prep_x_kernel), so every token in T = 1..16 executes identical
// v_dot2_f32_f16 and fmaf operations in identical order (0-ULP bit-invariant across T = 1..16).

#include "rf_nemochonk_ops.h"
#include "rf_quant.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned wave_size = 32;
constexpr unsigned threads = 256;
constexpr unsigned lanes_per_row = 8;
constexpr unsigned rows_per_wg = threads / lanes_per_row; // 32
constexpr unsigned q3a_weights = 256;
constexpr unsigned q3a_bytes = 112;
constexpr unsigned q8_block_bytes = 34;

using h2 = _Float16 __attribute__((ext_vector_type(2)));

struct q3a_table {
    rf_nemochonk_q3a_segment seg[RF_NEMOCHONK_Q3A_SEGMENTS_MAX];
    uint32_t first_wg[RF_NEMOCHONK_Q3A_SEGMENTS_MAX + 1];
    uint32_t count;
};

__device__ __forceinline__ float hbits_to_f32(uint16_t b)
{
    return static_cast<float>(__builtin_bit_cast(_Float16, b));
}

__device__ __forceinline__ uint16_t f32_to_hbits(float v)
{
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v));
}

__device__ __forceinline__ void unpack_q4k_sc_mn(const uint4 &hdr, unsigned sub, uint32_t &sc,
                                                 uint32_t &mn)
{
    if (sub < 4U) {
        const unsigned sh = sub * 8U;
        sc = (hdr.y >> sh) & 63U;
        mn = (hdr.z >> sh) & 63U;
    } else {
        const unsigned j = sub - 4U;
        const unsigned sh = j * 8U;
        const uint32_t b = (hdr.w >> sh) & 0xFFU;
        sc = (b & 15U) | (((hdr.y >> sh) & 0xC0U) >> 2);
        mn = (b >> 4) | (((hdr.z >> sh) & 0xC0U) >> 2);
    }
}

__device__ __forceinline__ float dequant_q4k_weight(const uint8_t *blk, unsigned sb, unsigned lane)
{
    const uint4 hdr = *reinterpret_cast<const uint4 *>(blk);
    uint32_t sc = 0U;
    uint32_t mn = 0U;
    unpack_q4k_sc_mn(hdr, sb, sc, mn);
    const float d = hbits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFU));
    const float dmin = hbits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const unsigned group = sb >> 1;
    const uint8_t byte = blk[16U + 32U * group + lane];
    const unsigned q = (sb & 1U) == 0U ? (byte & 15U) : (byte >> 4);
    return d * static_cast<float>(sc * q) - dmin * static_cast<float>(mn);
}

__device__ __forceinline__ float dequant_q8_weight(const uint8_t *blk, unsigned sb, unsigned lane)
{
    const uint8_t *sub = blk + static_cast<size_t>(sb) * q8_block_bytes;
    const uint16_t db =
        static_cast<uint16_t>(sub[0]) | static_cast<uint16_t>(static_cast<uint16_t>(sub[1]) << 8);
    const float d = hbits_to_f32(db);
    const auto q = static_cast<int8_t>(sub[2U + lane]);
    return d * static_cast<float>(q);
}

__device__ __forceinline__ uint8_t clamp_u8(float v, unsigned hi)
{
    const long r = lrintf(v);
    if (r <= 0L) {
        return 0U;
    }
    if (static_cast<unsigned long>(r) >= hi) {
        return static_cast<uint8_t>(hi);
    }
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ void write_q3a_header(uint8_t *dst, uint16_t dh, uint16_t mh,
                                                 const uint8_t (&qsc)[8], const uint8_t (&qmn)[8])
{
    uint32_t y = 0U;
    uint32_t z = 0U;
    uint32_t w = 0U;
#pragma unroll
    for (unsigned j = 0U; j < 4U; j++) {
        const unsigned sh = j * 8U;
        const uint32_t b0 = (static_cast<uint32_t>(qsc[j]) & 63U) |
                            ((static_cast<uint32_t>(qsc[j + 4U]) >> 4) << 6);
        const uint32_t b1 = (static_cast<uint32_t>(qmn[j]) & 63U) |
                            ((static_cast<uint32_t>(qmn[j + 4U]) >> 4) << 6);
        const uint32_t b2 = (static_cast<uint32_t>(qsc[j + 4U]) & 15U) |
                            ((static_cast<uint32_t>(qmn[j + 4U]) & 15U) << 4);
        y |= b0 << sh;
        z |= b1 << sh;
        w |= b2 << sh;
    }
    const uint4 hdr = {static_cast<uint32_t>(dh) | (static_cast<uint32_t>(mh) << 16), y, z, w};
    *reinterpret_cast<uint4 *>(dst) = hdr;
}

__device__ __forceinline__ void pack_q3a_sub(uint8_t *dst, const uint8_t (&qv)[32])
{
    uint32_t w0 = 0U;
    uint32_t w1 = 0U;
    uint32_t w2 = 0U;
#pragma unroll
    for (size_t i = 0U; i < 5U; i++) {
        const auto sh = static_cast<unsigned>(i * 3U);
        w0 |= static_cast<uint32_t>(qv[2U * i]) << sh;
        w0 |= static_cast<uint32_t>(qv[2U * i + 1U]) << (sh + 16U);
        w1 |= static_cast<uint32_t>(qv[10U + 2U * i]) << sh;
        w1 |= static_cast<uint32_t>(qv[10U + 2U * i + 1U]) << (sh + 16U);
        w2 |= static_cast<uint32_t>(qv[20U + 2U * i]) << sh;
        w2 |= static_cast<uint32_t>(qv[20U + 2U * i + 1U]) << (sh + 16U);
    }
    const uint32_t q30 = qv[30];
    const uint32_t q31 = qv[31];
    w0 |= ((q30 & 1U) << 15) | ((q31 & 1U) << 31);
    w1 |= (((q30 >> 1) & 1U) << 15) | (((q31 >> 1) & 1U) << 31);
    w2 |= (((q30 >> 2) & 1U) << 15) | (((q31 >> 2) & 1U) << 31);
    auto *out = reinterpret_cast<uint32_t *>(dst);
    out[0] = w0;
    out[1] = w1;
    out[2] = w2;
}

template <bool from_q4k>
__global__ __launch_bounds__(threads) void q3a_build_kernel(const uint8_t *__restrict__ src,
                                                            uint32_t blocks_per_row,
                                                            uint8_t *__restrict__ dst)
{
    __shared__ float sc_s[8];
    __shared__ float mn_s[8];
    __shared__ uint8_t qsc_s[8];
    __shared__ uint8_t qmn_s[8];
    __shared__ uint8_t qv_s[8][32];

    const uint32_t b = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const unsigned sb = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31U;

    const size_t blk_idx = static_cast<size_t>(row) * blocks_per_row + b;
    const size_t src_stride = from_q4k ? size_t{144} : size_t{8} * size_t{q8_block_bytes};
    const uint8_t *sblk = src + blk_idx * src_stride;
    const float v =
        from_q4k ? dequant_q4k_weight(sblk, sb, lane) : dequant_q8_weight(sblk, sb, lane);

    float lo = v;
    float hi = v;
    for (unsigned off = 16U; off > 0U; off >>= 1) {
        lo = fminf(lo, __shfl_xor(lo, static_cast<int>(off), static_cast<int>(wave_size)));
        hi = fmaxf(hi, __shfl_xor(hi, static_cast<int>(off), static_cast<int>(wave_size)));
    }
    lo = fminf(lo, 0.0f);
    hi = fmaxf(hi, 0.0f);

    if (lane == 0U) {
        sc_s[sb] = (hi - lo) * (1.0f / 7.0f);
        mn_s[sb] = -lo;
    }
    __syncthreads();

    float max_sc = 0.0f;
    float max_mn = 0.0f;
#pragma unroll
    for (unsigned i = 0U; i < 8U; i++) {
        max_sc = fmaxf(max_sc, sc_s[i]);
        max_mn = fmaxf(max_mn, mn_s[i]);
    }
    const uint16_t dh = f32_to_hbits(max_sc * (1.0f / 63.0f));
    const uint16_t mh = f32_to_hbits(max_mn * (1.0f / 63.0f));
    const float d = hbits_to_f32(dh);
    const float dmin = hbits_to_f32(mh);

    const uint8_t qs = d > 0.0f ? clamp_u8(sc_s[sb] / d, 63U) : 0U;
    const uint8_t qm = dmin > 0.0f ? clamp_u8(mn_s[sb] / dmin, 63U) : 0U;
    if (lane == 0U) {
        qsc_s[sb] = qs;
        qmn_s[sb] = qm;
    }
    const float eff_s = d * static_cast<float>(qs);
    const float eff_m = dmin * static_cast<float>(qm);
    qv_s[sb][lane] = eff_s > 0.0f ? clamp_u8((v + eff_m) / eff_s, 7U) : 0U;
    __syncthreads();

    uint8_t *dblk = dst + blk_idx * q3a_bytes;
    if (threadIdx.x == 0U) {
        write_q3a_header(dblk, dh, mh, qsc_s, qmn_s);
    }
    if (lane == 0U) {
        pack_q3a_sub(dblk + 16U + static_cast<size_t>(sb) * 12U, qv_s[sb]);
    }
}

__device__ __forceinline__ void unpack_sc_mn_p(const uint4 &hdr, unsigned sub, float &s8, float &m8)
{
    const float d = hbits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFU));
    const float dm = hbits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    uint32_t sc = 0U;
    uint32_t mn = 0U;
    unpack_q4k_sc_mn(hdr, sub, sc, mn);
    const float eff_s = d * static_cast<float>(sc);
    const float eff_m = dm * static_cast<float>(mn);
    s8 = 8.0f * eff_s;
    m8 = s8 + eff_m;
}

__device__ __forceinline__ h2 bits_to_h2(uint32_t u)
{
    return __builtin_bit_cast(h2, (u & 0x03800380U) | 0x3C003C00U);
}

__device__ __forceinline__ void unpack_word5(uint32_t w, h2 *dst)
{
    dst[0] = bits_to_h2(w << 7);
    dst[1] = bits_to_h2(w << 4);
    dst[2] = bits_to_h2(w << 1);
    dst[3] = bits_to_h2(w >> 2);
    dst[4] = bits_to_h2(w >> 5);
}

struct q3a_unpacked {
    float s8;
    float m8;
    h2 p[16];
};

__device__ __forceinline__ void load_and_unpack(const uint8_t *blk, unsigned sub, q3a_unpacked &out)
{
    const uint4 hdr = *reinterpret_cast<const uint4 *>(blk);
    unpack_sc_mn_p(hdr, sub, out.s8, out.m8);
    const auto *qs = reinterpret_cast<const uint32_t *>(blk + 16U + static_cast<size_t>(sub) * 12U);
    const uint32_t w0 = qs[0];
    const uint32_t w1 = qs[1];
    const uint32_t w2 = qs[2];
    unpack_word5(w0, &out.p[0]);
    unpack_word5(w1, &out.p[5]);
    unpack_word5(w2, &out.p[10]);
    const uint32_t p15 =
        ((w0 & 0x80008000U) >> 8) | ((w1 & 0x80008000U) >> 7) | ((w2 & 0x80008000U) >> 6);
    out.p[15] = __builtin_bit_cast(h2, p15 | 0x3C003C00U);
}

__device__ __forceinline__ float dot16_h2(const h2 (&p)[16], const h2 (&x16)[16])
{
    float acc = 0.0f;
#pragma unroll
    for (unsigned i = 0U; i < 16U; i++) {
        acc = __builtin_amdgcn_fdot2(p[i], x16[i], acc, false);
    }
    return acc;
}

__global__ __launch_bounds__(threads) void q3a_prep_x_kernel(const float *__restrict__ x,
                                                             size_t x_stride, h2 *__restrict__ xh,
                                                             float *__restrict__ xsum, uint32_t k,
                                                             uint32_t n_tok)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_pairs = k >> 1;
    if (idx >= n_tok * n_pairs) {
        return;
    }
    const uint32_t tok = idx / n_pairs;
    const uint32_t pair = idx % n_pairs;
    const float2 xf = *reinterpret_cast<const float2 *>(x + static_cast<size_t>(tok) * x_stride +
                                                        static_cast<size_t>(pair) * 2U);
    const h2 v = {static_cast<_Float16>(xf.x), static_cast<_Float16>(xf.y)};
    xh[idx] = v;
    const h2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
    float xs = __builtin_amdgcn_fdot2(ones, v, 0.0f, false);
    for (unsigned off = 8U; off > 0U; off >>= 1) {
        xs += __shfl_xor(xs, static_cast<int>(off), 16);
    }
    if ((pair & 15U) == 0U) {
        xsum[static_cast<size_t>(tok) * (k >> 5) + (pair >> 4)] = xs;
    }
}

template <unsigned T, unsigned R, unsigned BAR>
__device__ __forceinline__ void q3a_step_block(const uint8_t *(&rw)[R], unsigned sub, uint32_t b,
                                               const h2 *__restrict__ xh, size_t xh_stride,
                                               const float *__restrict__ xsum, size_t xsum_stride,
                                               float (&acc)[R][T])
{
    q3a_unpacked u[R];
#pragma unroll
    for (unsigned r = 0U; r < R; r++) {
        load_and_unpack(rw[r], sub, u[r]);
        rw[r] += q3a_bytes;
    }
    const size_t x_off = static_cast<size_t>(b) * 128U + static_cast<size_t>(sub) * 16U;
    const size_t s_off = static_cast<size_t>(b) * 8U + sub;
#pragma unroll
    for (unsigned t = 0U; t < T; t++) {
        const auto *xp4 =
            reinterpret_cast<const uint4 *>(xh + static_cast<size_t>(t) * xh_stride + x_off);
        h2 xv[16];
        *reinterpret_cast<uint4 *>(&xv[0]) = xp4[0];
        *reinterpret_cast<uint4 *>(&xv[4]) = xp4[1];
        *reinterpret_cast<uint4 *>(&xv[8]) = xp4[2];
        *reinterpret_cast<uint4 *>(&xv[12]) = xp4[3];
        const float xs = xsum[static_cast<size_t>(t) * xsum_stride + s_off];
#pragma unroll
        for (unsigned r = 0U; r < R; r++) {
            const float dot = dot16_h2(u[r].p, xv);
            acc[r][t] = fmaf(u[r].s8, dot, fmaf(-u[r].m8, xs, acc[r][t]));
        }
        if constexpr (BAR > 0U) {
            if ((t % BAR) == (BAR - 1U)) {
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
}

template <unsigned T, unsigned R, unsigned BAR, unsigned UNR>
__global__ __launch_bounds__(threads) void matvec_q3a_segments_kernel(
    q3a_table table, uint32_t blocks, const h2 *__restrict__ xh, size_t xh_stride,
    const float *__restrict__ xsum, size_t xsum_stride, uint32_t tok_base)
{
    unsigned s = 0U;
    while (s + 1U < table.count && blockIdx.x >= table.first_wg[s + 1U]) {
        s++;
    }
    const rf_nemochonk_q3a_segment seg = table.seg[s];
    const unsigned sub = threadIdx.x % lanes_per_row;
    const unsigned first =
        (blockIdx.x - table.first_wg[s]) * rows_per_wg * R + threadIdx.x / lanes_per_row;

    const uint8_t *rw[R];
#pragma unroll
    for (unsigned r = 0U; r < R; r++) {
        const unsigned row = first + r * rows_per_wg;
        rw[r] = seg.weights +
                static_cast<size_t>(row < seg.rows ? row : seg.rows - 1U) * blocks * q3a_bytes;
    }

    float acc[R][T] = {};
    if constexpr (UNR == 2U) {
#pragma unroll 2
        for (uint32_t b = 0U; b < blocks; b++) {
            q3a_step_block<T, R, BAR>(rw, sub, b, xh, xh_stride, xsum, xsum_stride, acc);
        }
    } else {
        for (uint32_t b = 0U; b < blocks; b++) {
            q3a_step_block<T, R, BAR>(rw, sub, b, xh, xh_stride, xsum, xsum_stride, acc);
        }
    }

#pragma unroll
    for (unsigned r = 0U; r < R; r++) {
        const unsigned row = first + r * rows_per_wg;
#pragma unroll
        for (unsigned t = 0U; t < T; t++) {
            float v = acc[r][t];
            for (unsigned off = lanes_per_row / 2U; off > 0U; off >>= 1) {
                v += __shfl_xor(v, static_cast<int>(off), static_cast<int>(lanes_per_row));
            }
            if (row < seg.rows && sub == 0U) {
                seg.y[static_cast<size_t>(tok_base + t) * seg.y_stride + row] = v;
            }
        }
    }
}

bool valid_wave32()
{
    int dev = 0;
    int ws = 0;
    return hipGetDevice(&dev) == hipSuccess &&
           hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) == hipSuccess &&
           ws == static_cast<int>(wave_size);
}

template <unsigned T, unsigned R, unsigned BAR, unsigned UNR>
hipError_t launch_chunk(const rf_nemochonk_q3a_segment *segs, uint32_t n_segs, uint32_t blocks,
                        const h2 *xh, size_t xh_stride, const float *xsum, size_t xsum_stride,
                        uint32_t tok_base, hipStream_t stream)
{
    q3a_table tb = {};
    tb.count = n_segs;
    uint32_t total_wg = 0U;
    const uint32_t rows_step = rows_per_wg * R;
    for (uint32_t i = 0U; i < n_segs; i++) {
        tb.seg[i] = segs[i];
        tb.first_wg[i] = total_wg;
        total_wg += (segs[i].rows + rows_step - 1U) / rows_step;
    }
    tb.first_wg[n_segs] = total_wg;
    matvec_q3a_segments_kernel<T, R, BAR, UNR><<<total_wg, threads, 0, stream>>>(
        tb, blocks, xh + static_cast<size_t>(tok_base) * xh_stride, xh_stride,
        xsum + static_cast<size_t>(tok_base) * xsum_stride, xsum_stride, tok_base);
    return hipGetLastError();
}

hipError_t dispatch_chunk(const rf_nemochonk_q3a_segment *segs, uint32_t n_segs, uint32_t blocks,
                          const h2 *xh, size_t xh_stride, const float *xsum, size_t xsum_stride,
                          uint32_t tok_base, uint32_t chunk, hipStream_t stream)
{
    switch (chunk) {
    case 1U:
        return launch_chunk<1U, 1U, 0U, 2U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 2U:
        return launch_chunk<2U, 1U, 0U, 2U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 3U:
        return launch_chunk<3U, 1U, 0U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 4U:
        return launch_chunk<4U, 1U, 2U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 5U:
        return launch_chunk<5U, 3U, 2U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 6U:
        return launch_chunk<6U, 1U, 2U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    case 7U:
        return launch_chunk<7U, 3U, 2U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    default:
        return launch_chunk<8U, 3U, 2U, 1U>(segs, n_segs, blocks, xh, xh_stride, xsum, xsum_stride,
                                            tok_base, stream);
    }
}

} // namespace

extern "C" hipError_t rf_nemochonk_q3a_build(enum rf_qtype src_type, const uint8_t *src,
                                             uint32_t rows, uint32_t k, uint8_t *dst,
                                             hipStream_t stream)
{
    if (src == nullptr || dst == nullptr || rows == 0U || k == 0U || (k % q3a_weights) != 0U ||
        (src_type != RF_Q4_K && src_type != RF_Q8_0) || !valid_wave32()) {
        return hipErrorInvalidValue;
    }
    const uint32_t blocks_per_row = k / q3a_weights;
    const dim3 grid(blocks_per_row, rows, 1U);
    if (src_type == RF_Q4_K) {
        q3a_build_kernel<true><<<grid, threads, 0, stream>>>(src, blocks_per_row, dst);
    } else {
        q3a_build_kernel<false><<<grid, threads, 0, stream>>>(src, blocks_per_row, dst);
    }
    return hipGetLastError();
}

extern "C" hipError_t
rf_nemochonk_q3a_segments_tokens(const struct rf_nemochonk_q3a_segment *segments,
                                 uint32_t n_segments, uint32_t k, const float *x, size_t x_stride,
                                 uint32_t n_tokens, void *scratch, hipStream_t stream)
{
    if (segments == nullptr || n_segments == 0U || n_segments > RF_NEMOCHONK_Q3A_SEGMENTS_MAX ||
        k == 0U || (k % q3a_weights) != 0U || x == nullptr || x_stride < k || n_tokens == 0U ||
        n_tokens > RF_NEMOCHONK_BATCH_MAX || scratch == nullptr || !valid_wave32()) {
        return hipErrorInvalidValue;
    }
    for (uint32_t i = 0U; i < n_segments; i++) {
        if (segments[i].weights == nullptr || segments[i].y == nullptr || segments[i].rows == 0U ||
            segments[i].y_stride < segments[i].rows) {
            return hipErrorInvalidValue;
        }
    }
    const size_t xh_stride = k >> 1;
    const size_t xsum_stride = k >> 5;
    const size_t xh_bytes =
        (static_cast<size_t>(n_tokens) * xh_stride * sizeof(h2) + 255U) & ~size_t{255};
    auto *xh = static_cast<h2 *>(scratch);
    auto *xsum = reinterpret_cast<float *>(static_cast<uint8_t *>(scratch) + xh_bytes);

    const uint32_t total_pairs = n_tokens * static_cast<uint32_t>(xh_stride);
    const uint32_t prep_wgs = (total_pairs + threads - 1U) / threads;
    q3a_prep_x_kernel<<<prep_wgs, threads, 0, stream>>>(x, x_stride, xh, xsum, k, n_tokens);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return err;
    }

    const uint32_t blocks = k / q3a_weights;
    for (uint32_t base = 0U; base < n_tokens; base += RF_NEMOCHONK_Q3A_CHUNK_MAX) {
        const uint32_t chunk = (n_tokens - base) > RF_NEMOCHONK_Q3A_CHUNK_MAX
                                   ? RF_NEMOCHONK_Q3A_CHUNK_MAX
                                   : (n_tokens - base);
        err = dispatch_chunk(segments, n_segments, blocks, xh, xh_stride, xsum, xsum_stride, base,
                             chunk, stream);
        if (err != hipSuccess) {
            return err;
        }
    }
    return hipSuccess;
}

// The loop controllers (rf_inkling_loop_controller, rf_inkling_loop_controllers): llama.cpp's
// graph::control, for a batch in one launch with phase waits, and for a prefill as tiled matrix
// products.

#include "inkling_common.h"
#include "phase_wait.h"
#include "rf_inkling_ops.h"
#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace
{

// --- Loop controller -------------------------------------------------------------------------

// graph::control in two kernels, where it took six launches (two norms, three matvecs, the
// update): ~2.5 us of launch latency each (notes/2026-12-04-launch-fusion.md).
//
// Down: low = W_down [rms_norm(cur); rms_norm(message)], W_down rank x 2n. Every workgroup
// normalizes both inputs itself (18 KB from L2) and then takes control_down_rows rows.
constexpr unsigned control_down_rows = 4;
constexpr unsigned control_quads = norm_per_thread / 4; // float4s per thread and input

// Thread t holds float4 number t + j * threads of each input (n a multiple of 4); returns
// the squares of each input summed over the thread's elements.
__device__ void control_inputs(const float *cur, const float *message, unsigned quads,
                               float4 (&x)[2][control_quads], pair_sum (&squares)[2])
{
#pragma unroll
    for (unsigned j = 0; j < control_quads; j++) {
        const unsigned q = threadIdx.x + j * threads;
        const bool in = q < quads;
        x[0][j] = in ? reinterpret_cast<const float4 *>(cur)[q] : float4{};
        x[1][j] = in ? reinterpret_cast<const float4 *>(message)[q] : float4{};
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
            squares[h] = add_square(squares[h], x[h][j].x);
            squares[h] = add_square(squares[h], x[h][j].y);
            squares[h] = add_square(squares[h], x[h][j].z);
            squares[h] = add_square(squares[h], x[h][j].w);
        }
    }
}

// The thread's float4s of rows first.. of the down projection (zeros past rank).
__device__ void control_rows(const void *w, bool bf16, unsigned first, uint32_t rank, uint32_t n,
                             float4 (&wv)[control_down_rows][2][control_quads])
{
    const unsigned quads = n / 4;
#pragma unroll
    for (unsigned r = 0; r < control_down_rows; r++) {
        const bool row_in = first + r < rank;
        const size_t row = static_cast<size_t>(first + r) * 2 * quads;
        const size_t halves[2] = {row, row + quads};
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
#pragma unroll
            for (unsigned j = 0; j < control_quads; j++) {
                const unsigned q = threadIdx.x + j * threads;
                wv[r][h][j] = row_in && q < quads ? weights4(w, bf16, halves[h] + q) : float4{};
            }
        }
    }
}

// Both inputs times their rms_norm factor, rounded as rms_norm rounds them.
__device__ void control_normalize(float4 (&x)[2][control_quads], const pair_sum (&squares)[2],
                                  uint32_t n, float eps)
{
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
        const float scale = 1.0f / sqrtf(divide(squares[h], static_cast<float>(n)) + eps);
#pragma unroll
        for (unsigned j = 0; j < control_quads; j++) {
            x[h][j].x = x[h][j].x * scale;
            x[h][j].y = x[h][j].y * scale;
            x[h][j].z = x[h][j].z * scale;
            x[h][j].w = x[h][j].w * scale;
        }
    }
}

// Token t of the down projection, with the workgroup's rows already in wv.
__device__ void control_down_token(const rf_inkling_loop_controller_args &a, unsigned t,
                                   unsigned first,
                                   const float4 (&wv)[control_down_rows][2][control_quads])
{
    float4 x[2][control_quads];
    pair_sum squares[2] = {};
    control_inputs(a.cur + t * a.cur_stride, a.message + t * a.message_stride, a.n / 4, x, squares);
    group_sum_each(squares);
    control_normalize(x, squares, a.n, a.eps);
    float dot[control_down_rows] = {};
#pragma unroll
    for (unsigned r = 0; r < control_down_rows; r++) {
#pragma unroll
        for (unsigned h = 0; h < 2; h++) {
#pragma unroll
            for (unsigned j = 0; j < control_quads; j++) {
                dot[r] += wv[r][h][j].x * x[h][j].x + wv[r][h][j].y * x[h][j].y +
                          wv[r][h][j].z * x[h][j].z + wv[r][h][j].w * x[h][j].w;
            }
        }
    }
    group_sum_each(dot);
    if (threadIdx.x == 0) {
#pragma unroll
        for (unsigned r = 0; r < control_down_rows; r++) {
            if (first + r < a.rank) {
                a.low[static_cast<size_t>(t) * a.rank + first + r] = dot[r];
            }
        }
    }
}

// Workgroup (bx, by) takes rows control_down_rows bx.. and tokens per_row by .. per_row
// (by + 1) - 1, reading its rows once for them. A batch of up to RF_BATCH_MAX tokens takes one
// token a row, the rows of the other tokens' workgroups coming from the cache: 16 workgroups
// walking 8 tokens took 27.9 us at T = 8, 16 x 8 one token each 13.1. Prefill keeps 8 a row
// (one a row: 1356 -> 1336 tok/s at 2048 tokens).
// Narrow: the weights are BF16 (a kernel of its own: as a choice at run time it cost the
// set kernels of 7 and 8 tokens their last registers).
template <bool Narrow>
__device__ void control_down_body(const rf_inkling_loop_controller_args &a, unsigned bx,
                                  unsigned by, unsigned per_row)
{
    const unsigned first = bx * control_down_rows;
    float4 wv[control_down_rows][2][control_quads];
    control_rows(a.down, Narrow, first, a.rank, a.n, wv);
    const unsigned end = min(a.tokens, (by + 1) * per_row);
    for (unsigned t = by * per_row; t < end; t++) {
        control_down_token(a, t, first, wv);
    }
}

__global__ __launch_bounds__(threads) void control_down_kernel(rf_inkling_loop_controller_args a,
                                                               unsigned per_row)
{
    control_down_body<false>(a, blockIdx.x, blockIdx.y, per_row);
}

// Up and update: gain = W_gain low and forget = W_forget low (n x 64 each), then
//   out = (cur - tanh(forget) * cur) + tanh(gain) * message
// with every product and sum rounded, as ggml's separate ops round them. A half-wave takes a
// channel: its 16 lanes read one float4 of each 64-float row. Each thread does
// control_up_steps channels' worth. Every load, of every token, is issued before the first
// product: a token at a time, each token's loads waited on the last token's.
constexpr unsigned control_rank = 64;
constexpr unsigned control_up_steps = 2;
constexpr unsigned control_up_channels = threads / 16 * control_up_steps; // per workgroup

// Tokens t0 .. t0 + count - 1 (zeros past count): in lane 0, cur and message at the thread's
// channels.
template <unsigned T>
__device__ void control_up_inputs(const rf_inkling_loop_controller_args &a, unsigned t0,
                                  unsigned count, unsigned lane,
                                  const unsigned (&channel)[control_up_steps],
                                  float (&c)[T][control_up_steps], float (&m)[T][control_up_steps])
{
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        const size_t token = t0 + t;
#pragma unroll
        for (unsigned u = 0; u < control_up_steps; u++) {
            const bool in = t < count && lane == 0 && channel[u] < a.n;
            c[t][u] = in ? a.cur[token * a.cur_stride + channel[u]] : 0.0f;
            m[t][u] = in ? a.message[token * a.message_stride + channel[u]] : 0.0f;
        }
    }
}

// Workgroup (bx, by): channels control_up_channels bx.., tokens RF_BATCH_MAX by.. (T: their
// count, or more). ready() is called after the weights and inputs are loaded and before low
// is read: the fused kernel waits there for the down projection.
template <unsigned T, bool Narrow, typename Ready>
__device__ void control_up_body(const rf_inkling_loop_controller_args &a, unsigned bx, unsigned by,
                                Ready ready)
{
    const unsigned lane = threadIdx.x % 16;
    const unsigned half_wave = threadIdx.x / 16;
    const unsigned t0 = by * RF_BATCH_MAX;
    const unsigned count = min(a.tokens - t0, T);
    float4 g[control_up_steps];
    float4 f[control_up_steps];
    unsigned channel[control_up_steps];
#pragma unroll
    for (unsigned u = 0; u < control_up_steps; u++) {
        channel[u] = bx * control_up_channels + u * (threads / 16) + half_wave;
        const bool in = channel[u] < a.n;
        const size_t at = static_cast<size_t>(channel[u]) * (control_rank / 4) + lane;
        g[u] = in ? weights4(a.gain, Narrow, at) : float4{};
        f[u] = in ? weights4(a.forget, Narrow, at) : float4{};
    }
    float c[T][control_up_steps];
    float m[T][control_up_steps];
    control_up_inputs<T>(a, t0, count, lane, channel, c, m);
    ready();
    float4 l[T];
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        l[t] = t < count ? reinterpret_cast<const float4 *>(a.low + static_cast<size_t>(t0 + t) *
                                                                        a.rank)[lane]
                         : float4{};
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) {
        float *out = a.out + static_cast<size_t>(t0 + t) * a.n;
#pragma unroll
        for (unsigned u = 0; u < control_up_steps; u++) {
            float dg = g[u].x * l[t].x + g[u].y * l[t].y + g[u].z * l[t].z + g[u].w * l[t].w;
            float df = f[u].x * l[t].x + f[u].y * l[t].y + f[u].z * l[t].z + f[u].w * l[t].w;
            for (int offset = 8; offset > 0; offset /= 2) {
                dg += __shfl_xor(dg, offset, 16);
                df += __shfl_xor(df, offset, 16);
            }
            if (t < count && lane == 0 && channel[u] < a.n) {
#pragma clang fp contract(off)
                const float kept = c[t][u] - tanhf(df) * c[t][u];
                const float added = tanhf(dg) * m[t][u];
                out[channel[u]] = kept + added;
            }
        }
    }
}

struct control_no_wait {
    __device__ void operator()() const
    {
    }
};

template <unsigned T>
__global__ __launch_bounds__(threads) void control_up_kernel(rf_inkling_loop_controller_args a)
{
    control_up_body<T, false>(a, blockIdx.x, blockIdx.y, control_no_wait{});
}

// Both in one launch, for up to RF_BATCH_MAX tokens: workgroups 0 .. down_x * tokens - 1 are
// the down projection's (one token a row), then up's, which load their weights and inputs
// while down runs and then wait for every down workgroup, then, with a norm after
// (a.norm_weight), one a token that waits for every up workgroup and normalizes its row as
// rms_norm_kernel does. Counters (rf_wait, one 128-byte line each): done, finished and normed,
// which each workgroup of the down, up and norm phase adds 1 to; the last workgroup of the last
// phase sets them back to 0. Same bits as the separate kernels.
constexpr unsigned control_line = 32;
static_assert(3 * control_line <= RF_INKLING_CONTROL_COUNTERS);

template <unsigned T, bool Narrow>
__device__ void control_fused_body(const rf_inkling_loop_controller_args &a, unsigned block,
                                   unsigned down_x, unsigned up_groups)
{
    uint32_t *done = a.counters;
    uint32_t *finished = a.counters + control_line;
    uint32_t *normed = a.counters + size_t{2} * control_line;
    const unsigned down_groups = down_x * a.tokens;
    const bool norm_after = a.norm_weight != nullptr;
    if (block < down_groups) {
        control_down_body<Narrow>(a, block % down_x, block / down_x, 1);
        (void)rf_wait::arrive(*done);
        return;
    }
    const unsigned b = block - down_groups;
    if (b < up_groups) {
        control_up_body<T, Narrow>(a, b, 0, [&] { rf_wait::wait_for(done, down_groups); });
        if (rf_wait::arrive(*finished) == up_groups - 1 && !norm_after && threadIdx.x == 0) {
            // every up workgroup is past its wait
            *done = 0;
            *finished = 0;
        }
        return;
    }
    const size_t t = b - up_groups;
    if (!norm_after) {
        return; // (no norm workgroups are launched without one)
    }
    rf_wait::wait_for(finished, up_groups);
    rms_norm_row<true>(a.out + t * a.n, a.norm_weight, a.n, a.norm_eps, a.normed + t * a.n,
                       a.normed16 != nullptr ? a.normed16 + t * a.n : nullptr);
    if (rf_wait::arrive(*normed) == a.tokens - 1 && threadIdx.x == 0) {
        // every workgroup is past its wait
        *done = 0;
        *finished = 0;
        *normed = 0;
    }
}

template <unsigned T>
__global__ __launch_bounds__(threads) void control_fused_kernel(rf_inkling_loop_controller_args a,
                                                                unsigned down_x, unsigned up_groups)
{
    control_fused_body<T, false>(a, blockIdx.x, down_x, up_groups);
}

// rf_inkling_loop_controllers: up to RF_INKLING_CONTROLLERS_MAX controllers of the same shape in
// one launch, each on its own counters. Every controller's down workgroups come first, then the up
// ones, then the norms, so that the workgroups each phase waits for are dispatched before it.
// Narrow: all their weights are BF16.
struct control_set {
    rf_inkling_loop_controller_args a[RF_INKLING_CONTROLLERS_MAX];
};

template <unsigned T, bool Narrow>
__global__ __launch_bounds__(threads) void control_set_kernel(control_set s, unsigned count,
                                                              unsigned down_x, unsigned up_groups,
                                                              unsigned norm_groups)
{
    const unsigned down_groups = down_x * s.a[0].tokens;
    unsigned b = blockIdx.x;
    unsigned c = 0;
    unsigned block = 0;
    if (b < count * down_groups) {
        c = b / down_groups;
        block = b % down_groups;
    } else if (b - count * down_groups < count * up_groups) {
        b -= count * down_groups;
        c = b / up_groups;
        block = down_groups + b % up_groups;
    } else {
        b -= count * (down_groups + up_groups);
        c = b / norm_groups;
        block = down_groups + up_groups + b % norm_groups;
    }
    // constant indices: a variable one into the argument would put it all in scratch
    static_assert(RF_INKLING_CONTROLLERS_MAX == 3);
    switch (c) {
    case 0:
        control_fused_body<T, Narrow>(s.a[0], block, down_x, up_groups);
        break;
    case 1:
        control_fused_body<T, Narrow>(s.a[1], block, down_x, up_groups);
        break;
    default:
        control_fused_body<T, Narrow>(s.a[2], block, down_x, up_groups);
        break;
    }
}

} // namespace

namespace
{

// --- Loop controller, prefill ----------------------------------------------------------------
//
// Past RF_BATCH_MAX tokens (prefill, whose matrix products are f16 and not the bits of single
// tokens anyway) both projections are tiled FP32 matrix products. control_down_kernel
// normalized each token's 18 KB of inputs again in every one of its 16 row workgroups, with two
// workgroup reductions a token; control_up_kernel took a channel's 64 weights per half-wave
// and token. 1.27 and 1.04 ms a call at 2048 tokens (notes/2026-12-04-batch-segments.md).

// Down: a workgroup takes ctl_tokens tokens and all 64 rows, streaming both inputs through
// LDS ctl_k at a time. The rms_norm factors come out of the same pass (each half's sum of
// squares, as rms_norm sums them) and scale the two halves' dot products at the end:
//   low = s_cur * (W_cur . cur) + s_msg * (W_msg . msg)
// Every workgroup reads all of W (1.2 MB): 64 tokens a workgroup rather than 32 halves that
// (0.48 -> 0.44 ms a call at 2048 tokens) though only 32 workgroups remain, ~3 waves a SIMD.
// Each half in a workgroup of its own, adding to low atomically, was slower (0.56 ms); k
// tiles of 64 and 128 too (0.54, 0.70 ms with 32 tokens).
constexpr unsigned ctl_tokens = 64;
constexpr unsigned ctl_tpt = ctl_tokens / 16; // tokens a thread: 4 rows x 4 tokens
constexpr unsigned ctl_k = 32;
constexpr unsigned ctl_step = 16; // k's read from LDS before their products
static_assert(threads == 256 && control_rank == 64 && ctl_tpt == 4);

// LDS rows (k-major) padded for vector reads: a thread reads its 4 tokens and its 4 rows as
// float4s (scalar reads, 6 for 8 products, were the limit at 0.58 ms a call).
constexpr unsigned ctl_xs_row = ctl_tokens + 4;
constexpr unsigned ctl_ws_row = control_rank + 4;

// A tile: ctl_k inputs (from k0) of the workgroup's tokens, and the 64 rows' weights for them,
// ctl_quads float4 a token or row. Thread i holds float4 i % ctl_quads of tokens
// i / ctl_quads + j ctl_x_step and of rows i / ctl_quads + j ctl_x_step. Loaded a tile
// ahead, so that the loads overlap the previous tile's products.
constexpr unsigned ctl_quads = ctl_k / 4;
constexpr unsigned ctl_x_step = threads / ctl_quads;
constexpr unsigned ctl_x_loads = ctl_tokens / ctl_x_step;
constexpr unsigned ctl_w_loads = control_rank / ctl_x_step;
static_assert(ctl_quads <= wave && ctl_x_loads >= 1);

struct ctl_tile {
    float4 x[ctl_x_loads];
    float4 w[ctl_w_loads];
};

// Tile `tile` of both halves in turn: half tile / tiles, columns (tile % tiles) * ctl_k..
__device__ ctl_tile ctl_fetch(const rf_inkling_loop_controller_args &a, unsigned t0, unsigned tile,
                              unsigned tiles)
{
    const unsigned h = tile / tiles;
    const unsigned k = tile % tiles * ctl_k + 4 * (threadIdx.x % ctl_quads);
    const unsigned first = threadIdx.x / ctl_quads;
    const float *src = h == 0 ? a.cur : a.message;
    const size_t stride = h == 0 ? a.cur_stride : a.message_stride;
    ctl_tile t;
#pragma unroll
    for (unsigned j = 0; j < ctl_x_loads; j++) {
        const unsigned token = t0 + first + j * ctl_x_step;
        t.x[j] = token < a.tokens ? *reinterpret_cast<const float4 *>(src + token * stride + k)
                                  : float4{};
    }
#pragma unroll
    for (unsigned j = 0; j < ctl_w_loads; j++) {
        const unsigned row = first + j * ctl_x_step;
        t.w[j] = *reinterpret_cast<const float4 *>(static_cast<const float *>(a.down) +
                                                   static_cast<size_t>(row) * 2 * a.n +
                                                   static_cast<size_t>(h) * a.n + k);
    }
    return t;
}

// The tile into LDS, transposed (k-major), and its inputs' squares into sq (one a token).
__device__ void ctl_store(const ctl_tile &t, float (*xs)[ctl_xs_row], float (*ws)[ctl_ws_row],
                          pair_sum (&sq)[ctl_x_loads])
{
    const unsigned k = 4 * (threadIdx.x % ctl_quads);
    const unsigned first = threadIdx.x / ctl_quads;
#pragma unroll
    for (unsigned j = 0; j < ctl_x_loads; j++) {
        const unsigned token = first + j * ctl_x_step;
        xs[k][token] = t.x[j].x;
        xs[k + 1][token] = t.x[j].y;
        xs[k + 2][token] = t.x[j].z;
        xs[k + 3][token] = t.x[j].w;
        sq[j] = add_square(sq[j], t.x[j].x);
        sq[j] = add_square(sq[j], t.x[j].y);
        sq[j] = add_square(sq[j], t.x[j].z);
        sq[j] = add_square(sq[j], t.x[j].w);
    }
#pragma unroll
    for (unsigned j = 0; j < ctl_w_loads; j++) {
        const unsigned row = first + j * ctl_x_step;
        ws[k][row] = t.w[j].x;
        ws[k + 1][row] = t.w[j].y;
        ws[k + 2][row] = t.w[j].z;
        ws[k + 3][row] = t.w[j].w;
    }
}

// A tile's products of rows 4 rx.. with tokens 4 ty.., added to acc 32 at a time:
// one float over all 2304 products lost ~1e-5 (the batch kernel sums 9 a thread, then in a
// tree).
__device__ void ctl_products(const float (*xs)[ctl_xs_row], const float (*ws)[ctl_ws_row],
                             unsigned rx, unsigned ty, float (&acc)[ctl_tpt][4])
{
    const unsigned x0 = ctl_tpt * ty;
    const unsigned w0 = 4 * rx;
    for (unsigned k0 = 0; k0 < ctl_k; k0 += 32) {
        float part[ctl_tpt][4] = {};
        // ctl_step k's reads before their products: with a read then its products, each
        // read's latency was exposed (0.52 -> 0.48 ms a call with 32 tokens)
        for (unsigned k1 = k0; k1 < k0 + 32; k1 += ctl_step) {
            float4 x[ctl_step];
            float4 w4[ctl_step];
#pragma unroll
            for (unsigned k = 0; k < ctl_step; k++) {
                x[k] = *reinterpret_cast<const float4 *>(&xs[k1 + k][x0]);
                w4[k] = *reinterpret_cast<const float4 *>(&ws[k1 + k][w0]);
            }
#pragma unroll
            for (unsigned k = 0; k < ctl_step; k++) {
                const float w[4] = {w4[k].x, w4[k].y, w4[k].z, w4[k].w};
#pragma unroll
                for (unsigned r = 0; r < 4; r++) {
                    part[0][r] += w[r] * x[k].x;
                    part[1][r] += w[r] * x[k].y;
                    part[2][r] += w[r] * x[k].z;
                    part[3][r] += w[r] * x[k].w;
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < ctl_tpt; j++) {
#pragma unroll
            for (unsigned r = 0; r < 4; r++) {
                acc[j][r] += part[j][r];
            }
        }
    }
}

// Thread (row group rx = i % 16, token group ty = i / 16): rows 4 rx.., tokens 4 ty..
__global__
__launch_bounds__(threads) void control_down_prefill_kernel(rf_inkling_loop_controller_args a)
{
    __shared__ __attribute__((aligned(16))) float xs[ctl_k][ctl_xs_row];
    __shared__ __attribute__((aligned(16))) float ws[ctl_k][ctl_ws_row];
    __shared__ float scale[2][ctl_tokens];
    const unsigned t0 = blockIdx.x * ctl_tokens;
    const unsigned rx = threadIdx.x % 16;
    const unsigned ty = threadIdx.x / 16;
    float acc[2][ctl_tpt][4] = {}; // [half][token][row]
    pair_sum sq[2][ctl_x_loads] = {};
    const unsigned tiles = a.n / ctl_k;
    ctl_tile next = ctl_fetch(a, t0, 0, tiles);
#pragma unroll
    for (unsigned h = 0; h < 2; h++) { // a constant half: acc[h] stays in registers
        for (unsigned k = 0; k < tiles; k++) {
            const unsigned tile = h * tiles + k;
            __syncthreads(); // the previous tile's products done
            ctl_store(next, xs, ws, sq[h]);
            __syncthreads();
            if (tile + 1 < 2 * tiles) {
                next = ctl_fetch(a, t0, tile + 1, tiles);
            }
            ctl_products(xs, ws, rx, ty, acc[h]);
        }
    }
    // each token's squares: the ctl_quads lanes that loaded it
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
#pragma unroll
        for (unsigned j = 0; j < ctl_x_loads; j++) {
            for (int offset = ctl_quads / 2; offset > 0; offset /= 2) {
                const pair_sum o = {__shfl_xor(sq[h][j].hi, offset, ctl_quads),
                                    __shfl_xor(sq[h][j].lo, offset, ctl_quads)};
                sq[h][j] = sq[h][j] + o;
            }
            if (threadIdx.x % ctl_quads == 0) {
                scale[h][threadIdx.x / ctl_quads + j * ctl_x_step] =
                    1.0f / sqrtf(divide(sq[h][j], static_cast<float>(a.n)) + a.eps);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < ctl_tpt; j++) {
        const unsigned t = ctl_tpt * ty + j;
        if (t0 + t >= a.tokens) {
            continue;
        }
        float *low = a.low + (static_cast<size_t>(t0 + t) * a.rank + size_t{4} * rx);
#pragma unroll
        for (unsigned r = 0; r < 4; r++) {
            low[r] = scale[0][t] * acc[0][j][r] + scale[1][t] * acc[1][j][r];
        }
    }
}

// control_up_body's update, every product and sum rounded.
__device__ float control_update(float cur, float msg, float dg, float df)
{
#pragma clang fp contract(off)
    const float kept = cur - tanhf(df) * cur;
    const float added = tanhf(dg) * msg;
    return kept + added;
}

// Up and update: a workgroup takes ctl_up_channels channels and ctl_up_tokens tokens, with the
// channels' gain and forget rows and the tokens' low in LDS, k-major. Thread i (i % 16, i / 16)
// takes channels c4 = 4 (i % 16).. and tokens t4 = 4 (i / 16)..: three float4 reads a k for 32
// products (a channel and 8 tokens a thread read 10 floats for 16: 0.64 ms a call); the update as
// control_up_body writes it.
constexpr unsigned ctl_up_channels = 64;
constexpr unsigned ctl_up_tokens = 64;
constexpr unsigned ctl_up_row = 64 + 4; // padded, rows stay 16-byte aligned

// Rows r0.. (64 of them, `count` real) of a row-major [rows][64] matrix into lds k-major.
__device__ void ctl_up_load(const float *src, size_t stride, unsigned r0, size_t count,
                            float (*lds)[ctl_up_row])
{
    for (unsigned i = threadIdx.x; i < 64 * control_rank / 4; i += threads) {
        const unsigned r = i / (control_rank / 4);
        const unsigned k = 4 * (i % (control_rank / 4));
        const float4 v = r0 + r < count
                             ? *reinterpret_cast<const float4 *>(src + (r0 + r) * stride + k)
                             : float4{};
        lds[k][r] = v.x;
        lds[k + 1][r] = v.y;
        lds[k + 2][r] = v.z;
        lds[k + 3][r] = v.w;
    }
}

__global__
__launch_bounds__(threads) void control_up_prefill_kernel(rf_inkling_loop_controller_args a)
{
    __shared__ __attribute__((aligned(16))) float gs[control_rank][ctl_up_row];
    __shared__ __attribute__((aligned(16))) float fs[control_rank][ctl_up_row];
    __shared__ __attribute__((aligned(16))) float ls[control_rank][ctl_up_row];
    const unsigned c0 = blockIdx.x * ctl_up_channels;
    const unsigned t0 = blockIdx.y * ctl_up_tokens;
    ctl_up_load(static_cast<const float *>(a.gain), control_rank, c0, a.n, gs);
    ctl_up_load(static_cast<const float *>(a.forget), control_rank, c0, a.n, fs);
    const unsigned c4 = 4 * (threadIdx.x % 16); // channels c4..
    const unsigned t4 = 4 * (threadIdx.x / 16); // tokens t4..
    // The update's inputs, a thread's 4 channels as float4s (n a multiple of 4: all 4 in or all
    // out), loaded before the products so that the loads overlap them.
    const unsigned channel = c0 + c4;
    float4 cur[4];
    float4 msg[4];
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const size_t t = t0 + t4 + j;
        const bool in = t < a.tokens && channel < a.n;
        const size_t tc = in ? t : 0;
        const unsigned cc = in ? channel : 0;
        cur[j] = *reinterpret_cast<const float4 *>(a.cur + tc * a.cur_stride + cc);
        msg[j] = *reinterpret_cast<const float4 *>(a.message + tc * a.message_stride + cc);
    }
    ctl_up_load(a.low, a.rank, t0, a.tokens, ls);
    __syncthreads();
    float dg[4][4] = {}; // [token][channel]
    float df[4][4] = {};
    // 8 at a time, then those sums (the batch kernel sums 4 a lane, then in a tree)
    for (unsigned k0 = 0; k0 < control_rank; k0 += 8) {
        float pg[4][4] = {};
        float pf[4][4] = {};
#pragma unroll
        for (unsigned k = k0; k < k0 + 8; k++) {
            const float4 g4 = *reinterpret_cast<const float4 *>(&gs[k][c4]);
            const float4 f4 = *reinterpret_cast<const float4 *>(&fs[k][c4]);
            const float4 l4 = *reinterpret_cast<const float4 *>(&ls[k][t4]);
            const float g[4] = {g4.x, g4.y, g4.z, g4.w};
            const float f[4] = {f4.x, f4.y, f4.z, f4.w};
            const float l[4] = {l4.x, l4.y, l4.z, l4.w};
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
#pragma unroll
                for (unsigned u = 0; u < 4; u++) {
                    pg[j][u] += g[u] * l[j];
                    pf[j][u] += f[u] * l[j];
                }
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
#pragma unroll
            for (unsigned u = 0; u < 4; u++) {
                dg[j][u] += pg[j][u];
                df[j][u] += pf[j][u];
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const size_t t = t0 + t4 + j;
        if (t < a.tokens && channel < a.n) {
            *reinterpret_cast<float4 *>(a.out + t * a.n + channel) =
                float4{control_update(cur[j].x, msg[j].x, dg[j][0], df[j][0]),
                       control_update(cur[j].y, msg[j].y, dg[j][1], df[j][1]),
                       control_update(cur[j].z, msg[j].z, dg[j][2], df[j][2]),
                       control_update(cur[j].w, msg[j].w, dg[j][3], df[j][3])};
        }
    }
}

template <unsigned T>
void control_launch(const rf_inkling_loop_controller_args &a, unsigned chunks, hipStream_t stream)
{
    const unsigned down_x = groups_for(a.rank, control_down_rows);
    if (a.counters != nullptr && a.tokens <= RF_BATCH_MAX) {
        const unsigned up_groups = groups_for(a.n, control_up_channels);
        const unsigned norm_groups = a.norm_weight != nullptr ? a.tokens : 0;
        control_fused_kernel<T>
            <<<down_x * a.tokens + up_groups + norm_groups, threads, 0, stream>>>(a, down_x,
                                                                                  up_groups);
        return;
    }
    // counters or not; out 16-byte aligned for the up kernel's float4 stores
    if (a.tiled && a.tokens > RF_BATCH_MAX && a.n % ctl_k == 0 && aligned16(a.out)) {
        control_down_prefill_kernel<<<groups_for(a.tokens, ctl_tokens), threads, 0, stream>>>(a);
        control_up_prefill_kernel<<<dim3(groups_for(a.n, ctl_up_channels),
                                         groups_for(a.tokens, ctl_up_tokens)),
                                    threads, 0, stream>>>(a);
    } else {
        const unsigned per_row = a.tokens <= RF_BATCH_MAX ? 1 : RF_BATCH_MAX;
        control_down_kernel<<<dim3(groups_for(a.rank, control_down_rows),
                                   groups_for(a.tokens, per_row)),
                              threads, 0, stream>>>(a, per_row);
        control_up_kernel<T>
            <<<dim3(groups_for(a.n, control_up_channels), chunks), threads, 0, stream>>>(a);
    }
    if (a.norm_weight != nullptr) {
        rms_norm_kernel<true><<<a.tokens, threads, 0, stream>>>(a.out, a.norm_weight, a.n,
                                                                a.norm_eps, a.normed, a.normed16);
    }
}

} // namespace

namespace
{

// The arguments with their defaults filled in, and whether they are valid.
bool control_args(const rf_inkling_loop_controller_args &args, rf_inkling_loop_controller_args &a)
{
    a = args;
    a.tokens = a.tokens > 0 ? a.tokens : 1;
    a.cur_stride = a.cur_stride > 0 ? a.cur_stride : a.n;
    a.message_stride = a.message_stride > 0 ? a.message_stride : a.n;
    return a.rank == control_rank && a.n != 0 && a.n <= RF_NORM_MAX_N && a.n % 4 == 0 &&
           a.tokens <= RF_TOKENS_MAX && a.cur_stride % 4 == 0 && a.message_stride % 4 == 0 &&
           aligned16(a.cur) && aligned16(a.message) && aligned16(a.down) && aligned16(a.low) &&
           aligned16(a.gain) && aligned16(a.forget) &&
           (a.norm_weight == nullptr || (a.normed != nullptr && a.normed != a.out));
}

template <unsigned T>
void control_set_launch(const control_set &s, unsigned count, hipStream_t stream)
{
    const rf_inkling_loop_controller_args &a = s.a[0];
    const unsigned down_x = groups_for(a.rank, control_down_rows);
    const unsigned up_groups = groups_for(a.n, control_up_channels);
    const unsigned norm_groups = a.norm_weight != nullptr ? a.tokens : 0;
    const unsigned groups = count * (down_x * a.tokens + up_groups + norm_groups);
    if (a.bf16) {
        control_set_kernel<T, true>
            <<<groups, threads, 0, stream>>>(s, count, down_x, up_groups, norm_groups);
    } else {
        control_set_kernel<T, false>
            <<<groups, threads, 0, stream>>>(s, count, down_x, up_groups, norm_groups);
    }
}

} // namespace

extern "C" hipError_t
rf_inkling_loop_controllers(const struct rf_inkling_loop_controller_args *args, uint32_t count,
                            hipStream_t stream)
{
    if (count > RF_INKLING_CONTROLLERS_MAX) {
        return hipErrorInvalidValue;
    }
    control_set s{};
    bool together = count > 1;
    bool narrow = false;
    for (uint32_t c = 0; c < count; c++) {
        if (!control_args(args[c], s.a[c])) {
            return hipErrorInvalidValue;
        }
        const rf_inkling_loop_controller_args &a = s.a[c];
        const rf_inkling_loop_controller_args &a0 = s.a[0];
        narrow = narrow || a.bf16;
        // one launch: counters each, one shape, the same phases
        together = together && a.counters != nullptr && a.tokens <= RF_BATCH_MAX &&
                   a.tokens == a0.tokens && a.n == a0.n && a.bf16 == a0.bf16 &&
                   (a.norm_weight != nullptr) == (a0.norm_weight != nullptr);
        for (uint32_t e = 0; e < c; e++) {
            together = together && a.counters != s.a[e].counters;
        }
    }
    if (!together && narrow) {
        return hipErrorInvalidValue; // BF16 weights: only in a launch they all share
    }
    if (!together) {
        for (uint32_t c = 0; c < count; c++) {
            const hipError_t err = rf_inkling_loop_controller(&args[c], stream);
            if (err != hipSuccess) {
                return err;
            }
        }
        return hipSuccess;
    }
    static_assert(RF_BATCH_MAX == 8);
    switch (s.a[0].tokens) {
    case 1:
        control_set_launch<1>(s, count, stream);
        break;
    case 2:
        control_set_launch<2>(s, count, stream);
        break;
    case 3:
        control_set_launch<3>(s, count, stream);
        break;
    case 4:
        control_set_launch<4>(s, count, stream);
        break;
    case 5:
        control_set_launch<5>(s, count, stream);
        break;
    case 6:
        control_set_launch<6>(s, count, stream);
        break;
    case 7:
        control_set_launch<7>(s, count, stream);
        break;
    default:
        control_set_launch<8>(s, count, stream);
        break;
    }
    return hipGetLastError();
}

extern "C" hipError_t rf_inkling_loop_controller(const struct rf_inkling_loop_controller_args *args,
                                                 hipStream_t stream)
{
    rf_inkling_loop_controller_args a{};
    if (!control_args(*args, a) || a.bf16) { // BF16: only together, in rf_inkling_loop_controllers
        return hipErrorInvalidValue;
    }
    // workgroup row y takes tokens 8 y .. 8 y + 7, as a batch of its own would
    const unsigned chunks = groups_for(a.tokens, RF_BATCH_MAX);
    static_assert(RF_BATCH_MAX == 8);
    switch (std::min<uint32_t>(a.tokens, RF_BATCH_MAX)) {
    case 1:
        control_launch<1>(a, chunks, stream);
        break;
    case 2:
        control_launch<2>(a, chunks, stream);
        break;
    case 3:
        control_launch<3>(a, chunks, stream);
        break;
    case 4:
        control_launch<4>(a, chunks, stream);
        break;
    case 5:
        control_launch<5>(a, chunks, stream);
        break;
    case 6:
        control_launch<6>(a, chunks, stream);
        break;
    case 7:
        control_launch<7>(a, chunks, stream);
        break;
    default:
        control_launch<8>(a, chunks, stream);
        break;
    }
    return hipGetLastError();
}

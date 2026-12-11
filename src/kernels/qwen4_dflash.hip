// The kernels of Qwen4's DFlash2 drafter (rf_qwen4_ops.h) that the model's own pass has no
// use for: the k largest logits of a row, the block's convolution, and the positions a
// windowed attention sees. Its products, norms and attention are the model's.

#include "qwen4_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace
{

// --- The k largest ----------------------------------------------------------------------------

// A logit and where it is; index top_none: none.
struct top_entry {
    float value;
    uint32_t index;
};

constexpr uint32_t top_none = UINT32_MAX;
constexpr unsigned top_k_max = RF_QWEN4_TOP_K_MAX;
constexpr unsigned top_stretch = RF_QWEN4_TOP_K_STRETCH;
constexpr unsigned top_parts = RF_QWEN4_TOP_K_PARTS;
constexpr unsigned top_stretch_each = top_stretch / threads; // a thread's logits of a stretch
// a thread's entries of a row's parts
constexpr unsigned top_merge_each = top_parts * top_k_max / threads;
static_assert(top_stretch % threads == 0 && top_parts * top_k_max % threads == 0);
static_assert(sizeof(top_entry) == 2 * sizeof(float));
static_assert(RF_QWEN4_TOP_K_SCRATCH == 2 * top_parts * top_k_max);

// Whether a comes before b: the larger, of equals the lower index, and any before none.
__device__ bool top_before(top_entry a, top_entry b)
{
    if (a.index == top_none || b.index == top_none) {
        return a.index != top_none;
    }
    return a.value > b.value || (a.value == b.value && a.index < b.index);
}

// The k first of the workgroup's entries (P a thread, in `mine`), in order, into out: k
// rounds, each the first of what is left, which its thread then takes out. lds: an entry a
// thread.
template <unsigned P>
__device__ void top_rounds(top_entry (&mine)[P], unsigned k, top_entry *lds, top_entry *out)
{
    for (unsigned round = 0; round < k; round++) {
        top_entry first{0.0f, top_none};
#pragma unroll
        for (unsigned j = 0; j < P; j++) {
            if (top_before(mine[j], first)) {
                first = mine[j];
            }
        }
        lds[threadIdx.x] = first;
        __syncthreads();
        for (unsigned half = threads / 2; half > 0; half /= 2) {
            if (threadIdx.x < half && top_before(lds[threadIdx.x + half], lds[threadIdx.x])) {
                lds[threadIdx.x] = lds[threadIdx.x + half];
            }
            __syncthreads();
        }
        const top_entry won = lds[0];
        __syncthreads(); // every thread has read it: the next round writes lds
#pragma unroll
        for (unsigned j = 0; j < P; j++) {
            if (won.index != top_none && mine[j].index == won.index) {
                mine[j].index = top_none;
            }
        }
        if (threadIdx.x == 0) {
            out[round] = won;
        }
    }
}

// Workgroup (part, row): the k largest of the row's logits from part * top_stretch on.
__global__ __launch_bounds__(threads) void top_k_part_kernel(const float *logits, uint32_t n,
                                                             size_t row_stride, uint32_t k,
                                                             top_entry *parts)
{
    __shared__ top_entry lds[threads];
    const float *row = logits + blockIdx.y * row_stride;
    const uint32_t from = blockIdx.x * top_stretch;
    top_entry mine[top_stretch_each];
#pragma unroll
    for (unsigned j = 0; j < top_stretch_each; j++) {
        const uint32_t i = from + threadIdx.x + j * threads;
        const float v = i < n ? row[i] : NAN;
        mine[j] = top_entry{v, v == v ? i : top_none};
    }
    top_rounds<top_stretch_each>(
        mine, k, lds,
        parts + (static_cast<size_t>(blockIdx.y) * top_parts + blockIdx.x) * top_k_max);
}

// Workgroup (row): the k largest of its parts' entries.
__global__ __launch_bounds__(threads) void top_k_merge_kernel(const top_entry *parts,
                                                              uint32_t n_parts, uint32_t k,
                                                              int32_t *ids, float *values)
{
    __shared__ top_entry lds[threads];
    __shared__ top_entry out[top_k_max];
    const top_entry *row = parts + static_cast<size_t>(blockIdx.x) * top_parts * top_k_max;
    top_entry mine[top_merge_each];
#pragma unroll
    for (unsigned j = 0; j < top_merge_each; j++) {
        const uint32_t e = threadIdx.x + j * threads;
        mine[j] = e < n_parts * k ? row[static_cast<size_t>(e / k) * top_k_max + e % k]
                                  : top_entry{0.0f, top_none};
    }
    top_rounds<top_merge_each>(mine, k, lds, out);
    __syncthreads();
    if (threadIdx.x < k) {
        const top_entry e = out[threadIdx.x];
        const size_t at = static_cast<size_t>(blockIdx.x) * k + threadIdx.x;
        ids[at] = e.index == top_none ? -1 : static_cast<int32_t>(e.index);
        values[at] = e.index == top_none ? -INFINITY : e.value;
    }
}

// --- The block's convolution ------------------------------------------------------------------

constexpr unsigned conv_taps = 2;

// Grid (channels, position), a thread a channel.
__global__ __launch_bounds__(threads) void dflash_conv_kernel(rf_qwen4_dflash_conv_args a)
{
    const uint32_t c = blockIdx.x * threads + threadIdx.x;
    const size_t t = blockIdx.y;
    if (c >= a.channels) {
        return;
    }
    const uint32_t groups = a.channels / a.group;
    const uint32_t g = c / a.group;
    const float *coef = a.coef + (t * 2 + a.side) * conv_taps * groups;
    const float *base = a.base + static_cast<size_t>(a.side) * conv_taps * a.channels;
    const float *x = a.x + t * a.channels;
    // as ggml: the weight, the tap's term, then the terms added (no multiply-add of two)
    const float w0 = coef[g] + base[c];
    float r = w0 * x[c];
    if (t > 0) {
        const float w1 = coef[groups + g] + base[a.channels + c];
        const float term = w1 * (x - a.channels)[c];
        r = r + term;
    }
    a.out[t * a.channels + c] = r;
}

// --- The positions a window shows -------------------------------------------------------------

// Workgroup (query).
__global__ __launch_bounds__(threads) void window_visible_kernel(uint32_t pos, uint32_t window,
                                                                 uint32_t *visible, size_t stride)
{
    const uint32_t p = pos + blockIdx.x;
    const uint32_t count = p < window ? p + 1 : window;
    const uint32_t first = p + 1 - count;
    uint32_t *list = visible + blockIdx.x * stride;
    if (threadIdx.x == 0) {
        list[0] = count;
    }
    for (uint32_t i = threadIdx.x; i < count; i += threads) {
        list[1 + i] = first + i;
    }
}

} // namespace

extern "C" hipError_t rf_qwen4_top_k(const float *logits, uint32_t n, uint32_t rows,
                                     size_t row_stride, uint32_t k, float *scratch, int32_t *ids,
                                     float *values, hipStream_t stream)
{
    if (k == 0 || k > top_k_max || n > RF_QWEN4_TOP_K_MAX_N || logits == nullptr ||
        scratch == nullptr || ids == nullptr || values == nullptr) {
        return hipErrorInvalidValue;
    }
    if (rows == 0) {
        return hipSuccess;
    }
    auto *parts = reinterpret_cast<top_entry *>(scratch);
    const unsigned n_parts = n == 0 ? 1 : groups_for(n, top_stretch);
    top_k_part_kernel<<<dim3(n_parts, rows), threads, 0, stream>>>(logits, n, row_stride, k, parts);
    if (const hipError_t err = hipGetLastError(); err != hipSuccess) {
        return err;
    }
    top_k_merge_kernel<<<rows, threads, 0, stream>>>(parts, n_parts, k, ids, values);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_dflash_conv(const rf_qwen4_dflash_conv_args *args,
                                           hipStream_t stream)
{
    const rf_qwen4_dflash_conv_args &a = *args;
    if (a.x == nullptr || a.coef == nullptr || a.base == nullptr || a.out == nullptr ||
        a.out == a.x || a.group == 0 || a.channels % a.group != 0 || a.side > 1) {
        return hipErrorInvalidValue;
    }
    if (a.channels == 0 || a.tokens == 0) {
        return hipSuccess;
    }
    dflash_conv_kernel<<<dim3(groups_for(a.channels, threads), a.tokens), threads, 0, stream>>>(a);
    return hipGetLastError();
}

extern "C" hipError_t rf_qwen4_window_visible(uint32_t pos, uint32_t window, uint32_t tokens,
                                              uint32_t *visible, size_t stride, hipStream_t stream)
{
    if (visible == nullptr || window == 0 || stride <= window) {
        return hipErrorInvalidValue;
    }
    if (tokens == 0) {
        return hipSuccess;
    }
    window_visible_kernel<<<tokens, threads, 0, stream>>>(pos, window, visible, stride);
    return hipGetLastError();
}

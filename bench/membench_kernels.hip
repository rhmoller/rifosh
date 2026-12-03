#include "membench_kernels.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

constexpr unsigned read_threads = 256;
constexpr unsigned read_unroll = 4;
constexpr unsigned min_wave_size = 32;

__device__ uint64_t splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_kernel(uint64_t *dst, size_t words, uint64_t seed)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += stride) {
        dst[i] = splitmix64(seed + i);
    }
}

/* The two little-endian 64-bit words in a 16-byte vector, added. */
__device__ unsigned long long add_words(uint4 v)
{
    const unsigned long long low = (static_cast<unsigned long long>(v.y) << 32) | v.x;
    const unsigned long long high = (static_cast<unsigned long long>(v.w) << 32) | v.z;
    return low + high;
}

/*
 * Each thread streams 16-byte vectors with read_unroll loads in flight, so the memory system
 * sees enough outstanding requests to saturate. The sum keeps the loads from being optimised
 * away and lets a test prove every byte was read.
 */
__global__ __launch_bounds__(read_threads) void read_kernel(const uint4 *src, size_t vectors,
                                                            const uint64_t *odd_word,
                                                            unsigned long long *sum)
{
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long acc = 0;

    for (; i + (read_unroll - 1) * stride < vectors; i += read_unroll * stride) {
        uint4 v[read_unroll];
#pragma unroll
        for (unsigned u = 0; u < read_unroll; u++) {
            v[u] = src[i + u * stride];
        }
#pragma unroll
        for (unsigned u = 0; u < read_unroll; u++) {
            acc += add_words(v[u]);
        }
    }
    for (; i < vectors; i += stride) {
        acc += add_words(src[i]);
    }
    if (odd_word != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        acc += *odd_word;
    }

    const auto wave_size = static_cast<unsigned>(warpSize);
    for (unsigned offset = wave_size / 2; offset > 0; offset /= 2) {
        acc += __shfl_down(acc, offset);
    }
    __shared__ unsigned long long partial[read_threads / min_wave_size];
    const unsigned wave = threadIdx.x / wave_size;
    if (threadIdx.x % wave_size == 0) {
        partial[wave] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long total = 0;
        const unsigned waves = blockDim.x / wave_size;
        for (unsigned w = 0; w < waves; w++) {
            total += partial[w];
        }
        atomicAdd(sum, total);
    }
}

} // namespace

extern "C" hipError_t rf_membench_launch_fill(uint64_t *dst, size_t words, uint64_t seed,
                                              hipStream_t stream)
{
    if (words == 0) {
        return hipSuccess;
    }
    constexpr unsigned threads = 256;
    constexpr size_t max_blocks = 65536;
    const size_t needed = (words + threads - 1) / threads;
    const auto blocks = static_cast<unsigned>(needed < max_blocks ? needed : max_blocks);
    fill_kernel<<<blocks, threads, 0, stream>>>(dst, words, seed);
    return hipGetLastError();
}

extern "C" hipError_t rf_membench_launch_read(const uint64_t *src, size_t words, unsigned blocks,
                                              unsigned long long *sum, hipStream_t stream)
{
    if (words == 0) {
        return hipSuccess;
    }
    if (blocks == 0 || reinterpret_cast<uintptr_t>(src) % alignof(uint4) != 0) {
        return hipErrorInvalidValue;
    }
    const uint64_t *odd_word = words % 2 != 0 ? src + words - 1 : nullptr;
    read_kernel<<<blocks, read_threads, 0, stream>>>(reinterpret_cast<const uint4 *>(src),
                                                     words / 2, odd_word, sum);
    return hipGetLastError();
}

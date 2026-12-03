#ifndef MEMBENCH_KERNELS_H
#define MEMBENCH_KERNELS_H

/* Launchers for the memory-bandwidth kernels in membench_kernels.hip, callable from C. */

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Writes rf_splitmix64(seed + i) to dst[i] for every i < words. */
[[nodiscard]] hipError_t rf_membench_launch_fill(uint64_t *dst, size_t words, uint64_t seed,
                                                 hipStream_t stream);

/*
 * Adds every word of src[0..words) into *sum (wrapping), reading with `blocks` thread blocks.
 * src must be 16-byte aligned. *sum is not cleared first.
 */
[[nodiscard]] hipError_t rf_membench_launch_read(const uint64_t *src, size_t words, unsigned blocks,
                                                 unsigned long long *sum, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

#ifndef RF_GPU_H
#define RF_GPU_H

/*
 * Host-side GPU helpers. Host code is C23 and calls the HIP runtime API directly; kernels
 * live in .hip files and are reached through small extern "C" launch functions.
 */

#include <hip/hip_runtime_api.h>

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Returns true when err is hipSuccess. Otherwise prints the failed expression, its location
 * and the HIP error to stderr and returns false. Use through RF_HIP_CHECK.
 */
[[nodiscard]] bool rf_hip_check(hipError_t err, const char *expr, const char *file, int line);

#define RF_HIP_CHECK(expr) rf_hip_check((expr), #expr, __FILE__, __LINE__)

/*
 * A pass's launches go through this: while *ok, an err other than hipSuccess prints what
 * failed and the error to stderr and clears *ok. The first failure stops the rest: a caller
 * launches only while *ok.
 */
void rf_hip_latch(bool *ok, hipError_t err, const char *what);

/* Exit status for a test or benchmark that cannot run because no GPU is visible (CTest: SKIP). */
#define RF_EXIT_SKIP 77

/* True when at least one HIP device is visible; says why on stderr when not. */
[[nodiscard]] bool rf_gpu_available(void);

/*
 * Formats a concise GPU memory allocation failure message for `requested` bytes into `out`,
 * including free/total memory and a Linux GTT aperture hint when amdgpu's GTT limit is capped.
 */
void rf_gpu_alloc_error(size_t requested, char *out, size_t out_size);

struct rf_kvcache_io;

/* Streams `bytes` between device memory and an NVMe KV-cache I/O stream in staging chunks. */
[[nodiscard]] bool rf_gpu_save_device(struct rf_kvcache_io *io, const void *dev_ptr, size_t bytes,
                                      hipStream_t stream);
[[nodiscard]] bool rf_gpu_load_device(struct rf_kvcache_io *io, void *dev_ptr, size_t bytes,
                                      hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif

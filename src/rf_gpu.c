#include "rf_gpu.h"

#include "rf_kvcache.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

bool rf_hip_check(hipError_t err, const char *expr, const char *file, int line)
{
    if (err == hipSuccess) {
        return true;
    }
    fprintf(stderr, "%s:%d: %s failed: %s (%s)\n", file, line, expr, hipGetErrorName(err),
            hipGetErrorString(err));
    return false;
}

bool rf_gpu_available(void)
{
    int count = 0;
    hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        fprintf(stderr, "no GPU: hipGetDeviceCount failed: %s\n", hipGetErrorString(err));
        return false;
    }
    if (count == 0) {
        fputs("no GPU: no HIP devices visible\n", stderr);
        return false;
    }
    return true;
}

void rf_hip_latch(bool *ok, hipError_t err, const char *what)
{
    if (*ok && err != hipSuccess) {
        (void)fprintf(stderr, "rifosh: %s failed: %s\n", what, hipGetErrorString(err));
        *ok = false;
    }
}

bool rf_gpu_save_device(struct rf_kvcache_io *io, const void *dev_ptr, size_t bytes,
                        hipStream_t stream)
{
    if (bytes == 0) {
        return true;
    }
    size_t cap = 0;
    void *stage = rf_kvcache_staging(io, &cap);
    if (dev_ptr == nullptr || stage == nullptr || cap == 0) {
        return false;
    }
    const uint8_t *src = dev_ptr;
    size_t off = 0;
    while (off < bytes) {
        const size_t chunk = bytes - off < cap ? bytes - off : cap;
        if (!RF_HIP_CHECK(hipMemcpyAsync(stage, src + off, chunk, hipMemcpyDeviceToHost, stream)) ||
            !RF_HIP_CHECK(hipStreamSynchronize(stream)) || !rf_kvcache_write(io, stage, chunk)) {
            return false;
        }
        off += chunk;
    }
    return true;
}

bool rf_gpu_load_device(struct rf_kvcache_io *io, void *dev_ptr, size_t bytes, hipStream_t stream)
{
    if (bytes == 0) {
        return true;
    }
    size_t cap = 0;
    void *stage = rf_kvcache_staging(io, &cap);
    if (dev_ptr == nullptr || stage == nullptr || cap == 0) {
        return false;
    }
    uint8_t *dst = dev_ptr;
    size_t off = 0;
    while (off < bytes) {
        const size_t chunk = bytes - off < cap ? bytes - off : cap;
        if (!rf_kvcache_read(io, stage, chunk) ||
            !RF_HIP_CHECK(hipMemcpyAsync(dst + off, stage, chunk, hipMemcpyHostToDevice, stream)) ||
            !RF_HIP_CHECK(hipStreamSynchronize(stream))) {
            return false;
        }
        off += chunk;
    }
    return true;
}

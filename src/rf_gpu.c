#include "rf_gpu.h"

#include "rf_gpu_diag.h"
#include "rf_kvcache.h"

#include <hip/hip_runtime_api.h>

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifndef RIFOSH_HIP_ARCH
#define RIFOSH_HIP_ARCH "gfx1151"
#endif

static _Atomic bool hinted_no_device = false;
static _Atomic bool hinted_arch = false;
static _Atomic bool hinted_oom = false;

static void print_no_device_hint(void)
{
    if (atomic_exchange(&hinted_no_device, true)) {
        return;
    }
    struct rf_gpu_host_info h;
    rf_gpu_diag_probe("", &h);
    char hint[256];
    if (rf_gpu_diag_no_device(&h, hint, sizeof hint)) {
        (void)fprintf(stderr, "rifosh: hint: %s\n", hint);
    }
}

static void print_arch_hint(void)
{
    if (atomic_exchange(&hinted_arch, true)) {
        return;
    }
    int dev = 0;
    hipDeviceProp_t prop;
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        const char *arch = prop.gcnArchName[0] != '\0' ? prop.gcnArchName : prop.name;
        (void)fprintf(stderr, "rifosh: hint: visible GPU is %s, binary was built for %s\n", arch,
                      RIFOSH_HIP_ARCH);
    }
}

static void print_oom_hint(void)
{
    if (atomic_exchange(&hinted_oom, true)) {
        return;
    }
    struct rf_gpu_host_info h;
    rf_gpu_diag_probe("", &h);
    if (rf_gpu_diag_gtt_capped(&h)) {
        const double gtt_gib = (double)h.gtt_total_bytes / (1024.0 * 1024.0 * 1024.0);
        const double ram_gib = (double)h.ram_total_bytes / (1024.0 * 1024.0 * 1024.0);
        (void)fprintf(stderr,
                      "rifosh: hint: amdgpu GTT limit is %.1f GiB of %.1f GiB system RAM; raise "
                      "amdgpu.gttsize / ttm.pages_limit on the kernel command line (README "
                      "\"Building\") or lower --context / --slots\n",
                      gtt_gib, ram_gib);
    }
}

static void print_error_hint(hipError_t err)
{
    if (err == hipErrorNoDevice || err == hipErrorInitializationError) {
        print_no_device_hint();
    } else if (err == hipErrorNoBinaryForGpu || err == hipErrorInvalidDeviceFunction) {
        print_arch_hint();
    } else if (err == hipErrorOutOfMemory) {
        print_oom_hint();
    }
}

bool rf_hip_check(hipError_t err, const char *expr, const char *file, int line)
{
    if (err == hipSuccess) {
        return true;
    }
    (void)fprintf(stderr, "%s:%d: %s failed: %s (%s)\n", file, line, expr, hipGetErrorName(err),
                  hipGetErrorString(err));
    print_error_hint(err);
    return false;
}

bool rf_gpu_available(void)
{
    int count = 0;
    const hipError_t err = hipGetDeviceCount(&count);
    if (err != hipSuccess) {
        (void)fprintf(stderr, "no GPU: hipGetDeviceCount failed: %s\n", hipGetErrorString(err));
        print_no_device_hint();
        return false;
    }
    if (count == 0) {
        (void)fputs("no GPU: no HIP devices visible\n", stderr);
        print_no_device_hint();
        return false;
    }
    return true;
}

void rf_hip_latch(bool *ok, hipError_t err, const char *what)
{
    if (*ok && err != hipSuccess) {
        (void)fprintf(stderr, "rifosh: %s failed: %s\n", what, hipGetErrorString(err));
        print_error_hint(err);
        *ok = false;
    }
}

void rf_gpu_alloc_error(size_t requested, char *out, size_t out_size)
{
    size_t hip_free = 0;
    size_t hip_total = 0;
    const bool has_hip = hipMemGetInfo(&hip_free, &hip_total) == hipSuccess;
    struct rf_gpu_host_info h;
    rf_gpu_diag_probe("", &h);
    rf_gpu_diag_oom(&h, requested, has_hip ? (uint64_t)hip_free : 0ULL,
                    has_hip ? (uint64_t)hip_total : 0ULL, out, out_size);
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

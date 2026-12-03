#include "membench.h"

#include "membench_kernels.h"
#include "rf_gpu.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>

const char *rf_mem_kind_name(enum rf_mem_kind kind)
{
    switch (kind) {
    case RF_MEM_DEVICE:
        return "device";
    case RF_MEM_HOST_COHERENT:
        return "host-coherent";
    case RF_MEM_HOST_NONCOHERENT:
        return "host-noncoherent";
    case RF_MEM_MANAGED:
        return "managed";
    case RF_MEM_REGISTERED:
        return "registered";
    case RF_MEM_KIND_COUNT:
        break;
    }
    return "unknown";
}

static bool alloc_registered(struct rf_membuf *buf, size_t bytes)
{
    void *pages = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pages == MAP_FAILED) {
        return false;
    }
    if (!RF_HIP_CHECK(hipHostRegister(pages, bytes, hipHostRegisterMapped))) {
        munmap(pages, bytes);
        return false;
    }
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipHostGetDevicePointer(&device, pages, 0))) {
        (void)RF_HIP_CHECK(hipHostUnregister(pages));
        munmap(pages, bytes);
        return false;
    }
    buf->host = pages;
    buf->device = device;
    return true;
}

bool rf_membuf_alloc(struct rf_membuf *buf, enum rf_mem_kind kind, size_t bytes)
{
    *buf = (struct rf_membuf){.kind = kind, .bytes = 0};
    if (bytes == 0 || bytes % sizeof(uint64_t) != 0) {
        return false;
    }

    void *ptr = nullptr;
    bool ok = false;
    switch (kind) {
    case RF_MEM_DEVICE:
        ok = RF_HIP_CHECK(hipMalloc(&ptr, bytes));
        buf->device = ptr;
        break;
    case RF_MEM_HOST_COHERENT:
        ok = RF_HIP_CHECK(hipHostMalloc(&ptr, bytes, hipHostMallocCoherent));
        buf->device = ptr;
        buf->host = ptr;
        break;
    case RF_MEM_HOST_NONCOHERENT:
        ok = RF_HIP_CHECK(hipHostMalloc(&ptr, bytes, hipHostMallocNonCoherent));
        buf->device = ptr;
        buf->host = ptr;
        break;
    case RF_MEM_MANAGED:
        ok = RF_HIP_CHECK(hipMallocManaged(&ptr, bytes, hipMemAttachGlobal));
        buf->device = ptr;
        buf->host = ptr;
        break;
    case RF_MEM_REGISTERED:
        ok = alloc_registered(buf, bytes);
        break;
    case RF_MEM_KIND_COUNT:
        break;
    }

    if (!ok) {
        *buf = (struct rf_membuf){.kind = kind, .bytes = 0};
        return false;
    }
    buf->bytes = bytes;
    return true;
}

void rf_membuf_free(struct rf_membuf *buf)
{
    if (buf->bytes == 0) {
        return;
    }
    switch (buf->kind) {
    case RF_MEM_DEVICE:
    case RF_MEM_MANAGED:
        (void)RF_HIP_CHECK(hipFree(buf->device));
        break;
    case RF_MEM_HOST_COHERENT:
    case RF_MEM_HOST_NONCOHERENT:
        (void)RF_HIP_CHECK(hipHostFree(buf->host));
        break;
    case RF_MEM_REGISTERED:
        (void)RF_HIP_CHECK(hipHostUnregister(buf->host));
        munmap(buf->host, buf->bytes);
        break;
    case RF_MEM_KIND_COUNT:
        break;
    }
    *buf = (struct rf_membuf){.kind = buf->kind, .bytes = 0};
}

bool rf_membench_fill(const struct rf_membuf *buf, uint64_t seed)
{
    return RF_HIP_CHECK(rf_membench_launch_fill(buf->device, buf->bytes / sizeof(uint64_t), seed,
                                                nullptr)) &&
           RF_HIP_CHECK(hipDeviceSynchronize());
}

bool rf_membench_read(const struct rf_membuf *buf, unsigned blocks, uint64_t *checksum,
                      float *milliseconds)
{
    unsigned long long *sum = nullptr;
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    unsigned long long result = 0;
    float elapsed = 0.0f;

    bool ok =
        RF_HIP_CHECK(hipMalloc((void **)&sum, sizeof *sum)) &&
        RF_HIP_CHECK(hipMemset(sum, 0, sizeof *sum)) && RF_HIP_CHECK(hipEventCreate(&start)) &&
        RF_HIP_CHECK(hipEventCreate(&stop)) && RF_HIP_CHECK(hipEventRecord(start, nullptr)) &&
        RF_HIP_CHECK(rf_membench_launch_read(buf->device, buf->bytes / sizeof(uint64_t), blocks,
                                             sum, nullptr)) &&
        RF_HIP_CHECK(hipEventRecord(stop, nullptr)) && RF_HIP_CHECK(hipEventSynchronize(stop)) &&
        RF_HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop)) &&
        RF_HIP_CHECK(hipMemcpy(&result, sum, sizeof result, hipMemcpyDeviceToHost));

    if (stop != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(stop));
    }
    if (start != nullptr) {
        (void)RF_HIP_CHECK(hipEventDestroy(start));
    }
    if (sum != nullptr) {
        (void)RF_HIP_CHECK(hipFree(sum));
    }
    if (ok) {
        *checksum = result;
        *milliseconds = elapsed;
    }
    return ok;
}

uint64_t rf_splitmix64(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t rf_membench_reference_checksum(size_t words, uint64_t seed)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < words; i++) {
        sum += rf_splitmix64(seed + i);
    }
    return sum;
}

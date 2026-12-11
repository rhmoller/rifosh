#include "rf_gpu.h"

#include <hip/hip_runtime_api.h>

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

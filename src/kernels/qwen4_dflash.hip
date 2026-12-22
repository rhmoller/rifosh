// Qwen4-specific helper kernel for its DFlash2 drafter (rf_qwen4_ops.h): the positions a
// windowed attention sees, as the visible lists rf_qwen4_attention takes for QSA. The generic
// DFlash2 kernels (rf_top_k and rf_dflash_conv) live in kernels/dflash.hip.

#include "qwen4_common.h"
#include "rf_qwen4_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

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

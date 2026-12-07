#include "rf_loader.h"

#include "rf_gguf.h"
#include "rf_gpu.h"

#include <hip/hip_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum : size_t {
    PIECE = (size_t)16 << 20 /* stays in the CPU's cache between the two copies */
};

bool rf_loader_upload(const struct rf_gguf *g, const uint8_t *from, size_t n, uint8_t *to)
{
    void *pinned = nullptr;
    if (n == 0 || !RF_HIP_CHECK(hipHostMalloc(&pinned, PIECE, hipHostMallocDefault))) {
        return n == 0;
    }
    bool ok = true;
    for (size_t done = 0; done < n && ok; done += PIECE) {
        const size_t piece = n - done < PIECE ? n - done : PIECE;
        memcpy(pinned, from + done, piece);
        ok = RF_HIP_CHECK(hipMemcpy(to + done, pinned, piece, hipMemcpyHostToDevice));
        rf_gguf_release(g, (size_t)(from - g->file) + done, piece);
    }
    return RF_HIP_CHECK(hipHostFree(pinned)) && ok;
}

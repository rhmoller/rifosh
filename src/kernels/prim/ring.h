#ifndef RF_KERNELS_PRIM_RING_H
#define RF_KERNELS_PRIM_RING_H

// A recurrent state's ring of slots (rf_ring, rf_ops.h): which slot a token reads and which
// it writes. In an anonymous namespace, as the code was in qwen4_common.h (see prim/math.h).

#include "rf_ops.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace
{

[[maybe_unused]] __device__ uint32_t ring_slots(const rf_ring &r)
{
    return r.slots > 0 ? r.slots : 1;
}

// Slot k (taken modulo the slots), plus offset.
[[maybe_unused]] __device__ float *ring_at(const rf_ring &r, size_t k, size_t offset)
{
    return r.base + (k % ring_slots(r)) * r.stride + offset;
}

// Whether the state after token t of a pass of `tokens` goes to its slot.
[[maybe_unused]] __device__ bool ring_keeps(const rf_ring &r, size_t t, size_t tokens)
{
    return t + 1 == tokens || tokens < ring_slots(r);
}

} // namespace

#endif

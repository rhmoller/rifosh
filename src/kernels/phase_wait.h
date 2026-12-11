#ifndef RF_KERNELS_PHASE_WAIT_H
#define RF_KERNELS_PHASE_WAIT_H

// Waiting between the phases of one launch, through counters in global memory (a whole MoE
// block in one launch, a fused loop controller). Waiting cannot deadlock where a workgroup waits
// only for workgroups of lower index: AMD GPUs start a kernel's workgroups in order of their
// index. Each counter should have a 128-byte line of its own: atomics on one address are
// serialized.

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rf_wait
{

// Returns once *c == target, with what was written before it got there visible to the whole
// workgroup. Polled with relaxed loads: on gfx11 an acquire invalidates the L0 and GL1 caches,
// and hundreds of waiting workgroups doing that at every poll would empty the caches the
// working ones read their inputs through. One acquire, by one thread, once (GL1 is shared by
// the workgroup's waves; the barrier's own acquire covers the L0 of a second CU in WGP mode).
inline __device__ void wait_for(const uint32_t *c, uint32_t target)
{
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
}

// Adds 1 to c once the workgroup's writes are visible to whoever sees the new count; returns
// the count before, to every thread.
inline __device__ uint32_t arrive(uint32_t &c)
{
    __shared__ uint32_t before;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); // each wave's own stores done
    __syncthreads();
    if (threadIdx.x == 0) {
        before = __hip_atomic_fetch_add(&c, 1U, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    return before;
}

} // namespace rf_wait

#endif

#ifndef RF_KERNELS_MOE_GROUPS_H
#define RF_KERNELS_MOE_GROUPS_H

// A batch's picks grouped by expert (rf_moe_groups, rf_kernels.h), as the grouped expert
// kernels walk them: a workgroup row takes one group's expert and its picks in chunks, each
// lane loading its share of the weights once a chunk and taking the dot product with every
// pick's input in the one-token order.

#include "rf_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace rf_groups
{

constexpr unsigned group_chunk = 4;

// The next up to group_chunk picks of a group (lowest first), taken out of `left`; their count.
inline __device__ unsigned next_picks(uint64_t &left, unsigned (&pick)[group_chunk])
{
    unsigned m = 0;
#pragma unroll
    for (unsigned i = 0; i < group_chunk; i++) {
        pick[i] = left != 0 ? static_cast<unsigned>(__builtin_ctzll(left)) : 0;
        m += left != 0 ? 1 : 0;
        left &= left - 1;
    }
    return m;
}

// The picks ids[0 .. n) grouped by expert (rf_moe_group), by a workgroup of at least n
// threads: each pick finds whether it is its expert's first, the first ones count the firsts
// before them for their group's index and collect their expert's picks.
inline __device__ void group_picks(const int32_t *ids, uint32_t n, rf_moe_groups *groups)
{
    __shared__ int32_t id[RF_MOE_MAX_PICKS];
    __shared__ uint64_t firsts;
    static_assert(RF_MOE_MAX_PICKS == 64);
    const unsigned p = threadIdx.x;
    if (p == 0) {
        firsts = 0;
    }
    if (p < n) {
        id[p] = ids[p];
    }
    __syncthreads();
    // the picks with p's expert, as bits; unrolled so that the reads overlap
    uint64_t same = 0;
    if (p < n) {
        const int32_t mine = id[p];
#pragma unroll 16
        for (unsigned q = 0; q < n; q++) {
            same |= id[q] == mine ? uint64_t{1} << q : 0;
        }
    }
    const uint64_t below = (uint64_t{1} << p) - 1; // p < 64 where it is used
    const bool first = p < n && (same & below) == 0;
    if (first) {
        atomicOr(reinterpret_cast<unsigned long long *>(&firsts), uint64_t{1} << p);
    }
    __syncthreads();
    if (first) {
        const auto u = static_cast<unsigned>(__builtin_popcountll(firsts & below));
        groups->expert[u] = id[p];
        groups->members[u] = same; // all at or after p, as p is the first
    }
    if (p == 0) {
        groups->count = static_cast<uint32_t>(__builtin_popcountll(firsts));
    }
}

} // namespace rf_groups

#endif

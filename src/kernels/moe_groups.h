#ifndef RF_KERNELS_MOE_GROUPS_H
#define RF_KERNELS_MOE_GROUPS_H

// A batch's picks grouped by expert (rf_moe_groups, rf_kernels.h), as the grouped expert
// kernels walk them: a workgroup row takes one group's expert and its picks in chunks, each
// lane loading its share of the weights once a chunk and taking the dot product with every
// pick's input in the one-token order.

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

} // namespace rf_groups

#endif

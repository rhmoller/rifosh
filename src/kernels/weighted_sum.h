#ifndef RF_KERNELS_WEIGHTED_SUM_H
#define RF_KERNELS_WEIGHTED_SUM_H

// The router-weighted sum of one token's expert outputs (rf_moe_weighted_sum), shared by its
// kernel and the convolution that takes it as its input (rf_short_conv with picked).

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Row r of sum_j picks[j * rows + r] * weights[j], j = 0 .. n_used - 1: each product rounded
// (as moe_matvec_sum, which goes through LDS), then added in order.
__device__ inline float weighted_row(const float *picks, const float *weights, uint32_t n_used,
                                     size_t rows, size_t r)
{
#pragma clang fp contract(off)
    float sum = picks[r] * weights[0];
    for (unsigned j = 1; j < n_used; j++) {
        sum += picks[j * rows + r] * weights[j];
    }
    return sum;
}

#endif

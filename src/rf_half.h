#ifndef RF_HALF_H
#define RF_HALF_H

/* IEEE 754 binary16 to binary32, exact for every input (subnormals, infinities, NaN). */

#include <stdint.h>
#include <string.h>

static inline float rf_half_to_float(uint16_t half)
{
    const uint32_t h = half;
    const uint32_t sign = (h & 0x8000U) << 16;
    const uint32_t exponent = (h >> 10) & 0x1FU;
    uint32_t mantissa = h & 0x3FFU;
    uint32_t bits = 0;

    if (exponent == 0x1FU) { /* infinity or NaN */
        bits = sign | 0x7F800000U | (mantissa << 13);
    } else if (exponent != 0) { /* normal */
        bits = sign | ((exponent + 112U) << 23) | (mantissa << 13);
    } else if (mantissa == 0) { /* zero */
        bits = sign;
    } else { /* subnormal: renormalise */
        uint32_t e = 113;
        while ((mantissa & 0x400U) == 0) {
            mantissa <<= 1;
            e--;
        }
        bits = sign | (e << 23) | ((mantissa & 0x3FFU) << 13);
    }

    float f = 0.0f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

#endif

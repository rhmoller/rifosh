#ifndef RF_HALF_H
#define RF_HALF_H

/*
 * IEEE 754 binary16 <-> binary32. half_to_float is exact for every input (subnormals,
 * infinities, NaN). float_to_half rounds to nearest, ties to even, as x86's F16C
 * (vcvtps2ph, which ggml's GGML_FP32_TO_FP16 uses there) does: overflow gives infinity, and a
 * NaN stays a NaN of the same sign, quieted, keeping the top 9 bits of its payload.
 */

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

static inline uint16_t rf_float_to_half(float f)
{
    uint32_t x = 0;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000U;
    const uint32_t abs = x & 0x7FFFFFFFU;

    if (abs > 0x7F800000U) { /* NaN */
        return (uint16_t)(sign | 0x7E00U | ((abs >> 13) & 0x3FFU));
    }
    if (abs >= 0x477FF000U) { /* 65520 and up, infinity included, round to infinity */
        return (uint16_t)(sign | 0x7C00U);
    }
    if (abs >= 0x38800000U) { /* normal: 2^-14 and up */
        uint32_t half = ((abs >> 23) - 112U) << 10 | ((abs >> 13) & 0x3FFU);
        const uint32_t rest = abs & 0x1FFFU;
        if (rest > 0x1000U || (rest == 0x1000U && (half & 1U) != 0)) {
            half++; /* a carry into the exponent is the right answer */
        }
        return (uint16_t)(sign | half);
    }
    /* Subnormal or zero: the value is m * 2^(e - 150); in units of 2^-24 that is m >> shift. */
    const uint32_t e = abs >> 23;
    const uint32_t shift = 126U - e;
    if (shift > 24) { /* below 2^-25: rounds to zero (2^-25 itself cannot occur here) */
        return (uint16_t)sign;
    }
    const uint32_t m = (abs & 0x7FFFFFU) | (e != 0 ? 0x800000U : 0);
    uint32_t q = m >> shift;
    const uint32_t rest = m & ((1U << shift) - 1U);
    const uint32_t halfway = 1U << (shift - 1U);
    if (rest > halfway || (rest == halfway && (q & 1U) != 0)) {
        q++; /* may become 0x400, the smallest normal, which is right */
    }
    return (uint16_t)(sign | q);
}

#endif

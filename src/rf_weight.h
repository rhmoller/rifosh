#ifndef RF_WEIGHT_H
#define RF_WEIGHT_H

#include "rf_quant.h"

#include <stdint.h>

/* A weight matrix of `rows` rows of k, on the device. */
struct rf_weight {
    const uint8_t *data;
    enum rf_qtype type;
    uint32_t rows;
    uint32_t k;
};

#endif

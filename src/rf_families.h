#ifndef RF_FAMILIES_H
#define RF_FAMILIES_H

/*
 * The model families rifosh runs, for rf_engine_open and rf_serve: a list that ends with a
 * null. Adding a model is a line in rf_families.c. A build without a GPU has none.
 */

#include "rf_engine.h"

extern const struct rf_engine_model *const rf_families[];

#endif

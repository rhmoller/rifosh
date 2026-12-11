/*
 * rf_families.h's list for `rifosh_toy`: the command line and the server of src/main.c, with
 * the toy family (toy_family.h) and no other. What the server's tests run.
 */
#include "rf_families.h"

#include "rf_engine.h"
#include "toy_family.h"

const struct rf_engine_model *const rf_families[] = {&toy_family, nullptr};

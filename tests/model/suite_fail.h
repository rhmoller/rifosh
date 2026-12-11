#ifndef SUITE_FAIL_H
#define SUITE_FAIL_H
/* family_suite.h's fail_pass for a real model (suite_fail.c says how). */

#include <stdint.h>

struct rf_engine;

void suite_fail_pass(struct rf_engine *e, uint32_t nth);

#endif

/*
 * The family suite (family_suite.h) for NemoChonk, which has no drafter yet: plain decoding,
 * its snapshots and a failed pass. Needs RIFOSH_NEMOCHONK and a GPU. Labels: model, gpu.
 */
#include "family_suite.h"
#include "rf_engine.h"
#include "rf_engine_nemochonk.h"
#include "rf_gpu.h"
#include "suite_fail.h"

#include <stdlib.h>

static const struct rf_engine_model *const families[] = {&rf_engine_nemochonk, nullptr};

static const char *model(void)
{
    return getenv("RIFOSH_NEMOCHONK");
}

const struct suite_family suite_family = {
    .families = families,
    .model = model,
    .draft = nullptr, /* (none) */
    .needs = "RIFOSH_NEMOCHONK is not set",
    .available = rf_gpu_available,
    .prompt = "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using "
              "quicksort.\"\"\"\n",
    .fail_pass = suite_fail_pass,
};

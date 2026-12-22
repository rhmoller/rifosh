/*
 * The family suite (family_suite.h) for Muse Glimmer 1.5 with its DFlash-2 drafter.
 * Needs RIFOSH_MUSE, RIFOSH_MUSE_DFLASH, and a GPU. Labels: model, gpu.
 */
#include "family_suite.h"
#include "rf_engine.h"
#include "rf_engine_muse.h"
#include "rf_gpu.h"
#include "suite_fail.h"

#include <stdlib.h>

static const struct rf_engine_model *const families[] = {&rf_engine_muse, nullptr};

static const char *model(void)
{
    return getenv("RIFOSH_MUSE");
}

static const char *draft(void)
{
    return getenv("RIFOSH_MUSE_DFLASH");
}

const struct suite_family suite_family = {
    .families = families,
    .model = model,
    .draft = draft,
    .needs = "RIFOSH_MUSE or RIFOSH_MUSE_DFLASH is not set",
    .available = rf_gpu_available,
    .prompt = "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using "
              "quicksort.\"\"\"\n",
    .fail_pass = suite_fail_pass,
};

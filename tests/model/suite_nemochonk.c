/*
 * The family suite (family_suite.h) for NemoChonk with its MTP drafter; built again with
 * NEMOCHONK_DFLASH for the DFlash2 drafter. Needs RIFOSH_NEMOCHONK, the drafter
 * (RIFOSH_NEMOCHONK_MTP or RIFOSH_NEMOCHONK_DFLASH) and a GPU. Labels: model, gpu.
 */
#include "family_suite.h"
#include "rf_engine.h"
#include "rf_engine_nemochonk.h"
#include "rf_gpu.h"
#include "suite_fail.h"

#include <stdlib.h>

#ifdef NEMOCHONK_DFLASH
#define DRAFTER "RIFOSH_NEMOCHONK_DFLASH"
#else
#define DRAFTER "RIFOSH_NEMOCHONK_MTP"
#endif

static const struct rf_engine_model *const families[] = {&rf_engine_nemochonk, nullptr};

static const char *model(void)
{
    return getenv("RIFOSH_NEMOCHONK");
}

static const char *draft(void)
{
    return getenv(DRAFTER);
}

const struct suite_family suite_family = {
    .families = families,
    .model = model,
    .draft = draft,
    .needs = "RIFOSH_NEMOCHONK or " DRAFTER " is not set",
    .available = rf_gpu_available,
    .prompt = "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using "
              "quicksort.\"\"\"\n",
    .fail_pass = suite_fail_pass,
};

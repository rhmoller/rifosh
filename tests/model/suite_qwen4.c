/*
 * The family suite (family_suite.h) for Qwen4 with its MTP drafter; built again with
 * QWEN4_DFLASH for the DFlash2 drafter. Needs RIFOSH_QWEN4, the drafter's file
 * (RIFOSH_QWEN4_MTP or RIFOSH_QWEN4_DFLASH) and a GPU. Labels: model, gpu.
 */
#include "family_suite.h"
#include "rf_engine.h"
#include "rf_engine_qwen4.h"
#include "rf_gpu.h"
#include "suite_fail.h"

#include <stdlib.h>

#ifdef QWEN4_DFLASH
#define DRAFTER "RIFOSH_QWEN4_DFLASH"
#else
#define DRAFTER "RIFOSH_QWEN4_MTP"
#endif

static const struct rf_engine_model *const families[] = {&rf_engine_qwen4, nullptr};

static const char *model(void)
{
    return getenv("RIFOSH_QWEN4");
}

static const char *draft(void)
{
    return getenv(DRAFTER);
}

const struct suite_family suite_family = {
    .families = families,
    .model = model,
    .draft = draft,
    .needs = "RIFOSH_QWEN4 or " DRAFTER " is not set",
    .available = rf_gpu_available,
    .prompt = "def quicksort(arr):\n    \"\"\"Sort a list of numbers in ascending order using "
              "quicksort.\"\"\"\n",
    .fail_pass = suite_fail_pass,
};

#include "rf_families.h"

#include "rf_engine.h"

#ifdef RIFOSH_HAVE_GPU
#include "rf_engine_inkling.h"
#include "rf_engine_muse.h"
#include "rf_engine_nemochonk.h"
#include "rf_engine_qwen4.h"
#endif

const struct rf_engine_model *const rf_families[] = {
#ifdef RIFOSH_HAVE_GPU
    &rf_engine_inkling,
    &rf_engine_qwen4,
    &rf_engine_nemochonk,
    &rf_engine_muse,
#endif
    nullptr,
};

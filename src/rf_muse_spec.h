#ifndef RF_MUSE_SPEC_H
#define RF_MUSE_SPEC_H

/*
 * Muse Glimmer behind the speculative decoder (rf_spec.h). Both DFlash-2 and prompt-lookup
 * adapters set `cheap_verify = true` so the speculative loop uses wider verification batches
 * (up to 15 drafts = 16-token WMMA tile) that amortize the dense 14.3 GiB weight read.
 */

#include "rf_muse_forward.h"
#include "rf_spec.h"

enum {
    /* Default drafts per step with Muse Glimmer DFlash-2 (full 16-token WMMA tile). */
    RF_MUSE_SPEC_DFLASH_N_DRAFT = 15,
    /* Default p_min threshold for DFlash-2 (16-token verification is nearly free on dense 30B). */
    RF_MUSE_SPEC_DFLASH_P_MIN_PCT = 0,
};

[[nodiscard]] bool rf_muse_spec_model(struct rf_muse_forward *f, struct rf_spec_model *m);
[[nodiscard]] bool rf_muse_lookup_spec_model(struct rf_muse_forward *f, struct rf_spec_model *m);

#endif

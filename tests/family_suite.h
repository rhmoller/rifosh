#ifndef FAMILY_SUITE_H
#define FAMILY_SUITE_H

/*
 * The family suite (family_suite.c): what the engine promises of any model family
 * (rf_engine.h, rf_engine_model.h), written against the engine alone and built once a family
 * and drafter. Each build links one of these, which names the family and its files.
 */

#include "rf_engine.h"

#include <stdint.h>

struct suite_family {
    const struct rf_engine_model *const *families; /* rf_engine_open's */
    /* The model's file and its drafter's; null: not here, and the suite is skipped with
     * `needs`. draft itself is null for a family without a drafter: then plain decoding is
     * held to the end of the context, and the drafted tests have nothing to check. */
    const char *(*model)(void);
    const char *(*draft)(void);
    const char *needs;
    bool (*available)(void); /* or null: always (no GPU needed) */
    const char *prompt;      /* text, tokenized with the model's tokenizer */
    /* Called once the engine is open, or null. */
    void (*opened)(struct rf_engine *e);
    /* Makes the model's nth pass after a prefill fail (0: none); null where a family cannot be
     * told to fail. */
    void (*fail_pass)(struct rf_engine *e, uint32_t nth);
};

extern const struct suite_family suite_family;

#endif

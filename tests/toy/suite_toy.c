/*
 * The family suite (family_suite.h) for the toy family: no GPU, no files but the one the build
 * writes. Its drafter is told to be wrong, unsure and silent now and then, so that every
 * branch of a round is taken.
 */
#include "family_suite.h"
#include "rf_engine.h"
#include "toy_family.h"

#include <stdint.h>

static const struct rf_engine_model *const families[] = {&toy_family, nullptr};

static const char *file(void)
{
    return TOY_MODEL_FILE;
}

static void opened(struct rf_engine *e)
{
    struct toy_controls *c = toy_controls(e);
    c->wrong_every = 3;
    c->unsure_every = 7;
    c->nothing_every = 5;
}

static void fail_pass(struct rf_engine *e, uint32_t nth)
{
    toy_controls(e)->fail_pass = nth;
}

const struct suite_family suite_family = {
    .families = families,
    .model = file,
    .draft = file,
    .needs = "the toy's file",
    .prompt = "ramble: the quick brown fox jumps over",
    .opened = opened,
    .fail_pass = fail_pass,
};

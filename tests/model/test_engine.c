/*
 * Model and GPU tiers: Inkling behind the engine (rf_engine.h), with its drafter. What the
 * engine itself promises and no test of the forward pass sees: the drafts a round are cut to
 * the family's most, a prefill of nothing is refused, and a reset takes the drafter back too.
 *
 * Needs RIFOSH_MODEL, RIFOSH_DRAFT (the dspark GGUF) and a GPU. Labels: model, gpu.
 */

#include "rf_engine.h"
#include "rf_engine_inkling.h"
#include "rf_gpu.h"
#include "rf_spec.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum {
    STEPS = 12,
    CONTEXT = 128,
    ASKED = 100 /* drafts a round: more than any family takes */
};

/* test_spec.c's prompt. */
static const int32_t prompt[] = {1719,   157021, 2227,   7,      4754,   8,      25,     198,
                                 149862, 172706, 32690,  149878, 150299, 149879, 150920, 149881,
                                 160218, 150410, 150151, 157021, 2227,   13,     70646,  198};
enum {
    PROMPT = sizeof prompt / sizeof prompt[0]
};

static struct rf_engine *engine(void)
{
    static struct rf_engine e;
    static bool open = false;
    if (open) {
        return &e;
    }
    const char *model = getenv("RIFOSH_MODEL");
    const char *draft = getenv("RIFOSH_DRAFT");
    if (model == nullptr || *model == '\0' || draft == nullptr || *draft == '\0') {
        RF_SKIP("RIFOSH_MODEL or RIFOSH_DRAFT is not set");
    }
    if (!rf_gpu_available()) {
        RF_SKIP("no GPU");
    }
    const struct rf_engine_options o = {
        .model = model, .draft = draft, .context = CONTEXT, .n_draft = ASKED, .p_min = 0.0f};
    static const struct rf_engine_model *const families[] = {&rf_engine_inkling, nullptr};
    char error[256] = "";
    if (!rf_engine_open(families, &o, &e, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "opening %s: %s", model, error);
        exit(1);
    }
    open = true;
    return &e;
}

struct collected {
    int32_t tokens[STEPS];
    uint32_t n;
};

static bool collect(void *ctx, int32_t token)
{
    struct collected *c = ctx;
    if (c->n < STEPS) {
        c->tokens[c->n++] = token;
    }
    return true;
}

RF_TEST(drafts_a_round_are_cut_to_the_familys_most)
{
    const struct rf_engine *e = engine();
    RF_CHECK(e->drafter);
    RF_CHECK_UINT_EQ(e->o.n_draft, RF_ENGINE_DRAFT_MAX);
}

RF_TEST(a_prefill_of_nothing_is_refused)
{
    struct rf_engine *e = engine();
    RF_REQUIRE(rf_engine_reset(e));
    int32_t next = -1;
    RF_CHECK(!rf_engine_prefill(e, prompt, 0, nullptr, &next));
    RF_CHECK_INT_EQ(next, -1);
    RF_CHECK_UINT_EQ(rf_engine_position(e), 0);
}

/* After a drafted generation the drafter is at the pass's position. A reset and a plain
 * prefill to that same position leave it with the other conversation's caches: it is not in
 * step, whatever its position was. And the drafted tokens from a reset are the first ones. */
RF_TEST(a_reset_takes_the_drafter_back_too)
{
    struct rf_engine *e = engine();
    struct collected first = {0};
    struct collected again = {0};
    struct rf_spec_stats stats;
    RF_REQUIRE(rf_engine_reset(e));
    RF_REQUIRE(rf_engine_speculate(e, prompt, PROMPT, STEPS, collect, &first, &stats));
    RF_CHECK_UINT_EQ(first.n, STEPS);
    RF_CHECK(rf_engine_draft_in_step(e));
    const uint32_t was = rf_engine_position(e);
    RF_REQUIRE(was > PROMPT && was < CONTEXT);

    int32_t other[CONTEXT];
    for (uint32_t i = 0; i < was; i++) {
        other[i] = prompt[(i * 5 + 1) % PROMPT];
    }
    RF_REQUIRE(rf_engine_reset(e));
    RF_REQUIRE(rf_engine_prefill(e, other, was, nullptr, nullptr));
    RF_CHECK_UINT_EQ(rf_engine_position(e), was);
    RF_CHECK(!rf_engine_draft_in_step(e));

    RF_REQUIRE(rf_engine_reset(e));
    RF_REQUIRE(rf_engine_speculate(e, prompt, PROMPT, STEPS, collect, &again, &stats));
    RF_CHECK_UINT_EQ(again.n, first.n);
    for (uint32_t i = 0; i < first.n && i < again.n; i++) {
        RF_CHECK_INT_EQ(again.tokens[i], first.tokens[i]);
    }
}

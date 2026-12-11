/*
 * Model tier: checks a golden reference dump (tools/golden.sh) for internal consistency and
 * against the model structure in LEARNINGS.md. When rifosh computes its own intermediates,
 * comparisons against the same dump join these tests.
 *
 * Needs RIFOSH_GOLDEN_DIR; without it every test is skipped. Label: model.
 */

#include "golden.h"
#include "inkling_golden.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

RF_TEST(every_file_matches_its_index_entry_and_is_finite)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    for (size_t i = 0; i < g->count; i++) {
        const struct entry *e = &g->entries[i];
        struct rf_tensor t;
        if (!golden_load(g, e, &t)) {
            continue;
        }
        RF_CHECK_STR_EQ(t.name, e->name);
        RF_CHECK_STR_EQ(t.dtype == RF_DTYPE_F32 ? "f32" : "i32", e->dtype);
        char shape[128] = "";
        size_t used = 0;
        for (uint32_t d = 0; d < t.ndim; d++) {
            used += (size_t)snprintf(shape + used, sizeof shape - used, "%s%llu", d == 0 ? "" : ",",
                                     (unsigned long long)t.ne[d]);
        }
        RF_CHECK_STR_EQ(shape, e->shape);
        if (t.dtype == RF_DTYPE_F32) {
            const float *x = t.data;
            for (size_t k = 0; k < t.count; k++) {
                if (!isfinite(x[k])) {
                    rf_test_fail(__FILE__, __LINE__, "%s: element %zu is %g", e->file, k,
                                 (double)x[k]);
                    break;
                }
            }
        }
        rf_tensor_free(&t);
    }
}

RF_TEST(layer_visits_run_in_loop_order)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    int expected[VISITS];
    expected_visit_slots(expected);

    for (int step = 0; step < g->steps; step++) {
        int visits = 0;
        for (size_t i = 0; i < g->count; i++) {
            const struct entry *e = &g->entries[i];
            int slot = slot_of(e->name, "l_out");
            if (e->step != step || slot < 0) {
                continue;
            }
            if (visits < VISITS && slot != expected[visits]) {
                rf_test_fail(__FILE__, __LINE__, "step %d visit %d is slot %d, expected %d", step,
                             visits, slot, expected[visits]);
            }
            visits++;
        }
        RF_CHECK_INT_EQ(visits, VISITS);
    }
}

RF_TEST(residual_stream_has_model_width_and_one_column_per_token)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    for (size_t i = 0; i < g->count; i++) {
        const struct entry *e = &g->entries[i];
        if (slot_of(e->name, "l_out") < 0) {
            continue;
        }
        char expected[64];
        snprintf(expected, sizeof expected, "%d,%zu", HIDDEN, g->input_tokens[e->step]);
        if (g->input_tokens[e->step] == 1) {
            snprintf(expected, sizeof expected, "%d", HIDDEN); /* trailing 1 is dropped */
        }
        RF_CHECK_STR_EQ(e->shape, expected);
    }
}

RF_TEST(router_picks_distinct_experts_with_weights_summing_to_one)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    size_t checked = 0;
    for (size_t i = 0; i < g->count; i++) {
        const struct entry *e = &g->entries[i];
        struct rf_tensor t;
        if (slot_of(e->name, "ffn_moe_topk") >= 0) {
            RF_REQUIRE(golden_load(g, e, &t));
            RF_CHECK_UINT_EQ(t.ne[0], EXPERTS_USED);
            const int32_t *ids = t.data;
            for (size_t tok = 0; tok < t.count / EXPERTS_USED; tok++) {
                uint64_t seen[EXPERTS / 64] = {0};
                for (size_t k = 0; k < EXPERTS_USED; k++) {
                    int32_t id = ids[tok * EXPERTS_USED + k];
                    RF_REQUIRE(id >= 0 && id < EXPERTS);
                    const uint64_t bit = (uint64_t)1 << ((uint32_t)id % 64);
                    RF_CHECK((seen[(uint32_t)id / 64] & bit) == 0);
                    seen[(uint32_t)id / 64] |= bit;
                }
            }
            rf_tensor_free(&t);
            checked++;
        } else if (slot_of(e->name, "ffn_moe_weights_norm") >= 0) {
            /* LEARNINGS.md 2.4 step 8: weights / (sum + 1e-20), before the scale of 8. */
            RF_REQUIRE(golden_load(g, e, &t));
            const float *w = t.data;
            for (size_t tok = 0; tok < t.count / EXPERTS_USED; tok++) {
                double sum = 0.0;
                for (size_t k = 0; k < EXPERTS_USED; k++) {
                    sum += (double)w[tok * EXPERTS_USED + k];
                }
                RF_CHECK_NEAR(sum, 1.0, 1e-5, 0.0);
            }
            rf_tensor_free(&t);
        }
    }
    RF_CHECK_UINT_EQ(checked, (size_t)VISITS * (size_t)g->steps);
}

RF_TEST(logits_argmax_is_the_recorded_next_token)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    int found = 0;
    for (size_t i = 0; i < g->count; i++) {
        const struct entry *e = &g->entries[i];
        if (strcmp(e->name, "result_output") != 0) {
            continue;
        }
        struct rf_tensor t;
        RF_REQUIRE(golden_load(g, e, &t));
        RF_CHECK_UINT_EQ(t.ne[0], (uint64_t)g->n_vocab);
        const float *logits = (const float *)t.data + (t.count - (size_t)g->n_vocab);
        size_t best = 0;
        for (size_t k = 1; k < (size_t)g->n_vocab; k++) {
            best = logits[k] > logits[best] ? k : best;
        }
        RF_CHECK_INT_EQ(best, g->next_token[e->step]);
        /* Soft-cap 30 * tanh(x / 30) (LEARNINGS.md 2.5). */
        for (size_t k = 0; k < (size_t)g->n_vocab; k++) {
            if (fabsf(logits[k]) > 30.0f) {
                rf_test_fail(__FILE__, __LINE__, "logit %zu is %g, outside the soft cap", k,
                             (double)logits[k]);
                break;
            }
        }
        rf_tensor_free(&t);
        found++;
    }
    RF_CHECK_INT_EQ(found, g->steps);
}

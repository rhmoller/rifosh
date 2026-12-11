/*
 * Model tier: reads the stock model file with rf_gguf and checks it against what rifosh
 * assumes (LEARNINGS.md, notes/2026-12-03-down-projection.md) and against bytes taken from it
 * independently by gguf-py (the real rows in the tests/data/<type>_blocks.bin fixtures).
 *
 * Needs RIFOSH_MODEL; without it every test is skipped. Label: model.
 */

#include "golden.h"
#include "inkling_golden.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_quant.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_uint(const struct rf_gguf *m, const char *key, uint64_t expected)
{
    uint64_t v = 0;
    if (!rf_gguf_get_uint(m, key, &v)) {
        rf_test_fail(__FILE__, __LINE__, "%s is missing or not an integer", key);
    } else if (v != expected) {
        rf_test_fail(__FILE__, __LINE__, "%s is %llu, expected %llu", key, (unsigned long long)v,
                     (unsigned long long)expected);
    }
}

static void check_float(const struct rf_gguf *m, const char *key, double expected)
{
    double v = 0.0;
    if (!rf_gguf_get_float(m, key, &v)) {
        rf_test_fail(__FILE__, __LINE__, "%s is missing or not a float", key);
    } else {
        RF_CHECK_NEAR(v, expected, 0.0, 1e-7);
    }
}

RF_TEST(hyperparameters_are_the_ones_rifosh_assumes)
{
    const struct rf_gguf *m = require_model();
    RF_REQUIRE(m != nullptr);
    RF_CHECK_UINT_EQ(m->version, 3);
    RF_CHECK_UINT_EQ(m->alignment, 32);
    RF_CHECK_UINT_EQ(m->tensor_count, 704);
    struct rf_gguf_string arch;
    RF_REQUIRE(rf_gguf_get_string(m, "general.architecture", &arch));
    RF_CHECK(rf_gguf_string_eq(arch, "inkling2_loop"));

    check_uint(m, "inkling2_loop.block_count", PHYSICAL_LAYERS);
    check_uint(m, "inkling2_loop.embedding_length", HIDDEN);
    check_uint(m, "inkling2_loop.expert_count", EXPERTS);
    check_uint(m, "inkling2_loop.expert_used_count", EXPERTS_USED);
    check_uint(m, "inkling2_loop.expert_feed_forward_length", EXPERT_FF);
    check_uint(m, "inkling2_loop.loop.start", CORE_FIRST);
    check_uint(m, "inkling2_loop.loop.end", CORE_END);
    check_uint(m, "inkling2_loop.loop.count", PASSES);
    check_float(m, "inkling2_loop.expert_weights_scale", 8.0);
    check_float(m, "inkling2_loop.activation.situ_beta", 4.0);
    check_float(m, "inkling2_loop.activation.situ_linear_beta", 25.0);
    check_float(m, "inkling2_loop.final_logit_softcapping", 30.0);

    /* loop.varying is false: every pass through the core reuses the same weights. */
    const struct rf_gguf_kv *varying = rf_gguf_find_kv(m, "inkling2_loop.loop.varying");
    RF_CHECK(varying != nullptr && varying->type == RF_GGUF_BOOL && varying->value.u == 0);
}

/* Q8_0 on the prelude and on every third layer from 8, Q5_0 on the rest (Q4_K_M's choice). */
static enum rf_qtype down_type(int layer)
{
    return layer < 6 || layer % 3 == 2 ? RF_Q8_0 : RF_Q5_0;
}

static void check_expert_tensor(const struct rf_gguf *m, int layer, const char *what,
                                enum rf_qtype type, uint64_t k, uint64_t rows)
{
    char name[64];
    snprintf(name, sizeof name, "blk.%d.%s.weight", layer, what);
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(m, name);
    if (t == nullptr) {
        rf_test_fail(__FILE__, __LINE__, "%s is missing", name);
        return;
    }
    if (t->type != type || t->ndim != 3 || t->ne[0] != k || t->ne[1] != rows ||
        t->ne[2] != EXPERTS) {
        rf_test_fail(__FILE__, __LINE__,
                     "%s is %s [%llu, %llu, %llu], expected %s [%llu, %llu, %d]", name,
                     rf_qtype_name(t->type), (unsigned long long)t->ne[0],
                     (unsigned long long)t->ne[1], (unsigned long long)t->ne[2],
                     rf_qtype_name(type), (unsigned long long)k, (unsigned long long)rows, EXPERTS);
    }
}

RF_TEST(expert_tensors_have_the_expected_types_and_shapes)
{
    const struct rf_gguf *m = require_model();
    RF_REQUIRE(m != nullptr);
    for (int layer = 0; layer < PHYSICAL_LAYERS; layer++) {
        check_expert_tensor(m, layer, "ffn_gate_up_exps", RF_Q4_K, HIDDEN, (uint64_t)2 * EXPERT_FF);
        check_expert_tensor(m, layer, "ffn_down_exps", down_type(layer), EXPERT_FF, HIDDEN);
    }
}

/*
 * The real rows in the quant fixtures, read by gguf-py, are at the reader's offsets:
 * (layer, expert, row) as in tools/fixtures/make_quant_fixtures.py.
 */
RF_TEST(fixture_rows_are_where_the_reader_puts_them)
{
    const struct rf_gguf *m = require_model();
    RF_REQUIRE(m != nullptr);
    const struct {
        const char *fixture;
        const char *tensor;
        int layer, expert, row;
    } rows[] = {
        {"q4_k", "ffn_gate_up_exps", 0, 0, 0},      {"q4_k", "ffn_gate_up_exps", 0, 127, 2303},
        {"q4_k", "ffn_gate_up_exps", 23, 64, 1151}, {"q8_0", "ffn_down_exps", 0, 0, 0},
        {"q8_0", "ffn_down_exps", 0, 127, 2303},    {"q5_0", "ffn_down_exps", 6, 0, 0},
        {"q5_0", "ffn_down_exps", 22, 127, 2303},
    };
    size_t fixture_offset = 0;
    const char *previous = "";
    for (size_t i = 0; i < sizeof rows / sizeof rows[0]; i++) {
        if (strcmp(rows[i].fixture, previous) != 0) {
            fixture_offset = 0; /* the real rows come first in each fixture */
            previous = rows[i].fixture;
        }
        char path[512];
        snprintf(path, sizeof path, "%s/%s_blocks.bin", RIFOSH_TEST_DATA_DIR, rows[i].fixture);
        uint8_t *fixture = nullptr;
        size_t fixture_size = 0;
        RF_REQUIRE(rf_read_file(path, &fixture, &fixture_size));

        char name[64];
        snprintf(name, sizeof name, "blk.%d.%s.weight", rows[i].layer, rows[i].tensor);
        const struct rf_gguf_tensor *t = rf_gguf_find_tensor(m, name);
        if (t == nullptr) {
            rf_test_fail(__FILE__, __LINE__, "%s is missing", name);
            free(fixture);
            continue;
        }
        const size_t row_bytes = rf_qtype_row_bytes(t->type, t->ne[0]);
        const size_t row = (size_t)rows[i].expert * t->ne[1] + (size_t)rows[i].row;
        if (fixture_offset + row_bytes > fixture_size || (row + 1) * row_bytes > t->size) {
            rf_test_fail(__FILE__, __LINE__, "row %zu of %s is out of range", i, name);
        } else if (memcmp(t->data + row * row_bytes, fixture + fixture_offset, row_bytes) != 0) {
            rf_test_fail(__FILE__, __LINE__, "%s expert %d row %d differs from %s", name,
                         rows[i].expert, rows[i].row, path);
        }
        fixture_offset += row_bytes;
        free(fixture);
    }
}

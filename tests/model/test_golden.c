/*
 * Model tier: checks a golden reference dump (tools/golden.sh) for internal consistency and
 * against the model structure in LEARNINGS.md. When rifosh computes its own intermediates,
 * comparisons against the same dump join these tests.
 *
 * Needs RIFOSH_GOLDEN_DIR; without it every test is skipped. Label: model.
 */

#include "rf_file.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = 2304,
    PHYSICAL_LAYERS = 24,
    CORE_FIRST = 6,
    CORE_END = 18, /* one past the last core layer */
    PASSES = 3,
    VISITS = 48,
    EXPERTS = 128,
    EXPERTS_USED = 8,
    MAX_STEPS = 64,
    MAX_ENTRIES = 65536,
};

struct entry {
    int step;
    int order;
    const char *name;
    const char *dtype;
    const char *shape;
    const char *file;
};

struct golden {
    const char *dir;
    char *index_text;
    char *meta_text;
    struct entry *entries;
    size_t count;
    int steps;
    long long n_vocab;
    size_t input_tokens[MAX_STEPS];
    long long next_token[MAX_STEPS];
};

static struct golden golden;

/* Parses a whole decimal integer; false on junk or overflow. */
static bool parse_ll(const char *text, long long *out)
{
    char *end = nullptr;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0) {
        return false;
    }
    *out = value;
    return true;
}

/* Splits a line in place at tabs; returns the number of fields. */
static size_t split_tabs(char *line, const char **fields, size_t max_fields)
{
    size_t n = 0;
    while (n < max_fields) {
        fields[n++] = line;
        char *tab = strchr(line, '\t');
        if (tab == nullptr) {
            break;
        }
        *tab = '\0';
        line = tab + 1;
    }
    return n;
}

/* Returns the next line of text, terminated in place, or null at the end. */
static char *next_line(char **cursor)
{
    char *line = *cursor;
    if (line == nullptr || *line == '\0') {
        return nullptr;
    }
    char *newline = strchr(line, '\n');
    if (newline != nullptr) {
        *newline = '\0';
        *cursor = newline + 1;
    } else {
        *cursor = line + strlen(line);
    }
    return line;
}

static char *read_text(const char *dir, const char *name)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    uint8_t *data = nullptr;
    size_t size = 0;
    if (!rf_read_file(path, &data, &size)) {
        return nullptr;
    }
    char *text = realloc(data, size + 1);
    if (text == nullptr) {
        free(data);
        return nullptr;
    }
    text[size] = '\0';
    return text;
}

/* Records one meta.tsv line; lines this test does not need are accepted and ignored. */
static bool parse_meta_line(char *line)
{
    const char *f[3];
    size_t n = split_tabs(line, f, 3);
    if (n == 2 && strcmp(f[0], "n_vocab") == 0) {
        return parse_ll(f[1], &golden.n_vocab);
    }
    bool is_input = strcmp(f[0], "input") == 0;
    if (n != 3 || (!is_input && strcmp(f[0], "next") != 0)) {
        return true;
    }
    long long step = 0;
    if (!parse_ll(f[1], &step) || step < 0 || step >= MAX_STEPS) {
        return false;
    }
    if (is_input) {
        size_t tokens = 1;
        for (const char *c = f[2]; *c != '\0'; c++) {
            tokens += *c == ',';
        }
        golden.input_tokens[step] = tokens;
        return true;
    }
    if (!parse_ll(f[2], &golden.next_token[step])) {
        return false;
    }
    golden.steps = (int)step + 1 > golden.steps ? (int)step + 1 : golden.steps;
    return true;
}

static bool parse_meta(void)
{
    char *cursor = golden.meta_text;
    char *line = nullptr;
    while ((line = next_line(&cursor)) != nullptr) {
        if (!parse_meta_line(line)) {
            return false;
        }
    }
    return golden.n_vocab > 0 && golden.steps > 0;
}

static bool parse_index(void)
{
    golden.entries = calloc(MAX_ENTRIES, sizeof *golden.entries);
    if (golden.entries == nullptr) {
        return false;
    }
    char *cursor = golden.index_text;
    if (next_line(&cursor) == nullptr) { /* header */
        return false;
    }
    char *line = nullptr;
    while ((line = next_line(&cursor)) != nullptr && golden.count < MAX_ENTRIES) {
        const char *f[7];
        long long step = 0;
        long long order = 0;
        if (split_tabs(line, f, 7) != 7 || !parse_ll(f[0], &step) || !parse_ll(f[1], &order) ||
            step < 0 || step >= MAX_STEPS) {
            return false;
        }
        golden.entries[golden.count++] = (struct entry){
            .step = (int)step,
            .order = (int)order,
            .name = f[2],
            .dtype = f[4],
            .shape = f[5],
            .file = f[6],
        };
    }
    return golden.count > 0;
}

/* Loads the dump once per process; skips the test when there is none. */
static const struct golden *require_golden(void)
{
    if (golden.dir != nullptr) {
        return &golden;
    }
    const char *dir = getenv("RIFOSH_GOLDEN_DIR");
    if (dir == nullptr || *dir == '\0') {
        RF_SKIP("RIFOSH_GOLDEN_DIR is not set (make a dump with tools/golden.sh)");
    }
    golden.index_text = read_text(dir, "index.tsv");
    golden.meta_text = read_text(dir, "meta.tsv");
    if (golden.index_text == nullptr || golden.meta_text == nullptr || !parse_meta() ||
        !parse_index()) {
        rf_test_fail(__FILE__, __LINE__, "%s is not a readable golden dump", dir);
        return nullptr;
    }
    golden.dir = dir;
    return &golden;
}

static bool load_entry(const struct entry *e, struct rf_tensor *t)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", golden.dir, e->file);
    char error[512];
    if (!rf_tensor_load(path, t, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return false;
    }
    return true;
}

/* Strips a "-<slot>" suffix: returns the slot, or -1 when there is none. */
static int slot_of(const char *name, const char *base)
{
    size_t len = strlen(base);
    if (strncmp(name, base, len) != 0 || name[len] != '-') {
        return -1;
    }
    char *end = nullptr;
    long slot = strtol(name + len + 1, &end, 10);
    return *end == '\0' && slot >= 0 && slot < VISITS ? (int)slot : -1;
}

/* Cache slot of each layer visit, in execution order (LEARNINGS.md 2.2). */
static void expected_visit_slots(int slots[VISITS])
{
    int v = 0;
    for (int layer = 0; layer < CORE_FIRST; layer++) {
        slots[v++] = layer;
    }
    for (int pass = 0; pass < PASSES; pass++) {
        for (int layer = CORE_FIRST; layer < CORE_END; layer++) {
            slots[v++] = pass == 0 ? layer
                                   : PHYSICAL_LAYERS + (pass - 1) * (CORE_END - CORE_FIRST) +
                                         (layer - CORE_FIRST);
        }
    }
    for (int layer = CORE_END; layer < PHYSICAL_LAYERS; layer++) {
        slots[v++] = layer;
    }
}

RF_TEST(every_file_matches_its_index_entry_and_is_finite)
{
    const struct golden *g = require_golden();
    RF_REQUIRE(g != nullptr);
    for (size_t i = 0; i < g->count; i++) {
        const struct entry *e = &g->entries[i];
        struct rf_tensor t;
        if (!load_entry(e, &t)) {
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
            RF_REQUIRE(load_entry(e, &t));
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
            RF_REQUIRE(load_entry(e, &t));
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
        RF_REQUIRE(load_entry(e, &t));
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

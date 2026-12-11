#include "golden.h"

#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_tensor_file.h"
#include "rf_test.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* Comma-separated token ids into out, at most `most` (more is refused, not cut short). */
static bool parse_ids(const char *c, int32_t *out, size_t most, size_t *count)
{
    size_t n = 0;
    for (;;) {
        char *end = nullptr;
        const long id = strtol(c, &end, 10);
        if (end == c || id < 0 || id > INT32_MAX || n == most) {
            return false;
        }
        out[n++] = (int32_t)id;
        if (*end != ',') {
            break;
        }
        c = end + 1;
    }
    *count = n;
    return true;
}

/* A step's "drafts" (is_ids) or "draft_p" line: a block's drafts and their probabilities. */
static bool parse_drafts(long long step, const char *c, bool is_ids)
{
    golden.steps = (int)step + 1 > golden.steps ? (int)step + 1 : golden.steps;
    if (is_ids) {
        return parse_ids(c, golden.drafts[step], MAX_DRAFTS, &golden.n_drafts[step]);
    }
    for (size_t i = 0; i < MAX_DRAFTS; i++) {
        char *end = nullptr;
        golden.draft_p[step][i] = strtof(c, &end);
        if (end == c) {
            return false;
        }
        if (*end != ',') {
            return true;
        }
        c = end + 1;
    }
    return false;
}

/* Records one meta.tsv line; lines this test does not need are accepted and ignored. */
static bool parse_meta_line(char *line)
{
    const char *f[3];
    size_t n = split_tabs(line, f, 3);
    if (n == 2 && strcmp(f[0], "n_vocab") == 0) {
        return parse_ll(f[1], &golden.n_vocab);
    }
    const bool is_input = strcmp(f[0], "input") == 0;
    const bool is_drafts = strcmp(f[0], "drafts") == 0;
    const bool is_draft_p = strcmp(f[0], "draft_p") == 0;
    if (n != 3 || (!is_input && !is_drafts && !is_draft_p && strcmp(f[0], "next") != 0)) {
        return true;
    }
    long long step = 0;
    if (!parse_ll(f[1], &step) || step < 0 || step >= MAX_STEPS) {
        return false;
    }
    if (is_input) {
        return parse_ids(f[2], golden.tokens[step], MAX_STEP_TOKENS, &golden.input_tokens[step]);
    }
    if (is_drafts || is_draft_p) {
        return parse_drafts(step, f[2], is_drafts);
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
        const char *f[8]; /* the 8th column, srcs, is newer: dumps without it still load */
        long long step = 0;
        long long order = 0;
        const size_t n = split_tabs(line, f, 8);
        if ((n != 7 && n != 8) || !parse_ll(f[0], &step) || !parse_ll(f[1], &order) || step < 0 ||
            step >= MAX_STEPS) {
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

const struct golden *require_golden(void)
{
    return require_golden_from("RIFOSH_GOLDEN_DIR", "make a dump with tools/golden.sh");
}

const struct golden *require_golden_from(const char *variable, const char *what)
{
    if (golden.dir != nullptr) {
        return &golden;
    }
    const char *dir = getenv(variable);
    if (dir == nullptr || *dir == '\0') {
        static char reason[256];
        (void)snprintf(reason, sizeof reason, "%s is not set (%s)", variable, what);
        RF_SKIP(reason);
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

const struct rf_gguf *require_model(void)
{
    return require_model_from("RIFOSH_MODEL", "the stock Inkling-2-Mini-Q4_K_M.gguf");
}

const struct rf_gguf *require_model_from(const char *variable, const char *what)
{
    static struct rf_gguf model;
    static bool loaded = false;
    if (loaded) {
        return &model;
    }
    const char *path = getenv(variable);
    if (path == nullptr || *path == '\0') {
        static char reason[256];
        (void)snprintf(reason, sizeof reason, "%s is not set (%s)", variable, what);
        RF_SKIP(reason);
    }
    char error[1024];
    if (!rf_gguf_open(path, &model, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return nullptr;
    }
    loaded = true;
    return &model; /* mapped until the process exits */
}

const struct entry *golden_find_nth(const struct golden *g, int step, const char *name, int nth)
{
    for (size_t i = 0; i < g->count; i++) {
        if (g->entries[i].step == step && strcmp(g->entries[i].name, name) == 0 && nth-- == 0) {
            return &g->entries[i];
        }
    }
    return nullptr;
}

const struct entry *golden_find(const struct golden *g, int step, const char *name)
{
    for (size_t i = 0; i < g->count; i++) {
        if (g->entries[i].step == step && strcmp(g->entries[i].name, name) == 0) {
            return &g->entries[i];
        }
    }
    return nullptr;
}

bool golden_load(const struct golden *g, const struct entry *e, struct rf_tensor *t)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", g->dir, e->file);
    char error[512];
    if (!rf_tensor_load(path, t, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        return false;
    }
    return true;
}

int slot_of(const char *name, const char *base)
{
    size_t len = strlen(base);
    if (strncmp(name, base, len) != 0 || name[len] != '-') {
        return -1;
    }
    char *end = nullptr;
    long slot = strtol(name + len + 1, &end, 10);
    return *end == '\0' && slot >= 0 && slot < VISITS ? (int)slot : -1;
}

void expected_visit_slots(int slots[VISITS])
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

int layer_of_slot(int slot)
{
    if (slot < PHYSICAL_LAYERS) {
        return slot;
    }
    return CORE_FIRST + (slot - PHYSICAL_LAYERS) % (CORE_END - CORE_FIRST);
}

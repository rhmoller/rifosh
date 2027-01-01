#include "golden.h"

#include "rf_file.h"
#include "rf_gguf.h"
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
    MAX_CACHED_GOLDENS = 4
};

struct cached_golden {
    char variable[64];
    struct golden g;
};

static struct cached_golden golden_cache[MAX_CACHED_GOLDENS];
static size_t golden_cache_count = 0;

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
static bool parse_drafts(struct golden *g, long long step, const char *c, bool is_ids)
{
    g->steps = (int)step + 1 > g->steps ? (int)step + 1 : g->steps;
    if (is_ids) {
        return parse_ids(c, g->drafts[step], MAX_DRAFTS, &g->n_drafts[step]);
    }
    for (size_t i = 0; i < MAX_DRAFTS; i++) {
        char *end = nullptr;
        g->draft_p[step][i] = strtof(c, &end);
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
static bool parse_meta_line(struct golden *g, char *line)
{
    const char *f[3];
    size_t n = split_tabs(line, f, 3);
    if (n == 2 && strcmp(f[0], "n_vocab") == 0) {
        return parse_ll(f[1], &g->n_vocab);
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
        return parse_ids(f[2], g->tokens[step], MAX_STEP_TOKENS, &g->input_tokens[step]);
    }
    if (is_drafts || is_draft_p) {
        return parse_drafts(g, step, f[2], is_drafts);
    }
    if (!parse_ll(f[2], &g->next_token[step])) {
        return false;
    }
    g->steps = (int)step + 1 > g->steps ? (int)step + 1 : g->steps;
    return true;
}

static bool parse_meta(struct golden *g)
{
    char *cursor = g->meta_text;
    char *line = nullptr;
    while ((line = next_line(&cursor)) != nullptr) {
        if (!parse_meta_line(g, line)) {
            return false;
        }
    }
    return g->n_vocab > 0 && g->steps > 0;
}

static bool parse_index(struct golden *g)
{
    g->entries = calloc(MAX_ENTRIES, sizeof *g->entries);
    if (g->entries == nullptr) {
        return false;
    }
    char *cursor = g->index_text;
    if (next_line(&cursor) == nullptr) { /* header */
        return false;
    }
    char *line = nullptr;
    while ((line = next_line(&cursor)) != nullptr && g->count < MAX_ENTRIES) {
        const char *f[8]; /* the 8th column, srcs, is newer: dumps without it still load */
        long long step = 0;
        long long order = 0;
        const size_t n = split_tabs(line, f, 8);
        if ((n != 7 && n != 8) || !parse_ll(f[0], &step) || !parse_ll(f[1], &order) || step < 0 ||
            step >= MAX_STEPS) {
            return false;
        }
        g->entries[g->count++] = (struct entry){
            .step = (int)step,
            .order = (int)order,
            .name = f[2],
            .dtype = f[4],
            .shape = f[5],
            .file = f[6],
        };
    }
    return g->count > 0;
}

const struct golden *require_golden(void)
{
    return require_golden_from("RIFOSH_GOLDEN_DIR", "make a dump with tools/golden.sh");
}

const struct golden *require_golden_from(const char *variable, const char *what)
{
    for (size_t i = 0; i < golden_cache_count; i++) {
        if (strcmp(golden_cache[i].variable, variable) == 0) {
            return &golden_cache[i].g;
        }
    }
    const char *dir = getenv(variable);
    if (dir == nullptr || *dir == '\0') {
        static char reason[256];
        (void)snprintf(reason, sizeof reason, "%s is not set (%s)", variable, what);
        RF_SKIP(reason);
    }
    if (golden_cache_count == MAX_CACHED_GOLDENS) {
        rf_test_fail(__FILE__, __LINE__, "too many golden dumps loaded (max %d)",
                     MAX_CACHED_GOLDENS);
        return nullptr;
    }
    struct cached_golden *slot = &golden_cache[golden_cache_count];
    *slot = (struct cached_golden){0};
    struct golden *g = &slot->g;
    g->index_text = read_text(dir, "index.tsv");
    g->meta_text = read_text(dir, "meta.tsv");
    if (g->index_text == nullptr || g->meta_text == nullptr || !parse_meta(g) || !parse_index(g)) {
        free(g->index_text);
        free(g->meta_text);
        free(g->entries);
        *g = (struct golden){0};
        rf_test_fail(__FILE__, __LINE__, "%s is not a readable golden dump", dir);
        return nullptr;
    }
    g->dir = dir;
    (void)snprintf(slot->variable, sizeof slot->variable, "%s", variable);
    golden_cache_count++;
    return g;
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

/* KL(p || q) of the softmaxes of logits p and q (n each), in doubles. */
double kl_divergence(const float *p, const float *q, size_t n)
{
    double max_p = (double)p[0];
    double max_q = (double)q[0];
    for (size_t i = 1; i < n; i++) {
        max_p = (double)p[i] > max_p ? (double)p[i] : max_p;
        max_q = (double)q[i] > max_q ? (double)q[i] : max_q;
    }
    double sum_p = exp((double)p[0] - max_p); /* each sum has a term of 1, the max's */
    double sum_q = exp((double)q[0] - max_q);
    for (size_t i = 1; i < n; i++) {
        sum_p += exp((double)p[i] - max_p);
        sum_q += exp((double)q[i] - max_q);
    }
    const double log_p = max_p + log(sum_p);
    const double log_q = max_q + log(sum_q);
    double kl = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double lp = (double)p[i] - log_p;
        kl += exp(lp) * (lp - ((double)q[i] - log_q));
    }
    return kl;
}

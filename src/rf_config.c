#include "rf_config.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

[[gnu::format(printf, 3, 4)]] static bool fail(char *error, size_t error_size, const char *format,
                                               ...)
{
    if (error != nullptr && error_size > 0) {
        va_list args;
        va_start(args, format);
        (void)vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return false;
}

static bool is_space(char c)
{
    return c == ' ' || c == '\t';
}

static bool is_lower_or_digit(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

static bool name_char(char c)
{
    return is_lower_or_digit(c) || (c >= 'A' && c <= 'Z') || c == '.' || c == '_' || c == '-';
}

static bool key_char(char c)
{
    return is_lower_or_digit(c) || c == '-';
}

/* [from, to) with the spaces and tabs at either end left out. */
static void trim(const char *s, size_t *from, size_t *to)
{
    while (*from < *to && is_space(s[*from])) {
        (*from)++;
    }
    while (*to > *from && is_space(s[*to - 1])) {
        (*to)--;
    }
}

static bool all(const char *s, size_t from, size_t to, bool (*ok)(char))
{
    for (size_t i = from; i < to; i++) {
        if (!ok(s[i])) {
            return false;
        }
    }
    return to > from;
}

/* What one line holds: nothing, a section, or a setting; spans into the text. */
enum line_kind {
    LINE_NONE,
    LINE_SECTION,
    LINE_SETTING
};

struct line {
    enum line_kind kind;
    size_t a, a_end; /* the section's name, or the setting's key */
    size_t b, b_end; /* the setting's value */
};

/* The line text[from, to) (its \n left out), checked. */
static bool read_line(const char *text, size_t from, size_t to, uint32_t number, struct line *l,
                      char *error, size_t error_size)
{
    if (to > from && text[to - 1] == '\r') {
        to--;
    }
    trim(text, &from, &to);
    *l = (struct line){.kind = LINE_NONE};
    if (from == to || text[from] == '#') {
        return true;
    }
    if (text[from] == '[') {
        size_t a = from + 1;
        size_t a_end = to - 1;
        if (text[to - 1] != ']' || to - from < 2) {
            return fail(error, error_size, "line %u: a section is [NAME]", number);
        }
        trim(text, &a, &a_end);
        if (!all(text, a, a_end, name_char)) {
            return fail(error, error_size,
                        "line %u: a name is letters, digits and . _ - (and not empty)", number);
        }
        *l = (struct line){.kind = LINE_SECTION, .a = a, .a_end = a_end};
        return true;
    }
    size_t a = from;
    size_t a_end = from + strcspn(text + from, "=\n");
    if (a_end >= to) {
        return fail(error, error_size, "line %u: a setting is KEY = VALUE", number);
    }
    size_t b = a_end + 1;
    size_t b_end = to;
    trim(text, &a, &a_end);
    trim(text, &b, &b_end);
    if (!all(text, a, a_end, key_char)) {
        return fail(error, error_size,
                    "line %u: a key is lowercase letters, digits and - (and not empty)", number);
    }
    if (b == b_end) {
        return fail(error, error_size, "line %u: %.*s has no value", number, (int)(a_end - a),
                    text + a);
    }
    *l = (struct line){.kind = LINE_SETTING, .a = a, .a_end = a_end, .b = b, .b_end = b_end};
    return true;
}

struct counts {
    size_t models, settings;
};

/*
 * The lines' sections and settings, counted into n; with room (what a first walk counted, as
 * c->models and c->settings hold), stored too. c->text is size bytes and a NUL.
 */
static bool walk(struct rf_config *c, size_t size, const struct counts *room, struct counts *n,
                 char *error, size_t error_size)
{
    const char *text = c->text;
    *n = (struct counts){0};
    uint32_t number = 1;
    for (size_t from = 0; from <= size; number++) {
        const size_t to = from + strcspn(text + from, "\n");
        struct line l;
        if (!read_line(text, from, to, number, &l, error, error_size)) {
            return false;
        }
        if (l.kind == LINE_SETTING && n->models == 0) {
            return fail(error, error_size, "line %u: a setting before any [NAME]", number);
        }
        if (room != nullptr && l.kind == LINE_SECTION && n->models < room->models) {
            c->text[l.a_end] = '\0';
            c->models[n->models] = (struct rf_config_model){
                .name = text + l.a, .line = number, .settings = c->settings + n->settings};
        } else if (room != nullptr && l.kind == LINE_SETTING && n->settings < room->settings) {
            c->text[l.a_end] = '\0';
            c->text[l.b_end] = '\0';
            c->settings[n->settings] =
                (struct rf_config_setting){.key = text + l.a, .value = text + l.b, .line = number};
            c->models[n->models - 1].n_settings++;
        }
        n->models += l.kind == LINE_SECTION ? 1 : 0;
        n->settings += l.kind == LINE_SETTING ? 1 : 0;
        from = to + 1;
    }
    return true;
}

/* No name twice, and no key twice in a section. */
static bool no_twice(const struct rf_config *c, char *error, size_t error_size)
{
    for (size_t i = 0; i < c->n_models; i++) {
        const struct rf_config_model *m = &c->models[i];
        for (size_t j = 0; j < i; j++) {
            if (strcmp(c->models[j].name, m->name) == 0) {
                return fail(error, error_size, "line %u: [%s] again (line %u)", m->line, m->name,
                            c->models[j].line);
            }
        }
        for (size_t k = 0; k < m->n_settings; k++) {
            for (size_t j = 0; j < k; j++) {
                if (strcmp(m->settings[j].key, m->settings[k].key) == 0) {
                    return fail(error, error_size, "line %u: %s again (line %u)",
                                m->settings[k].line, m->settings[k].key, m->settings[j].line);
                }
            }
        }
    }
    return true;
}

bool rf_config_parse(const char *text, size_t n, struct rf_config *out, char *error,
                     size_t error_size)
{
    *out = (struct rf_config){0};
    if (n > 0 && memchr(text, '\0', n) != nullptr) {
        return fail(error, error_size, "a NUL byte: not text");
    }
    struct rf_config c = {.text = calloc(n + 1, 1)};
    if (c.text == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    if (n > 0) {
        memcpy(c.text, text, n);
    }
    struct counts counts;
    if (!walk(&c, n, nullptr, &counts, error, error_size)) {
        rf_config_free(&c);
        return false;
    }
    c.models = calloc(counts.models > 0 ? counts.models : 1, sizeof *c.models);
    c.settings = calloc(counts.settings > 0 ? counts.settings : 1, sizeof *c.settings);
    if (c.models == nullptr || c.settings == nullptr) {
        rf_config_free(&c);
        return fail(error, error_size, "out of memory");
    }
    c.n_models = counts.models;
    struct counts stored;
    if (!walk(&c, n, &counts, &stored, error, error_size) || !no_twice(&c, error, error_size)) {
        rf_config_free(&c);
        return false;
    }
    *out = c;
    return true;
}

const struct rf_config_model *rf_config_find(const struct rf_config *c, const char *name)
{
    for (size_t i = 0; i < c->n_models; i++) {
        if (strcmp(c->models[i].name, name) == 0) {
            return &c->models[i];
        }
    }
    return nullptr;
}

void rf_config_free(struct rf_config *c)
{
    free(c->models);
    free(c->settings);
    free(c->text);
    *c = (struct rf_config){0};
}

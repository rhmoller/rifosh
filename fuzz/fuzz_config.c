/*
 * rf_config on arbitrary bytes: parsing never reads out of bounds, and what it accepts is what
 * rf_config.h says a models file is: names and keys of their characters, values without blanks
 * at either end or a line end in them, no name twice and no key twice in a model, each found
 * by its name. What it refuses it says why, by line.
 */

#include "fuzz_target.h"
#include "rf_config.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

/* A setting of m, or null. */
static const char *setting(const struct rf_config_model *m, const char *key)
{
    for (size_t i = 0; i < m->n_settings; i++) {
        if (strcmp(m->settings[i].key, key) == 0) {
            return m->settings[i].value;
        }
    }
    return nullptr;
}

static bool made_of(const char *s, const char *chars)
{
    return s[0] != '\0' && strspn(s, chars) == strlen(s);
}

static bool blank(char c)
{
    return c == ' ' || c == '\t';
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    static const char name_chars[] = "abcdefghijklmnopqrstuvwxyz0123456789"
                                     "ABCDEFGHIJKLMNOPQRSTUVWXYZ._-";
    struct rf_config c;
    char error[128] = "";
    if (!rf_config_parse((const char *)data, size, &c, error, sizeof error)) {
        FUZZ_ASSERT(c.models == nullptr && c.n_models == 0);
        FUZZ_ASSERT(strncmp(error, "line ", 5) == 0 || strcmp(error, "a NUL byte: not text") == 0);
        return 0;
    }
    for (size_t i = 0; i < c.n_models; i++) {
        const struct rf_config_model *m = &c.models[i];
        FUZZ_ASSERT(made_of(m->name, name_chars));
        FUZZ_ASSERT(rf_config_find(&c, m->name) == m);
        for (size_t k = 0; k < m->n_settings; k++) {
            const struct rf_config_setting *s = &m->settings[k];
            const size_t n = strlen(s->value);
            FUZZ_ASSERT(made_of(s->key, "abcdefghijklmnopqrstuvwxyz0123456789-"));
            FUZZ_ASSERT(n > 0 && !blank(s->value[0]) && !blank(s->value[n - 1]));
            FUZZ_ASSERT(strchr(s->value, '\n') == nullptr);
            FUZZ_ASSERT(setting(m, s->key) == s->value);
            FUZZ_ASSERT(s->line >= m->line);
        }
    }
    rf_config_free(&c);
    return 0;
}

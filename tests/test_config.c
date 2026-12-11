/*
 * rf_config, the models file: what it reads, what it refuses and why, and that models written
 * out as text with any spacing, comments and line ends read back as the same models. The
 * executable's malloc and calloc are wrapped (-Wl,--wrap) to fail when told.
 */
#include "rf_config.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static unsigned fail_at; /* the nth allocation from now gives null; 0: none */

/* Whether this allocation is the one to fail. */
static bool refuse(void)
{
    if (fail_at == 0) {
        return false;
    }
    fail_at--;
    return fail_at == 0;
}

void *real_malloc(size_t size) __asm__("__real_malloc");
void *real_calloc(size_t count, size_t size) __asm__("__real_calloc");
// NOLINTBEGIN(misc-use-internal-linkage): the linker has to find them
void *wrapped_malloc(size_t size) __asm__("__wrap_malloc");
void *wrapped_malloc(size_t size)
{
    return refuse() ? nullptr : real_malloc(size);
}

void *wrapped_calloc(size_t count, size_t size) __asm__("__wrap_calloc");
void *wrapped_calloc(size_t count, size_t size)
{
    return refuse() ? nullptr : real_calloc(count, size);
}
// NOLINTEND(misc-use-internal-linkage)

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

static bool parse(const char *text, struct rf_config *c, char *error, size_t error_size)
{
    return rf_config_parse(text, strlen(text), c, error, error_size);
}

RF_TEST(a_models_file_is_read)
{
    static const char text[] = "# rifosh's models\r\n"
                               "\n"
                               "[qwen4]\r\n"
                               "model = ~/models/Qwen4.gguf\n"
                               "  draft=  dflash.gguf  \n"
                               "\t# a comment in a section\n"
                               "context = 65536\n"
                               "[inkling-2.mini_q4]\n"
                               "model = /m/i.gguf\n"
                               "[empty]";
    struct rf_config c;
    char error[128] = "";
    RF_REQUIRE(parse(text, &c, error, sizeof error));
    RF_CHECK_UINT_EQ(c.n_models, 3);
    const struct rf_config_model *q = rf_config_find(&c, "qwen4");
    RF_REQUIRE(q != nullptr);
    RF_CHECK_UINT_EQ(q->line, 3);
    RF_CHECK_UINT_EQ(q->n_settings, 3);
    RF_CHECK_STR_EQ(q->settings[0].key, "model");
    RF_CHECK_STR_EQ(setting(q, "model"), "~/models/Qwen4.gguf");
    RF_CHECK_STR_EQ(setting(q, "draft"), "dflash.gguf");
    RF_CHECK_STR_EQ(setting(q, "context"), "65536");
    RF_CHECK_UINT_EQ(q->settings[2].line, 7);
    RF_CHECK(setting(q, "slots") == nullptr);
    const struct rf_config_model *i = rf_config_find(&c, "inkling-2.mini_q4");
    RF_REQUIRE(i != nullptr);
    RF_CHECK_STR_EQ(setting(i, "model"), "/m/i.gguf");
    RF_CHECK_UINT_EQ(rf_config_find(&c, "empty")->n_settings, 0);
    RF_CHECK(rf_config_find(&c, "Qwen4") == nullptr);
    RF_CHECK(rf_config_find(&c, "qwen") == nullptr);
    rf_config_free(&c);
    RF_CHECK(c.models == nullptr && c.n_models == 0);

    RF_REQUIRE(parse("", &c, error, sizeof error)); /* no models is a models file too */
    RF_CHECK_UINT_EQ(c.n_models, 0);
    rf_config_free(&c);
    RF_REQUIRE(parse("[a]\nkey = a = b # c", &c, error, sizeof error));
    RF_CHECK_STR_EQ(setting(&c.models[0], "key"), "a = b # c"); /* to the end of the line */
    rf_config_free(&c);
}

RF_TEST(what_is_not_a_models_file_is_refused_with_its_line)
{
    static const struct {
        const char *text;
        const char *error;
    } cases[] = {
        {"model = x\n[a]", "line 1: a setting before any [NAME]"},
        {"[a]\n[b]\n[a]", "line 3: [a] again (line 1)"},
        {"[a]\nk = 1\n\nk = 2", "line 4: k again (line 2)"},
        {"[a]\nk", "line 2: a setting is KEY = VALUE"},
        {"[a]\nk =  \n", "line 2: k has no value"},
        {"[a]\n= v", "line 2: a key is lowercase letters, digits and - (and not empty)"},
        {"[a]\nModel = v", "line 2: a key is lowercase letters, digits and - (and not empty)"},
        {"[a]\nmy key = v", "line 2: a key is lowercase letters, digits and - (and not empty)"},
        {"[]", "line 1: a name is letters, digits and . _ - (and not empty)"},
        {"[ ]", "line 1: a name is letters, digits and . _ - (and not empty)"},
        {"[a b]", "line 1: a name is letters, digits and . _ - (and not empty)"},
        {"[a", "line 1: a section is [NAME]"},
        {"[", "line 1: a section is [NAME]"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        struct rf_config c;
        char error[128] = "";
        RF_CHECK(!parse(cases[i].text, &c, error, sizeof error));
        RF_CHECK_STR_EQ(error, cases[i].error);
        RF_CHECK(c.models == nullptr && c.text == nullptr);
        rf_config_free(&c);
    }
    struct rf_config c;
    char error[128] = "";
    RF_CHECK(!rf_config_parse("[a]\0", 4, &c, error, sizeof error));
    RF_CHECK_STR_EQ(error, "a NUL byte: not text");
    RF_CHECK(!rf_config_parse("[a", 2, &c, nullptr, 0)); /* no message wanted */
}

RF_TEST(no_memory_is_said)
{
    for (unsigned nth = 1; nth <= 3; nth++) {
        struct rf_config c;
        char error[64] = "";
        fail_at = nth;
        RF_CHECK(!parse("[a]\nk = v", &c, error, sizeof error));
        fail_at = 0;
        RF_CHECK_STR_EQ(error, "out of memory");
        RF_CHECK(c.models == nullptr && c.text == nullptr);
    }
}

/* A random name or key: n characters of `chars`. */
static void word(struct rf_gen *gen, const char *chars, char *out, size_t max)
{
    const size_t n = 1 + rf_gen_length(gen, max - 2);
    for (size_t i = 0; i < n; i++) {
        out[i] = chars[rf_gen_below(gen, strlen(chars))];
    }
    out[n] = '\0';
}

/* Spaces and tabs, maybe none. */
static void blanks(struct rf_gen *gen, char *text, size_t *at)
{
    for (size_t n = rf_gen_length(gen, 3); n > 0; n--) {
        text[(*at)++] = rf_gen_chance(gen, 50) ? ' ' : '\t';
    }
}

static void put(char *text, size_t *at, const char *s)
{
    for (; *s != '\0'; s++) {
        text[(*at)++] = *s;
    }
}

/* A line's end, and now and then a line that says nothing. */
static void line_end(struct rf_gen *gen, char *text, size_t *at)
{
    put(text, at, rf_gen_chance(gen, 30) ? "\r\n" : "\n");
    if (rf_gen_chance(gen, 20)) {
        blanks(gen, text, at);
        put(text, at, rf_gen_chance(gen, 50) ? "# [x] = y\n" : "\n");
    }
}

enum {
    MODELS = 4,
    SETTINGS = 4
};

/* Models written out, with random spacing, comments and line ends, read back as they were. */
RF_PROPERTY(models_written_out_read_back, 300)
{
    static const char name_chars[] = "abzAZ09._-";
    static const char key_chars[] = "az09-";
    static const char value_chars[] = "a b=#[]~/.\t-";
    char names[MODELS][12];
    char keys[MODELS][SETTINGS][10];
    char values[MODELS][SETTINGS][16];
    size_t n_settings[MODELS];
    char text[4096] = "";
    size_t at = 0;
    const size_t models = rf_gen_length(gen, MODELS);
    for (size_t m = 0; m < models; m++) {
        /* distinct by their index in front: "0x", "1x" */
        word(gen, name_chars, names[m] + 1, sizeof names[m] - 1);
        names[m][0] = (char)('0' + m);
        blanks(gen, text, &at);
        put(text, &at, "[");
        blanks(gen, text, &at);
        put(text, &at, names[m]);
        blanks(gen, text, &at);
        put(text, &at, "]");
        blanks(gen, text, &at);
        line_end(gen, text, &at);
        n_settings[m] = rf_gen_length(gen, SETTINGS);
        for (size_t k = 0; k < n_settings[m]; k++) {
            word(gen, key_chars, keys[m][k] + 1, sizeof keys[m][k] - 1);
            keys[m][k][0] = (char)('0' + k);
            word(gen, value_chars, values[m][k], sizeof values[m][k]);
            values[m][k][0] = 'v'; /* no blank at either end */
            values[m][k][strlen(values[m][k]) - 1] = 'v';
            blanks(gen, text, &at);
            put(text, &at, keys[m][k]);
            blanks(gen, text, &at);
            put(text, &at, "=");
            blanks(gen, text, &at);
            put(text, &at, values[m][k]);
            blanks(gen, text, &at);
            line_end(gen, text, &at);
        }
    }
    struct rf_config c;
    char error[128] = "";
    RF_REQUIRE(rf_config_parse(text, at, &c, error, sizeof error));
    RF_CHECK_UINT_EQ(c.n_models, models);
    for (size_t m = 0; m < models && m < c.n_models; m++) {
        RF_CHECK_STR_EQ(c.models[m].name, names[m]);
        RF_CHECK(rf_config_find(&c, names[m]) == &c.models[m]);
        RF_CHECK_UINT_EQ(c.models[m].n_settings, n_settings[m]);
        for (size_t k = 0; k < n_settings[m] && k < c.models[m].n_settings; k++) {
            RF_CHECK_STR_EQ(c.models[m].settings[k].key, keys[m][k]);
            RF_CHECK_STR_EQ(c.models[m].settings[k].value, values[m][k]);
            RF_CHECK_STR_EQ(setting(&c.models[m], keys[m][k]), values[m][k]);
        }
    }
    rf_config_free(&c);
}

#ifndef RF_CONFIG_H
#define RF_CONFIG_H

/*
 * rifosh's models file: short names for the models, each with its settings, so that
 * `rifosh serve NAME` is enough. Text, a section a model:
 *
 *   # Qwen4 with the drafter that is fastest on code
 *   [qwen4]
 *   model = ~/models/Qwen4-35B-A3B-Q4_K_M.gguf
 *   draft = ~/models/Qwen4-35B-A3B-DFlash2-BF16.gguf
 *
 * A section is `[NAME]`, NAME of letters, digits and . _ -. A setting is `KEY = VALUE`, KEY
 * of lowercase letters, digits and -; VALUE runs to the end of the line, spaces around it
 * left out, and is not empty. Lines that are empty or start with # say nothing. Spaces and
 * tabs around a line are left out, and a line may end in \r\n. Every setting is in a section;
 * no name and no key in a section comes twice. What the keys mean is the caller's (main.c:
 * serve's flags without their dashes).
 */

#include <stddef.h>
#include <stdint.h>

struct rf_config_setting {
    const char *key;
    const char *value;
    uint32_t line; /* from 1, for messages */
};

struct rf_config_model {
    const char *name;
    uint32_t line;
    const struct rf_config_setting *settings; /* in the file's order */
    size_t n_settings;
};

struct rf_config {
    struct rf_config_model *models; /* in the file's order */
    size_t n_models;
    /* the text and the settings, which the pointers above point into */
    char *text;
    struct rf_config_setting *settings;
};

/*
 * Parses n bytes of text. On success *out holds it until rf_config_free. False on text that is
 * not a models file, with "line N: why" in error (if not null), or "out of memory"; *out is
 * then empty, and freeing it does nothing.
 */
[[nodiscard]] bool rf_config_parse(const char *text, size_t n, struct rf_config *out, char *error,
                                   size_t error_size);

/* The model named, or null. */
[[nodiscard]] const struct rf_config_model *rf_config_find(const struct rf_config *c,
                                                           const char *name);

void rf_config_free(struct rf_config *c);

#endif

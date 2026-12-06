#ifndef RF_JSON_H
#define RF_JSON_H

/*
 * JSON (RFC 8259) for the server: a strict parser into a tree that lives in one arena, and a
 * writer that spells values the way Python's json.dumps does with ensure_ascii=False, the
 * `tojson` of the chat templates (transformers' Jinja environment).
 *
 * Bounds: nesting depth RF_JSON_MAX_DEPTH, RF_JSON_MAX_MEMBERS members in one object or array.
 * Strings must be valid UTF-8, escapes included (a lone surrogate is an error, which Python
 * would accept). Neither the parser nor the writer recurses.
 */

#include "rf_buf.h"

#include <stddef.h>
#include <stdint.h>

enum {
    RF_JSON_MAX_DEPTH = 64,
    RF_JSON_MAX_MEMBERS = 4096
};

enum rf_json_type {
    RF_JSON_NULL,
    RF_JSON_FALSE,
    RF_JSON_TRUE,
    RF_JSON_NUMBER,
    RF_JSON_STRING,
    RF_JSON_ARRAY,
    RF_JSON_OBJECT
};

struct rf_json {
    enum rf_json_type type;
    uint32_t count; /* members of an array or object */
    /* a string's bytes (escapes decoded, NUL-terminated, may hold NUL) or a number's text */
    const char *text;
    size_t length;
    double number;
    bool integer; /* a number without fraction or exponent */
    /* as a member of an object: its key (escapes decoded, NUL-terminated) */
    const char *key;
    size_t key_length;
    struct rf_json *first; /* an array's or object's first member */
    struct rf_json *next;  /* the next member of the parent */
};

struct rf_json_block;

struct rf_json_doc {
    struct rf_json *root;
    struct rf_json_block *blocks;
    bool out_of_memory; /* the parse failed for lack of memory, not for what the text says */
};

/* Parses all of text (whitespace around the value allowed). On failure the doc is empty but
 * for out_of_memory, and error says where. */
[[nodiscard]] bool rf_json_parse(const char *text, size_t length, struct rf_json_doc *doc,
                                 char *error, size_t error_size);
void rf_json_free(struct rf_json_doc *doc);

/* An object's member named key; with duplicate keys the last, as Python keeps. Null if v is
 * null, not an object, or has no such member. */
const struct rf_json *rf_json_get(const struct rf_json *v, const char *key);

/* v if it is a string, else null. */
const struct rf_json *rf_json_string(const struct rf_json *v);

struct rf_json_style {
    bool sort_keys;
    bool compact; /* "," and ":", not Python's default ", " and ": " */
};

/* Appends s as a JSON string: `"` and `\` escaped, \n \r \t \b \f, other bytes below 0x20 as
 * \u00XX, everything else as is (s should be UTF-8). */
void rf_json_write_string(struct rf_buf *b, const char *s, size_t length);

/* Appends x as Python's repr (and str) of a float: "0.7", "1e-05", "100.0", "Infinity". */
void rf_json_write_double(struct rf_buf *b, double x);

/*
 * Appends v as json.dumps(json.loads(text_of_v), ensure_ascii=False, ...) would: an integer as
 * its digits (-0 as 0), any other number by Python's float repr, a duplicate key once, where it
 * first came, with its last value.
 */
void rf_json_write(struct rf_buf *b, const struct rf_json *v, struct rf_json_style style);

#endif

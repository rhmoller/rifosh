/*
 * rf_json: what parses, what does not, and the writer against Python's json.dumps (the
 * expected strings below are its output, ensure_ascii=False).
 */

#include "rf_buf.h"
#include "rf_json.h"
#include "rf_test.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* json.dumps(json.loads(in)) with the default separators, and with sort_keys and compact. */
static void check_dumps(const char *in, const char *want, const char *want_sorted_compact)
{
    struct rf_json_doc doc;
    char error[128] = "";
    if (!RF_CHECK(rf_json_parse(in, strlen(in), &doc, error, sizeof error))) {
        (void)fprintf(stderr, "  %s: %s\n", in, error);
        return;
    }
    struct rf_buf b = {0};
    rf_json_write(&b, doc.root, (struct rf_json_style){0});
    RF_CHECK(!b.failed);
    RF_CHECK_STR_EQ(rf_buf_str(&b), want);
    rf_buf_truncate(&b, 0);
    rf_json_write(&b, doc.root, (struct rf_json_style){.sort_keys = true, .compact = true});
    RF_CHECK_STR_EQ(rf_buf_str(&b), want_sorted_compact);
    rf_buf_free(&b);
    rf_json_free(&doc);
}

static void check_rejects(const char *in, size_t length)
{
    struct rf_json_doc doc;
    char error[128] = "";
    if (!RF_CHECK(!rf_json_parse(in, length, &doc, error, sizeof error))) {
        (void)fprintf(stderr, "  accepted: %.*s\n", (int)length, in);
        rf_json_free(&doc);
        return;
    }
    RF_CHECK(doc.root == nullptr && doc.blocks == nullptr);
    RF_CHECK(strncmp(error, "JSON: ", 6) == 0);
}

#define REJECTS(s) check_rejects((s), sizeof(s) - 1)

RF_TEST(integers_keep_their_digits)
{
    check_dumps("0", "0", "0");
    check_dumps("-0", "0", "0");
    check_dumps("100", "100", "100");
    check_dumps("12345678901234567890", "12345678901234567890", "12345678901234567890");
}

RF_TEST(floats_are_written_as_python_repr)
{
    check_dumps("1.5", "1.5", "1.5");
    check_dumps("-0.0", "-0.0", "-0.0");
    check_dumps("1e16", "1e+16", "1e+16");
    check_dumps("1e15", "1000000000000000.0", "1000000000000000.0");
    check_dumps("123456789012345678.0", "1.2345678901234568e+17", "1.2345678901234568e+17");
    check_dumps("0.0001", "0.0001", "0.0001");
    check_dumps("0.00001", "1e-05", "1e-05");
    check_dumps("1.5e-7", "1.5e-07", "1.5e-07");
    check_dumps("3.141592653589793", "3.141592653589793", "3.141592653589793");
    check_dumps("0.1", "0.1", "0.1");
    check_dumps("1E2", "100.0", "100.0");
    check_dumps("2.50", "2.5", "2.5");
    check_dumps("1e400", "Infinity", "Infinity");
    check_dumps("-1e-400", "-0.0", "-0.0");
}

RF_TEST(containers_and_separators)
{
    check_dumps("[]", "[]", "[]");
    check_dumps("{ }", "{}", "{}");
    check_dumps(" [1, [2, [3]]] ", "[1, [2, [3]]]", "[1,[2,[3]]]");
    check_dumps("{\"b\":1,\"a\":{\"d\":[true,false,null],\"c\":\"x\"}}",
                "{\"b\": 1, \"a\": {\"d\": [true, false, null], \"c\": \"x\"}}",
                "{\"a\":{\"c\":\"x\",\"d\":[true,false,null]},\"b\":1}");
}

RF_TEST(a_duplicate_key_keeps_its_first_place_and_last_value)
{
    check_dumps("{\"a\":1,\"b\":2,\"a\":3}", "{\"a\": 3, \"b\": 2}", "{\"a\":3,\"b\":2}");
    struct rf_json_doc doc;
    RF_REQUIRE(rf_json_parse("{\"a\":1,\"a\":\"x\"}", 15, &doc, nullptr, 0));
    const struct rf_json *a = rf_json_string(rf_json_get(doc.root, "a"));
    RF_CHECK(a != nullptr && strcmp(a->text, "x") == 0);
    RF_CHECK(rf_json_get(doc.root, "b") == nullptr);
    RF_CHECK(rf_json_get(a, "a") == nullptr);
    rf_json_free(&doc);
}

RF_TEST(strings_decode_escapes_and_write_only_controls_escaped)
{
    check_dumps("\"\\u00e9\\ud83d\\ude00\\n\\t\\u0001\\u001f\\\"\\\\\\/\\u2028\\u007f\"",
                "\"\xC3\xA9\xF0\x9F\x98\x80\\n\\t\\u0001\\u001f\\\"\\\\/\xE2\x80\xA8\x7F\"",
                "\"\xC3\xA9\xF0\x9F\x98\x80\\n\\t\\u0001\\u001f\\\"\\\\/\xE2\x80\xA8\x7F\"");
    check_dumps("\"<tag>&'\"", "\"<tag>&'\"", "\"<tag>&'\"");
    check_dumps("\"\\b\\f\\r\"", "\"\\b\\f\\r\"", "\"\\b\\f\\r\"");
}

RF_TEST(a_string_may_hold_nul)
{
    struct rf_json_doc doc;
    RF_REQUIRE(rf_json_parse("\"a\\u0000b\"", 10, &doc, nullptr, 0));
    RF_CHECK_UINT_EQ(doc.root->length, 3);
    RF_CHECK_MEM_EQ(doc.root->text, "a\0b", 4);
    struct rf_buf b = {0};
    rf_json_write(&b, doc.root, (struct rf_json_style){0});
    RF_CHECK_STR_EQ(rf_buf_str(&b), "\"a\\u0000b\"");
    rf_buf_free(&b);
    rf_json_free(&doc);
}

RF_TEST(invalid_text_is_rejected)
{
    REJECTS("");
    REJECTS("   ");
    REJECTS("nul");
    REJECTS("True");
    REJECTS("01");
    REJECTS("1.");
    REJECTS(".5");
    REJECTS("1e");
    REJECTS("-");
    REJECTS("+1");
    REJECTS("[1,]");
    REJECTS("[1 2]");
    REJECTS("{\"a\":1,}");
    REJECTS("{\"a\" 1}");
    REJECTS("{a:1}");
    REJECTS("[");
    REJECTS("]");
    REJECTS("{\"a\":1}}");
    REJECTS("1 2");
    REJECTS("\"abc");
    REJECTS("\"a\nb\"");
    REJECTS("\"\\x\"");
    REJECTS("\"\\u12\"");
    REJECTS("\"\\ud800\"");
    REJECTS("\"\\ud800\\u0041\"");
    REJECTS("\"\\udc00\"");
    REJECTS("\"\xC3\"");             /* truncated */
    REJECTS("\"\xC0\xAF\"");         /* overlong '/' */
    REJECTS("\"\xED\xA0\x80\"");     /* a surrogate in UTF-8 */
    REJECTS("\"\xF4\x90\x80\x80\""); /* past U+10FFFF */
    REJECTS("\"\xFF\"");
    REJECTS("[1]\0");
}

RF_TEST(nesting_is_bounded)
{
    enum {
        TOO_DEEP = 2 * (RF_JSON_MAX_DEPTH + 1),
        DEEPEST = 2 * RF_JSON_MAX_DEPTH
    };
    char deep[TOO_DEEP + 1];
    for (int i = 0; i <= RF_JSON_MAX_DEPTH; i++) {
        deep[i] = '[';
        deep[TOO_DEEP - 1 - i] = ']';
    }
    check_rejects(deep, TOO_DEEP);
    /* one level less parses */
    struct rf_json_doc doc;
    RF_CHECK(rf_json_parse(deep + 1, DEEPEST, &doc, nullptr, 0));
    struct rf_buf b = {0};
    rf_json_write(&b, doc.root, (struct rf_json_style){0});
    RF_CHECK(!b.failed);
    RF_CHECK_MEM_EQ(rf_buf_str(&b), deep + 1, DEEPEST);
    rf_buf_free(&b);
    rf_json_free(&doc);
}

RF_TEST(members_are_bounded)
{
    struct rf_buf in = {0};
    rf_buf_append_char(&in, '[');
    for (int i = 0; i <= RF_JSON_MAX_MEMBERS; i++) {
        rf_buf_append_str(&in, i > 0 ? ",0" : "0");
    }
    rf_buf_append_char(&in, ']');
    check_rejects(in.data, in.length);
    rf_buf_truncate(&in, in.length - 3); /* one member fewer */
    rf_buf_append_char(&in, ']');
    struct rf_json_doc doc;
    RF_CHECK(rf_json_parse(in.data, in.length, &doc, nullptr, 0));
    RF_CHECK_UINT_EQ(doc.root->count, RF_JSON_MAX_MEMBERS);
    rf_json_free(&doc);
    rf_buf_free(&in);
}

RF_TEST(numbers_carry_value_and_kind)
{
    struct rf_json_doc doc;
    RF_REQUIRE(rf_json_parse("[42, -1.25e2]", 13, &doc, nullptr, 0));
    const struct rf_json *a = doc.root->first;
    const struct rf_json *b = a->next;
    RF_CHECK(a->type == RF_JSON_NUMBER && a->integer && a->number == 42.0);
    RF_CHECK(b->type == RF_JSON_NUMBER && !b->integer && b->number == -125.0);
    RF_CHECK(b->next == nullptr);
    rf_json_free(&doc);
}

RF_TEST(long_strings_span_arena_blocks)
{
    struct rf_buf in = {0};
    rf_buf_append_str(&in, "[\"");
    for (int i = 0; i < 100000; i++) {
        rf_buf_append_char(&in, (char)('a' + i % 26));
    }
    rf_buf_append_str(&in, "\",\"tail\"]");
    struct rf_json_doc doc;
    RF_REQUIRE(rf_json_parse(in.data, in.length, &doc, nullptr, 0));
    RF_CHECK_UINT_EQ(doc.root->first->length, 100000);
    RF_CHECK_STR_EQ(doc.root->first->next->text, "tail");
    rf_json_free(&doc);
    rf_buf_free(&in);
}

RF_TEST(buf_printf_and_truncate)
{
    struct rf_buf b = {0};
    RF_CHECK_STR_EQ(rf_buf_str(&b), "");
    rf_buf_printf(&b, "%d-%s", 7, "x");
    RF_CHECK_STR_EQ(rf_buf_str(&b), "7-x");
    rf_buf_truncate(&b, 1);
    RF_CHECK_STR_EQ(rf_buf_str(&b), "7");
    rf_buf_truncate(&b, 5); /* longer than it is: unchanged */
    RF_CHECK_UINT_EQ(b.length, 1);
    rf_buf_free(&b);
    RF_CHECK(b.data == nullptr && b.length == 0);
}

/* --- Properties ---------------------------------------------------------------------------- */

/* The code point at s (valid UTF-8, as rf_gen_utf8 makes), and its length in *len. */
static uint32_t decode_utf8(const unsigned char *s, size_t *len)
{
    const unsigned c = s[0];
    *len = 4;
    if (c < 0x80) {
        *len = 1;
    } else if (c < 0xE0) {
        *len = 2;
    } else if (c < 0xF0) {
        *len = 3;
    }
    uint32_t cp = *len == 1 ? c : c & (0x7FU >> *len);
    for (size_t k = 1; k < *len; k++) {
        cp = cp << 6 | (s[k] & 0x3FU);
    }
    return cp;
}

/* Appends s (valid UTF-8) as a JSON string, each character at random as itself (escaped where
 * it must be) or as \uXXXX, a surrogate pair past U+FFFF. */
static void write_string_mixed(struct rf_gen *gen, struct rf_buf *b, const char *s, size_t n)
{
    rf_buf_append_char(b, '"');
    for (size_t i = 0; i < n;) {
        size_t len = 0;
        const uint32_t cp = decode_utf8((const unsigned char *)s + i, &len);
        if (rf_gen_chance(gen, 30)) {
            if (cp >= 0x10000) {
                const uint32_t v = cp - 0x10000;
                rf_buf_printf(b, "\\u%04X\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
            } else {
                rf_buf_printf(b, "\\u%04x", cp);
            }
        } else {
            struct rf_buf one = {0};
            rf_json_write_string(&one, s + i, len);
            rf_buf_append(b, one.data + 1, one.length - 2); /* without its quotes */
            rf_buf_free(&one);
        }
        i += len;
    }
    rf_buf_append_char(b, '"');
}

RF_PROPERTY(strings_parse_back_to_their_bytes_however_escaped, 500)
{
    char s[48];
    const size_t n = rf_gen_utf8(gen, s, sizeof s);
    struct rf_buf text = {0};
    if (rf_gen_chance(gen, 50)) {
        rf_json_write_string(&text, s, n);
    } else {
        write_string_mixed(gen, &text, s, n);
    }
    struct rf_json_doc doc;
    char error[128] = "";
    RF_REQUIRE(rf_json_parse(text.data, text.length, &doc, error, sizeof error));
    RF_CHECK_INT_EQ(doc.root->type, RF_JSON_STRING);
    RF_CHECK_UINT_EQ(doc.root->length, n);
    if (doc.root->length == n) {
        RF_CHECK_MEM_EQ(doc.root->text, s, n);
    }
    rf_json_free(&doc);
    rf_buf_free(&text);
}

/* A double that is any bit pattern, or a short decimal, or a whole number. */
static double gen_double(struct rf_gen *gen)
{
    const uint64_t kind = rf_gen_below(gen, 3);
    if (kind == 0) {
        uint64_t bits = rf_gen_u64(gen);
        double x = 0;
        memcpy(&x, &bits, sizeof x);
        return x;
    }
    const double whole = (double)(int64_t)(rf_gen_u64(gen) >> rf_gen_below(gen, 64));
    const double sign = rf_gen_chance(gen, 50) ? -1.0 : 1.0;
    if (kind == 1) {
        return sign * whole / (double)(1U << rf_gen_below(gen, 20)) / 1000.0;
    }
    return sign * whole;
}

RF_PROPERTY(finite_doubles_parse_back_to_the_same_bits, 1000)
{
    const double x = gen_double(gen);
    if (!isfinite(x)) {
        return; /* written as Python does, Infinity and NaN, which are not JSON */
    }
    struct rf_buf text = {0};
    rf_json_write_double(&text, x);
    struct rf_json_doc doc;
    char error[128] = "";
    if (!RF_CHECK(rf_json_parse(text.data, text.length, &doc, error, sizeof error))) {
        (void)fprintf(stderr, "  %s: %s\n", rf_buf_str(&text), error);
    } else {
        RF_CHECK_INT_EQ(doc.root->type, RF_JSON_NUMBER);
        uint64_t got = 0;
        uint64_t want = 0;
        memcpy(&got, &doc.root->number, sizeof got);
        memcpy(&want, &x, sizeof want);
        if (!RF_CHECK_UINT_EQ(got, want)) {
            (void)fprintf(stderr, "  %.17g written as %s\n", x, rf_buf_str(&text));
        }
        rf_json_free(&doc);
    }
    rf_buf_free(&text);
}

static void gen_space(struct rf_gen *gen, struct rf_buf *b)
{
    while (rf_gen_chance(gen, 15)) {
        rf_buf_append_char(b, " \t\n\r"[rf_gen_below(gen, 4)]);
    }
}

/* Appends a scalar: a literal, a number in one of its forms, or a string. */
static void gen_scalar(struct rf_gen *gen, struct rf_buf *b)
{
    static const char *const literals[] = {"null", "true", "false"};
    static const char *const exponents[] = {"", "e7", "E-3", "e+21", "e-400"};
    const uint64_t kind = rf_gen_below(gen, 4);
    if (kind == 0) {
        rf_buf_append_str(b, literals[rf_gen_below(gen, 3)]);
    } else if (kind == 1) {
        rf_buf_printf(b, "%s%llu", rf_gen_chance(gen, 30) ? "-" : "",
                      (unsigned long long)(rf_gen_u64(gen) >> rf_gen_below(gen, 64)));
    } else if (kind == 2) {
        rf_buf_printf(b, "%s%u.%u%s", rf_gen_chance(gen, 30) ? "-" : "",
                      (unsigned)rf_gen_below(gen, 1000), (unsigned)rf_gen_below(gen, 100000),
                      exponents[rf_gen_below(gen, 5)]);
    } else {
        char s[24];
        const size_t n = rf_gen_utf8(gen, s, sizeof s);
        write_string_mixed(gen, b, s, n);
    }
}

/*
 * Appends a JSON value: scalars, and arrays and objects nested up to depth, with whitespace
 * around everything and keys from a few, so that some repeat. Without recursion: the open
 * containers are a stack.
 */
static void gen_json(struct rf_gen *gen, struct rf_buf *b, unsigned depth)
{
    enum {
        DEPTH_MAX = 8
    };
    struct open {
        bool object;
        size_t members; /* how many it gets */
        size_t written; /* how many it has so far */
    } stack[DEPTH_MAX];
    size_t open = 0;
    bool value = true; /* a value comes next, else the next member or a close */
    for (;;) {
        if (value) {
            gen_space(gen, b);
            if (open < depth && open < DEPTH_MAX && rf_gen_chance(gen, 30)) {
                stack[open] = (struct open){.object = rf_gen_chance(gen, 50),
                                            .members = rf_gen_length(gen, 5)};
                rf_buf_append_char(b, stack[open].object ? '{' : '[');
                open++;
            } else {
                gen_scalar(gen, b);
                gen_space(gen, b);
            }
            value = false;
        }
        if (open == 0) {
            return;
        }
        struct open *top = &stack[open - 1];
        if (top->written == top->members) {
            gen_space(gen, b);
            rf_buf_append_char(b, top->object ? '}' : ']');
            gen_space(gen, b);
            open--;
            continue;
        }
        if (top->written++ > 0) {
            rf_buf_append_char(b, ',');
        }
        if (top->object) {
            gen_space(gen, b);
            rf_buf_printf(b, "\"%c\"", "abcab"[rf_gen_below(gen, 5)]);
            gen_space(gen, b);
            rf_buf_append_char(b, ':');
        }
        value = true;
    }
}

/* What is written parses, and parsing and writing that again changes nothing. */
RF_PROPERTY(written_json_parses_and_writes_the_same, 500)
{
    struct rf_buf text = {0};
    gen_json(gen, &text, 1 + gen->size / 30);
    const struct rf_json_style style = {.sort_keys = rf_gen_chance(gen, 50),
                                        .compact = rf_gen_chance(gen, 50)};
    struct rf_json_doc doc;
    char error[128] = "";
    if (!RF_CHECK(rf_json_parse(text.data, text.length, &doc, error, sizeof error))) {
        (void)fprintf(stderr, "  %s: %s\n", rf_buf_str(&text), error);
        rf_buf_free(&text);
        return;
    }
    struct rf_buf once = {0};
    rf_json_write(&once, doc.root, style);
    rf_json_free(&doc);
    if (RF_CHECK(rf_json_parse(once.data, once.length, &doc, error, sizeof error))) {
        struct rf_buf twice = {0};
        rf_json_write(&twice, doc.root, style);
        RF_CHECK_STR_EQ(rf_buf_str(&twice), rf_buf_str(&once));
        rf_buf_free(&twice);
        rf_json_free(&doc);
    }
    rf_buf_free(&once);
    rf_buf_free(&text);
}

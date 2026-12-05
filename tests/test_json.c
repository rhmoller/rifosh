/*
 * rf_json: what parses, what does not, and the writer against Python's json.dumps (the
 * expected strings below are its output, ensure_ascii=False).
 */

#include "rf_buf.h"
#include "rf_json.h"
#include "rf_test.h"

#include <stddef.h>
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

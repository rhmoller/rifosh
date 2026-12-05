/*
 * rf_chat: the Inkling prompt against the model's own template (tests/data/chat_inkling.json,
 * rendered by jinja2: tools/fixtures/make_chat_fixtures.py), the output stream's blocks, and
 * stop strings.
 */

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_file.h"
#include "rf_json.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

RF_TEST(prompts_match_the_template)
{
    uint8_t *data = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(RIFOSH_TEST_DATA_DIR "/chat_inkling.json", &data, &size));
    struct rf_json_doc doc;
    char error[256] = "";
    if (!rf_json_parse((const char *)data, size, &doc, error, sizeof error)) {
        rf_test_fail(__FILE__, __LINE__, "%s", error);
        free(data);
        return;
    }
    unsigned cases = 0;
    unsigned errors = 0;
    for (const struct rf_json *c = doc.root->first; c != nullptr; c = c->next, cases++) {
        const struct rf_json *want = rf_json_string(rf_json_get(c, "prompt"));
        struct rf_buf got = {0};
        error[0] = '\0';
        const bool ok =
            rf_chat_render_inkling(rf_json_get(c, "request"), &got, error, sizeof error);
        if (want == nullptr) {
            errors++;
            if (!RF_CHECK(!ok)) {
                (void)fprintf(stderr, "  case %u rendered, the template refuses it: %s\n", cases,
                              rf_buf_str(&got));
            }
        } else if (!RF_CHECK(ok && got.length == want->length &&
                             memcmp(rf_buf_str(&got), want->text, want->length) == 0)) {
            (void)fprintf(stderr, "  case %u (%s)\n    got  %s\n    want %s\n", cases, error,
                          rf_buf_str(&got), want->text);
        }
        rf_buf_free(&got);
    }
    RF_CHECK(cases >= 30);
    RF_CHECK(errors >= 5);
    rf_json_free(&doc);
    free(data);
}

/* ------------------------------------------------ the output stream */

enum {
    HEADER = 1,
    THINK = 2,
    TEXT = 3,
    TOOL = 4,
    END = 5,
    EOS = 6,
    USER = 7,
    WORD = 100
};

static const struct rf_chat_specials specials = {.header = HEADER,
                                                 .thinking = THINK,
                                                 .text = TEXT,
                                                 .tool = TOOL,
                                                 .end = END,
                                                 .eos = EOS,
                                                 .others = {USER, -1, -1}};

static void special(struct rf_chat_stream *s, int32_t id)
{
    rf_chat_stream_token(s, id, "", 0);
}

static void word(struct rf_chat_stream *s, const char *text)
{
    rf_chat_stream_token(s, WORD, text, strlen(text));
}

RF_TEST(blocks_split_into_reasoning_content_and_calls)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &specials);
    special(&s, HEADER);
    special(&s, THINK);
    word(&s, "Need ");
    word(&s, "a tool.");
    special(&s, END);
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "Need a tool.");
    special(&s, HEADER);
    special(&s, TEXT);
    word(&s, "Checking.");
    special(&s, END);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "Checking.");
    special(&s, HEADER);
    word(&s, "get_weather");
    special(&s, TOOL);
    word(&s, "{\"name\":\"get_weather\",");
    word(&s, "\"args\":{\"city\":\"Oslo\", \"n\": 1.50}}");
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    special(&s, END);
    RF_REQUIRE(s.n_calls == 1);
    RF_CHECK_STR_EQ(s.calls[0].name, "get_weather");
    RF_CHECK_STR_EQ(s.calls[0].arguments, "{\"city\":\"Oslo\",\"n\":1.5}");
    RF_CHECK(!s.done);
    special(&s, EOS);
    RF_CHECK(s.done);
    word(&s, "after the end");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "Checking.");
    rf_chat_stream_free(&s);
}

RF_TEST(utf8_split_across_tokens_waits)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &specials);
    special(&s, HEADER);
    special(&s, TEXT);
    word(&s, "caf\xC3");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "caf");
    word(&s, "\xA9 \xF0\x9F");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "caf\xC3\xA9 ");
    word(&s, "\x99\x82");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "caf\xC3\xA9 \xF0\x9F\x99\x82");
    /* a block that ends mid-sequence, and a stray byte: U+FFFD */
    word(&s, "\xFF!\xE2\x82");
    special(&s, END);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content),
                    "caf\xC3\xA9 \xF0\x9F\x99\x82\xEF\xBF\xBD!\xEF\xBF\xBD\xEF\xBF\xBD");
    rf_chat_stream_free(&s);
}

RF_TEST(odd_output_still_reaches_the_client)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &specials);
    word(&s, "no header "); /* text outside any block is content */
    special(&s, HEADER);
    special(&s, TOOL);
    word(&s, "{not json");
    special(&s, END); /* a call that does not parse is shown as it came */
    special(&s, HEADER);
    special(&s, TEXT);
    word(&s, "cut short"); /* max_tokens */
    rf_chat_stream_finish(&s);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "no header {not jsoncut short");
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    rf_chat_stream_free(&s);

    rf_chat_stream_init(&s, &specials);
    special(&s, HEADER);
    special(&s, TEXT);
    word(&s, "hi");
    special(&s, USER); /* the model starts the user's turn: its own is over */
    RF_CHECK(s.done);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "hi");
    rf_chat_stream_free(&s);
}

/* ------------------------------------------------ stop strings */

static const char *feed_all(struct rf_stop *st, const char *const *pieces, size_t n,
                            struct rf_buf *out)
{
    for (size_t i = 0; i < n && !st->hit; i++) {
        rf_stop_feed(st, pieces[i], strlen(pieces[i]), out);
    }
    rf_stop_flush(st, out);
    return rf_buf_str(out);
}

RF_TEST(stop_strings_across_pieces)
{
    const char *words[] = {"</end>", "STOP"};
    struct rf_buf out = {0};
    struct rf_stop st = {.words = words, .n_words = 2};
    const char *a[] = {"hello </", "en", "d> more"};
    RF_CHECK_STR_EQ(feed_all(&st, a, 3, &out), "hello ");
    RF_CHECK(st.hit);
    rf_stop_free(&st);

    rf_buf_truncate(&out, 0);
    st = (struct rf_stop){.words = words, .n_words = 2};
    const char *b[] = {"a </e", "x STO", "P"};
    struct rf_buf partial = {0};
    rf_stop_feed(&st, b[0], strlen(b[0]), &partial);
    RF_CHECK_STR_EQ(rf_buf_str(&partial), "a "); /* "</e" might start a stop string */
    rf_stop_free(&st);
    rf_buf_free(&partial);

    st = (struct rf_stop){.words = words, .n_words = 2};
    RF_CHECK_STR_EQ(feed_all(&st, b, 3, &out), "a </ex ");
    rf_stop_free(&st);

    rf_buf_truncate(&out, 0);
    st = (struct rf_stop){.words = words, .n_words = 2};
    const char *c[] = {"ends with a partial </en"};
    RF_CHECK_STR_EQ(feed_all(&st, c, 1, &out), "ends with a partial </en");
    RF_CHECK(!st.hit);
    rf_stop_free(&st);
    rf_buf_free(&out);
}

RF_TEST(no_stop_strings_passes_everything)
{
    struct rf_buf out = {0};
    struct rf_stop st = {0};
    rf_stop_feed(&st, "abc", 3, &out);
    RF_CHECK_STR_EQ(rf_buf_str(&out), "abc");
    rf_stop_free(&st);
    rf_buf_free(&out);
}

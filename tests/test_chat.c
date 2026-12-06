/*
 * rf_chat: the Inkling and Qwen4 prompts against the models' own templates
 * (tests/data/chat_inkling.json and chat_qwen4.json, rendered by jinja2:
 * tools/fixtures/make_chat_fixtures.py and make_chat_fixtures_qwen4.py), the output streams'
 * blocks, and stop strings.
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

/*
 * This executable's malloc and realloc (-Wl,--wrap in tests/CMakeLists.txt): the one `fail_at`
 * calls from now returns null, if set; every other goes to the real one.
 */
static long fail_at = -1;
static long mallocs;

/* Under the names the linker's --wrap gives them: the real malloc, and the one every call to
 * malloc in this executable reaches. */
void *real_malloc(size_t size) __asm__("__real_malloc");
// NOLINTBEGIN(misc-use-internal-linkage): the linker has to find it
void *wrapped_malloc(size_t size) __asm__("__wrap_malloc");
void *wrapped_malloc(size_t size)
{
    if (fail_at >= 0 && mallocs++ == fail_at) {
        return nullptr;
    }
    return real_malloc(size);
}

void *real_realloc(void *p, size_t size) __asm__("__real_realloc");
void *wrapped_realloc(void *p, size_t size) __asm__("__wrap_realloc");
void *wrapped_realloc(void *p, size_t size)
{
    if (fail_at >= 0 && mallocs++ == fail_at) {
        return nullptr;
    }
    return real_realloc(p, size);
}
// NOLINTEND(misc-use-internal-linkage)

/* Every case of a fixture file through rf_chat_render; how many cases and refusals. */
static void match_fixtures(const char *path, enum rf_chat_format format, unsigned *n_cases,
                           unsigned *n_errors)
{
    uint8_t *data = nullptr;
    size_t size = 0;
    RF_REQUIRE(rf_read_file(path, &data, &size));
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
            rf_chat_render(format, rf_json_get(c, "request"), &got, error, sizeof error);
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
    *n_cases = cases;
    *n_errors = errors;
    rf_json_free(&doc);
    free(data);
}

RF_TEST(prompts_match_the_template)
{
    unsigned cases = 0;
    unsigned errors = 0;
    match_fixtures(RIFOSH_TEST_DATA_DIR "/chat_inkling.json", RF_CHAT_INKLING, &cases, &errors);
    RF_CHECK(cases >= 30);
    RF_CHECK(errors >= 5);
}

RF_TEST(qwen4_prompts_match_the_template)
{
    unsigned cases = 0;
    unsigned errors = 0;
    match_fixtures(RIFOSH_TEST_DATA_DIR "/chat_qwen4.json", RF_CHAT_QWEN4, &cases, &errors);
    RF_CHECK(cases >= 50);
    RF_CHECK(errors >= 10);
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
    rf_chat_stream_init(&s, &specials, nullptr);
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

/*
 * A stream fed up to a tool call's last token (`open`), then that token with its k-th
 * allocation failing, for every k it reaches: the call is there whole, or the failure is known
 * (the stream's, or a buffer's). Never a call with a part missing or changed, nor a call
 * silently gone. Whether some k lost the call to memory.
 */
static bool call_survives_each_malloc(const struct rf_chat_specials *sp, const struct rf_json *req,
                                      void (*open)(struct rf_chat_stream *), int32_t last,
                                      const char *name, const char *arguments)
{
    bool lost = false;
    for (long k = 0;; k++) {
        struct rf_chat_stream s;
        rf_chat_stream_init(&s, sp, req);
        open(&s);
        const size_t before = rf_buf_failures();
        mallocs = 0;
        fail_at = k;
        special(&s, last);
        fail_at = -1;
        const bool reached = mallocs > k;
        const bool failed = s.failed || rf_buf_failures() != before;
        if (s.n_calls == 1) {
            RF_CHECK(!s.failed);
            RF_CHECK(s.calls[0].name != nullptr && s.calls[0].arguments != nullptr);
            if (s.calls[0].name != nullptr && s.calls[0].arguments != nullptr) {
                RF_CHECK_STR_EQ(s.calls[0].name, name);
                RF_CHECK_STR_EQ(s.calls[0].arguments, arguments);
            }
        } else {
            RF_CHECK_UINT_EQ(s.n_calls, 0);
            RF_CHECK(reached && failed);
            lost = true;
        }
        rf_chat_stream_free(&s);
        if (!reached) {
            return lost;
        }
    }
}

static void open_weather_call(struct rf_chat_stream *s)
{
    special(s, HEADER);
    word(s, "get_weather");
    special(s, TOOL);
    word(s, "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\",\"n\":1.50}}");
}

RF_TEST(a_call_lost_to_memory_fails_the_stream)
{
    RF_CHECK(call_survives_each_malloc(&specials, nullptr, open_weather_call, END, "get_weather",
                                       "{\"city\":\"Oslo\",\"n\":1.5}"));
}

/* What a caller takes from the stream after a token, as the server does: into `all`. */
static void take(struct rf_chat_stream *s, char *all, size_t size)
{
    const size_t at = strlen(all);
    (void)snprintf(all + at, size - at, "%s|%s", rf_buf_str(&s->reasoning),
                   rf_buf_str(&s->content));
    rf_buf_truncate(&s->reasoning, 0);
    rf_buf_truncate(&s->content, 0);
}

/* A reply of every kind of block; what the caller took, token by token, into `all`. */
static void whole_reply(struct rf_chat_stream *s, char *all, size_t size)
{
    static const struct {
        int32_t id;
        const char *text;
    } tokens[] = {{HEADER, ""},
                  {THINK, ""},
                  {WORD, "Thinking it over, at some length, so that the buffer grows. "},
                  {WORD, "And then some more of it, to grow it again and again."},
                  {END, ""},
                  {HEADER, ""},
                  {TEXT, ""},
                  {WORD, "Na\xc3"},
                  {WORD, "\xafve, and long enough to need more room than the first piece."},
                  {END, ""},
                  {HEADER, ""},
                  {WORD, "get_weather"},
                  {TOOL, ""},
                  {WORD, "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"},
                  {END, ""},
                  {EOS, ""}};
    all[0] = '\0';
    for (size_t i = 0; i < sizeof tokens / sizeof tokens[0]; i++) {
        rf_chat_stream_token(s, tokens[i].id, tokens[i].text, strlen(tokens[i].text));
        take(s, all, size);
    }
    rf_chat_stream_finish(s);
    take(s, all, size);
}

/*
 * A whole reply with each allocation failing in turn: what the caller took is the reply, or
 * the failure is known (the stream's, or a buffer's: rf_buf_failures). No allocation can cut
 * text out of a reply unnoticed.
 */
RF_TEST(a_reply_cut_short_by_memory_is_known)
{
    static char want[2048];
    static char got[2048];
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &specials, nullptr);
    whole_reply(&s, want, sizeof want);
    const bool whole = s.n_calls == 1 && !s.failed && strstr(want, "\xc3\xafve") != nullptr;
    rf_chat_stream_free(&s);
    RF_REQUIRE(whole);
    long noticed = 0;
    for (long k = 0;; k++) {
        const size_t before = rf_buf_failures();
        rf_chat_stream_init(&s, &specials, nullptr);
        mallocs = 0;
        fail_at = k;
        whole_reply(&s, got, sizeof got);
        fail_at = -1;
        const bool reached = mallocs > k;
        if (s.failed || rf_buf_failures() != before) {
            noticed++;
        } else {
            RF_CHECK_STR_EQ(got, want);
            RF_CHECK_UINT_EQ(s.n_calls, 1);
        }
        rf_chat_stream_free(&s);
        if (!reached) {
            break;
        }
    }
    RF_CHECK(noticed > 3);
}

RF_TEST(utf8_split_across_tokens_waits)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &specials, nullptr);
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
    rf_chat_stream_init(&s, &specials, nullptr);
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

    rf_chat_stream_init(&s, &specials, nullptr);
    special(&s, HEADER);
    special(&s, TEXT);
    word(&s, "hi");
    special(&s, USER); /* the model starts the user's turn: its own is over */
    RF_CHECK(s.done);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "hi");
    rf_chat_stream_free(&s);
}

/* ------------------------------------------------ Qwen4's output stream */

enum {
    Q_THINK = 1,
    Q_THINK_END = 2,
    Q_CALL = 3,
    Q_CALL_END = 4,
    Q_IM_END = 5,
    Q_EOT = 6,
    Q_IM_START = 7
};

static const struct rf_chat_specials qwen4 = {.format = RF_CHAT_QWEN4,
                                              .think = Q_THINK,
                                              .think_end = Q_THINK_END,
                                              .call = Q_CALL,
                                              .call_end = Q_CALL_END,
                                              .turn_ends = {Q_IM_END, Q_EOT, Q_IM_START}};

/* A request for rf_chat_stream_init: its effort and tools. */
static void qwen4_request(struct rf_json_doc *doc, const char *json)
{
    RF_REQUIRE(rf_json_parse(json, strlen(json), doc, nullptr, 0));
}

static const char weather_request[] =
    "{\"messages\":[],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":"
    "\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{"
    "\"type\":\"string\"},\"days\":{\"type\":\"integer\"},\"note\":{\"type\":[\"string\","
    "\"null\"]}}}}}]}";

RF_TEST(qwen4_reasoning_content_and_calls)
{
    struct rf_json_doc req;
    qwen4_request(&req, weather_request);
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &qwen4, req.root); /* the prompt opened <think> */
    word(&s, "\nNeed ");
    word(&s, "a tool. \n");
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "Need a tool.");
    special(&s, Q_THINK_END);
    word(&s, "\n\nChecking");
    word(&s, ".\n");
    special(&s, Q_CALL);
    word(&s, "\n<function=get_weather>\n<parameter=city>\n");
    word(&s, "123\n</parameter>\n<parameter=days>\n3\n</parameter>\n");
    word(&s, "<parameter=note>\ntwo\nlines\n</parameter>\n</function>\n");
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    special(&s, Q_CALL_END);
    RF_REQUIRE(s.n_calls == 1);
    RF_CHECK_STR_EQ(s.calls[0].name, "get_weather");
    /* city a string by its schema although it parses as JSON; days by its JSON */
    RF_CHECK_STR_EQ(s.calls[0].arguments, "{\"city\":\"123\",\"days\":3,\"note\":\"two\\nlines\"}");
    word(&s, "\n");
    special(&s, Q_CALL);
    word(&s, "\n<function=unknown>\n<parameter=a>\n[1, {\"b\": true}]\n</parameter>\n");
    word(&s, "<parameter=b>\nnot json\n</parameter>\n</function>\n");
    special(&s, Q_CALL_END);
    RF_REQUIRE(s.n_calls == 2);
    RF_CHECK_STR_EQ(s.calls[1].arguments, "{\"a\":[1,{\"b\":true}],\"b\":\"not json\"}");
    RF_CHECK(!s.done);
    special(&s, Q_IM_END);
    RF_CHECK(s.done);
    word(&s, "after the end");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "Checking.");
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "Need a tool.");
    rf_chat_stream_free(&s);
    rf_json_free(&req);
}

RF_TEST(qwen4_spaces_inside_stay_and_effort_off_starts_in_content)
{
    struct rf_json_doc req;
    qwen4_request(&req, "{\"messages\":[],\"reasoning_effort\":\"none\"}");
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &qwen4, req.root);
    word(&s, "  a ");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "a");
    word(&s, " \n");
    word(&s, "b\u3000");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "a  \nb");
    special(&s, Q_EOT);
    RF_CHECK(s.done);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "a  \nb");
    RF_CHECK_UINT_EQ(s.reasoning.length, 0);
    rf_chat_stream_free(&s);
    rf_json_free(&req);
}

static void open_qwen4_call(struct rf_chat_stream *s)
{
    special(s, Q_THINK_END);
    special(s, Q_CALL);
    word(s, "\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n");
    word(s, "<parameter=days>\n3\n</parameter>\n</function>\n");
}

RF_TEST(qwen4_a_call_lost_to_memory_fails_the_stream)
{
    struct rf_json_doc req;
    qwen4_request(&req, weather_request);
    RF_CHECK(call_survives_each_malloc(&qwen4, req.root, open_qwen4_call, Q_CALL_END, "get_weather",
                                       "{\"city\":\"Oslo\",\"days\":3}"));
    rf_json_free(&req);
}

RF_TEST(qwen4_odd_calls_reach_the_client_as_text)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &qwen4, nullptr);
    special(&s, Q_THINK_END);
    special(&s, Q_CALL);
    word(&s, "{\"name\": \"json style\"}");
    special(&s, Q_CALL_END);
    special(&s, Q_CALL);
    word(&s, "\n<function=f>\n<parameter=x>\nno end"); /* max_tokens */
    rf_chat_stream_finish(&s);
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "<tool_call>{\"name\": \"json style\"}</tool_call>"
                                            "<tool_call>\n<function=f>\n<parameter=x>\nno end");
    rf_chat_stream_free(&s);

    rf_chat_stream_init(&s, &qwen4, nullptr);
    word(&s, "thinking, then the model starts a turn");
    special(&s, Q_IM_START);
    RF_CHECK(s.done);
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "thinking, then the model starts a turn");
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

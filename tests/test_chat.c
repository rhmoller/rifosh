/*
 * rf_chat: the Inkling, Qwen4 and NemoChonk prompts against the models' own templates
 * (tests/data/chat_inkling.json, chat_qwen4.json and chat_nemochonk.json, rendered by jinja2:
 * tools/fixtures/make_chat_fixtures*.py), the output streams' blocks, and stop strings.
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

/* The prompt's plain stretches are not empty, inside the text, and in order. */
static bool plain_in_order(const struct rf_chat_prompt *p)
{
    size_t n = 0;
    const struct rf_span *plain = rf_chat_prompt_plain(p, &n);
    size_t end = 0;
    for (size_t i = 0; i < n; i++) {
        if (plain[i].size == 0 || plain[i].start < end ||
            plain[i].start + plain[i].size > p->text.length) {
            return false;
        }
        end = plain[i].start + plain[i].size;
    }
    return true;
}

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
        struct rf_chat_prompt prompt = {0};
        const struct rf_buf *got = &prompt.text;
        error[0] = '\0';
        const bool ok =
            rf_chat_render(format, rf_json_get(c, "request"), &prompt, error, sizeof error);
        if (want == nullptr) {
            errors++;
            if (!RF_CHECK(!ok)) {
                (void)fprintf(stderr, "  case %u rendered, the template refuses it: %s\n", cases,
                              rf_buf_str(got));
            }
        } else if (!RF_CHECK(ok && got->length == want->length &&
                             memcmp(rf_buf_str(got), want->text, want->length) == 0)) {
            (void)fprintf(stderr, "  case %u (%s)\n    got  %s\n    want %s\n", cases, error,
                          rf_buf_str(got), want->text);
        }
        if (ok) {
            RF_CHECK(plain_in_order(&prompt));
        }
        rf_chat_prompt_free(&prompt);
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

RF_TEST(nemochonk_prompts_match_the_template)
{
    unsigned cases = 0;
    unsigned errors = 0;
    match_fixtures(RIFOSH_TEST_DATA_DIR "/chat_nemochonk.json", RF_CHAT_NEMOCHONK, &cases, &errors);
    RF_CHECK(cases >= 60);
    RF_CHECK(errors >= 15);
}

RF_TEST(muse_prompts_match_the_template)
{
    unsigned cases = 0;
    unsigned errors = 0;
    match_fixtures(RIFOSH_TEST_DATA_DIR "/chat_muse.json", RF_CHAT_MUSE, &cases, &errors);
    RF_CHECK(cases >= 12);
    RF_CHECK(errors >= 2);
}

/* ------------------------------------------------ the request's own text */

/* How often `word` is written in the prompt; with `template_only`, counting only where none of
 * its bytes is in a plain stretch. */
static size_t written(const struct rf_chat_prompt *p, const char *word, bool template_only)
{
    size_t n_plain = 0;
    const struct rf_span *plain = rf_chat_prompt_plain(p, &n_plain);
    const char *text = rf_buf_str(&p->text);
    const size_t len = strlen(word);
    size_t count = 0;
    for (const char *at = strstr(text, word); at != nullptr; at = strstr(at + 1, word)) {
        const size_t start = (size_t)(at - text);
        bool in_plain = false;
        for (size_t i = 0; i < n_plain; i++) {
            in_plain = in_plain ||
                       (plain[i].start < start + len && start < plain[i].start + plain[i].size);
        }
        count += !(template_only && in_plain);
    }
    return count;
}

/* `request` (JSON) with every @ replaced by `word`, rendered: the caller frees the prompt. */
static bool render_with(enum rf_chat_format format, const char *request, const char *word,
                        struct rf_chat_prompt *out)
{
    struct rf_buf json = {0};
    for (const char *c = request; *c != '\0'; c++) {
        if (*c == '@') {
            rf_buf_append_str(&json, word);
        } else {
            rf_buf_append_char(&json, *c);
        }
    }
    struct rf_json_doc doc;
    char error[256] = "";
    bool ok = rf_json_parse(rf_buf_str(&json), json.length, &doc, error, sizeof error);
    if (ok) {
        ok = rf_chat_render(format, doc.root, out, error, sizeof error);
        rf_json_free(&doc);
    }
    if (!ok) {
        rf_test_fail(__FILE__, __LINE__, "%s: %s", word, error);
    }
    rf_buf_free(&json);
    return ok;
}

/*
 * A request with `word` in every place that is the client's to write, against the same
 * request with a harmless word there: the template writes the control token `word` as often
 * in both, and every other time it is written, it is in a plain stretch. So a client cannot
 * write a control token, in any of those places.
 */
static void client_text_stays_text(enum rf_chat_format format, const char *request,
                                   const char *const *words, size_t n_words)
{
    for (size_t w = 0; w < n_words; w++) {
        struct rf_chat_prompt hostile = {0};
        struct rf_chat_prompt harmless = {0};
        if (render_with(format, request, words[w], &hostile) &&
            render_with(format, request, "x", &harmless)) {
            RF_CHECK(plain_in_order(&hostile) && plain_in_order(&harmless));
            const size_t templates = written(&harmless, words[w], false);
            /* none of the template's own is marked plain */
            RF_CHECK_UINT_EQ(written(&harmless, words[w], true), templates);
            /* and the client's are all of the rest: there are some */
            RF_CHECK_UINT_EQ(written(&hostile, words[w], true), templates);
            if (!RF_CHECK(written(&hostile, words[w], false) > templates)) {
                (void)fprintf(stderr, "  %s: %s\n", words[w], rf_buf_str(&hostile.text));
            }
        }
        rf_chat_prompt_free(&hostile);
        rf_chat_prompt_free(&harmless);
    }
}

/* Every place a client writes: a system prompt, tools (name, description, parameters), text as
 * a string and as parts, reasoning, a call's name and arguments (an object, and JSON in a
 * string), a tool's answer, and for Inkling the names in a message's header. */
static const char everywhere[] =
    "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"t@\",\"description\":\"d@\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"p@\":{\"type\":\"string\","
    "\"description\":\"q@\"}}}}}],"
    "\"messages\":["
    "{\"role\":\"system\",\"content\":\"s@\"},"
    "{\"role\":\"user\",\"content\":\"u@ and @\"},"
    "{\"role\":\"assistant\",\"reasoning_content\":\" r@ \",\"content\":\" a@ \","
    "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"t@\","
    "\"arguments\":{\"k@\":\"v@\",\"n\":[\"w@\"]}}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"o@\"},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"p@\"},"
    "{\"type\":\"text\",\"text\":\"@\"}]},"
    "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c2\","
    "\"type\":\"function\",\"function\":{\"name\":\"t@\","
    "\"arguments\":\"{\\\"j@\\\": \\\"z@\\\"}\"}}]},"
    "{\"role\":\"tool\",\"name\":\"h@\",\"content\":\"o@\"},"
    "{\"role\":\"user\",\"content\":\"@\"}]}";

RF_TEST(a_control_token_a_client_writes_is_in_a_plain_stretch)
{
    static const char *const words[] = {"<|end_message|>",
                                        "<|message_system|>",
                                        "<|message_model|>",
                                        "<|content_text|>",
                                        "<|content_thinking|>",
                                        "<|content_invoke_tool_json|>",
                                        "<|content_model_end_sampling|>"};
    client_text_stays_text(RF_CHAT_INKLING, everywhere, words, sizeof words / sizeof *words);
}

RF_TEST(qwen4_a_control_token_a_client_writes_is_in_a_plain_stretch)
{
    static const char *const words[] = {"<|im_end|>", "<|im_start|>", "<think>",
                                        "</think>",   "<tool_call>",  "</tool_call>"};
    client_text_stays_text(RF_CHAT_QWEN4, everywhere, words, sizeof words / sizeof *words);
}

RF_TEST(nemochonk_a_control_token_a_client_writes_is_in_a_plain_stretch)
{
    static const char *const words[] = {"<s>",
                                        "</s>",
                                        "[INST]",
                                        "[/INST]",
                                        "[THINK]",
                                        "[/THINK]",
                                        "[TOOL_CALLS]",
                                        "[ARGS]",
                                        "[TOOL_RESULTS]",
                                        "[/TOOL_RESULTS]",
                                        "[SYSTEM_PROMPT]",
                                        "[/SYSTEM_PROMPT]",
                                        "[AVAILABLE_TOOLS]",
                                        "[MODEL_SETTINGS]"};
    client_text_stays_text(RF_CHAT_NEMOCHONK, everywhere, words, sizeof words / sizeof *words);
}

/* The stretches themselves, for a small prompt of each format. */
static void check_plain(enum rf_chat_format format, const char *request, const char *want_text,
                        const struct rf_span *want, size_t n_want)
{
    struct rf_chat_prompt p = {0};
    if (render_with(format, request, "", &p)) {
        size_t n = 0;
        const struct rf_span *plain = rf_chat_prompt_plain(&p, &n);
        RF_CHECK_STR_EQ(rf_buf_str(&p.text), want_text);
        if (RF_CHECK_UINT_EQ(n, n_want) && want != nullptr) {
            for (size_t i = 0; i < n; i++) {
                RF_CHECK_UINT_EQ(plain[i].start, want[i].start);
                RF_CHECK_UINT_EQ(plain[i].size, want[i].size);
            }
        }
    }
    rf_chat_prompt_free(&p);
}

#define SPANS(...)                                                                                 \
    ((const struct rf_span[]){__VA_ARGS__}),                                                       \
        sizeof((const struct rf_span[]){__VA_ARGS__}) / sizeof(struct rf_span)

RF_TEST(plain_stretches_are_the_requests_text)
{
    /* the text of a message; the trimmed reasoning and content of an assistant's, each a
     * stretch of what stays; parts are written one after another, in one stretch */
    check_plain(RF_CHAT_QWEN4,
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
                "{\"role\":\"assistant\",\"reasoning_content\":\"  r \",\"content\":\" ab \"},"
                "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"c\"},\"d\"]}]}",
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                "<|im_start|>user\nhi<|im_end|>\n"
                "<|im_start|>assistant\n<think>r</think>ab<|im_end|>\n"
                "<|im_start|>user\ncd<|im_end|>\n"
                "<|im_start|>assistant\n<think>",
                SPANS({79, 2}, {121, 1}, {130, 2}, {160, 2}));
    /* an empty message leaves no stretch */
    check_plain(RF_CHAT_QWEN4, "{\"messages\":[{\"role\":\"user\",\"content\":\"\"}]}",
                "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>",
                nullptr, 0);
    /* Inkling: the text, and the name in an assistant's header before each of its blocks */
    check_plain(RF_CHAT_INKLING,
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},"
                "{\"role\":\"assistant\",\"name\":\"bo\",\"content\":\"yo\"}]}",
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                "<|message_user|><|content_text|>hi<|end_message|>"
                "<|message_model|>bo<|content_text|>yo<|end_message|>"
                "<|content_model_end_sampling|>",
                SPANS({107, 2}, {141, 2}, {159, 2}));
}

/* A prompt that comes out without memory for all of it, text or stretches, is refused: one
 * that is not refused is the whole prompt, with every stretch. */
static void a_prompt_short_of_memory_is_refused(enum rf_chat_format format)
{
    struct rf_buf json = {0};
    for (const char *c = everywhere; *c != '\0'; c++) {
        rf_buf_append_char(&json, *c == '@' ? 'x' : *c);
    }
    struct rf_json_doc doc;
    char error[256] = "";
    RF_REQUIRE(rf_json_parse(rf_buf_str(&json), json.length, &doc, error, sizeof error));
    struct rf_chat_prompt want = {0};
    RF_REQUIRE(rf_chat_render(format, doc.root, &want, error, sizeof error));
    long refused = 0;
    for (long k = 0;; k++) {
        struct rf_chat_prompt got = {0};
        mallocs = 0;
        fail_at = k;
        const bool ok = rf_chat_render(format, doc.root, &got, error, sizeof error);
        fail_at = -1;
        const bool reached = mallocs > k;
        if (!ok) {
            refused++;
        } else {
            RF_CHECK_STR_EQ(rf_buf_str(&got.text), rf_buf_str(&want.text));
            if (RF_CHECK_UINT_EQ(got.plain.length, want.plain.length)) {
                RF_CHECK_MEM_EQ(got.plain.data, want.plain.data, want.plain.length);
            }
        }
        rf_chat_prompt_free(&got);
        if (!reached) {
            break;
        }
    }
    RF_CHECK(refused > 3);
    rf_chat_prompt_free(&want);
    rf_json_free(&doc);
    rf_buf_free(&json);
}

RF_TEST(prompts_short_of_memory_are_refused)
{
    a_prompt_short_of_memory_is_refused(RF_CHAT_INKLING);
    a_prompt_short_of_memory_is_refused(RF_CHAT_QWEN4);
    a_prompt_short_of_memory_is_refused(RF_CHAT_NEMOCHONK);
}

RF_TEST(vision_image_url_rendering)
{
    static const char req_json[] =
        "{\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,Zm9v\"}},"
        "{\"type\":\"text\",\"text\":\"hi\"}]}]}";
    struct rf_json_doc doc;
    char error[256] = "";
    RF_REQUIRE(rf_json_parse(req_json, sizeof req_json - 1, &doc, error, sizeof error));

    const enum rf_chat_format fmts[3] = {RF_CHAT_NEMOCHONK, RF_CHAT_INKLING, RF_CHAT_QWEN4};
    for (size_t i = 0; i < 3; i++) {
        /* Default allow_images = false refuses image_url. */
        struct rf_chat_prompt denied = {0};
        RF_CHECK(!rf_chat_render(fmts[i], doc.root, &denied, error, sizeof error));
        rf_chat_prompt_free(&denied);

        /* allow_images = true places one image slot with the expected markers. */
        struct rf_chat_prompt p = {.allow_images = true};
        RF_REQUIRE(rf_chat_render(fmts[i], doc.root, &p, error, sizeof error));
        size_t n_imgs = 0;
        const struct rf_chat_image *imgs = rf_chat_prompt_images(&p, &n_imgs);
        RF_REQUIRE(RF_CHECK_UINT_EQ(n_imgs, 1));
        RF_CHECK_MEM_EQ(imgs[0].url, "data:image/png;base64,Zm9v", imgs[0].url_len);
        const char *text = rf_buf_str(&p.text);
        if (fmts[i] == RF_CHAT_NEMOCHONK) {
            RF_CHECK(strncmp(text + imgs[0].offset, "[IMG_END]hi", 11) == 0);
        } else if (fmts[i] == RF_CHAT_INKLING) {
            RF_CHECK(imgs[0].offset >= 17 &&
                     memcmp(text + imgs[0].offset - 17, "<|content_image|>", 17) == 0);
            RF_CHECK(strncmp(text + imgs[0].offset, "<|end_message|>", 15) == 0);
        } else {
            RF_CHECK(imgs[0].offset >= 16 &&
                     memcmp(text + imgs[0].offset - 16, "<|vision_start|>", 16) == 0);
            RF_CHECK(strncmp(text + imgs[0].offset, "<|vision_end|>hi", 16) == 0);
        }
        rf_chat_prompt_free(&p);
    }
    rf_json_free(&doc);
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

/* NemoChonk's control tokens, as rf_engine_nemochonk finds them (made up here) */
enum {
    N_THINK = 11,
    N_THINK_END = 12,
    N_CALL = 13,
    N_ARGS = 14,
    N_EOS = 15,
    N_INST = 16,
    N_RESULTS = 17
};

static const struct rf_chat_specials nemochonk = {.format = RF_CHAT_NEMOCHONK,
                                                  .think = N_THINK,
                                                  .think_end = N_THINK_END,
                                                  .call = N_CALL,
                                                  .call_end = -1,
                                                  .args = N_ARGS,
                                                  .turn_ends = {N_EOS, N_INST, N_RESULTS}};

RF_TEST(nemochonk_reasoning_content_and_calls)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &nemochonk, nullptr);
    special(&s, N_THINK);
    word(&s, "Need ");
    word(&s, "a tool.\n");
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "Need a tool.\n");
    special(&s, N_THINK_END);
    word(&s, "\n\nChecking");
    word(&s, ". ");
    special(&s, N_CALL);
    word(&s, "get_");
    word(&s, "weather");
    special(&s, N_ARGS);
    word(&s, "{\"city\": \"Oslo\", ");
    word(&s, "\"days\": 2.50}");
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    special(&s, N_CALL); /* the next call ends the last */
    RF_REQUIRE(s.n_calls == 1);
    RF_CHECK_STR_EQ(s.calls[0].name, "get_weather");
    RF_CHECK_STR_EQ(s.calls[0].arguments, "{\"city\":\"Oslo\",\"days\":2.5}");
    word(&s, "ping");
    special(&s, N_ARGS);
    word(&s, "{}");
    RF_CHECK(!s.done);
    special(&s, N_EOS);
    RF_CHECK(s.done);
    RF_REQUIRE(s.n_calls == 2);
    RF_CHECK_STR_EQ(s.calls[1].name, "ping");
    RF_CHECK_STR_EQ(s.calls[1].arguments, "{}");
    word(&s, "after the end");
    /* as the model wrote them: the template writes them back the same */
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "\n\nChecking. ");
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "Need a tool.\n");
    rf_chat_stream_free(&s);
}

static void open_nemochonk_call(struct rf_chat_stream *s)
{
    special(s, N_CALL);
    word(s, "get_weather");
    special(s, N_ARGS);
    word(s, "{\"city\":\"Oslo\",\"n\":1.50}");
}

RF_TEST(nemochonk_a_call_lost_to_memory_fails_the_stream)
{
    RF_CHECK(call_survives_each_malloc(&nemochonk, nullptr, open_nemochonk_call, N_EOS,
                                       "get_weather", "{\"city\":\"Oslo\",\"n\":1.5}"));
}

RF_TEST(nemochonk_odd_calls_reach_the_client_as_text)
{
    struct rf_chat_stream s;
    rf_chat_stream_init(&s, &nemochonk, nullptr);
    word(&s, "a");
    special(&s, N_CALL);
    word(&s, "f");
    special(&s, N_ARGS);
    word(&s, "[1, 2]"); /* not an object */
    special(&s, N_CALL);
    word(&s, "no args");
    special(&s, N_THINK); /* a name cut off by another block */
    word(&s, "r");
    special(&s, N_ARGS); /* [ARGS] outside a call is nothing */
    special(&s, N_CALL);
    word(&s, "g");
    special(&s, N_ARGS);
    word(&s, "{\"x\": "); /* max_tokens */
    rf_chat_stream_finish(&s);
    RF_CHECK_UINT_EQ(s.n_calls, 0);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "a[TOOL_CALLS]f[ARGS][1, 2][TOOL_CALLS]no args"
                                            "[TOOL_CALLS]g[ARGS]{\"x\": ");
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "r");
    rf_chat_stream_free(&s);

    /* a call whose arguments are whole when generation stops is a call */
    rf_chat_stream_init(&s, &nemochonk, nullptr);
    open_nemochonk_call(&s);
    rf_chat_stream_finish(&s);
    RF_CHECK_UINT_EQ(s.n_calls, 1);
    rf_chat_stream_free(&s);

    rf_chat_stream_init(&s, &nemochonk, nullptr);
    word(&s, "then the model starts a turn");
    special(&s, N_INST);
    RF_CHECK(s.done);
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "then the model starts a turn");
    rf_chat_stream_free(&s);
}

/* Reassembles streamed tool-call deltas (stream_calls = true) into name[] and args[] arrays. */
struct streamed_calls {
    struct rf_buf name[4];
    struct rf_buf args[4];
    uint32_t chunks[4];
    uint32_t count;
};

static void drain_streamed(struct rf_chat_stream *s, struct streamed_calls *out)
{
    if (!s->call_started && s->call_args.length == 0) {
        return;
    }
    const uint32_t i = s->call_index;
    if (i >= 4) {
        RF_CHECK(i < 4);
        return;
    }
    if (i >= out->count) {
        out->count = i + 1;
    }
    if (s->call_started) {
        rf_buf_append(&out->name[i], rf_buf_str(&s->call_name), s->call_name.length);
        s->call_started = false;
    }
    if (s->call_args.length > 0) {
        rf_buf_append(&out->args[i], rf_buf_str(&s->call_args), s->call_args.length);
        rf_buf_truncate(&s->call_args, 0);
        out->chunks[i]++;
    }
}

static void streamed_calls_free(struct streamed_calls *out)
{
    for (uint32_t i = 0; i < 4; i++) {
        rf_buf_free(&out->name[i]);
        rf_buf_free(&out->args[i]);
    }
}

RF_TEST(stream_calls_emit_arguments_incrementally_in_every_format)
{
    /* NemoChonk: opens on '{', streams each token, falls back on non-object */
    struct rf_chat_stream s;
    struct streamed_calls got = {0};
    rf_chat_stream_init(&s, &nemochonk, nullptr);
    s.stream_calls = true;
    special(&s, N_CALL);
    word(&s, "write_file");
    special(&s, N_ARGS);
    word(&s, "{\"path\":\"a.html\",");
    drain_streamed(&s, &got);
    RF_CHECK_UINT_EQ(got.count, 1);
    RF_CHECK_STR_EQ(rf_buf_str(&got.name[0]), "write_file");
    RF_CHECK(got.args[0].length > 0);
    word(&s, "\"content\":\"hi\"}");
    drain_streamed(&s, &got);
    RF_CHECK(got.chunks[0] >= 2);
    special(&s, N_CALL);
    drain_streamed(&s, &got);
    word(&s, "bad");
    special(&s, N_ARGS);
    word(&s, "[1,2]");
    drain_streamed(&s, &got);
    special(&s, N_CALL);
    drain_streamed(&s, &got);
    word(&s, "ping");
    special(&s, N_ARGS);
    word(&s, "{}");
    drain_streamed(&s, &got);
    special(&s, N_EOS);
    drain_streamed(&s, &got);
    RF_CHECK_UINT_EQ(got.count, 2);
    RF_CHECK_STR_EQ(rf_buf_str(&got.args[0]), "{\"path\":\"a.html\",\"content\":\"hi\"}");
    RF_CHECK_STR_EQ(rf_buf_str(&got.name[1]), "ping");
    RF_CHECK_STR_EQ(rf_buf_str(&got.args[1]), "{}");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "[TOOL_CALLS]bad[ARGS][1,2]");
    rf_chat_stream_free(&s);
    streamed_calls_free(&got);

    /* Qwen4: streams string parameters token-by-token, parses non-string parameters as JSON */
    static const char qwen_req[] =
        "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"write_file\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"body\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}}}}}]}";
    struct rf_json_doc doc;
    RF_REQUIRE(rf_json_parse(qwen_req, sizeof qwen_req - 1, &doc, nullptr, 0));
    got = (struct streamed_calls){0};
    rf_chat_stream_init(&s, &qwen4, doc.root);
    s.stream_calls = true;
    special(&s, Q_THINK_END);
    special(&s, Q_CALL);
    word(&s, "\n<function=write_file>\n<parameter=body>\n");
    drain_streamed(&s, &got);
    RF_CHECK_UINT_EQ(got.count, 1);
    RF_CHECK_STR_EQ(rf_buf_str(&got.name[0]), "write_file");
    word(&s, "line one with \"quotes\" and some padding text\n");
    drain_streamed(&s, &got);
    const uint32_t mid_chunks = got.chunks[0];
    RF_CHECK(mid_chunks >= 2);
    word(&s, "line two\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n");
    drain_streamed(&s, &got);
    special(&s, Q_CALL_END);
    drain_streamed(&s, &got);
    special(&s, Q_IM_END);
    drain_streamed(&s, &got);
    RF_CHECK_STR_EQ(rf_buf_str(&got.args[0]),
                    "{\"body\":\"line one with \\\"quotes\\\" and some padding text\\nline two\","
                    "\"n\":42}");
    rf_chat_stream_free(&s);
    rf_json_free(&doc);
    streamed_calls_free(&got);

    /* Inkling: streams inner args object without trailing outer '}' */
    got = (struct streamed_calls){0};
    rf_chat_stream_init(&s, &specials, nullptr);
    s.stream_calls = true;
    special(&s, HEADER);
    word(&s, "edit");
    special(&s, TOOL);
    word(&s, "{\"name\":\"edit\",\"args\":{\"a\":\"{hi}\",");
    drain_streamed(&s, &got);
    RF_CHECK_UINT_EQ(got.count, 1);
    RF_CHECK_STR_EQ(rf_buf_str(&got.name[0]), "edit");
    word(&s, "\"b\":1}}");
    drain_streamed(&s, &got);
    special(&s, END);
    drain_streamed(&s, &got);
    special(&s, EOS);
    drain_streamed(&s, &got);
    RF_CHECK(got.chunks[0] >= 2);
    RF_CHECK_STR_EQ(rf_buf_str(&got.args[0]), "{\"a\":\"{hi}\",\"b\":1}");
    rf_chat_stream_free(&s);
    streamed_calls_free(&got);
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

/* Whether the prompt's text at `at` starts with `prefix`. */
static bool text_at(const struct rf_chat_prompt *p, size_t at, const char *prefix)
{
    const size_t n = strlen(prefix);
    return at <= p->text.length && p->text.length - at >= n &&
           memcmp(rf_buf_str(&p->text) + at, prefix, n) == 0;
}

/*
 * The head ends after the template's own lines, tools, and any leading system/developer
 * messages (right where the first user message begins), and the reply's turn where the
 * template opens it (Qwen4) or at the closing tag (Inkling, NemoChonk).
 */
RF_TEST(render_marks_the_head_and_the_reply)
{
    static const char request[] = "{\"messages\":[{\"role\":\"system\",\"content\":\"Be @.\"},"
                                  "{\"role\":\"user\",\"content\":\"Hi @\"},"
                                  "{\"role\":\"assistant\",\"content\":\"Hello\"},"
                                  "{\"role\":\"user\",\"content\":\"And @?\"}]}";
    struct rf_chat_prompt q = {0};
    if (render_with(RF_CHAT_QWEN4, request, "brief", &q)) {
        RF_CHECK(text_at(&q, q.head_end, "<|im_start|>user\nHi brief"));
        RF_CHECK(strstr(rf_buf_str(&q.text), "Be brief") < rf_buf_str(&q.text) + q.head_end);
        RF_CHECK(text_at(&q, 0, "<|im_start|>system\nReasoning effort"));
        RF_CHECK(text_at(&q, q.reply_start, "<|im_start|>assistant\n<think>"));
        RF_CHECK(q.head_end < q.reply_start);
    }
    rf_chat_prompt_free(&q);
    struct rf_chat_prompt k = {0};
    if (render_with(RF_CHAT_INKLING, request, "brief", &k)) {
        RF_CHECK(k.head_end < k.reply_start);
        RF_CHECK(text_at(&k, k.head_end, "<|message_user|>"));
        RF_CHECK(strstr(rf_buf_str(&k.text), "Be brief") < rf_buf_str(&k.text) + k.head_end);
        RF_CHECK(text_at(&k, k.reply_start, "<|end_message|>"));
        RF_CHECK(k.reply_start + strlen("<|end_message|>") == k.text.length);
    }
    rf_chat_prompt_free(&k);
    /* NemoChonk: the system prompt and the settings, up to the first [INST]; the model opens
     * its turn itself, after the tag that closes the prompt */
    struct rf_chat_prompt n = {0};
    if (render_with(RF_CHAT_NEMOCHONK, request, "brief", &n)) {
        RF_CHECK(text_at(&n, n.head_end, "[INST]Hi brief"));
        RF_CHECK(strstr(rf_buf_str(&n.text), "Be brief") < rf_buf_str(&n.text) + n.head_end);
        RF_CHECK(text_at(&n, n.reply_start, "[/INST]"));
        RF_CHECK(n.reply_start + strlen("[/INST]") == n.text.length);
    }
    rf_chat_prompt_free(&n);
    static const char results[] =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"@\"},{\"role\":\"assistant\","
        "\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"f\"}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"r\"}]}";
    if (render_with(RF_CHAT_NEMOCHONK, results, "x", &n)) {
        RF_CHECK(text_at(&n, n.reply_start, "[/TOOL_RESULTS]"));
        RF_CHECK(n.reply_start + strlen("[/TOOL_RESULTS]") == n.text.length);
    }
    rf_chat_prompt_free(&n);
    if (render_with(RF_CHAT_NEMOCHONK, "{\"messages\":[{\"role\":\"system\",\"content\":\"@\"}]}",
                    "x", &n)) {
        RF_CHECK(n.reply_start == n.text.length); /* (no closing tag of its own) */
        RF_CHECK(n.head_end == n.text.length);
    }
    rf_chat_prompt_free(&n);
    struct rf_chat_prompt mu = {0};
    if (render_with(RF_CHAT_MUSE, request, "brief", &mu)) {
        RF_CHECK(text_at(&mu, mu.head_end, "<|start|>user<|message|>Hi brief"));
        RF_CHECK(strstr(rf_buf_str(&mu.text), "Be brief") < rf_buf_str(&mu.text) + mu.head_end);
        RF_CHECK(text_at(&mu, mu.reply_start, "<|start|>assistant"));
        RF_CHECK(mu.reply_start + strlen("<|start|>assistant") == mu.text.length);
    }
    rf_chat_prompt_free(&mu);
}

RF_TEST(muse_reasoning_content_and_calls)
{
    enum {
        MS_START = 200022,
        MS_MSG = 200023,
        MS_EOM = 200007,
        MS_EOT = 200008,
        MS_EOS = 200001
    };
    const struct rf_chat_specials sp = {
        .format = RF_CHAT_MUSE,
        .start = MS_START,
        .message = MS_MSG,
        .eom = MS_EOM,
        .eot = MS_EOT,
        .turn_ends = {MS_EOT, MS_EOS, -1},
    };
    static const char req_text[] =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"search\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"q\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}}]}";
    struct rf_json_doc doc = {0};
    RF_REQUIRE(rf_json_parse(req_text, sizeof req_text - 1, &doc, nullptr, 0));

    /* 1. Non-streaming: to=self reasoning, to=commentary content, to=search ATEM tool call. */
    struct rf_chat_stream s = {0};
    rf_chat_stream_init(&s, &sp, doc.root);
    rf_chat_stream_token(&s, 1, " to=self", 8);
    rf_chat_stream_token(&s, MS_MSG, "", 0);
    rf_chat_stream_token(&s, 2, "plan first", 10);
    rf_chat_stream_token(&s, MS_EOM, "", 0);
    rf_chat_stream_token(&s, MS_START, "", 0);
    rf_chat_stream_token(&s, 3, "assistant to=commentary", 23);
    rf_chat_stream_token(&s, MS_MSG, "", 0);
    rf_chat_stream_token(&s, 4, "Searching...", 12);
    rf_chat_stream_token(&s, MS_EOM, "", 0);
    rf_chat_stream_token(&s, MS_START, "", 0);
    rf_chat_stream_token(&s, 5, "assistant to=search", 19);
    rf_chat_stream_token(&s, MS_MSG, "", 0);
    static const char call_xml[] =
        "<atem:function_calls>\n<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"q\"> hello &amp; world </atem:parameter>\n"
        "<atem:parameter name=\"limit\">10</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>";
    rf_chat_stream_token(&s, 6, call_xml, sizeof call_xml - 1);
    rf_chat_stream_token(&s, MS_EOT, "", 0);
    rf_chat_stream_finish(&s);

    RF_CHECK(s.done);
    RF_CHECK(!s.failed);
    RF_CHECK_STR_EQ(rf_buf_str(&s.reasoning), "plan first");
    RF_CHECK_STR_EQ(rf_buf_str(&s.content), "Searching...");
    RF_REQUIRE(s.n_calls == 1);
    RF_CHECK_STR_EQ(s.calls[0].name, "search");
    RF_CHECK_STR_EQ(s.calls[0].arguments, "{\"q\":\" hello &amp; world \",\"limit\":10}");
    rf_chat_stream_free(&s);

    /* 2. Streaming ATEM tool calls emit arguments incrementally. */
    rf_chat_stream_init(&s, &sp, doc.root);
    s.stream_calls = true;
    rf_chat_stream_token(&s, 1, " to=search", 10);
    rf_chat_stream_token(&s, MS_MSG, "", 0);
    for (size_t i = 0; i < sizeof call_xml - 1; i++) {
        rf_chat_stream_token(&s, 7, call_xml + i, 1);
    }
    rf_chat_stream_token(&s, MS_EOT, "", 0);
    rf_chat_stream_finish(&s);
    RF_CHECK(s.done);
    RF_CHECK(!s.failed);
    RF_CHECK_UINT_EQ(s.n_streamed, 1U);
    RF_CHECK_STR_EQ(rf_buf_str(&s.call_name), "search");
    RF_CHECK_STR_EQ(rf_buf_str(&s.call_args), "{\"q\":\" hello &amp; world \",\"limit\":10}");
    rf_chat_stream_free(&s);
    rf_json_free(&doc);
}

RF_TEST(openrouter_nested_reasoning)
{
    static const char q_low[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                "\"reasoning\":{\"effort\":\"low\"}}";
    static const char q_off[] =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"reasoning\":{\"enabled\":false}}";
    static const char q_exc[] = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                "\"reasoning\":{\"effort\":\"low\",\"exclude\":true}}";

    struct rf_json_doc d_low = {0};
    struct rf_json_doc d_off = {0};
    struct rf_json_doc d_exc = {0};
    RF_REQUIRE(rf_json_parse(q_low, sizeof q_low - 1, &d_low, nullptr, 0));
    RF_REQUIRE(rf_json_parse(q_off, sizeof q_off - 1, &d_off, nullptr, 0));
    RF_REQUIRE(rf_json_parse(q_exc, sizeof q_exc - 1, &d_exc, nullptr, 0));

    RF_CHECK(!rf_chat_reasoning_excluded(d_low.root));
    RF_CHECK(rf_chat_reasoning_excluded(d_exc.root));

    /* Qwen4: reasoning.effort="low" and reasoning.enabled=false */
    struct rf_chat_prompt p = {0};
    char err[128] = "";
    RF_REQUIRE(rf_chat_render(RF_CHAT_QWEN4, d_low.root, &p, err, sizeof err));
    RF_CHECK(strstr(rf_buf_str(&p.text), "Reasoning effort is set to low.") != nullptr);
    rf_chat_prompt_free(&p);

    p = (struct rf_chat_prompt){0};
    RF_REQUIRE(rf_chat_render(RF_CHAT_QWEN4, d_off.root, &p, err, sizeof err));
    RF_CHECK(strstr(rf_buf_str(&p.text), "<think></think>") != nullptr);
    rf_chat_prompt_free(&p);

    /* NemoChonk: reasoning.effort="low" */
    p = (struct rf_chat_prompt){0};
    RF_REQUIRE(rf_chat_render(RF_CHAT_NEMOCHONK, d_low.root, &p, err, sizeof err));
    RF_CHECK(strstr(rf_buf_str(&p.text), "\"reasoning_effort\": \"low\"") != nullptr);
    rf_chat_prompt_free(&p);

    /* Muse: reasoning.effort="low" -> Reasoning strength: 8. */
    p = (struct rf_chat_prompt){0};
    RF_REQUIRE(rf_chat_render(RF_CHAT_MUSE, d_low.root, &p, err, sizeof err));
    RF_CHECK(strstr(rf_buf_str(&p.text), "Reasoning strength: 8.") != nullptr);
    rf_chat_prompt_free(&p);

    /* Inkling: reasoning.enabled=false -> Thinking effort level: 0 */
    p = (struct rf_chat_prompt){0};
    RF_REQUIRE(rf_chat_render(RF_CHAT_INKLING, d_off.root, &p, err, sizeof err));
    RF_CHECK(strstr(rf_buf_str(&p.text), "Thinking effort level: 0") != nullptr);
    rf_chat_prompt_free(&p);

    rf_json_free(&d_low);
    rf_json_free(&d_off);
    rf_json_free(&d_exc);
}

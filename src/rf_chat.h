#ifndef RF_CHAT_H
#define RF_CHAT_H

/*
 * Chat formats: an OpenAI chat request (messages, tools, reasoning_effort) to the prompt text the
 * model's template makes, and the model's tokens back to reasoning, content and tool calls.
 *
 * Inkling-2 (tokenizer.chat_template, Jinja, rendered as transformers renders it) is written out
 * by hand; tests/data/chat_inkling.json, from tools/fixtures/make_chat_fixtures.py, holds the
 * template's own output for the cases the test compares byte for byte. Where the template would
 * refuse a request (raise_exception), so does rf_chat, with the template's message. Two
 * deliberate differences: tool-call arguments may be a JSON string (OpenAI clients send them so;
 * llama.cpp's server parses them before rendering too), and images are refused (no vision).
 *
 * The model answers in blocks, each closed by <|end_message|>:
 *     <|message_model|><|content_thinking|>...       reasoning
 *     <|message_model|><|content_text|>...           content
 *     <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}
 * and ends with <|content_model_end_sampling|>.
 */

#include "rf_buf.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>

/* The prompt for request (a /v1/chat/completions body). False with a message for the client. */
[[nodiscard]] bool rf_chat_render_inkling(const struct rf_json *request, struct rf_buf *out,
                                          char *error, size_t error_size);

/* The token ids the output parser watches for. */
struct rf_chat_specials {
    int32_t header;    /* <|message_model|> */
    int32_t thinking;  /* <|content_thinking|> */
    int32_t text;      /* <|content_text|> */
    int32_t tool;      /* <|content_invoke_tool_json|> */
    int32_t end;       /* <|end_message|> */
    int32_t eos;       /* <|content_model_end_sampling|> */
    int32_t others[3]; /* the other roles' headers: the turn is over */
};

struct rf_chat_tool_call {
    char *name;
    char *arguments; /* JSON text of the args object, compact */
};

enum {
    RF_CHAT_MAX_TOOL_CALLS = 64
};

/*
 * The model's output as it streams. Feed every generated token; after each, reasoning and content
 * hold the new text (valid UTF-8: an incomplete sequence waits for the next token, an invalid
 * byte becomes U+FFFD) and calls[called .. n_calls) the tool calls completed since the caller last
 * moved `called`. The caller empties reasoning and content as it sends them.
 */
struct rf_chat_stream {
    struct rf_chat_specials sp;
    int state;
    struct rf_buf name;    /* a header's name, being read */
    struct rf_buf json;    /* a tool call's JSON, being read */
    struct rf_buf pending; /* bytes of the current text block not yet complete UTF-8 */
    struct rf_buf reasoning;
    struct rf_buf content;
    struct rf_chat_tool_call calls[RF_CHAT_MAX_TOOL_CALLS];
    uint32_t n_calls;
    uint32_t called;
    bool done; /* the turn ended: stop generating */
};

void rf_chat_stream_init(struct rf_chat_stream *s, const struct rf_chat_specials *sp);
void rf_chat_stream_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n);
/* At the end of generation: what is still held back (a block left open by max_tokens) out. */
void rf_chat_stream_finish(struct rf_chat_stream *s);
void rf_chat_stream_free(struct rf_chat_stream *s);

/*
 * Moves the complete UTF-8 at the front of *pending to out (invalid bytes as U+FFFD); with
 * `final`, the incomplete rest too, as U+FFFD.
 */
void rf_utf8_drain(struct rf_buf *pending, struct rf_buf *out, bool final);

/*
 * Stop strings over a text stream: rf_stop_feed passes on what cannot be the start of a stop
 * string and holds back what still might; at a stop string it passes on the text before it and
 * sets hit (feed nothing after).
 */
struct rf_stop {
    const char *const *words;
    size_t n_words;
    struct rf_buf held;
    bool hit;
};

void rf_stop_feed(struct rf_stop *s, const char *text, size_t n, struct rf_buf *out);
/* No more text: the held-back text was no stop string after all. */
void rf_stop_flush(struct rf_stop *s, struct rf_buf *out);
void rf_stop_free(struct rf_stop *s);

#endif

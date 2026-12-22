#ifndef RF_CHAT_H
#define RF_CHAT_H

/*
 * Chat formats: an OpenAI chat request (messages, tools, reasoning_effort) to the prompt text the
 * model's template makes, and the model's tokens back to reasoning, content and tool calls.
 * Four formats: Inkling-2's, Qwen4's, NemoChonk's and Muse Glimmer's (ATEM).
 *
 * ---- Inkling-2
 *
 * Inkling-2 (tokenizer.chat_template, Jinja, rendered as transformers renders it) is written out
 * by hand; tests/data/chat_inkling.json, from tools/fixtures/make_chat_fixtures.py, holds the
 * template's own output for the cases the test compares byte for byte. Where the template would
 * refuse a request (raise_exception), so does rf_chat, with the template's message. Tool-call
 * arguments may be a JSON string (OpenAI clients send them so; llama.cpp's server parses them
 * before rendering too), and images are placed when allow_images is set (refused otherwise).
 *
 * The model answers in blocks, each closed by <|end_message|>:
 *     <|message_model|><|content_thinking|>...       reasoning
 *     <|message_model|><|content_text|>...           content
 *     <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}
 * and ends with <|content_model_end_sampling|>.
 */

/*
 * ---- Qwen4
 *
 * Qwen4-35B-A3B's tokenizer.chat_template (ChatML with <think>, and tool calls as XML), written
 * out by hand as for Inkling; tests/data/chat_qwen4.json holds the template's own output.
 * The request's reasoning_effort (or chat_template_kwargs' reasoning_effort, enable_thinking
 * and preserve_thinking) sets the system line "Reasoning effort is set to E." and whether the
 * prompt opens a thinking block. Images and video are placed when allow_images / allow_videos
 * are set (audio is refused). OpenAI's effort names the template does not know are taken as its
 * nearest ("none" as off, "minimal" as low, "medium" as high, "max" as xhigh), and a text part's
 * text must be a string or null.
 *
 * The prompt ends "<|im_start|>assistant\n<think>" ("...<think></think>" with effort off). The
 * model answers
 *     REASONING</think>CONTENT<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>
 *     \n</function>\n</tool_call>...<|im_end|>
 * where <think>, </think>, <tool_call>, </tool_call> and <|im_end|> are single control tokens.
 * A parameter's value is the argument as text: a string as it is, anything else as JSON. The
 * parser turns it back by the tool's schema: a parameter the schema types "string" stays a
 * string; another value is JSON if it parses as JSON, a string otherwise. Reasoning and content
 * come out trimmed of whitespace at their ends, as the template trims them when it renders the
 * turn again.
 */

/*
 * ---- NemoChonk
 *
 * llama.cpp's models/templates/mistralai-NemoChonk.jinja (the model file's own template is a
 * shorter one, without tools or thinking), written out by hand as for the others;
 * tests/data/chat_nemochonk.json holds the template's own output. The first user message is
 * preceded by the tools ([AVAILABLE_TOOLS]) and "[MODEL_SETTINGS]{"reasoning_effort": E}", E
 * low, high (the default) or max. Images are placed when allow_images is set; OpenAI's effort
 * names are taken as the nearest ("none" and "minimal" as low, "medium" as high, "xhigh" as max).
 *
 * The prompt ends with [/INST] (or [/TOOL_RESULTS]): the model opens its turn itself, so the
 * reply is taken to start before that tag. The head ends before the first [INST], after the
 * system prompt, the tools and the settings. The model answers
 *     [THINK]REASONING[/THINK]CONTENT[TOOL_CALLS]NAME[ARGS]{...}...</s>
 * where the bracketed words and </s> are single control tokens. Reasoning and content come out
 * as they are, untrimmed: the template writes them back the same.
 */

/*
 * ---- Muse Glimmer (ATEM)
 *
 * Muse Glimmer 1.5's ATEM Jinja2 template, written out by hand and verified byte for byte
 * against tests/data/chat_muse.json. Messages are framed by <|start|>ROLE<|message|>...<|eot|>
 * (or <|eom|> for tool handoffs); images and video are placed when allow_images / allow_videos
 * are set. Reasoning effort defaults to xhigh (low, medium, high, xhigh). Assistant turns emit
 * private reasoning in to=self headers, user replies in to=user headers, and XML tool calls in
 * <atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter>
 * </atem:invoke></atem:function_calls>.
 */

#include "rf_buf.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>

struct rf_tokenizer;

enum rf_chat_format {
    RF_CHAT_INKLING,
    RF_CHAT_QWEN4,
    RF_CHAT_NEMOCHONK,
    RF_CHAT_MUSE,
};

/*
 * A prompt as a template writes it: the text, and which stretches of it are the request's own
 * (the messages' text and reasoning, names, tool definitions, a call's arguments) and not the
 * template's. A control token spelled in one of those is text, not the token
 * (rf_tokenize_marked takes them): what a client writes in a message cannot end the turn or
 * open another. Zero it before rf_chat_render; free it after.
 */
/* An image or video part placed in the prompt text (rf_chat_prompt_images). */
struct rf_chat_image {
    size_t offset;   /* byte offset in prompt->text where the media rows go */
    const char *url; /* points into the request JSON string (not owned) */
    size_t url_len;
    bool is_video; /* false: still image; true: video container */
};

struct rf_chat_prompt {
    struct rf_buf text;
    struct rf_buf plain;  /* struct rf_span items: rf_chat_prompt_plain */
    struct rf_buf images; /* struct rf_chat_image items: rf_chat_prompt_images */
    bool allow_images;    /* set before rf_chat_render when the model has a vision projector */
    bool allow_videos;    /* set before rf_chat_render when the model supports video input */
    /*
     * Where in text the request's first message begins, after what the template writes before
     * them (Qwen4: its system line and the tools; Inkling: the tools): what another conversation
     * with the same settings shares. And where the turn the model answers in begins: what the
     * next request, with this reply sent back, shares; text's length for a turn the model opens
     * itself. Each is before a control token of the template, so the text on either side
     * tokenizes as it does in the whole. A server keeps its state at both.
     */
    size_t head_end;
    size_t reply_start;
};

/* The prompt's plain stretches, none empty, in order and not overlapping, and how many. */
[[nodiscard]] const struct rf_span *rf_chat_prompt_plain(const struct rf_chat_prompt *p,
                                                         size_t *count);
/* The prompt's images, in order of offset, and how many. */
[[nodiscard]] const struct rf_chat_image *rf_chat_prompt_images(const struct rf_chat_prompt *p,
                                                                size_t *count);
void rf_chat_prompt_free(struct rf_chat_prompt *p);

/*
 * The prompt for request (a /v1/chat/completions body), in format's template. False with a
 * message for the client.
 */
[[nodiscard]] bool rf_chat_render(enum rf_chat_format format, const struct rf_json *request,
                                  struct rf_chat_prompt *out, char *error, size_t error_size);

/* True when the request asks to omit reasoning_content from the response
 * (OpenRouter-style `reasoning: {"exclude": true}`). */
[[nodiscard]] bool rf_chat_reasoning_excluded(const struct rf_json *request);

/* The token ids the output parser watches for, grouped per format in a tagged union. */
struct rf_chat_specials {
    enum rf_chat_format format;
    union {
        struct {
            int32_t header;    /* <|message_model|> */
            int32_t thinking;  /* <|content_thinking|> */
            int32_t text;      /* <|content_text|> */
            int32_t tool;      /* <|content_invoke_tool_json|> */
            int32_t end;       /* <|end_message|> */
            int32_t eos;       /* <|content_model_end_sampling|> */
            int32_t others[3]; /* the other roles' headers: the turn is over */
        } inkling;
        struct {
            int32_t think;        /* <think> */
            int32_t think_end;    /* </think> */
            int32_t call;         /* <tool_call> */
            int32_t call_end;     /* </tool_call> */
            int32_t turn_ends[3]; /* <|im_end|>, <|endoftext|>, <|im_start|> */
        } qwen4;
        struct {
            int32_t think;        /* [THINK] */
            int32_t think_end;    /* [/THINK] */
            int32_t call;         /* [TOOL_CALLS] */
            int32_t args;         /* [ARGS] */
            int32_t turn_ends[3]; /* </s>, [INST], [TOOL_RESULTS] */
        } nemochonk;
        struct {
            int32_t start;        /* <|start|> */
            int32_t message;      /* <|message|> */
            int32_t eom;          /* <|eom|> */
            int32_t eot;          /* <|eot|> */
            int32_t turn_ends[3]; /* <|eot|>, <|end_of_text|>, -1 */
        } muse;
    };
};

/* Looks up format's special control tokens in `t`, filling *sp, *eos (fallback EOS token), and
 * *reply_header (start of a reply turn; optional, may be null). False if any required token is
 * absent from the vocabulary. */
[[nodiscard]] bool rf_chat_specials_load(enum rf_chat_format format, const struct rf_tokenizer *t,
                                         struct rf_chat_specials *sp, int32_t *eos,
                                         int32_t *reply_header);

/* True when a rendered prompt ends inside an open thinking block for `format` (e.g. Qwen4's
 * trailing "<think>" / "<think>\n"). */
[[nodiscard]] bool rf_chat_starts_in_think(enum rf_chat_format format,
                                           const struct rf_chat_prompt *prompt);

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
    const struct rf_json *tools; /* Qwen4: the request's, for the argument types; may be null */
    bool started;                /* Qwen4: the current block has had text other than space */
    struct rf_buf space;         /* Qwen4: whitespace held back at the block's end so far */
    struct rf_buf name;          /* a header's name, being read */
    struct rf_buf json;          /* a tool call's JSON (Qwen4: its XML), being read */
    struct rf_buf pending;       /* bytes of the current text block not yet complete UTF-8 */
    struct rf_buf reasoning;
    struct rf_buf content;
    struct rf_chat_tool_call calls[RF_CHAT_MAX_TOOL_CALLS];
    uint32_t n_calls;
    uint32_t called;
    /* Set by the caller for streamed chat responses: tool calls stream their name and
     * arguments incrementally into call_name / call_args as tokens arrive instead of waiting
     * for the whole call to finish in calls[]. The caller clears call_started and call_args
     * as it sends them. */
    bool stream_calls;
    bool call_open;
    bool call_started;
    int call_sub;
    uint32_t call_index;
    uint32_t n_streamed;
    uint32_t call_params;
    bool call_in_str;
    bool call_escape;
    struct rf_buf call_name;
    struct rf_buf call_args;
    bool done; /* the turn ended: stop generating */
    /* A tool call was lost to memory: what the stream holds is not the model's whole output,
     * and must not pass for it. */
    bool failed;
};

/* For a request rf_chat_render took (Qwen4 reads its effort and tools, which must outlive the
 * stream; Inkling, and tests, may pass null). */
void rf_chat_stream_init(struct rf_chat_stream *s, const struct rf_chat_specials *sp,
                         const struct rf_json *request);
void rf_chat_stream_token(struct rf_chat_stream *s, int32_t id, const char *bytes, size_t n);
/* At the end of generation: what is still held back (a block left open by max_tokens) out. */
void rf_chat_stream_finish(struct rf_chat_stream *s);
void rf_chat_stream_free(struct rf_chat_stream *s);

/*
 * Adds a tool call the stream has read (there is room: n_calls < RF_CHAT_MAX_TOOL_CALLS), its
 * arguments' JSON text in a buffer. If the buffer failed or there is no memory for the copies,
 * no call is added and the stream fails.
 */
void rf_chat_stream_call(struct rf_chat_stream *s, const char *name, size_t name_length,
                         const struct rf_buf *arguments);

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

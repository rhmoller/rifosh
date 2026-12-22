/*
 * Unit tests for rf_constraint (JSON / JSON-Schema / tool_choice constrained decoding).
 */

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_gguf.h"
#include "rf_json.h"
#include "rf_test.h"
#include "rf_tokenizer.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Synthetic vocabulary: every printable ASCII byte + '\n' + '\t' + multi-byte BPE tokens
 * (crossing JSON boundaries) + special control tokens for Qwen4, Inkling, and NemoChonk. */
enum {
    SP_IM_END = 200,
    SP_THINK,
    SP_THINK_END,
    SP_CALL,
    SP_CALL_END,
    SP_INK_HDR,
    SP_INK_THINK,
    SP_INK_TEXT,
    SP_INK_TOOL,
    SP_INK_END,
    SP_INK_EOS,
    SP_NEMO_EOS,
    SP_NEMO_CALL,
    SP_NEMO_ARGS,
    SP_NEMO_THINK,
    SP_NEMO_THINK_END,
    SP_MUSE_START,
    SP_MUSE_MSG,
    SP_MUSE_EOM,
    SP_MUSE_EOT,
    TEST_VOCAB_N
};

struct test_vocab {
    struct rf_gguf_string entries[TEST_VOCAB_N];
    char storage[TEST_VOCAB_N][32];
    int32_t specials[20];
    struct rf_tokenizer tok;
    struct rf_vocab_index idx;
    uint32_t tok_colon_space; /* "\": " */
    uint32_t tok_comma_nl;    /* ",\n" */
    uint32_t tok_close_obj;   /* "\"}" */
    uint32_t tok_true;        /* "true" */
    uint32_t tok_null;        /* "null" */
    uint32_t tok_get_weather; /* "get_weather" */
    uint32_t tok_fn_tag;      /* "\n<function=" */
    uint32_t tok_gt_nl;       /* ">\n" */
    uint32_t tok_bad_ctrl;    /* "\x01" */
};

static void set_tok(struct test_vocab *tv, uint32_t id, const char *s)
{
    const size_t n = strlen(s);
    memcpy(tv->storage[id], s, n + 1);
    tv->entries[id] = (struct rf_gguf_string){.data = tv->storage[id], .size = n};
}

static void build_test_vocab(struct test_vocab *tv)
{
    memset(tv, 0, sizeof *tv);
    uint32_t id = 0;
    /* Single-byte printable ASCII 0x20..0x7e (95 tokens) */
    for (int ch = 0x20; ch <= 0x7e; ch++) {
        const char buf[2] = {(char)ch, '\0'};
        set_tok(tv, id++, buf);
    }
    set_tok(tv, id++, "\n");
    set_tok(tv, id++, "\t");
    tv->tok_bad_ctrl = id;
    set_tok(tv, id++, "\x01");
    /* Multi-byte BPE tokens */
    tv->tok_colon_space = id;
    set_tok(tv, id++, "\": ");
    tv->tok_comma_nl = id;
    set_tok(tv, id++, ",\n");
    tv->tok_close_obj = id;
    set_tok(tv, id++, "\"}");
    tv->tok_true = id;
    set_tok(tv, id++, "true");
    tv->tok_null = id;
    set_tok(tv, id++, "null");
    tv->tok_get_weather = id;
    set_tok(tv, id++, "get_weather");
    tv->tok_fn_tag = id;
    set_tok(tv, id++, "\n<function=");
    tv->tok_gt_nl = id;
    set_tok(tv, id++, ">\n");
    set_tok(tv, id++, "hello");
    set_tok(tv, id++, "world");
    set_tok(tv, id++, "name");
    set_tok(tv, id++, "args");
    set_tok(tv, id++, "city");
    set_tok(tv, id++, "count");
    set_tok(tv, id++, "Oslo");
    set_tok(tv, id++, "fast");
    set_tok(tv, id++, "slow");
    while (id < SP_IM_END) {
        set_tok(tv, id++, "x");
    }
    set_tok(tv, SP_IM_END, "<|im_end|>");
    set_tok(tv, SP_THINK, "<think>");
    set_tok(tv, SP_THINK_END, "</think>");
    set_tok(tv, SP_CALL, "<tool_call>");
    set_tok(tv, SP_CALL_END, "</tool_call>");
    set_tok(tv, SP_INK_HDR, "<|message_model|>");
    set_tok(tv, SP_INK_THINK, "<|content_thinking|>");
    set_tok(tv, SP_INK_TEXT, "<|content_text|>");
    set_tok(tv, SP_INK_TOOL, "<|content_invoke_tool_json|>");
    set_tok(tv, SP_INK_END, "<|end_message|>");
    set_tok(tv, SP_INK_EOS, "<|content_model_end_sampling|>");
    set_tok(tv, SP_NEMO_EOS, "</s>");
    set_tok(tv, SP_NEMO_CALL, "[TOOL_CALLS]");
    set_tok(tv, SP_NEMO_ARGS, "[ARGS]");
    set_tok(tv, SP_NEMO_THINK, "[THINK]");
    set_tok(tv, SP_NEMO_THINK_END, "[/THINK]");
    set_tok(tv, SP_MUSE_START, "<|start|>");
    set_tok(tv, SP_MUSE_MSG, "<|message|>");
    set_tok(tv, SP_MUSE_EOM, "<|eom|>");
    set_tok(tv, SP_MUSE_EOT, "<|eot|>");

    for (size_t i = 0; i < 20; i++) {
        tv->specials[i] = (int32_t)(SP_IM_END + i);
    }
    tv->tok.vocab.count = TEST_VOCAB_N;
    tv->tok.vocab.tokens = tv->entries;
    tv->tok.special = tv->specials;
    tv->tok.special_count = 20;
    RF_REQUIRE(rf_vocab_index_init(&tv->idx, &tv->tok));
}

static int32_t tok_of_char(char ch)
{
    if (ch == '\n') {
        return 95;
    }
    if (ch == '\t') {
        return 96;
    }
    return (int32_t)(ch - 0x20);
}

static bool token_allowed(const struct rf_constraint *c, int32_t id)
{
    float logits[TEST_VOCAB_N] = {0};
    rf_constraint_mask(c, logits);
    return isfinite(logits[id]);
}

static bool feed_ascii(struct rf_constraint *c, const char *s)
{
    for (size_t i = 0; s[i] != '\0'; i++) {
        const int32_t id = tok_of_char(s[i]);
        if (!token_allowed(c, id)) {
            return false;
        }
        rf_constraint_accept(c, id);
    }
    return true;
}

static struct rf_chat_specials qwen_sp(void)
{
    return (struct rf_chat_specials){.format = RF_CHAT_QWEN4,
                                     .qwen4 = {.think = SP_THINK,
                                               .think_end = SP_THINK_END,
                                               .call = SP_CALL,
                                               .call_end = SP_CALL_END,
                                               .turn_ends = {SP_IM_END, -1, -1}}};
}

static struct rf_chat_specials inkling_sp(void)
{
    return (struct rf_chat_specials){.format = RF_CHAT_INKLING,
                                     .inkling = {.header = SP_INK_HDR,
                                                 .thinking = SP_INK_THINK,
                                                 .text = SP_INK_TEXT,
                                                 .tool = SP_INK_TOOL,
                                                 .end = SP_INK_END,
                                                 .eos = SP_INK_EOS,
                                                 .others = {-1, -1, -1}}};
}

static struct rf_chat_specials nemochonk_sp(void)
{
    return (struct rf_chat_specials){.format = RF_CHAT_NEMOCHONK,
                                     .nemochonk = {.think = SP_NEMO_THINK,
                                                   .think_end = SP_NEMO_THINK_END,
                                                   .call = SP_NEMO_CALL,
                                                   .args = SP_NEMO_ARGS,
                                                   .turn_ends = {SP_NEMO_EOS, -1, -1}}};
}

RF_TEST(json_object_enforces_strict_rfc8259_and_multibyte_tokens)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    const struct rf_chat_specials sp = qwen_sp();
    struct rf_constraint *c = nullptr;
    char err[128] = "";
    RF_REQUIRE(rf_constraint_create_json(&tv.idx, &sp, SP_IM_END, false, nullptr, false, &c, err,
                                         sizeof err));

    /* Must start with '{' (or whitespace), never '[' or 'a' or premature EOS */
    RF_CHECK(token_allowed(c, tok_of_char('{')));
    RF_CHECK(token_allowed(c, tok_of_char(' ')));
    RF_CHECK(!token_allowed(c, tok_of_char('[')));
    RF_CHECK(!token_allowed(c, tok_of_char('a')));
    RF_CHECK(!token_allowed(c, SP_IM_END));

    /* Multi-byte tokens crossing JSON boundaries: {"a": "hi"} */
    RF_CHECK(feed_ascii(c, "{\"a"));
    RF_CHECK(token_allowed(c, (int32_t)tv.tok_colon_space)); /* "\": " */
    rf_constraint_accept(c, (int32_t)tv.tok_colon_space);
    RF_CHECK(feed_ascii(c, "\"hi"));
    RF_CHECK(!token_allowed(c, (int32_t)tv.tok_bad_ctrl)); /* unescaped 0x01 rejected */
    RF_CHECK(token_allowed(c, (int32_t)tv.tok_close_obj)); /* "\"}" */
    rf_constraint_accept(c, (int32_t)tv.tok_close_obj);
    RF_CHECK(token_allowed(c, SP_IM_END));
    RF_CHECK(!token_allowed(c, tok_of_char('a')));

    rf_constraint_free(c);
    rf_vocab_index_free(&tv.idx);
}

RF_TEST(json_schema_enforces_properties_required_types_enum_refs_and_nullable)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    static const char schema_text[] =
        "{"
        "  \"$defs\": {\"Mode\": {\"enum\": [\"fast\", \"slow\"]}},"
        "  \"type\": \"object\","
        "  \"properties\": {"
        "    \"name\": {\"type\": \"string\"},"
        "    \"count\": {\"type\": \"integer\"},"
        "    \"mode\": {\"$ref\": \"#/$defs/Mode\"},"
        "    \"note\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}]}"
        "  },"
        "  \"required\": [\"name\", \"count\"],"
        "  \"additionalProperties\": false"
        "}";
    struct rf_json_doc doc = {0};
    RF_REQUIRE(rf_json_parse(schema_text, sizeof schema_text - 1, &doc, nullptr, 0));
    const struct rf_chat_specials sp = qwen_sp();
    struct rf_constraint *c = nullptr;
    char err[128] = "";
    RF_REQUIRE(rf_constraint_create_json(&tv.idx, &sp, SP_IM_END, false, doc.root, false, &c, err,
                                         sizeof err));

    RF_CHECK(feed_ascii(c, "{"));
    /* Cannot close before required keys */
    RF_CHECK(!token_allowed(c, tok_of_char('}')));
    RF_CHECK(feed_ascii(c, "\""));
    /* Only prefixes of name/count/mode/note allowed: 'n','c','m' ok, 'z' rejected */
    RF_CHECK(token_allowed(c, tok_of_char('n')));
    RF_CHECK(token_allowed(c, tok_of_char('c')));
    RF_CHECK(token_allowed(c, tok_of_char('m')));
    RF_CHECK(!token_allowed(c, tok_of_char('z')));

    RF_CHECK(feed_ascii(c, "count\":42"));
    /* Integer rejects '.' and 'e' */
    RF_CHECK(!token_allowed(c, tok_of_char('.')));
    RF_CHECK(!token_allowed(c, tok_of_char('e')));
    /* Still missing required "name", so '}' is disallowed */
    RF_CHECK(!token_allowed(c, tok_of_char('}')));

    RF_CHECK(feed_ascii(c, ",\"mode\":\"fast\",\"note\":"));
    RF_CHECK(token_allowed(c, (int32_t)tv.tok_null));
    RF_CHECK(token_allowed(c, tok_of_char('"')));
    RF_CHECK(!token_allowed(c, tok_of_char('1')));
    rf_constraint_accept(c, (int32_t)tv.tok_null);

    /* Duplicate key "count" must be rejected! */
    RF_CHECK(feed_ascii(c, ",\""));
    RF_CHECK(!token_allowed(c, tok_of_char('c')));
    RF_CHECK(feed_ascii(c, "name\":\"ok\""));
    /* All properties emitted and additionalProperties=false: ',' disallowed, '}' allowed */
    RF_CHECK(!token_allowed(c, tok_of_char(',')));
    RF_CHECK(token_allowed(c, tok_of_char('}')));
    RF_CHECK(feed_ascii(c, "}"));
    RF_CHECK(token_allowed(c, SP_IM_END));

    rf_constraint_free(c);
    rf_json_free(&doc);
    rf_vocab_index_free(&tv.idx);
}

/* Adversarial generation: random logits under a strict JSON schema MUST always produce valid
 * JSON matching the schema. */
RF_TEST(random_logits_under_schema_always_produce_valid_json)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    static const char schema_text[] = "{"
                                      "  \"type\": \"object\","
                                      "  \"properties\": {"
                                      "    \"ok\": {\"type\": \"boolean\"},"
                                      "    \"n\": {\"type\": \"integer\"},"
                                      "    \"tag\": {\"enum\": [\"a\", \"b\"]}"
                                      "  },"
                                      "  \"required\": [\"ok\", \"n\", \"tag\"],"
                                      "  \"additionalProperties\": false"
                                      "}";
    struct rf_json_doc sdoc = {0};
    RF_REQUIRE(rf_json_parse(schema_text, sizeof schema_text - 1, &sdoc, nullptr, 0));
    const struct rf_chat_specials sp = qwen_sp();

    uint64_t rng = 0x123456789abcdef0ULL;
    for (int trial = 0; trial < 20; trial++) {
        struct rf_constraint *c = nullptr;
        char err[128] = "";
        RF_REQUIRE(rf_constraint_create_json(&tv.idx, &sp, SP_IM_END, false, sdoc.root, false, &c,
                                             err, sizeof err));
        struct rf_buf out = {0};
        bool finished = false;
        for (int step = 0; step < 200; step++) {
            float logits[TEST_VOCAB_N];
            for (uint32_t i = 0; i < TEST_VOCAB_N; i++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                logits[i] = (float)(int32_t)(rng >> 40) * 1e-4f;
            }
            rf_constraint_mask(c, logits);
            int32_t best = 0;
            float best_v = -INFINITY;
            for (uint32_t i = 0; i < TEST_VOCAB_N; i++) {
                if (logits[i] > best_v) {
                    best_v = logits[i];
                    best = (int32_t)i;
                }
            }
            RF_REQUIRE(isfinite(best_v));
            rf_constraint_accept(c, best);
            if (best == SP_IM_END) {
                finished = true;
                break;
            }
            const uint32_t st = tv.idx.offsets[best];
            rf_buf_append(&out, tv.idx.bytes + st, tv.idx.offsets[best + 1] - st);
        }
        RF_CHECK(finished);
        struct rf_json_doc parsed = {0};
        RF_CHECK(rf_json_parse(rf_buf_str(&out), out.length, &parsed, nullptr, 0));
        if (parsed.root != nullptr) {
            RF_CHECK(parsed.root->type == RF_JSON_OBJECT);
            const struct rf_json *ok = rf_json_get(parsed.root, "ok");
            const struct rf_json *n = rf_json_get(parsed.root, "n");
            const struct rf_json *tag = rf_json_get(parsed.root, "tag");
            RF_CHECK(ok != nullptr && (ok->type == RF_JSON_TRUE || ok->type == RF_JSON_FALSE));
            RF_CHECK(n != nullptr && n->type == RF_JSON_NUMBER);
            RF_CHECK(tag != nullptr && tag->type == RF_JSON_STRING &&
                     (strcmp(tag->text, "a") == 0 || strcmp(tag->text, "b") == 0));
            rf_json_free(&parsed);
        }
        rf_buf_free(&out);
        rf_constraint_free(c);
    }
    rf_json_free(&sdoc);
    rf_vocab_index_free(&tv.idx);
}

RF_TEST(tool_choice_enforces_call_across_all_three_formats)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    static const char tools_text[] =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
        "\"required\":[\"city\"],\"additionalProperties\":false}}}]";
    struct rf_json_doc tdoc = {0};
    RF_REQUIRE(rf_json_parse(tools_text, sizeof tools_text - 1, &tdoc, nullptr, 0));
    char err[128] = "";

    /* 1. Qwen4 (starts in thinking): free inside <think>, then forced
     * <tool_call>\n<function=get_weather>\n */
    const struct rf_chat_specials qsp = qwen_sp();
    struct rf_constraint *qc = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &qsp, SP_IM_END, true, tdoc.root, "get_weather",
                                         11, &qc, err, sizeof err));
    RF_CHECK(token_allowed(qc, tok_of_char('a'))); /* thinking is free */
    rf_constraint_accept(qc, SP_THINK_END);
    RF_CHECK(token_allowed(qc, SP_CALL));
    RF_CHECK(!token_allowed(qc, SP_IM_END));
    RF_CHECK(!token_allowed(qc, tok_of_char('a')));
    rf_constraint_accept(qc, SP_CALL);
    RF_CHECK(token_allowed(qc, (int32_t)tv.tok_fn_tag));
    rf_constraint_accept(qc, (int32_t)tv.tok_fn_tag);
    RF_CHECK(token_allowed(qc, (int32_t)tv.tok_get_weather));
    rf_constraint_accept(qc, (int32_t)tv.tok_get_weather);
    RF_CHECK(token_allowed(qc, (int32_t)tv.tok_gt_nl));
    rf_constraint_accept(qc, (int32_t)tv.tok_gt_nl);
    /* In tool body: premature EOS and </tool_call> disallowed until required city + </function> */
    RF_CHECK(!token_allowed(qc, SP_IM_END));
    RF_CHECK(!token_allowed(qc, SP_CALL_END));
    RF_CHECK(feed_ascii(qc, "<parameter=city>\nOslo\n</parameter>\n</function>\n"));
    RF_CHECK(token_allowed(qc, SP_CALL_END));
    rf_constraint_accept(qc, SP_CALL_END);
    RF_CHECK(token_allowed(qc, SP_IM_END));
    rf_constraint_free(qc);

    /* 2. Inkling:
     * <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Oslo"}}<|end_message|><|content_model_end_sampling|>
     */
    const struct rf_chat_specials isp = inkling_sp();
    struct rf_constraint *ic = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &isp, SP_INK_EOS, false, tdoc.root, nullptr, 0,
                                         &ic, err, sizeof err));
    RF_CHECK(token_allowed(ic, SP_INK_HDR));
    RF_CHECK(!token_allowed(ic, SP_INK_EOS));
    rf_constraint_accept(ic, SP_INK_HDR);
    RF_CHECK(token_allowed(ic, SP_INK_THINK));
    RF_CHECK(token_allowed(ic, (int32_t)tv.tok_get_weather));
    RF_CHECK(!token_allowed(ic, SP_INK_TEXT)); /* plain text refused when tool_choice=required */
    rf_constraint_accept(ic, (int32_t)tv.tok_get_weather);
    RF_CHECK(token_allowed(ic, SP_INK_TOOL));
    rf_constraint_accept(ic, SP_INK_TOOL);
    RF_CHECK(feed_ascii(ic, "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"));
    RF_CHECK(token_allowed(ic, SP_INK_END));
    rf_constraint_accept(ic, SP_INK_END);
    RF_CHECK(token_allowed(ic, SP_INK_EOS));
    rf_constraint_free(ic);

    /* 3. NemoChonk: [TOOL_CALLS]get_weather[ARGS]{"city":"Oslo"}</s> */
    const struct rf_chat_specials nsp = nemochonk_sp();
    struct rf_constraint *nc = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &nsp, SP_NEMO_EOS, false, tdoc.root,
                                         "get_weather", 11, &nc, err, sizeof err));
    RF_CHECK(token_allowed(nc, SP_NEMO_CALL));
    RF_CHECK(token_allowed(nc, SP_NEMO_THINK));
    RF_CHECK(!token_allowed(nc, SP_NEMO_EOS));
    rf_constraint_accept(nc, SP_NEMO_CALL);
    RF_CHECK(token_allowed(nc, (int32_t)tv.tok_get_weather));
    rf_constraint_accept(nc, (int32_t)tv.tok_get_weather);
    RF_CHECK(token_allowed(nc, SP_NEMO_ARGS));
    rf_constraint_accept(nc, SP_NEMO_ARGS);
    RF_CHECK(feed_ascii(nc, "{\"city\":\"Oslo\"}"));
    RF_CHECK(token_allowed(nc, SP_NEMO_EOS));
    rf_constraint_free(nc);

    /* Unknown tool name is refused */
    struct rf_constraint *bad = nullptr;
    RF_CHECK(!rf_constraint_create_tool(&tv.idx, &qsp, SP_IM_END, false, tdoc.root, "nope", 4, &bad,
                                        err, sizeof err));
    RF_CHECK(bad == nullptr);

    rf_json_free(&tdoc);
    rf_vocab_index_free(&tv.idx);
}

RF_TEST(qwen4_tool_parameters_enforce_schema_and_roundtrip)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    static const char req_text[] =
        "{\"tools\":["
        "{\"type\":\"function\",\"function\":{\"name\":\"search\",\"strict\":true,"
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"query\":{\"type\":\"string\"},"
        "\"mode\":{\"type\":\"string\",\"enum\":[\"fast\",\"slow\"]},"
        "\"limit\":{\"type\":\"integer\"},"
        "\"exact\":{\"type\":\"boolean\"},"
        "\"ids\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":"
        "2}"
        "},\"required\":[\"query\",\"mode\",\"limit\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"ping\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}}}"
        "]}";
    struct rf_json_doc rdoc = {0};
    RF_REQUIRE(rf_json_parse(req_text, sizeof req_text - 1, &rdoc, nullptr, 0));
    const struct rf_json *tools = rf_json_get(rdoc.root, "tools");
    const struct rf_chat_specials qsp = qwen_sp();
    char err[128] = "";

    /* 1. Full schema enforcement + round-trip into Qwen4 chat stream parser */
    struct rf_constraint *c = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &qsp, SP_IM_END, false, tools, "search", 6, &c,
                                         err, sizeof err));
    RF_CHECK(token_allowed(c, SP_CALL));
    rf_constraint_accept(c, SP_CALL);
    RF_CHECK(feed_ascii(c, "\n<function=search>\n"));

    /* Cannot close function before required params, nor emit unknown param */
    RF_CHECK(feed_ascii(c, "<"));
    RF_CHECK(!token_allowed(c, tok_of_char('/'))); /* cannot emit </function> yet */
    RF_CHECK(feed_ascii(c, "parameter="));
    RF_CHECK(!token_allowed(c, tok_of_char('z'))); /* unknown param rejected under strict */

    /* String param allows '<' inside value, closes only on </parameter> */
    RF_CHECK(feed_ascii(c, "query>\na < b & c\n</parameter>\n"));

    /* Duplicate parameter rejected */
    RF_CHECK(feed_ascii(c, "<parameter="));
    RF_CHECK(!token_allowed(c, tok_of_char('q')));

    /* String enum enforced unquoted with optional newlines */
    RF_CHECK(feed_ascii(c, "mode>\n"));
    RF_CHECK(token_allowed(c, tok_of_char('f')));
    RF_CHECK(token_allowed(c, tok_of_char('s')));
    RF_CHECK(!token_allowed(c, tok_of_char('x')));
    RF_CHECK(feed_ascii(c, "fast\n</parameter>\n"));

    /* Still missing required "limit": cannot close function yet */
    RF_CHECK(feed_ascii(c, "<"));
    RF_CHECK(!token_allowed(c, tok_of_char('/')));

    /* Integer parameter: rejects non-digits and floats */
    RF_CHECK(feed_ascii(c, "parameter=limit>\n"));
    RF_CHECK(!token_allowed(c, tok_of_char('a')));
    RF_CHECK(feed_ascii(c, "42"));
    RF_CHECK(!token_allowed(c, tok_of_char('.'))); /* integer, not float */
    RF_CHECK(feed_ascii(c, "\n</parameter>\n"));

    /* Optional boolean + bounded array of integers */
    RF_CHECK(feed_ascii(c, "<parameter=exact>\ntrue\n</parameter>\n"));
    RF_CHECK(feed_ascii(c, "<parameter=ids>\n[1,2]\n</parameter>\n"));

    /* Close function -> only </tool_call> allowed -> turn end */
    RF_CHECK(feed_ascii(c, "</function>\n"));
    RF_CHECK(!token_allowed(c, SP_IM_END));
    RF_CHECK(token_allowed(c, SP_CALL_END));
    rf_constraint_accept(c, SP_CALL_END);
    RF_CHECK(token_allowed(c, SP_IM_END));
    rf_constraint_free(c);

    /* Verify that exact XML parses back via rf_chat_stream_token into valid typed JSON args */
    static const char body[] = "\n<function=search>\n"
                               "<parameter=query>\na < b & c\n</parameter>\n"
                               "<parameter=mode>\nfast\n</parameter>\n"
                               "<parameter=limit>\n42\n</parameter>\n"
                               "<parameter=exact>\ntrue\n</parameter>\n"
                               "<parameter=ids>\n[1,2]\n</parameter>\n"
                               "</function>\n";
    struct rf_chat_stream s = {0};
    rf_chat_stream_init(&s, &qsp, rdoc.root);
    rf_chat_stream_token(&s, SP_CALL, "", 0);
    rf_chat_stream_token(&s, 1000, body, sizeof body - 1);
    rf_chat_stream_token(&s, SP_CALL_END, "", 0);
    rf_chat_stream_finish(&s);
    RF_REQUIRE(s.n_calls == 1);
    RF_CHECK_STR_EQ(s.calls[0].name, "search");
    struct rf_json_doc adoc = {0};
    RF_REQUIRE(
        rf_json_parse(s.calls[0].arguments, strlen(s.calls[0].arguments), &adoc, nullptr, 0));
    const struct rf_json *q = rf_json_get(adoc.root, "query");
    const struct rf_json *md = rf_json_get(adoc.root, "mode");
    const struct rf_json *lim = rf_json_get(adoc.root, "limit");
    const struct rf_json *ex = rf_json_get(adoc.root, "exact");
    const struct rf_json *ids = rf_json_get(adoc.root, "ids");
    RF_CHECK(q != nullptr && q->type == RF_JSON_STRING && strcmp(q->text, "a < b & c") == 0);
    RF_CHECK(md != nullptr && md->type == RF_JSON_STRING && strcmp(md->text, "fast") == 0);
    RF_CHECK(lim != nullptr && lim->type == RF_JSON_NUMBER && lim->number == 42.0);
    RF_CHECK(ex != nullptr && ex->type == RF_JSON_TRUE);
    RF_CHECK(ids != nullptr && ids->type == RF_JSON_ARRAY && ids->count == 2);
    rf_json_free(&adoc);
    rf_chat_stream_free(&s);

    /* 2. Zero-parameter strict tool: only </function> allowed after header */
    struct rf_constraint *pc = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &qsp, SP_IM_END, false, tools, "ping", 4, &pc,
                                         err, sizeof err));
    rf_constraint_accept(pc, SP_CALL);
    RF_CHECK(feed_ascii(pc, "\n<function=ping>\n"));
    RF_CHECK(feed_ascii(pc, "<"));
    RF_CHECK(!token_allowed(pc, tok_of_char('p'))); /* no parameters allowed */
    RF_CHECK(token_allowed(pc, tok_of_char('/')));  /* only </function> */
    RF_CHECK(feed_ascii(pc, "/function>\n"));
    RF_CHECK(token_allowed(pc, SP_CALL_END));
    rf_constraint_accept(pc, SP_CALL_END);
    RF_CHECK(token_allowed(pc, SP_IM_END));
    rf_constraint_free(pc);

    rf_json_free(&rdoc);
    rf_vocab_index_free(&tv.idx);
}

RF_TEST(muse_json_and_atem_tool_choice_enforced)
{
    struct test_vocab tv;
    build_test_vocab(&tv);
    const struct rf_chat_specials msp = {
        .format = RF_CHAT_MUSE,
        .muse = {.start = SP_MUSE_START,
                 .message = SP_MUSE_MSG,
                 .eom = SP_MUSE_EOM,
                 .eot = SP_MUSE_EOT,
                 .turn_ends = {SP_MUSE_EOT, -1, -1}},
    };
    char err[128] = "";

    /* 1. JSON schema response_format: optional to=self reasoning, then to=user JSON object. */
    static const char schema_text[] =
        "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},"
        "\"required\":[\"ok\"],\"additionalProperties\":false}";
    struct rf_json_doc sdoc = {0};
    RF_REQUIRE(rf_json_parse(schema_text, sizeof schema_text - 1, &sdoc, nullptr, 0));
    struct rf_constraint *jc = nullptr;
    RF_REQUIRE(rf_constraint_create_json(&tv.idx, &msp, SP_MUSE_EOT, false, sdoc.root, false, &jc,
                                         err, sizeof err));
    RF_CHECK(feed_ascii(jc, " to=self"));
    RF_CHECK(token_allowed(jc, SP_MUSE_MSG));
    rf_constraint_accept(jc, SP_MUSE_MSG);
    RF_CHECK(token_allowed(jc, tok_of_char('x'))); /* free thinking */
    rf_constraint_accept(jc, SP_MUSE_EOM);
    RF_CHECK(token_allowed(jc, SP_MUSE_START));
    rf_constraint_accept(jc, SP_MUSE_START);
    RF_CHECK(feed_ascii(jc, "assistant to=user"));
    RF_CHECK(token_allowed(jc, SP_MUSE_MSG));
    rf_constraint_accept(jc, SP_MUSE_MSG);
    RF_CHECK(feed_ascii(jc, "{\"ok\":true}"));
    RF_CHECK(token_allowed(jc, SP_MUSE_EOT));
    rf_constraint_free(jc);
    rf_json_free(&sdoc);

    /* 2. ATEM XML tool_choice=required with strict schema + round-trip through muse parser. */
    static const char req_text[] =
        "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
        "\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}},"
        "\"required\":[\"city\",\"days\"],\"additionalProperties\":false}}}]}";
    struct rf_json_doc rdoc = {0};
    RF_REQUIRE(rf_json_parse(req_text, sizeof req_text - 1, &rdoc, nullptr, 0));
    const struct rf_json *tools = rf_json_get(rdoc.root, "tools");
    struct rf_constraint *tc = nullptr;
    RF_REQUIRE(rf_constraint_create_tool(&tv.idx, &msp, SP_MUSE_EOT, false, tools, "get_weather",
                                         11, &tc, err, sizeof err));
    RF_CHECK(feed_ascii(tc, " to=get_weather"));
    RF_CHECK(token_allowed(tc, SP_MUSE_MSG));
    rf_constraint_accept(tc, SP_MUSE_MSG);
    RF_CHECK(feed_ascii(tc, "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"));
    /* Cannot close invoke before required params. */
    RF_CHECK(feed_ascii(tc, "<"));
    RF_CHECK(!token_allowed(tc, tok_of_char('/')));
    RF_CHECK(feed_ascii(tc, "atem:parameter name=\"city\">Oslo</atem:parameter>\n"));
    RF_CHECK(feed_ascii(tc, "<atem:parameter name=\"days\">3</atem:parameter>\n"));
    RF_CHECK(feed_ascii(tc, "</atem:invoke>\n</atem:function_calls>"));
    RF_CHECK(token_allowed(tc, SP_MUSE_EOT));
    RF_CHECK(token_allowed(tc, SP_MUSE_EOM));
    rf_constraint_free(tc);
    rf_json_free(&rdoc);
    rf_vocab_index_free(&tv.idx);
}

/*
 * Constrained decoding chat-format wrappers, token logit masking, and state transitions
 * (rf_chat_constraint.h). Vocabulary indexing and schema IR live in
 * rf_chat_constraint_schema.c; JSON and XML/ATEM byte NFAs live in rf_chat_constraint_nfa.c.
 */
#include "rf_chat_constraint.h"
#include "rf_chat_constraint_internal.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_json.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- chat wrapper & tool choice */

enum wrap_mode : uint8_t {
    MODE_JSON = 0,
    MODE_TOOL,
};

enum wrap_phase : uint8_t {
    WP_THINK = 0,   /* inside thinking block: free until think_end */
    WP_OPEN,        /* waiting to open thinking / content / tool_call */
    WP_INK_HDR,     /* Inkling: after <|message_model|>, expecting content_thinking/text or tool */
    WP_MUSE_HDR,    /* Muse: header (" to=..." or "assistant to=...") before <|message|> */
    WP_MUSE_INVOKE, /* Muse: "<atem:function_calls>\n<atem:invoke name=\"...\">\n" */
    WP_MUSE_NEXT,   /* Muse: after <|eom|>, expecting <|start|> */
    WP_PREFIX,      /* matching required tool-name prefix (one of tools[0..n_tools]) */
    WP_JSON,        /* JSON / JSON-Schema constrained body */
    WP_TOOL_BODY,   /* Qwen4 XML or Muse ATEM tool-call body */
    WP_POST_CALL,   /* tool call finished: allow another tool call or turn-end */
    WP_END,         /* content complete: allow only turn-end / EOS */
};

struct tool_spec {
    char name[MAX_TOOL_NAME];
    size_t name_len;
    uint16_t args_node; /* schema node for arguments (or full Inkling {"name","args"} wrapper) */
};

struct rf_constraint {
    const struct rf_vocab_index *vocab;
    struct rf_chat_specials sp;
    int32_t eos;
    enum wrap_mode mode;
    enum wrap_phase phase;
    bool saw_think;

    struct schema_prog prog;
    uint16_t root_node;
    struct jfrontier jf;
    struct qxml_state qxml;

    struct tool_spec tools[MAX_TOOLS];
    size_t n_tools;
    char prefix_buf[MAX_TOOL_NAME + 64];
    size_t prefix_len;
    size_t active_tool; /* index in tools[] once prefix matched */
    bool muse_need_role;
};

static const int32_t *turn_ends_of(const struct rf_chat_specials *sp)
{
    switch (sp->format) {
    case RF_CHAT_QWEN4:
        return sp->qwen4.turn_ends;
    case RF_CHAT_NEMOCHONK:
        return sp->nemochonk.turn_ends;
    case RF_CHAT_MUSE:
        return sp->muse.turn_ends;
    case RF_CHAT_INKLING:
        break;
    }
    return nullptr;
}

static int32_t open_call_token(const struct rf_chat_specials *sp)
{
    switch (sp->format) {
    case RF_CHAT_INKLING:
        return sp->inkling.header;
    case RF_CHAT_QWEN4:
        return sp->qwen4.call;
    case RF_CHAT_NEMOCHONK:
        return sp->nemochonk.call;
    case RF_CHAT_MUSE:
        return -1;
    }
    return -1;
}

static bool is_turn_end(const struct rf_constraint *c, int32_t id)
{
    if (id == c->eos) {
        return true;
    }
    if (c->sp.format == RF_CHAT_INKLING) {
        return id == c->sp.inkling.eos;
    }
    const int32_t *ends = turn_ends_of(&c->sp);
    for (size_t i = 0; ends != nullptr && i < 3; i++) {
        if (ends[i] >= 0 && id == ends[i]) {
            return true;
        }
    }
    return false;
}

static void start_json_node(struct rf_constraint *c, uint16_t node)
{
    c->jf.n = 0;
    struct jstate init = {.cur_node = node, .phase = JP_VALUE};
    rf_cc_expand_value(&c->prog, &init, &c->jf);
    c->phase = WP_JSON;
}

/* Format-specific prefix string expected for tool `t` in WP_PREFIX:
 * - Qwen4:     "\n<function=" + name + ">\n" (or "<function=" + name + ">\n")
 * - Inkling:   name (followed by special token <|content_invoke_tool_json|>)
 * - NemoChonk: name (followed by special token [ARGS]) */
static size_t format_tool_prefix(enum rf_chat_format fmt, const struct tool_spec *t, char *out,
                                 size_t out_size)
{
    if (fmt == RF_CHAT_QWEN4) {
        static const char pre[] = "\n<function=";
        static const char post[] = ">\n";
        const size_t pre_len = sizeof pre - 1;
        const size_t post_len = sizeof post - 1;
        if (out_size <= pre_len + post_len) {
            if (out_size > 0) {
                out[0] = '\0';
            }
            return 0;
        }
        const size_t max_name = out_size - 1 - pre_len - post_len;
        const size_t n = t->name_len < max_name ? t->name_len : max_name;
        memcpy(out, pre, pre_len);
        memcpy(out + pre_len, t->name, n);
        memcpy(out + pre_len + n, post, post_len);
        const size_t total = pre_len + n + post_len;
        out[total] = '\0';
        return total;
    }
    const size_t n = t->name_len < out_size - 1 ? t->name_len : out_size - 1;
    memcpy(out, t->name, n);
    out[n] = '\0';
    return n;
}

/* Checks whether appending bytes[0..n) to c->prefix_buf matches a prefix of at least one tool.
 * If exact_tool != nullptr and it completes a tool prefix exactly, sets *exact_tool. */
static bool prefix_matches_any(const struct rf_constraint *c, const char *s, size_t n,
                               size_t *exact_tool)
{
    if (exact_tool != nullptr) {
        *exact_tool = SIZE_MAX;
    }
    const size_t total = c->prefix_len + n;
    if (total >= sizeof c->prefix_buf) {
        return false;
    }
    char cand[MAX_TOOL_NAME + 32];
    memcpy(cand, c->prefix_buf, c->prefix_len);
    memcpy(cand + c->prefix_len, s, n);
    bool any = false;
    for (size_t i = 0; i < c->n_tools; i++) {
        char want[MAX_TOOL_NAME + 32];
        const size_t wlen = format_tool_prefix(c->sp.format, &c->tools[i], want, sizeof want);
        if (total <= wlen && memcmp(want, cand, total) == 0) {
            any = true;
            if (total == wlen && exact_tool != nullptr) {
                *exact_tool = i;
            }
        }
    }
    return any;
}

static bool prefix_is_complete(const struct rf_constraint *c, size_t *tool_out)
{
    return prefix_matches_any(c, "", 0, tool_out) && *tool_out != SIZE_MAX;
}

/* Builds Inkling's {"name":"<name>","args":<params>} schema wrapper node. */
static uint16_t build_inkling_tool_schema(struct compile_ctx *cc, const char *name, size_t name_len,
                                          uint16_t params_node)
{
    struct rf_buf lit = {0};
    rf_json_write_string(&lit, name, name_len);
    const uint16_t name_node = rf_cc_alloc_node(cc, SC_LITERAL);
    if (cc->ok) {
        cc->prog->nodes[name_node].lit_off = rf_cc_intern_bytes(cc, rf_buf_str(&lit), lit.length);
        cc->prog->nodes[name_node].lit_len = (uint32_t)lit.length;
    }
    rf_buf_free(&lit);
    const uint16_t obj = rf_cc_alloc_node(cc, SC_OBJECT);
    if (!cc->ok || cc->prog->n_props + 2 > MAX_PROPS) {
        rf_cc_cfail(cc, "too many properties in tool schema");
        return 0;
    }
    const uint16_t pstart = cc->prog->n_props;
    cc->prog->props[cc->prog->n_props++] = (struct schema_prop){
        .name_off = rf_cc_intern_bytes(cc, "name", 4), .name_len = 4, .node = name_node};
    cc->prog->props[cc->prog->n_props++] = (struct schema_prop){
        .name_off = rf_cc_intern_bytes(cc, "args", 4), .name_len = 4, .node = params_node};
    struct schema_node *nd = &cc->prog->nodes[obj];
    nd->prop_start = pstart;
    nd->prop_count = 2;
    nd->addl_node = -1;
    nd->req_mask = 3ULL; /* both "name" and "args" required */
    return obj;
}

static enum wrap_phase initial_phase(const struct rf_chat_specials *sp, enum wrap_mode mode,
                                     bool starts_in_think)
{
    if (sp->format == RF_CHAT_MUSE) {
        return WP_MUSE_HDR;
    }
    if (starts_in_think) {
        return WP_THINK;
    }
    if (sp->format == RF_CHAT_INKLING) {
        return WP_OPEN;
    }
    if (sp->format == RF_CHAT_NEMOCHONK) {
        return WP_OPEN;
    }
    return mode == MODE_JSON ? WP_JSON : WP_OPEN;
}

bool rf_constraint_create_json(const struct rf_vocab_index *vocab,
                               const struct rf_chat_specials *sp, int32_t eos, bool starts_in_think,
                               const struct rf_json *schema, bool strict_default,
                               struct rf_constraint **out, char *error, size_t error_size)
{
    struct rf_constraint *c = calloc(1, sizeof *c);
    if (c == nullptr) {
        rf_cc_write_error(error, error_size, "out of memory");
        return false;
    }
    c->vocab = vocab;
    c->sp = *sp;
    c->eos = eos;
    c->mode = MODE_JSON;
    c->prog.n_nodes = 1; /* node 0 = SC_ANY */
    struct compile_ctx cc = {.prog = &c->prog,
                             .root = schema,
                             .strict_default = strict_default,
                             .error = error,
                             .error_size = error_size,
                             .ok = true};
    if (schema == nullptr) {
        c->root_node = rf_cc_alloc_node(&cc, SC_OBJECT);
        if (cc.ok) {
            c->prog.nodes[c->root_node].addl_node = 0; /* any JSON object */
        }
    } else {
        c->root_node = rf_cc_compile_schema(&cc, schema);
    }
    if (!cc.ok) {
        rf_constraint_free(c);
        return false;
    }
    c->phase = initial_phase(sp, MODE_JSON, starts_in_think);
    if (c->phase == WP_JSON) {
        start_json_node(c, c->root_node);
    }
    *out = c;
    return true;
}

static void add_tool_entry(struct rf_constraint *c, struct compile_ctx *cc, const struct rf_json *t,
                           const char *forced_name, size_t forced_len)
{
    const struct rf_json *fn = rf_json_get(t, "function");
    const struct rf_json *holder = fn != nullptr && fn->type == RF_JSON_OBJECT ? fn : t;
    const struct rf_json *name = rf_json_get(holder, "name");
    if (name == nullptr || name->type != RF_JSON_STRING || name->length == 0 ||
        name->length >= MAX_TOOL_NAME) {
        return;
    }
    if (forced_name != nullptr &&
        (name->length != forced_len || memcmp(name->text, forced_name, forced_len) != 0)) {
        return;
    }
    const struct rf_json *params = rf_json_get(holder, "parameters");
    const struct rf_json *strict = rf_json_get(holder, "strict");
    const bool prev_strict = cc->strict_default;
    cc->strict_default = strict != nullptr && strict->type == RF_JSON_TRUE;
    cc->root = params;
    uint16_t args_node = 0;
    if (params != nullptr && params->type == RF_JSON_OBJECT) {
        args_node = rf_cc_compile_schema(cc, params);
    } else {
        args_node = rf_cc_alloc_node(cc, SC_OBJECT);
    }
    cc->strict_default = prev_strict;
    if (c->sp.format == RF_CHAT_INKLING && cc->ok) {
        args_node = build_inkling_tool_schema(cc, name->text, name->length, args_node);
    }
    struct tool_spec *ts = &c->tools[c->n_tools++];
    memcpy(ts->name, name->text, name->length);
    ts->name[name->length] = '\0';
    ts->name_len = name->length;
    ts->args_node = args_node;
}

bool rf_constraint_create_tool(const struct rf_vocab_index *vocab,
                               const struct rf_chat_specials *sp, int32_t eos, bool starts_in_think,
                               const struct rf_json *tools, const char *forced_name,
                               size_t forced_len, struct rf_constraint **out, char *error,
                               size_t error_size)
{
    if (tools == nullptr || tools->type != RF_JSON_ARRAY || tools->count == 0) {
        rf_cc_write_error(error, error_size, "tool_choice requires a non-empty tools array");
        return false;
    }
    struct rf_constraint *c = calloc(1, sizeof *c);
    if (c == nullptr) {
        rf_cc_write_error(error, error_size, "out of memory");
        return false;
    }
    c->vocab = vocab;
    c->sp = *sp;
    c->eos = eos;
    c->mode = MODE_TOOL;
    c->prog.n_nodes = 1; /* node 0 = SC_ANY */
    struct compile_ctx cc = {
        .prog = &c->prog, .error = error, .error_size = error_size, .ok = true};
    for (const struct rf_json *t = tools->first; t != nullptr && cc.ok && c->n_tools < MAX_TOOLS;
         t = t->next) {
        add_tool_entry(c, &cc, t, forced_name, forced_len);
    }
    if (!cc.ok) {
        rf_constraint_free(c);
        return false;
    }
    if (c->n_tools == 0) {
        rf_cc_write_error(error, error_size,
                          forced_name != nullptr ? "tool_choice names a tool not in tools"
                                                 : "tools contains no valid functions");
        rf_constraint_free(c);
        return false;
    }
    c->phase = initial_phase(sp, MODE_TOOL, starts_in_think);
    *out = c;
    return true;
}

void rf_constraint_free(struct rf_constraint *c)
{
    if (c == nullptr) {
        return;
    }
    rf_buf_free(&c->prog.strings);
    free(c);
}

/* ---------------------------------------------------------------- masking */

static bool special_allowed_in_open(const struct rf_constraint *c, int32_t id)
{
    if (c->sp.format == RF_CHAT_INKLING) {
        return id == c->sp.inkling.header;
    }
    if (c->sp.format == RF_CHAT_NEMOCHONK) {
        if (!c->saw_think && id == c->sp.nemochonk.think) {
            return true;
        }
        return c->mode == MODE_TOOL && id == c->sp.nemochonk.call;
    }
    /* Qwen4 */
    return c->mode == MODE_TOOL && id == c->sp.qwen4.call;
}

static bool special_allowed_in_json(const struct rf_constraint *c, int32_t id)
{
    if (!rf_cc_frontier_can_finish(&c->jf)) {
        return false;
    }
    if (c->sp.format == RF_CHAT_INKLING) {
        return id == c->sp.inkling.end;
    }
    if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_TOOL && id == c->sp.nemochonk.call) {
        return true;
    }
    return is_turn_end(c, id);
}

static void mask_json_phase(const struct rf_constraint *c, float *logits, bool allow_open_special)
{
    const struct rf_vocab_index *v = c->vocab;
    uint64_t fb[4];
    rf_cc_frontier_first_bytes(&c->prog, &c->jf, fb);
    const bool pure_str = rf_cc_frontier_in_pure_str(&c->jf);
    uint32_t allowed = 0;
    for (uint32_t id = 0; id < v->n_vocab; id++) {
        const uint8_t fl = v->flags[id];
        bool ok = false;
        if ((fl & TOK_SPECIAL) != 0) {
            ok = (allow_open_special && special_allowed_in_open(c, (int32_t)id)) ||
                 special_allowed_in_json(c, (int32_t)id);
        } else if (pure_str && (fl & TOK_STR_SAFE) != 0) {
            ok = true;
        } else {
            const uint32_t start = v->offsets[id];
            const uint32_t len = v->offsets[id + 1] - start;
            if (len > 0 && rf_cc_bit_test(fb, (unsigned char)v->bytes[start])) {
                ok = rf_cc_frontier_step_bytes(&c->prog, &c->jf, v->bytes + start, len, nullptr);
            }
        }
        if (ok) {
            allowed++;
        } else {
            logits[id] = -INFINITY;
        }
    }
    (void)allowed;
}

static void mask_prefix_phase(const struct rf_constraint *c, float *logits)
{
    const struct rf_vocab_index *v = c->vocab;
    size_t done_tool = SIZE_MAX;
    const bool ready = prefix_is_complete(c, &done_tool);
    int32_t sep = -1;
    if (c->sp.format == RF_CHAT_INKLING) {
        sep = c->sp.inkling.tool;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK) {
        sep = c->sp.nemochonk.args;
    }
    uint64_t fb[4] = {0};
    for (size_t i = 0; i < c->n_tools; i++) {
        char want[MAX_TOOL_NAME + 32];
        const size_t wlen = format_tool_prefix(c->sp.format, &c->tools[i], want, sizeof want);
        if (c->prefix_len < wlen && memcmp(want, c->prefix_buf, c->prefix_len) == 0) {
            rf_cc_bit_set(fb, (unsigned char)want[c->prefix_len]);
        }
    }
    for (uint32_t id = 0; id < v->n_vocab; id++) {
        const uint8_t fl = v->flags[id];
        bool ok = false;
        if ((fl & TOK_SPECIAL) != 0) {
            ok = ready && sep >= 0 && (int32_t)id == sep;
        } else {
            const uint32_t start = v->offsets[id];
            const uint32_t len = v->offsets[id + 1] - start;
            if (len > 0 && rf_cc_bit_test(fb, (unsigned char)v->bytes[start])) {
                ok = prefix_matches_any(c, v->bytes + start, len, nullptr);
            }
        }
        if (!ok) {
            logits[id] = -INFINITY;
        }
    }
}

static void mask_special_only(const struct rf_constraint *c, float *logits, const int32_t *ids,
                              size_t n_ids, bool allow_ws)
{
    const struct rf_vocab_index *v = c->vocab;
    for (uint32_t id = 0; id < v->n_vocab; id++) {
        bool ok = allow_ws && (v->flags[id] & TOK_WS) != 0;
        for (size_t i = 0; !ok && i < n_ids; i++) {
            if (ids[i] >= 0 && (int32_t)id == ids[i]) {
                ok = true;
            }
        }
        if (!ok) {
            logits[id] = -INFINITY;
        }
    }
}

static bool any_finite(const float *logits, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        if (isfinite(logits[i])) {
            return true;
        }
    }
    return false;
}

static uint32_t argmax_logit(const float *logits, uint32_t n)
{
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

static void mask_open_phase(const struct rf_constraint *c, float *logits)
{
    if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_JSON) {
        struct rf_constraint tmp = *c;
        start_json_node(&tmp, c->root_node);
        mask_json_phase(&tmp, logits, true);
        return;
    }
    const int32_t allow[2] = {
        open_call_token(&c->sp),
        c->sp.format == RF_CHAT_NEMOCHONK && !c->saw_think ? c->sp.nemochonk.think : -1};
    mask_special_only(c, logits, allow, 2, c->sp.format == RF_CHAT_QWEN4);
}

static void mask_ink_hdr_phase(const struct rf_constraint *c, float *logits)
{
    if (c->mode == MODE_JSON) {
        const int32_t allow[2] = {c->sp.inkling.text, !c->saw_think ? c->sp.inkling.thinking : -1};
        mask_special_only(c, logits, allow, 2, false);
        return;
    }
    const bool allow_think = !c->saw_think && c->sp.inkling.thinking >= 0 &&
                             (uint32_t)c->sp.inkling.thinking < c->vocab->n_vocab;
    const float think_logit = allow_think ? logits[c->sp.inkling.thinking] : -INFINITY;
    mask_prefix_phase(c, logits);
    if (allow_think) {
        logits[c->sp.inkling.thinking] = think_logit;
    }
}

static void start_qxml_tool(struct rf_constraint *c, uint16_t args_node, bool atem)
{
    rf_cc_qxml_start(&c->prog, args_node, atem, &c->qxml);
    c->phase = WP_TOOL_BODY;
}

static bool match_role_target(const char *role, size_t rlen, const char *target, size_t tlen,
                              const char *cand, size_t total, bool *exact)
{
    char want[MAX_TOOL_NAME + 64];
    const size_t wlen = rlen + tlen;
    if (wlen >= sizeof want || total > wlen) {
        return false;
    }
    memcpy(want, role, rlen);
    memcpy(want + rlen, target, tlen);
    if (memcmp(want, cand, total) != 0) {
        return false;
    }
    if (total == wlen && exact != nullptr) {
        *exact = true;
    }
    return true;
}

/* Muse header matching: matches " to=self" (if !saw_think), " to=user" (MODE_JSON), or
 * " to=<tool>" (MODE_TOOL), prefixed by "assistant" when c->muse_need_role is true. */
static bool muse_hdr_matches(const struct rf_constraint *c, const char *s, size_t n,
                             bool *exact_think, bool *exact_user, size_t *exact_tool)
{
    if (exact_think != nullptr) {
        *exact_think = false;
    }
    if (exact_user != nullptr) {
        *exact_user = false;
    }
    if (exact_tool != nullptr) {
        *exact_tool = SIZE_MAX;
    }
    const size_t total = c->prefix_len + n;
    if (total >= sizeof c->prefix_buf) {
        return false;
    }
    char cand[sizeof c->prefix_buf];
    memcpy(cand, c->prefix_buf, c->prefix_len);
    memcpy(cand + c->prefix_len, s, n);

    const char *role = c->muse_need_role ? "assistant to=" : " to=";
    const size_t rlen = strlen(role);
    bool any = !c->saw_think && match_role_target(role, rlen, "self", 4, cand, total, exact_think);

    if (c->mode == MODE_JSON) {
        if (match_role_target(role, rlen, "user", 4, cand, total, exact_user)) {
            any = true;
        }
        return any;
    }
    for (size_t i = 0; i < c->n_tools; i++) {
        bool hit = false;
        if (match_role_target(role, rlen, c->tools[i].name, c->tools[i].name_len, cand, total,
                              &hit)) {
            any = true;
            if (hit && exact_tool != nullptr) {
                *exact_tool = i;
            }
        }
    }
    return any;
}

static size_t format_muse_invoke(const struct tool_spec *t, char *out, size_t cap)
{
    static const char p1[] = "<atem:function_calls>\n<atem:invoke name=\"";
    static const char p2[] = "\">\n";
    const size_t l1 = sizeof p1 - 1;
    const size_t l2 = sizeof p2 - 1;
    if (l1 + t->name_len + l2 >= cap) {
        return 0;
    }
    memcpy(out, p1, l1);
    memcpy(out + l1, t->name, t->name_len);
    memcpy(out + l1 + t->name_len, p2, l2);
    out[l1 + t->name_len + l2] = '\0';
    return l1 + t->name_len + l2;
}

static void mask_muse_hdr_phase(const struct rf_constraint *c, float *logits)
{
    const struct rf_vocab_index *v = c->vocab;
    bool ex_think = false;
    bool ex_user = false;
    size_t ex_tool = SIZE_MAX;
    (void)muse_hdr_matches(c, "", 0, &ex_think, &ex_user, &ex_tool);
    const bool ready = ex_think || ex_user || ex_tool != SIZE_MAX;

    for (uint32_t id = 0; id < v->n_vocab; id++) {
        const uint8_t fl = v->flags[id];
        bool ok = false;
        if ((fl & TOK_SPECIAL) != 0) {
            ok = ready && (int32_t)id == c->sp.muse.message;
        } else {
            const uint32_t start = v->offsets[id];
            const uint32_t len = v->offsets[id + 1] - start;
            if (len > 0) {
                ok = muse_hdr_matches(c, v->bytes + start, len, nullptr, nullptr, nullptr);
            }
        }
        if (!ok) {
            logits[id] = -INFINITY;
        }
    }
}

static void mask_muse_invoke_phase(const struct rf_constraint *c, float *logits)
{
    const struct rf_vocab_index *v = c->vocab;
    char want[sizeof c->prefix_buf];
    const size_t wlen = format_muse_invoke(&c->tools[c->active_tool], want, sizeof want);
    for (uint32_t id = 0; id < v->n_vocab; id++) {
        const uint8_t fl = v->flags[id];
        bool ok = false;
        if ((fl & TOK_SPECIAL) == 0) {
            const uint32_t start = v->offsets[id];
            const uint32_t len = v->offsets[id + 1] - start;
            if (len > 0 && c->prefix_len + len <= wlen &&
                memcmp(want + c->prefix_len, v->bytes + start, len) == 0) {
                ok = true;
            }
        }
        if (!ok) {
            logits[id] = -INFINITY;
        }
    }
}

static bool tool_body_token_ok(const struct rf_constraint *c, const struct qxml_state *q,
                               const uint64_t fb[4], bool free_str, bool json_str, uint32_t id)
{
    const struct rf_vocab_index *v = c->vocab;
    const uint8_t fl = v->flags[id];
    if ((fl & TOK_SPECIAL) != 0) {
        if (q->phase != QX_DONE) {
            return false;
        }
        return q->atem ? ((int32_t)id == c->sp.muse.eom || is_turn_end(c, (int32_t)id))
                       : (int32_t)id == c->sp.qwen4.call_end;
    }
    if ((free_str && (fl & TOK_XML_SAFE) != 0) || (json_str && (fl & TOK_STR_SAFE) != 0)) {
        return true;
    }
    const uint32_t start = v->offsets[id];
    const uint32_t len = v->offsets[id + 1] - start;
    if (len == 0 || (!free_str && !rf_cc_bit_test(fb, (unsigned char)v->bytes[start]))) {
        return false;
    }
    return rf_cc_qxml_step_bytes(&c->prog, q, v->bytes + start, len, nullptr);
}

static void mask_tool_body_phase(const struct rf_constraint *c, float *logits)
{
    const struct rf_vocab_index *v = c->vocab;
    const struct qxml_state *q = &c->qxml;
    const bool free_str = q->phase == QX_STR_VAL && q->tag_pos == 0;
    const bool json_str = q->phase == QX_JSON_VAL && rf_cc_frontier_in_pure_str(&q->jf);
    uint64_t fb[4];
    if (!free_str) {
        rf_cc_qxml_first_bytes(&c->prog, q, fb);
    }
    for (uint32_t id = 0; id < v->n_vocab; id++) {
        if (!tool_body_token_ok(c, q, fb, free_str, json_str, id)) {
            logits[id] = -INFINITY;
        }
    }
}

void rf_constraint_mask(const struct rf_constraint *c, float *logits)
{
    if (c == nullptr || logits == nullptr || c->phase == WP_THINK) {
        return;
    }
    const uint32_t best_id = argmax_logit(logits, c->vocab->n_vocab);
    const float best_val = logits[best_id];
    switch (c->phase) {
    case WP_THINK:
        return;
    case WP_OPEN:
        mask_open_phase(c, logits);
        break;
    case WP_INK_HDR:
        mask_ink_hdr_phase(c, logits);
        break;
    case WP_MUSE_HDR:
        mask_muse_hdr_phase(c, logits);
        break;
    case WP_MUSE_INVOKE:
        mask_muse_invoke_phase(c, logits);
        break;
    case WP_MUSE_NEXT: {
        const int32_t allow[1] = {c->sp.muse.start};
        mask_special_only(c, logits, allow, 1, false);
        break;
    }
    case WP_PREFIX:
        mask_prefix_phase(c, logits);
        break;
    case WP_JSON:
        mask_json_phase(c, logits, false);
        break;
    case WP_TOOL_BODY:
        mask_tool_body_phase(c, logits);
        break;
    case WP_POST_CALL: {
        const int32_t *ends = turn_ends_of(&c->sp);
        const int32_t allow[5] = {c->eos, open_call_token(&c->sp),
                                  ends != nullptr ? ends[0] : c->sp.inkling.eos,
                                  ends != nullptr ? ends[1] : -1, ends != nullptr ? ends[2] : -1};
        mask_special_only(c, logits, allow, 5, c->sp.format == RF_CHAT_QWEN4);
        break;
    }
    case WP_END: {
        const int32_t *ends = turn_ends_of(&c->sp);
        const int32_t allow[4] = {c->eos, ends != nullptr ? ends[0] : c->sp.inkling.eos,
                                  ends != nullptr ? ends[1] : -1, ends != nullptr ? ends[2] : -1};
        mask_special_only(c, logits, allow, 4, false);
        break;
    }
    }
    if (!any_finite(logits, c->vocab->n_vocab)) {
        logits[best_id] = best_val;
    }
}

/* ---------------------------------------------------------------- state transitions */

static void accept_prefix_token(struct rf_constraint *c, int32_t token)
{
    const struct rf_vocab_index *v = c->vocab;
    if ((v->flags[token] & TOK_SPECIAL) != 0) {
        size_t ti = SIZE_MAX;
        if (prefix_is_complete(c, &ti)) {
            c->active_tool = ti;
            start_json_node(c, c->tools[ti].args_node);
        }
        return;
    }
    const uint32_t start = v->offsets[token];
    const uint32_t len = v->offsets[token + 1] - start;
    size_t exact = SIZE_MAX;
    if (prefix_matches_any(c, v->bytes + start, len, &exact)) {
        memcpy(c->prefix_buf + c->prefix_len, v->bytes + start, len);
        c->prefix_len += len;
        if (c->sp.format == RF_CHAT_QWEN4 && exact != SIZE_MAX) {
            c->active_tool = exact;
            start_qxml_tool(c, c->tools[exact].args_node, false);
        }
    }
}

static void accept_think(struct rf_constraint *c, int32_t token)
{
    if (c->sp.format == RF_CHAT_MUSE) {
        if (token == c->sp.muse.eom) {
            c->saw_think = true;
            c->phase = WP_MUSE_NEXT;
        }
        return;
    }
    int32_t end_tok = c->sp.nemochonk.think_end;
    if (c->sp.format == RF_CHAT_INKLING) {
        end_tok = c->sp.inkling.end;
    } else if (c->sp.format == RF_CHAT_QWEN4) {
        end_tok = c->sp.qwen4.think_end;
    }
    if (token != end_tok) {
        return;
    }
    c->saw_think = true;
    if (c->sp.format == RF_CHAT_INKLING || c->mode == MODE_TOOL) {
        c->phase = WP_OPEN;
    } else {
        start_json_node(c, c->root_node);
    }
}

static void accept_muse_hdr(struct rf_constraint *c, int32_t token, bool is_spec)
{
    if (is_spec) {
        if (token != c->sp.muse.message) {
            return;
        }
        bool ex_think = false;
        bool ex_user = false;
        size_t ex_tool = SIZE_MAX;
        (void)muse_hdr_matches(c, "", 0, &ex_think, &ex_user, &ex_tool);
        c->prefix_len = 0;
        if (ex_think) {
            c->phase = WP_THINK;
        } else if (ex_user) {
            start_json_node(c, c->root_node);
        } else if (ex_tool != SIZE_MAX) {
            c->active_tool = ex_tool;
            c->phase = WP_MUSE_INVOKE;
        }
        return;
    }
    const struct rf_vocab_index *v = c->vocab;
    const uint32_t start = v->offsets[token];
    const uint32_t len = v->offsets[token + 1] - start;
    if (muse_hdr_matches(c, v->bytes + start, len, nullptr, nullptr, nullptr)) {
        memcpy(c->prefix_buf + c->prefix_len, v->bytes + start, len);
        c->prefix_len += len;
    }
}

static void accept_muse_invoke(struct rf_constraint *c, int32_t token, bool is_spec)
{
    if (is_spec) {
        return;
    }
    const struct rf_vocab_index *v = c->vocab;
    const uint32_t start = v->offsets[token];
    const uint32_t len = v->offsets[token + 1] - start;
    char want[sizeof c->prefix_buf];
    const size_t wlen = format_muse_invoke(&c->tools[c->active_tool], want, sizeof want);
    if (c->prefix_len + len <= wlen && memcmp(want + c->prefix_len, v->bytes + start, len) == 0) {
        memcpy(c->prefix_buf + c->prefix_len, v->bytes + start, len);
        c->prefix_len += len;
        if (c->prefix_len == wlen) {
            c->prefix_len = 0;
            start_qxml_tool(c, c->tools[c->active_tool].args_node, true);
        }
    }
}

static void accept_open(struct rf_constraint *c, int32_t token, bool is_spec)
{
    if (c->sp.format == RF_CHAT_INKLING && token == c->sp.inkling.header) {
        c->phase = WP_INK_HDR;
        c->prefix_len = 0;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && token == c->sp.nemochonk.think) {
        c->phase = WP_THINK;
    } else if (c->mode == MODE_TOOL && token == open_call_token(&c->sp)) {
        c->phase = WP_PREFIX;
        c->prefix_len = 0;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_JSON && !is_spec) {
        start_json_node(c, c->root_node);
        const struct rf_vocab_index *v = c->vocab;
        const uint32_t st = v->offsets[token];
        (void)rf_cc_frontier_step_bytes(&c->prog, &c->jf, v->bytes + st, v->offsets[token + 1] - st,
                                        &c->jf);
    }
}

static void accept_json(struct rf_constraint *c, int32_t token, bool is_spec)
{
    if (!is_spec) {
        const struct rf_vocab_index *v = c->vocab;
        const uint32_t st = v->offsets[token];
        (void)rf_cc_frontier_step_bytes(&c->prog, &c->jf, v->bytes + st, v->offsets[token + 1] - st,
                                        &c->jf);
        return;
    }
    if (c->sp.format == RF_CHAT_INKLING && token == c->sp.inkling.end) {
        c->phase = c->mode == MODE_TOOL ? WP_POST_CALL : WP_END;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_TOOL &&
               token == c->sp.nemochonk.call) {
        c->phase = WP_PREFIX;
        c->prefix_len = 0;
    } else {
        c->phase = WP_END;
    }
}

static void accept_post_call(struct rf_constraint *c, int32_t token)
{
    if (token == open_call_token(&c->sp)) {
        c->phase = WP_PREFIX;
        c->prefix_len = 0;
    } else if (is_turn_end(c, token)) {
        c->phase = WP_END;
    }
}

void rf_constraint_accept(struct rf_constraint *c, int32_t token)
{
    if (c == nullptr || token < 0 || (uint32_t)token >= c->vocab->n_vocab) {
        return;
    }
    const bool is_spec = (c->vocab->flags[token] & TOK_SPECIAL) != 0;
    switch (c->phase) {
    case WP_THINK:
        accept_think(c, token);
        break;
    case WP_OPEN:
        accept_open(c, token, is_spec);
        break;
    case WP_INK_HDR:
        if (token == c->sp.inkling.thinking) {
            c->phase = WP_THINK;
        } else if (c->mode == MODE_JSON && token == c->sp.inkling.text) {
            start_json_node(c, c->root_node);
        } else if (c->mode == MODE_TOOL) {
            c->phase = WP_PREFIX;
            c->prefix_len = 0;
            accept_prefix_token(c, token);
        }
        break;
    case WP_MUSE_HDR:
        accept_muse_hdr(c, token, is_spec);
        break;
    case WP_MUSE_INVOKE:
        accept_muse_invoke(c, token, is_spec);
        break;
    case WP_MUSE_NEXT:
        if (token == c->sp.muse.start) {
            c->muse_need_role = true;
            c->prefix_len = 0;
            c->phase = WP_MUSE_HDR;
        }
        break;
    case WP_PREFIX:
        accept_prefix_token(c, token);
        break;
    case WP_JSON:
        accept_json(c, token, is_spec);
        break;
    case WP_TOOL_BODY:
        if (is_spec) {
            if (c->qxml.atem) {
                if (token == c->sp.muse.eom) {
                    c->saw_think = true;
                    c->phase = WP_MUSE_NEXT;
                } else if (is_turn_end(c, token)) {
                    c->phase = WP_END;
                }
            } else if (token == c->sp.qwen4.call_end) {
                c->phase = WP_POST_CALL;
            }
        } else {
            const struct rf_vocab_index *v = c->vocab;
            const uint32_t st = v->offsets[token];
            (void)rf_cc_qxml_step_bytes(&c->prog, &c->qxml, v->bytes + st,
                                        v->offsets[token + 1] - st, &c->qxml);
        }
        break;
    case WP_POST_CALL:
        accept_post_call(c, token);
        break;
    case WP_END:
        break;
    }
}

#ifndef RF_CHAT_CONSTRAINT_INTERNAL_H
#define RF_CHAT_CONSTRAINT_INTERNAL_H

/*
 * Shared IR, NFA state, and cross-TU helpers for the constrained decoding automaton
 * (rf_chat_constraint_schema.c, rf_chat_constraint_nfa.c, rf_chat_constraint.c).
 * Not part of the public API: include rf_chat_constraint.h.
 */

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_chat_constraint.h"
#include "rf_json.h"

#include <stddef.h>
#include <stdint.h>

enum : uint8_t {
    TOK_SPECIAL = 1U << 0,
    TOK_STR_SAFE = 1U << 1, /* non-empty, no '"', no '\\', no byte < 0x20 */
    TOK_WS = 1U << 2,       /* non-empty, every byte is JSON whitespace */
    TOK_XML_SAFE = 1U << 3, /* non-empty, no '<' */
};

enum {
    MAX_NODES = 256,
    MAX_PROPS = 512,
    MAX_CHILDREN = 256,
    MAX_DEFS = 64,
    MAX_TOOLS = 64,
    MAX_TOOL_NAME = 96,
    J_MAX_DEPTH = 16,
    J_MAX_FRONTIER = 16,
    J_MAX_KEY = 96,
};

enum schema_kind : uint8_t {
    SC_ANY = 0,
    SC_OBJECT,
    SC_ARRAY,
    SC_STRING,
    SC_INTEGER,
    SC_NUMBER,
    SC_BOOLEAN,
    SC_NULL,
    SC_LITERAL,
    SC_UNION,
};

struct schema_prop {
    uint32_t name_off;
    uint16_t name_len;
    uint16_t node;
};

struct schema_node {
    enum schema_kind kind;
    uint16_t prop_start;
    uint16_t prop_count;
    int16_t addl_node; /* object: -1 disallowed, 0 any, >0 subschema */
    uint64_t req_mask;
    uint16_t item_node; /* array */
    uint32_t min_items;
    uint32_t max_items;
    uint32_t lit_off; /* SC_LITERAL */
    uint32_t lit_len;
    uint16_t child_start; /* SC_UNION */
    uint16_t child_count;
};

struct schema_prog {
    struct schema_node nodes[MAX_NODES];
    uint16_t n_nodes;
    struct schema_prop props[MAX_PROPS];
    uint16_t n_props;
    uint16_t children[MAX_CHILDREN];
    uint16_t n_children;
    struct rf_buf strings; /* property names and literal JSON values */
};

struct compile_ctx {
    struct schema_prog *prog;
    const struct rf_json *root;
    bool strict_default;
    const char *def_names[MAX_DEFS];
    size_t def_lens[MAX_DEFS];
    uint16_t def_nodes[MAX_DEFS];
    size_t n_defs;
    char *error;
    size_t error_size;
    bool ok;
};

enum jphase : uint8_t {
    JP_DONE = 0,
    JP_VALUE,
    JP_OBJ_FIRST,
    JP_OBJ_KEY,
    JP_OBJ_KEY_ESC,
    JP_OBJ_KEY_U0,
    JP_OBJ_KEY_U1,
    JP_OBJ_KEY_U2,
    JP_OBJ_KEY_U3,
    JP_OBJ_COLON,
    JP_OBJ_COMMA_OR_END,
    JP_ARR_FIRST,
    JP_ARR_COMMA_OR_END,
    JP_STR,
    JP_STR_ESC,
    JP_STR_U0,
    JP_STR_U1,
    JP_STR_U2,
    JP_STR_U3,
    JP_NUM_SIGN,
    JP_NUM_ZERO,
    JP_NUM_INT,
    JP_NUM_DOT,
    JP_NUM_FRAC,
    JP_NUM_EXP_SIGN,
    JP_NUM_EXP_DIGIT,
    JP_NUM_EXP,
    JP_LIT,
};

struct jframe {
    uint16_t node;
    uint8_t is_array;
    uint32_t count;
    uint64_t seen_mask;
};

struct jstate {
    struct jframe stack[J_MAX_DEPTH];
    uint32_t lit_pos;
    uint32_t lit_end;
    uint16_t cur_node;
    uint8_t depth;
    enum jphase phase;
    uint8_t ws_run;   /* consecutive structural whitespace bytes (bounds whitespace loops) */
    uint8_t lit_kind; /* 0: prog->strings, 1: "true", 2: "false", 3: "null" */
    uint8_t key_len;
    char key_buf[J_MAX_KEY];
};

struct jfrontier {
    struct jstate s[J_MAX_FRONTIER];
    uint8_t n;
};

enum qxml_phase : uint8_t {
    QX_NEXT = 0,    /* whitespace, then '<' -> QX_OPEN_TAG */
    QX_OPEN_TAG,    /* matching "<parameter=" / "</function>" or ATEM equivalent after '<' */
    QX_KEY,         /* reading parameter name until '>' (Qwen4) or '"' (Muse ATEM) */
    QX_KEY_GT,      /* Muse ATEM: expecting '>' after closing '"' of parameter name */
    QX_STR_VAL,     /* free raw text until "</parameter>" or "</atem:parameter>" */
    QX_STR_ENUM,    /* unquoted string enum/const literal until closing tag */
    QX_JSON_VAL,    /* JSON schema value in jf until closing tag */
    QX_CLOSE_PARAM, /* matching "</parameter>" or "</atem:parameter>" after '<' */
    QX_CLOSE_CALLS, /* Muse ATEM: whitespace + "</atem:function_calls>" after "</atem:invoke>" */
    QX_DONE,        /* finished: whitespace + special closer (</tool_call> or <|eot|>/<|eom|>) */
};

struct qxml_state {
    enum qxml_phase phase;
    uint16_t obj_node; /* SC_OBJECT node of the tool's parameters (0 if unconstrained) */
    uint16_t val_node; /* current parameter's schema node */
    uint64_t seen_mask;
    bool atem;         /* true: Muse ATEM XML; false: Qwen4 XML */
    bool closing;      /* QX_OPEN_TAG: true = close invoke/function, false = open param */
    bool saw_lead_nl;  /* QX_STR_ENUM: optional '\n' right after '>' */
    bool saw_trail_nl; /* QX_STR_ENUM: optional '\n' right before closing tag */
    uint8_t tag_pos;
    uint8_t key_len;
    char key_buf[J_MAX_KEY];
    struct jfrontier jf;
};

static inline bool rf_cc_is_json_ws(unsigned char ch)
{
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

static inline void rf_cc_bit_set(uint64_t mask[4], unsigned char ch)
{
    mask[ch >> 6] |= 1ULL << (ch & 63U);
}

static inline bool rf_cc_bit_test(const uint64_t mask[4], unsigned char ch)
{
    return (mask[ch >> 6] & (1ULL << (ch & 63U))) != 0;
}

/* Schema IR compiler (rf_chat_constraint_schema.c). */
void rf_cc_write_error(char *dst, size_t size, const char *msg);
void rf_cc_cfail(struct compile_ctx *c, const char *msg);
uint16_t rf_cc_alloc_node(struct compile_ctx *c, enum schema_kind kind);
uint32_t rf_cc_intern_bytes(struct compile_ctx *c, const char *s, size_t n);
uint16_t rf_cc_compile_schema(struct compile_ctx *c, const struct rf_json *s);

/* JSON byte NFA and XML/ATEM parameter NFA (rf_chat_constraint_nfa.c). */
void rf_cc_expand_value(const struct schema_prog *p, const struct jstate *st,
                        struct jfrontier *out);
bool rf_cc_frontier_step_bytes(const struct schema_prog *p, const struct jfrontier *in,
                               const char *s, size_t n, struct jfrontier *out);
bool rf_cc_frontier_can_finish(const struct jfrontier *f);
bool rf_cc_frontier_in_pure_str(const struct jfrontier *f);
void rf_cc_frontier_first_bytes(const struct schema_prog *p, const struct jfrontier *f,
                                uint64_t mask[4]);
void rf_cc_qxml_start(const struct schema_prog *p, uint16_t args_node, bool atem,
                      struct qxml_state *out);
bool rf_cc_qxml_step_bytes(const struct schema_prog *p, const struct qxml_state *in, const char *s,
                           size_t n, struct qxml_state *out);
void rf_cc_qxml_first_bytes(const struct schema_prog *p, const struct qxml_state *q,
                            uint64_t mask[4]);

#endif

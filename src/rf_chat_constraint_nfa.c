/*
 * Byte-level JSON / JSON-Schema NFA frontier and XML/ATEM tool-parameter NFA
 * (rf_chat_constraint_internal.h).
 */
#include "rf_chat_constraint_internal.h"

#include "rf_buf.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char *lit_bytes(const struct schema_prog *p, uint8_t kind)
{
    static const char *const fixed[4] = {nullptr, "true", "false", "null"};
    return kind == 0 ? rf_buf_str(&p->strings) : fixed[kind];
}

static void frontier_push(struct jfrontier *f, const struct jstate *st)
{
    if (f->n >= J_MAX_FRONTIER) {
        return;
    }
    for (uint8_t i = 0; i < f->n; i++) {
        if (f->s[i].phase == st->phase && f->s[i].cur_node == st->cur_node &&
            f->s[i].depth == st->depth && f->s[i].lit_kind == st->lit_kind &&
            f->s[i].lit_pos == st->lit_pos && f->s[i].key_len == st->key_len &&
            memcmp(f->s[i].stack, st->stack, (size_t)st->depth * sizeof st->stack[0]) == 0 &&
            memcmp(f->s[i].key_buf, st->key_buf, st->key_len) == 0) {
            return;
        }
    }
    f->s[f->n++] = *st;
}

void rf_cc_expand_value(const struct schema_prog *p, const struct jstate *st, struct jfrontier *out)
{
    struct jstate work[J_MAX_FRONTIER];
    uint8_t rec_work[J_MAX_FRONTIER];
    uint8_t n_work = 0;
    work[n_work] = *st;
    rec_work[n_work++] = 0;
    while (n_work > 0) {
        const struct jstate cur = work[--n_work];
        const uint8_t rec = rec_work[n_work];
        const struct schema_node *nd = &p->nodes[cur.cur_node];
        if (rec >= 8 || cur.phase != JP_VALUE || nd->kind != SC_UNION) {
            frontier_push(out, &cur);
            continue;
        }
        for (uint16_t i = 0; i < nd->child_count && n_work < J_MAX_FRONTIER; i++) {
            struct jstate br = cur;
            br.cur_node = p->children[nd->child_start + i];
            work[n_work] = br;
            rec_work[n_work++] = (uint8_t)(rec + 1);
        }
    }
}

static void finish_value(struct jstate *st)
{
    if (st->depth == 0) {
        st->phase = JP_DONE;
        return;
    }
    struct jframe *top = &st->stack[st->depth - 1];
    if (top->is_array != 0) {
        top->count++;
        st->phase = JP_ARR_COMMA_OR_END;
    } else {
        st->phase = JP_OBJ_COMMA_OR_END;
    }
}

static bool is_hex(unsigned char ch)
{
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

static bool is_escape_char(unsigned char ch)
{
    return ch == '"' || ch == '\\' || ch == '/' || ch == 'b' || ch == 'f' || ch == 'n' ||
           ch == 'r' || ch == 't' || ch == 'u';
}

static bool key_prefix_allowed(const struct schema_prog *p, const struct jframe *f, const char *buf,
                               uint8_t len)
{
    const struct schema_node *obj = &p->nodes[f->node];
    if (obj->addl_node >= 0) {
        return true;
    }
    const char *strs = rf_buf_str(&p->strings);
    for (uint16_t i = 0; i < obj->prop_count; i++) {
        if ((f->seen_mask & (1ULL << i)) != 0) {
            continue;
        }
        const struct schema_prop *pr = &p->props[obj->prop_start + i];
        if (pr->name_len >= len && memcmp(strs + pr->name_off, buf, len) == 0) {
            return true;
        }
    }
    return false;
}

static bool close_obj_key(const struct schema_prog *p, struct jstate *st)
{
    struct jframe *f = &st->stack[st->depth - 1];
    const struct schema_node *obj = &p->nodes[f->node];
    const char *strs = rf_buf_str(&p->strings);
    for (uint16_t i = 0; i < obj->prop_count; i++) {
        const struct schema_prop *pr = &p->props[obj->prop_start + i];
        if (pr->name_len == st->key_len &&
            memcmp(strs + pr->name_off, st->key_buf, st->key_len) == 0) {
            if ((f->seen_mask & (1ULL << i)) != 0) {
                return false; /* duplicate property */
            }
            f->seen_mask |= 1ULL << i;
            st->cur_node = pr->node;
            st->phase = JP_OBJ_COLON;
            return true;
        }
    }
    if (obj->addl_node < 0) {
        return false;
    }
    st->cur_node = (uint16_t)obj->addl_node;
    st->phase = JP_OBJ_COLON;
    return true;
}

static bool obj_more_keys_allowed(const struct schema_prog *p, const struct jframe *f)
{
    const struct schema_node *obj = &p->nodes[f->node];
    if (obj->addl_node >= 0) {
        return true;
    }
    const uint64_t all = obj->prop_count == 64 ? UINT64_MAX : ((1ULL << obj->prop_count) - 1ULL);
    return (f->seen_mask & all) != all;
}

static bool obj_can_close(const struct schema_prog *p, const struct jframe *f)
{
    const struct schema_node *obj = &p->nodes[f->node];
    return (f->seen_mask & obj->req_mask) == obj->req_mask;
}

static void push_ws(struct jfrontier *out, const struct jstate *st, uint8_t limit)
{
    if (st->ws_run < limit) {
        struct jstate nx = *st;
        nx.ws_run++;
        frontier_push(out, &nx);
    }
}

static enum jphase num_start_phase(unsigned char ch)
{
    if (ch == '-') {
        return JP_NUM_SIGN;
    }
    if (ch == '0') {
        return JP_NUM_ZERO;
    }
    return JP_NUM_INT;
}

static void step_literal_start(const struct schema_prog *p, const struct jstate *base,
                               const struct schema_node *nd, unsigned char ch,
                               struct jfrontier *out)
{
    const char *lit = rf_buf_str(&p->strings) + nd->lit_off;
    if (nd->lit_len == 0 || (unsigned char)lit[0] != ch) {
        return;
    }
    struct jstate nx = *base;
    nx.lit_kind = 0;
    nx.lit_pos = nd->lit_off + 1;
    nx.lit_end = nd->lit_off + nd->lit_len;
    if (nx.lit_pos == nx.lit_end) {
        finish_value(&nx);
    } else {
        nx.phase = JP_LIT;
    }
    frontier_push(out, &nx);
}

static void step_scalar_start(const struct jstate *base, enum schema_kind k, unsigned char ch,
                              struct jfrontier *out)
{
    struct jstate nx = *base;
    if (ch == '"' && (k == SC_ANY || k == SC_STRING)) {
        nx.phase = JP_STR;
        frontier_push(out, &nx);
    } else if ((ch == '-' || (ch >= '0' && ch <= '9')) &&
               (k == SC_ANY || k == SC_INTEGER || k == SC_NUMBER)) {
        nx.phase = num_start_phase(ch);
        frontier_push(out, &nx);
    } else if ((ch == 't' || ch == 'f') && (k == SC_ANY || k == SC_BOOLEAN)) {
        nx.phase = JP_LIT;
        nx.lit_kind = ch == 't' ? 1 : 2;
        nx.lit_pos = 1;
        nx.lit_end = ch == 't' ? 4 : 5;
        frontier_push(out, &nx);
    } else if (ch == 'n' && (k == SC_ANY || k == SC_NULL)) {
        nx.phase = JP_LIT;
        nx.lit_kind = 3;
        nx.lit_pos = 1;
        nx.lit_end = 4;
        frontier_push(out, &nx);
    }
}

static void step_value_byte(const struct schema_prog *p, const struct jstate *st, unsigned char ch,
                            struct jfrontier *out)
{
    if (rf_cc_is_json_ws(ch)) {
        push_ws(out, st, 4);
        return;
    }
    struct jstate base = *st;
    base.ws_run = 0;
    const struct schema_node *nd = &p->nodes[base.cur_node];
    const enum schema_kind k = nd->kind;
    if (k == SC_LITERAL) {
        step_literal_start(p, &base, nd, ch, out);
        return;
    }
    if (ch == '{' && (k == SC_ANY || k == SC_OBJECT) && base.depth < J_MAX_DEPTH) {
        base.stack[base.depth++] = (struct jframe){.node = base.cur_node, .is_array = 0};
        base.phase = JP_OBJ_FIRST;
        frontier_push(out, &base);
    } else if (ch == '[' && (k == SC_ANY || k == SC_ARRAY) && base.depth < J_MAX_DEPTH) {
        base.stack[base.depth++] = (struct jframe){.node = base.cur_node, .is_array = 1};
        base.phase = JP_ARR_FIRST;
        frontier_push(out, &base);
    } else {
        step_scalar_start(&base, k, ch, out);
    }
}

/* Returns true when `ch` ends the number and `*replay_out` must be stepped by the parent state. */
static bool step_number_byte(const struct schema_prog *p, const struct jstate *st, unsigned char ch,
                             struct jfrontier *out, struct jstate *replay_out)
{
    const bool is_int = p->nodes[st->cur_node].kind == SC_INTEGER;
    struct jstate nx = *st;
    switch (st->phase) {
    case JP_NUM_SIGN:
        if (ch == '0') {
            nx.phase = JP_NUM_ZERO;
            frontier_push(out, &nx);
        } else if (ch >= '1' && ch <= '9') {
            nx.phase = JP_NUM_INT;
            frontier_push(out, &nx);
        }
        return false;
    case JP_NUM_DOT:
        if (ch >= '0' && ch <= '9') {
            nx.phase = JP_NUM_FRAC;
            frontier_push(out, &nx);
        }
        return false;
    case JP_NUM_EXP_SIGN:
        if (ch == '+' || ch == '-') {
            nx.phase = JP_NUM_EXP_DIGIT;
            frontier_push(out, &nx);
        } else if (ch >= '0' && ch <= '9') {
            nx.phase = JP_NUM_EXP;
            frontier_push(out, &nx);
        }
        return false;
    case JP_NUM_EXP_DIGIT:
        if (ch >= '0' && ch <= '9') {
            nx.phase = JP_NUM_EXP;
            frontier_push(out, &nx);
        }
        return false;
    default:
        break;
    }
    if (ch >= '0' && ch <= '9' && st->phase != JP_NUM_ZERO) {
        frontier_push(out, &nx);
        return false;
    }
    if (ch == '.' && !is_int && (st->phase == JP_NUM_ZERO || st->phase == JP_NUM_INT)) {
        nx.phase = JP_NUM_DOT;
        frontier_push(out, &nx);
        return false;
    }
    if ((ch == 'e' || ch == 'E') && !is_int && st->phase != JP_NUM_EXP) {
        nx.phase = JP_NUM_EXP_SIGN;
        frontier_push(out, &nx);
        return false;
    }
    finish_value(&nx);
    *replay_out = nx;
    return true;
}

static void step_string_byte(const struct jstate *st, unsigned char ch, struct jfrontier *out)
{
    struct jstate nx = *st;
    if (st->phase == JP_STR) {
        if (ch == '"') {
            finish_value(&nx);
            frontier_push(out, &nx);
        } else if (ch == '\\') {
            nx.phase = JP_STR_ESC;
            frontier_push(out, &nx);
        } else if (ch >= 0x20U) {
            frontier_push(out, &nx);
        }
    } else if (st->phase == JP_STR_ESC) {
        if (is_escape_char(ch)) {
            nx.phase = ch == 'u' ? JP_STR_U0 : JP_STR;
            frontier_push(out, &nx);
        }
    } else if (is_hex(ch)) {
        nx.phase = st->phase == JP_STR_U3 ? JP_STR : (enum jphase)(st->phase + 1);
        frontier_push(out, &nx);
    }
}

static void step_key_byte(const struct schema_prog *p, const struct jstate *st, unsigned char ch,
                          struct jfrontier *out)
{
    const struct jframe *f = &st->stack[st->depth - 1];
    struct jstate nx = *st;
    if (st->phase == JP_OBJ_KEY) {
        if (ch == '"') {
            if (close_obj_key(p, &nx)) {
                frontier_push(out, &nx);
            }
        } else if (ch == '\\') {
            if (p->nodes[f->node].addl_node >= 0) {
                nx.phase = JP_OBJ_KEY_ESC;
                frontier_push(out, &nx);
            }
        } else if (ch >= 0x20U && nx.key_len < J_MAX_KEY) {
            nx.key_buf[nx.key_len++] = (char)ch;
            if (key_prefix_allowed(p, f, nx.key_buf, nx.key_len)) {
                frontier_push(out, &nx);
            }
        }
    } else if (st->phase == JP_OBJ_KEY_ESC) {
        if (is_escape_char(ch)) {
            nx.phase = ch == 'u' ? JP_OBJ_KEY_U0 : JP_OBJ_KEY;
            frontier_push(out, &nx);
        }
    } else if (is_hex(ch)) {
        nx.phase = st->phase == JP_OBJ_KEY_U3 ? JP_OBJ_KEY : (enum jphase)(st->phase + 1);
        frontier_push(out, &nx);
    }
}

static void step_obj_container(const struct schema_prog *p, const struct jframe *f,
                               struct jstate nx, unsigned char ch, struct jfrontier *out)
{
    if (nx.phase == JP_OBJ_FIRST) {
        if (ch == '}' && obj_can_close(p, f)) {
            nx.depth--;
            finish_value(&nx);
            frontier_push(out, &nx);
        } else if (ch == '"' && obj_more_keys_allowed(p, f)) {
            nx.phase = JP_OBJ_KEY;
            nx.key_len = 0;
            frontier_push(out, &nx);
        }
    } else if (nx.phase == JP_OBJ_COLON) {
        if (ch == ':') {
            nx.phase = JP_VALUE;
            rf_cc_expand_value(p, &nx, out);
        }
    } else if (ch == '}' && obj_can_close(p, f)) {
        nx.depth--;
        finish_value(&nx);
        frontier_push(out, &nx);
    } else if (ch == ',' && obj_more_keys_allowed(p, f)) {
        nx.phase = JP_OBJ_FIRST;
        nx.key_len = UINT8_MAX; /* disallow '}' immediately after ',' */
        frontier_push(out, &nx);
    }
}

static void step_arr_container(const struct schema_prog *p, const struct jframe *f,
                               const struct schema_node *nd, struct jstate nx, unsigned char ch,
                               struct jfrontier *out)
{
    if (nx.phase == JP_ARR_FIRST) {
        if (ch == ']' && f->count >= nd->min_items && nx.key_len == 0) {
            nx.depth--;
            finish_value(&nx);
            frontier_push(out, &nx);
        } else if (f->count < nd->max_items) {
            nx.cur_node = nd->item_node;
            nx.phase = JP_VALUE;
            nx.key_len = 0;
            struct jfrontier exp = {0};
            rf_cc_expand_value(p, &nx, &exp);
            for (uint8_t i = 0; i < exp.n; i++) {
                step_value_byte(p, &exp.s[i], ch, out);
            }
        }
    } else if (ch == ']' && f->count >= nd->min_items) {
        nx.depth--;
        finish_value(&nx);
        frontier_push(out, &nx);
    } else if (ch == ',' && f->count < nd->max_items) {
        nx.phase = JP_ARR_FIRST;
        nx.key_len = 1; /* disallow ']' immediately after ',' */
        frontier_push(out, &nx);
    }
}

static void step_container_byte(const struct schema_prog *p, const struct jstate *st,
                                unsigned char ch, struct jfrontier *out)
{
    if (rf_cc_is_json_ws(ch)) {
        push_ws(out, st, 4);
        return;
    }
    const struct jframe *f = &st->stack[st->depth - 1];
    struct jstate nx = *st;
    nx.ws_run = 0;
    if (st->phase == JP_ARR_FIRST || st->phase == JP_ARR_COMMA_OR_END) {
        step_arr_container(p, f, &p->nodes[f->node], nx, ch, out);
    } else {
        step_obj_container(p, f, nx, ch, out);
    }
}

static void step_state_byte(const struct schema_prog *p, const struct jstate *st, unsigned char ch,
                            struct jfrontier *out)
{
    switch (st->phase) {
    case JP_DONE:
        if (rf_cc_is_json_ws(ch)) {
            push_ws(out, st, 1);
        }
        break;
    case JP_VALUE:
        step_value_byte(p, st, ch, out);
        break;
    case JP_OBJ_FIRST:
        if (st->key_len == UINT8_MAX && ch == '}') {
            break; /* trailing comma disallowed in JSON */
        }
        step_container_byte(p, st, ch, out);
        break;
    case JP_OBJ_COLON:
    case JP_OBJ_COMMA_OR_END:
    case JP_ARR_FIRST:
    case JP_ARR_COMMA_OR_END:
        step_container_byte(p, st, ch, out);
        break;
    case JP_OBJ_KEY:
    case JP_OBJ_KEY_ESC:
    case JP_OBJ_KEY_U0:
    case JP_OBJ_KEY_U1:
    case JP_OBJ_KEY_U2:
    case JP_OBJ_KEY_U3:
        step_key_byte(p, st, ch, out);
        break;
    case JP_STR:
    case JP_STR_ESC:
    case JP_STR_U0:
    case JP_STR_U1:
    case JP_STR_U2:
    case JP_STR_U3:
        step_string_byte(st, ch, out);
        break;
    case JP_NUM_SIGN:
    case JP_NUM_ZERO:
    case JP_NUM_INT:
    case JP_NUM_DOT:
    case JP_NUM_FRAC:
    case JP_NUM_EXP_SIGN:
    case JP_NUM_EXP_DIGIT:
    case JP_NUM_EXP: {
        struct jstate replay = {0};
        if (step_number_byte(p, st, ch, out, &replay)) {
            if (replay.phase == JP_DONE) {
                if (rf_cc_is_json_ws(ch)) {
                    push_ws(out, &replay, 1);
                }
            } else {
                step_container_byte(p, &replay, ch, out);
            }
        }
        break;
    }
    case JP_LIT: {
        const char *lit = lit_bytes(p, st->lit_kind);
        if ((unsigned char)lit[st->lit_pos] == ch) {
            struct jstate nx = *st;
            nx.lit_pos++;
            if (nx.lit_pos == nx.lit_end) {
                finish_value(&nx);
            }
            frontier_push(out, &nx);
        }
        break;
    }
    }
}

bool rf_cc_frontier_step_bytes(const struct schema_prog *p, const struct jfrontier *in,
                               const char *s, size_t n, struct jfrontier *out)
{
    struct jfrontier cur = *in;
    for (size_t i = 0; i < n; i++) {
        struct jfrontier next = {0};
        const unsigned char ch = (unsigned char)s[i];
        for (uint8_t k = 0; k < cur.n; k++) {
            step_state_byte(p, &cur.s[k], ch, &next);
        }
        if (next.n == 0) {
            return false;
        }
        cur = next;
    }
    if (out != nullptr) {
        *out = cur;
    }
    return true;
}

static bool state_can_finish(const struct jstate *st)
{
    if (st->phase == JP_DONE) {
        return true;
    }
    return st->depth == 0 && (st->phase == JP_NUM_ZERO || st->phase == JP_NUM_INT ||
                              st->phase == JP_NUM_FRAC || st->phase == JP_NUM_EXP);
}

bool rf_cc_frontier_can_finish(const struct jfrontier *f)
{
    for (uint8_t i = 0; i < f->n; i++) {
        if (state_can_finish(&f->s[i])) {
            return true;
        }
    }
    return false;
}

bool rf_cc_frontier_in_pure_str(const struct jfrontier *f)
{
    if (f->n == 0) {
        return false;
    }
    for (uint8_t i = 0; i < f->n; i++) {
        if (f->s[i].phase == JP_STR) {
            return true;
        }
    }
    return false;
}

void rf_cc_frontier_first_bytes(const struct schema_prog *p, const struct jfrontier *f,
                                uint64_t mask[4])
{
    memset(mask, 0, 4 * sizeof mask[0]);
    for (uint32_t b = 0; b < 256; b++) {
        struct jfrontier tmp = {0};
        for (uint8_t i = 0; i < f->n; i++) {
            step_state_byte(p, &f->s[i], (unsigned char)b, &tmp);
            if (tmp.n > 0) {
                rf_cc_bit_set(mask, (unsigned char)b);
                break;
            }
        }
    }
}

/* ---------------------------------------------------------------- XML/ATEM parameter NFA */

/* Decodes a JSON string literal ("...") into raw bytes (up to out_cap). False if not a simple
 * JSON string literal (e.g. non-string, \uXXXX escape, or longer than out_cap). */
static bool decode_json_string_lit(const char *src, size_t len, char *out, size_t out_cap,
                                   size_t *out_len)
{
    if (len < 2 || src[0] != '"' || src[len - 1] != '"') {
        return false;
    }
    size_t j = 0;
    for (size_t i = 1; i + 1 < len; i++) {
        char ch = src[i];
        if (ch == '\\') {
            if (i + 2 >= len) {
                return false;
            }
            const char esc = src[++i];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                ch = esc;
                break;
            case 'b':
                ch = '\b';
                break;
            case 'f':
                ch = '\f';
                break;
            case 'n':
                ch = '\n';
                break;
            case 'r':
                ch = '\r';
                break;
            case 't':
                ch = '\t';
                break;
            default:
                return false;
            }
        }
        if (j >= out_cap) {
            return false;
        }
        out[j++] = ch;
    }
    *out_len = j;
    return true;
}

/* Follows single-branch $ref unions to the underlying schema node. */
static uint16_t unwrap_single_union(const struct schema_prog *p, uint16_t node)
{
    for (uint32_t d = 0; d < J_MAX_DEPTH; d++) {
        const struct schema_node *nd = &p->nodes[node];
        if (nd->kind == SC_UNION && nd->child_count == 1) {
            node = p->children[nd->child_start];
        } else {
            break;
        }
    }
    return node;
}

/* True if node (or any branch of a union) accepts arbitrary raw strings (SC_STRING or SC_ANY).
 */
static bool qxml_node_allows_raw_string(const struct schema_prog *p, uint16_t root)
{
    uint16_t stack[64];
    size_t sp = 0;
    stack[sp++] = root;
    uint32_t visited = 0;
    while (sp > 0 && visited < MAX_NODES) {
        const uint16_t node = stack[--sp];
        visited++;
        const struct schema_node *nd = &p->nodes[node];
        if (nd->kind == SC_ANY || nd->kind == SC_STRING) {
            return true;
        }
        if (nd->kind == SC_UNION) {
            for (uint16_t i = 0; i < nd->child_count && sp < sizeof stack / sizeof stack[0]; i++) {
                stack[sp++] = p->children[nd->child_start + i];
            }
        }
    }
    return false;
}

/* True if node is a single decodable JSON-string SC_LITERAL or a union of them. */
static bool qxml_node_is_string_enum(const struct schema_prog *p, uint16_t node)
{
    node = unwrap_single_union(p, node);
    const struct schema_node *nd = &p->nodes[node];
    char tmp[J_MAX_KEY];
    size_t len = 0;
    if (nd->kind == SC_LITERAL) {
        return decode_json_string_lit(rf_buf_str(&p->strings) + nd->lit_off, nd->lit_len, tmp,
                                      sizeof tmp, &len);
    }
    if (nd->kind != SC_UNION || nd->child_count == 0) {
        return false;
    }
    for (uint16_t i = 0; i < nd->child_count; i++) {
        const struct schema_node *ch =
            &p->nodes[unwrap_single_union(p, p->children[nd->child_start + i])];
        if (ch->kind != SC_LITERAL || !decode_json_string_lit(rf_buf_str(&p->strings) + ch->lit_off,
                                                              ch->lit_len, tmp, sizeof tmp, &len)) {
            return false;
        }
    }
    return true;
}

static bool qxml_str_enum_match(const struct schema_prog *p, uint16_t node, const char *buf,
                                size_t n, bool *exact)
{
    if (exact != nullptr) {
        *exact = false;
    }
    node = unwrap_single_union(p, node);
    const struct schema_node *nd = &p->nodes[node];
    uint16_t one = node;
    const uint16_t *kids = nd->kind == SC_UNION ? &p->children[nd->child_start] : &one;
    const uint16_t count = nd->kind == SC_UNION ? nd->child_count : 1;
    bool any = false;
    for (uint16_t i = 0; i < count; i++) {
        const struct schema_node *ch = &p->nodes[unwrap_single_union(p, kids[i])];
        char dec[J_MAX_KEY];
        size_t dlen = 0;
        if (!decode_json_string_lit(rf_buf_str(&p->strings) + ch->lit_off, ch->lit_len, dec,
                                    sizeof dec, &dlen)) {
            continue;
        }
        if (n <= dlen && memcmp(dec, buf, n) == 0) {
            any = true;
            if (n == dlen && exact != nullptr) {
                *exact = true;
            }
        }
    }
    return any;
}

static bool qxml_more_params_allowed(const struct schema_prog *p, const struct qxml_state *q)
{
    if (q->obj_node == 0) {
        return true;
    }
    const struct schema_node *obj = &p->nodes[q->obj_node];
    if (obj->addl_node >= 0) {
        return true;
    }
    for (uint16_t i = 0; i < obj->prop_count; i++) {
        if ((q->seen_mask & (1ULL << i)) == 0) {
            return true;
        }
    }
    return false;
}

static bool qxml_can_close_fn(const struct schema_prog *p, const struct qxml_state *q)
{
    if (q->obj_node == 0) {
        return true;
    }
    const struct schema_node *obj = &p->nodes[q->obj_node];
    return (q->seen_mask & obj->req_mask) == obj->req_mask;
}

static bool qxml_key_prefix_ok(const struct schema_prog *p, const struct qxml_state *q,
                               const char *buf, size_t n)
{
    if (q->obj_node == 0) {
        return true;
    }
    const struct schema_node *obj = &p->nodes[q->obj_node];
    if (obj->addl_node >= 0) {
        return true;
    }
    const char *pool = rf_buf_str(&p->strings);
    for (uint16_t i = 0; i < obj->prop_count; i++) {
        if ((q->seen_mask & (1ULL << i)) != 0) {
            continue;
        }
        const struct schema_prop *pr = &p->props[obj->prop_start + i];
        if (n <= pr->name_len && memcmp(pool + pr->name_off, buf, n) == 0) {
            return true;
        }
    }
    return false;
}

static void qxml_begin_value(const struct schema_prog *p, struct qxml_state *q, uint16_t val_node)
{
    q->val_node = val_node;
    q->tag_pos = 0;
    q->key_len = 0;
    q->saw_lead_nl = false;
    q->saw_trail_nl = false;
    if (qxml_node_is_string_enum(p, val_node)) {
        q->phase = QX_STR_ENUM;
    } else if (qxml_node_allows_raw_string(p, val_node)) {
        q->phase = QX_STR_VAL;
    } else {
        q->phase = QX_JSON_VAL;
        q->jf.n = 0;
        struct jstate init = {.cur_node = val_node, .phase = JP_VALUE};
        rf_cc_expand_value(p, &init, &q->jf);
    }
}

static bool qxml_commit_key(const struct schema_prog *p, struct qxml_state *q)
{
    if (q->key_len == 0) {
        return false;
    }
    if (q->obj_node == 0) {
        qxml_begin_value(p, q, 0);
        return true;
    }
    const struct schema_node *obj = &p->nodes[q->obj_node];
    const char *pool = rf_buf_str(&p->strings);
    for (uint16_t i = 0; i < obj->prop_count; i++) {
        const struct schema_prop *pr = &p->props[obj->prop_start + i];
        if (pr->name_len == q->key_len &&
            memcmp(pool + pr->name_off, q->key_buf, q->key_len) == 0) {
            if ((q->seen_mask & (1ULL << i)) != 0) {
                return false; /* duplicate parameter */
            }
            q->seen_mask |= 1ULL << i;
            qxml_begin_value(p, q, pr->node);
            return true;
        }
    }
    if (obj->addl_node >= 0) {
        qxml_begin_value(p, q, (uint16_t)obj->addl_node);
        return true;
    }
    return false;
}

static bool qxml_step_open_tag_impl(const struct schema_prog *p, struct qxml_state *q,
                                    unsigned char ch, const char *open_p, uint8_t open_len,
                                    const char *close_p, uint8_t close_len, uint8_t done_phase)
{
    if (q->tag_pos == 1) {
        if (ch == (unsigned char)open_p[1] && qxml_more_params_allowed(p, q)) {
            q->closing = false;
            q->tag_pos = 2;
            return true;
        }
        if (ch == '/' && qxml_can_close_fn(p, q)) {
            q->closing = true;
            q->tag_pos = 2;
            return true;
        }
        return false;
    }
    const char *want = q->closing ? close_p : open_p;
    const uint8_t wlen = q->closing ? close_len : open_len;
    if (ch != (unsigned char)want[q->tag_pos]) {
        return false;
    }
    q->tag_pos++;
    if (q->tag_pos == wlen) {
        q->phase = q->closing ? done_phase : QX_KEY;
        q->tag_pos = 0;
        q->key_len = 0;
    }
    return true;
}

static bool qxml_step_open_tag(const struct schema_prog *p, struct qxml_state *q, unsigned char ch)
{
    if (q->atem) {
        static const char open_p[] = "<atem:parameter name=\"";
        static const char close_inv[] = "</atem:invoke>";
        return qxml_step_open_tag_impl(p, q, ch, open_p, (uint8_t)(sizeof open_p - 1), close_inv,
                                       (uint8_t)(sizeof close_inv - 1), QX_CLOSE_CALLS);
    }
    static const char open_p[] = "<parameter=";
    static const char close_fn[] = "</function>";
    return qxml_step_open_tag_impl(p, q, ch, open_p, (uint8_t)(sizeof open_p - 1), close_fn,
                                   (uint8_t)(sizeof close_fn - 1), QX_DONE);
}

static bool qxml_step_str_enum(const struct schema_prog *p, struct qxml_state *q, unsigned char ch)
{
    if (q->key_len == 0 && !q->saw_lead_nl && ch == '\n') {
        q->saw_lead_nl = true;
        return true;
    }
    bool exact = false;
    (void)qxml_str_enum_match(p, q->val_node, q->key_buf, q->key_len, &exact);
    if (exact && ch == '<') {
        q->phase = QX_CLOSE_PARAM;
        q->tag_pos = 1;
        return true;
    }
    if (exact && !q->saw_trail_nl && ch == '\n') {
        q->saw_trail_nl = true;
        return true;
    }
    if (q->saw_trail_nl || (size_t)q->key_len + 1 >= sizeof q->key_buf) {
        return false;
    }
    q->key_buf[q->key_len] = (char)ch;
    if (!qxml_str_enum_match(p, q->val_node, q->key_buf, (size_t)q->key_len + 1, nullptr)) {
        return false;
    }
    q->key_len++;
    return true;
}

static bool qxml_step_key(const struct schema_prog *p, struct qxml_state *q, unsigned char ch)
{
    if (q->atem) {
        if (ch == '"') {
            if (q->key_len == 0) {
                return false;
            }
            q->phase = QX_KEY_GT;
            return true;
        }
        if (ch < 0x20U || ch == '<' || (size_t)q->key_len + 1 >= sizeof q->key_buf) {
            return false;
        }
        q->key_buf[q->key_len] = (char)ch;
        if (!qxml_key_prefix_ok(p, q, q->key_buf, (size_t)q->key_len + 1)) {
            return false;
        }
        q->key_len++;
        return true;
    }
    if (ch == '>') {
        return qxml_commit_key(p, q);
    }
    if (ch < 0x20U || ch == '<' || (size_t)q->key_len + 1 >= sizeof q->key_buf) {
        return false;
    }
    q->key_buf[q->key_len] = (char)ch;
    if (!qxml_key_prefix_ok(p, q, q->key_buf, (size_t)q->key_len + 1)) {
        return false;
    }
    q->key_len++;
    return true;
}

static bool qxml_step_close_param(struct qxml_state *q, unsigned char ch, bool strict)
{
    const char *close_p = q->atem ? "</atem:parameter>" : "</parameter>";
    const uint8_t clen = q->atem ? 17U : 12U;
    if (ch == (unsigned char)close_p[q->tag_pos]) {
        q->tag_pos++;
        if (q->tag_pos == clen) {
            q->phase = QX_NEXT;
            q->tag_pos = 0;
        }
        return true;
    }
    if (strict) {
        return false;
    }
    q->tag_pos = ch == '<' ? 1 : 0;
    return true;
}

static bool qxml_step_close_calls(struct qxml_state *q, unsigned char ch)
{
    static const char tag[] = "</atem:function_calls>";
    if (q->tag_pos == 0 && rf_cc_is_json_ws(ch)) {
        return true;
    }
    if (ch != (unsigned char)tag[q->tag_pos]) {
        return false;
    }
    q->tag_pos++;
    if (q->tag_pos == sizeof tag - 1) {
        q->phase = QX_DONE;
        q->tag_pos = 0;
    }
    return true;
}

static bool qxml_step_byte(const struct schema_prog *p, struct qxml_state *q, unsigned char ch)
{
    switch (q->phase) {
    case QX_NEXT:
        if (rf_cc_is_json_ws(ch)) {
            return true;
        }
        if (ch == '<' && (qxml_more_params_allowed(p, q) || qxml_can_close_fn(p, q))) {
            q->phase = QX_OPEN_TAG;
            q->tag_pos = 1;
            return true;
        }
        return false;
    case QX_OPEN_TAG:
        return qxml_step_open_tag(p, q, ch);
    case QX_KEY:
        return qxml_step_key(p, q, ch);
    case QX_KEY_GT:
        return ch == '>' && qxml_commit_key(p, q);
    case QX_STR_VAL:
        return qxml_step_close_param(q, ch, false);
    case QX_STR_ENUM:
        return qxml_step_str_enum(p, q, ch);
    case QX_JSON_VAL: {
        if (ch == '<' && rf_cc_frontier_can_finish(&q->jf)) {
            q->phase = QX_CLOSE_PARAM;
            q->tag_pos = 1;
            return true;
        }
        const char b = (char)ch;
        return rf_cc_frontier_step_bytes(p, &q->jf, &b, 1, &q->jf);
    }
    case QX_CLOSE_PARAM:
        return qxml_step_close_param(q, ch, true);
    case QX_CLOSE_CALLS:
        return qxml_step_close_calls(q, ch);
    case QX_DONE:
        return rf_cc_is_json_ws(ch);
    }
    return false;
}

bool rf_cc_qxml_step_bytes(const struct schema_prog *p, const struct qxml_state *in, const char *s,
                           size_t n, struct qxml_state *out)
{
    struct qxml_state cur = *in;
    for (size_t i = 0; i < n; i++) {
        if (!qxml_step_byte(p, &cur, (unsigned char)s[i])) {
            return false;
        }
    }
    if (out != nullptr) {
        *out = cur;
    }
    return true;
}

void rf_cc_qxml_first_bytes(const struct schema_prog *p, const struct qxml_state *q,
                            uint64_t mask[4])
{
    if (q->phase == QX_JSON_VAL) {
        rf_cc_frontier_first_bytes(p, &q->jf, mask);
        if (rf_cc_frontier_can_finish(&q->jf)) {
            rf_cc_bit_set(mask, '<');
        }
        return;
    }
    memset(mask, 0, 4 * sizeof mask[0]);
    for (uint32_t b = 0; b < 256; b++) {
        struct qxml_state tmp = *q;
        if (qxml_step_byte(p, &tmp, (unsigned char)b)) {
            rf_cc_bit_set(mask, (unsigned char)b);
        }
    }
}

void rf_cc_qxml_start(const struct schema_prog *p, uint16_t args_node, bool atem,
                      struct qxml_state *out)
{
    const uint16_t unwrapped = unwrap_single_union(p, args_node);
    const uint16_t obj = p->nodes[unwrapped].kind == SC_OBJECT ? unwrapped : 0;
    *out = (struct qxml_state){.phase = QX_NEXT, .obj_node = obj, .atem = atem};
}

/*
 * Constrained decoding automaton (rf_chat_constraint.h): JSON / JSON-Schema byte-level NFA frontier
 * with XGrammar-style fast token rejection + chat-format wrappers for Inkling, Qwen4 and
 * NemoChonk thinking blocks and tool calls.
 */
#include "rf_chat_constraint.h"

#include "rf_buf.h"
#include "rf_chat.h"
#include "rf_json.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- vocabulary index */

enum : uint8_t {
    TOK_SPECIAL = 1U << 0,
    TOK_STR_SAFE = 1U << 1, /* non-empty, no '"', no '\\', no byte < 0x20 */
    TOK_WS = 1U << 2,       /* non-empty, every byte is JSON whitespace */
    TOK_XML_SAFE = 1U << 3, /* non-empty, no '<' */
};

static bool is_json_ws(unsigned char ch)
{
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

static uint8_t classify_token(const char *s, size_t n)
{
    if (n == 0) {
        return TOK_SPECIAL;
    }
    bool str_safe = true;
    bool all_ws = true;
    bool xml_safe = true;
    for (size_t i = 0; i < n; i++) {
        const unsigned char ch = (unsigned char)s[i];
        if (ch < 0x20U || ch == '"' || ch == '\\') {
            str_safe = false;
        }
        if (!is_json_ws(ch)) {
            all_ws = false;
        }
        if (ch == '<') {
            xml_safe = false;
        }
    }
    uint8_t f = 0;
    if (str_safe) {
        f |= TOK_STR_SAFE;
    }
    if (all_ws) {
        f |= TOK_WS;
    }
    if (xml_safe) {
        f |= TOK_XML_SAFE;
    }
    return f;
}

bool rf_vocab_index_init(struct rf_vocab_index *idx, const struct rf_tokenizer *tok)
{
    *idx = (struct rf_vocab_index){0};
    if (tok == nullptr || tok->vocab.count == 0 || tok->vocab.count > UINT32_MAX) {
        return false;
    }
    const uint32_t n = (uint32_t)tok->vocab.count;
    idx->offsets = calloc((size_t)n + 1, sizeof *idx->offsets);
    idx->flags = calloc(n, sizeof *idx->flags);
    if (idx->offsets == nullptr || idx->flags == nullptr) {
        rf_vocab_index_free(idx);
        return false;
    }
    for (size_t i = 0; i < tok->special_count; i++) {
        const int32_t id = tok->special[i];
        if (id >= 0 && (uint32_t)id < n) {
            idx->flags[id] |= TOK_SPECIAL;
        }
    }
    struct rf_buf buf = {0};
    char tmp[512];
    for (uint32_t id = 0; id < n; id++) {
        idx->offsets[id] = (uint32_t)buf.length;
        if ((idx->flags[id] & TOK_SPECIAL) != 0) {
            continue;
        }
        const size_t len = rf_vocab_decode(&tok->vocab, (int32_t)id, tmp, sizeof tmp);
        const size_t take = len < sizeof tmp ? len : sizeof tmp;
        idx->flags[id] = classify_token(tmp, take);
        if (take > 0) {
            rf_buf_append(&buf, tmp, take);
        }
    }
    idx->offsets[n] = (uint32_t)buf.length;
    if (buf.failed) {
        rf_buf_free(&buf);
        rf_vocab_index_free(idx);
        return false;
    }
    idx->n_vocab = n;
    idx->bytes = buf.data;
    return true;
}

void rf_vocab_index_free(struct rf_vocab_index *idx)
{
    if (idx == nullptr) {
        return;
    }
    free(idx->bytes);
    free(idx->offsets);
    free(idx->flags);
    *idx = (struct rf_vocab_index){0};
}

/* ---------------------------------------------------------------- schema IR */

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

static void write_error(char *dst, size_t size, const char *msg)
{
    if (dst == nullptr || size == 0) {
        return;
    }
    size_t n = strlen(msg);
    if (n >= size) {
        n = size - 1;
    }
    memcpy(dst, msg, n);
    dst[n] = '\0';
}

static void cfail(struct compile_ctx *c, const char *msg)
{
    if (c->ok) {
        c->ok = false;
        write_error(c->error, c->error_size, msg);
    }
}

static uint16_t alloc_node(struct compile_ctx *c, enum schema_kind kind)
{
    if (c->prog->n_nodes >= MAX_NODES) {
        cfail(c, "JSON schema has too many nodes");
        return 0;
    }
    const uint16_t id = c->prog->n_nodes++;
    c->prog->nodes[id] =
        (struct schema_node){.kind = kind, .addl_node = 0, .item_node = 0, .max_items = UINT32_MAX};
    return id;
}

static uint32_t intern_bytes(struct compile_ctx *c, const char *s, size_t n)
{
    const uint32_t off = (uint32_t)c->prog->strings.length;
    rf_buf_append(&c->prog->strings, s, n);
    if (c->prog->strings.failed) {
        cfail(c, "out of memory");
    }
    return off;
}

static bool json_str_eq(const struct rf_json *j, const char *s)
{
    return j != nullptr && j->type == RF_JSON_STRING && strlen(s) == j->length &&
           memcmp(j->text, s, j->length) == 0;
}

struct compile_task {
    uint16_t slot;
    const struct rf_json *schema;
    uint32_t depth;
};

struct compile_queue {
    struct compile_task items[MAX_NODES];
    size_t count;
};

static void compile_literal_into(struct compile_ctx *c, uint16_t slot, const struct rf_json *val)
{
    struct rf_buf b = {0};
    rf_json_write(&b, val, (struct rf_json_style){.compact = true});
    if (b.failed || b.length == 0) {
        rf_buf_free(&b);
        cfail(c, "out of memory");
        return;
    }
    struct schema_node *n = &c->prog->nodes[slot];
    n->kind = SC_LITERAL;
    n->lit_off = intern_bytes(c, rf_buf_str(&b), b.length);
    n->lit_len = (uint32_t)b.length;
    rf_buf_free(&b);
}

static void compile_union_into(struct compile_ctx *c, uint16_t slot, const uint16_t *kids,
                               uint16_t count)
{
    if (count == 0) {
        cfail(c, "empty schema union or enum");
        return;
    }
    if (c->prog->n_children + count > MAX_CHILDREN) {
        cfail(c, "JSON schema has too many union branches");
        return;
    }
    const uint16_t start = c->prog->n_children;
    for (uint16_t i = 0; i < count; i++) {
        c->prog->children[c->prog->n_children++] = kids[i];
    }
    struct schema_node *n = &c->prog->nodes[slot];
    n->kind = SC_UNION;
    n->child_start = start;
    n->child_count = count;
}

static const struct rf_json *lookup_def_target(struct compile_ctx *c, const struct rf_json *ref,
                                               const char **name_out, size_t *len_out)
{
    if (ref->type != RF_JSON_STRING) {
        cfail(c, "$ref must be a string");
        return nullptr;
    }
    const char *prefix = nullptr;
    const char *defs_key = nullptr;
    if (ref->length > 8 && memcmp(ref->text, "#/$defs/", 8) == 0) {
        prefix = ref->text + 8;
        defs_key = "$defs";
    } else if (ref->length > 14 && memcmp(ref->text, "#/definitions/", 14) == 0) {
        prefix = ref->text + 14;
        defs_key = "definitions";
    } else {
        cfail(c, "only local #/$defs/ or #/definitions/ $ref is supported");
        return nullptr;
    }
    const size_t name_len = ref->length - (size_t)(prefix - ref->text);
    *name_out = prefix;
    *len_out = name_len;
    const struct rf_json *defs = rf_json_get(c->root, defs_key);
    if (defs == nullptr || defs->type != RF_JSON_OBJECT) {
        cfail(c, "$ref target definitions not found");
        return nullptr;
    }
    for (const struct rf_json *d = defs->first; d != nullptr; d = d->next) {
        if (d->key_length == name_len && memcmp(d->key, prefix, name_len) == 0) {
            return d;
        }
    }
    cfail(c, "unresolved $ref in JSON schema");
    return nullptr;
}

static uint16_t enqueue_ref(struct compile_ctx *c, struct compile_queue *q,
                            const struct rf_json *ref, uint32_t depth)
{
    const char *name = nullptr;
    size_t name_len = 0;
    const struct rf_json *target = lookup_def_target(c, ref, &name, &name_len);
    if (!c->ok || target == nullptr) {
        return 0;
    }
    for (size_t i = 0; i < c->n_defs; i++) {
        if (c->def_lens[i] == name_len && memcmp(c->def_names[i], name, name_len) == 0) {
            return c->def_nodes[i];
        }
    }
    if (c->n_defs >= MAX_DEFS) {
        cfail(c, "too many $defs in JSON schema");
        return 0;
    }
    const uint16_t slot = alloc_node(c, SC_ANY);
    if (!c->ok) {
        return 0;
    }
    const size_t di = c->n_defs++;
    c->def_names[di] = name;
    c->def_lens[di] = name_len;
    c->def_nodes[di] = slot;
    if (q->count >= MAX_NODES) {
        cfail(c, "JSON schema has too many nodes");
        return 0;
    }
    q->items[q->count++] =
        (struct compile_task){.slot = slot, .schema = target, .depth = depth + 1};
    return slot;
}

static uint16_t enqueue_schema(struct compile_ctx *c, struct compile_queue *q,
                               const struct rf_json *s, uint32_t depth)
{
    if (!c->ok) {
        return 0;
    }
    if (depth > 24) {
        cfail(c, "JSON schema nesting too deep");
        return 0;
    }
    if (s == nullptr || s->type != RF_JSON_OBJECT) {
        return 0; /* SC_ANY */
    }
    const struct rf_json *ref = rf_json_get(s, "$ref");
    if (ref != nullptr) {
        return enqueue_ref(c, q, ref, depth);
    }
    const uint16_t slot = alloc_node(c, SC_ANY);
    if (!c->ok) {
        return 0;
    }
    if (q->count >= MAX_NODES) {
        cfail(c, "JSON schema has too many nodes");
        return 0;
    }
    q->items[q->count++] = (struct compile_task){.slot = slot, .schema = s, .depth = depth};
    return slot;
}

static uint64_t collect_required_mask(const struct rf_json *req,
                                      const struct rf_json *const *prop_items, uint16_t count)
{
    if (req == nullptr || req->type != RF_JSON_ARRAY) {
        return 0;
    }
    uint64_t req_mask = 0;
    for (const struct rf_json *r = req->first; r != nullptr; r = r->next) {
        if (r->type != RF_JSON_STRING) {
            continue;
        }
        for (uint16_t i = 0; i < count; i++) {
            if (prop_items[i]->key_length == r->length &&
                memcmp(prop_items[i]->key, r->text, r->length) == 0) {
                req_mask |= 1ULL << i;
                break;
            }
        }
    }
    return req_mask;
}

static int16_t resolve_addl_node(struct compile_ctx *c, struct compile_queue *q,
                                 const struct rf_json *addl, uint32_t depth)
{
    if (addl == nullptr) {
        return c->strict_default ? -1 : 0;
    }
    if (addl->type == RF_JSON_FALSE) {
        return -1;
    }
    if (addl->type == RF_JSON_OBJECT) {
        return (int16_t)enqueue_schema(c, q, addl, depth + 1);
    }
    return 0;
}

static void compile_object_into(struct compile_ctx *c, struct compile_queue *q, uint16_t id,
                                const struct rf_json *s, uint32_t depth)
{
    const struct rf_json *props = rf_json_get(s, "properties");
    const struct rf_json *req = rf_json_get(s, "required");
    const int16_t addl_node =
        resolve_addl_node(c, q, rf_json_get(s, "additionalProperties"), depth);
    uint16_t child_nodes[64] = {0};
    const struct rf_json *prop_items[64] = {0};
    uint16_t count = 0;
    if (props != nullptr && props->type == RF_JSON_OBJECT) {
        for (const struct rf_json *p = props->first; p != nullptr && c->ok; p = p->next) {
            if (count >= 64) {
                cfail(c, "object schema has more than 64 properties");
                return;
            }
            prop_items[count] = p;
            child_nodes[count] = enqueue_schema(c, q, p, depth + 1);
            count++;
        }
    }
    if (!c->ok) {
        return;
    }
    if (c->prog->n_props + count > MAX_PROPS) {
        cfail(c, "JSON schema has too many properties");
        return;
    }
    const uint16_t pstart = c->prog->n_props;
    for (uint16_t i = 0; i < count; i++) {
        c->prog->props[c->prog->n_props++] = (struct schema_prop){
            .name_off = intern_bytes(c, prop_items[i]->key, prop_items[i]->key_length),
            .name_len = (uint16_t)prop_items[i]->key_length,
            .node = child_nodes[i],
        };
    }
    struct schema_node *n = &c->prog->nodes[id];
    n->kind = SC_OBJECT;
    n->prop_start = pstart;
    n->prop_count = count;
    n->addl_node = addl_node;
    n->req_mask = collect_required_mask(req, prop_items, count);
}

static void compile_array_into(struct compile_ctx *c, struct compile_queue *q, uint16_t id,
                               const struct rf_json *s, uint32_t depth)
{
    const struct rf_json *items = rf_json_get(s, "items");
    const uint16_t item_node = items != nullptr && items->type == RF_JSON_OBJECT
                                   ? enqueue_schema(c, q, items, depth + 1)
                                   : 0;
    uint32_t min_i = 0;
    uint32_t max_i = UINT32_MAX;
    const struct rf_json *mn = rf_json_get(s, "minItems");
    const struct rf_json *mx = rf_json_get(s, "maxItems");
    if (mn != nullptr && mn->type == RF_JSON_NUMBER && mn->number >= 0.0) {
        min_i = (uint32_t)mn->number;
    }
    if (mx != nullptr && mx->type == RF_JSON_NUMBER && mx->number >= 0.0) {
        max_i = (uint32_t)mx->number;
    }
    struct schema_node *n = &c->prog->nodes[id];
    n->kind = SC_ARRAY;
    n->item_node = item_node;
    n->min_items = min_i;
    n->max_items = max_i;
}

static void compile_type_into(struct compile_ctx *c, struct compile_queue *q, uint16_t id,
                              const struct rf_json *t, const struct rf_json *s, uint32_t depth)
{
    if (json_str_eq(t, "object")) {
        compile_object_into(c, q, id, s, depth);
        return;
    }
    if (json_str_eq(t, "array")) {
        compile_array_into(c, q, id, s, depth);
        return;
    }
    struct schema_node *n = &c->prog->nodes[id];
    if (json_str_eq(t, "string")) {
        n->kind = SC_STRING;
    } else if (json_str_eq(t, "integer")) {
        n->kind = SC_INTEGER;
    } else if (json_str_eq(t, "number")) {
        n->kind = SC_NUMBER;
    } else if (json_str_eq(t, "boolean")) {
        n->kind = SC_BOOLEAN;
    } else if (json_str_eq(t, "null")) {
        n->kind = SC_NULL;
    } else {
        cfail(c, "unsupported JSON schema type");
    }
}

static void compile_enum_into(struct compile_ctx *c, uint16_t slot, const struct rf_json *en)
{
    uint16_t kids[64] = {0};
    uint16_t k = 0;
    for (const struct rf_json *v = en->first; v != nullptr && c->ok; v = v->next) {
        if (k >= 64) {
            cfail(c, "enum has too many values");
            return;
        }
        const uint16_t lit = alloc_node(c, SC_LITERAL);
        if (c->ok) {
            compile_literal_into(c, lit, v);
        }
        kids[k++] = lit;
    }
    if (c->ok) {
        compile_union_into(c, slot, kids, k);
    }
}

static void compile_comb_into(struct compile_ctx *c, struct compile_queue *q, uint16_t slot,
                              const struct rf_json *comb, uint32_t depth)
{
    uint16_t kids[32] = {0};
    uint16_t k = 0;
    for (const struct rf_json *v = comb->first; v != nullptr && c->ok; v = v->next) {
        if (k >= 32) {
            cfail(c, "anyOf/oneOf has too many branches");
            return;
        }
        kids[k++] = enqueue_schema(c, q, v, depth + 1);
    }
    if (c->ok) {
        compile_union_into(c, slot, kids, k);
    }
}

static void compile_type_list_into(struct compile_ctx *c, struct compile_queue *q, uint16_t slot,
                                   const struct rf_json *type, const struct rf_json *s,
                                   uint32_t depth)
{
    uint16_t kids[8] = {0};
    uint16_t k = 0;
    for (const struct rf_json *v = type->first; v != nullptr && c->ok && k < 8; v = v->next) {
        const uint16_t kid = alloc_node(c, SC_ANY);
        if (c->ok) {
            compile_type_into(c, q, kid, v, s, depth);
        }
        kids[k++] = kid;
    }
    if (c->ok) {
        compile_union_into(c, slot, kids, k);
    }
}

static void compile_schema_node(struct compile_ctx *c, struct compile_queue *q,
                                struct compile_task t)
{
    const struct rf_json *s = t.schema;
    if (s == nullptr || s->type != RF_JSON_OBJECT) {
        return;
    }
    const struct rf_json *ref = rf_json_get(s, "$ref");
    if (ref != nullptr) {
        const uint16_t target = enqueue_ref(c, q, ref, t.depth);
        if (c->ok) {
            compile_union_into(c, t.slot, &target, 1);
        }
        return;
    }
    const struct rf_json *cnst = rf_json_get(s, "const");
    if (cnst != nullptr) {
        compile_literal_into(c, t.slot, cnst);
        return;
    }
    const struct rf_json *en = rf_json_get(s, "enum");
    if (en != nullptr && en->type == RF_JSON_ARRAY) {
        compile_enum_into(c, t.slot, en);
        return;
    }
    const struct rf_json *comb = rf_json_get(s, "anyOf");
    if (comb == nullptr) {
        comb = rf_json_get(s, "oneOf");
    }
    if (comb != nullptr && comb->type == RF_JSON_ARRAY) {
        compile_comb_into(c, q, t.slot, comb, t.depth);
        return;
    }
    const struct rf_json *type = rf_json_get(s, "type");
    if (type != nullptr && type->type == RF_JSON_STRING) {
        compile_type_into(c, q, t.slot, type, s, t.depth);
    } else if (type != nullptr && type->type == RF_JSON_ARRAY) {
        compile_type_list_into(c, q, t.slot, type, s, t.depth);
    } else if (rf_json_get(s, "properties") != nullptr || rf_json_get(s, "required") != nullptr) {
        compile_object_into(c, q, t.slot, s, t.depth);
    } else if (rf_json_get(s, "items") != nullptr) {
        compile_array_into(c, q, t.slot, s, t.depth);
    }
}

static uint16_t compile_schema(struct compile_ctx *c, const struct rf_json *s)
{
    struct compile_queue q = {0};
    const uint16_t root = enqueue_schema(c, &q, s, 0);
    for (size_t i = 0; i < q.count && c->ok; i++) {
        compile_schema_node(c, &q, q.items[i]);
    }
    return root;
}

/* ---------------------------------------------------------------- JSON byte NFA */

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

static void expand_value(const struct schema_prog *p, const struct jstate *st,
                         struct jfrontier *out)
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
    if (is_json_ws(ch)) {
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
            expand_value(p, &nx, out);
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
            expand_value(p, &nx, &exp);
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
    if (is_json_ws(ch)) {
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
        if (is_json_ws(ch)) {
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
                if (is_json_ws(ch)) {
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

static bool frontier_step_bytes(const struct schema_prog *p, const struct jfrontier *in,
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

static bool frontier_can_finish(const struct jfrontier *f)
{
    for (uint8_t i = 0; i < f->n; i++) {
        if (state_can_finish(&f->s[i])) {
            return true;
        }
    }
    return false;
}

static bool frontier_in_pure_str(const struct jfrontier *f)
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

static void bit_set(uint64_t mask[4], unsigned char ch)
{
    mask[ch >> 6] |= 1ULL << (ch & 63U);
}

static bool bit_test(const uint64_t mask[4], unsigned char ch)
{
    return (mask[ch >> 6] & (1ULL << (ch & 63U))) != 0;
}

static void frontier_first_bytes(const struct schema_prog *p, const struct jfrontier *f,
                                 uint64_t mask[4])
{
    memset(mask, 0, 4 * sizeof mask[0]);
    for (uint32_t b = 0; b < 256; b++) {
        struct jfrontier tmp = {0};
        for (uint8_t i = 0; i < f->n; i++) {
            step_state_byte(p, &f->s[i], (unsigned char)b, &tmp);
            if (tmp.n > 0) {
                bit_set(mask, (unsigned char)b);
                break;
            }
        }
    }
}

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

/* ---------------------------------------------------------------- XML/ATEM parameter NFA */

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

static bool is_turn_end(const struct rf_constraint *c, int32_t id)
{
    if (id == c->eos) {
        return true;
    }
    if (c->sp.format == RF_CHAT_INKLING) {
        return id == c->sp.eos;
    }
    for (size_t i = 0; i < 3; i++) {
        if (c->sp.turn_ends[i] >= 0 && id == c->sp.turn_ends[i]) {
            return true;
        }
    }
    return false;
}

static void start_json_node(struct rf_constraint *c, uint16_t node)
{
    c->jf.n = 0;
    struct jstate init = {.cur_node = node, .phase = JP_VALUE};
    expand_value(&c->prog, &init, &c->jf);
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
    const uint16_t name_node = alloc_node(cc, SC_LITERAL);
    if (cc->ok) {
        cc->prog->nodes[name_node].lit_off = intern_bytes(cc, rf_buf_str(&lit), lit.length);
        cc->prog->nodes[name_node].lit_len = (uint32_t)lit.length;
    }
    rf_buf_free(&lit);
    const uint16_t obj = alloc_node(cc, SC_OBJECT);
    if (!cc->ok || cc->prog->n_props + 2 > MAX_PROPS) {
        cfail(cc, "too many properties in tool schema");
        return 0;
    }
    const uint16_t pstart = cc->prog->n_props;
    cc->prog->props[cc->prog->n_props++] = (struct schema_prop){
        .name_off = intern_bytes(cc, "name", 4), .name_len = 4, .node = name_node};
    cc->prog->props[cc->prog->n_props++] = (struct schema_prop){
        .name_off = intern_bytes(cc, "args", 4), .name_len = 4, .node = params_node};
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
        write_error(error, error_size, "out of memory");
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
        c->root_node = alloc_node(&cc, SC_OBJECT);
        if (cc.ok) {
            c->prog.nodes[c->root_node].addl_node = 0; /* any JSON object */
        }
    } else {
        c->root_node = compile_schema(&cc, schema);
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
        args_node = compile_schema(cc, params);
    } else {
        args_node = alloc_node(cc, SC_OBJECT);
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
        write_error(error, error_size, "tool_choice requires a non-empty tools array");
        return false;
    }
    struct rf_constraint *c = calloc(1, sizeof *c);
    if (c == nullptr) {
        write_error(error, error_size, "out of memory");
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
        write_error(error, error_size,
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
        return id == c->sp.header;
    }
    if (c->sp.format == RF_CHAT_NEMOCHONK) {
        if (!c->saw_think && id == c->sp.think) {
            return true;
        }
        return c->mode == MODE_TOOL && id == c->sp.call;
    }
    /* Qwen4 */
    return c->mode == MODE_TOOL && id == c->sp.call;
}

static bool special_allowed_in_json(const struct rf_constraint *c, int32_t id)
{
    if (!frontier_can_finish(&c->jf)) {
        return false;
    }
    if (c->sp.format == RF_CHAT_INKLING) {
        return id == c->sp.end;
    }
    if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_TOOL && id == c->sp.call) {
        return true;
    }
    return is_turn_end(c, id);
}

static void mask_json_phase(const struct rf_constraint *c, float *logits, bool allow_open_special)
{
    const struct rf_vocab_index *v = c->vocab;
    uint64_t fb[4];
    frontier_first_bytes(&c->prog, &c->jf, fb);
    const bool pure_str = frontier_in_pure_str(&c->jf);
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
            if (len > 0 && bit_test(fb, (unsigned char)v->bytes[start])) {
                ok = frontier_step_bytes(&c->prog, &c->jf, v->bytes + start, len, nullptr);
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
        sep = c->sp.tool;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK) {
        sep = c->sp.args;
    }
    uint64_t fb[4] = {0};
    for (size_t i = 0; i < c->n_tools; i++) {
        char want[MAX_TOOL_NAME + 32];
        const size_t wlen = format_tool_prefix(c->sp.format, &c->tools[i], want, sizeof want);
        if (c->prefix_len < wlen && memcmp(want, c->prefix_buf, c->prefix_len) == 0) {
            bit_set(fb, (unsigned char)want[c->prefix_len]);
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
            if (len > 0 && bit_test(fb, (unsigned char)v->bytes[start])) {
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
    const int32_t allow[2] = {c->sp.format == RF_CHAT_INKLING ? c->sp.header : c->sp.call,
                              c->sp.format == RF_CHAT_NEMOCHONK && !c->saw_think ? c->sp.think
                                                                                 : -1};
    mask_special_only(c, logits, allow, 2, c->sp.format == RF_CHAT_QWEN4);
}

static void mask_ink_hdr_phase(const struct rf_constraint *c, float *logits)
{
    if (c->mode == MODE_JSON) {
        const int32_t allow[2] = {c->sp.text, !c->saw_think ? c->sp.thinking : -1};
        mask_special_only(c, logits, allow, 2, false);
        return;
    }
    const bool allow_think =
        !c->saw_think && c->sp.thinking >= 0 && (uint32_t)c->sp.thinking < c->vocab->n_vocab;
    const float think_logit = allow_think ? logits[c->sp.thinking] : -INFINITY;
    mask_prefix_phase(c, logits);
    if (allow_think) {
        logits[c->sp.thinking] = think_logit;
    }
}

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

/* True if node (or any branch of a union) accepts arbitrary raw strings (SC_STRING or SC_ANY). */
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
        expand_value(p, &init, &q->jf);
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
    if (q->tag_pos == 0 && is_json_ws(ch)) {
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
        if (is_json_ws(ch)) {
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
        if (ch == '<' && frontier_can_finish(&q->jf)) {
            q->phase = QX_CLOSE_PARAM;
            q->tag_pos = 1;
            return true;
        }
        const char b = (char)ch;
        return frontier_step_bytes(p, &q->jf, &b, 1, &q->jf);
    }
    case QX_CLOSE_PARAM:
        return qxml_step_close_param(q, ch, true);
    case QX_CLOSE_CALLS:
        return qxml_step_close_calls(q, ch);
    case QX_DONE:
        return is_json_ws(ch);
    }
    return false;
}

static bool qxml_step_bytes(const struct schema_prog *p, const struct qxml_state *in, const char *s,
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

static void qxml_first_bytes(const struct schema_prog *p, const struct qxml_state *q,
                             uint64_t mask[4])
{
    if (q->phase == QX_JSON_VAL) {
        frontier_first_bytes(p, &q->jf, mask);
        if (frontier_can_finish(&q->jf)) {
            bit_set(mask, '<');
        }
        return;
    }
    memset(mask, 0, 4 * sizeof mask[0]);
    for (uint32_t b = 0; b < 256; b++) {
        struct qxml_state tmp = *q;
        if (qxml_step_byte(p, &tmp, (unsigned char)b)) {
            bit_set(mask, (unsigned char)b);
        }
    }
}

static void start_qxml_tool(struct rf_constraint *c, uint16_t args_node, bool atem)
{
    const uint16_t unwrapped = unwrap_single_union(&c->prog, args_node);
    const uint16_t obj = c->prog.nodes[unwrapped].kind == SC_OBJECT ? unwrapped : 0;
    c->qxml = (struct qxml_state){.phase = QX_NEXT, .obj_node = obj, .atem = atem};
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
            ok = ready && (int32_t)id == c->sp.message;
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
        return q->atem ? ((int32_t)id == c->sp.eom || is_turn_end(c, (int32_t)id))
                       : (int32_t)id == c->sp.call_end;
    }
    if ((free_str && (fl & TOK_XML_SAFE) != 0) || (json_str && (fl & TOK_STR_SAFE) != 0)) {
        return true;
    }
    const uint32_t start = v->offsets[id];
    const uint32_t len = v->offsets[id + 1] - start;
    if (len == 0 || (!free_str && !bit_test(fb, (unsigned char)v->bytes[start]))) {
        return false;
    }
    return qxml_step_bytes(&c->prog, q, v->bytes + start, len, nullptr);
}

static void mask_tool_body_phase(const struct rf_constraint *c, float *logits)
{
    const struct rf_vocab_index *v = c->vocab;
    const struct qxml_state *q = &c->qxml;
    const bool free_str = q->phase == QX_STR_VAL && q->tag_pos == 0;
    const bool json_str = q->phase == QX_JSON_VAL && frontier_in_pure_str(&q->jf);
    uint64_t fb[4];
    if (!free_str) {
        qxml_first_bytes(&c->prog, q, fb);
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
        const int32_t allow[1] = {c->sp.start};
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
        const int32_t allow[5] = {c->eos,
                                  c->sp.format == RF_CHAT_INKLING ? c->sp.header : c->sp.call,
                                  c->sp.format == RF_CHAT_INKLING ? c->sp.eos : c->sp.turn_ends[0],
                                  c->sp.turn_ends[1], c->sp.turn_ends[2]};
        mask_special_only(c, logits, allow, 5, c->sp.format == RF_CHAT_QWEN4);
        break;
    }
    case WP_END: {
        const int32_t allow[4] = {c->eos,
                                  c->sp.format == RF_CHAT_INKLING ? c->sp.eos : c->sp.turn_ends[0],
                                  c->sp.turn_ends[1], c->sp.turn_ends[2]};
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
        if (token == c->sp.eom) {
            c->saw_think = true;
            c->phase = WP_MUSE_NEXT;
        }
        return;
    }
    const bool ended = (c->sp.format == RF_CHAT_INKLING && token == c->sp.end) ||
                       (c->sp.format != RF_CHAT_INKLING && token == c->sp.think_end);
    if (!ended) {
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
        if (token != c->sp.message) {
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
    if (c->sp.format == RF_CHAT_INKLING && token == c->sp.header) {
        c->phase = WP_INK_HDR;
        c->prefix_len = 0;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && token == c->sp.think) {
        c->phase = WP_THINK;
    } else if (c->mode == MODE_TOOL && token == c->sp.call) {
        c->phase = WP_PREFIX;
        c->prefix_len = 0;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_JSON && !is_spec) {
        start_json_node(c, c->root_node);
        const struct rf_vocab_index *v = c->vocab;
        const uint32_t st = v->offsets[token];
        (void)frontier_step_bytes(&c->prog, &c->jf, v->bytes + st, v->offsets[token + 1] - st,
                                  &c->jf);
    }
}

static void accept_json(struct rf_constraint *c, int32_t token, bool is_spec)
{
    if (!is_spec) {
        const struct rf_vocab_index *v = c->vocab;
        const uint32_t st = v->offsets[token];
        (void)frontier_step_bytes(&c->prog, &c->jf, v->bytes + st, v->offsets[token + 1] - st,
                                  &c->jf);
        return;
    }
    if (c->sp.format == RF_CHAT_INKLING && token == c->sp.end) {
        c->phase = c->mode == MODE_TOOL ? WP_POST_CALL : WP_END;
    } else if (c->sp.format == RF_CHAT_NEMOCHONK && c->mode == MODE_TOOL && token == c->sp.call) {
        c->phase = WP_PREFIX;
        c->prefix_len = 0;
    } else {
        c->phase = WP_END;
    }
}

static void accept_post_call(struct rf_constraint *c, int32_t token)
{
    const bool next_call = (c->sp.format == RF_CHAT_INKLING && token == c->sp.header) ||
                           (c->sp.format != RF_CHAT_INKLING && token == c->sp.call);
    if (next_call) {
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
        if (token == c->sp.thinking) {
            c->phase = WP_THINK;
        } else if (c->mode == MODE_JSON && token == c->sp.text) {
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
        if (token == c->sp.start) {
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
                if (token == c->sp.eom) {
                    c->saw_think = true;
                    c->phase = WP_MUSE_NEXT;
                } else if (is_turn_end(c, token)) {
                    c->phase = WP_END;
                }
            } else if (token == c->sp.call_end) {
                c->phase = WP_POST_CALL;
            }
        } else {
            const struct rf_vocab_index *v = c->vocab;
            const uint32_t st = v->offsets[token];
            (void)qxml_step_bytes(&c->prog, &c->qxml, v->bytes + st, v->offsets[token + 1] - st,
                                  &c->qxml);
        }
        break;
    case WP_POST_CALL:
        accept_post_call(c, token);
        break;
    case WP_END:
        break;
    }
}

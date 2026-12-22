/*
 * Constrained decoding vocabulary index and JSON-Schema IR compiler
 * (rf_chat_constraint_internal.h).
 */
#include "rf_chat_constraint.h"
#include "rf_chat_constraint_internal.h"

#include "rf_buf.h"
#include "rf_json.h"
#include "rf_tokenizer.h"
#include "rf_vocab.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
        if (!rf_cc_is_json_ws(ch)) {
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

void rf_cc_write_error(char *dst, size_t size, const char *msg)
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

void rf_cc_cfail(struct compile_ctx *c, const char *msg)
{
    if (c->ok) {
        c->ok = false;
        rf_cc_write_error(c->error, c->error_size, msg);
    }
}

uint16_t rf_cc_alloc_node(struct compile_ctx *c, enum schema_kind kind)
{
    if (c->prog->n_nodes >= MAX_NODES) {
        rf_cc_cfail(c, "JSON schema has too many nodes");
        return 0;
    }
    const uint16_t id = c->prog->n_nodes++;
    c->prog->nodes[id] =
        (struct schema_node){.kind = kind, .addl_node = 0, .item_node = 0, .max_items = UINT32_MAX};
    return id;
}

uint32_t rf_cc_intern_bytes(struct compile_ctx *c, const char *s, size_t n)
{
    const uint32_t off = (uint32_t)c->prog->strings.length;
    rf_buf_append(&c->prog->strings, s, n);
    if (c->prog->strings.failed) {
        rf_cc_cfail(c, "out of memory");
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
        rf_cc_cfail(c, "out of memory");
        return;
    }
    struct schema_node *n = &c->prog->nodes[slot];
    n->kind = SC_LITERAL;
    n->lit_off = rf_cc_intern_bytes(c, rf_buf_str(&b), b.length);
    n->lit_len = (uint32_t)b.length;
    rf_buf_free(&b);
}

static void compile_union_into(struct compile_ctx *c, uint16_t slot, const uint16_t *kids,
                               uint16_t count)
{
    if (count == 0) {
        rf_cc_cfail(c, "empty schema union or enum");
        return;
    }
    if (c->prog->n_children + count > MAX_CHILDREN) {
        rf_cc_cfail(c, "JSON schema has too many union branches");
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
        rf_cc_cfail(c, "$ref must be a string");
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
        rf_cc_cfail(c, "only local #/$defs/ or #/definitions/ $ref is supported");
        return nullptr;
    }
    const size_t name_len = ref->length - (size_t)(prefix - ref->text);
    *name_out = prefix;
    *len_out = name_len;
    const struct rf_json *defs = rf_json_get(c->root, defs_key);
    if (defs == nullptr || defs->type != RF_JSON_OBJECT) {
        rf_cc_cfail(c, "$ref target definitions not found");
        return nullptr;
    }
    for (const struct rf_json *d = defs->first; d != nullptr; d = d->next) {
        if (d->key_length == name_len && memcmp(d->key, prefix, name_len) == 0) {
            return d;
        }
    }
    rf_cc_cfail(c, "unresolved $ref in JSON schema");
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
        rf_cc_cfail(c, "too many $defs in JSON schema");
        return 0;
    }
    const uint16_t slot = rf_cc_alloc_node(c, SC_ANY);
    if (!c->ok) {
        return 0;
    }
    const size_t di = c->n_defs++;
    c->def_names[di] = name;
    c->def_lens[di] = name_len;
    c->def_nodes[di] = slot;
    if (q->count >= MAX_NODES) {
        rf_cc_cfail(c, "JSON schema has too many nodes");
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
        rf_cc_cfail(c, "JSON schema nesting too deep");
        return 0;
    }
    if (s == nullptr || s->type != RF_JSON_OBJECT) {
        return 0; /* SC_ANY */
    }
    const struct rf_json *ref = rf_json_get(s, "$ref");
    if (ref != nullptr) {
        return enqueue_ref(c, q, ref, depth);
    }
    const uint16_t slot = rf_cc_alloc_node(c, SC_ANY);
    if (!c->ok) {
        return 0;
    }
    if (q->count >= MAX_NODES) {
        rf_cc_cfail(c, "JSON schema has too many nodes");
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
                rf_cc_cfail(c, "object schema has more than 64 properties");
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
        rf_cc_cfail(c, "JSON schema has too many properties");
        return;
    }
    const uint16_t pstart = c->prog->n_props;
    for (uint16_t i = 0; i < count; i++) {
        c->prog->props[c->prog->n_props++] = (struct schema_prop){
            .name_off = rf_cc_intern_bytes(c, prop_items[i]->key, prop_items[i]->key_length),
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
        rf_cc_cfail(c, "unsupported JSON schema type");
    }
}

static void compile_enum_into(struct compile_ctx *c, uint16_t slot, const struct rf_json *en)
{
    uint16_t kids[64] = {0};
    uint16_t k = 0;
    for (const struct rf_json *v = en->first; v != nullptr && c->ok; v = v->next) {
        if (k >= 64) {
            rf_cc_cfail(c, "enum has too many values");
            return;
        }
        const uint16_t lit = rf_cc_alloc_node(c, SC_LITERAL);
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
            rf_cc_cfail(c, "anyOf/oneOf has too many branches");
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
        const uint16_t kid = rf_cc_alloc_node(c, SC_ANY);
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

uint16_t rf_cc_compile_schema(struct compile_ctx *c, const struct rf_json *s)
{
    struct compile_queue q = {0};
    const uint16_t root = enqueue_schema(c, &q, s, 0);
    for (size_t i = 0; i < q.count && c->ok; i++) {
        compile_schema_node(c, &q, q.items[i]);
    }
    return root;
}

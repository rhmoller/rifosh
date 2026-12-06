#include "rf_json.h"

#include "rf_buf.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- arena */

enum {
    BLOCK_BYTES = 64 * 1024
};

struct rf_json_block {
    struct rf_json_block *next;
    size_t used;
    size_t size;
    alignas(max_align_t) unsigned char data[];
};

static void *arena_alloc(struct rf_json_doc *doc, size_t n)
{
    n = (n + alignof(max_align_t) - 1) & ~(alignof(max_align_t) - 1);
    struct rf_json_block *b = doc->blocks;
    if (b == nullptr || b->size - b->used < n) {
        const size_t size = n > BLOCK_BYTES ? n : BLOCK_BYTES;
        b = malloc(sizeof *b + size);
        if (b == nullptr) {
            return nullptr;
        }
        b->size = size;
        b->used = 0;
        b->next = doc->blocks;
        doc->blocks = b;
    }
    void *p = b->data + b->used;
    b->used += n;
    return p;
}

void rf_json_free(struct rf_json_doc *doc)
{
    struct rf_json_block *b = doc->blocks;
    while (b != nullptr) {
        struct rf_json_block *next = b->next;
        free(b);
        b = next;
    }
    *doc = (struct rf_json_doc){0};
}

/* ---------------------------------------------------------------- parser */

struct parser {
    const char *s;
    size_t n;
    size_t i;
    struct rf_json_doc *doc;
    const char *error;
    bool out_of_memory;
};

static bool fail(struct parser *p, const char *what)
{
    if (p->error == nullptr) {
        p->error = what;
    }
    return false;
}

static bool fail_memory(struct parser *p)
{
    p->out_of_memory = true;
    return fail(p, "out of memory");
}

static void skip_space(struct parser *p)
{
    while (p->i < p->n &&
           (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) {
        p->i++;
    }
}

static bool literal(struct parser *p, const char *word)
{
    const size_t len = strlen(word);
    if (p->n - p->i < len || memcmp(p->s + p->i, word, len) != 0) {
        return fail(p, "invalid literal");
    }
    p->i += len;
    return true;
}

/* The length of the UTF-8 sequence at s (at most n bytes), 0 if it is not valid: no overlong
 * forms, no surrogates, nothing past U+10FFFF. */
static size_t utf8_length(const unsigned char *s, size_t n)
{
    const unsigned c = s[0];
    if (c < 0x80) {
        return 1;
    }
    size_t len = 0;
    uint32_t cp = 0;
    uint32_t min = 0;
    if ((c & 0xE0) == 0xC0) {
        len = 2;
        cp = c & 0x1F;
        min = 0x80;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        cp = c & 0x0F;
        min = 0x800;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        cp = c & 0x07;
        min = 0x10000;
    } else {
        return 0;
    }
    if (n < len) {
        return 0;
    }
    for (size_t k = 1; k < len; k++) {
        if ((s[k] & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (s[k] & 0x3Fu);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return len;
}

static size_t put_utf8(char *out, uint32_t cp)
{
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static bool hex4(struct parser *p, uint32_t *out)
{
    if (p->n - p->i < 4) {
        return fail(p, "short \\u escape");
    }
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        const char c = p->s[p->i++];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') {
            d = (uint32_t)(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = (uint32_t)(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = (uint32_t)(c - 'A' + 10);
        } else {
            return fail(p, "bad \\u escape");
        }
        v = v << 4 | d;
    }
    *out = v;
    return true;
}

/* A \u escape (the "\u" consumed): one code point, from a surrogate pair if need be. */
static bool unicode_escape(struct parser *p, uint32_t *cp)
{
    uint32_t hi = 0;
    if (!hex4(p, &hi)) {
        return false;
    }
    if (hi >= 0xDC00 && hi <= 0xDFFF) {
        return fail(p, "lone low surrogate");
    }
    if (hi < 0xD800 || hi > 0xDBFF) {
        *cp = hi;
        return true;
    }
    uint32_t lo = 0;
    if (p->n - p->i < 2 || p->s[p->i] != '\\' || p->s[p->i + 1] != 'u') {
        return fail(p, "lone high surrogate");
    }
    p->i += 2;
    if (!hex4(p, &lo)) {
        return false;
    }
    if (lo < 0xDC00 || lo > 0xDFFF) {
        return fail(p, "lone high surrogate");
    }
    *cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
    return true;
}

static char simple_escape(char c)
{
    switch (c) {
    case '"':
        return '"';
    case '\\':
        return '\\';
    case '/':
        return '/';
    case 'b':
        return '\b';
    case 'f':
        return '\f';
    case 'n':
        return '\n';
    case 'r':
        return '\r';
    case 't':
        return '\t';
    default:
        return 0;
    }
}

/* A string at p->i (on its opening quote), decoded into the arena. Escapes never take more
 * bytes decoded than spelled, so the raw length bounds the output. */
static bool string(struct parser *p, const char **out, size_t *out_length)
{
    p->i++; /* the quote */
    size_t end = p->i;
    while (end < p->n && p->s[end] != '"') {
        end += p->s[end] == '\\' && end + 1 < p->n ? 2 : 1;
    }
    if (end >= p->n) {
        return fail(p, "unterminated string");
    }
    char *d = arena_alloc(p->doc, end - p->i + 1);
    if (d == nullptr) {
        return fail_memory(p);
    }
    size_t len = 0;
    while (p->i < end) {
        const unsigned char c = (unsigned char)p->s[p->i];
        if (c < 0x20) {
            return fail(p, "control character in string");
        }
        if (c != '\\') {
            const size_t k = utf8_length((const unsigned char *)p->s + p->i, end - p->i);
            if (k == 0) {
                return fail(p, "invalid UTF-8");
            }
            memcpy(d + len, p->s + p->i, k);
            len += k;
            p->i += k;
            continue;
        }
        const char e = p->s[p->i + 1];
        p->i += 2;
        if (e == 'u') {
            uint32_t cp = 0;
            if (!unicode_escape(p, &cp)) {
                return false;
            }
            len += put_utf8(d + len, cp);
        } else if (simple_escape(e) != 0) {
            d[len++] = simple_escape(e);
        } else {
            return fail(p, "bad escape");
        }
    }
    if (p->i != end) {
        return fail(p, "bad escape"); /* a \u escape ran past the quote */
    }
    p->i = end + 1;
    d[len] = '\0';
    *out = d;
    *out_length = len;
    return true;
}

static bool is_digit(char c)
{
    return c >= '0' && c <= '9';
}

/* One or more digits at p->i. */
static bool digit_run(struct parser *p)
{
    if (p->i >= p->n || !is_digit(p->s[p->i])) {
        return fail(p, "invalid number");
    }
    while (p->i < p->n && is_digit(p->s[p->i])) {
        p->i++;
    }
    return true;
}

/* "-"? ("0" | digits) */
static bool integer_part(struct parser *p)
{
    if (p->i < p->n && p->s[p->i] == '-') {
        p->i++;
    }
    if (p->i < p->n && p->s[p->i] == '0') {
        p->i++;
        return true;
    }
    return digit_run(p);
}

/* ("." digits)? (("e" | "E") ("+" | "-")? digits)?; *integer false if either came. */
static bool fraction_and_exponent(struct parser *p, bool *integer)
{
    *integer = true;
    if (p->i < p->n && p->s[p->i] == '.') {
        *integer = false;
        p->i++;
        if (!digit_run(p)) {
            return false;
        }
    }
    if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
        *integer = false;
        p->i++;
        if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) {
            p->i++;
        }
        return digit_run(p);
    }
    return true;
}

static bool number(struct parser *p, struct rf_json *v)
{
    const size_t start = p->i;
    bool integer = true;
    if (!integer_part(p) || !fraction_and_exponent(p, &integer)) {
        return false;
    }
    const size_t len = p->i - start;
    char *text = arena_alloc(p->doc, len + 1);
    if (text == nullptr) {
        return fail_memory(p);
    }
    memcpy(text, p->s + start, len);
    text[len] = '\0';
    v->type = RF_JSON_NUMBER;
    v->text = text;
    v->length = len;
    v->number = strtod(text, nullptr);
    v->integer = integer;
    return true;
}

/* A scalar at p->i into v. */
static bool scalar(struct parser *p, struct rf_json *v)
{
    switch (p->s[p->i]) {
    case 'n':
        v->type = RF_JSON_NULL;
        return literal(p, "null");
    case 't':
        v->type = RF_JSON_TRUE;
        return literal(p, "true");
    case 'f':
        v->type = RF_JSON_FALSE;
        return literal(p, "false");
    case '"':
        v->type = RF_JSON_STRING;
        return string(p, &v->text, &v->length);
    default:
        return number(p, v);
    }
}

struct frame {
    struct rf_json *node;
    struct rf_json *last;
};

/* Adds v as the next member of the innermost open container. */
static bool attach(struct parser *p, struct frame *top, struct rf_json *v)
{
    if (top->node->count == RF_JSON_MAX_MEMBERS) {
        return fail(p, "too many members");
    }
    if (top->last == nullptr) {
        top->node->first = v;
    } else {
        top->last->next = v;
    }
    top->last = v;
    top->node->count++;
    return true;
}

/* After a member or an opening bracket: past the ',' to the next member (true, *more set) or
 * past closing brackets until one is followed by ',' or the stack empties. */
static bool after_value(struct parser *p, struct frame *stack, int *depth, bool *more)
{
    for (;;) {
        if (*depth == 0) {
            *more = false;
            return true;
        }
        skip_space(p);
        if (p->i >= p->n) {
            return fail(p, "unexpected end");
        }
        const char close = stack[*depth - 1].node->type == RF_JSON_OBJECT ? '}' : ']';
        if (p->s[p->i] == ',') {
            p->i++;
            *more = true;
            return true;
        }
        if (p->s[p->i] != close) {
            return fail(p, "expected ',' or a closing bracket");
        }
        p->i++;
        (*depth)--;
    }
}

/* An object member's key and its ':' into v, at p->i; then on to the value. */
static bool member_key(struct parser *p, struct rf_json *v)
{
    if (p->s[p->i] != '"' || !string(p, &v->key, &v->key_length)) {
        return fail(p, "expected a key");
    }
    skip_space(p);
    if (p->i >= p->n || p->s[p->i] != ':') {
        return fail(p, "expected ':'");
    }
    p->i++;
    skip_space(p);
    if (p->i >= p->n) {
        return fail(p, "unexpected end");
    }
    return true;
}

/* The '[' or '{' at p->i opens v: pushed, unless it closes at once (*empty). */
static bool open_container(struct parser *p, struct rf_json *v, struct frame *stack, int *depth,
                           bool *empty)
{
    if (*depth == RF_JSON_MAX_DEPTH) {
        return fail(p, "nested too deep");
    }
    const char c = p->s[p->i++];
    v->type = c == '[' ? RF_JSON_ARRAY : RF_JSON_OBJECT;
    skip_space(p);
    *empty = p->i < p->n && p->s[p->i] == (c == '[' ? ']' : '}');
    if (*empty) {
        p->i++;
    } else {
        stack[(*depth)++] = (struct frame){.node = v};
    }
    return true;
}

static bool parse(struct parser *p, struct rf_json **root)
{
    struct frame stack[RF_JSON_MAX_DEPTH];
    int depth = 0;
    for (;;) {
        skip_space(p);
        if (p->i >= p->n) {
            return fail(p, "unexpected end");
        }
        struct rf_json *v = arena_alloc(p->doc, sizeof *v);
        if (v == nullptr) {
            return fail_memory(p);
        }
        *v = (struct rf_json){0};
        if (depth > 0 && stack[depth - 1].node->type == RF_JSON_OBJECT && !member_key(p, v)) {
            return false;
        }
        if (depth == 0) {
            *root = v;
        } else if (!attach(p, &stack[depth - 1], v)) {
            return false;
        }
        const char c = p->s[p->i];
        bool more = false;
        bool empty = false;
        if (c == '[' || c == '{') {
            if (!open_container(p, v, stack, &depth, &empty)) {
                return false;
            }
            if (!empty) {
                continue; /* the first member */
            }
        } else if (!scalar(p, v)) {
            return false;
        }
        if (!after_value(p, stack, &depth, &more)) {
            return false;
        }
        if (!more) {
            return true;
        }
    }
}

/* "JSON: <what> at byte <at>" into error, cut to fit. */
static void report(char *error, size_t error_size, const char *what, size_t at)
{
    if (error == nullptr || error_size == 0) {
        return;
    }
    struct rf_buf b = {0};
    rf_buf_printf(&b, "JSON: %s at byte %zu", what, at);
    const size_t n = b.length < error_size - 1 ? b.length : error_size - 1;
    memcpy(error, rf_buf_str(&b), n);
    error[n] = '\0';
    rf_buf_free(&b);
}

bool rf_json_parse(const char *text, size_t length, struct rf_json_doc *doc, char *error,
                   size_t error_size)
{
    *doc = (struct rf_json_doc){0};
    struct parser p = {.s = text, .n = length, .doc = doc};
    struct rf_json *root = nullptr;
    bool ok = parse(&p, &root);
    if (ok) {
        skip_space(&p);
        if (p.i != p.n) {
            ok = fail(&p, "text after the value");
        }
    }
    if (!ok) {
        report(error, error_size, p.error, p.i);
        rf_json_free(doc);
        doc->out_of_memory = p.out_of_memory;
        return false;
    }
    doc->root = root;
    return true;
}

const struct rf_json *rf_json_get(const struct rf_json *v, const char *key)
{
    if (v == nullptr || v->type != RF_JSON_OBJECT) {
        return nullptr;
    }
    const size_t len = strlen(key);
    const struct rf_json *found = nullptr;
    for (const struct rf_json *m = v->first; m != nullptr; m = m->next) {
        if (m->key_length == len && memcmp(m->key, key, len) == 0) {
            found = m;
        }
    }
    return found;
}

const struct rf_json *rf_json_string(const struct rf_json *v)
{
    return v != nullptr && v->type == RF_JSON_STRING ? v : nullptr;
}

/* ---------------------------------------------------------------- writer */

void rf_json_write_string(struct rf_buf *b, const char *s, size_t length)
{
    rf_buf_append_char(b, '"');
    size_t run = 0; /* bytes copied as they are, pending */
    for (size_t i = 0; i < length; i++) {
        const unsigned char c = (unsigned char)s[i];
        const char *esc = nullptr;
        char hex[7];
        switch (c) {
        case '"':
            esc = "\\\"";
            break;
        case '\\':
            esc = "\\\\";
            break;
        case '\n':
            esc = "\\n";
            break;
        case '\r':
            esc = "\\r";
            break;
        case '\t':
            esc = "\\t";
            break;
        case '\b':
            esc = "\\b";
            break;
        case '\f':
            esc = "\\f";
            break;
        default:
            if (c < 0x20) {
                (void)snprintf(hex, sizeof hex, "\\u%04x", c);
                esc = hex;
            }
            break;
        }
        if (esc == nullptr) {
            run++;
            continue;
        }
        rf_buf_append(b, s + i - run, run);
        run = 0;
        rf_buf_append_str(b, esc);
    }
    rf_buf_append(b, s + length - run, run);
    rf_buf_append_char(b, '"');
}

/* The shortest digits of |x| that read back as x (no trailing zeros), and the power of ten
 * of the first: |x| = d.ddd x 10^exp10. */
static size_t shortest_digits(double x, char digits[static 24], int *exp10)
{
    char sci[40];
    for (int precision = 0; precision < 17; precision++) {
        (void)snprintf(sci, sizeof sci, "%.*e", precision, x);
        if (strtod(sci, nullptr) == x) {
            break;
        }
    }
    /* sci: [-]d[.ddd]e±XX */
    const char *c = sci[0] == '-' ? sci + 1 : sci;
    size_t n = 0;
    for (; *c != 'e'; c++) {
        if (*c != '.') {
            digits[n++] = *c;
        }
    }
    while (n > 1 && digits[n - 1] == '0') {
        n--;
    }
    *exp10 = (int)strtol(c + 1, nullptr, 10);
    return n;
}

static void append_zeros(struct rf_buf *b, int count)
{
    for (int k = 0; k < count; k++) {
        rf_buf_append_char(b, '0');
    }
}

/* Python's repr of a double: fixed notation from 1e-4 up to below 1e16, else d.ddde+XX. */
void rf_json_write_double(struct rf_buf *b, double x)
{
    if (isnan(x)) {
        rf_buf_append_str(b, "NaN");
        return;
    }
    if (isinf(x)) {
        rf_buf_append_str(b, x < 0 ? "-Infinity" : "Infinity");
        return;
    }
    if (signbit(x)) {
        rf_buf_append_char(b, '-');
    }
    char digits[24] = {0};
    int exp10 = 0;
    const size_t n = shortest_digits(x, digits, &exp10);
    const int point = exp10 + 1; /* |x| = 0.ddd x 10^point */
    if (point > 16 || point < -3) {
        rf_buf_append_char(b, digits[0]);
        if (n > 1) {
            rf_buf_append_char(b, '.');
            rf_buf_append(b, digits + 1, n - 1);
        }
        rf_buf_printf(b, "e%c%02d", exp10 < 0 ? '-' : '+', abs(exp10));
    } else if (point <= 0) {
        rf_buf_append_str(b, "0.");
        append_zeros(b, -point);
        rf_buf_append(b, digits, n);
    } else if ((size_t)point < n) {
        rf_buf_append(b, digits, (size_t)point);
        rf_buf_append_char(b, '.');
        rf_buf_append(b, digits + point, n - (size_t)point);
    } else {
        rf_buf_append(b, digits, n);
        append_zeros(b, point - (int)n);
        rf_buf_append_str(b, ".0");
    }
}

static void write_scalar(struct rf_buf *b, const struct rf_json *v)
{
    switch (v->type) {
    case RF_JSON_NULL:
        rf_buf_append_str(b, "null");
        break;
    case RF_JSON_TRUE:
        rf_buf_append_str(b, "true");
        break;
    case RF_JSON_FALSE:
        rf_buf_append_str(b, "false");
        break;
    case RF_JSON_STRING:
        rf_json_write_string(b, v->text, v->length);
        break;
    case RF_JSON_NUMBER:
        if (!v->integer) {
            rf_json_write_double(b, v->number);
        } else if (v->length == 2 && v->text[0] == '-' && v->text[1] == '0') {
            rf_buf_append_char(b, '0');
        } else {
            rf_buf_append(b, v->text, v->length);
        }
        break;
    default:
        break;
    }
}

static bool same_key(const struct rf_json *a, const struct rf_json *b)
{
    return a->key_length == b->key_length && memcmp(a->key, b->key, a->key_length) == 0;
}

static int key_order(const struct rf_json *a, const struct rf_json *b)
{
    const size_t n = a->key_length < b->key_length ? a->key_length : b->key_length;
    const int c = memcmp(a->key, b->key, n);
    if (c != 0) {
        return c;
    }
    return (a->key_length > b->key_length) - (a->key_length < b->key_length);
}

/* The members of an object as written: one per key, where it first came, with the last value
 * given for it; sorted by key if asked (UTF-8 byte order is code point order). For an array,
 * its members. A malloc'd list of count pointers, each with the key of the first and the value of
 * the last of its key. */
struct member {
    const struct rf_json *key;
    const struct rf_json *value;
};

static int compare_members(const void *pa, const void *pb)
{
    const struct member *a = pa;
    const struct member *b = pb;
    return key_order(a->key, b->key);
}

static struct member *members(const struct rf_json *v, bool sort, uint32_t *count)
{
    const uint32_t capacity = v->count > 0 ? v->count : 1;
    struct member *m = malloc(capacity * sizeof *m);
    if (m == nullptr) {
        return nullptr;
    }
    uint32_t n = 0;
    for (const struct rf_json *c = v->first; c != nullptr; c = c->next) {
        uint32_t k = 0;
        while (v->type == RF_JSON_OBJECT && k < n && !same_key(m[k].key, c)) {
            k++;
        }
        if (v->type == RF_JSON_OBJECT && k < n) {
            m[k].value = c;
        } else if (n < capacity) { /* always: count is the number of members */
            m[n++] = (struct member){.key = c, .value = c};
        }
    }
    if (sort && v->type == RF_JSON_OBJECT) {
        qsort(m, n, sizeof *m, compare_members);
    }
    *count = n;
    return m;
}

struct write_frame {
    const struct rf_json *node;
    struct member *members;
    uint32_t count;
    uint32_t at;
};

/* Writes v, or opens it onto the stack if it is an array or object. */
static void write_open(struct rf_buf *b, const struct rf_json *v, struct rf_json_style style,
                       struct write_frame *stack, int *depth)
{
    if (v->type != RF_JSON_ARRAY && v->type != RF_JSON_OBJECT) {
        write_scalar(b, v);
        return;
    }
    if (*depth == RF_JSON_MAX_DEPTH + 1) {
        b->failed = true; /* deeper than any parsed value */
        return;
    }
    rf_buf_append_char(b, v->type == RF_JSON_ARRAY ? '[' : '{');
    struct write_frame *f = &stack[(*depth)++];
    *f = (struct write_frame){.node = v};
    f->members = members(v, style.sort_keys, &f->count);
    if (f->members == nullptr) {
        b->failed = true;
    }
}

void rf_json_write(struct rf_buf *b, const struct rf_json *v, struct rf_json_style style)
{
    const char *comma = style.compact ? "," : ", ";
    const char *colon = style.compact ? ":" : ": ";
    struct write_frame stack[RF_JSON_MAX_DEPTH + 1];
    int depth = 0;
    const struct rf_json *next = v;
    for (;;) {
        if (next != nullptr) {
            write_open(b, next, style, stack, &depth);
            next = nullptr;
        }
        if (depth == 0 || b->failed) {
            break;
        }
        struct write_frame *top = &stack[depth - 1];
        if (top->members == nullptr || top->at == top->count) {
            rf_buf_append_char(b, top->node->type == RF_JSON_ARRAY ? ']' : '}');
            free(top->members);
            depth--;
            continue;
        }
        const struct member *m = &top->members[top->at++];
        if (top->at > 1) {
            rf_buf_append_str(b, comma);
        }
        if (top->node->type == RF_JSON_OBJECT) {
            rf_json_write_string(b, m->key->key, m->key->key_length);
            rf_buf_append_str(b, colon);
        }
        next = m->value;
    }
    while (depth > 0) {
        free(stack[--depth].members);
    }
}

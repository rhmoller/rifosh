#include "rf_tokenizer.h"

#include "rf_buf.h"
#include "rf_file.h"
#include "rf_gguf.h"
#include "rf_unicode_classes.h"
#include "rf_vocab.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* tokenizer.ggml.token_type values (llama.cpp's llama_token_type) */
enum {
    TYPE_UNKNOWN = 2,
    TYPE_CONTROL = 3,
    TYPE_USER_DEFINED = 4,
};

struct rf_merge {
    const char *left; /* "left right", in the file image */
    uint32_t left_size;
    uint32_t right_size;
};

/* ---------------------------------------------------------------- hashing */

static uint64_t hash_bytes(uint64_t h, const char *s, size_t n)
{
    for (size_t i = 0; i < n; i++) { /* FNV-1a */
        h = (h ^ (unsigned char)s[i]) * 0x100000001B3ULL;
    }
    return h;
}

static constexpr uint64_t hash_seed = 0xCBF29CE484222325ULL;

static uint64_t hash_pair(const char *left, size_t left_size, const char *right, size_t right_size)
{
    const uint64_t h = hash_bytes(hash_seed, left, left_size);
    return hash_bytes(h * 0x9E3779B97F4A7C15ULL + left_size, right, right_size);
}

/* A power of two at least twice n. */
static size_t table_size(size_t n)
{
    size_t size = 16;
    while (size < 2 * n) {
        size *= 2;
    }
    return size;
}

static bool token_is(const struct rf_tokenizer *t, uint32_t id, const char *text, size_t length)
{
    const struct rf_gguf_string s = t->vocab.tokens[id];
    return s.size == length && (length == 0 || memcmp(s.data, text, length) == 0);
}

int32_t rf_tokenizer_find(const struct rf_tokenizer *t, const char *text, size_t length)
{
    for (size_t i = hash_bytes(hash_seed, text, length) & t->token_mask;;
         i = (i + 1) & t->token_mask) {
        const uint32_t slot = t->token_slots[i];
        if (slot == 0) {
            return -1;
        }
        if (token_is(t, slot - 1, text, length)) {
            return (int32_t)(slot - 1);
        }
    }
}

/* The rank of merging left with right, or -1. */
static int32_t merge_rank(const struct rf_tokenizer *t, const char *left, size_t left_size,
                          const char *right, size_t right_size)
{
    for (size_t i = hash_pair(left, left_size, right, right_size) & t->merge_mask;;
         i = (i + 1) & t->merge_mask) {
        const uint32_t slot = t->merge_slots[i];
        if (slot == 0) {
            return -1;
        }
        const struct rf_merge *m = &t->merges[slot - 1];
        if (m->left_size == left_size && m->right_size == right_size &&
            memcmp(m->left, left, left_size) == 0 &&
            memcmp(m->left + left_size + 1, right, right_size) == 0) {
            return (int32_t)(slot - 1);
        }
    }
}

/* ---------------------------------------------------------------- loading */

static int32_t type_of(const struct rf_tokenizer *t, size_t id)
{
    int32_t type = 0;
    memcpy(&type, t->types + id * sizeof type, sizeof type);
    return type;
}

static bool special_type(int32_t type)
{
    return type == TYPE_CONTROL || type == TYPE_USER_DEFINED || type == TYPE_UNKNOWN;
}

bool rf_tokenizer_is_control(const struct rf_tokenizer *t, int32_t id)
{
    if (id < 0 || (size_t)id >= t->vocab.count || t->types == nullptr) {
        return false;
    }
    const int32_t type = type_of(t, (size_t)id);
    return type == TYPE_CONTROL || type == TYPE_UNKNOWN;
}

/* Copies message into error, cut to fit. */
static bool fail(char *error, size_t size, const char *message)
{
    if (size > 0) {
        const size_t n = strnlen(message, size - 1);
        memcpy(error, message, n);
        error[n] = '\0';
    }
    return false;
}

/* Every token's text in the table; a later duplicate wins, as in llama.cpp's map. */
static bool index_tokens(struct rf_tokenizer *t)
{
    const size_t size = table_size(t->vocab.count);
    t->token_slots = calloc(size, sizeof *t->token_slots);
    if (t->token_slots == nullptr) {
        return false;
    }
    t->token_mask = size - 1;
    for (uint32_t id = 0; id < t->vocab.count; id++) {
        const struct rf_gguf_string s = t->vocab.tokens[id];
        size_t i = hash_bytes(hash_seed, s.data, s.size) & t->token_mask;
        while (t->token_slots[i] != 0 && !token_is(t, t->token_slots[i] - 1, s.data, s.size)) {
            i = (i + 1) & t->token_mask;
        }
        t->token_slots[i] = id + 1;
    }
    return true;
}

/* tokenizer.ggml.merges, "left right" each, split at the first space after the first byte,
 * as llama.cpp does; the first of two equal merges keeps its rank. */
static bool index_merges(struct rf_tokenizer *t, const struct rf_gguf_array *a)
{
    t->merges = calloc((size_t)a->count, sizeof *t->merges);
    const size_t size = table_size((size_t)a->count);
    t->merge_slots = calloc(size, sizeof *t->merge_slots);
    if (t->merges == nullptr || t->merge_slots == nullptr) {
        return false;
    }
    t->merge_mask = size - 1;
    size_t at = 0;
    for (size_t r = 0; r < a->count; r++) {
        uint64_t length = 0;
        memcpy(&length, a->data + at, sizeof length); /* the reader checked the layout */
        const char *text = (const char *)a->data + at + sizeof length;
        at += sizeof length + (size_t)length;
        const char *space = length > 1 ? memchr(text + 1, ' ', (size_t)length - 1) : nullptr;
        if (space == nullptr || length > UINT32_MAX) {
            continue; /* llama.cpp keys it ("", ""): no pair of symbols matches that */
        }
        const uint32_t left = (uint32_t)(space - text);
        const uint32_t right = (uint32_t)(length - left - 1);
        size_t i = hash_pair(text, left, space + 1, right) & t->merge_mask;
        bool seen = false;
        while (t->merge_slots[i] != 0 && !seen) {
            const struct rf_merge *m = &t->merges[t->merge_slots[i] - 1];
            seen = m->left_size == left && m->right_size == right &&
                   memcmp(m->left, text, (size_t)length) == 0;
            i = (i + 1) & t->merge_mask;
        }
        if (!seen) {
            t->merges[r] = (struct rf_merge){text, left, right};
            t->merge_slots[i] = (uint32_t)r + 1;
        }
    }
    t->merge_count = (size_t)a->count;
    return true;
}

/* Longest first, then by id; an insertion sort, for the few special tokens. */
static void sort_special(int32_t *ids, size_t n, const struct rf_gguf_string *tokens)
{
    for (size_t i = 1; i < n; i++) {
        const int32_t id = ids[i];
        size_t j = i;
        while (j > 0 && tokens[ids[j - 1]].size < tokens[id].size) {
            ids[j] = ids[j - 1];
            j--;
        }
        ids[j] = id;
    }
}

static bool index_special(struct rf_tokenizer *t)
{
    size_t n = 0;
    for (size_t id = 0; id < t->vocab.count; id++) {
        n += special_type(type_of(t, id)) && t->vocab.tokens[id].size > 0;
    }
    int32_t *ids = calloc(n > 0 ? n : 1, sizeof *ids);
    if (ids == nullptr) {
        return false;
    }
    size_t count = 0;
    for (size_t id = 0; id < t->vocab.count && count < n; id++) {
        if (special_type(type_of(t, id)) && t->vocab.tokens[id].size > 0) {
            ids[count++] = (int32_t)id;
        }
    }
    sort_special(ids, count, t->vocab.tokens);
    t->special = ids;
    t->special_count = count;
    return true;
}

static const struct rf_gguf_array *array_of(const struct rf_gguf *gguf, const char *key,
                                            enum rf_gguf_value_type type)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(gguf, key);
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.type != type) {
        return nullptr;
    }
    return &kv->value.array;
}

/* The pre-tokenizers by their tokenizer.ggml.pre names. A model with a pre-tokenizer of its
 * own adds a line here and a matcher to `matchers`. */
static const struct {
    const char *name;
    enum rf_pre_tokenizer pre;
} pre_names[] = {
    {"inkling2", RF_PRE_GPT4O},
    {"gpt-4o", RF_PRE_GPT4O},
    {"qwen4", RF_PRE_QWEN35},
    {"qwen35", RF_PRE_QWEN35},
    {"tekken-num3", RF_PRE_TEKKEN_NUM3},
};

/* The pre-tokenizer named `name`, false for one this file does not have. */
static bool pre_named(struct rf_gguf_string name, enum rf_pre_tokenizer *out)
{
    for (size_t i = 0; i < sizeof pre_names / sizeof pre_names[0]; i++) {
        if (rf_gguf_string_eq(name, pre_names[i].name)) {
            *out = pre_names[i].pre;
            return true;
        }
    }
    return false;
}

bool rf_tokenizer_load(const struct rf_gguf *gguf, struct rf_tokenizer *out, char *error,
                       size_t error_size)
{
    *out = (struct rf_tokenizer){0};
    struct rf_gguf_string model = {0};
    struct rf_gguf_string pre = {0};
    enum rf_pre_tokenizer pre_tokenizer = RF_PRE_GPT4O;
    if (!rf_gguf_get_string(gguf, "tokenizer.ggml.model", &model) ||
        !rf_gguf_string_eq(model, "gpt2") ||
        !rf_gguf_get_string(gguf, "tokenizer.ggml.pre", &pre) || !pre_named(pre, &pre_tokenizer)) {
        return fail(error, error_size,
                    "tokenizer: only byte-level BPE with the inkling2, gpt-4o, qwen4, qwen35 or "
                    "tekken-num3 pre-tokenizer");
    }
    const struct rf_gguf_array *types = array_of(gguf, "tokenizer.ggml.token_type", RF_GGUF_I32);
    const struct rf_gguf_array *merges = array_of(gguf, "tokenizer.ggml.merges", RF_GGUF_STRING);
    struct rf_tokenizer t = {0};
    if (!rf_vocab_load(gguf, &t.vocab) || types == nullptr || merges == nullptr ||
        types->count != t.vocab.count || merges->count > UINT32_MAX - 1) {
        rf_vocab_free(&t.vocab);
        return fail(error, error_size, "tokenizer: tokens, token types or merges unreadable");
    }
    t.types = types->data;
    t.pre = pre_tokenizer;
    for (size_t id = 0; id < t.vocab.count; id++) {
        const size_t n = rf_vocab_decode(&t.vocab, (int32_t)id, nullptr, 0);
        t.longest = n > t.longest ? n : t.longest;
    }
    if (!index_tokens(&t) || !index_merges(&t, merges) || !index_special(&t)) {
        rf_tokenizer_free(&t);
        return fail(error, error_size, "tokenizer: out of memory");
    }
    *out = t;
    return true;
}

void rf_tokenizer_free(struct rf_tokenizer *t)
{
    rf_vocab_free(&t->vocab);
    free(t->token_slots);
    free(t->merges);
    free(t->merge_slots);
    free(t->special);
    free(t->owned_pool);
    free(t->owned_types);
    *t = (struct rf_tokenizer){0};
}

/* ------------------------------------------------ HuggingFace tokenizer.json */

struct hf_scan {
    const char *p;
    size_t len;
    size_t pos;
    char *error;
    size_t error_size;
};

struct hf_tok_entry {
    uint32_t id;
    size_t off;
    uint32_t len;
    int32_t type;
};

struct hf_merge_entry {
    size_t off;
    uint32_t left_len;
    uint32_t right_len;
};

struct hf_builder {
    struct rf_buf pool;
    struct hf_tok_entry *vocab;
    size_t vocab_count;
    size_t vocab_cap;
    struct hf_tok_entry *added;
    size_t added_count;
    size_t added_cap;
    struct hf_merge_entry *merges;
    size_t merge_count;
    size_t merge_cap;
    uint32_t max_id;
    bool have_vocab;
    bool have_merges;
};

static void hf_skip_ws(struct hf_scan *s)
{
    while (s->pos < s->len) {
        const char c = s->p[s->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            s->pos++;
        } else {
            break;
        }
    }
}

static bool hf_expect(struct hf_scan *s, char c)
{
    hf_skip_ws(s);
    if (s->pos >= s->len || s->p[s->pos] != c) {
        return fail(s->error, s->error_size, "tokenizer.json: unexpected character");
    }
    s->pos++;
    return true;
}

static int hf_hex(char c)
{
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static bool hf_u4(struct hf_scan *s, uint32_t *out)
{
    if (s->len - s->pos < 4U) {
        return fail(s->error, s->error_size, "tokenizer.json: truncated \\u escape");
    }
    uint32_t v = 0;
    for (size_t i = 0; i < 4U; i++) {
        const int h = hf_hex(s->p[s->pos + i]);
        if (h < 0) {
            return fail(s->error, s->error_size, "tokenizer.json: bad \\u escape");
        }
        v = (v << 4) | (uint32_t)h;
    }
    s->pos += 4U;
    *out = v;
    return true;
}

static void hf_push_utf8(struct rf_buf *b, uint32_t cp)
{
    if (cp < 0x80U) {
        rf_buf_append_char(b, (char)cp);
    } else if (cp < 0x800U) {
        rf_buf_append_char(b, (char)(0xC0U | (cp >> 6)));
        rf_buf_append_char(b, (char)(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        rf_buf_append_char(b, (char)(0xE0U | (cp >> 12)));
        rf_buf_append_char(b, (char)(0x80U | ((cp >> 6) & 0x3FU)));
        rf_buf_append_char(b, (char)(0x80U | (cp & 0x3FU)));
    } else {
        rf_buf_append_char(b, (char)(0xF0U | (cp >> 18)));
        rf_buf_append_char(b, (char)(0x80U | ((cp >> 12) & 0x3FU)));
        rf_buf_append_char(b, (char)(0x80U | ((cp >> 6) & 0x3FU)));
        rf_buf_append_char(b, (char)(0x80U | (cp & 0x3FU)));
    }
}

/* Parses a JSON string; appends decoded bytes to `dst` if non-null, setting *off and *out_len. */
static bool hf_string(struct hf_scan *s, struct rf_buf *dst, size_t *off, size_t *out_len)
{
    if (!hf_expect(s, '"')) {
        return false;
    }
    const size_t start = dst != nullptr ? dst->length : 0;
    while (s->pos < s->len) {
        const unsigned char c = (unsigned char)s->p[s->pos++];
        if (c == '"') {
            if (dst != nullptr && dst->failed) {
                return fail(s->error, s->error_size, "tokenizer.json: out of memory");
            }
            if (off != nullptr) {
                *off = start;
            }
            if (out_len != nullptr) {
                *out_len = dst != nullptr ? dst->length - start : 0;
            }
            return true;
        }
        if (c < 0x20U) {
            return fail(s->error, s->error_size, "tokenizer.json: control char in string");
        }
        if (c != '\\') {
            if (dst != nullptr) {
                rf_buf_append_char(dst, (char)c);
            }
            continue;
        }
        if (s->pos >= s->len) {
            return fail(s->error, s->error_size, "tokenizer.json: truncated escape");
        }
        const char esc = s->p[s->pos++];
        char ch = 0;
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
        case 'u': {
            uint32_t cp = 0;
            if (!hf_u4(s, &cp)) {
                return false;
            }
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
                if (s->len - s->pos < 2U || s->p[s->pos] != '\\' || s->p[s->pos + 1] != 'u') {
                    return fail(s->error, s->error_size, "tokenizer.json: lone surrogate");
                }
                s->pos += 2U;
                uint32_t lo = 0;
                if (!hf_u4(s, &lo) || lo < 0xDC00U || lo > 0xDFFFU) {
                    return fail(s->error, s->error_size, "tokenizer.json: bad surrogate");
                }
                cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
            } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                return fail(s->error, s->error_size, "tokenizer.json: lone low surrogate");
            }
            if (dst != nullptr) {
                hf_push_utf8(dst, cp);
            }
            continue;
        }
        default:
            return fail(s->error, s->error_size, "tokenizer.json: bad escape");
        }
        if (dst != nullptr) {
            rf_buf_append_char(dst, ch);
        }
    }
    return fail(s->error, s->error_size, "tokenizer.json: unterminated string");
}

static bool hf_uint32(struct hf_scan *s, uint32_t *out)
{
    hf_skip_ws(s);
    if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
        return fail(s->error, s->error_size, "tokenizer.json: expected integer");
    }
    uint64_t v = 0;
    while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
        v = v * 10U + (uint64_t)(s->p[s->pos++] - '0');
        if (v > (uint64_t)INT32_MAX) {
            return fail(s->error, s->error_size, "tokenizer.json: token id too large");
        }
    }
    *out = (uint32_t)v;
    return true;
}

static bool hf_bool(struct hf_scan *s, bool *out)
{
    hf_skip_ws(s);
    if (s->len - s->pos >= 4U && memcmp(s->p + s->pos, "true", 4) == 0) {
        s->pos += 4U;
        *out = true;
        return true;
    }
    if (s->len - s->pos >= 5U && memcmp(s->p + s->pos, "false", 5) == 0) {
        s->pos += 5U;
        *out = false;
        return true;
    }
    return fail(s->error, s->error_size, "tokenizer.json: expected bool");
}

static bool hf_skip_value(struct hf_scan *s, uint32_t depth);

static bool hf_skip_number(struct hf_scan *s)
{
    if (s->pos < s->len && s->p[s->pos] == '-') {
        s->pos++;
    }
    if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
        return fail(s->error, s->error_size, "tokenizer.json: bad number");
    }
    while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
        s->pos++;
    }
    if (s->pos < s->len && s->p[s->pos] == '.') {
        s->pos++;
        if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
            return fail(s->error, s->error_size, "tokenizer.json: bad fraction");
        }
        while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
            s->pos++;
        }
    }
    if (s->pos < s->len && (s->p[s->pos] == 'e' || s->p[s->pos] == 'E')) {
        s->pos++;
        if (s->pos < s->len && (s->p[s->pos] == '+' || s->p[s->pos] == '-')) {
            s->pos++;
        }
        if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
            return fail(s->error, s->error_size, "tokenizer.json: bad exponent");
        }
        while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
            s->pos++;
        }
    }
    return true;
}

static bool hf_skip_value(struct hf_scan *s, uint32_t depth)
{
    if (depth > 48U) {
        return fail(s->error, s->error_size, "tokenizer.json: nesting too deep");
    }
    hf_skip_ws(s);
    if (s->pos >= s->len) {
        return fail(s->error, s->error_size, "tokenizer.json: unexpected EOF");
    }
    const char c = s->p[s->pos];
    if (c == '"') {
        return hf_string(s, nullptr, nullptr, nullptr);
    }
    if (c == '{') {
        s->pos++;
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == '}') {
            s->pos++;
            return true;
        }
        for (;;) {
            if (!hf_string(s, nullptr, nullptr, nullptr) || !hf_expect(s, ':') ||
                !hf_skip_value(s, depth + 1U)) {
                return false;
            }
            hf_skip_ws(s);
            if (s->pos < s->len && s->p[s->pos] == ',') {
                s->pos++;
                continue;
            }
            return hf_expect(s, '}');
        }
    }
    if (c == '[') {
        s->pos++;
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ']') {
            s->pos++;
            return true;
        }
        for (;;) {
            if (!hf_skip_value(s, depth + 1U)) {
                return false;
            }
            hf_skip_ws(s);
            if (s->pos < s->len && s->p[s->pos] == ',') {
                s->pos++;
                continue;
            }
            return hf_expect(s, ']');
        }
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return hf_skip_number(s);
    }
    if (s->len - s->pos >= 4U && memcmp(s->p + s->pos, "true", 4) == 0) {
        s->pos += 4U;
        return true;
    }
    if (s->len - s->pos >= 5U && memcmp(s->p + s->pos, "false", 5) == 0) {
        s->pos += 5U;
        return true;
    }
    if (s->len - s->pos >= 4U && memcmp(s->p + s->pos, "null", 4) == 0) {
        s->pos += 4U;
        return true;
    }
    return fail(s->error, s->error_size, "tokenizer.json: unexpected token");
}

static bool hf_key_eq(const struct rf_buf *b, size_t off, size_t len, const char *lit)
{
    return len == strlen(lit) && (len == 0 || memcmp(b->data + off, lit, len) == 0);
}

static bool hf_push_tok(struct hf_tok_entry **arr, size_t *count, size_t *cap,
                        struct hf_tok_entry e)
{
    if (*count == *cap) {
        const size_t ncap = *cap == 0 ? 1024U : *cap * 2U;
        struct hf_tok_entry *na = realloc(*arr, ncap * sizeof *na);
        if (na == nullptr) {
            return false;
        }
        *arr = na;
        *cap = ncap;
    }
    (*arr)[(*count)++] = e;
    return true;
}

static bool hf_push_merge(struct hf_builder *b, struct hf_merge_entry e)
{
    if (b->merge_count == b->merge_cap) {
        const size_t ncap = b->merge_cap == 0 ? 1024U : b->merge_cap * 2U;
        struct hf_merge_entry *nm = realloc(b->merges, ncap * sizeof *nm);
        if (nm == nullptr) {
            return false;
        }
        b->merges = nm;
        b->merge_cap = ncap;
    }
    b->merges[b->merge_count++] = e;
    return true;
}

static bool hf_parse_added_tokens(struct hf_scan *s, struct hf_builder *b)
{
    if (!hf_expect(s, '[')) {
        return false;
    }
    hf_skip_ws(s);
    if (s->pos < s->len && s->p[s->pos] == ']') {
        s->pos++;
        return true;
    }
    struct rf_buf keybuf = {0};
    for (;;) {
        if (!hf_expect(s, '{')) {
            free(keybuf.data);
            return false;
        }
        bool have_id = false;
        bool have_content = false;
        bool is_special = false;
        uint32_t id = 0;
        size_t off = 0;
        size_t len = 0;
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == '}') {
            s->pos++;
        } else {
            for (;;) {
                keybuf.length = 0;
                size_t klen = 0;
                if (!hf_string(s, &keybuf, nullptr, &klen) || !hf_expect(s, ':')) {
                    free(keybuf.data);
                    return false;
                }
                if (hf_key_eq(&keybuf, 0, klen, "id")) {
                    if (!hf_uint32(s, &id)) {
                        free(keybuf.data);
                        return false;
                    }
                    have_id = true;
                } else if (hf_key_eq(&keybuf, 0, klen, "content")) {
                    if (!hf_string(s, &b->pool, &off, &len)) {
                        free(keybuf.data);
                        return false;
                    }
                    have_content = true;
                } else if (hf_key_eq(&keybuf, 0, klen, "special")) {
                    if (!hf_bool(s, &is_special)) {
                        free(keybuf.data);
                        return false;
                    }
                } else {
                    if (!hf_skip_value(s, 2U)) {
                        free(keybuf.data);
                        return false;
                    }
                }
                hf_skip_ws(s);
                if (s->pos < s->len && s->p[s->pos] == ',') {
                    s->pos++;
                    continue;
                }
                if (!hf_expect(s, '}')) {
                    free(keybuf.data);
                    return false;
                }
                break;
            }
        }
        if (have_id && have_content) {
            if (len > UINT32_MAX || id > 4000000U) {
                free(keybuf.data);
                return fail(s->error, s->error_size, "tokenizer.json: added token out of range");
            }
            const struct hf_tok_entry e = {
                .id = id,
                .off = off,
                .len = (uint32_t)len,
                .type = is_special ? TYPE_CONTROL : TYPE_USER_DEFINED,
            };
            if (!hf_push_tok(&b->added, &b->added_count, &b->added_cap, e)) {
                free(keybuf.data);
                return fail(s->error, s->error_size, "tokenizer.json: out of memory");
            }
            if (id > b->max_id) {
                b->max_id = id;
            }
        }
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ',') {
            s->pos++;
            continue;
        }
        free(keybuf.data);
        return hf_expect(s, ']');
    }
}

static bool hf_parse_vocab(struct hf_scan *s, struct hf_builder *b)
{
    if (!hf_expect(s, '{')) {
        return false;
    }
    b->have_vocab = true;
    hf_skip_ws(s);
    if (s->pos < s->len && s->p[s->pos] == '}') {
        s->pos++;
        return true;
    }
    for (;;) {
        size_t off = 0;
        size_t len = 0;
        uint32_t id = 0;
        if (!hf_string(s, &b->pool, &off, &len) || !hf_expect(s, ':') || !hf_uint32(s, &id)) {
            return false;
        }
        if (len > UINT32_MAX || id > 4000000U) {
            return fail(s->error, s->error_size, "tokenizer.json: vocab id out of range");
        }
        const struct hf_tok_entry e = {.id = id, .off = off, .len = (uint32_t)len, .type = 1};
        if (!hf_push_tok(&b->vocab, &b->vocab_count, &b->vocab_cap, e)) {
            return fail(s->error, s->error_size, "tokenizer.json: out of memory");
        }
        if (id > b->max_id) {
            b->max_id = id;
        }
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ',') {
            s->pos++;
            continue;
        }
        return hf_expect(s, '}');
    }
}

static bool hf_parse_merges(struct hf_scan *s, struct hf_builder *b)
{
    if (!hf_expect(s, '[')) {
        return false;
    }
    b->have_merges = true;
    hf_skip_ws(s);
    if (s->pos < s->len && s->p[s->pos] == ']') {
        s->pos++;
        return true;
    }
    for (;;) {
        hf_skip_ws(s);
        if (s->pos >= s->len) {
            return fail(s->error, s->error_size, "tokenizer.json: truncated merges");
        }
        if (s->p[s->pos] == '[') {
            /* HF tokenizers >= 0.20 format: ["left", "right"] */
            s->pos++;
            size_t loff = 0;
            size_t llen = 0;
            size_t rlen = 0;
            if (!hf_string(s, &b->pool, &loff, &llen)) {
                return false;
            }
            rf_buf_append_char(&b->pool, ' ');
            if (!hf_expect(s, ',') || !hf_string(s, &b->pool, nullptr, &rlen) ||
                !hf_expect(s, ']')) {
                return false;
            }
            if (b->pool.failed) {
                return fail(s->error, s->error_size, "tokenizer.json: out of memory");
            }
            if (llen <= UINT32_MAX && rlen <= UINT32_MAX && llen > 0 && rlen > 0) {
                if (!hf_push_merge(b, (struct hf_merge_entry){
                                          .off = loff,
                                          .left_len = (uint32_t)llen,
                                          .right_len = (uint32_t)rlen,
                                      })) {
                    return fail(s->error, s->error_size, "tokenizer.json: out of memory");
                }
            }
        } else {
            /* Legacy format: "left right" */
            size_t off = 0;
            size_t len = 0;
            if (!hf_string(s, &b->pool, &off, &len)) {
                return false;
            }
            const char *txt = b->pool.data + off;
            const char *sp = len > 1U ? memchr(txt + 1, ' ', len - 1U) : nullptr;
            if (sp != nullptr && len <= UINT32_MAX) {
                const uint32_t left = (uint32_t)(sp - txt);
                const uint32_t right = (uint32_t)(len - left - 1U);
                if (right > 0 &&
                    !hf_push_merge(b, (struct hf_merge_entry){
                                          .off = off,
                                          .left_len = left,
                                          .right_len = right,
                                      })) {
                    return fail(s->error, s->error_size, "tokenizer.json: out of memory");
                }
            }
        }
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ',') {
            s->pos++;
            continue;
        }
        return hf_expect(s, ']');
    }
}

static bool hf_parse_model(struct hf_scan *s, struct hf_builder *b)
{
    if (!hf_expect(s, '{')) {
        return false;
    }
    hf_skip_ws(s);
    if (s->pos < s->len && s->p[s->pos] == '}') {
        s->pos++;
        return true;
    }
    struct rf_buf keybuf = {0};
    for (;;) {
        keybuf.length = 0;
        size_t klen = 0;
        if (!hf_string(s, &keybuf, nullptr, &klen) || !hf_expect(s, ':')) {
            free(keybuf.data);
            return false;
        }
        if (hf_key_eq(&keybuf, 0, klen, "vocab")) {
            if (!hf_parse_vocab(s, b)) {
                free(keybuf.data);
                return false;
            }
        } else if (hf_key_eq(&keybuf, 0, klen, "merges")) {
            if (!hf_parse_merges(s, b)) {
                free(keybuf.data);
                return false;
            }
        } else {
            if (!hf_skip_value(s, 2U)) {
                free(keybuf.data);
                return false;
            }
        }
        hf_skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ',') {
            s->pos++;
            continue;
        }
        free(keybuf.data);
        return hf_expect(s, '}');
    }
}

static bool index_hf_merges(struct rf_tokenizer *t, const struct hf_builder *b)
{
    const size_t n = b->merge_count;
    t->merges = calloc(n > 0 ? n : 1U, sizeof *t->merges);
    const size_t size = table_size(n);
    t->merge_slots = calloc(size, sizeof *t->merge_slots);
    if (t->merges == nullptr || t->merge_slots == nullptr) {
        return false;
    }
    t->merge_mask = size - 1U;
    for (size_t r = 0; r < n; r++) {
        const struct hf_merge_entry *me = &b->merges[r];
        const char *text = t->owned_pool + me->off;
        const uint32_t left = me->left_len;
        const uint32_t right = me->right_len;
        size_t i = hash_pair(text, left, text + left + 1U, right) & t->merge_mask;
        bool seen = false;
        while (t->merge_slots[i] != 0 && !seen) {
            const struct rf_merge *m = &t->merges[t->merge_slots[i] - 1U];
            seen = m->left_size == left && m->right_size == right &&
                   memcmp(m->left, text, (size_t)left + 1U + right) == 0;
            i = (i + 1U) & t->merge_mask;
        }
        if (!seen) {
            t->merges[r] = (struct rf_merge){text, left, right};
            t->merge_slots[i] = (uint32_t)r + 1U;
        }
    }
    t->merge_count = n;
    return true;
}

bool rf_tokenizer_parse_hf(const uint8_t *json, size_t length, enum rf_pre_tokenizer pre,
                           struct rf_tokenizer *out, char *error, size_t error_size)
{
    *out = (struct rf_tokenizer){0};
    if (json == nullptr || length == 0) {
        return fail(error, error_size, "tokenizer.json: empty input");
    }
    struct hf_scan s = {
        .p = (const char *)json,
        .len = length,
        .pos = 0,
        .error = error,
        .error_size = error_size,
    };
    struct hf_builder b = {0};
    struct rf_buf keybuf = {0};
    bool ok = hf_expect(&s, '{');
    if (ok) {
        hf_skip_ws(&s);
        if (s.pos < s.len && s.p[s.pos] == '}') {
            s.pos++;
        } else {
            for (;;) {
                keybuf.length = 0;
                size_t klen = 0;
                if (!hf_string(&s, &keybuf, nullptr, &klen) || !hf_expect(&s, ':')) {
                    ok = false;
                    break;
                }
                if (hf_key_eq(&keybuf, 0, klen, "added_tokens")) {
                    ok = hf_parse_added_tokens(&s, &b);
                } else if (hf_key_eq(&keybuf, 0, klen, "model")) {
                    ok = hf_parse_model(&s, &b);
                } else {
                    ok = hf_skip_value(&s, 1U);
                }
                if (!ok) {
                    break;
                }
                hf_skip_ws(&s);
                if (s.pos < s.len && s.p[s.pos] == ',') {
                    s.pos++;
                    continue;
                }
                ok = hf_expect(&s, '}');
                break;
            }
        }
    }
    free(keybuf.data);

    if (!ok || !b.have_vocab || b.vocab_count == 0) {
        if (ok) {
            (void)fail(error, error_size, "tokenizer.json: missing model.vocab");
        }
        free(b.pool.data);
        free(b.vocab);
        free(b.added);
        free(b.merges);
        return false;
    }

    const size_t vocab_count = (size_t)b.max_id + 1U;
    struct rf_tokenizer t = {0};
    t.pre = pre;
    t.owned_pool = b.pool.data;
    b.pool.data = nullptr;
    t.vocab.count = vocab_count;
    t.vocab.tokens = calloc(vocab_count, sizeof *t.vocab.tokens);
    t.owned_types = calloc(vocab_count, sizeof *t.owned_types);
    if (t.vocab.tokens == nullptr || t.owned_types == nullptr) {
        rf_tokenizer_free(&t);
        free(b.vocab);
        free(b.added);
        free(b.merges);
        return fail(error, error_size, "tokenizer.json: out of memory");
    }
    for (size_t i = 0; i < vocab_count; i++) {
        t.owned_types[i] = 1; /* NORMAL */
    }
    for (size_t i = 0; i < b.vocab_count; i++) {
        const struct hf_tok_entry *e = &b.vocab[i];
        t.vocab.tokens[e->id] = (struct rf_gguf_string){t.owned_pool + e->off, e->len};
        t.owned_types[e->id] = e->type;
    }
    for (size_t i = 0; i < b.added_count; i++) {
        const struct hf_tok_entry *e = &b.added[i];
        t.vocab.tokens[e->id] = (struct rf_gguf_string){t.owned_pool + e->off, e->len};
        t.owned_types[e->id] = e->type;
    }
    t.types = (const uint8_t *)t.owned_types;
    for (size_t id = 0; id < t.vocab.count; id++) {
        const size_t n = rf_vocab_decode(&t.vocab, (int32_t)id, nullptr, 0);
        t.longest = n > t.longest ? n : t.longest;
    }
    const bool indexed = index_tokens(&t) && index_hf_merges(&t, &b) && index_special(&t);
    free(b.vocab);
    free(b.added);
    free(b.merges);
    if (!indexed) {
        rf_tokenizer_free(&t);
        return fail(error, error_size, "tokenizer.json: out of memory");
    }
    *out = t;
    return true;
}

bool rf_tokenizer_load_hf(const char *dir, enum rf_pre_tokenizer pre, struct rf_tokenizer *out,
                          char *error, size_t error_size)
{
    *out = (struct rf_tokenizer){0};
    if (dir == nullptr) {
        return fail(error, error_size, "tokenizer.json: null directory");
    }
    char path[PATH_MAX];
    const int n = snprintf(path, sizeof path, "%s/tokenizer.json", dir);
    if (n <= 0 || (size_t)n >= sizeof path) {
        return fail(error, error_size, "tokenizer.json: path too long");
    }
    uint8_t *buf = nullptr;
    size_t len = 0;
    if (!rf_read_file(path, &buf, &len)) {
        return fail(error, error_size, "tokenizer.json: cannot read file");
    }
    const bool ok = rf_tokenizer_parse_hf(buf, len, pre, out, error, error_size);
    free(buf);
    return ok;
}

/* ---------------------------------------------------------------- UTF-8 */

/* One code point at s[0..n) (n > 0) as llama.cpp's unicode_cpt_from_utf8 reads it; an
 * invalid sequence is one byte, U+FFFD. Returns the bytes taken. */
static size_t utf8_decode(const unsigned char *s, size_t n, uint32_t *cp)
{
    const unsigned c = s[0];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    /* 0: a continuation byte, or 0xF8 and up */
    size_t len = 0;
    if ((c & 0x40U) == 0) {
        len = 0;
    } else if ((c & 0x20U) == 0) {
        len = 2;
    } else if ((c & 0x10U) == 0) {
        len = 3;
    } else if ((c & 0x08U) == 0) {
        len = 4;
    }
    static const uint32_t lead_mask[5] = {0, 0, 0x1F, 0x0F, 0x07};
    static const uint32_t min_value[5] = {0, 0, 0x80, 0x800, 0x10000};
    uint32_t value = c & lead_mask[len];
    bool ok = len > 0 && len <= n;
    for (size_t i = 1; ok && i < len; i++) {
        ok = (s[i] & 0xC0U) == 0x80U;
        value = value << 6 | (s[i] & 0x3FU);
    }
    if (!ok || value < min_value[len] || value > 0x10FFFF) {
        *cp = 0xFFFD;
        return 1;
    }
    *cp = value;
    return len;
}

static size_t utf8_encode(uint32_t cp, char *out)
{
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | cp >> 6);
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | cp >> 12);
        out[1] = (char)(0x80 | (cp >> 6 & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | cp >> 18);
    out[1] = (char)(0x80 | (cp >> 12 & 0x3F));
    out[2] = (char)(0x80 | (cp >> 6 & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

/* ---------------------------------------------------------------- pre-tokenizer */

/* What the regex asks of a code point, as bits; computed once per code point. */
static constexpr unsigned flag_space = 1U;  /* \s: ' ', \t..\r, or a non-ASCII space (as \v) */
static constexpr unsigned flag_crlf = 2U;   /* \r or \n */
static constexpr unsigned flag_letter = 4U; /* \p{L}: A-Z, a-z, or a non-ASCII letter */
static constexpr unsigned flag_digit = 8U;  /* \p{N}: 0-9, or a non-ASCII number */
static constexpr unsigned flag_upper = 16U; /* (?=[\p{L}\p{M}])[^a-z]: A-Z, letter, mark */
static constexpr unsigned flag_lower = 32U; /* (?=[\p{L}\p{M}])[^A-Z]: a-z, letter, mark */
static constexpr unsigned flag_mark = 64U;  /* \p{M}: a non-ASCII combining mark */

static enum rf_unicode_class class_of(uint32_t cp)
{
    size_t lo = 0;
    size_t hi = RF_UNICODE_RUNS;
    if (cp > 0x10FFFF) {
        return RF_UC_OTHER;
    }
    while (hi - lo > 1) { /* the last run starting at or before cp */
        const size_t mid = lo + (hi - lo) / 2;
        if (rf_unicode_run_first[mid] <= cp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return (enum rf_unicode_class)rf_unicode_run_class[lo];
}

static unsigned flags_of(uint32_t cp)
{
    if (cp < 0x80) {
        const bool upper = cp >= 'A' && cp <= 'Z';
        const bool lower = cp >= 'a' && cp <= 'z';
        unsigned f = 0U;
        f |= (cp == ' ' || (cp >= '\t' && cp <= '\r')) ? flag_space : 0U;
        f |= (cp == '\r' || cp == '\n') ? flag_crlf : 0U;
        f |= (upper || lower) ? flag_letter : 0U;
        f |= (cp >= '0' && cp <= '9') ? flag_digit : 0U;
        f |= upper ? flag_upper : 0U;
        f |= lower ? flag_lower : 0U;
        return f;
    }
    switch (class_of(cp)) {
    case RF_UC_SPACE:
        return flag_space;
    case RF_UC_LETTER:
        return flag_letter | flag_upper | flag_lower;
    case RF_UC_MARK:
        return flag_upper | flag_lower | flag_mark;
    case RF_UC_NUMBER:
        return flag_digit;
    default:
        return 0;
    }
}

/* A piece of text, as code points and their flags. */
struct piece {
    const uint32_t *cp;
    const uint8_t *f;
    size_t n;
};

static bool has(const struct piece *p, size_t i, unsigned flag)
{
    return i < p->n && ((unsigned)p->f[i] & flag) != 0U;
}

/* [^\r\n\p{L}\p{N}] */
static bool prefix_char(const struct piece *p, size_t i)
{
    return i < p->n && ((unsigned)p->f[i] & (flag_crlf | flag_letter | flag_digit)) == 0U;
}

/* [^\s\p{L}\p{N}] */
static bool other_char(const struct piece *p, size_t i)
{
    return i < p->n && ((unsigned)p->f[i] & (flag_space | flag_letter | flag_digit)) == 0U;
}

static size_t run(const struct piece *p, size_t i, unsigned flag)
{
    while (has(p, i, flag)) {
        i++;
    }
    return i;
}

static bool ascii_is(const struct piece *p, size_t i, char lower)
{
    return i < p->n && (p->cp[i] == (uint32_t)lower || p->cp[i] == (uint32_t)(lower - 'a' + 'A'));
}

/* (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])? at i: where it ends. */
static size_t contraction(const struct piece *p, size_t i)
{
    if (i >= p->n || p->cp[i] != '\'') {
        return i;
    }
    if (ascii_is(p, i + 1, 's') || ascii_is(p, i + 1, 't')) {
        return i + 2;
    }
    if ((ascii_is(p, i + 1, 'r') || ascii_is(p, i + 1, 'v')) && ascii_is(p, i + 2, 'e')) {
        return i + 3;
    }
    if (ascii_is(p, i + 1, 'm')) {
        return i + 2;
    }
    if (ascii_is(p, i + 1, 'l') && ascii_is(p, i + 2, 'l')) {
        return i + 3;
    }
    return ascii_is(p, i + 1, 'd') ? i + 2 : i;
}

/* C? at i, if the regex has it (`contractions`): where it ends. */
static size_t after_word(const struct piece *p, size_t i, bool contractions)
{
    return contractions ? contraction(p, i) : i;
}

/* P? U* L+ C? with the content after the prefix starting at s: where it ends, or 0. U* is
 * tried from its longest down; everything after L+ is optional, so the first U count with a
 * lower-case code point after it gives the match. */
static size_t upper_then_lower(const struct piece *p, size_t s, bool contractions)
{
    const size_t upper_end = run(p, s, flag_upper);
    for (size_t k = upper_end + 1; k-- > s;) {
        if (has(p, k, flag_lower)) {
            return after_word(p, run(p, k, flag_lower), contractions);
        }
    }
    return 0;
}

/* P? U+ L* C?, likewise: U+ takes its longest, and the rest always matches. */
static size_t upper_word(const struct piece *p, size_t s, bool contractions)
{
    const size_t upper_end = run(p, s, flag_upper);
    return upper_end > s ? after_word(p, run(p, upper_end, flag_lower), contractions) : 0;
}

/*
 * The two letter alternatives, P? U* L+ C? | P? U+ L* C? (P the prefix class, U upper, L
 * lower, C the contraction, which Tekken's regex does not have), in std::regex's
 * backtracking order: the whole first alternative, with the optional prefix taken and then
 * not, before the second. 0: no match.
 */
static size_t letters(const struct piece *p, size_t i, bool contractions)
{
    const bool prefix = prefix_char(p, i);
    size_t end = prefix ? upper_then_lower(p, i + 1, contractions) : 0;
    end = end > 0 ? end : upper_then_lower(p, i, contractions);
    end = end > 0 || !prefix ? end : upper_word(p, i + 1, contractions);
    end = end > 0 ? end : upper_word(p, i, contractions);
    return end > 0 ? end - i : 0;
}

/* The alternatives after the letters and digits, the same in both regexes:
 *   " ?[^\s\p{L}\p{N}]+[\r\n/]*", \s*[\r\n]+, \s+(?!\S), \s+
 * The length of the match at i, 0 if none. */
static size_t rest_at(const struct piece *p, size_t i)
{
    const size_t start = p->cp[i] == ' ' && other_char(p, i + 1) ? i + 1 : i;
    if (other_char(p, start)) {
        size_t e = start;
        while (other_char(p, e)) {
            e++;
        }
        while (e < p->n && (p->cp[e] == '\r' || p->cp[e] == '\n' || p->cp[e] == '/')) {
            e++;
        }
        return e - i;
    }
    const size_t space_end = run(p, i, flag_space);
    if (space_end == i) {
        return 0;
    }
    for (size_t j = space_end; j > i; j--) { /* \s* backs off to the last \r or \n */
        if (has(p, j - 1, flag_crlf)) {
            return j - i;
        }
    }
    if (space_end == p->n || space_end - i < 2) {
        return space_end - i; /* \s+(?!\S) whole at the end; else \s+ */
    }
    return space_end - 1 - i; /* \s+(?!\S): all but the last, which a non-space follows */
}

/* The length of the regex's match at i, 0 if none. The alternatives, in order:
 *   letters (two), \p{N}{1,3}, then rest_at's */
static size_t match_at(const struct piece *p, size_t i)
{
    const size_t word = letters(p, i, true);
    if (word > 0) {
        return word;
    }
    if (has(p, i, flag_digit)) {
        size_t e = i + 1;
        while (e < i + 3 && has(p, e, flag_digit)) {
            e++;
        }
        return e - i;
    }
    return rest_at(p, i);
}

/*
 * Tekken's regex with numbers in threes from the right ("tekken-num3"), which llama.cpp runs
 * through std::regex on the collapsed text, as the GPT-4o one:
 *   letters (two, without contractions), \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})), \p{N}{1,2},
 *   then rest_at's
 * The digits' lookahead holds where the digits after the match are a multiple of three, so in
 * a run of r digits the first match takes r % 3 of them (3 if that is 0) and the others three
 * each; \p{N}{1,2} never gets a turn. The length of the match at i, 0 if none.
 */
static size_t match_tekken_num3(const struct piece *p, size_t i)
{
    const size_t word = letters(p, i, false);
    if (word > 0) {
        return word;
    }
    if (has(p, i, flag_digit)) {
        const size_t digits = run(p, i, flag_digit) - i;
        return digits % 3 != 0 ? digits % 3 : 3;
    }
    return rest_at(p, i);
}

/*
 * Qwen3.5's regex, as llama.cpp's unicode_regex_split_custom_qwen35 (src/unicode.cpp) matches
 * it, branch for branch:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
 *    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * The length of the word at i, at least 1: where nothing matches, one code point is a word
 * of its own. The contraction's letters are compared after unicode_tolower; no non-ASCII code
 * point lowercases to s, t, m, d, r, e, v or l, so ASCII case folding is the same.
 */
static unsigned ascii_lower(uint32_t cp)
{
    return cp >= 'A' && cp <= 'Z' ? cp - 'A' + 'a' : cp;
}

/* (?i:'s|'t|'re|'ve|'m|'ll|'d) at i: its length, or 0. */
static size_t qwen35_contraction(const struct piece *p, size_t i)
{
    if (p->cp[i] != '\'' || i + 1 >= p->n) {
        return 0;
    }
    const unsigned a = ascii_lower(p->cp[i + 1]);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') {
        return 2;
    }
    const unsigned b = i + 2 < p->n ? ascii_lower(p->cp[i + 2]) : 0U;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
        return 3;
    }
    return 0;
}

/* \s*[\r\n]+|\s+(?!\S)|\s+ at i, else one code point. */
static size_t qwen35_spaces(const struct piece *p, size_t i)
{
    const size_t space_end = run(p, i, flag_space);
    for (size_t j = space_end; j > i; j--) { /* \s*[\r\n]+: to the last \r or \n */
        if (has(p, j - 1, flag_crlf)) {
            return j - i;
        }
    }
    if (space_end - i > 1 && space_end < p->n) {
        return space_end - 1 - i; /* \s+(?!\S) */
    }
    return space_end > i ? space_end - i : 1;
}

static size_t match_qwen35(const struct piece *p, size_t i)
{
    const size_t contraction_size = qwen35_contraction(p, i);
    if (contraction_size > 0) {
        return contraction_size;
    }
    const unsigned word = flag_letter | flag_mark;
    if (!has(p, i, flag_crlf | flag_digit) && (has(p, i, word) || has(p, i + 1, word))) {
        return run(p, i + 1, word) - i;
    }
    if (has(p, i, flag_digit)) {
        return 1;
    }
    /* llama.cpp tests the code point after a space even past the piece's end, where it has
     * no flags: a lone space at the end takes this branch, a word of 1 all the same */
    const unsigned other = flag_space | flag_letter | flag_mark | flag_digit;
    const size_t start = p->cp[i] == ' ' ? i + 1 : i;
    if (!has(p, start, other)) {
        size_t e = start;
        while (e < p->n && !has(p, e, other)) {
            e++;
        }
        return run(p, e, flag_crlf) - i;
    }
    return qwen35_spaces(p, i);
}

/* ---------------------------------------------------------------- BPE */

struct symbol {
    uint32_t start; /* byte offset in the word */
    uint32_t size;  /* bytes; 0 once merged into the symbol before it */
    int32_t prev;
    int32_t next;
};

struct bigram {
    int32_t rank;
    int32_t left;
    int32_t right;
    uint32_t size;
};

/* llama.cpp's queue order: lower rank first, then the leftmost. */
static bool before(const struct bigram *a, const struct bigram *b)
{
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

struct heap {
    struct bigram *items;
    size_t count;
};

static void heap_push(struct heap *h, struct bigram b)
{
    size_t i = h->count++;
    while (i > 0 && before(&b, &h->items[(i - 1) / 2])) {
        h->items[i] = h->items[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    h->items[i] = b;
}

static struct bigram heap_pop(struct heap *h)
{
    const struct bigram top = h->items[0];
    const struct bigram last = h->items[--h->count];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= h->count) {
            break;
        }
        if (c + 1 < h->count && before(&h->items[c + 1], &h->items[c])) {
            c++;
        }
        if (!before(&h->items[c], &last)) {
            break;
        }
        h->items[i] = h->items[c];
        i = c;
    }
    if (h->count > 0) {
        h->items[i] = last;
    }
    return top;
}

/* Working memory: code points for the longest piece, the rest for the longest word so far. */
struct work {
    uint32_t *cp;
    uint8_t *f;
    size_t capacity; /* UTF-8 bytes of a word */
    char *word;      /* a word's byte-level spelling */
    struct symbol *symbols;
    struct heap heap;
    size_t heap_capacity;
};

/*
 * Room for a word of n UTF-8 bytes. Each is spelled in at most 2 bytes and is one symbol; BPE
 * queues at most 3 bigrams a symbol (one per neighbour pair at the start, two per merge).
 * By the bytes and not the code points, which can be four bytes each and seldom are: the
 * longest word a request can hold (32 MiB) takes a quarter of what it would by code points.
 */
static bool reserve(struct work *w, size_t n)
{
    if (n <= w->capacity) {
        return true;
    }
    if (n > SIZE_MAX / (3 * sizeof(struct bigram))) {
        return false;
    }
    /* doubling, for a text of ever longer words; exactly, for a word far longer than any */
    const size_t capacity = n > 2 * w->capacity ? n : 2 * w->capacity;
    char *word = realloc(w->word, 2 * capacity);
    if (word != nullptr) {
        w->word = word;
    }
    struct symbol *symbols = realloc(w->symbols, capacity * sizeof *symbols);
    if (symbols != nullptr) {
        w->symbols = symbols;
    }
    struct bigram *items = realloc(w->heap.items, 3 * capacity * sizeof *items);
    if (items != nullptr) {
        w->heap.items = items;
    }
    if (word == nullptr || symbols == nullptr || items == nullptr) {
        return false;
    }
    w->capacity = capacity;
    w->heap_capacity = 3 * capacity;
    return true;
}

struct output {
    int32_t *ids;
    size_t capacity;
    size_t count;
};

static void emit(struct output *o, int32_t id)
{
    if (o->count < o->capacity) {
        o->ids[o->count] = id;
    }
    o->count++;
}

static void add_bigram(const struct rf_tokenizer *t, struct work *w, int32_t left, int32_t right)
{
    if (left < 0 || right < 0) {
        return;
    }
    const struct symbol *l = &w->symbols[left];
    const struct symbol *r = &w->symbols[right];
    const int32_t rank = merge_rank(t, w->word + l->start, l->size, w->word + r->start, r->size);
    if (rank >= 0 && w->heap.count < w->heap_capacity) {
        heap_push(&w->heap, (struct bigram){rank, left, right, l->size + r->size});
    }
}

/* The ids of a word's symbols; a symbol that is not a token gives its bytes that are. */
static void emit_symbols(const struct rf_tokenizer *t, const struct work *w, struct output *o)
{
    for (int32_t i = 0; i >= 0; i = w->symbols[i].next) {
        const struct symbol *s = &w->symbols[i];
        const int32_t id = rf_tokenizer_find(t, w->word + s->start, s->size);
        if (id >= 0) {
            emit(o, id);
            continue;
        }
        for (uint32_t b = 0; b < s->size; b++) {
            const int32_t byte = rf_tokenizer_find(t, w->word + s->start + b, 1);
            if (byte >= 0) {
                emit(o, byte);
            }
        }
    }
}

/*
 * llama.cpp's llm_tokenizer_bpe_session on one word: size bytes in w->word, and its n
 * byte-level characters, which llama.cpp splits it into, as w->symbols.
 */
static void bpe(const struct rf_tokenizer *t, struct work *w, size_t size, int32_t n,
                struct output *o)
{
    const int32_t whole = rf_tokenizer_find(t, w->word, size);
    if (whole >= 0) {
        emit(o, whole);
        return;
    }
    w->heap.count = 0;
    for (int32_t i = 1; i < n; i++) {
        add_bigram(t, w, i - 1, i);
    }
    while (w->heap.count > 0) {
        const struct bigram b = heap_pop(&w->heap);
        struct symbol *l = &w->symbols[b.left];
        struct symbol *r = &w->symbols[b.right];
        if (l->size == 0 || r->size == 0 || l->size + r->size != b.size) {
            continue; /* stale */
        }
        l->size += r->size;
        r->size = 0;
        l->next = r->next;
        if (r->next >= 0) {
            w->symbols[r->next].prev = b.left;
        }
        add_bigram(t, w, l->prev, b.left);
        add_bigram(t, w, b.left, l->next);
    }
    emit_symbols(t, w, o);
}

/* GPT-2's bytes_to_unicode, as UTF-8: the printable bytes are themselves, the other 68
 * (0x00-0x20, 0x7F-0xA0, 0xAD) U+0100 on, in order. */
static size_t byte_level(unsigned char b, char *out)
{
    uint32_t cp = b;
    if (b <= 0x20) {
        cp = 0x100U + b;
    } else if (b >= 0x7F && b <= 0xA0) {
        cp = 0x100U + 33 + (b - 0x7FU);
    } else if (b == 0xAD) {
        cp = 0x100U + 67;
    }
    return utf8_encode(cp, out);
}

/* Code points [start, end) of the piece as one word, through BPE. */
static bool word(const struct rf_tokenizer *t, struct work *w, size_t start, size_t end,
                 struct output *o)
{
    size_t utf8 = 0;
    for (size_t k = start; k < end; k++) {
        char bytes[4];
        utf8 += utf8_encode(w->cp[k], bytes);
    }
    if (utf8 == 0 || utf8 > INT32_MAX || !reserve(w, utf8)) {
        return utf8 == 0;
    }
    size_t size = 0;
    int32_t n = 0; /* a symbol for each byte, as it is spelled */
    for (size_t k = start; k < end; k++) {
        char bytes[4];
        const size_t m = utf8_encode(w->cp[k], bytes);
        for (size_t b = 0; b < m; b++, n++) {
            const size_t spelled = byte_level((unsigned char)bytes[b], w->word + size);
            w->symbols[n] = (struct symbol){(uint32_t)size, (uint32_t)spelled, n - 1, n + 1};
            size += spelled;
        }
    }
    w->symbols[n - 1].next = -1;
    bpe(t, w, size, n, o);
    return true;
}

/* A piece of plain text split into words as std::regex_iterator splits it: each match a
 * word, and the code points between two matches (none, in practice) one word. */
/* The length of the word at code point i of p, 0 if none starts there: a pre-tokenizer's. */
static size_t (*const matchers[])(const struct piece *p, size_t i) = {
    [RF_PRE_GPT4O] = match_at,
    [RF_PRE_QWEN35] = match_qwen35,
    [RF_PRE_TEKKEN_NUM3] = match_tekken_num3,
};

static bool tokenize_piece(const struct rf_tokenizer *t, struct work *w, const char *text,
                           size_t length, struct output *o)
{
    size_t n = 0;
    for (size_t at = 0; at < length; n++) {
        at += utf8_decode((const unsigned char *)text + at, length - at, &w->cp[n]);
        w->f[n] = (uint8_t)flags_of(w->cp[n]);
    }
    const struct piece p = {w->cp, w->f, n};
    size_t gap = 0; /* where the code points no match took start */
    for (size_t i = 0; i < n;) {
        const size_t len = matchers[t->pre](&p, i);
        if (len == 0) {
            i++;
            continue;
        }
        if ((gap < i && !word(t, w, gap, i, o)) || !word(t, w, i, i + len, o)) {
            return false;
        }
        i += len;
        gap = i;
    }
    return gap == n || word(t, w, gap, n, o);
}

/* ---------------------------------------------------------------- special tokens */

/* A stretch of the text: plain text (id < 0) or a special token. */
struct fragment {
    size_t start;
    size_t size;
    int32_t id;
};

struct fragments {
    struct fragment *items;
    size_t count;
    size_t capacity;
};

static bool push(struct fragments *f, struct fragment item)
{
    if (f->count == f->capacity) {
        const size_t capacity = f->capacity > 0 ? 2 * f->capacity : 16;
        struct fragment *items = realloc(f->items, capacity * sizeof *items);
        if (items == nullptr) {
            return false;
        }
        f->items = items;
        f->capacity = capacity;
    }
    f->items[f->count++] = item;
    return true;
}

static const char *find_bytes(const char *hay, size_t hay_size, const char *needle,
                              size_t needle_size)
{
    if (needle_size == 0 || needle_size > hay_size) {
        return nullptr;
    }
    for (const char *c = hay; c + needle_size <= hay + hay_size; c++) {
        c = memchr(c, needle[0], (size_t)(hay + hay_size - c));
        if (c == nullptr || c + needle_size > hay + hay_size) {
            return nullptr;
        }
        if (memcmp(c, needle, needle_size) == 0) {
            return c;
        }
    }
    return nullptr;
}

/* The stretches of a text in which a control token is text (rf_tokenize_marked). */
struct marks {
    const struct rf_span *plain; /* in order, not overlapping */
    size_t count;
};

/* Whether the `size` bytes at `start` have a byte in one of the stretches. */
static bool marked(const struct marks *m, size_t start, size_t size)
{
    size_t lo = 0; /* the first stretch that ends after start */
    size_t hi = m->count;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (m->plain[mid].start + m->plain[mid].size <= start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    for (size_t i = lo; i < m->count && m->plain[i].start < start + size; i++) {
        if (m->plain[i].size > 0) { /* (an empty stretch has no byte) */
            return true;
        }
    }
    return false;
}

/*
 * Splits the plain fragments of `in` at every occurrence of special token id, into out; with
 * `m`, but for the occurrences that have a byte in its stretches, which stay text.
 */
static bool split_at(const struct rf_tokenizer *t, const char *text, const struct fragments *in,
                     int32_t id, const struct marks *m, struct fragments *out)
{
    const struct rf_gguf_string s = t->vocab.tokens[id];
    out->count = 0;
    for (size_t i = 0; i < in->count; i++) {
        struct fragment f = in->items[i];
        if (f.id >= 0) {
            if (!push(out, f)) {
                return false;
            }
            continue;
        }
        const char *hit = nullptr;
        size_t from = 0; /* where in the fragment the search goes on */
        while ((hit = find_bytes(text + f.start + from, f.size - from, s.data, s.size)) !=
               nullptr) {
            const size_t before_size = (size_t)(hit - (text + f.start));
            if (m != nullptr && marked(m, f.start + before_size, s.size)) {
                from = before_size + 1;
                continue;
            }
            if ((before_size > 0 && !push(out, (struct fragment){f.start, before_size, -1})) ||
                !push(out, (struct fragment){0, 0, id})) {
                return false;
            }
            f.start += before_size + s.size;
            f.size -= before_size + s.size;
            from = 0;
        }
        if (f.size > 0 && !push(out, f)) {
            return false;
        }
    }
    return true;
}

/* The text as fragments: a user-defined token is one wherever it is written, any other
 * special token where it has no byte in m's stretches. */
static bool partition(const struct rf_tokenizer *t, const char *text, size_t length,
                      const struct marks *m, struct fragments *f)
{
    struct fragments other = {0};
    bool ok = push(f, (struct fragment){0, length, -1});
    for (size_t k = 0; ok && k < t->special_count; k++) {
        const int32_t id = t->special[k];
        const bool user_defined = type_of(t, (size_t)id) == TYPE_USER_DEFINED;
        ok = split_at(t, text, f, id, user_defined ? nullptr : m, &other);
        const struct fragments swap = *f;
        *f = other;
        other = swap;
    }
    free(other.items);
    return ok;
}

/* rf_tokenize_marked, the stretches as m. */
static size_t tokenize(const struct rf_tokenizer *t, const char *text, size_t length,
                       const struct marks *m, int32_t *out, size_t capacity)
{
    struct output o = {out, capacity, 0};
    struct fragments f = {0};
    if (length == 0) {
        return 0;
    }
    if (!partition(t, text, length, m, &f)) {
        free(f.items);
        return SIZE_MAX;
    }
    size_t longest = 0;
    for (size_t i = 0; i < f.count; i++) {
        longest = f.items[i].size > longest ? f.items[i].size : longest;
    }
    /* a byte is at most one code point */
    struct work w = {.cp = malloc((longest + 1) * sizeof *w.cp), .f = malloc(longest + 1)};
    bool ok = w.cp != nullptr && w.f != nullptr;
    for (size_t i = 0; ok && i < f.count; i++) {
        if (f.items[i].id >= 0) {
            emit(&o, f.items[i].id);
        } else {
            ok = tokenize_piece(t, &w, text + f.items[i].start, f.items[i].size, &o);
        }
    }
    free(w.cp);
    free(w.f);
    free(w.word);
    free(w.symbols);
    free(w.heap.items);
    free(f.items);
    return ok ? o.count : SIZE_MAX;
}

size_t rf_tokenize(const struct rf_tokenizer *t, const char *text, size_t length,
                   bool parse_special, int32_t *out, size_t capacity)
{
    const struct rf_span all = {0, length};
    const struct marks m = {&all, parse_special ? 0 : 1};
    return tokenize(t, text, length, &m, out, capacity);
}

size_t rf_tokenize_marked(const struct rf_tokenizer *t, const char *text, size_t length,
                          const struct rf_span *plain, size_t n_plain, int32_t *out,
                          size_t capacity)
{
    const struct marks m = {plain, n_plain};
    return tokenize(t, text, length, &m, out, capacity);
}

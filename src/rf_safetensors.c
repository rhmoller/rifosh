#include "rf_safetensors.h"

#include "rf_file.h"
#include "rf_json.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static constexpr size_t max_header_bytes = 256ULL * 1024U * 1024U;
static constexpr size_t max_shards = 1024U;

[[gnu::format(printf, 3, 4)]] static bool fail(char *error, size_t size, const char *fmt, ...)
{
    if (error != nullptr && size > 0) {
        va_list ap;
        va_start(ap, fmt);
        (void)vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return false;
}

size_t rf_st_dtype_size(enum rf_st_dtype dtype)
{
    switch (dtype) {
    case RF_ST_I8:
    case RF_ST_U8:
    case RF_ST_BOOL:
        return 1;
    case RF_ST_F16:
    case RF_ST_BF16:
    case RF_ST_I16:
    case RF_ST_U16:
        return 2;
    case RF_ST_F32:
    case RF_ST_I32:
    case RF_ST_U32:
        return 4;
    case RF_ST_I64:
    case RF_ST_U64:
        return 8;
    }
    return 0;
}

const char *rf_st_dtype_name(enum rf_st_dtype dtype)
{
    switch (dtype) {
    case RF_ST_F32:
        return "F32";
    case RF_ST_F16:
        return "F16";
    case RF_ST_BF16:
        return "BF16";
    case RF_ST_I8:
        return "I8";
    case RF_ST_U8:
        return "U8";
    case RF_ST_I16:
        return "I16";
    case RF_ST_U16:
        return "U16";
    case RF_ST_I32:
        return "I32";
    case RF_ST_U32:
        return "U32";
    case RF_ST_I64:
        return "I64";
    case RF_ST_U64:
        return "U64";
    case RF_ST_BOOL:
        return "BOOL";
    }
    return "UNKNOWN";
}

static bool parse_dtype(const char *s, size_t n, enum rf_st_dtype *out)
{
    static const struct {
        const char *name;
        enum rf_st_dtype dtype;
    } table[] = {
        {"F32", RF_ST_F32}, {"F16", RF_ST_F16},   {"BF16", RF_ST_BF16}, {"I8", RF_ST_I8},
        {"U8", RF_ST_U8},   {"I16", RF_ST_I16},   {"U16", RF_ST_U16},   {"I32", RF_ST_I32},
        {"U32", RF_ST_U32}, {"I64", RF_ST_I64},   {"U64", RF_ST_U64},   {"BOOL", RF_ST_BOOL},
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++) {
        if (strlen(table[i].name) == n && memcmp(table[i].name, s, n) == 0) {
            *out = table[i].dtype;
            return true;
        }
    }
    return false;
}

/* ----------------------------------------------------------- streaming JSON scanner */

struct jscan {
    const char *p;
    size_t len;
    size_t pos;
    char *error;
    size_t error_size;
};

static void skip_ws(struct jscan *s)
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

static bool expect_char(struct jscan *s, char c)
{
    skip_ws(s);
    if (s->pos >= s->len || s->p[s->pos] != c) {
        return fail(s->error, s->error_size, "safetensors JSON: expected '%c' at byte %zu", c,
                    s->pos);
    }
    s->pos++;
    return true;
}

static int hex_val(char c)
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

static bool parse_u4hex(struct jscan *s, uint32_t *out)
{
    if (s->len - s->pos < 4U) {
        return fail(s->error, s->error_size, "safetensors JSON: truncated \\u escape");
    }
    uint32_t v = 0;
    for (size_t i = 0; i < 4U; i++) {
        const int h = hex_val(s->p[s->pos + i]);
        if (h < 0) {
            return fail(s->error, s->error_size, "safetensors JSON: bad \\u escape");
        }
        v = (v << 4) | (uint32_t)h;
    }
    s->pos += 4U;
    *out = v;
    return true;
}

static bool push_byte(char **buf, size_t *len, size_t *cap, char b)
{
    if (*len + 1U >= *cap) {
        const size_t ncap = *cap == 0 ? 64U : *cap * 2U;
        if (ncap < *cap) {
            return false;
        }
        char *nb = realloc(*buf, ncap);
        if (nb == nullptr) {
            return false;
        }
        *buf = nb;
        *cap = ncap;
    }
    (*buf)[(*len)++] = b;
    return true;
}

static bool push_utf8(char **buf, size_t *len, size_t *cap, uint32_t cp)
{
    if (cp < 0x80U) {
        return push_byte(buf, len, cap, (char)cp);
    }
    if (cp < 0x800U) {
        return push_byte(buf, len, cap, (char)(0xC0U | (cp >> 6))) &&
               push_byte(buf, len, cap, (char)(0x80U | (cp & 0x3FU)));
    }
    if (cp < 0x10000U) {
        return push_byte(buf, len, cap, (char)(0xE0U | (cp >> 12))) &&
               push_byte(buf, len, cap, (char)(0x80U | ((cp >> 6) & 0x3FU))) &&
               push_byte(buf, len, cap, (char)(0x80U | (cp & 0x3FU)));
    }
    return push_byte(buf, len, cap, (char)(0xF0U | (cp >> 18))) &&
           push_byte(buf, len, cap, (char)(0x80U | ((cp >> 12) & 0x3FU))) &&
           push_byte(buf, len, cap, (char)(0x80U | ((cp >> 6) & 0x3FU))) &&
           push_byte(buf, len, cap, (char)(0x80U | (cp & 0x3FU)));
}

/* Parses a JSON string into a freshly malloc'd NUL-terminated buffer. If out == nullptr,
 * validates and skips the string without allocating. */
static bool parse_string(struct jscan *s, char **out, size_t *out_len)
{
    if (!expect_char(s, '"')) {
        return false;
    }
    char *buf = nullptr;
    size_t len = 0;
    size_t cap = 0;
    while (s->pos < s->len) {
        const unsigned char c = (unsigned char)s->p[s->pos++];
        if (c == '"') {
            if (out != nullptr) {
                if (buf == nullptr) {
                    buf = malloc(1);
                    if (buf == nullptr) {
                        return fail(s->error, s->error_size, "out of memory");
                    }
                }
                buf[len] = '\0';
                *out = buf;
                if (out_len != nullptr) {
                    *out_len = len;
                }
            }
            return true;
        }
        if (c < 0x20U) {
            free(buf);
            return fail(s->error, s->error_size, "safetensors JSON: control char in string");
        }
        if (c != '\\') {
            if (out != nullptr && !push_byte(&buf, &len, &cap, (char)c)) {
                free(buf);
                return fail(s->error, s->error_size, "out of memory");
            }
            continue;
        }
        if (s->pos >= s->len) {
            free(buf);
            return fail(s->error, s->error_size, "safetensors JSON: truncated escape");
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
            if (!parse_u4hex(s, &cp)) {
                free(buf);
                return false;
            }
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
                if (s->len - s->pos < 2U || s->p[s->pos] != '\\' || s->p[s->pos + 1] != 'u') {
                    free(buf);
                    return fail(s->error, s->error_size, "safetensors JSON: lone surrogate");
                }
                s->pos += 2U;
                uint32_t lo = 0;
                if (!parse_u4hex(s, &lo) || lo < 0xDC00U || lo > 0xDFFFU) {
                    free(buf);
                    return fail(s->error, s->error_size, "safetensors JSON: bad surrogate pair");
                }
                cp = 0x10000U + ((cp - 0xD800U) << 10) + (lo - 0xDC00U);
            } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                free(buf);
                return fail(s->error, s->error_size, "safetensors JSON: lone low surrogate");
            }
            if (out != nullptr && !push_utf8(&buf, &len, &cap, cp)) {
                free(buf);
                return fail(s->error, s->error_size, "out of memory");
            }
            continue;
        }
        default:
            free(buf);
            return fail(s->error, s->error_size, "safetensors JSON: invalid escape");
        }
        if (out != nullptr && !push_byte(&buf, &len, &cap, ch)) {
            free(buf);
            return fail(s->error, s->error_size, "out of memory");
        }
    }
    free(buf);
    return fail(s->error, s->error_size, "safetensors JSON: unterminated string");
}

static bool parse_uint64(struct jscan *s, uint64_t *out)
{
    skip_ws(s);
    if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
        return fail(s->error, s->error_size, "safetensors JSON: expected uint64 at byte %zu",
                    s->pos);
    }
    if (s->p[s->pos] == '0' && s->pos + 1U < s->len && s->p[s->pos + 1U] >= '0' &&
        s->p[s->pos + 1U] <= '9') {
        return fail(s->error, s->error_size, "safetensors JSON: leading zero");
    }
    uint64_t v = 0;
    while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
        const uint64_t d = (uint64_t)(s->p[s->pos] - '0');
        if (v > (UINT64_MAX - d) / 10U) {
            return fail(s->error, s->error_size, "safetensors JSON: integer overflow");
        }
        v = v * 10U + d;
        s->pos++;
    }
    *out = v;
    return true;
}

static bool skip_value(struct jscan *s, uint32_t depth);

static bool skip_number(struct jscan *s)
{
    if (s->pos < s->len && s->p[s->pos] == '-') {
        s->pos++;
    }
    if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
        return fail(s->error, s->error_size, "safetensors JSON: bad number");
    }
    if (s->p[s->pos] == '0') {
        s->pos++;
    } else {
        while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
            s->pos++;
        }
    }
    if (s->pos < s->len && s->p[s->pos] == '.') {
        s->pos++;
        if (s->pos >= s->len || s->p[s->pos] < '0' || s->p[s->pos] > '9') {
            return fail(s->error, s->error_size, "safetensors JSON: bad fraction");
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
            return fail(s->error, s->error_size, "safetensors JSON: bad exponent");
        }
        while (s->pos < s->len && s->p[s->pos] >= '0' && s->p[s->pos] <= '9') {
            s->pos++;
        }
    }
    return true;
}

static bool skip_value(struct jscan *s, uint32_t depth)
{
    if (depth > 32U) {
        return fail(s->error, s->error_size, "safetensors JSON: nesting too deep");
    }
    skip_ws(s);
    if (s->pos >= s->len) {
        return fail(s->error, s->error_size, "safetensors JSON: unexpected EOF");
    }
    const char c = s->p[s->pos];
    if (c == '"') {
        return parse_string(s, nullptr, nullptr);
    }
    if (c == '{') {
        s->pos++;
        skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == '}') {
            s->pos++;
            return true;
        }
        for (;;) {
            if (!parse_string(s, nullptr, nullptr) || !expect_char(s, ':') ||
                !skip_value(s, depth + 1U)) {
                return false;
            }
            skip_ws(s);
            if (s->pos < s->len && s->p[s->pos] == ',') {
                s->pos++;
                continue;
            }
            return expect_char(s, '}');
        }
    }
    if (c == '[') {
        s->pos++;
        skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ']') {
            s->pos++;
            return true;
        }
        for (;;) {
            if (!skip_value(s, depth + 1U)) {
                return false;
            }
            skip_ws(s);
            if (s->pos < s->len && s->p[s->pos] == ',') {
                s->pos++;
                continue;
            }
            return expect_char(s, ']');
        }
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return skip_number(s);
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
    return fail(s->error, s->error_size, "safetensors JSON: unexpected token at byte %zu", s->pos);
}

/* ----------------------------------------------------------- hash table & shards */

static uint64_t hash_name(const char *s, size_t n)
{
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ (unsigned char)s[i]) * 0x100000001B3ULL;
    }
    return h;
}

static bool build_index(struct rf_safetensors *st, char *error, size_t error_size)
{
    size_t cap = 16U;
    while (cap < st->tensor_count * 2U + 1U) {
        if (cap > SIZE_MAX / 2U) {
            return fail(error, error_size, "out of memory");
        }
        cap *= 2U;
    }
    uint32_t *slots = calloc(cap, sizeof *slots);
    if (slots == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    const size_t mask = cap - 1U;
    for (size_t i = 0; i < st->tensor_count; i++) {
        const struct rf_st_tensor *t = &st->tensors[i];
        size_t pos = hash_name(t->name, t->name_len) & mask;
        while (slots[pos] != 0) {
            const struct rf_st_tensor *prev = &st->tensors[slots[pos] - 1U];
            if (prev->name_len == t->name_len && memcmp(prev->name, t->name, t->name_len) == 0) {
                free(slots);
                return fail(error, error_size, "safetensors: duplicate tensor %s", t->name);
            }
            pos = (pos + 1U) & mask;
        }
        slots[pos] = (uint32_t)(i + 1U);
    }
    free(st->slots);
    st->slots = slots;
    st->slot_mask = mask;
    return true;
}

static bool append_tensor(struct rf_safetensors *st, struct rf_st_tensor t, char *error,
                          size_t error_size)
{
    if (st->tensor_count >= UINT32_MAX - 1U) {
        free(t.name);
        return fail(error, error_size, "safetensors: too many tensors");
    }
    if (st->tensor_count == st->tensor_cap) {
        const size_t ncap = st->tensor_cap == 0 ? 128U : st->tensor_cap * 2U;
        struct rf_st_tensor *nt = realloc(st->tensors, ncap * sizeof *nt);
        if (nt == nullptr) {
            free(t.name);
            return fail(error, error_size, "out of memory");
        }
        st->tensors = nt;
        st->tensor_cap = ncap;
    }
    st->tensors[st->tensor_count++] = t;
    return true;
}

static bool parse_tensor_entry(struct jscan *s, char *name, size_t name_len, uint32_t shard_idx,
                               const uint8_t *data_base, size_t data_len,
                               struct rf_safetensors *st)
{
    if (!expect_char(s, '{')) {
        free(name);
        return false;
    }
    bool have_dtype = false;
    bool have_shape = false;
    bool have_offsets = false;
    enum rf_st_dtype dtype = RF_ST_F32;
    uint32_t ndim = 0;
    uint64_t shape[RF_ST_MAX_DIMS] = {0};
    uint64_t off_begin = 0;
    uint64_t off_end = 0;

    skip_ws(s);
    if (s->pos >= s->len || s->p[s->pos] == '}') {
        (void)fail(s->error, s->error_size, "safetensors: empty tensor descriptor for %s", name);
        free(name);
        return false;
    }
    for (;;) {
        char *key = nullptr;
        size_t key_len = 0;
        if (!parse_string(s, &key, &key_len) || !expect_char(s, ':')) {
            free(key);
            free(name);
            return false;
        }
        if (key_len == 5U && memcmp(key, "dtype", 5) == 0) {
            char *ds = nullptr;
            size_t dlen = 0;
            if (!parse_string(s, &ds, &dlen) || !parse_dtype(ds, dlen, &dtype)) {
                free(ds);
                free(key);
                free(name);
                return fail(s->error, s->error_size, "safetensors: unsupported dtype");
            }
            free(ds);
            have_dtype = true;
        } else if (key_len == 5U && memcmp(key, "shape", 5) == 0) {
            if (!expect_char(s, '[')) {
                free(key);
                free(name);
                return false;
            }
            ndim = 0;
            skip_ws(s);
            if (s->pos < s->len && s->p[s->pos] == ']') {
                s->pos++;
            } else {
                for (;;) {
                    uint64_t dim = 0;
                    if (!parse_uint64(s, &dim)) {
                        free(key);
                        free(name);
                        return false;
                    }
                    if (ndim >= RF_ST_MAX_DIMS) {
                        (void)fail(s->error, s->error_size, "safetensors: >%d dims in %s",
                                   RF_ST_MAX_DIMS, name);
                        free(key);
                        free(name);
                        return false;
                    }
                    shape[ndim++] = dim;
                    skip_ws(s);
                    if (s->pos < s->len && s->p[s->pos] == ',') {
                        s->pos++;
                        continue;
                    }
                    if (!expect_char(s, ']')) {
                        free(key);
                        free(name);
                        return false;
                    }
                    break;
                }
            }
            have_shape = true;
        } else if (key_len == 12U && memcmp(key, "data_offsets", 12) == 0) {
            if (!expect_char(s, '[') || !parse_uint64(s, &off_begin) || !expect_char(s, ',') ||
                !parse_uint64(s, &off_end) || !expect_char(s, ']')) {
                free(key);
                free(name);
                return false;
            }
            have_offsets = true;
        } else {
            if (!skip_value(s, 1U)) {
                free(key);
                free(name);
                return false;
            }
        }
        free(key);
        skip_ws(s);
        if (s->pos < s->len && s->p[s->pos] == ',') {
            s->pos++;
            continue;
        }
        if (!expect_char(s, '}')) {
            free(name);
            return false;
        }
        break;
    }

    if (!have_dtype || !have_shape || !have_offsets) {
        free(name);
        return fail(s->error, s->error_size, "safetensors: missing dtype/shape/data_offsets");
    }
    if (off_begin > off_end || off_end > data_len) {
        free(name);
        return fail(s->error, s->error_size, "safetensors: data_offsets out of bounds");
    }
    const size_t elem_size = rf_st_dtype_size(dtype);
    uint64_t expected_bytes = elem_size;
    for (uint32_t i = 0; i < ndim; i++) {
        if (shape[i] != 0 && expected_bytes > UINT64_MAX / shape[i]) {
            free(name);
            return fail(s->error, s->error_size, "safetensors: shape overflow");
        }
        expected_bytes *= shape[i];
    }
    const uint64_t span = off_end - off_begin;
    if (span != expected_bytes) {
        free(name);
        return fail(s->error, s->error_size,
                    "safetensors: byte span mismatch (got %llu, want %llu)",
                    (unsigned long long)span, (unsigned long long)expected_bytes);
    }

    struct rf_st_tensor t = {
        .name = name,
        .name_len = name_len,
        .dtype = dtype,
        .ndim = ndim,
        .data = data_base + (size_t)off_begin,
        .size = (size_t)span,
        .shard = shard_idx,
    };
    for (uint32_t i = 0; i < ndim; i++) {
        t.shape[i] = shape[i];
    }
    return append_tensor(st, t, s->error, s->error_size);
}

static bool parse_shard_into(const uint8_t *file, size_t size, uint32_t shard_idx,
                             struct rf_safetensors *st, char *error, size_t error_size)
{
    if (file == nullptr || size < 8U) {
        return fail(error, error_size, "safetensors: file too small");
    }
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, file, sizeof hdr_len);
    if (hdr_len == 0 || hdr_len > max_header_bytes || hdr_len > size - 8U) {
        return fail(error, error_size, "safetensors: invalid header length");
    }
    const uint8_t *data_base = file + 8U + (size_t)hdr_len;
    const size_t data_len = size - 8U - (size_t)hdr_len;

    struct jscan s = {
        .p = (const char *)(file + 8U),
        .len = (size_t)hdr_len,
        .pos = 0,
        .error = error,
        .error_size = error_size,
    };
    if (!expect_char(&s, '{')) {
        return false;
    }
    skip_ws(&s);
    if (s.pos < s.len && s.p[s.pos] == '}') {
        s.pos++;
    } else {
        for (;;) {
            char *name = nullptr;
            size_t name_len = 0;
            if (!parse_string(&s, &name, &name_len) || !expect_char(&s, ':')) {
                free(name);
                return false;
            }
            if (name_len == 12U && memcmp(name, "__metadata__", 12) == 0) {
                free(name);
                if (!skip_value(&s, 1U)) {
                    return false;
                }
            } else {
                if (name_len == 0 || memchr(name, '\0', name_len) != nullptr) {
                    free(name);
                    return fail(error, error_size, "safetensors: empty or NUL tensor name");
                }
                if (!parse_tensor_entry(&s, name, name_len, shard_idx, data_base, data_len, st)) {
                    return false;
                }
            }
            skip_ws(&s);
            if (s.pos < s.len && s.p[s.pos] == ',') {
                s.pos++;
                continue;
            }
            if (!expect_char(&s, '}')) {
                return false;
            }
            break;
        }
    }
    skip_ws(&s);
    if (s.pos != s.len) {
        return fail(error, error_size, "safetensors: trailing bytes in header");
    }
    return true;
}

bool rf_st_parse(const uint8_t *file, size_t size, struct rf_safetensors *out, char *error,
                 size_t error_size)
{
    *out = (struct rf_safetensors){0};
    struct rf_safetensors st = {0};
    st.shards = calloc(1, sizeof *st.shards);
    if (st.shards == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    st.shards[0] = (struct rf_st_shard){.file = file, .file_size = size, .mapping = nullptr};
    st.shard_count = 1U;
    if (!parse_shard_into(file, size, 0U, &st, error, error_size) ||
        !build_index(&st, error, error_size)) {
        rf_st_free(&st);
        return false;
    }
    *out = st;
    return true;
}

static bool map_shard(const char *path, struct rf_st_shard *out, char *error, size_t error_size)
{
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return fail(error, error_size, "cannot open %s: %s", path, strerror(errno));
    }
    struct stat sb = {0};
    if (fstat(fd, &sb) != 0 || sb.st_size < 8) {
        (void)close(fd);
        return fail(error, error_size, "cannot stat %s (or file too small)", path);
    }
    const size_t size = (size_t)sb.st_size;
    void *m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    (void)close(fd);
    if (m == MAP_FAILED) {
        return fail(error, error_size, "cannot mmap %s: %s", path, strerror(errno));
    }
    *out = (struct rf_st_shard){.file = m, .file_size = size, .mapping = m};
    return true;
}

/* Extracts unique shard filenames from model.safetensors.index.json's "weight_map". */
static bool parse_index_shards(const uint8_t *data, size_t len, char ***names_out, size_t *count,
                               char *error, size_t error_size)
{
    struct jscan s = {
        .p = (const char *)data,
        .len = len,
        .pos = 0,
        .error = error,
        .error_size = error_size,
    };
    if (!expect_char(&s, '{')) {
        return false;
    }
    char **names = nullptr;
    size_t n = 0;
    bool found_map = false;

    skip_ws(&s);
    if (s.pos < s.len && s.p[s.pos] == '}') {
        s.pos++;
    } else {
        for (;;) {
            char *key = nullptr;
            size_t klen = 0;
            if (!parse_string(&s, &key, &klen) || !expect_char(&s, ':')) {
                free(key);
                goto fail_out;
            }
            if (klen == 10U && memcmp(key, "weight_map", 10) == 0) {
                free(key);
                found_map = true;
                if (!expect_char(&s, '{')) {
                    goto fail_out;
                }
                skip_ws(&s);
                if (s.pos < s.len && s.p[s.pos] == '}') {
                    s.pos++;
                } else {
                    for (;;) {
                        char *fname = nullptr;
                        size_t flen = 0;
                        if (!parse_string(&s, nullptr, nullptr) || !expect_char(&s, ':') ||
                            !parse_string(&s, &fname, &flen)) {
                            free(fname);
                            goto fail_out;
                        }
                        if (flen == 0 || strchr(fname, '/') != nullptr ||
                            strcmp(fname, "..") == 0 || strcmp(fname, ".") == 0) {
                            free(fname);
                            (void)fail(error, error_size,
                                       "safetensors index: invalid shard filename");
                            goto fail_out;
                        }
                        bool dup = false;
                        for (size_t i = 0; i < n; i++) {
                            if (strcmp(names[i], fname) == 0) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) {
                            free(fname);
                        } else {
                            if (n >= max_shards) {
                                free(fname);
                                (void)fail(error, error_size, "safetensors index: too many shards");
                                goto fail_out;
                            }
                            char **nn = realloc(names, (n + 1U) * sizeof *nn);
                            if (nn == nullptr) {
                                free(fname);
                                (void)fail(error, error_size, "out of memory");
                                goto fail_out;
                            }
                            names = nn;
                            names[n++] = fname;
                        }
                        skip_ws(&s);
                        if (s.pos < s.len && s.p[s.pos] == ',') {
                            s.pos++;
                            continue;
                        }
                        if (!expect_char(&s, '}')) {
                            goto fail_out;
                        }
                        break;
                    }
                }
            } else {
                free(key);
                if (!skip_value(&s, 1U)) {
                    goto fail_out;
                }
            }
            skip_ws(&s);
            if (s.pos < s.len && s.p[s.pos] == ',') {
                s.pos++;
                continue;
            }
            if (!expect_char(&s, '}')) {
                goto fail_out;
            }
            break;
        }
    }
    if (!found_map || n == 0) {
        (void)fail(error, error_size, "safetensors index: empty or missing weight_map");
        goto fail_out;
    }
    *names_out = names;
    *count = n;
    return true;

fail_out:
    for (size_t i = 0; i < n; i++) {
        free(names[i]);
    }
    free(names);
    return false;
}

static bool join_path(const char *dir, const char *file, char *out, size_t out_size)
{
    const int n = snprintf(out, out_size, "%s/%s", dir, file);
    return n > 0 && (size_t)n < out_size;
}

bool rf_st_open(const char *path, struct rf_safetensors *out, char *error, size_t error_size)
{
    *out = (struct rf_safetensors){0};
    if (path == nullptr) {
        return fail(error, error_size, "safetensors: null path");
    }
    struct stat sb = {0};
    if (stat(path, &sb) != 0) {
        return fail(error, error_size, "cannot stat %s: %s", path, strerror(errno));
    }

    struct rf_safetensors st = {0};
    if (!S_ISDIR(sb.st_mode)) {
        st.shards = calloc(1, sizeof *st.shards);
        if (st.shards == nullptr) {
            return fail(error, error_size, "out of memory");
        }
        if (!map_shard(path, &st.shards[0], error, error_size)) {
            free(st.shards);
            return false;
        }
        st.shard_count = 1U;
        if (!parse_shard_into(st.shards[0].file, st.shards[0].file_size, 0U, &st, error,
                              error_size) ||
            !build_index(&st, error, error_size)) {
            rf_st_free(&st);
            return false;
        }
        *out = st;
        return true;
    }

    char sub[PATH_MAX];
    char **shard_names = nullptr;
    size_t n_shards = 0;
    if (join_path(path, "model.safetensors.index.json", sub, sizeof sub) &&
        stat(sub, &sb) == 0 && S_ISREG(sb.st_mode)) {
        uint8_t *idx_buf = nullptr;
        size_t idx_len = 0;
        if (!rf_read_file(sub, &idx_buf, &idx_len)) {
            return fail(error, error_size, "cannot read %s", sub);
        }
        const bool ok =
            parse_index_shards(idx_buf, idx_len, &shard_names, &n_shards, error, error_size);
        free(idx_buf);
        if (!ok) {
            return false;
        }
    } else if (join_path(path, "model.safetensors", sub, sizeof sub) && stat(sub, &sb) == 0 &&
               S_ISREG(sb.st_mode)) {
        shard_names = calloc(1, sizeof *shard_names);
        if (shard_names == nullptr) {
            return fail(error, error_size, "out of memory");
        }
        shard_names[0] = strdup("model.safetensors");
        if (shard_names[0] == nullptr) {
            free(shard_names);
            return fail(error, error_size, "out of memory");
        }
        n_shards = 1U;
    } else {
        return fail(error, error_size,
                    "%s: no model.safetensors.index.json or model.safetensors", path);
    }

    st.shards = calloc(n_shards, sizeof *st.shards);
    if (st.shards == nullptr) {
        for (size_t i = 0; i < n_shards; i++) {
            free(shard_names[i]);
        }
        free(shard_names);
        return fail(error, error_size, "out of memory");
    }

    bool ok = true;
    for (size_t i = 0; i < n_shards && ok; i++) {
        if (!join_path(path, shard_names[i], sub, sizeof sub)) {
            ok = fail(error, error_size, "path too long for shard %s", shard_names[i]);
            break;
        }
        if (!map_shard(sub, &st.shards[i], error, error_size)) {
            ok = false;
            break;
        }
        st.shard_count = i + 1U;
        if (!parse_shard_into(st.shards[i].file, st.shards[i].file_size, (uint32_t)i, &st, error,
                              error_size)) {
            ok = false;
        }
    }
    for (size_t i = 0; i < n_shards; i++) {
        free(shard_names[i]);
    }
    free(shard_names);

    if (!ok || !build_index(&st, error, error_size)) {
        rf_st_free(&st);
        return false;
    }
    *out = st;
    return true;
}

void rf_st_free(struct rf_safetensors *st)
{
    if (st == nullptr) {
        return;
    }
    for (size_t i = 0; i < st->tensor_count; i++) {
        free(st->tensors[i].name);
    }
    free(st->tensors);
    free(st->slots);
    for (size_t i = 0; i < st->shard_count; i++) {
        if (st->shards[i].mapping != nullptr) {
            (void)munmap(st->shards[i].mapping, st->shards[i].file_size);
        }
    }
    free(st->shards);
    *st = (struct rf_safetensors){0};
}

const struct rf_st_tensor *rf_st_find(const struct rf_safetensors *st, const char *name)
{
    if (st == nullptr || st->slots == nullptr || name == nullptr) {
        return nullptr;
    }
    const size_t n = strlen(name);
    for (size_t pos = hash_name(name, n) & st->slot_mask;; pos = (pos + 1U) & st->slot_mask) {
        const uint32_t slot = st->slots[pos];
        if (slot == 0) {
            return nullptr;
        }
        const struct rf_st_tensor *t = &st->tensors[slot - 1U];
        if (t->name_len == n && memcmp(t->name, name, n) == 0) {
            return t;
        }
    }
}

bool rf_st_is_model_dir(const char *path)
{
    if (path == nullptr) {
        return false;
    }
    struct stat sb = {0};
    if (stat(path, &sb) != 0 || !S_ISDIR(sb.st_mode)) {
        return false;
    }
    char cfg[PATH_MAX];
    if (!join_path(path, "config.json", cfg, sizeof cfg)) {
        return false;
    }
    return stat(cfg, &sb) == 0 && S_ISREG(sb.st_mode);
}

static const char *map_hf_arch(const char *hf_arch, size_t n)
{
    static const struct {
        const char *hf;
        const char *canonical;
    } table[] = {
        {"MuseGlimmerForConditionalGeneration", "muse-glimmer"},
        {"MuseGlimmerForCausalLM", "muse-glimmer"},
        {"muse_glimmer", "muse-glimmer"},
        {"Qwen4MoeForConditionalGeneration", "qwen4exp"},
        {"Qwen4MoeForCausalLM", "qwen4exp"},
        {"Qwen4ForConditionalGeneration", "qwen4exp"},
        {"qwen4_moe", "qwen4exp"},
        {"qwen4", "qwen4exp"},
        {"Inkling2LoopForConditionalGeneration", "inkling2_loop"},
        {"Inkling2ForConditionalGeneration", "inkling2_loop"},
        {"Inkling2LoopForCausalLM", "inkling2_loop"},
        {"inkling2_loop", "inkling2_loop"},
        {"inkling2", "inkling2_loop"},
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++) {
        if (strlen(table[i].hf) == n && memcmp(table[i].hf, hf_arch, n) == 0) {
            return table[i].canonical;
        }
    }
    return nullptr;
}

bool rf_st_probe_architecture(const char *dir, char *arch, size_t arch_size, char *error,
                              size_t error_size)
{
    char cfg_path[PATH_MAX];
    if (!join_path(dir, "config.json", cfg_path, sizeof cfg_path)) {
        return fail(error, error_size, "path too long for config.json");
    }
    uint8_t *buf = nullptr;
    size_t len = 0;
    if (!rf_read_file(cfg_path, &buf, &len)) {
        return fail(error, error_size, "cannot read %s", cfg_path);
    }
    struct rf_json_doc doc = {0};
    const bool parsed = rf_json_parse((const char *)buf, len, &doc, error, error_size);
    free(buf);
    if (!parsed) {
        return false;
    }
    const char *canonical = nullptr;
    const struct rf_json *archs = rf_json_get(doc.root, "architectures");
    if (archs != nullptr && archs->type == RF_JSON_ARRAY && archs->first != nullptr) {
        const struct rf_json *a0 = rf_json_string(archs->first);
        if (a0 != nullptr) {
            canonical = map_hf_arch(a0->text, a0->length);
        }
    }
    if (canonical == nullptr) {
        const struct rf_json *mt = rf_json_string(rf_json_get(doc.root, "model_type"));
        if (mt != nullptr) {
            canonical = map_hf_arch(mt->text, mt->length);
        }
    }
    if (canonical == nullptr) {
        rf_json_free(&doc);
        return fail(error, error_size, "%s: unsupported HF architecture in config.json", dir);
    }
    const int n = snprintf(arch, arch_size, "%s", canonical);
    rf_json_free(&doc);
    return n > 0 && (size_t)n < arch_size;
}

void rf_st_drop_pages(const struct rf_safetensors *st)
{
    if (st == nullptr) {
        return;
    }
    for (size_t i = 0; i < st->shard_count; i++) {
        if (st->shards[i].mapping != nullptr && st->shards[i].file_size > 0) {
            (void)madvise(st->shards[i].mapping, st->shards[i].file_size, MADV_DONTNEED);
        }
    }
}

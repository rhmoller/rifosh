#include "rf_gguf.h"

#include "rf_cursor.h"
#include "rf_quant.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    DEFAULT_ALIGNMENT = 32,
    MAX_SPLIT_SHARDS = 1024,
    SPLIT_SUFFIX_LEN = 20, /* strlen("-00001-of-00002.gguf") */
};

[[gnu::format(printf, 3, 4)]] static bool fail(char *error, size_t error_size, const char *format,
                                               ...)
{
    if (error != nullptr && error_size > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(error, error_size, format, args);
        va_end(args);
    }
    return false;
}

static bool read_string(struct rf_cursor *c, struct rf_gguf_string *out)
{
    uint64_t size = 0;
    const uint8_t *bytes = nullptr;
    const size_t start = c->pos;
    if (!rf_cursor_read_u64(c, &size) || size > rf_cursor_remaining(c) ||
        !rf_cursor_read_bytes(c, (size_t)size, &bytes)) {
        c->pos = start;
        return false;
    }
    *out = (struct rf_gguf_string){.data = (const char *)bytes, .size = (size_t)size};
    return true;
}

/* Bytes of one scalar of the type, or 0 for strings, arrays and unknown types. */
static size_t scalar_size(uint32_t type)
{
    switch (type) {
    case RF_GGUF_U8:
    case RF_GGUF_I8:
    case RF_GGUF_BOOL:
        return 1;
    case RF_GGUF_U16:
    case RF_GGUF_I16:
        return 2;
    case RF_GGUF_U32:
    case RF_GGUF_I32:
    case RF_GGUF_F32:
        return 4;
    case RF_GGUF_U64:
    case RF_GGUF_I64:
    case RF_GGUF_F64:
        return 8;
    default:
        return 0;
    }
}

static uint64_t load_le(const uint8_t *p, size_t n)
{
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) {
        v |= (uint64_t)p[i] << (8 * i);
    }
    return v;
}

/* A little-endian two's complement integer of n bytes (1, 2, 4 or 8). */
static int64_t load_signed(const uint8_t *p, size_t n)
{
    const uint64_t bits = load_le(p, n);
    if (n == 1) {
        int8_t v = 0;
        memcpy(&v, &bits, 1); /* little-endian host, like the rest of rifosh */
        return v;
    }
    if (n == 2) {
        int16_t v = 0;
        memcpy(&v, &bits, 2);
        return v;
    }
    if (n == 4) {
        int32_t v = 0;
        memcpy(&v, &bits, 4);
        return v;
    }
    int64_t v = 0;
    memcpy(&v, &bits, 8);
    return v;
}

static bool read_scalar(struct rf_cursor *c, uint32_t type, struct rf_gguf_kv *kv)
{
    const size_t n = scalar_size(type);
    const uint8_t *p = nullptr;
    if (n == 0 || !rf_cursor_read_bytes(c, n, &p)) {
        return false;
    }
    const uint64_t bits = load_le(p, n);
    switch (type) {
    case RF_GGUF_BOOL:
        if (bits > 1) {
            return false;
        }
        kv->value.u = bits;
        return true;
    case RF_GGUF_U8:
    case RF_GGUF_U16:
    case RF_GGUF_U32:
    case RF_GGUF_U64:
        kv->value.u = bits;
        return true;
    case RF_GGUF_I8:
    case RF_GGUF_I16:
    case RF_GGUF_I32:
    case RF_GGUF_I64:
        kv->value.i = load_signed(p, n);
        return true;
    case RF_GGUF_F32: {
        float f = 0.0f;
        const uint32_t b32 = (uint32_t)bits;
        memcpy(&f, &b32, sizeof f);
        kv->value.f = (double)f;
        return true;
    }
    case RF_GGUF_F64:
        memcpy(&kv->value.f, &bits, sizeof kv->value.f);
        return true;
    default:
        return false;
    }
}

static bool read_array(struct rf_cursor *c, struct rf_gguf_array *out)
{
    uint32_t type = 0;
    uint64_t count = 0;
    if (!rf_cursor_read_u32(c, &type) || !rf_cursor_read_u64(c, &count)) {
        return false;
    }
    const size_t start = c->pos;
    if (type == RF_GGUF_STRING) {
        for (uint64_t i = 0; i < count; i++) {
            struct rf_gguf_string s;
            if (!read_string(c, &s)) {
                return false;
            }
        }
    } else {
        const size_t n = scalar_size(type);
        const uint8_t *p = nullptr;
        if (n == 0 || count > rf_cursor_remaining(c) / n ||
            !rf_cursor_read_bytes(c, (size_t)count * n, &p)) {
            return false; /* nested arrays and unknown types land here too */
        }
        if (type == RF_GGUF_BOOL) {
            for (uint64_t i = 0; i < count; i++) {
                if (p[i] > 1) {
                    return false;
                }
            }
        }
    }
    *out = (struct rf_gguf_array){
        .type = (enum rf_gguf_value_type)type,
        .count = count,
        .data = c->data + start,
        .size = c->pos - start,
    };
    return true;
}

static bool string_eq(struct rf_gguf_string a, struct rf_gguf_string b)
{
    return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

static bool parse_kv(struct rf_cursor *c, struct rf_gguf *g, char *error, size_t error_size)
{
    for (size_t i = 0; i < g->kv_count; i++) {
        struct rf_gguf_kv *kv = &g->kv[i];
        uint32_t type = 0;
        if (!read_string(c, &kv->key) || !rf_cursor_read_u32(c, &type)) {
            return fail(error, error_size, "key/value pair %zu is truncated", i);
        }
        if (kv->key.size == 0) {
            return fail(error, error_size, "key %zu is empty", i);
        }
        for (size_t j = 0; j < i; j++) {
            if (string_eq(g->kv[j].key, kv->key)) {
                return fail(error, error_size, "key %zu (%.*s) is a duplicate", i,
                            (int)(kv->key.size > 200 ? 200 : kv->key.size), kv->key.data);
            }
        }
        kv->type = (enum rf_gguf_value_type)type;
        bool ok = false;
        if (type == RF_GGUF_STRING) {
            ok = read_string(c, &kv->value.s);
        } else if (type == RF_GGUF_ARRAY) {
            ok = read_array(c, &kv->value.array);
        } else {
            ok = read_scalar(c, type, kv);
        }
        if (!ok) {
            return fail(error, error_size, "key %zu (%.*s): bad or truncated value of type %u", i,
                        (int)(kv->key.size > 200 ? 200 : kv->key.size), kv->key.data, type);
        }
    }
    return true;
}

/* Elements of a tensor, or false if the count reaches INT64_MAX (gguf.cpp's limit). */
static bool element_count(const struct rf_gguf_tensor *t, uint64_t *out)
{
    uint64_t n = 1;
    for (uint32_t d = 0; d < RF_GGUF_MAX_DIMS; d++) {
        if (t->ne[d] >= (uint64_t)INT64_MAX) {
            return false;
        }
        if (t->ne[d] != 0 && n > ((uint64_t)INT64_MAX - 1) / t->ne[d]) {
            return false;
        }
        n *= t->ne[d];
    }
    *out = n;
    return true;
}

/* Checks a tensor's type and shape and sets its size in bytes. */
static bool size_tensor(struct rf_gguf_tensor *t, char *error, size_t error_size)
{
    const int shown = (int)t->name.size;
    uint64_t elements = 0;
    if (!element_count(t, &elements)) {
        return fail(error, error_size, "tensor %.*s: shape overflows", shown, t->name.data);
    }
    const size_t block = rf_qtype_block_weights(t->type);
    if (block == 0) {
        return fail(error, error_size, "tensor %.*s: unknown type %u", shown, t->name.data,
                    (unsigned)t->type);
    }
    if (t->ne[0] % block != 0) {
        return fail(error, error_size, "tensor %.*s: row of %llu is not whole %s blocks", shown,
                    t->name.data, (unsigned long long)t->ne[0], rf_qtype_name(t->type));
    }
    const uint64_t blocks = elements / block;
    const size_t block_bytes = rf_qtype_block_bytes(t->type);
    if (blocks > SIZE_MAX / block_bytes) {
        return fail(error, error_size, "tensor %.*s: size overflows", shown, t->name.data);
    }
    t->size = (size_t)blocks * block_bytes;
    return true;
}

/* Reads tensor i's name and checks it against the names before it. */
static bool read_tensor_name(struct rf_cursor *c, struct rf_gguf *g, size_t i, char *error,
                             size_t error_size)
{
    struct rf_gguf_tensor *t = &g->tensors[i];
    if (!read_string(c, &t->name)) {
        return fail(error, error_size, "tensor info %zu is truncated", i);
    }
    if (t->name.size > RF_GGUF_MAX_NAME) {
        return fail(error, error_size, "tensor %zu: name of %zu bytes, the limit is %d", i,
                    t->name.size, RF_GGUF_MAX_NAME);
    }
    if (t->name.size > 0 && memchr(t->name.data, '\0', t->name.size) != nullptr) {
        return fail(error, error_size, "tensor %zu: name contains a NUL byte", i);
    }
    for (size_t j = 0; j < i; j++) {
        if (string_eq(g->tensors[j].name, t->name)) {
            return fail(error, error_size, "tensor %zu (%.*s) is a duplicate", i, (int)t->name.size,
                        t->name.data);
        }
    }
    return true;
}

static bool parse_tensor_info(struct rf_cursor *c, struct rf_gguf *g, char *error,
                              size_t error_size)
{
    for (size_t i = 0; i < g->tensor_count; i++) {
        struct rf_gguf_tensor *t = &g->tensors[i];
        uint32_t type = 0;
        if (!read_tensor_name(c, g, i, error, error_size)) {
            return false;
        }
        const int shown = (int)t->name.size;
        if (!rf_cursor_read_u32(c, &t->ndim)) {
            return fail(error, error_size, "tensor %.*s is truncated", shown, t->name.data);
        }
        if (t->ndim < 1 || t->ndim > RF_GGUF_MAX_DIMS) {
            return fail(error, error_size, "tensor %.*s: %u dimensions", shown, t->name.data,
                        t->ndim);
        }
        for (uint32_t d = 0; d < RF_GGUF_MAX_DIMS; d++) {
            t->ne[d] = 1;
        }
        for (uint32_t d = 0; d < t->ndim; d++) {
            if (!rf_cursor_read_u64(c, &t->ne[d])) {
                return fail(error, error_size, "tensor %.*s is truncated", shown, t->name.data);
            }
        }
        if (!rf_cursor_read_u32(c, &type) || !rf_cursor_read_u64(c, &t->offset)) {
            return fail(error, error_size, "tensor %.*s is truncated", shown, t->name.data);
        }
        t->type = (enum rf_qtype)type;
        if (!size_tensor(t, error, error_size)) {
            return false;
        }
    }
    return true;
}

/* Rounds n up to a multiple of the power of two a; false on overflow. */
static bool align_up(size_t n, size_t a, size_t *out)
{
    if (n > SIZE_MAX - (a - 1)) {
        return false;
    }
    *out = (n + a - 1) & ~(a - 1);
    return true;
}

static bool place_tensors(const struct rf_cursor *c, struct rf_gguf *g, char *error,
                          size_t error_size)
{
    const struct rf_gguf_kv *alignment = rf_gguf_find_kv(g, "general.alignment");
    g->alignment = DEFAULT_ALIGNMENT;
    if (alignment != nullptr) {
        if (alignment->type != RF_GGUF_U32) {
            return fail(error, error_size, "general.alignment is not a u32");
        }
        g->alignment = (size_t)alignment->value.u;
        if (g->alignment == 0 || (g->alignment & (g->alignment - 1)) != 0) {
            return fail(error, error_size, "general.alignment %zu is not a power of two",
                        g->alignment);
        }
    }

    size_t data_start = c->pos;
    if (g->tensor_count > 0 && !align_up(c->pos, g->alignment, &data_start)) {
        return fail(error, error_size, "data section offset overflows");
    }
    if (data_start > c->size) {
        return fail(error, error_size, "data section starts past the end of the file");
    }
    g->data = c->data + data_start;
    const size_t data_size = c->size - data_start;
    g->total_data_size = data_size;

    size_t expected = 0;
    for (size_t i = 0; i < g->tensor_count; i++) {
        struct rf_gguf_tensor *t = &g->tensors[i];
        const int shown = (int)t->name.size;
        if (t->offset != expected) {
            return fail(error, error_size, "tensor %.*s: offset %llu, expected %zu", shown,
                        t->name.data, (unsigned long long)t->offset, expected);
        }
        if (expected > data_size || t->size > data_size - expected) {
            return fail(error, error_size, "tensor %.*s: data runs past the end of the file", shown,
                        t->name.data);
        }
        t->data = g->data + expected;
        if (!align_up(expected + t->size, g->alignment, &expected)) {
            return fail(error, error_size, "tensor %.*s: data section size overflows", shown,
                        t->name.data);
        }
    }
    return true;
}

bool rf_gguf_parse(const uint8_t *file, size_t size, struct rf_gguf *out, char *error,
                   size_t error_size)
{
    *out = (struct rf_gguf){0};
    if (error != nullptr && error_size > 0) {
        error[0] = '\0';
    }
    struct rf_cursor c = rf_cursor_make(file, size);
    const uint8_t *magic = nullptr;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!rf_cursor_read_bytes(&c, 4, &magic) || memcmp(magic, "GGUF", 4) != 0) {
        return fail(error, error_size, "not a GGUF file (bad magic)");
    }
    if (!rf_cursor_read_u32(&c, &version) || !rf_cursor_read_u64(&c, &tensor_count) ||
        !rf_cursor_read_u64(&c, &kv_count)) {
        return fail(error, error_size, "header is truncated");
    }
    if (version != 2 && version != 3) {
        return fail(error, error_size, "GGUF version %u; only 2 and 3 are read", version);
    }
    /* Each key/value pair takes at least 13 bytes and each tensor info at least 24, so a
     * count the file cannot hold is refused before anything is allocated for it. */
    if (kv_count > rf_cursor_remaining(&c) / 13 || tensor_count > rf_cursor_remaining(&c) / 24) {
        return fail(error, error_size, "%llu keys and %llu tensors cannot fit in the file",
                    (unsigned long long)kv_count, (unsigned long long)tensor_count);
    }

    struct rf_gguf g = {
        .version = version,
        .kv_count = (size_t)kv_count,
        .tensor_count = (size_t)tensor_count,
        .file = file,
        .file_size = size,
    };
    g.kv = calloc(g.kv_count > 0 ? g.kv_count : 1, sizeof *g.kv);
    g.tensors = calloc(g.tensor_count > 0 ? g.tensor_count : 1, sizeof *g.tensors);
    bool ok = g.kv != nullptr && g.tensors != nullptr;
    if (!ok) {
        fail(error, error_size, "out of memory");
    }
    ok = ok && parse_kv(&c, &g, error, error_size);
    ok = ok && parse_tensor_info(&c, &g, error, error_size);
    ok = ok && place_tensors(&c, &g, error, error_size);
    if (!ok) {
        free(g.kv);
        free(g.tensors);
        return false;
    }
    *out = g;
    return true;
}

static bool map_and_parse(const char *path, struct rf_gguf *out, char *error, size_t error_size)
{
    *out = (struct rf_gguf){0};
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return fail(error, error_size, "%s: %s", path, strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        const int e = errno;
        close(fd);
        return fail(error, error_size, "%s: %s", path, strerror(e));
    }
    if (st.st_size <= 0 || (uint64_t)st.st_size > SIZE_MAX) {
        close(fd);
        return fail(error, error_size, "%s: empty or not a regular file", path);
    }
    const size_t size = (size_t)st.st_size;
    void *map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_errno = errno;
    close(fd);
    if (map == MAP_FAILED) {
        return fail(error, error_size, "%s: mmap: %s", path, strerror(map_errno));
    }
    char inner[512] = "";
    if (!rf_gguf_parse(map, size, out, inner, sizeof inner)) {
        munmap(map, size);
        return fail(error, error_size, "%s: %s", path, inner);
    }
    out->mapping = map;
    return true;
}

static bool parse_five_digits(const char *p, uint32_t *out)
{
    uint32_t v = 0;
    for (size_t i = 0; i < 5; i++) {
        if (p[i] < '0' || p[i] > '9') {
            return false;
        }
        v = v * 10U + (uint32_t)(p[i] - '0');
    }
    *out = v;
    return true;
}

enum split_path_kind {
    SPLIT_NONE,
    SPLIT_VALID,
    SPLIT_INVALID,
};

/* Recognizes llama.cpp's <prefix>-NNNNN-of-MMMMM.gguf split-shard naming. */
static enum split_path_kind classify_split_path(const char *path, size_t *prefix_len, uint32_t *idx,
                                                uint32_t *count)
{
    const size_t len = strlen(path);
    if (len <= SPLIT_SUFFIX_LEN) {
        return SPLIT_NONE;
    }
    const size_t pfx = len - SPLIT_SUFFIX_LEN;
    if (path[pfx - 1] == '/' || path[pfx] != '-' || memcmp(path + pfx + 6, "-of-", 4) != 0 ||
        memcmp(path + pfx + 15, ".gguf", 5) != 0 || !parse_five_digits(path + pfx + 1, idx) ||
        !parse_five_digits(path + pfx + 10, count)) {
        return SPLIT_NONE;
    }
    if (*idx == 1U && *count == 1U) {
        return SPLIT_NONE;
    }
    if (*idx == 0U || *count < 2U || *idx > *count || *count > MAX_SPLIT_SHARDS) {
        return SPLIT_INVALID;
    }
    *prefix_len = pfx;
    return SPLIT_VALID;
}

static bool check_split_shard_meta(const char *shard_path, const struct rf_gguf *part,
                                   size_t shard_index, size_t shard_count, size_t alignment,
                                   char *error, size_t error_size)
{
    if (part->alignment != alignment) {
        return fail(error, error_size, "%s: alignment %zu does not match shard 1 (%zu)", shard_path,
                    part->alignment, alignment);
    }
    uint64_t split_count = 0;
    if (rf_gguf_find_kv(part, "split.count") != nullptr &&
        (!rf_gguf_get_uint(part, "split.count", &split_count) || split_count != shard_count)) {
        return fail(error, error_size, "%s: split.count does not match %zu shards", shard_path,
                    shard_count);
    }
    uint64_t split_no = 0;
    if (rf_gguf_find_kv(part, "split.no") != nullptr &&
        (!rf_gguf_get_uint(part, "split.no", &split_no) || split_no != shard_index)) {
        return fail(error, error_size, "%s: split.no is not %zu", shard_path, shard_index);
    }
    return true;
}

static bool append_shard_tensors(struct rf_gguf *combined, size_t *placed,
                                 const struct rf_gguf *part, size_t data_offset,
                                 const char *shard_path, char *error, size_t error_size)
{
    if (part->tensor_count == 0) {
        return true;
    }
    if (part->tensor_count > SIZE_MAX / sizeof *combined->tensors - *placed) {
        return fail(error, error_size, "%s: split GGUF tensor count overflows", shard_path);
    }
    struct rf_gguf_tensor *grown =
        realloc(combined->tensors, (*placed + part->tensor_count) * sizeof *grown);
    if (grown == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    combined->tensors = grown;
    const size_t prior = *placed;
    for (size_t i = 0; i < part->tensor_count; i++) {
        struct rf_gguf_tensor t = part->tensors[i];
        for (size_t j = 0; j < prior; j++) {
            if (string_eq(combined->tensors[j].name, t.name)) {
                return fail(error, error_size, "%s: tensor %.*s is a duplicate across shards",
                            shard_path, (int)t.name.size, t.name.data);
            }
        }
        t.offset += data_offset;
        combined->tensors[(*placed)++] = t;
    }
    return true;
}

static bool load_one_split_shard(struct rf_gguf *g, size_t s, size_t count, const char *shard_path,
                                 size_t *placed, size_t *virtual_pos, char *error,
                                 size_t error_size)
{
    struct rf_gguf part = {0};
    if (!map_and_parse(shard_path, &part, error, error_size)) {
        return false;
    }
    const size_t data_size = part.total_data_size;
    g->shards[s] = (struct rf_gguf_shard){
        .file = part.file,
        .file_size = part.file_size,
        .mapping = part.mapping,
        .data = part.data,
        .data_size = data_size,
    };
    part.mapping = nullptr;
    g->shard_count = s + 1U;
    if (s == 0) {
        g->alignment = part.alignment;
    }
    bool ok = check_split_shard_meta(shard_path, &part, s, count, g->alignment, error, error_size);
    if (s == 0) {
        g->version = part.version;
        g->kv_count = part.kv_count;
        g->kv = part.kv;
        part.kv = nullptr;
        part.kv_count = 0;
        g->file = part.file;
        g->file_size = part.file_size;
        g->data = part.data;
    }
    size_t data_offset = 0;
    if (ok && s > 0 && !align_up(*virtual_pos, g->alignment, &data_offset)) {
        ok = fail(error, error_size, "%s: split GGUF data section size overflows", shard_path);
    }
    if (ok && data_size > SIZE_MAX - data_offset) {
        ok = fail(error, error_size, "%s: split GGUF data section size overflows", shard_path);
    }
    if (ok) {
        g->shards[s].data_offset = data_offset;
        *virtual_pos = data_offset + data_size;
        ok = append_shard_tensors(g, placed, &part, data_offset, shard_path, error, error_size);
    }
    rf_gguf_free(&part);
    return ok;
}

static bool open_split_gguf(const char *path, size_t prefix_len, size_t count, struct rf_gguf *out,
                            char *error, size_t error_size)
{
    enum {
        SPLIT_BUF_EXTRA = 32 /* room for "-%05u-of-%05u.gguf\0" for any uint32 */
    };
    struct rf_gguf g = {0};
    g.shards = calloc(count, sizeof *g.shards);
    char *shard_path = malloc(prefix_len + SPLIT_BUF_EXTRA);
    if (g.shards == nullptr || shard_path == nullptr) {
        free(g.shards);
        free(shard_path);
        return fail(error, error_size, "out of memory");
    }
    memcpy(shard_path, path, prefix_len);

    size_t placed = 0;
    size_t virtual_pos = 0;
    bool ok = true;
    for (size_t s = 0; s < count && ok; s++) {
        (void)snprintf(shard_path + prefix_len, SPLIT_BUF_EXTRA, "-%05u-of-%05u.gguf",
                       (unsigned)(s + 1U), (unsigned)count);
        ok = load_one_split_shard(&g, s, count, shard_path, &placed, &virtual_pos, error,
                                  error_size);
    }

    uint64_t expected_tensors = 0;
    if (ok && rf_gguf_find_kv(&g, "split.tensors.count") != nullptr &&
        (!rf_gguf_get_uint(&g, "split.tensors.count", &expected_tensors) ||
         expected_tensors != placed)) {
        ok = fail(error, error_size, "%s: split.tensors.count is %llu, found %zu tensors", path,
                  (unsigned long long)expected_tensors, placed);
    }
    if (ok && g.tensors == nullptr) {
        g.tensors = calloc(1, sizeof *g.tensors);
        if (g.tensors == nullptr) {
            ok = fail(error, error_size, "out of memory");
        }
    }
    free(shard_path);
    if (!ok) {
        rf_gguf_free(&g);
        return false;
    }
    g.tensor_count = placed;
    g.total_data_size = virtual_pos;
    *out = g;
    return true;
}

bool rf_gguf_open(const char *path, struct rf_gguf *out, char *error, size_t error_size)
{
    *out = (struct rf_gguf){0};
    size_t prefix_len = 0;
    uint32_t idx = 0;
    uint32_t count = 0;
    const enum split_path_kind kind = classify_split_path(path, &prefix_len, &idx, &count);
    if (kind == SPLIT_INVALID) {
        return fail(error, error_size, "%s: invalid split GGUF shard %u of %u", path, idx, count);
    }
    if (kind == SPLIT_VALID) {
        return open_split_gguf(path, prefix_len, count, out, error, error_size);
    }
    if (!map_and_parse(path, out, error, error_size)) {
        return false;
    }
    uint64_t split_count = 0;
    if (rf_gguf_get_uint(out, "split.count", &split_count) && split_count > 1) {
        rf_gguf_free(out);
        return fail(error, error_size,
                    "%s: split GGUF shard (split.count is %llu); keep the -00001-of-%05llu.gguf "
                    "filename with all shards beside it",
                    path, (unsigned long long)split_count, (unsigned long long)split_count);
    }
    return true;
}

void rf_gguf_release(const struct rf_gguf *gguf, size_t at, size_t n)
{
    const long size = sysconf(_SC_PAGESIZE);
    if (gguf->mapping == nullptr || size <= 0 || at > gguf->file_size || n > gguf->file_size - at) {
        return;
    }
    const size_t page = (size_t)size;
    const size_t lo = (at + page - 1) / page * page; /* the mapping is page aligned */
    const size_t hi = (at + n) / page * page;
    if (hi > lo) {
        /* advice: refused, the pages stay where they were */
        (void)madvise((uint8_t *)gguf->mapping + lo, hi - lo, MADV_DONTNEED);
    }
}

void rf_gguf_free(struct rf_gguf *gguf)
{
    free(gguf->kv);
    free(gguf->tensors);
    for (size_t i = 0; i < gguf->shard_count; i++) {
        if (gguf->shards[i].mapping != nullptr) {
            munmap(gguf->shards[i].mapping, gguf->shards[i].file_size);
        }
    }
    free(gguf->shards);
    if (gguf->mapping != nullptr) {
        munmap(gguf->mapping, gguf->file_size);
    }
    *gguf = (struct rf_gguf){0};
}

bool rf_gguf_string_eq(struct rf_gguf_string s, const char *text)
{
    const size_t n = strlen(text);
    return s.size == n && (n == 0 || memcmp(s.data, text, n) == 0);
}

const struct rf_gguf_tensor *rf_gguf_find_tensor(const struct rf_gguf *gguf, const char *name)
{
    for (size_t i = 0; i < gguf->tensor_count; i++) {
        if (rf_gguf_string_eq(gguf->tensors[i].name, name)) {
            return &gguf->tensors[i];
        }
    }
    return nullptr;
}

const struct rf_gguf_kv *rf_gguf_find_kv(const struct rf_gguf *gguf, const char *key)
{
    for (size_t i = 0; i < gguf->kv_count; i++) {
        if (rf_gguf_string_eq(gguf->kv[i].key, key)) {
            return &gguf->kv[i];
        }
    }
    return nullptr;
}

bool rf_gguf_get_uint(const struct rf_gguf *gguf, const char *key, uint64_t *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(gguf, key);
    if (kv == nullptr) {
        return false;
    }
    switch (kv->type) {
    case RF_GGUF_U8:
    case RF_GGUF_U16:
    case RF_GGUF_U32:
    case RF_GGUF_U64:
        *out = kv->value.u;
        return true;
    case RF_GGUF_I8:
    case RF_GGUF_I16:
    case RF_GGUF_I32:
    case RF_GGUF_I64:
        if (kv->value.i < 0) {
            return false;
        }
        *out = (uint64_t)kv->value.i;
        return true;
    default:
        return false;
    }
}

bool rf_gguf_get_float(const struct rf_gguf *gguf, const char *key, double *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(gguf, key);
    if (kv == nullptr || (kv->type != RF_GGUF_F32 && kv->type != RF_GGUF_F64)) {
        return false;
    }
    *out = kv->value.f;
    return true;
}

bool rf_gguf_get_string(const struct rf_gguf *gguf, const char *key, struct rf_gguf_string *out)
{
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(gguf, key);
    if (kv == nullptr || kv->type != RF_GGUF_STRING) {
        return false;
    }
    *out = kv->value.s;
    return true;
}

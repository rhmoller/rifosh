#include "rf_loader.h"

#include "rf_gguf.h"
#include "rf_gpu.h"
#include "rf_quant.h"
#include "rf_weight.h"

#include <hip/hip_runtime_api.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void rf_loader_fail(struct rf_loader *l, const char *format, ...)
{
    if (!l->ok) {
        return; /* keep the first message */
    }
    l->ok = false;
    if (l->error != nullptr && l->error_size > 0) {
        va_list args;
        va_start(args, format);
        (void)vsnprintf(l->error, l->error_size, format, args);
        va_end(args);
    }
}

void rf_loader_check_architecture(struct rf_loader *l)
{
    struct rf_gguf_string arch = {0};
    if (!rf_gguf_get_string(l->g, "general.architecture", &arch) ||
        !rf_gguf_string_eq(arch, l->arch)) {
        rf_loader_fail(l, "the file's architecture is not %s", l->arch);
    }
}

/* <arch>.<key> */
static const char *full_key(const struct rf_loader *l, const char *key, char *full, size_t size)
{
    (void)snprintf(full, size, "%s.%s", l->arch, key);
    return full;
}

void rf_loader_expect_uint(struct rf_loader *l, const char *key, uint64_t want)
{
    uint64_t value = 0;
    char full[96];
    if (!rf_gguf_get_uint(l->g, full_key(l, key, full, sizeof full), &value) || value != want) {
        rf_loader_fail(l, "key %s is not %llu", full, (unsigned long long)want);
    }
}

uint64_t rf_loader_uint(struct rf_loader *l, const char *key)
{
    uint64_t value = 0;
    char full[96];
    if (!rf_gguf_get_uint(l->g, full_key(l, key, full, sizeof full), &value)) {
        rf_loader_fail(l, "key %s is missing", full);
    }
    return value;
}

float rf_loader_float(struct rf_loader *l, const char *key)
{
    double value = 0.0;
    char full[96];
    if (!rf_gguf_get_float(l->g, full_key(l, key, full, sizeof full), &value)) {
        rf_loader_fail(l, "key %s is missing", full);
    }
    return (float)value;
}

/* Element i of an integer array (any width; signed values must be >= 0). */
static bool array_uint(const struct rf_gguf_array *a, uint64_t i, uint64_t *out)
{
    const uint8_t *p = a->data;
    switch (a->type) {
    case RF_GGUF_U8:
    case RF_GGUF_BOOL:
        *out = p[i];
        return true;
    case RF_GGUF_U32:
    case RF_GGUF_I32: {
        uint32_t v = 0;
        memcpy(&v, p + i * 4, 4);
        *out = v;
        return a->type == RF_GGUF_U32 || (int32_t)v >= 0;
    }
    case RF_GGUF_U64:
    case RF_GGUF_I64: {
        uint64_t v = 0;
        memcpy(&v, p + i * 8, 8);
        *out = v;
        return a->type == RF_GGUF_U64 || (int64_t)v >= 0;
    }
    default:
        return false;
    }
}

void rf_loader_uint_array(struct rf_loader *l, const char *key, uint64_t n, uint64_t *out)
{
    char full[96];
    const struct rf_gguf_kv *kv = rf_gguf_find_kv(l->g, full_key(l, key, full, sizeof full));
    if (kv == nullptr || kv->type != RF_GGUF_ARRAY || kv->value.array.count != n) {
        rf_loader_fail(l, "key %s is not an array of %llu", full, (unsigned long long)n);
        return;
    }
    for (uint64_t i = 0; i < n; i++) {
        if (!array_uint(&kv->value.array, i, &out[i])) {
            rf_loader_fail(l, "key %s holds something other than unsigned integers", full);
            return;
        }
    }
}

const struct rf_gguf_tensor *rf_loader_find(struct rf_loader *l, const char *name, uint32_t ndim,
                                            const uint64_t *ne, bool optional)
{
    const struct rf_gguf_tensor *t = rf_gguf_find_tensor(l->g, name);
    if (t == nullptr) {
        if (!optional) {
            rf_loader_fail(l, "tensor %s is missing", name);
        }
        return nullptr;
    }
    bool shape_ok = true;
    for (uint32_t i = 0; i < RF_GGUF_MAX_DIMS && shape_ok; i++) {
        shape_ok = t->ne[i] == (i < ndim ? ne[i] : 1); /* (a file's ne is 1 past its ndim) */
    }
    if (!shape_ok) {
        rf_loader_fail(l, "tensor %s has an unexpected shape", name);
        return nullptr;
    }
    return t;
}

size_t rf_loader_data_size(const struct rf_gguf *g)
{
    return g->shard_count > 0 ? g->total_data_size : g->file_size - (size_t)(g->data - g->file);
}

/* What host tensor i takes of the data section: its bytes and the padding after them, up to
 * the alignment the next tensor starts at (or the end of the file). */
static size_t host_extent(const struct rf_loader *l, size_t i)
{
    const size_t alignment = l->g->alignment;
    const size_t left = rf_loader_data_size(l->g) - l->host[i]->offset;
    const size_t size = l->host[i]->size;
    const size_t padded = size + (alignment - size % alignment) % alignment;
    return padded < left ? padded : left;
}

/* A tensor's device offset is its file offset less what the host tensors before it take. */
const void *rf_loader_device(const struct rf_loader *l, const struct rf_gguf_tensor *t)
{
    if (t == nullptr || l->device == nullptr) {
        return nullptr;
    }
    uint64_t offset = t->offset;
    for (size_t i = 0; i < RF_LOADER_HOST; i++) {
        if (l->host[i] == t) {
            return nullptr; /* it is not there */
        }
        if (l->host[i] != nullptr && l->host[i]->offset < t->offset) {
            offset -= host_extent(l, i);
        }
    }
    return l->device + offset;
}

const void *rf_loader_tensor(struct rf_loader *l, const char *name, enum rf_qtype type,
                             uint64_t ne0, uint64_t ne1, bool optional)
{
    const uint64_t ne[2] = {ne0, ne1};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, ne1 > 1 ? 2 : 1, ne, optional);
    if (t != nullptr && t->type != type) {
        rf_loader_fail(l, "tensor %s is %s, not %s", name, rf_qtype_name(t->type),
                       rf_qtype_name(type));
        return nullptr;
    }
    return rf_loader_device(l, t);
}

const float *rf_loader_vector(struct rf_loader *l, const char *name, uint64_t ne0, uint64_t ne1,
                              bool optional)
{
    return rf_loader_tensor(l, name, RF_F32, ne0, ne1, optional);
}

struct rf_weight rf_loader_matrix(struct rf_loader *l, const char *name, uint64_t k, uint64_t rows,
                                  uint64_t experts, bool (*takes)(enum rf_qtype type))
{
    const uint64_t ne[3] = {k, rows, experts};
    const struct rf_gguf_tensor *t = rf_loader_find(l, name, experts > 1 ? 3 : 2, ne, false);
    if (t == nullptr) {
        return (struct rf_weight){0};
    }
    if (!takes(t->type)) {
        rf_loader_fail(l, "tensor %s is %s, which rifosh does not read there", name,
                       rf_qtype_name(t->type));
        return (struct rf_weight){0};
    }
    return (struct rf_weight){
        .data = rf_loader_device(l, t), .type = t->type, .rows = (uint32_t)rows, .k = (uint32_t)k};
}

enum : size_t {
    PIECE = (size_t)16 << 20 /* stays in the CPU's cache between the two copies */
};

/*
 * Copies n bytes of the mapped file g at `from`, a pointer into it, to device memory at `to`,
 * using `pinned` (PIECE bytes) and letting go of the file's pages as it goes (rf_gguf_release).
 *
 * Not hipMemcpy from the mapping: the runtime pins what it copies from, past 1 MiB, and keeps
 * it (ROCm 7.2.4). The file's pages then stay resident for as long as the process lives, and
 * the kernel cannot take them back: the model is in memory twice. This copies through pinned
 * memory of its own, which costs a second copy on the host (notes/2026-12-06-audit.md).
 */
static bool upload_mapping(const struct rf_gguf *g, void *pinned, const uint8_t *from, size_t n,
                           uint8_t *to)
{
    bool ok = true;
    for (size_t done = 0; done < n && ok; done += PIECE) {
        const size_t piece = n - done < PIECE ? n - done : PIECE;
        memcpy(pinned, from + done, piece);
        ok = RF_HIP_CHECK(hipMemcpy(to + done, pinned, piece, hipMemcpyHostToDevice));
        rf_gguf_release(g, (size_t)(from - g->file) + done, piece);
    }
    return ok;
}

static bool zero_device_range(void *pinned, size_t n, uint8_t *to)
{
    bool ok = true;
    for (size_t done = 0; done < n && ok; done += PIECE) {
        const size_t piece = n - done < PIECE ? n - done : PIECE;
        memset(pinned, 0, piece);
        ok = RF_HIP_CHECK(hipMemcpy(to + done, pinned, piece, hipMemcpyHostToDevice));
    }
    return ok;
}

/* Copies `n` bytes starting at virtual data offset `from` of `g` (across shards, if split). */
static bool upload_data_range(const struct rf_gguf *g, size_t from, size_t n, uint8_t *to)
{
    void *pinned = nullptr;
    if (n == 0 || !RF_HIP_CHECK(hipHostMalloc(&pinned, PIECE, hipHostMallocDefault))) {
        return n == 0;
    }
    bool ok = true;
    if (g->shard_count == 0) {
        ok = upload_mapping(g, pinned, g->data + from, n, to);
    } else {
        size_t cur = from;
        const size_t end = from + n;
        for (size_t s = 0; s < g->shard_count && cur < end && ok; s++) {
            const struct rf_gguf_shard *sh = &g->shards[s];
            if (cur < sh->data_offset) {
                const size_t gap_end = end < sh->data_offset ? end : sh->data_offset;
                ok = zero_device_range(pinned, gap_end - cur, to + (cur - from));
                cur = gap_end;
            }
            const size_t sh_end = sh->data_offset + sh->data_size;
            if (ok && cur < end && cur < sh_end) {
                const size_t take_end = end < sh_end ? end : sh_end;
                const struct rf_gguf view = {
                    .file = sh->file,
                    .file_size = sh->file_size,
                    .mapping = sh->mapping,
                };
                ok = upload_mapping(&view, pinned, sh->data + (cur - sh->data_offset),
                                    take_end - cur, to + (cur - from));
                cur = take_end;
            }
        }
    }
    return RF_HIP_CHECK(hipHostFree(pinned)) && ok;
}

bool rf_loader_upload(struct rf_loader *l, const struct rf_gguf_tensor *t, void *to)
{
    if (!upload_data_range(l->g, (size_t)t->offset, t->size, to)) {
        rf_loader_fail(l, "copying a tensor to the device failed");
        return false;
    }
    return true;
}

bool rf_loader_copy(struct rf_loader *l, size_t *size)
{
    const struct rf_gguf *g = l->g;
    const size_t total = rf_loader_data_size(g);
    *size = total;
    for (size_t i = 0; i < RF_LOADER_HOST; i++) {
        *size -= l->host[i] != nullptr ? host_extent(l, i) : 0;
    }
    void *device = nullptr;
    if (!RF_HIP_CHECK(hipMalloc(&device, *size))) {
        char detail[224];
        rf_gpu_alloc_error(*size, detail, sizeof detail);
        rf_loader_fail(l, "%s", detail);
        return false;
    }
    l->device = device;
    size_t to = 0;
    for (size_t from = 0; from < total;) {
        /* the next host tensor at or after `from`, if any: copy up to it, then jump over it */
        size_t end = total;
        size_t skip = 0;
        for (size_t i = 0; i < RF_LOADER_HOST; i++) {
            if (l->host[i] != nullptr && l->host[i]->offset >= from && l->host[i]->offset < end) {
                end = l->host[i]->offset;
                skip = host_extent(l, i);
            }
        }
        if (!upload_data_range(g, from, end - from, l->device + to)) {
            rf_loader_fail(l, "copying the weights to the device failed");
            return false;
        }
        to += end - from;
        from = end + skip;
    }
    return true;
}

void *rf_loader_device_copy(struct rf_loader *l, const void *host, size_t bytes, const char *what)
{
    void *device = nullptr;
    if (bytes > 0 && (!RF_HIP_CHECK(hipMalloc(&device, bytes)) ||
                      !RF_HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice)))) {
        rf_loader_fail(l, "cannot copy %s to the device", what);
    }
    return device;
}

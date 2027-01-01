#include "rf_kvcache.h"

#include "rf_sha256.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    KVCACHE_VERSION = 1u,
    KVCACHE_MAX_TOKENS = 1u << 20,
    IO_BUF_BYTES = 1u << 20, /* 1 MiB buffered file I/O */
};

static const uint8_t kvcache_magic[8] = {'R', 'F', 'K', 'V', '0', '0', '0', '1'};

struct kv_header {
    uint8_t magic[8];
    uint32_t version;
    uint32_t flags;
    uint8_t model_fp[RF_SHA256_BYTES];
    uint32_t n_tokens;
    uint32_t n_images;
    uint64_t payload_bytes;
    uint64_t payload_hash[2];
};

static_assert(sizeof(struct kv_header) == 80);

struct rf_kvcache_io {
    int fd;
    bool writing;
    bool mem_mode;
    bool failed;
    uint64_t payload_bytes;
    uint64_t hash[2];
    uint8_t *io_buf;
    size_t io_used;
    size_t io_pos;
    uint8_t *mem_buf;
    size_t mem_used;
    size_t mem_cap;
    uint8_t *staging;
    size_t staging_cap;
};

struct rf_kvcache_blob {
    char dir[448];
    uint64_t max_bytes;
    uint8_t model_fp[RF_SHA256_BYTES];
    int32_t *tokens;
    uint32_t n_tokens;
    struct rf_kvcache_span *spans;
    size_t n_spans;
    uint8_t *payload;
    size_t payload_bytes;
    uint64_t payload_hash[2];
};

/* Fast 128-bit streaming mix (splitmix64-inspired two-lane accumulator, >10 GB/s on CPU). */
static void hash_init(uint64_t h[2])
{
    h[0] = 0x243f6a8885a308d3ULL;
    h[1] = 0x13198a2e03707344ULL;
}

static void hash_update(uint64_t h[2], const void *data, size_t n)
{
    const uint8_t *p = data;
    uint64_t a = h[0];
    uint64_t b = h[1];
    size_t i = 0;
    while (i + 16u <= n) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        memcpy(&w0, p + i, 8u);
        memcpy(&w1, p + i + 8u, 8u);
        a = (a ^ w0) * 0x9e3779b97f4a7c15ULL;
        b = (b ^ w1) * 0xbf58476d1ce4e5b9ULL;
        a ^= b >> 27u;
        b ^= a >> 31u;
        i += 16u;
    }
    while (i < n) {
        a = (a ^ (uint64_t)p[i]) * 0x9e3779b97f4a7c15ULL;
        const uint64_t tmp = a;
        a = b ^ (a >> 29u);
        b = tmp;
        i++;
    }
    h[0] = a;
    h[1] = b;
}

static bool write_all_fd(int fd, const void *buf, size_t n)
{
    const uint8_t *p = buf;
    while (n > 0) {
        const ssize_t w = write(fd, p, n);
        if (w > 0) {
            p += (size_t)w;
            n -= (size_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static bool read_all_fd(int fd, void *buf, size_t n)
{
    uint8_t *p = buf;
    while (n > 0) {
        const ssize_t r = read(fd, p, n);
        if (r > 0) {
            p += (size_t)r;
            n -= (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

static bool io_flush(struct rf_kvcache_io *io)
{
    if (!io->writing || io->io_used == 0) {
        return !io->failed;
    }
    if (!write_all_fd(io->fd, io->io_buf, io->io_used)) {
        io->failed = true;
        return false;
    }
    io->io_used = 0;
    return true;
}

static bool io_init(struct rf_kvcache_io *io, int fd, bool writing)
{
    *io = (struct rf_kvcache_io){.fd = fd, .writing = writing};
    hash_init(io->hash);
    io->io_buf = malloc(IO_BUF_BYTES);
    io->staging = malloc(RF_KVCACHE_STAGING_BYTES);
    if (io->io_buf == nullptr || io->staging == nullptr) {
        free(io->io_buf);
        free(io->staging);
        *io = (struct rf_kvcache_io){.fd = -1, .failed = true};
        return false;
    }
    io->staging_cap = RF_KVCACHE_STAGING_BYTES;
    return true;
}

static void io_free(struct rf_kvcache_io *io)
{
    free(io->io_buf);
    free(io->mem_buf);
    free(io->staging);
    *io = (struct rf_kvcache_io){.fd = -1};
}

static bool io_init_mem(struct rf_kvcache_io *io)
{
    *io = (struct rf_kvcache_io){.fd = -1, .writing = true, .mem_mode = true};
    hash_init(io->hash);
    io->staging = malloc(RF_KVCACHE_STAGING_BYTES);
    if (io->staging == nullptr) {
        io->failed = true;
        return false;
    }
    io->staging_cap = RF_KVCACHE_STAGING_BYTES;
    return true;
}

static bool io_mem_append(struct rf_kvcache_io *io, const void *buf, size_t n)
{
    if (n > SIZE_MAX - io->mem_used) {
        io->failed = true;
        return false;
    }
    const size_t need = io->mem_used + n;
    if (need > io->mem_cap) {
        size_t cap = io->mem_cap > 0 ? io->mem_cap : IO_BUF_BYTES;
        while (cap < need) {
            if (cap > SIZE_MAX / 2u) {
                cap = need;
                break;
            }
            cap *= 2u;
        }
        uint8_t *grown = realloc(io->mem_buf, cap);
        if (grown == nullptr) {
            io->failed = true;
            return false;
        }
        io->mem_buf = grown;
        io->mem_cap = cap;
    }
    memcpy(io->mem_buf + io->mem_used, buf, n);
    io->mem_used += n;
    return true;
}

bool rf_kvcache_write(struct rf_kvcache_io *io, const void *buf, size_t n)
{
    if (io == nullptr || !io->writing || io->failed) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    if (buf == nullptr) {
        io->failed = true;
        return false;
    }
    if (io->mem_mode) {
        if (!io_mem_append(io, buf, n)) {
            return false;
        }
        hash_update(io->hash, buf, n);
        io->payload_bytes += (uint64_t)n;
        return true;
    }
    hash_update(io->hash, buf, n);
    io->payload_bytes += (uint64_t)n;
    const uint8_t *p = buf;
    if (io->io_used + n <= IO_BUF_BYTES) {
        memcpy(io->io_buf + io->io_used, p, n);
        io->io_used += n;
        return true;
    }
    if (!io_flush(io)) {
        return false;
    }
    if (n >= IO_BUF_BYTES) {
        if (!write_all_fd(io->fd, p, n)) {
            io->failed = true;
            return false;
        }
        return true;
    }
    memcpy(io->io_buf, p, n);
    io->io_used = n;
    return true;
}

bool rf_kvcache_read(struct rf_kvcache_io *io, void *buf, size_t n)
{
    if (io == nullptr || io->writing || io->failed) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    if (buf == nullptr) {
        io->failed = true;
        return false;
    }
    uint8_t *dst = buf;
    size_t rem = n;
    while (rem > 0) {
        const size_t avail = io->io_used - io->io_pos;
        if (avail > 0) {
            const size_t take = rem < avail ? rem : avail;
            memcpy(dst, io->io_buf + io->io_pos, take);
            io->io_pos += take;
            dst += take;
            rem -= take;
            continue;
        }
        if (rem >= IO_BUF_BYTES) {
            if (!read_all_fd(io->fd, dst, rem)) {
                io->failed = true;
                return false;
            }
            break;
        }
        const ssize_t r = read(io->fd, io->io_buf, IO_BUF_BYTES);
        if (r > 0) {
            io->io_pos = 0;
            io->io_used = (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            io->failed = true;
            return false;
        }
    }
    hash_update(io->hash, buf, n);
    io->payload_bytes += (uint64_t)n;
    return true;
}

void *rf_kvcache_staging(const struct rf_kvcache_io *io, size_t *size_out)
{
    if (io == nullptr || io->staging == nullptr) {
        if (size_out != nullptr) {
            *size_out = 0;
        }
        return nullptr;
    }
    if (size_out != nullptr) {
        *size_out = io->staging_cap;
    }
    return io->staging;
}

static void hash_stat(struct rf_sha256_ctx *ctx, const struct stat *st)
{
    const uint64_t sz = (uint64_t)st->st_size;
    const int64_t mt_s = (int64_t)st->st_mtim.tv_sec;
    const int64_t mt_ns = (int64_t)st->st_mtim.tv_nsec;
    rf_sha256_update(ctx, &sz, sizeof sz);
    rf_sha256_update(ctx, &mt_s, sizeof mt_s);
    rf_sha256_update(ctx, &mt_ns, sizeof mt_ns);
}

static void hash_file_identity(struct rf_sha256_ctx *ctx, const char *path)
{
    if (path == nullptr || path[0] == '\0') {
        const uint8_t zero = 0;
        rf_sha256_update(ctx, &zero, 1u);
        return;
    }
    rf_sha256_update(ctx, path, strlen(path) + 1u);
    struct stat st = {0};
    if (stat(path, &st) == 0) {
        hash_stat(ctx, &st);
        if (S_ISDIR(st.st_mode)) {
            static const char *const files[] = {
                "config.json",
                "model.safetensors.index.json",
                "model.safetensors",
            };
            char sub[4096];
            for (size_t i = 0; i < sizeof files / sizeof files[0]; i++) {
                const int n = snprintf(sub, sizeof sub, "%s/%s", path, files[i]);
                struct stat sst = {0};
                if (n > 0 && (size_t)n < sizeof sub && stat(sub, &sst) == 0) {
                    rf_sha256_update(ctx, files[i], strlen(files[i]) + 1u);
                    hash_stat(ctx, &sst);
                }
            }
        }
    }
}

void rf_kvcache_fingerprint(const char *arch, const char *model_path, const char *draft_path,
                            bool llama_rounding, uint32_t tier_top, bool tier_tail,
                            uint8_t out[RF_SHA256_BYTES])
{
    struct rf_sha256_ctx ctx;
    rf_sha256_init(&ctx);
    rf_sha256_update(&ctx, kvcache_magic, sizeof kvcache_magic);
    if (arch != nullptr) {
        rf_sha256_update(&ctx, arch, strlen(arch) + 1u);
    }
    hash_file_identity(&ctx, model_path);
    hash_file_identity(&ctx, draft_path);
    const uint8_t flags[2] = {llama_rounding ? 1u : 0u, tier_tail ? 1u : 0u};
    rf_sha256_update(&ctx, flags, sizeof flags);
    rf_sha256_update(&ctx, &tier_top, sizeof tier_top);
    rf_sha256_final(&ctx, out);
}

static bool has_rfkv_ext(const char *name)
{
    const size_t n = strlen(name);
    return n > 5u && name[0] != '.' && memcmp(name + n - 5u, ".rfkv", 5u) == 0;
}

static bool join_path(const char *dir, const char *name, char *out, size_t out_size)
{
    const int n = snprintf(out, out_size, "%s/%s", dir, name);
    return n > 0 && (size_t)n < out_size;
}

struct disk_entry {
    char path[512];
    uint64_t bytes;
    int64_t mtime_ns;
};

static int cmp_disk_oldest(const void *pa, const void *pb)
{
    const struct disk_entry *a = pa;
    const struct disk_entry *b = pb;
    if (a->mtime_ns != b->mtime_ns) {
        return a->mtime_ns < b->mtime_ns ? -1 : 1;
    }
    return strcmp(a->path, b->path);
}

static bool collect_disk_entries(const char *dir, struct disk_entry **entries_out,
                                 size_t *count_out, uint64_t *total_out)
{
    DIR *d = opendir(dir);
    if (d == nullptr) {
        return false;
    }
    struct disk_entry *entries = nullptr;
    size_t count = 0;
    size_t cap = 0;
    uint64_t total = 0;
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        char full[512];
        struct stat st = {0};
        if (!has_rfkv_ext(de->d_name) || !join_path(dir, de->d_name, full, sizeof full) ||
            stat(full, &st) != 0 || !S_ISREG(st.st_mode)) {
            continue;
        }
        if (count == cap) {
            const size_t next = cap == 0 ? 16u : cap * 2u;
            struct disk_entry *grown = realloc(entries, next * sizeof *grown);
            if (grown == nullptr) {
                break;
            }
            entries = grown;
            cap = next;
        }
        const uint64_t sz = st.st_size > 0 ? (uint64_t)st.st_size : 0u;
        const int64_t mt = (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
        memcpy(entries[count].path, full, sizeof entries[count].path);
        entries[count].bytes = sz;
        entries[count].mtime_ns = mt;
        count++;
        total += sz;
    }
    (void)closedir(d);
    *entries_out = entries;
    *count_out = count;
    *total_out = total;
    return true;
}

static void evict_to_budget(const char *dir, uint64_t max_bytes, const char *keep_path)
{
    struct disk_entry *entries = nullptr;
    size_t count = 0;
    uint64_t total = 0;
    if (!collect_disk_entries(dir, &entries, &count, &total)) {
        return;
    }
    if (total > max_bytes && count > 1u) {
        qsort(entries, count, sizeof *entries, cmp_disk_oldest);
        for (size_t i = 0; i < count && total > max_bytes; i++) {
            if (keep_path != nullptr && strcmp(entries[i].path, keep_path) == 0) {
                continue;
            }
            if (unlink(entries[i].path) == 0) {
                total = total > entries[i].bytes ? total - entries[i].bytes : 0u;
            }
        }
    }
    free(entries);
}

static bool ensure_dir(const char *dir)
{
    if (dir == nullptr || dir[0] == '\0') {
        return false;
    }
    struct stat st = {0};
    if (stat(dir, &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    char buf[512];
    const size_t len = strlen(dir);
    if (len >= sizeof buf) {
        return false;
    }
    memcpy(buf, dir, len + 1u);
    for (size_t i = 1u; i < len; i++) {
        if (buf[i] != '/' || buf[i - 1u] == '/') {
            continue;
        }
        buf[i] = '\0';
        if (mkdir(buf, 0700) != 0 && errno != EEXIST) {
            return false;
        }
        buf[i] = '/';
    }
    if (mkdir(buf, 0700) != 0 && errno != EEXIST) {
        return false;
    }
    return stat(buf, &st) == 0 && S_ISDIR(st.st_mode);
}

static void key_hex_for(const uint8_t model_fp[RF_SHA256_BYTES], const int32_t *tokens,
                        uint32_t n_tokens, const struct rf_kvcache_span *spans, size_t n_spans,
                        char out[24])
{
    struct rf_sha256_ctx ctx;
    rf_sha256_init(&ctx);
    rf_sha256_update(&ctx, model_fp, RF_SHA256_BYTES);
    rf_sha256_update(&ctx, &n_tokens, sizeof n_tokens);
    rf_sha256_update(&ctx, tokens, (size_t)n_tokens * sizeof *tokens);
    if (n_spans > 0 && spans != nullptr) {
        rf_sha256_update(&ctx, spans, n_spans * sizeof *spans);
    }
    uint8_t digest[RF_SHA256_BYTES];
    rf_sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < 8u; i++) {
        out[i * 2u] = hex[digest[i] >> 4u];
        out[i * 2u + 1u] = hex[digest[i] & 0xfu];
    }
    out[16] = '\0';
}

bool rf_kvcache_save(const char *dir, uint64_t max_bytes, const uint8_t model_fp[RF_SHA256_BYTES],
                     const int32_t *tokens, uint32_t n_tokens, const struct rf_kvcache_span *spans,
                     size_t n_spans, rf_kvcache_save_fn save_cb, void *ctx,
                     uint64_t *bytes_written_out)
{
    if (bytes_written_out != nullptr) {
        *bytes_written_out = 0;
    }
    if (dir == nullptr || dir[0] == '\0' || model_fp == nullptr || tokens == nullptr ||
        n_tokens == 0 || n_tokens > KVCACHE_MAX_TOKENS || n_spans > RF_KVCACHE_MAX_IMAGES ||
        save_cb == nullptr || !ensure_dir(dir)) {
        return false;
    }
    char key[24];
    key_hex_for(model_fp, tokens, n_tokens, spans, n_spans, key);
    char final_name[32];
    (void)snprintf(final_name, sizeof final_name, "%s.rfkv", key);
    char final_path[512];
    char tmp_path[512];
    if (!join_path(dir, final_name, final_path, sizeof final_path)) {
        return false;
    }
    const int tn =
        snprintf(tmp_path, sizeof tmp_path, "%s/.tmp-%ld-%s.rfkv", dir, (long)getpid(), key);
    if (tn <= 0 || (size_t)tn >= sizeof tmp_path) {
        return false;
    }

    const int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    struct kv_header hdr = {
        .version = KVCACHE_VERSION,
        .n_tokens = n_tokens,
        .n_images = (uint32_t)n_spans,
    };
    memcpy(hdr.magic, kvcache_magic, sizeof kvcache_magic);
    memcpy(hdr.model_fp, model_fp, RF_SHA256_BYTES);

    struct rf_kvcache_io io = {.fd = -1};
    bool ok = write_all_fd(fd, &hdr, sizeof hdr) &&
              write_all_fd(fd, tokens, (size_t)n_tokens * sizeof *tokens) &&
              (n_spans == 0 || write_all_fd(fd, spans, n_spans * sizeof *spans)) &&
              io_init(&io, fd, true);
    if (ok) {
        ok = save_cb(ctx, &io) && io_flush(&io) && !io.failed;
    }
    if (ok) {
        hdr.payload_bytes = io.payload_bytes;
        hdr.payload_hash[0] = io.hash[0];
        hdr.payload_hash[1] = io.hash[1];
        ok = lseek(fd, 0, SEEK_SET) == 0 && write_all_fd(fd, &hdr, sizeof hdr);
    }
    const uint64_t total_written = sizeof hdr + (uint64_t)n_tokens * sizeof *tokens +
                                   (uint64_t)n_spans * sizeof *spans + io.payload_bytes;
    io_free(&io);
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp_path);
        return false;
    }
    if (rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    if (bytes_written_out != nullptr) {
        *bytes_written_out = total_written;
    }
    const uint64_t budget = max_bytes > 0 ? max_bytes : RF_KVCACHE_DEFAULT_MAX_BYTES;
    evict_to_budget(dir, budget, final_path);
    return true;
}

void rf_kvcache_blob_free(struct rf_kvcache_blob *blob)
{
    if (blob == nullptr) {
        return;
    }
    free(blob->tokens);
    free(blob->spans);
    free(blob->payload);
    free(blob);
}

struct rf_kvcache_blob *rf_kvcache_capture(const char *dir, uint64_t max_bytes,
                                           const uint8_t model_fp[RF_SHA256_BYTES],
                                           const int32_t *tokens, uint32_t n_tokens,
                                           const struct rf_kvcache_span *spans, size_t n_spans,
                                           rf_kvcache_save_fn save_cb, void *ctx)
{
    if (dir == nullptr || dir[0] == '\0' ||
        strlen(dir) >= sizeof((struct rf_kvcache_blob){0}.dir) || model_fp == nullptr ||
        tokens == nullptr || n_tokens == 0 || n_tokens > KVCACHE_MAX_TOKENS ||
        n_spans > RF_KVCACHE_MAX_IMAGES || (n_spans > 0 && spans == nullptr) ||
        save_cb == nullptr) {
        return nullptr;
    }
    struct rf_kvcache_blob *blob = calloc(1, sizeof *blob);
    if (blob == nullptr) {
        return nullptr;
    }
    (void)snprintf(blob->dir, sizeof blob->dir, "%s", dir);
    blob->max_bytes = max_bytes;
    memcpy(blob->model_fp, model_fp, RF_SHA256_BYTES);
    blob->n_tokens = n_tokens;
    blob->n_spans = n_spans;
    blob->tokens = malloc((size_t)n_tokens * sizeof *blob->tokens);
    if (n_spans > 0) {
        blob->spans = malloc(n_spans * sizeof *blob->spans);
    }
    if (blob->tokens == nullptr || (n_spans > 0 && blob->spans == nullptr)) {
        rf_kvcache_blob_free(blob);
        return nullptr;
    }
    memcpy(blob->tokens, tokens, (size_t)n_tokens * sizeof *blob->tokens);
    if (n_spans > 0) {
        memcpy(blob->spans, spans, n_spans * sizeof *blob->spans);
    }

    struct rf_kvcache_io io = {.fd = -1};
    const bool ok = io_init_mem(&io) && save_cb(ctx, &io) && !io.failed;
    if (!ok) {
        io_free(&io);
        rf_kvcache_blob_free(blob);
        return nullptr;
    }
    blob->payload = io.mem_buf;
    blob->payload_bytes = io.mem_used;
    blob->payload_hash[0] = io.hash[0];
    blob->payload_hash[1] = io.hash[1];
    io.mem_buf = nullptr;
    io_free(&io);
    return blob;
}

bool rf_kvcache_flush_blob(struct rf_kvcache_blob *blob, uint64_t *bytes_written_out)
{
    if (bytes_written_out != nullptr) {
        *bytes_written_out = 0;
    }
    if (blob == nullptr) {
        return false;
    }
    bool ok = ensure_dir(blob->dir);
    char final_path[512];
    char tmp_path[512];
    if (ok) {
        char key[24];
        char final_name[32];
        key_hex_for(blob->model_fp, blob->tokens, blob->n_tokens, blob->spans, blob->n_spans, key);
        (void)snprintf(final_name, sizeof final_name, "%s.rfkv", key);
        const int tn = snprintf(tmp_path, sizeof tmp_path, "%s/.tmp-%ld-%s.rfkv", blob->dir,
                                (long)getpid(), key);
        ok = join_path(blob->dir, final_name, final_path, sizeof final_path) && tn > 0 &&
             (size_t)tn < sizeof tmp_path;
    }
    if (!ok) {
        rf_kvcache_blob_free(blob);
        return false;
    }
    const int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        rf_kvcache_blob_free(blob);
        return false;
    }
    struct kv_header hdr = {
        .version = KVCACHE_VERSION,
        .n_tokens = blob->n_tokens,
        .n_images = (uint32_t)blob->n_spans,
        .payload_bytes = (uint64_t)blob->payload_bytes,
        .payload_hash = {blob->payload_hash[0], blob->payload_hash[1]},
    };
    memcpy(hdr.magic, kvcache_magic, sizeof kvcache_magic);
    memcpy(hdr.model_fp, blob->model_fp, RF_SHA256_BYTES);

    ok = write_all_fd(fd, &hdr, sizeof hdr) &&
         write_all_fd(fd, blob->tokens, (size_t)blob->n_tokens * sizeof *blob->tokens) &&
         (blob->n_spans == 0 ||
          write_all_fd(fd, blob->spans, blob->n_spans * sizeof *blob->spans)) &&
         (blob->payload_bytes == 0 || write_all_fd(fd, blob->payload, blob->payload_bytes));
    const uint64_t total_written = sizeof hdr + (uint64_t)blob->n_tokens * sizeof *blob->tokens +
                                   (uint64_t)blob->n_spans * sizeof *blob->spans +
                                   (uint64_t)blob->payload_bytes;
    if (close(fd) != 0) {
        ok = false;
    }
    if (ok && rename(tmp_path, final_path) != 0) {
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp_path);
    } else {
        if (bytes_written_out != nullptr) {
            *bytes_written_out = total_written;
        }
        const uint64_t budget =
            blob->max_bytes > 0 ? blob->max_bytes : RF_KVCACHE_DEFAULT_MAX_BYTES;
        evict_to_budget(blob->dir, budget, final_path);
    }
    rf_kvcache_blob_free(blob);
    return ok;
}

static const struct rf_kvcache_span *span_at(const struct rf_kvcache_span *spans, size_t n_spans,
                                             uint32_t pos)
{
    if (spans == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < n_spans; i++) {
        if (spans[i].start == pos) {
            return &spans[i];
        }
    }
    return nullptr;
}

static bool header_matches_prefix(int fd, const struct kv_header *hdr, const int32_t *prompt,
                                  uint32_t n_prompt, const struct rf_kvcache_span *prompt_spans,
                                  size_t n_prompt_spans)
{
    if (hdr->n_tokens == 0 || hdr->n_tokens >= n_prompt || hdr->n_images > RF_KVCACHE_MAX_IMAGES) {
        return false;
    }
    int32_t *toks = malloc((size_t)hdr->n_tokens * sizeof *toks);
    struct rf_kvcache_span *spans =
        hdr->n_images > 0 ? malloc((size_t)hdr->n_images * sizeof *spans) : nullptr;
    if (toks == nullptr || (hdr->n_images > 0 && spans == nullptr)) {
        free(toks);
        free(spans);
        return false;
    }
    bool ok = read_all_fd(fd, toks, (size_t)hdr->n_tokens * sizeof *toks) &&
              (hdr->n_images == 0 || read_all_fd(fd, spans, (size_t)hdr->n_images * sizeof *spans));
    uint32_t pos = 0;
    while (ok && pos < hdr->n_tokens) {
        const int32_t ct = toks[pos];
        const int32_t pt = prompt[pos];
        if (ct >= 0 && pt >= 0) {
            if (ct != pt) {
                ok = false;
            }
            pos++;
        } else if (ct < 0 && pt < 0) {
            const struct rf_kvcache_span *cs = span_at(spans, hdr->n_images, pos);
            const struct rf_kvcache_span *ps = span_at(prompt_spans, n_prompt_spans, pos);
            if (cs == nullptr || ps == nullptr || cs->count != ps->count ||
                pos + cs->count > hdr->n_tokens ||
                memcmp(cs->sha256, ps->sha256, RF_SHA256_BYTES) != 0) {
                ok = false;
            } else {
                pos += cs->count;
            }
        } else {
            ok = false;
        }
    }
    free(toks);
    free(spans);
    return ok;
}

static bool probe_candidate(const char *path, const uint8_t model_fp[RF_SHA256_BYTES],
                            const int32_t *prompt, uint32_t n_prompt,
                            const struct rf_kvcache_span *prompt_spans, size_t n_prompt_spans,
                            uint32_t best_tokens, struct kv_header *hdr_out)
{
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct kv_header hdr = {0};
    bool match = read_all_fd(fd, &hdr, sizeof hdr) &&
                 memcmp(hdr.magic, kvcache_magic, sizeof kvcache_magic) == 0 &&
                 hdr.version == KVCACHE_VERSION &&
                 memcmp(hdr.model_fp, model_fp, RF_SHA256_BYTES) == 0 &&
                 hdr.n_tokens > best_tokens && hdr.n_tokens < n_prompt;
    if (match) {
        match = header_matches_prefix(fd, &hdr, prompt, n_prompt, prompt_spans, n_prompt_spans);
    }
    (void)close(fd);
    if (match) {
        *hdr_out = hdr;
    }
    return match;
}

bool rf_kvcache_restore_best(const char *dir, const uint8_t model_fp[RF_SHA256_BYTES],
                             const int32_t *prompt, uint32_t n_prompt,
                             const struct rf_kvcache_span *prompt_spans, size_t n_prompt_spans,
                             uint32_t min_tokens, rf_kvcache_load_fn load_cb, void *ctx,
                             uint32_t *restored_out)
{
    if (restored_out != nullptr) {
        *restored_out = 0;
    }
    if (dir == nullptr || dir[0] == '\0' || model_fp == nullptr || prompt == nullptr ||
        n_prompt <= min_tokens + 1u || load_cb == nullptr) {
        return true;
    }
    DIR *d = opendir(dir);
    if (d == nullptr) {
        return true;
    }
    char best_path[512] = "";
    struct kv_header best_hdr = {0};
    uint32_t best_tokens = min_tokens;
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (!has_rfkv_ext(de->d_name)) {
            continue;
        }
        char full[512];
        if (!join_path(dir, de->d_name, full, sizeof full)) {
            continue;
        }
        struct kv_header hdr = {0};
        if (probe_candidate(full, model_fp, prompt, n_prompt, prompt_spans, n_prompt_spans,
                            best_tokens, &hdr)) {
            best_tokens = hdr.n_tokens;
            best_hdr = hdr;
            memcpy(best_path, full, sizeof best_path);
        }
    }
    (void)closedir(d);
    if (best_path[0] == '\0') {
        return true;
    }

    const int fd = open(best_path, O_RDONLY);
    if (fd < 0) {
        return true;
    }
    const off_t payload_off =
        (off_t)(sizeof(struct kv_header) + (size_t)best_hdr.n_tokens * sizeof(int32_t) +
                (size_t)best_hdr.n_images * sizeof(struct rf_kvcache_span));
    struct rf_kvcache_io io = {.fd = -1};
    uint32_t loaded_pos = 0;
    const bool ready = lseek(fd, payload_off, SEEK_SET) == payload_off && io_init(&io, fd, false);
    const bool ok = ready && load_cb(ctx, &io, &loaded_pos) && !io.failed &&
                    loaded_pos == best_hdr.n_tokens && io.payload_bytes == best_hdr.payload_bytes &&
                    io.hash[0] == best_hdr.payload_hash[0] &&
                    io.hash[1] == best_hdr.payload_hash[1];
    io_free(&io);
    (void)close(fd);
    if (!ok) {
        (void)unlink(best_path); /* corrupt or mismatched file: remove so it never fails again */
        return false;
    }
    (void)utimensat(AT_FDCWD, best_path, nullptr, 0); /* bump mtime for LRU */
    if (restored_out != nullptr) {
        *restored_out = loaded_pos;
    }
    return true;
}

void rf_kvcache_stats(const char *dir, uint32_t *files_out, uint64_t *bytes_out)
{
    uint32_t files = 0;
    uint64_t bytes = 0;
    if (dir != nullptr && dir[0] != '\0') {
        DIR *d = opendir(dir);
        if (d != nullptr) {
            const struct dirent *de = nullptr;
            while ((de = readdir(d)) != nullptr) {
                if (!has_rfkv_ext(de->d_name)) {
                    continue;
                }
                char full[512];
                struct stat st;
                if (join_path(dir, de->d_name, full, sizeof full) && stat(full, &st) == 0 &&
                    S_ISREG(st.st_mode)) {
                    files++;
                    bytes += (uint64_t)st.st_size;
                }
            }
            (void)closedir(d);
        }
    }
    if (files_out != nullptr) {
        *files_out = files;
    }
    if (bytes_out != nullptr) {
        *bytes_out = bytes;
    }
}

#include "rf_gpu_diag.h"

#include <dirent.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
    DIAG_PATH_CAP = 512,
    DIAG_FMT_CAP = 1536,
};

static void copy_clamped(const char *src, char *out, size_t out_size)
{
    if (out == nullptr || out_size == 0) {
        return;
    }
    const size_t len = strlen(src);
    const size_t n = len < out_size - 1U ? len : out_size - 1U;
    if (n > 0) {
        memcpy(out, src, n);
    }
    out[n] = '\0';
}

static bool join_path(const char *base, size_t blen, const char *rel, char *out, size_t out_size)
{
    const size_t rlen = strlen(rel);
    if (blen + 1U + rlen >= out_size) {
        return false;
    }
    if (blen > 0) {
        memcpy(out, base, blen);
    }
    out[blen] = '/';
    memcpy(out + blen + 1U, rel, rlen + 1U);
    return true;
}

static bool join_root(const char *root, const char *rel, char *out, size_t out_size)
{
    const char *base = root != nullptr ? root : "";
    size_t blen = strlen(base);
    while (blen > 0 && base[blen - 1] == '/') {
        blen--;
    }
    return join_path(base, blen, rel, out, out_size);
}

static bool join_subpath(const char *dir, const char *mid, const char *leaf, char *out,
                         size_t out_size)
{
    const int n = snprintf(out, out_size, "%s/%s/%s", dir, mid, leaf);
    return n > 0 && (size_t)n < out_size;
}

static enum rf_gpu_node_state probe_node(const char *path)
{
    if (access(path, F_OK) != 0) {
        return RF_GPU_NODE_MISSING;
    }
    if (access(path, R_OK | W_OK) != 0) {
        return RF_GPU_NODE_DENIED;
    }
    return RF_GPU_NODE_OK;
}

static enum rf_gpu_node_state probe_render_nodes(const char *dri_dir)
{
    DIR *d = opendir(dri_dir);
    if (d == nullptr) {
        return RF_GPU_NODE_MISSING;
    }
    const size_t dlen = strlen(dri_dir);
    enum rf_gpu_node_state best = RF_GPU_NODE_MISSING;
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (strncmp(de->d_name, "renderD", 7) != 0) {
            continue;
        }
        char node_path[DIAG_PATH_CAP];
        if (!join_path(dri_dir, dlen, de->d_name, node_path, sizeof node_path)) {
            continue;
        }
        const enum rf_gpu_node_state st = probe_node(node_path);
        if (st == RF_GPU_NODE_OK) {
            best = RF_GPU_NODE_OK;
            break;
        }
        if (st == RF_GPU_NODE_DENIED) {
            best = RF_GPU_NODE_DENIED;
        }
    }
    (void)closedir(d);
    return best;
}

static bool read_text_head(const char *path, char *buf, size_t cap)
{
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    const size_t n = fread(buf, 1, cap - 1U, f);
    (void)fclose(f);
    buf[n] = '\0';
    return n > 0;
}

static bool read_u64_sysfs(const char *path, uint64_t *out)
{
    char buf[64];
    if (!read_text_head(path, buf, sizeof buf)) {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const unsigned long long v = strtoull(buf, &end, 10);
    if (end == buf || errno != 0) {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static void probe_drm_gtt(const char *drm_dir, struct rf_gpu_host_info *out)
{
    DIR *d = opendir(drm_dir);
    if (d == nullptr) {
        return;
    }
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (strncmp(de->d_name, "card", 4) != 0 || strchr(de->d_name, '-') != nullptr ||
            strlen(de->d_name) > 32U) {
            continue;
        }
        char total_path[DIAG_PATH_CAP];
        uint64_t total = 0;
        if (!join_subpath(drm_dir, de->d_name, "device/mem_info_gtt_total", total_path,
                          sizeof total_path) ||
            !read_u64_sysfs(total_path, &total) || total == 0) {
            continue;
        }
        out->has_gtt_total = true;
        out->gtt_total_bytes = total;

        char used_path[DIAG_PATH_CAP];
        uint64_t used = 0;
        if (join_subpath(drm_dir, de->d_name, "device/mem_info_gtt_used", used_path,
                         sizeof used_path) &&
            read_u64_sysfs(used_path, &used)) {
            out->has_gtt_used = true;
            out->gtt_used_bytes = used;
        }
        break;
    }
    (void)closedir(d);
}

static void probe_meminfo(const char *meminfo_path, struct rf_gpu_host_info *out)
{
    char buf[2048];
    if (!read_text_head(meminfo_path, buf, sizeof buf)) {
        return;
    }
    const char *line = buf;
    while (*line != '\0') {
        if (strncmp(line, "MemTotal:", 9) == 0) {
            const char *p = line + 9;
            while (*p == ' ' || *p == '\t') {
                p++;
            }
            char *end = nullptr;
            errno = 0;
            const unsigned long long kb = strtoull(p, &end, 10);
            if (end != p && errno == 0 && kb > 0 && kb <= UINT64_MAX / 1024ULL) {
                out->has_ram_total = true;
                out->ram_total_bytes = (uint64_t)kb * 1024ULL;
            }
            return;
        }
        const char *nl = strchr(line, '\n');
        if (nl == nullptr) {
            return;
        }
        line = nl + 1;
    }
}

void rf_gpu_diag_probe(const char *root, struct rf_gpu_host_info *out)
{
    if (out == nullptr) {
        return;
    }
    *out = (struct rf_gpu_host_info){0};

    char path[DIAG_PATH_CAP];
    if (join_root(root, "dev/kfd", path, sizeof path)) {
        out->kfd = probe_node(path);
    }
    if (join_root(root, "dev/dri", path, sizeof path)) {
        out->render = probe_render_nodes(path);
    }
    if (join_root(root, "sys/class/drm", path, sizeof path)) {
        probe_drm_gtt(path, out);
    }
    if (join_root(root, "proc/meminfo", path, sizeof path)) {
        probe_meminfo(path, out);
    }
}

bool rf_gpu_diag_no_device(const struct rf_gpu_host_info *h, char *out, size_t out_size)
{
    if (h == nullptr || out == nullptr || out_size == 0) {
        return false;
    }
    const char *msg = nullptr;
    if (h->kfd == RF_GPU_NODE_MISSING) {
        msg = "/dev/kfd is missing (check that the amdgpu kernel driver is loaded, or pass "
              "--device=/dev/kfd --device=/dev/dri in a container)";
    } else if (h->kfd == RF_GPU_NODE_DENIED) {
        msg = "/dev/kfd permission denied (add your user to the 'render' and 'video' groups and "
              "re-login)";
    } else if (h->render == RF_GPU_NODE_MISSING) {
        msg = "/dev/dri/renderD* is missing (check that amdgpu DRM is loaded, or pass "
              "--device=/dev/dri in a container)";
    } else if (h->render == RF_GPU_NODE_DENIED) {
        msg = "/dev/dri/renderD* permission denied (add your user to the 'render' and 'video' "
              "groups and re-login)";
    } else {
        msg = "/dev/kfd is accessible, but ROCm sees no HIP device (verify ROCm gfx1151 runtime "
              "support)";
    }
    copy_clamped(msg, out, out_size);
    return true;
}

bool rf_gpu_diag_gtt_capped(const struct rf_gpu_host_info *h)
{
    if (h == nullptr || !h->has_gtt_total || !h->has_ram_total || h->ram_total_bytes == 0) {
        return false;
    }
    return h->gtt_total_bytes < (h->ram_total_bytes / 4ULL) * 3ULL;
}

static double gib_of(uint64_t bytes)
{
    return (double)bytes / (1024.0 * 1024.0 * 1024.0);
}

void rf_gpu_diag_oom(const struct rf_gpu_host_info *h, size_t requested, uint64_t hip_free,
                     uint64_t hip_total, char *out, size_t out_size)
{
    if (out == nullptr || out_size == 0) {
        return;
    }
    const double req_gib = gib_of((uint64_t)requested);
    bool has_pool = false;
    uint64_t pool_free = 0;
    uint64_t pool_total = 0;
    if (h != nullptr && h->has_gtt_total) {
        if (h->has_gtt_used && h->gtt_used_bytes <= h->gtt_total_bytes) {
            pool_free = h->gtt_total_bytes - h->gtt_used_bytes;
            pool_total = h->gtt_total_bytes;
            has_pool = true;
        } else if (hip_total >= h->gtt_total_bytes / 2ULL) {
            pool_free = hip_free;
            pool_total = hip_total;
            has_pool = true;
        }
    } else if (hip_total > 0) {
        pool_free = hip_free;
        pool_total = hip_total;
        has_pool = true;
    }

    char buf[DIAG_FMT_CAP];
    if (rf_gpu_diag_gtt_capped(h)) {
        if (has_pool) {
            (void)snprintf(buf, sizeof buf,
                           "cannot allocate %.2f GiB on GPU (%.1f / %.1f GiB GTT free of %.1f GiB "
                           "RAM; raise amdgpu.gttsize / ttm.pages_limit or lower --context / "
                           "--slots)",
                           req_gib, gib_of(pool_free), gib_of(pool_total),
                           gib_of(h->ram_total_bytes));
        } else {
            (void)snprintf(buf, sizeof buf,
                           "cannot allocate %.2f GiB on GPU (%.1f GiB GTT limit on %.1f GiB RAM; "
                           "raise amdgpu.gttsize / ttm.pages_limit or lower --context / --slots)",
                           req_gib, gib_of(h->gtt_total_bytes), gib_of(h->ram_total_bytes));
        }
        copy_clamped(buf, out, out_size);
        return;
    }

    if (has_pool) {
        (void)snprintf(buf, sizeof buf,
                       "cannot allocate %.2f GiB on GPU (%.1f GiB free of %.1f GiB)", req_gib,
                       gib_of(pool_free), gib_of(pool_total));
        copy_clamped(buf, out, out_size);
        return;
    }
    (void)snprintf(buf, sizeof buf, "cannot allocate %.2f GiB on GPU", req_gib);
    copy_clamped(buf, out, out_size);
}

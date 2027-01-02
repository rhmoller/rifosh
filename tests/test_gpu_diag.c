#include "rf_gpu_diag.h"
#include "rf_test.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static bool write_text_file(const char *dir, const char *rel, const char *text)
{
    char path[512];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, rel);
    if (n <= 0 || (size_t)n >= sizeof path) {
        return false;
    }
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    const size_t len = strlen(text);
    const bool ok = fwrite(text, 1, len, f) == len;
    (void)fclose(f);
    return ok;
}

static bool make_dir(const char *dir, const char *rel)
{
    char path[512];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, rel);
    return n > 0 && (size_t)n < sizeof path && mkdir(path, 0755) == 0;
}

static void remove_file(const char *dir, const char *rel)
{
    char path[512];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, rel);
    if (n > 0 && (size_t)n < sizeof path) {
        (void)chmod(path, 0644);
        (void)unlink(path);
    }
}

static void remove_dir(const char *dir, const char *rel)
{
    char path[512];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, rel);
    if (n > 0 && (size_t)n < sizeof path) {
        (void)rmdir(path);
    }
}

RF_TEST(no_device_hints_distinguish_missing_and_denied_nodes)
{
    char msg[256];
    struct rf_gpu_host_info h = {.kfd = RF_GPU_NODE_MISSING, .render = RF_GPU_NODE_MISSING};
    RF_CHECK(rf_gpu_diag_no_device(&h, msg, sizeof msg));
    RF_CHECK(strstr(msg, "/dev/kfd is missing") != nullptr);

    h = (struct rf_gpu_host_info){.kfd = RF_GPU_NODE_DENIED, .render = RF_GPU_NODE_OK};
    RF_CHECK(rf_gpu_diag_no_device(&h, msg, sizeof msg));
    RF_CHECK(strstr(msg, "/dev/kfd permission denied") != nullptr);
    RF_CHECK(strstr(msg, "render") != nullptr && strstr(msg, "video") != nullptr);

    h = (struct rf_gpu_host_info){.kfd = RF_GPU_NODE_OK, .render = RF_GPU_NODE_MISSING};
    RF_CHECK(rf_gpu_diag_no_device(&h, msg, sizeof msg));
    RF_CHECK(strstr(msg, "/dev/dri/renderD* is missing") != nullptr);

    h = (struct rf_gpu_host_info){.kfd = RF_GPU_NODE_OK, .render = RF_GPU_NODE_DENIED};
    RF_CHECK(rf_gpu_diag_no_device(&h, msg, sizeof msg));
    RF_CHECK(strstr(msg, "/dev/dri/renderD* permission denied") != nullptr);

    h = (struct rf_gpu_host_info){.kfd = RF_GPU_NODE_OK, .render = RF_GPU_NODE_OK};
    RF_CHECK(rf_gpu_diag_no_device(&h, msg, sizeof msg));
    RF_CHECK(strstr(msg, "gfx1151") != nullptr);

    RF_CHECK(!rf_gpu_diag_no_device(nullptr, msg, sizeof msg));
    RF_CHECK(!rf_gpu_diag_no_device(&h, nullptr, sizeof msg));
    RF_CHECK(!rf_gpu_diag_no_device(&h, msg, 0));
}

RF_TEST(oom_messages_flag_stock_linux_gtt_cap)
{
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    char msg[256];

    /* Stock Linux 50% GTT limit on a 128 GB Strix Halo (~62 GiB GTT of 124 GiB RAM). */
    const struct rf_gpu_host_info capped = {
        .has_gtt_total = true,
        .has_gtt_used = true,
        .has_ram_total = true,
        .gtt_total_bytes = 62ULL * gib,
        .gtt_used_bytes = 4ULL * gib,
        .ram_total_bytes = 124ULL * gib,
    };
    RF_CHECK(rf_gpu_diag_gtt_capped(&capped));
    rf_gpu_diag_oom(&capped, (size_t)(50ULL * gib), 0, 0, msg, sizeof msg);
    RF_CHECK(strstr(msg, "cannot allocate 50.00 GiB on GPU") != nullptr);
    RF_CHECK(strstr(msg, "58.0 / 62.0 GiB GTT free of 124.0 GiB RAM") != nullptr);
    RF_CHECK(strstr(msg, "ttm.pages_limit") != nullptr);

    /* Tuned Strix Halo (~117 GiB GTT of 124 GiB RAM): no spurious kernel-param warning. */
    const struct rf_gpu_host_info tuned = {
        .has_gtt_total = true,
        .has_gtt_used = true,
        .has_ram_total = true,
        .gtt_total_bytes = 117ULL * gib,
        .gtt_used_bytes = 105ULL * gib,
        .ram_total_bytes = 124ULL * gib,
    };
    RF_CHECK(!rf_gpu_diag_gtt_capped(&tuned));
    rf_gpu_diag_oom(&tuned, (size_t)(20ULL * gib), 0, 0, msg, sizeof msg);
    RF_CHECK(strstr(msg, "12.0 GiB free of 117.0 GiB") != nullptr);
    RF_CHECK(strstr(msg, "ttm.pages_limit") == nullptr);

    /* Fallback to HIP memory info or bare size when sysfs is unavailable. */
    rf_gpu_diag_oom(nullptr, (size_t)(16ULL * gib), 3ULL * gib, 32ULL * gib, msg, sizeof msg);
    RF_CHECK(strstr(msg, "3.0 GiB free of 32.0 GiB") != nullptr);

    rf_gpu_diag_oom(nullptr, (size_t)(8ULL * gib), 0, 0, msg, sizeof msg);
    RF_CHECK_STR_EQ(msg, "cannot allocate 8.00 GiB on GPU");
}

RF_TEST(probe_reads_synthetic_linux_tree)
{
    char tmpl[] = "/tmp/rf_gpu_diag_XXXXXX";
    const char *root = mkdtemp(tmpl);
    if (root == nullptr) {
        RF_CHECK(false);
        return;
    }

    /* Empty root: everything missing. */
    struct rf_gpu_host_info h;
    rf_gpu_diag_probe(root, &h);
    RF_CHECK(h.kfd == RF_GPU_NODE_MISSING);
    RF_CHECK(h.render == RF_GPU_NODE_MISSING);
    RF_CHECK(!h.has_gtt_total && !h.has_ram_total);

    /* Populate /dev/kfd, /dev/dri/renderD128, /sys/class/drm/card1, and /proc/meminfo. */
    RF_REQUIRE(make_dir(root, "dev"));
    RF_REQUIRE(make_dir(root, "dev/dri"));
    RF_REQUIRE(make_dir(root, "sys"));
    RF_REQUIRE(make_dir(root, "sys/class"));
    RF_REQUIRE(make_dir(root, "sys/class/drm"));
    RF_REQUIRE(make_dir(root, "sys/class/drm/card1-DP-1"));
    RF_REQUIRE(make_dir(root, "sys/class/drm/card1"));
    RF_REQUIRE(make_dir(root, "sys/class/drm/card1/device"));
    RF_REQUIRE(make_dir(root, "proc"));

    RF_REQUIRE(write_text_file(root, "dev/kfd", ""));
    RF_REQUIRE(write_text_file(root, "dev/dri/renderD128", ""));
    RF_REQUIRE(
        write_text_file(root, "sys/class/drm/card1/device/mem_info_gtt_total", "66571993088\n"));
    RF_REQUIRE(
        write_text_file(root, "sys/class/drm/card1/device/mem_info_gtt_used", "4294967296\n"));
    RF_REQUIRE(write_text_file(root, "proc/meminfo",
                               "MemFree:        10000000 kB\nMemTotal:       130023424 kB\n"));

    rf_gpu_diag_probe(root, &h);
    RF_CHECK(h.kfd == RF_GPU_NODE_OK);
    RF_CHECK(h.render == RF_GPU_NODE_OK);
    RF_CHECK(h.has_gtt_total && h.gtt_total_bytes == 66571993088ULL);
    RF_CHECK(h.has_gtt_used && h.gtt_used_bytes == 4294967296ULL);
    RF_CHECK(h.has_ram_total && h.ram_total_bytes == 130023424ULL * 1024ULL);
    RF_CHECK(rf_gpu_diag_gtt_capped(&h));

    if (geteuid() != 0) {
        char kfd_path[512];
        const int kn = snprintf(kfd_path, sizeof kfd_path, "%s/dev/kfd", root);
        RF_REQUIRE(kn > 0 && (size_t)kn < sizeof kfd_path);
        RF_REQUIRE(chmod(kfd_path, 0000) == 0);
        rf_gpu_diag_probe(root, &h);
        RF_CHECK(h.kfd == RF_GPU_NODE_DENIED);
    }

    remove_file(root, "proc/meminfo");
    remove_file(root, "sys/class/drm/card1/device/mem_info_gtt_used");
    remove_file(root, "sys/class/drm/card1/device/mem_info_gtt_total");
    remove_file(root, "dev/dri/renderD128");
    remove_file(root, "dev/kfd");
    remove_dir(root, "proc");
    remove_dir(root, "sys/class/drm/card1/device");
    remove_dir(root, "sys/class/drm/card1");
    remove_dir(root, "sys/class/drm/card1-DP-1");
    remove_dir(root, "sys/class/drm");
    remove_dir(root, "sys/class");
    remove_dir(root, "sys");
    remove_dir(root, "dev/dri");
    remove_dir(root, "dev");
    (void)rmdir(root);
}

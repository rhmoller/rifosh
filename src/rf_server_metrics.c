/*
 * Live server & hardware telemetry for GET /v1/metrics (JSON) and GET /v1/metrics/stream (SSE).
 * Reads Linux sysfs (amdgpu DRM/hwmon, k10temp, nvme, cpufreq) and /proc (stat, meminfo,
 * loadavg, self/statm) without external dependencies; absent sensors are omitted cleanly.
 */
#include "rf_server_internal.h"

#include "rf_buf.h"
#include "rf_http.h"
#include "rf_json.h"
#include "rf_kvcache.h"

#include <dirent.h>
#include <inttypes.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---------------------------------------------------------------- small file readers */

static bool read_file_text(const char *path, char *buf, size_t cap)
{
    if (path == nullptr || path[0] == '\0' || cap < 2) {
        return false;
    }
    FILE *f = fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    const size_t n = fread(buf, 1, cap - 1, f);
    (void)fclose(f);
    buf[n] = '\0';
    return n > 0;
}

static void trim_line(char *s)
{
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static bool read_u64_file(const char *path, uint64_t *out)
{
    char buf[64];
    if (!read_file_text(path, buf, sizeof buf)) {
        return false;
    }
    char *end = nullptr;
    const unsigned long long v = strtoull(buf, &end, 10);
    if (end == buf) {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool read_i64_file(const char *path, int64_t *out)
{
    char buf[64];
    if (!read_file_text(path, buf, sizeof buf)) {
        return false;
    }
    char *end = nullptr;
    const long long v = strtoll(buf, &end, 10);
    if (end == buf) {
        return false;
    }
    *out = (int64_t)v;
    return true;
}

static bool read_u64_in(const char *dir, const char *name, uint64_t *out)
{
    if (dir[0] == '\0') {
        return false;
    }
    char path[256];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    return n > 0 && (size_t)n < sizeof path && read_u64_file(path, out);
}

static bool read_i64_in(const char *dir, const char *name, int64_t *out)
{
    if (dir[0] == '\0') {
        return false;
    }
    char path[256];
    const int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    return n > 0 && (size_t)n < sizeof path && read_i64_file(path, out);
}

/* ---------------------------------------------------------------- sysfs discovery */

static void find_first_subdir(const char *parent, const char *prefix, char *out, size_t out_size)
{
    out[0] = '\0';
    const size_t dir_len = strlen(parent);
    if (dir_len + 2u >= out_size) {
        return;
    }
    DIR *d = opendir(parent);
    if (d == nullptr) {
        return;
    }
    const size_t plen = strlen(prefix);
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        const size_t nlen = strlen(de->d_name);
        if (strncmp(de->d_name, prefix, plen) == 0 && dir_len + 1u + nlen < out_size) {
            memcpy(out, parent, dir_len);
            out[dir_len] = '/';
            memcpy(out + dir_len + 1u, de->d_name, nlen + 1u);
            break;
        }
    }
    (void)closedir(d);
}

static bool card_is_amdgpu(const char *card_dev_dir)
{
    char path[256];
    int n = snprintf(path, sizeof path, "%s/gpu_busy_percent", card_dev_dir);
    if (n > 0 && (size_t)n < sizeof path && access(path, R_OK) == 0) {
        return true;
    }
    n = snprintf(path, sizeof path, "%s/mem_info_gtt_total", card_dev_dir);
    return n > 0 && (size_t)n < sizeof path && access(path, R_OK) == 0;
}

static void probe_drm_gpu(struct server_hw_cache *hw)
{
    DIR *d = opendir("/sys/class/drm");
    if (d == nullptr) {
        return;
    }
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (strncmp(de->d_name, "card", 4) != 0 || strchr(de->d_name, '-') != nullptr ||
            strlen(de->d_name) > 32) {
            continue;
        }
        char dev_dir[128];
        const int n = snprintf(dev_dir, sizeof dev_dir, "/sys/class/drm/%.32s/device", de->d_name);
        if (n <= 0 || (size_t)n >= sizeof dev_dir || !card_is_amdgpu(dev_dir)) {
            continue;
        }
        (void)snprintf(hw->gpu_card_dir, sizeof hw->gpu_card_dir, "%s", dev_dir);
        char hwmon_parent[144];
        const int hn = snprintf(hwmon_parent, sizeof hwmon_parent, "%s/hwmon", dev_dir);
        if (hn > 0 && (size_t)hn < sizeof hwmon_parent) {
            find_first_subdir(hwmon_parent, "hwmon", hw->gpu_hwmon_dir, sizeof hw->gpu_hwmon_dir);
        }
        break;
    }
    (void)closedir(d);
}

static void probe_hwmon_temps(struct server_hw_cache *hw)
{
    DIR *d = opendir("/sys/class/hwmon");
    if (d == nullptr) {
        return;
    }
    const struct dirent *de = nullptr;
    while ((de = readdir(d)) != nullptr) {
        if (strncmp(de->d_name, "hwmon", 5) != 0 || strlen(de->d_name) > 32) {
            continue;
        }
        char name_path[160];
        const int nn =
            snprintf(name_path, sizeof name_path, "/sys/class/hwmon/%.32s/name", de->d_name);
        char name[64];
        if (nn <= 0 || (size_t)nn >= sizeof name_path ||
            !read_file_text(name_path, name, sizeof name)) {
            continue;
        }
        trim_line(name);
        if (hw->cpu_temp_path[0] == '\0' &&
            (strcmp(name, "k10temp") == 0 || strcmp(name, "zenpower") == 0 ||
             strcmp(name, "coretemp") == 0)) {
            (void)snprintf(hw->cpu_temp_path, sizeof hw->cpu_temp_path,
                           "/sys/class/hwmon/%.32s/temp1_input", de->d_name);
        } else if (hw->nvme_temp_path[0] == '\0' && strcmp(name, "nvme") == 0) {
            (void)snprintf(hw->nvme_temp_path, sizeof hw->nvme_temp_path,
                           "/sys/class/hwmon/%.32s/temp1_input", de->d_name);
        }
    }
    (void)closedir(d);
}

static void hw_probe_once(struct server_hw_cache *hw)
{
    if (hw->probed) {
        return;
    }
    hw->probed = true;
    probe_drm_gpu(hw);
    probe_hwmon_temps(hw);
}

/* ---------------------------------------------------------------- CPU / mem / proc samplers */

static bool read_cpu_stat(uint64_t *total_out, uint64_t *idle_out)
{
    char buf[512];
    if (!read_file_text("/proc/stat", buf, sizeof buf) || strncmp(buf, "cpu ", 4) != 0) {
        return false;
    }
    uint64_t vals[10] = {0};
    const char *p = buf + 4;
    size_t count = 0;
    while (count < 10) {
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (*p < '0' || *p > '9') {
            break;
        }
        char *end = nullptr;
        vals[count++] = (uint64_t)strtoull(p, &end, 10);
        p = end;
    }
    if (count < 4) {
        return false;
    }
    uint64_t total = 0;
    for (size_t i = 0; i < count; i++) {
        total += vals[i];
    }
    *total_out = total;
    *idle_out = vals[3] + (count > 4 ? vals[4] : 0u);
    return true;
}

static bool sample_cpu_percent(struct server_hw_cache *hw, double now, double *pct_out)
{
    uint64_t total = 0;
    uint64_t idle = 0;
    if (!read_cpu_stat(&total, &idle)) {
        return false;
    }
    if (!hw->has_cpu_prev) {
        hw->prev_cpu_total = total;
        hw->prev_cpu_idle = idle;
        hw->prev_cpu_time = now;
        hw->has_cpu_prev = true;
        return false;
    }
    if (now - hw->prev_cpu_time >= 0.1) {
        const uint64_t dt = total >= hw->prev_cpu_total ? total - hw->prev_cpu_total : 0u;
        const uint64_t di = idle >= hw->prev_cpu_idle ? idle - hw->prev_cpu_idle : 0u;
        if (dt > 0) {
            const uint64_t busy = dt >= di ? dt - di : 0u;
            hw->last_cpu_pct = 100.0 * (double)busy / (double)dt;
            hw->has_cpu_pct = true;
        }
        hw->prev_cpu_total = total;
        hw->prev_cpu_idle = idle;
        hw->prev_cpu_time = now;
    }
    if (!hw->has_cpu_pct) {
        return false;
    }
    *pct_out = hw->last_cpu_pct;
    return true;
}

static bool sample_cpu_freq_mhz(double *mhz_out)
{
    uint64_t sum_khz = 0;
    uint32_t count = 0;
    for (uint32_t cpu = 0; cpu < 256; cpu++) {
        char path[96];
        (void)snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%u/cpufreq/scaling_cur_freq",
                       cpu);
        uint64_t khz = 0;
        if (!read_u64_file(path, &khz)) {
            if (cpu == 0) {
                return false;
            }
            break;
        }
        sum_khz += khz;
        count++;
    }
    if (count == 0) {
        return false;
    }
    *mhz_out = (double)sum_khz / ((double)count * 1000.0);
    return true;
}

static bool sample_loadavg(double load[3])
{
    char buf[128];
    if (!read_file_text("/proc/loadavg", buf, sizeof buf)) {
        return false;
    }
    const char *p = buf;
    for (int i = 0; i < 3; i++) {
        char *end = nullptr;
        load[i] = strtod(p, &end);
        if (end == p) {
            return false;
        }
        p = end;
    }
    return true;
}

struct mem_sample {
    bool has_total;
    bool has_avail;
    bool has_cached;
    bool has_rss;
    uint64_t total_bytes;
    uint64_t avail_bytes;
    uint64_t cached_bytes;
    uint64_t rss_bytes;
};

static bool parse_meminfo_kb(const char *line, const char *key, uint64_t *bytes_out)
{
    const size_t klen = strlen(key);
    if (strncmp(line, key, klen) != 0) {
        return false;
    }
    const char *p = line + klen;
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    char *end = nullptr;
    const unsigned long long kb = strtoull(p, &end, 10);
    if (end == p) {
        return false;
    }
    *bytes_out = (uint64_t)kb * 1024u;
    return true;
}

static void sample_memory(struct mem_sample *m)
{
    *m = (struct mem_sample){0};
    FILE *f = fopen("/proc/meminfo", "rb");
    if (f != nullptr) {
        char line[128];
        while (fgets(line, (int)sizeof line, f) != nullptr) {
            if (parse_meminfo_kb(line, "MemTotal:", &m->total_bytes)) {
                m->has_total = true;
            } else if (parse_meminfo_kb(line, "MemAvailable:", &m->avail_bytes)) {
                m->has_avail = true;
            } else if (parse_meminfo_kb(line, "Cached:", &m->cached_bytes)) {
                m->has_cached = true;
            }
        }
        (void)fclose(f);
    }
    char statm[128];
    if (read_file_text("/proc/self/statm", statm, sizeof statm)) {
        char *end1 = nullptr;
        char *end2 = nullptr;
        (void)strtoull(statm, &end1, 10);
        const unsigned long long pages = end1 != statm ? strtoull(end1, &end2, 10) : 0ULL;
        const long ps = sysconf(_SC_PAGESIZE);
        if (end2 != end1 && ps > 0) {
            m->rss_bytes = (uint64_t)pages * (uint64_t)ps;
            m->has_rss = true;
        }
    }
}

/* ---------------------------------------------------------------- JSON serialization */

static void field_sep(struct rf_buf *b, bool *first)
{
    if (!*first) {
        rf_buf_append_char(b, ',');
    }
    *first = false;
}

static const char *state_name(enum server_state st)
{
    switch (st) {
    case SRV_STATE_LOADING:
        return "loading";
    case SRV_STATE_ENCODING:
        return "encoding";
    case SRV_STATE_PREFILLING:
        return "prefilling";
    case SRV_STATE_GENERATING:
        return "generating";
    case SRV_STATE_IDLE:
        return "idle";
    }
    return "idle";
}

static void write_server_section(const struct server *s, struct rf_buf *b)
{
    uint32_t queue_depth = 0;
    uint32_t active_conns = 0;
    uint32_t subs = 0;
    for (size_t i = 0; s->conns != nullptr && i < MAX_CONNECTIONS; i++) {
        if (s->conns[i].fd >= 0) {
            active_conns++;
            if (s->conns[i].held) {
                queue_depth++;
            }
            if (s->conns[i].metrics_stream) {
                subs++;
            }
        }
    }
    rf_buf_printf(
        b,
        "\"server\":{\"state\":\"%s\",\"active_requests\":%u,\"queue_depth\":%u,"
        "\"active_connections\":%u,"
        "\"metrics_subscribers\":%u,\"requests_total\":%" PRIu64 ",\"prompt_tokens_total\":%" PRIu64
        ",\"cached_tokens_total\":%" PRIu64 ",\"generated_tokens_total\":%" PRIu64 "}",
        state_name(s->act.state), s->n_active, queue_depth, active_conns, subs, s->requests,
        s->prompt_tokens_total, s->cached_tokens_total, s->generated_tokens_total);
}

static void write_active_section(const struct server *s, double now, struct rf_buf *b)
{
    const struct server_activity *a = &s->act;
    if (a->state == SRV_STATE_IDLE) {
        rf_buf_append_str(b, "\"active\":null");
        return;
    }
    const double elapsed = now > a->started ? now - a->started : 0.0;
    const uint32_t prefilled =
        a->prefill_done > a->cached_tokens ? a->prefill_done - a->cached_tokens : 0u;
    const double prefill_tps =
        a->prefill_seconds > 0.0 ? (double)prefilled / a->prefill_seconds : 0.0;
    const double dec_elapsed =
        a->decode_started > 0.0 && now > a->decode_started ? now - a->decode_started : 0.0;
    const double decode_tps = a->generated_tokens > 0 && dec_elapsed > 0.0
                                  ? (double)a->generated_tokens / dec_elapsed
                                  : 0.0;
    rf_buf_append_str(b, "\"active\":{\"model\":");
    rf_json_write_string(b, a->model, strlen(a->model));
    rf_buf_append_str(b, ",\"endpoint\":");
    rf_json_write_string(b, a->endpoint, strlen(a->endpoint));
    if (a->slot >= 0) {
        rf_buf_printf(b, ",\"slot\":%d", a->slot);
    } else {
        rf_buf_append_str(b, ",\"slot\":null");
    }
    rf_buf_printf(b,
                  ",\"elapsed_s\":%.2f,\"prompt_tokens\":%u,\"cached_tokens\":%u,"
                  "\"prefill_done\":%u,\"prefill_total\":%u,\"prefill_tok_s\":%.1f,"
                  "\"encode_done\":%u,\"encode_total\":%u,\"generated_tokens\":%u,"
                  "\"decode_tok_s\":%.1f,\"drafted\":%s",
                  elapsed, a->prompt_tokens, a->cached_tokens, a->prefill_done, a->prefill_total,
                  prefill_tps, a->encode_done, a->encode_total, a->generated_tokens, decode_tps,
                  a->drafted ? "true" : "false");
    if (a->drafted && a->spec_rounds > 0) {
        const double tpr = (double)(a->spec_rounds + a->spec_accepted) / (double)a->spec_rounds;
        rf_buf_printf(b, ",\"tokens_per_round\":%.2f", tpr);
    }
    rf_buf_append_char(b, '}');
}

static void write_model_entry(const struct model *m, struct rf_buf *b)
{
    rf_buf_append_str(b, "{\"id\":");
    rf_json_write_string(b, m->id, strlen(m->id));
    rf_buf_printf(b, ",\"loaded\":%s,\"context\":%u", m->loaded ? "true" : "false", m->o->context);
    if (m->loaded) {
        rf_buf_append_str(b, ",\"architecture\":");
        rf_json_write_string(b, m->e.architecture, strlen(m->e.architecture));
        rf_buf_printf(b, ",\"drafter\":%s,\"vision\":%s,\"video\":%s,\"slots\":[",
                      m->e.drafter ? "true" : "false", m->e.vision ? "true" : "false",
                      m->e.video ? "true" : "false");
        for (uint32_t sl = 0; sl < m->n_slots; sl++) {
            rf_buf_printf(b, "%s{\"tokens\":%u,\"active\":%s}", sl > 0 ? "," : "", m->caches[sl].n,
                          m->caches[sl].pinned ? "true" : "false");
        }
        const uint32_t base_tokens = m->base_slot != UINT32_MAX ? m->caches[m->base_slot].n : 0u;
        uint32_t embd_used = 0;
        for (size_t e = 0; e < EMBD_CACHE_SLOTS; e++) {
            embd_used += m->embd_cache[e].used ? 1u : 0u;
        }
        rf_buf_printf(b, "],\"base_tokens\":%u,\"embd_cache\":%u", base_tokens, embd_used);
    }
    rf_buf_append_char(b, '}');
}

static void write_models_section(const struct server *s, struct rf_buf *b)
{
    rf_buf_append_str(b, "\"models\":[");
    for (size_t i = 0; i < s->o->n_models; i++) {
        if (i > 0) {
            rf_buf_append_char(b, ',');
        }
        write_model_entry(&s->models[i], b);
    }
    rf_buf_append_char(b, ']');
}

static void write_gpu_section(const struct server_hw_cache *hw, struct rf_buf *b)
{
    if (hw->gpu_card_dir[0] == '\0') {
        rf_buf_append_str(b, "\"gpu\":null");
        return;
    }
    rf_buf_append_str(b, "\"gpu\":{");
    bool first = true;
    uint64_t u = 0;
    int64_t iv = 0;
    if (read_u64_in(hw->gpu_card_dir, "gpu_busy_percent", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"busy_percent\":%" PRIu64, u);
    }
    if (read_u64_in(hw->gpu_hwmon_dir, "freq1_input", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"sclk_mhz\":%.0f", (double)u / 1e6);
    }
    if (read_u64_in(hw->gpu_hwmon_dir, "power1_average", &u) ||
        read_u64_in(hw->gpu_hwmon_dir, "power1_input", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"power_w\":%.1f", (double)u / 1e6);
    }
    if (read_i64_in(hw->gpu_hwmon_dir, "temp1_input", &iv)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"temp_c\":%.1f", (double)iv / 1e3);
    }
    if (read_u64_in(hw->gpu_card_dir, "mem_info_vram_used", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"vram_used_bytes\":%" PRIu64, u);
    }
    if (read_u64_in(hw->gpu_card_dir, "mem_info_vram_total", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"vram_total_bytes\":%" PRIu64, u);
    }
    if (read_u64_in(hw->gpu_card_dir, "mem_info_gtt_used", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"gtt_used_bytes\":%" PRIu64, u);
    }
    if (read_u64_in(hw->gpu_card_dir, "mem_info_gtt_total", &u)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"gtt_total_bytes\":%" PRIu64, u);
    }
    rf_buf_append_char(b, '}');
}

static void write_cpu_section(struct server_hw_cache *hw, double now, struct rf_buf *b)
{
    rf_buf_append_str(b, "\"cpu\":{");
    bool first = true;
    double pct = 0.0;
    if (sample_cpu_percent(hw, now, &pct)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"busy_percent\":%.1f", pct);
    }
    int64_t temp = 0;
    if (hw->cpu_temp_path[0] != '\0' && read_i64_file(hw->cpu_temp_path, &temp)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"temp_c\":%.1f", (double)temp / 1e3);
    }
    if (hw->cpu_freq_checked <= 0.0 || now - hw->cpu_freq_checked >= 2.0) {
        double mhz = 0.0;
        if (sample_cpu_freq_mhz(&mhz)) {
            hw->last_cpu_freq_mhz = mhz;
            hw->has_cpu_freq = true;
        }
        hw->cpu_freq_checked = now;
    }
    if (hw->has_cpu_freq) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"freq_mhz\":%.0f", hw->last_cpu_freq_mhz);
    }
    double load[3] = {0};
    if (sample_loadavg(load)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"load_avg\":[%.2f,%.2f,%.2f]", load[0], load[1], load[2]);
    }
    rf_buf_append_char(b, '}');
}

static void write_memory_section(struct rf_buf *b)
{
    struct mem_sample m;
    sample_memory(&m);
    rf_buf_append_str(b, "\"memory\":{");
    bool first = true;
    if (m.has_total && m.has_avail) {
        const uint64_t used = m.total_bytes >= m.avail_bytes ? m.total_bytes - m.avail_bytes : 0u;
        field_sep(b, &first);
        rf_buf_printf(b, "\"used_bytes\":%" PRIu64, used);
    }
    if (m.has_avail) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"available_bytes\":%" PRIu64, m.avail_bytes);
    }
    if (m.has_total) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"total_bytes\":%" PRIu64, m.total_bytes);
    }
    if (m.has_cached) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"cached_bytes\":%" PRIu64, m.cached_bytes);
    }
    if (m.has_rss) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"process_rss_bytes\":%" PRIu64, m.rss_bytes);
    }
    rf_buf_append_char(b, '}');
}

/* Background NVMe temperature sampler: reading hwmon nvme temp issues a synchronous SMART
 * admin command (~38 ms on Strix Halo), which would stall prefill/decode if done on the main
 * server thread. Samples every 5 s off-thread and wakes immediately on server shutdown. */
static void *nvme_sampler_worker(void *arg)
{
    struct server_hw_cache *hw = arg;
    for (;;) {
        int64_t temp = 0;
        const bool ok = read_i64_file(hw->nvme_temp_path, &temp);
        (void)pthread_mutex_lock(&hw->bg_mu);
        if (ok) {
            hw->last_nvme_temp = temp;
            hw->has_nvme_temp = true;
        }
        if (hw->bg_stop) {
            (void)pthread_mutex_unlock(&hw->bg_mu);
            break;
        }
        struct timespec deadline = {0};
        (void)clock_gettime(CLOCK_REALTIME, &deadline); // NOLINT(misc-include-cleaner)
        deadline.tv_sec += 5;
        (void)pthread_cond_timedwait(&hw->bg_cv, &hw->bg_mu, &deadline);
        const bool stop_now = hw->bg_stop;
        (void)pthread_mutex_unlock(&hw->bg_mu);
        if (stop_now) {
            break;
        }
    }
    return nullptr;
}

void rf_srv_metrics_start(struct server *s)
{
    hw_probe_once(&s->hw);
    if (s->hw.nvme_temp_path[0] == '\0' || s->hw.bg_running) {
        return;
    }
    if (pthread_mutex_init(&s->hw.bg_mu, nullptr) != 0) {
        return;
    }
    if (pthread_cond_init(&s->hw.bg_cv, nullptr) != 0) {
        (void)pthread_mutex_destroy(&s->hw.bg_mu);
        return;
    }
    s->hw.bg_stop = false;
    if (pthread_create(&s->hw.bg_thread, nullptr, nvme_sampler_worker, &s->hw) != 0) {
        (void)pthread_cond_destroy(&s->hw.bg_cv);
        (void)pthread_mutex_destroy(&s->hw.bg_mu);
        return;
    }
    s->hw.bg_running = true;
}

void rf_srv_metrics_stop(struct server *s)
{
    if (!s->hw.bg_running) {
        return;
    }
    (void)pthread_mutex_lock(&s->hw.bg_mu);
    s->hw.bg_stop = true;
    (void)pthread_cond_signal(&s->hw.bg_cv);
    (void)pthread_mutex_unlock(&s->hw.bg_mu);
    (void)pthread_join(s->hw.bg_thread, nullptr);
    (void)pthread_cond_destroy(&s->hw.bg_cv);
    (void)pthread_mutex_destroy(&s->hw.bg_mu);
    s->hw.bg_running = false;
}

static bool sample_nvme_temp(struct server *s, double now, int64_t *temp_out)
{
    if (s->hw.nvme_temp_path[0] == '\0') {
        return false;
    }
    if (s->hw.bg_running) {
        (void)pthread_mutex_lock(&s->hw.bg_mu);
        const bool ok = s->hw.has_nvme_temp;
        *temp_out = s->hw.last_nvme_temp;
        (void)pthread_mutex_unlock(&s->hw.bg_mu);
        return ok;
    }
    /* Single-connection / test path without background thread: sample only when idle, 10 s TTL. */
    if (s->act.state == SRV_STATE_IDLE &&
        (s->hw.nvme_checked <= 0.0 || now - s->hw.nvme_checked >= 10.0)) {
        int64_t temp = 0;
        if (read_i64_file(s->hw.nvme_temp_path, &temp)) {
            s->hw.last_nvme_temp = temp;
            s->hw.has_nvme_temp = true;
        }
        s->hw.nvme_checked = now;
    }
    *temp_out = s->hw.last_nvme_temp;
    return s->hw.has_nvme_temp;
}

static void write_storage_section(struct server *s, double now, struct rf_buf *b)
{
    rf_buf_append_str(b, "\"storage\":{");
    bool first = true;
    int64_t temp = 0;
    if (sample_nvme_temp(s, now, &temp)) {
        field_sep(b, &first);
        rf_buf_printf(b, "\"nvme_temp_c\":%.1f", (double)temp / 1e3);
    }
    if (s->o->cache_dir != nullptr && s->o->cache_dir[0] != '\0') {
        if (s->hw.kv_checked <= 0.0 || now - s->hw.kv_checked >= 1.0) {
            rf_kvcache_stats(s->o->cache_dir, &s->hw.kv_files, &s->hw.kv_bytes);
            s->hw.kv_checked = now;
        }
        field_sep(b, &first);
        rf_buf_printf(b, "\"kvcache_bytes\":%" PRIu64 ",\"kvcache_files\":%u", s->hw.kv_bytes,
                      s->hw.kv_files);
    }
    rf_buf_append_char(b, '}');
}

static uint64_t realtime_ms(void)
{
    struct timespec t = {0};
    (void)clock_gettime(CLOCK_REALTIME, &t);
    return (uint64_t)t.tv_sec * 1000u + (uint64_t)(t.tv_nsec / 1000000L);
}

void rf_srv_metrics_json(struct server *s, struct rf_buf *out)
{
    hw_probe_once(&s->hw);
    const double now = rf_srv_now();
    const double uptime = now > s->started_at ? now - s->started_at : 0.0;
    rf_buf_printf(out, "{\"timestamp_ms\":%" PRIu64 ",\"uptime_s\":%.2f,", realtime_ms(), uptime);
    write_server_section(s, out);
    rf_buf_append_char(out, ',');
    write_active_section(s, now, out);
    rf_buf_append_char(out, ',');
    write_models_section(s, out);
    rf_buf_append_str(out, ",\"hardware\":{");
    write_gpu_section(&s->hw, out);
    rf_buf_append_char(out, ',');
    write_cpu_section(&s->hw, now, out);
    rf_buf_append_char(out, ',');
    write_memory_section(out);
    rf_buf_append_char(out, ',');
    write_storage_section(s, now, out);
    rf_buf_append_str(out, "}}");
}

static bool parse_u64_span(const char *p, size_t len, uint64_t *out)
{
    if (len == 0) {
        return false;
    }
    uint64_t v = 0;
    for (size_t k = 0; k < len; k++) {
        if (p[k] < '0' || p[k] > '9' || v > 1000000u) {
            return false;
        }
        v = v * 10u + (uint64_t)(p[k] - '0');
    }
    *out = v;
    return true;
}

double rf_srv_metrics_interval(struct rf_http_span query)
{
    double interval = 0.5;
    size_t i = 0;
    while (i < query.n) {
        const size_t start = i;
        while (i < query.n && query.p[i] != '&') {
            i++;
        }
        const size_t len = i - start;
        static const char key[] = "interval_ms=";
        const size_t klen = sizeof key - 1;
        uint64_t ms = 0;
        if (len > klen && memcmp(query.p + start, key, klen) == 0 &&
            parse_u64_span(query.p + start + klen, len - klen, &ms) && ms > 0) {
            const uint64_t lo = ms < 100u ? 100u : ms;
            const uint64_t clamped = lo > 10000u ? 10000u : lo;
            interval = (double)clamped / 1000.0;
        }
        i += i < query.n ? 1u : 0u;
    }
    return interval;
}

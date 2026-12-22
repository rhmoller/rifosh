#include "rf_video.h"

#include "rf_buf.h"
#include "rf_image.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <spawn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/poll.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

enum {
    PROBE_TIMEOUT_MS = 10000,
    DECODE_TIMEOUT_MS = 60000,
    KILL_WAIT_MS = 200
};

static double monotonic_now(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t); // NOLINT(misc-include-cleaner)
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static bool fail(char *error, size_t error_size, const char *msg)
{
    if (error != nullptr && error_size > 0) {
        const size_t n = strlen(msg) < error_size - 1 ? strlen(msg) : error_size - 1;
        memcpy(error, msg, n);
        error[n] = '\0';
    }
    return false;
}

static bool parse_i32_strict(const char *s, int32_t *out)
{
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int32_t)v;
    return true;
}

static bool parse_f64_strict(const char *s, double *out)
{
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

static float parse_rational(const char *s)
{
    const char *slash = strchr(s, '/');
    if (slash != nullptr) {
        char num_buf[32];
        const size_t nlen = (size_t)(slash - s);
        if (nlen > 0 && nlen < sizeof num_buf) {
            memcpy(num_buf, s, nlen);
            num_buf[nlen] = '\0';
            int32_t num = 0;
            int32_t den = 0;
            if (parse_i32_strict(num_buf, &num) && parse_i32_strict(slash + 1, &den) && den > 0) {
                return (float)((double)num / (double)den);
            }
        }
        return 0.0f;
    }
    double val = 0.0;
    if (!parse_f64_strict(s, &val)) {
        return 0.0f;
    }
    const float f = (float)val;
    return isfinite(f) ? f : 0.0f;
}

static bool parse_sar(const char *s, int32_t *num_out, int32_t *den_out)
{
    const char *colon = strchr(s, ':');
    if (colon == nullptr) {
        return false;
    }
    char num_buf[32];
    const size_t nlen = (size_t)(colon - s);
    if (nlen == 0 || nlen >= sizeof num_buf) {
        return false;
    }
    memcpy(num_buf, s, nlen);
    num_buf[nlen] = '\0';
    int32_t num = 0;
    int32_t den = 0;
    if (!parse_i32_strict(num_buf, &num) || !parse_i32_strict(colon + 1, &den) || num <= 0 ||
        den <= 0) {
        return false;
    }
    *num_out = num;
    *den_out = den;
    return true;
}

/* ffmpeg 5.1 added -fps_mode; git builds ("N-...") also have it. */
static bool ffmpeg_has_fps_mode(const char *ver)
{
    const char *p = ver[0] == 'n' ? ver + 1 : ver;
    char *end = nullptr;
    const long major = strtol(p, &end, 10);
    if (end == p) {
        return true;
    }
    long minor = 0;
    if (*end == '.') {
        minor = strtol(end + 1, nullptr, 10);
    }
    return major > 5 || (major == 5 && minor >= 1);
}

struct probe_state {
    struct rf_video_info *info;
    int32_t sar_num;
    int32_t sar_den;
    int32_t rotation;
};

static void apply_probe_kv(const char *key, const char *val, struct probe_state *st)
{
    int32_t iv = 0;
    double dv = 0.0;
    if (strcmp(key, "width") == 0 && parse_i32_strict(val, &iv) && iv > 0) {
        st->info->width = (uint32_t)iv;
    } else if (strcmp(key, "height") == 0 && parse_i32_strict(val, &iv) && iv > 0) {
        st->info->height = (uint32_t)iv;
    } else if (strcmp(key, "r_frame_rate") == 0) {
        st->info->fps = parse_rational(val);
    } else if (strcmp(key, "nb_frames") == 0 && strcmp(val, "N/A") != 0 &&
               parse_i32_strict(val, &iv) && iv > 0) {
        st->info->n_frames = iv;
    } else if (strcmp(key, "duration") == 0 && strcmp(val, "N/A") != 0 &&
               st->info->duration < 0.0f && parse_f64_strict(val, &dv) && dv > 0.0 &&
               isfinite((float)dv)) {
        st->info->duration = (float)dv;
    } else if (strcmp(key, "sample_aspect_ratio") == 0) {
        if (!parse_sar(val, &st->sar_num, &st->sar_den)) {
            st->sar_num = 1;
            st->sar_den = 1;
        }
    } else if (strcmp(key, "rotation") == 0 && parse_i32_strict(val, &iv)) {
        st->rotation = iv;
    } else if (strcmp(key, "version") == 0) {
        st->info->has_fps_mode = ffmpeg_has_fps_mode(val);
    }
}

static bool finalize_probe_info(struct probe_state *st)
{
    struct rf_video_info *out = st->info;
    if (out->width == 0 || out->height == 0 || !(out->fps > 0.0f)) {
        return false;
    }
    out->stored_width = out->width;
    out->stored_height = out->height;
    const double sar = (double)st->sar_num / (double)st->sar_den;
    if (sar >= 0.1 && sar <= 10.0) {
        const long w_scaled = lrint((double)out->width * sar);
        if (w_scaled > 0 && w_scaled <= RF_VIDEO_MAX_DIM) {
            out->width = (uint32_t)w_scaled;
        }
    }
    const int32_t rot = st->rotation % 180;
    if (rot == 90 || rot == -90) {
        const uint32_t tmp_s = out->stored_width;
        out->stored_width = out->stored_height;
        out->stored_height = tmp_s;
        const uint32_t tmp_d = out->width;
        out->width = out->height;
        out->height = tmp_d;
    }
    if (out->n_frames <= 0 && out->duration > 0.0f) {
        const double est_d = (double)out->duration * (double)out->fps;
        if (isfinite(est_d) && est_d >= 0.5 && est_d <= (double)INT32_MAX) {
            const long est = lrint(est_d);
            if (est > 0 && est <= INT32_MAX) {
                out->n_frames = (int32_t)est;
            }
        }
    }
    if (out->duration < 0.0f && out->n_frames > 0) {
        const float dur = (float)((double)out->n_frames / (double)out->fps);
        if (isfinite(dur)) {
            out->duration = dur;
        }
    }
    return out->width <= RF_VIDEO_MAX_DIM && out->height <= RF_VIDEO_MAX_DIM &&
           (uint64_t)out->width * out->height <= RF_VIDEO_MAX_PIXELS && out->n_frames > 0;
}

bool rf_video_parse_probe(const char *text, size_t len, struct rf_video_info *out)
{
    if (out == nullptr) {
        return false;
    }
    *out = (struct rf_video_info){.duration = -1.0f, .n_frames = -1, .has_fps_mode = true};
    if (text == nullptr || len == 0) {
        return false;
    }
    struct probe_state st = {.info = out, .sar_num = 1, .sar_den = 1};
    size_t pos = 0;
    while (pos < len) {
        size_t end = pos;
        while (end < len && text[end] != '\n') {
            end++;
        }
        size_t line_len = end - pos;
        if (line_len > 0 && text[pos + line_len - 1] == '\r') {
            line_len--;
        }
        char line[256];
        if (line_len > 0 && line_len < sizeof line) {
            memcpy(line, text + pos, line_len);
            line[line_len] = '\0';
            char *eq = strchr(line, '=');
            if (eq != nullptr) {
                *eq = '\0';
                apply_probe_kv(line, eq + 1, &st);
            }
        }
        pos = end < len ? end + 1 : len;
    }
    return finalize_probe_info(&st);
}

/* Matches llama.cpp mtmd_image_preprocessor_qwen3vl::smart_resize(..., 32, 4096, 25165824, n, 2).
 */
static void qwen_video_smart_resize(uint32_t width, uint32_t height, uint32_t n_frames,
                                    uint32_t *out_w, uint32_t *out_h)
{
    const int factor = 32;
    const int temporal_factor = 2;
    const double min_pixels = 4096.0;
    const double max_pixels = 25165824.0;
    double h = (double)height;
    double w = (double)width;
    if (h < factor || w < factor) {
        const double s = fmax((double)factor / h, (double)factor / w);
        h = (double)(int)(h * s);
        w = (double)(int)(w * s);
    }
    const double tr = nearbyint((double)n_frames / (double)temporal_factor);
    const int64_t t_bar = (int64_t)tr * temporal_factor;
    const double hr = nearbyint(h / (double)factor);
    const double wr = nearbyint(w / (double)factor);
    int h_bar = (int)hr * factor;
    int w_bar = (int)wr * factor;
    if ((double)t_bar * (double)h_bar * (double)w_bar > max_pixels) {
        const double beta = sqrt((double)n_frames * h * w / max_pixels);
        const double hf = floor(h / beta / (double)factor);
        const double wf = floor(w / beta / (double)factor);
        h_bar = (int)hf * factor;
        w_bar = (int)wf * factor;
    } else if ((double)t_bar * (double)h_bar * (double)w_bar < min_pixels) {
        const double beta = sqrt(min_pixels / ((double)n_frames * h * w));
        const double hc = ceil(h * beta / (double)factor);
        const double wc = ceil(w * beta / (double)factor);
        h_bar = (int)hc * factor;
        w_bar = (int)wc * factor;
    }
    *out_w = (uint32_t)(w_bar > factor ? w_bar : factor);
    *out_h = (uint32_t)(h_bar > factor ? h_bar : factor);
}

static int32_t clamp_count(double raw, int32_t lim)
{
    if (!isfinite(raw) || raw >= (double)lim) {
        return lim;
    }
    return raw > 0.0 ? (int32_t)raw : 0;
}

static int32_t plan_frame_count(enum rf_video_template tmpl, const struct rf_video_info *info,
                                uint32_t max_frames)
{
    const double fps_target = 2.0;
    const int32_t src_n = info->n_frames;
    if (tmpl == RF_VIDEO_MUSE_GLIMMER) {
        const int32_t cap = max_frames > 0 && max_frames < RF_VIDEO_MAX_FRAMES_MUSE
                                ? (int32_t)max_frames
                                : RF_VIDEO_MAX_FRAMES_MUSE;
        const int32_t lim = cap < src_n ? cap : src_n;
        int32_t n = clamp_count((double)src_n * fps_target / (double)info->fps, lim);
        n = (n / 2) * 2;
        if (n < 2) {
            n = 2;
        }
        return n > src_n ? src_n : n;
    }
    const int32_t cap = max_frames > 0 && max_frames < RF_VIDEO_MAX_FRAMES_QWEN
                            ? (int32_t)max_frames
                            : RF_VIDEO_MAX_FRAMES_QWEN;
    int32_t n = clamp_count((double)src_n / (double)info->fps * fps_target, cap);
    if (n < 4) {
        n = 4;
    }
    return n > src_n ? src_n : n;
}

static int32_t clamp_index(double pos, int32_t last)
{
    if (!(pos > 0.0)) {
        return 0;
    }
    if (pos >= (double)last) {
        return last;
    }
    return (int32_t)pos;
}

static void fill_plan_schedule(enum rf_video_template tmpl, const struct rf_video_info *info,
                               int32_t n, int32_t *indices, double *timestamps, uint32_t *out_w,
                               uint32_t *out_h)
{
    const uint32_t nf = (uint32_t)n;
    const uint32_t np = (nf + 1u) / 2u;
    const int32_t last = n > 1 && info->n_frames > 1 ? info->n_frames - 1 : 0;
    if (tmpl == RF_VIDEO_MUSE_GLIMMER) {
        const float step = n > 1 ? (float)last / (float)(n - 1) : 0.0f;
        for (int32_t i = 0; i < n - 1; i++) {
            const float pos_f =
                i < n / 2 ? (float)i * step : fmaf(-step, (float)(n - 1 - i), (float)last);
            indices[i] = clamp_index((double)pos_f, last);
        }
        indices[n - 1] = last;
        for (uint32_t g = 0; g < np; g++) {
            timestamps[g] = (double)indices[(size_t)g * 2u] / (double)info->fps;
        }
        return;
    }
    const double step = n > 1 ? (double)last / (double)(n - 1) : 0.0;
    for (int32_t i = 0; i < n; i++) {
        const double pos_d = nearbyint((double)i * step);
        indices[i] = clamp_index(pos_d, last);
    }
    for (uint32_t g = 0; g < np; g++) {
        const size_t first = (size_t)g * 2u;
        const size_t second = first + 1u < nf ? first + 1u : (size_t)nf - 1u;
        timestamps[g] = ((double)indices[first] / (double)info->fps +
                         (double)indices[second] / (double)info->fps) *
                        0.5;
    }
    qwen_video_smart_resize(info->width, info->height, nf, out_w, out_h);
}

bool rf_video_plan_frames(enum rf_video_template tmpl, const struct rf_video_info *info,
                          uint32_t max_frames, struct rf_video_plan *out, char *error,
                          size_t error_size)
{
    if (out == nullptr) {
        return false;
    }
    *out = (struct rf_video_plan){0};
    if (info == nullptr || info->width == 0 || info->height == 0 || !(info->fps > 0.0f) ||
        info->n_frames <= 0) {
        return fail(error, error_size, "invalid video stream metadata");
    }
    if (tmpl != RF_VIDEO_QWEN3VL && tmpl != RF_VIDEO_MUSE_GLIMMER) {
        return fail(error, error_size, "unsupported video template");
    }
    const int32_t n = plan_frame_count(tmpl, info, max_frames);
    if (n <= 0) {
        return fail(error, error_size, "video has no frames");
    }
    const uint32_t nf = (uint32_t)n;
    const uint32_t np = (nf + 1u) / 2u;
    int32_t *indices = calloc(nf, sizeof *indices);
    double *timestamps = calloc(np, sizeof *timestamps);
    if (indices == nullptr || timestamps == nullptr) {
        free(indices);
        free(timestamps);
        return fail(error, error_size, "out of memory");
    }
    fill_plan_schedule(tmpl, info, n, indices, timestamps, &out->frame_width, &out->frame_height);
    out->n_frames = nf;
    out->n_pairs = np;
    out->src_fps = info->fps;
    out->frame_indices = indices;
    out->pair_timestamps = timestamps;
    return true;
}

void rf_video_plan_free(struct rf_video_plan *plan)
{
    if (plan != nullptr) {
        free(plan->frame_indices);
        free(plan->pair_timestamps);
        *plan = (struct rf_video_plan){0};
    }
}

/* ---------------------------------------------------------------- subprocess helpers */

struct child_pipe {
    pid_t pid;
    int fd;
};

static bool spawn_stdout(const char *const argv[], struct child_pipe *out)
{
    *out = (struct child_pipe){.pid = -1, .fd = -1};
    char *cargv[28];
    size_t ac = 0;
    while (argv[ac] != nullptr) {
        if (ac + 1 >= sizeof cargv / sizeof cargv[0]) {
            return false;
        }
        memcpy((void *)&cargv[ac], (const void *)&argv[ac], sizeof cargv[ac]);
        ac++;
    }
    cargv[ac] = nullptr;
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) {
        return false;
    }
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
        (void)close(pipefd[0]);
        (void)close(pipefd[1]);
        return false;
    }
    const bool setup_ok =
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) == 0 &&
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) == 0 &&
        posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO) == 0 &&
        posix_spawn_file_actions_addclose(&actions, pipefd[0]) == 0 &&
        posix_spawn_file_actions_addclose(&actions, pipefd[1]) == 0;
    pid_t pid = -1;
    const int rc = setup_ok ? posix_spawnp(&pid, cargv[0], &actions, nullptr, cargv, environ) : -1;
    (void)posix_spawn_file_actions_destroy(&actions);
    (void)close(pipefd[1]);
    if (rc != 0) {
        (void)close(pipefd[0]);
        return false;
    }
    out->pid = pid;
    out->fd = pipefd[0];
    return true;
}

static void finish_child(struct child_pipe *cp, bool terminate)
{
    if (cp->fd >= 0) {
        (void)close(cp->fd);
        cp->fd = -1;
    }
    if (cp->pid > 0) {
        int status = 0;
        if (terminate) {
            (void)kill(cp->pid, SIGTERM);
            const double end = monotonic_now() + (double)KILL_WAIT_MS * 1e-3;
            while (waitpid(cp->pid, &status, WNOHANG) == 0) {
                if (monotonic_now() >= end) {
                    (void)kill(cp->pid, SIGKILL);
                    break;
                }
                (void)poll(nullptr, 0, 10);
            }
        }
        while (waitpid(cp->pid, &status, 0) < 0 && errno == EINTR) {
        }
        cp->pid = -1;
    }
}

static ssize_t read_deadline(int fd, void *buf, size_t n, double deadline,
                             rf_video_cancel_fn cancel, void *cancel_ctx)
{
    for (;;) {
        if (cancel != nullptr && cancel(cancel_ctx)) {
            errno = ECANCELED;
            return -1;
        }
        const double rem = deadline - monotonic_now();
        if (rem <= 0.0) {
            errno = ETIMEDOUT;
            return -1;
        }
        const int wait_ms = rem > 0.1 ? 100 : (int)(rem * 1000.0) + 1;
        struct pollfd p = {.fd = fd, .events = POLLIN};
        const int pr = poll(&p, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (pr == 0) {
            continue;
        }
        const ssize_t r = read(fd, buf, n);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        return r;
    }
}

static bool read_exact(int fd, uint8_t *buf, size_t n, double deadline, rf_video_cancel_fn cancel,
                       void *cancel_ctx)
{
    size_t got = 0;
    while (got < n) {
        const ssize_t r = read_deadline(fd, buf + got, n - got, deadline, cancel, cancel_ctx);
        if (r > 0) {
            got += (size_t)r;
        } else {
            return false;
        }
    }
    return true;
}

/* Prefixes a local filesystem path with "file:" so ffmpeg/ffprobe never treat a leading '-' as
 * an option or a ':' as a network/filter protocol. */
static char *file_input_arg(const char *path)
{
    static const char prefix[] = "file:";
    const size_t len = strlen(path);
    char *uri = malloc(len + sizeof prefix);
    if (uri != nullptr) {
        memcpy(uri, prefix, sizeof prefix);
        memcpy(uri + sizeof prefix - 1u, path, len + 1u);
    }
    return uri;
}

static bool probe_file(const char *path, rf_video_cancel_fn cancel, void *cancel_ctx,
                       struct rf_video_info *info, char *error, size_t error_size)
{
    if (cancel != nullptr && cancel(cancel_ctx)) {
        return fail(error, error_size, "video decoding cancelled");
    }
    static const char probe_entries[] =
        "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,duration:"
        "stream_side_data=rotation:format=duration";
    char *uri = file_input_arg(path);
    if (uri == nullptr) {
        return fail(error, error_size, "out of memory");
    }
    const char *const argv[] = {
        "ffprobe",
        "-v",
        "quiet",
        "-protocol_whitelist",
        "file",
        "-show_program_version",
        "-show_entries",
        probe_entries,
        "-select_streams",
        "v:0",
        "-of",
        "default=noprint_wrappers=1",
        "-i",
        uri,
        nullptr,
    };
    struct child_pipe cp = {0};
    const bool spawned = spawn_stdout(argv, &cp);
    free(uri);
    if (!spawned) {
        return fail(error, error_size, "failed to launch ffprobe (is ffmpeg installed?)");
    }
    const double deadline = monotonic_now() + (double)PROBE_TIMEOUT_MS * 1e-3;
    char buf[8192];
    size_t used = 0;
    while (used + 1 < sizeof buf) {
        const ssize_t r =
            read_deadline(cp.fd, buf + used, sizeof buf - 1 - used, deadline, cancel, cancel_ctx);
        if (r > 0) {
            used += (size_t)r;
        } else if (r == 0) {
            break;
        } else {
            const int err_no = errno;
            finish_child(&cp, true);
            const char *msg = "failed reading ffprobe output";
            if (err_no == ECANCELED) {
                msg = "video decoding cancelled";
            } else if (err_no == ETIMEDOUT) {
                msg = "ffprobe timed out";
            }
            return fail(error, error_size, msg);
        }
    }
    buf[used] = '\0';
    finish_child(&cp, used + 1 >= sizeof buf);
    if (!rf_video_parse_probe(buf, used, info)) {
        return fail(error, error_size, "unsupported or malformed video stream");
    }
    return true;
}

struct frame_run {
    int32_t first;
    int32_t last;
};

struct select_op {
    size_t lo;
    size_t hi;
    uint8_t kind; /* 0: emit range [lo..hi), 1: emit '+', 2: emit ')' */
};

/* Emits a balanced binary tree of '+' over runs[0..n_runs) iteratively so ffmpeg's expression
 * parser stays at O(log N) recursion depth even for 768 non-contiguous frame indices. */
static void append_select_tree(struct rf_buf *b, const struct frame_run *runs, size_t n_runs)
{
    struct select_op stack[64];
    size_t sp = 0;
    stack[sp++] = (struct select_op){.lo = 0, .hi = n_runs, .kind = 0};
    while (sp > 0) {
        const struct select_op op = stack[--sp];
        if (op.kind == 1u) {
            rf_buf_append_char(b, '+');
        } else if (op.kind == 2u) {
            rf_buf_append_char(b, ')');
        } else if (op.lo + 1u == op.hi) {
            if (runs[op.lo].first == runs[op.lo].last) {
                rf_buf_printf(b, "eq(n,%d)", runs[op.lo].first);
            } else {
                rf_buf_printf(b, "between(n,%d,%d)", runs[op.lo].first, runs[op.lo].last);
            }
        } else if (sp + 4u <= sizeof stack / sizeof stack[0]) {
            const size_t mid = op.lo + (op.hi - op.lo) / 2u;
            rf_buf_append_char(b, '(');
            stack[sp++] = (struct select_op){.kind = 2u};
            stack[sp++] = (struct select_op){.lo = mid, .hi = op.hi, .kind = 0u};
            stack[sp++] = (struct select_op){.kind = 1u};
            stack[sp++] = (struct select_op){.lo = op.lo, .hi = mid, .kind = 0u};
        } else {
            rf_buf_fail(b);
            return;
        }
    }
}

/* Builds ffmpeg's -vf graph: select only the unique planned source frames before any RGB
 * conversion or bicubic scaling, so unselected frames never incur scale/pipe work. */
static bool build_vf_graph(const struct rf_video_plan *plan, const struct rf_video_info *info,
                           uint32_t out_w, uint32_t out_h, struct rf_buf *vf,
                           uint32_t *n_unique_out)
{
    *n_unique_out = 0;
    struct frame_run *runs = malloc(plan->n_frames * sizeof *runs);
    if (runs == nullptr) {
        return false;
    }
    size_t n_runs = 0;
    uint32_t n_unique = 0;
    for (uint32_t i = 0; i < plan->n_frames; i++) {
        const int32_t idx = plan->frame_indices[i];
        if (i > 0 && idx == plan->frame_indices[i - 1]) {
            continue;
        }
        n_unique++;
        if (n_runs > 0 && idx == runs[n_runs - 1].last + 1) {
            runs[n_runs - 1].last = idx;
        } else {
            runs[n_runs++] = (struct frame_run){.first = idx, .last = idx};
        }
    }
    rf_buf_append_str(vf, "select='");
    append_select_tree(vf, runs, n_runs);
    rf_buf_append_char(vf, '\'');
    free(runs);
    if (out_w != info->stored_width || out_h != info->stored_height) {
        rf_buf_printf(vf,
                      ",format=rgb24,scale=%u:%u:flags=bicubic+accurate_rnd+full_chroma_int:"
                      "param0=0:param1=0.5",
                      out_w, out_h);
    }
    *n_unique_out = n_unique;
    return !vf->failed && n_unique > 0;
}

static bool spawn_ffmpeg_rgb(const char *path, const struct rf_video_info *info,
                             const struct rf_video_plan *plan, uint32_t out_w, uint32_t out_h,
                             struct child_pipe *cp)
{
    char *uri = file_input_arg(path);
    if (uri == nullptr) {
        return false;
    }
    struct rf_buf vf = {0};
    uint32_t n_unique = 0;
    if (!build_vf_graph(plan, info, out_w, out_h, &vf, &n_unique)) {
        rf_buf_free(&vf);
        free(uri);
        return false;
    }
    char frames_arg[16];
    (void)snprintf(frames_arg, sizeof frames_arg, "%u", n_unique);
    const char *argv[26];
    size_t ac = 0;
    argv[ac++] = "ffmpeg";
    argv[ac++] = "-nostdin";
    argv[ac++] = "-protocol_whitelist";
    argv[ac++] = "file,pipe";
    argv[ac++] = "-i";
    argv[ac++] = uri;
    argv[ac++] = "-vf";
    argv[ac++] = rf_buf_str(&vf);
    argv[ac++] = info->has_fps_mode ? "-fps_mode" : "-vsync";
    argv[ac++] = "passthrough";
    argv[ac++] = "-frames:v";
    argv[ac++] = frames_arg;
    argv[ac++] = "-f";
    argv[ac++] = "rawvideo";
    argv[ac++] = "-pix_fmt";
    argv[ac++] = "rgb24";
    argv[ac++] = "pipe:1";
    argv[ac++] = "-loglevel";
    argv[ac++] = "error";
    argv[ac] = nullptr;
    const bool ok = spawn_stdout(argv, cp);
    rf_buf_free(&vf);
    free(uri);
    return ok;
}

static bool read_planned_frames(int fd, const struct rf_video_plan *plan, uint32_t out_w,
                                uint32_t out_h, size_t frame_bytes, double deadline,
                                rf_video_cancel_fn cancel, void *cancel_ctx,
                                struct rf_image_rgb *frames)
{
    uint8_t *cur_buf = malloc(frame_bytes);
    if (cur_buf == nullptr) {
        return false;
    }
    bool ok = true;
    for (uint32_t i = 0; i < plan->n_frames && ok; i++) {
        if (i == 0 || plan->frame_indices[i] != plan->frame_indices[i - 1]) {
            ok = read_exact(fd, cur_buf, frame_bytes, deadline, cancel, cancel_ctx);
        }
        if (ok) {
            uint8_t *pix = malloc(frame_bytes);
            if (pix == nullptr) {
                ok = false;
            } else {
                memcpy(pix, cur_buf, frame_bytes);
                frames[i] = (struct rf_image_rgb){.width = out_w, .height = out_h, .pixels = pix};
            }
        }
    }
    free(cur_buf);
    return ok;
}

bool rf_video_decode_file(const char *path, enum rf_video_template tmpl, uint32_t max_frames,
                          rf_video_cancel_fn cancel, void *cancel_ctx, struct rf_video_frames *out,
                          char *error, size_t error_size)
{
    if (out == nullptr) {
        return false;
    }
    *out = (struct rf_video_frames){0};
    if (path == nullptr || path[0] == '\0') {
        return fail(error, error_size, "video path is empty");
    }

    struct rf_video_info info = {0};
    struct rf_video_plan plan = {0};
    if (!probe_file(path, cancel, cancel_ctx, &info, error, error_size) ||
        !rf_video_plan_frames(tmpl, &info, max_frames, &plan, error, error_size)) {
        return false;
    }

    const uint32_t out_w = plan.frame_width > 0 ? plan.frame_width : info.stored_width;
    const uint32_t out_h = plan.frame_height > 0 ? plan.frame_height : info.stored_height;
    const uint64_t frame_bytes64 = (uint64_t)out_w * (uint64_t)out_h * 3u;
    if (out_w == 0 || out_h == 0 || frame_bytes64 == 0 ||
        frame_bytes64 * plan.n_frames > RF_VIDEO_MAX_RGB_BYTES) {
        rf_video_plan_free(&plan);
        return fail(error, error_size, "decoded video frames exceed memory limit");
    }
    const size_t frame_bytes = (size_t)frame_bytes64;

    if (cancel != nullptr && cancel(cancel_ctx)) {
        rf_video_plan_free(&plan);
        return fail(error, error_size, "video decoding cancelled");
    }
    struct child_pipe cp = {0};
    if (!spawn_ffmpeg_rgb(path, &info, &plan, out_w, out_h, &cp)) {
        rf_video_plan_free(&plan);
        return fail(error, error_size, "failed to launch ffmpeg");
    }

    const double deadline = monotonic_now() + (double)DECODE_TIMEOUT_MS * 1e-3;
    struct rf_image_rgb *frames = calloc(plan.n_frames, sizeof *frames);
    double *timestamps = malloc(plan.n_pairs * sizeof *timestamps);
    bool ok = frames != nullptr && timestamps != nullptr;
    if (ok) {
        memcpy(timestamps, plan.pair_timestamps, plan.n_pairs * sizeof *timestamps);
        ok = read_planned_frames(cp.fd, &plan, out_w, out_h, frame_bytes, deadline, cancel,
                                 cancel_ctx, frames);
    }
    const int err_no = ok ? 0 : errno;
    finish_child(&cp, !ok);

    if (!ok) {
        for (uint32_t i = 0; frames != nullptr && i < plan.n_frames; i++) {
            rf_image_rgb_free(&frames[i]);
        }
        free(frames);
        free(timestamps);
        rf_video_plan_free(&plan);
        const char *msg = "failed to decode video frames";
        if (err_no == ECANCELED) {
            msg = "video decoding cancelled";
        } else if (err_no == ETIMEDOUT) {
            msg = "video decoding timed out";
        }
        return fail(error, error_size, msg);
    }

    out->frames = frames;
    out->n_frames = plan.n_frames;
    out->pair_timestamps = timestamps;
    out->n_pairs = plan.n_pairs;
    rf_video_plan_free(&plan);
    return true;
}

static void make_temp_template(char *out, size_t size)
{
    static const char suffix[] = "rifosh-vid-XXXXXX";
    static const char fallback[] = "/tmp/rifosh-vid-XXXXXX";
    const char *dir = getenv("TMPDIR");
    if (dir != nullptr && dir[0] == '/') {
        size_t len = strlen(dir);
        while (len > 1 && dir[len - 1] == '/') {
            len--;
        }
        const size_t sep = len == 1 ? 0u : 1u;
        if (len + sep + sizeof suffix <= size) {
            for (size_t i = 0; i < len; i++) {
                out[i] = dir[i];
            }
            if (sep > 0) {
                out[len] = '/';
            }
            memcpy(out + len + sep, suffix, sizeof suffix);
            return;
        }
    }
    memcpy(out, fallback, sizeof fallback);
}

bool rf_video_decode_memory(const uint8_t *bytes, size_t len, enum rf_video_template tmpl,
                            uint32_t max_frames, rf_video_cancel_fn cancel, void *cancel_ctx,
                            struct rf_video_frames *out, char *error, size_t error_size)
{
    if (out == nullptr) {
        return false;
    }
    *out = (struct rf_video_frames){0};
    if (bytes == nullptr || len == 0) {
        return fail(error, error_size, "video data is empty");
    }
    if (cancel != nullptr && cancel(cancel_ctx)) {
        return fail(error, error_size, "video decoding cancelled");
    }
    char tmp[512];
    make_temp_template(tmp, sizeof tmp);
    const int fd = mkstemp(tmp);
    if (fd < 0) {
        return fail(error, error_size, "cannot create temporary video file");
    }
    size_t written = 0;
    bool wrote = true;
    while (written < len) {
        const ssize_t w = write(fd, bytes + written, len - written);
        if (w > 0) {
            written += (size_t)w;
        } else if (w < 0 && errno != EINTR) {
            wrote = false;
            break;
        }
    }
    if (close(fd) != 0) {
        wrote = false;
    }
    const bool ok = wrote ? rf_video_decode_file(tmp, tmpl, max_frames, cancel, cancel_ctx, out,
                                                 error, error_size)
                          : fail(error, error_size, "cannot write temporary video file");
    (void)unlink(tmp);
    return ok;
}

void rf_video_frames_free(struct rf_video_frames *vf)
{
    if (vf != nullptr) {
        for (uint32_t i = 0; i < vf->n_frames; i++) {
            rf_image_rgb_free(&vf->frames[i]);
        }
        free(vf->frames);
        free(vf->pair_timestamps);
        *vf = (struct rf_video_frames){0};
    }
}

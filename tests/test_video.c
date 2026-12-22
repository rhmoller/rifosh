#include "rf_base64.h"
#include "rf_file.h"
#include "rf_test.h"
#include "rf_video.h"

#include <sched.h>
#include <spawn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

RF_TEST(video_data_uri_parse_rules)
{
    const char *b64 = nullptr;
    size_t b64_len = 0;
    char err[128] = "";

    const char *ok_mp4 = "data:video/mp4;base64,AAAA";
    RF_CHECK(rf_video_data_uri_parse(ok_mp4, strlen(ok_mp4), &b64, &b64_len, err, sizeof err));
    RF_CHECK(b64_len == 4u);
    RF_CHECK(memcmp(b64, "AAAA", 4) == 0);

    const char *ok_webm = "data:VIDEO/webm;codecs=vp9;base64,Zm9v";
    RF_CHECK(rf_video_data_uri_parse(ok_webm, strlen(ok_webm), &b64, &b64_len, err, sizeof err));
    RF_CHECK(b64_len == 4u);

    const char *bad[] = {
        "",
        "https://example.com/a.mp4",
        "http://127.0.0.1/a.mp4",
        "data:image/png;base64,AAAA",
        "data:video/;base64,AAAA",
        "data:video/mp4,AAAA",
        "data:video/mp4;utf8,AAAA",
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        RF_CHECK(!rf_video_data_uri_parse(bad[i], strlen(bad[i]), &b64, &b64_len, err, sizeof err));
    }
}

RF_TEST(video_parse_probe_cases)
{
    struct rf_video_info info = {0};

    /* Standard 1080p MP4 with ffmpeg 7.1 */
    const char *mp4 = "version=7.1.1\n"
                      "width=1920\n"
                      "height=1080\n"
                      "sample_aspect_ratio=1:1\n"
                      "r_frame_rate=30/1\n"
                      "nb_frames=150\n"
                      "duration=5.000000\n";
    RF_REQUIRE(rf_video_parse_probe(mp4, strlen(mp4), &info));
    RF_CHECK(info.width == 1920u);
    RF_CHECK(info.height == 1080u);
    RF_CHECK(info.stored_width == 1920u);
    RF_CHECK(info.stored_height == 1080u);
    RF_CHECK_NEAR(info.fps, 30.0f, 1e-4, 1e-4);
    RF_CHECK(info.n_frames == 150);
    RF_CHECK_NEAR(info.duration, 5.0f, 1e-4, 1e-4);
    RF_CHECK(info.has_fps_mode);

    /* Rotated portrait phone clip + SAR + missing nb_frames + old ffmpeg 4.4 */
    const char *rot = "version=4.4.2\n"
                      "width=640\n"
                      "height=480\n"
                      "sample_aspect_ratio=4:3\n"
                      "r_frame_rate=24000/1001\n"
                      "nb_frames=N/A\n"
                      "duration=N/A\n"
                      "rotation=-90\n"
                      "duration=2.002000\n";
    RF_REQUIRE(rf_video_parse_probe(rot, strlen(rot), &info));
    RF_CHECK(info.stored_width == 480u);
    RF_CHECK(info.stored_height == 640u);
    RF_CHECK(info.width == 480u);
    RF_CHECK(info.height == 853u);
    RF_CHECK(info.n_frames == 48);
    RF_CHECK(!info.has_fps_mode);

    /* Refuses empty or malformed streams */
    RF_CHECK(!rf_video_parse_probe("", 0, &info));
    const char *no_fps = "width=320\nheight=240\nr_frame_rate=0/0\n";
    RF_CHECK(!rf_video_parse_probe(no_fps, strlen(no_fps), &info));

    /* Extreme float values (overflowing float fps/duration or tiny fps) never trigger UB */
    const char *huge_dur = "width=64\nheight=64\nr_frame_rate=1e-30\nduration=1e300\n";
    RF_CHECK(!rf_video_parse_probe(huge_dur, strlen(huge_dur), &info));
    const char *tiny_fps = "width=64\nheight=64\nr_frame_rate=1e-30\nnb_frames=2147483647\n";
    RF_REQUIRE(rf_video_parse_probe(tiny_fps, strlen(tiny_fps), &info));
    struct rf_video_plan tp = {0};
    char terr[64] = "";
    RF_REQUIRE(rf_video_plan_frames(RF_VIDEO_MUSE_GLIMMER, &info, 0, &tp, terr, sizeof terr));
    RF_CHECK(tp.n_frames == RF_VIDEO_MAX_FRAMES_MUSE);
    RF_CHECK(tp.frame_indices[tp.n_frames - 1] == INT32_MAX - 1);
    rf_video_plan_free(&tp);
}

RF_TEST(video_plan_qwen_and_muse_match_llama_cpp)
{
    const struct rf_video_info info = {
        .width = 640,
        .height = 360,
        .stored_width = 640,
        .stored_height = 360,
        .fps = 30.0f,
        .duration = 5.0f,
        .n_frames = 150,
        .has_fps_mode = true,
    };
    char err[128] = "";

    /* Qwen4: 5s * 2fps = 10 frames (5 pairs), smart_resize to multiple of 32, midpoint ts */
    struct rf_video_plan qp = {0};
    RF_REQUIRE(rf_video_plan_frames(RF_VIDEO_QWEN3VL, &info, 0, &qp, err, sizeof err));
    RF_CHECK(qp.n_frames == 10u);
    RF_CHECK(qp.n_pairs == 5u);
    RF_CHECK(qp.frame_width % 32u == 0u);
    RF_CHECK(qp.frame_height % 32u == 0u);
    RF_CHECK(qp.frame_indices[0] == 0);
    RF_CHECK(qp.frame_indices[9] == 149);
    const double want_q_ts0 =
        ((double)qp.frame_indices[0] / 30.0 + (double)qp.frame_indices[1] / 30.0) * 0.5;
    RF_CHECK_NEAR(qp.pair_timestamps[0], want_q_ts0, 1e-6, 1e-6);
    rf_video_plan_free(&qp);

    /* Muse Glimmer 1.5: 5s * 2fps = 10 frames (5 pairs), native size (0), first-frame ts */
    struct rf_video_plan mp = {0};
    RF_REQUIRE(rf_video_plan_frames(RF_VIDEO_MUSE_GLIMMER, &info, 0, &mp, err, sizeof err));
    RF_CHECK(mp.n_frames == 10u);
    RF_CHECK(mp.n_pairs == 5u);
    RF_CHECK(mp.frame_width == 0u);
    RF_CHECK(mp.frame_height == 0u);
    RF_CHECK(mp.frame_indices[0] == 0);
    RF_CHECK(mp.frame_indices[9] == 149);
    RF_CHECK_NEAR(mp.pair_timestamps[0], 0.0, 1e-6, 1e-6);
    RF_CHECK_NEAR(mp.pair_timestamps[1], (double)mp.frame_indices[2] / 30.0, 1e-6, 1e-6);
    rf_video_plan_free(&mp);

    /* Short 1s clip (10 frames @ 10fps): Qwen4 clamps to min 4 frames; Muse rounds to 2 */
    const struct rf_video_info short_info = {
        .width = 16,
        .height = 16,
        .stored_width = 16,
        .stored_height = 16,
        .fps = 10.0f,
        .duration = 1.0f,
        .n_frames = 10,
        .has_fps_mode = true,
    };
    RF_REQUIRE(rf_video_plan_frames(RF_VIDEO_QWEN3VL, &short_info, 0, &qp, err, sizeof err));
    RF_CHECK(qp.n_frames == 4u);
    RF_CHECK(qp.n_pairs == 2u);
    RF_CHECK(qp.frame_width == 32u); /* upscaled below factor=32 */
    RF_CHECK(qp.frame_height == 32u);
    rf_video_plan_free(&qp);

    RF_REQUIRE(rf_video_plan_frames(RF_VIDEO_MUSE_GLIMMER, &short_info, 0, &mp, err, sizeof err));
    RF_CHECK(mp.n_frames == 2u);
    RF_CHECK(mp.n_pairs == 1u);
    rf_video_plan_free(&mp);
}

static bool make_test_mp4(const char *path)
{
    const char *const src_argv[] = {
        "ffmpeg", "-y",      "-f",       "lavfi",   "-i",        "color=c=red:s=64x64:d=2:r=10",
        "-c:v",   "libx264", "-pix_fmt", "yuv420p", "-loglevel", "quiet",
        path,     nullptr,
    };
    char *argv[16];
    for (size_t i = 0; i < sizeof src_argv / sizeof src_argv[0]; i++) {
        memcpy((void *)&argv[i], (const void *)&src_argv[i], sizeof argv[i]);
    }
    pid_t pid = -1;
    if (posix_spawnp(&pid, "ffmpeg", nullptr, nullptr, argv, environ) != 0) {
        return false;
    }
    int st = 0;
    while (waitpid(pid, &st, 0) < 0) {
    }
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static bool write_bytes(const char *path, const uint8_t *buf, size_t sz)
{
    FILE *f = fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    const bool ok = fwrite(buf, 1, sz, f) == sz;
    return fclose(f) == 0 && ok;
}

static bool cancel_after_one(void *ctx)
{
    uint32_t *calls = ctx;
    return (*calls)++ >= 1u;
}

RF_TEST(video_decode_ffmpeg_roundtrip)
{
    char path[] = "/tmp/rifosh-test-vid-XXXXXX.mp4";
    const int fd = mkstemps(path, 4);
    RF_REQUIRE(fd >= 0);
    (void)close(fd);
    if (!make_test_mp4(path)) {
        (void)unlink(path);
        return; /* skip if ffmpeg/libx264 unavailable in sandbox */
    }

    char err[160] = "";
    struct rf_video_frames vf = {0};
    RF_REQUIRE(
        rf_video_decode_file(path, RF_VIDEO_QWEN3VL, 0, nullptr, nullptr, &vf, err, sizeof err));
    RF_CHECK(vf.n_frames == 4u);
    RF_CHECK(vf.n_pairs == 2u);
    RF_CHECK(vf.frames[0].width == 64u);
    RF_CHECK(vf.frames[0].height == 64u);
    RF_CHECK(vf.frames[0].pixels[0] > 180); /* red channel high */
    RF_CHECK(vf.frames[0].pixels[1] < 40);  /* green channel low */
    rf_video_frames_free(&vf);

    /* Read file into memory and decode via rf_video_decode_memory (Muse template) */
    uint8_t *buf = nullptr;
    size_t sz = 0;
    RF_REQUIRE(rf_read_file(path, &buf, &sz) && sz > 0);
    (void)unlink(path);

    RF_REQUIRE(rf_video_decode_memory(buf, sz, RF_VIDEO_MUSE_GLIMMER, 0, nullptr, nullptr, &vf, err,
                                      sizeof err));
    RF_CHECK(vf.n_frames == 4u);
    RF_CHECK(vf.n_pairs == 2u);
    RF_CHECK(vf.frames[0].width == 64u);
    RF_CHECK(vf.frames[0].height == 64u);
    RF_CHECK_NEAR(vf.pair_timestamps[0], 0.0, 1e-6, 1e-6);
    rf_video_frames_free(&vf);

    /* Cancellation callback aborts mid-decode cleanly */
    uint32_t cancel_calls = 0;
    RF_CHECK(!rf_video_decode_memory(buf, sz, RF_VIDEO_MUSE_GLIMMER, 0, cancel_after_one,
                                     &cancel_calls, &vf, err, sizeof err));
    RF_CHECK(strstr(err, "cancelled") != nullptr);
    RF_CHECK(cancel_calls >= 2u);

    /* Corrupt bytes fail cleanly */
    const uint8_t junk[] = "not a video file at all";
    RF_CHECK(!rf_video_decode_memory(junk, sizeof junk, RF_VIDEO_QWEN3VL, 0, nullptr, nullptr, &vf,
                                     err, sizeof err));

    /* Leading '-' and ':' in local filenames are protected by file: prefix and whitelist */
    char dir[] = "/tmp/rifosh-vid-dir-XXXXXX";
    RF_REQUIRE(mkdtemp(dir) != nullptr);
    char weird[256];
    (void)snprintf(weird, sizeof weird, "%s/-weird:clip.mp4", dir);
    RF_REQUIRE(write_bytes(weird, buf, sz));
    RF_REQUIRE(
        rf_video_decode_file(weird, RF_VIDEO_QWEN3VL, 0, nullptr, nullptr, &vf, err, sizeof err));
    RF_CHECK(vf.n_frames == 4u);
    rf_video_frames_free(&vf);
    (void)unlink(weird);

    /* rf_video_decode_memory respects $TMPDIR and cleans up its temp file */
    const char *old_tmp = getenv("TMPDIR");
    char saved_tmp[256] = "";
    if (old_tmp != nullptr) {
        (void)snprintf(saved_tmp, sizeof saved_tmp, "%s", old_tmp);
    }
    RF_REQUIRE(setenv("TMPDIR", dir, 1) == 0);
    RF_REQUIRE(rf_video_decode_memory(buf, sz, RF_VIDEO_MUSE_GLIMMER, 0, nullptr, nullptr, &vf, err,
                                      sizeof err));
    RF_CHECK(vf.n_frames == 4u);
    rf_video_frames_free(&vf);
    if (old_tmp != nullptr) {
        (void)setenv("TMPDIR", saved_tmp, 1);
    } else {
        (void)unsetenv("TMPDIR");
    }
    RF_CHECK(rmdir(dir) == 0); /* empty: temp file was unlinked inside dir */
    free(buf);
}

#ifndef RF_VIDEO_H
#define RF_VIDEO_H

/*
 * Video probing, model-specific frame sampling/sizing plans, and RGB24 frame extraction via
 * ffprobe/ffmpeg subprocesses, matching llama.cpp's mtmd video helpers for Qwen4 (qwen3vl) and
 * Muse Glimmer 1.5.
 */

#include "rf_image.h"

#include <stddef.h>
#include <stdint.h>

enum rf_video_template {
    RF_VIDEO_NONE = 0,
    RF_VIDEO_QWEN3VL,
    RF_VIDEO_MUSE_GLIMMER
};

enum {
    RF_VIDEO_MAX_DIM = 8192,
    RF_VIDEO_MAX_PIXELS = 32u * 1024u * 1024u,
    RF_VIDEO_MAX_FRAMES_QWEN = 768,
    RF_VIDEO_MAX_FRAMES_MUSE = 600,
    RF_VIDEO_MAX_RGB_BYTES = 512u * 1024u * 1024u
};

/* Source stream metadata parsed from ffprobe output. */
struct rf_video_info {
    uint32_t width;         /* display width (SAR and rotation applied) */
    uint32_t height;        /* display height (SAR and rotation applied) */
    uint32_t stored_width;  /* encoded width (rotation applied, before SAR) */
    uint32_t stored_height; /* encoded height (rotation applied, before SAR) */
    float fps;
    float duration; /* seconds, or < 0 if unavailable */
    int32_t n_frames;
    bool has_fps_mode; /* ffmpeg >= 5.1 supports -fps_mode passthrough */
};

/* Deterministic frame selection and per-pair timestamp schedule. */
struct rf_video_plan {
    uint32_t n_frames;
    uint32_t n_pairs;
    uint32_t frame_width;  /* >0: scale in ffmpeg; 0: keep native size (e.g. Muse Lanczos) */
    uint32_t frame_height; /* >0: scale in ffmpeg; 0: keep native size */
    float src_fps;
    int32_t *frame_indices;  /* n_frames monotonically non-decreasing source frame indices */
    double *pair_timestamps; /* n_pairs timestamps in seconds */
};

/* Decoded video frames and per-pair timestamps ready for temporal-2 vision encoding. */
struct rf_video_frames {
    struct rf_image_rgb *frames; /* n_frames RGB images */
    uint32_t n_frames;
    double *pair_timestamps; /* n_pairs = (n_frames + 1) / 2 timestamps in seconds */
    uint32_t n_pairs;
};

/* Parses ffprobe `default=noprint_wrappers=1` key=value output into *out. Pure host parser. */
[[nodiscard]] bool rf_video_parse_probe(const char *text, size_t len, struct rf_video_info *out);

/* Computes frame indices, pair timestamps, and optional ffmpeg target dimensions for `tmpl`.
 * `max_frames` of 0 uses the template's default cap. Caller frees with rf_video_plan_free. */
[[nodiscard]] bool rf_video_plan_frames(enum rf_video_template tmpl,
                                        const struct rf_video_info *info, uint32_t max_frames,
                                        struct rf_video_plan *out, char *error, size_t error_size);

void rf_video_plan_free(struct rf_video_plan *plan);

/* Optional cancellation callback checked while polling ffprobe/ffmpeg: return true to abort. */
typedef bool (*rf_video_cancel_fn)(void *ctx);

/* Decodes a video file on disk via ffprobe + ffmpeg into *out. */
[[nodiscard]] bool rf_video_decode_file(const char *path, enum rf_video_template tmpl,
                                        uint32_t max_frames, rf_video_cancel_fn cancel,
                                        void *cancel_ctx, struct rf_video_frames *out, char *error,
                                        size_t error_size);

/* Decodes an in-memory video container (MP4, WebM, MKV, MOV, etc.) via a temporary file (in
 * $TMPDIR or /tmp, unlinked on return) and ffprobe + ffmpeg into *out. */
[[nodiscard]] bool rf_video_decode_memory(const uint8_t *bytes, size_t len,
                                          enum rf_video_template tmpl, uint32_t max_frames,
                                          rf_video_cancel_fn cancel, void *cancel_ctx,
                                          struct rf_video_frames *out, char *error,
                                          size_t error_size);

void rf_video_frames_free(struct rf_video_frames *vf);

#endif

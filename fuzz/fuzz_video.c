/*
 * Fuzzes rf_video_parse_probe, rf_video_plan_frames, and rf_video_data_uri_parse on arbitrary
 * bytes.
 */

#include "fuzz_target.h"
#include "rf_base64.h"
#include "rf_video.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define FUZZ_ASSERT(condition)                                                                     \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

static void check_plan(enum rf_video_template tmpl, const struct rf_video_info *info,
                       uint32_t max_frames)
{
    struct rf_video_plan plan = {0};
    char err[64] = "";
    FUZZ_ASSERT(rf_video_plan_frames(tmpl, info, max_frames, &plan, err, sizeof err));
    FUZZ_ASSERT(plan.n_frames >= 1u);
    FUZZ_ASSERT(plan.n_pairs == (plan.n_frames + 1u) / 2u);
    FUZZ_ASSERT(plan.frame_indices != nullptr && plan.pair_timestamps != nullptr);
    for (uint32_t i = 0; i < plan.n_frames; i++) {
        FUZZ_ASSERT(plan.frame_indices[i] >= 0 && plan.frame_indices[i] < info->n_frames);
        if (i > 0) {
            FUZZ_ASSERT(plan.frame_indices[i] >= plan.frame_indices[i - 1]);
        }
    }
    for (uint32_t g = 0; g < plan.n_pairs; g++) {
        FUZZ_ASSERT(isfinite(plan.pair_timestamps[g]) && plan.pair_timestamps[g] >= 0.0);
    }
    if (tmpl == RF_VIDEO_QWEN3VL) {
        FUZZ_ASSERT(plan.frame_width >= 32u && plan.frame_width % 32u == 0u);
        FUZZ_ASSERT(plan.frame_height >= 32u && plan.frame_height % 32u == 0u);
    } else {
        FUZZ_ASSERT(plan.frame_width == 0u && plan.frame_height == 0u);
    }
    rf_video_plan_free(&plan);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const char *text = (const char *)data;

    const char *b64 = nullptr;
    size_t b64_len = 0;
    char err[64] = "";
    if (rf_video_data_uri_parse(text, size, &b64, &b64_len, err, sizeof err)) {
        FUZZ_ASSERT(b64 >= text && (size_t)(b64 - text) + b64_len == size);
    }

    struct rf_video_info info = {0};
    if (rf_video_parse_probe(text, size, &info)) {
        FUZZ_ASSERT(info.width > 0u && info.width <= RF_VIDEO_MAX_DIM);
        FUZZ_ASSERT(info.height > 0u && info.height <= RF_VIDEO_MAX_DIM);
        FUZZ_ASSERT((uint64_t)info.width * (uint64_t)info.height <= RF_VIDEO_MAX_PIXELS);
        FUZZ_ASSERT(info.fps > 0.0f && isfinite(info.fps));
        FUZZ_ASSERT(info.n_frames > 0);
        check_plan(RF_VIDEO_QWEN3VL, &info, 0);
        check_plan(RF_VIDEO_MUSE_GLIMMER, &info, 0);
        check_plan(RF_VIDEO_QWEN3VL, &info, 8);
        check_plan(RF_VIDEO_MUSE_GLIMMER, &info, 8);
    }
    return 0;
}

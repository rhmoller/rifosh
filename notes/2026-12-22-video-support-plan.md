# Video Input Support Plan — Qwen4 35B-A3B & Muse Glimmer 1.5 30B (2026-12-22)

Modality audit across all four supported model families and implementation plan for adding native
**video input** support to Qwen4 35B-A3B and Muse Glimmer 1.5 30B, backed by `ffmpeg`/`ffprobe`
subprocesses and verified against `llama.cpp` `mtmd` golden dumps.

## 1. Modality audit across supported model cards

| Family | Model card modalities | `mmproj` weights | Before this work | Action |
|---|---|---|---|---|
| **Inkling 2 Mini** | In: `text`, `image` / Out: `text` | 2D `v.patch_embd.weight` | `text`, `image` | Complete |
| **NemoChonk Nano 95B-A7B** | In: `text`, `image` / Out: `text` | 2D `v.patch_embd.weight` | `text`, `image` | Complete |
| **Qwen4 35B-A3B** | In: `text`, `image`, **`video`** / Out: `text` | Temporal Conv3d (`v.patch_embd.weight` + `.1`, `pt=2`), 3D M-RoPE | `text`, `image` | **Add video** |
| **Muse Glimmer 1.5 30B** | In: `text`, `image`, **`video`** / Out: `text` | Temporal Conv3d (`v.patch_embd.weight` + `.1`, `pt=2`), `video_pool_factor=2` | `text`, `image` | **Add video** |

None of the four official checkpoints ship native audio encoders or non-text outputs. Also fix
the stale `WebP` claim in `README.md` (`rf_image.c` intentionally refuses WebP to keep
in-memory Wuffs decoding pure and fuzzable).

## 2. Reference video pipelines (from `llama.cpp` `tools/mtmd/`)

### 2.1 Qwen4 35B-A3B (`RF_VIDEO_QWEN3VL` / `MTMD_VIDEO_TEMPLATE_QWEN3VL`)

- **Frame sampling**: target `2.0 fps`; `n = clamp((int)(src_n_frames / src_fps * 2.0), 4, 768)`,
  clamped to `src_n_frames`. Indices `i = 0..n-1`: `nearbyint(i * (src_n_frames - 1) / (n - 1))`.
- **Frame sizing**: `smart_resize(w, h, factor=32, min_pixels=4096, max_pixels=25165824, n_frames=n,
  temporal_patch_size=2)`. Decoded via `ffmpeg` with
  `format=rgb24,scale=W:H:flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1=0.5` and
  `-fps_mode passthrough`.
- **Prompt expansion**: group into consecutive pairs `(f_{2g}, f_{2g+1})` (odd last frame
  repeated). Before each pair `g`, emit midpoint timestamp
  `"<%.1f seconds>"` where `ts = (idx[first]/fps + idx[last]/fps) / 2.0`, followed by
  `<|vision_start|>[pair embeddings]<|vision_end|>`.
- **Encoder (`rf_qwen4_vision_encode_pair`)**: keep `patch0_bf16` and `patch1_bf16` separately
  on device alongside summed `patch_bf16`; compute `im2col_2x2(f0) @ patch0 + im2col_2x2(f1) @
  patch1 + patch_bias + pos_embd`, then run the identical 27-layer ViT + `post_ln` + MLP
  projector. Each pair yields a `(grid_w, grid_h)` chunk passed to `rf_qwen4_forward_embd`.

### 2.2 Muse Glimmer 1.5 30B (`RF_VIDEO_MUSE_GLIMMER` / `MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER`)

- **Frame sampling**: target `2.0 fps`; `max_frames = 600` (1.5) / `96` (1.0).
  `n = min((int)(src_n_frames * 2.0 / src_fps), min(max_frames, src_n_frames))`,
  rounded down to an even count `>= 2`, clamped to `src_n_frames`. Indices use float32
  endpoint-symmetric `linspace` truncation (`i < n/2 ? (int)(i*step) : (int)fmaf(-step, n-1-i,
  last)`).
- **Frame sizing**: `ffmpeg` emits native-resolution RGB24 (`-fps_mode passthrough`), then each
  frame runs Pillow fixed-point Lanczos-3 (`RF_IMAGE_PREP_MUSE`) with
  `patch_hw = 14 * 2 * video_pool_factor = 56` and `max_tokens = 256` (1.5) or `28` / `144` (1.0).
- **Prompt expansion**: wrap the entire video in `<|vid_start|>...<|vid_end|>` (no per-pair
  `<|image_start|>`/`<|image_end|>`). Pair `g = 0` is preceded by `"Time: %.1fs"` and `g > 0` by
  `"<|vid_frame_separator|>Time: %.1fs"` using the first frame's timestamp `idx[2g] / src_fps`.
- **Encoder (`rf_muse_vision_encode_pair`)**: keep `patch0_bf16` and `patch1_bf16` separately;
  compute `im2col(f0) @ patch0 + im2col(f1) @ patch1 + pos_embd`, run the 50-layer ViT-G/14 +
  `post_ln` + `inv_perm`, then for 1.5 (`video_pool_factor == 2`) apply a zero-scratch `2×2`
  spatial average pool (`rf_muse_pool_2x2` in `src/kernels/muse_ops.hip`) on the raster patch
  grid before `rf_vision_merge_2x2_f16` and the 3-layer MLP projector.

## 3. Architecture & module boundaries (`tools/layers.py`)

1. **`core` (`src/rf_video.{h,c}`, `src/rf_base64.{h,c}`, `src/rf_image.{h,c}`)**:
   - `rf_video_parse_probe` & `rf_video_plan_frames`: pure C, no subprocesses, unit-tested.
   - `rf_video_decode_memory` / `rf_video_decode_file`: writes memory inputs to an unlinked temp
     file in `/tmp`, spawns `ffprobe`/`ffmpeg` via `posix_spawn` with argv arrays (never a shell),
     reads raw RGB24 frames over stdout pipe, enforces dimension/pixel/frame/RAM limits.
   - `rf_video_data_uri_parse` in `rf_base64.{h,c}`: accepts `data:video/*;base64,...`, refuses
     remote URLs and non-video MIME types.
   - `rf_image_prep_params.pool_factor` and `RF_IMAGE_PREP_QWEN_VIDEO` in `rf_image.{h,c}`.
2. **`kernels_muse` / `qwen4` / `muse`**:
   - `rf_muse_pool_2x2` in `src/kernels/muse_ops.hip` + `src/rf_muse_ops.h` (zero scratch,
     existing kernel hashes untouched).
   - `rf_qwen4_vision_encode_pair` and `rf_muse_vision_encode_pair`.
3. **`chat` (`src/rf_chat.{h,c}`, `src/rf_chat_qwen4.c`, `src/rf_chat_muse.c`)**:
   - `struct rf_chat_image.is_video` and `struct rf_chat_prompt.allow_videos`.
   - Accept OpenAI/vLLM `{"type":"video_url","video_url":{"url":...}}` and llama.cpp
     `{"type":"input_video","input_video":{"url":... | "data":...}}` with base64 `data:video/*`
     URIs.
4. **`engine` / `server` / `app`**:
   - `enum rf_video_template video_template` and `encode_video_pair` on `rf_engine_model`;
     `rf_engine_probe_caps` probes both `reasoning` and `video_template`.
   - `GET /v1/models` announces `input_modalities: ["text", "image", "video"]` and
     `meta.video: true` when `mmproj` is configured on a video-capable family.
   - `rf_server.c` uses dynamically sized span arrays (up to 512 spans) and expands each decoded
     video into timestamped pair spans feeding the existing `embd_cache`, deferred encoding,
     KV-prefix matching, cancellation, and chunked prefill path.
   - `rifosh generate` gains `--video FILE` alongside `--image FILE`.

## 4. Verification criteria

- Unit tests: `test_video` (probe parsing, Qwen4 & Muse Glimmer 1.5 frame planning & timestamps,
  `smart_resize`, synthetic MP4 decode via `ffmpeg`), `test_base64` (`rf_video_data_uri_parse`),
  `test_muse_ops` (`rf_muse_pool_2x2` vs CPU reference), `test_chat`.
- Toy server suite (`test_server_toy.py`): `/v1/models` `"video"` modality announcement,
  `video_url` & `input_video` end-to-end, KV prefix reuse across video turns, invalid/remote
  video 400s, `--no-mmproj` refusal.
- Live model verification against `llama.cpp` (`llama-mtmd-cli` / golden comparison) on a real
  short MP4 clip for both Qwen4 35B-A3B and Muse Glimmer 1.5 30B.
- `tools/check.sh` passes cleanly with zero scratch on all kernels and unchanged existing kernel
  hashes (`tools/kernel_code.sh`).

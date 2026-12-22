# Quick wins: `draft = lookup` config fix, video hardening + fuzzer, and doc sync

Date: 2026-12-22.

## What changed

1. **`draft = lookup` in `models.conf` and multi-model `serve`**:
   - `src/main.c` (`apply_named`, `list_models`, `serve_words`): stop rewriting `draft = lookup`
     through `config_relative()` (which turned it into `~/.config/rifosh/lookup`), stop marking it
     `(missing)` in `rifosh models`, and allow `--draft lookup` alongside multiple models.
   - `src/rf_server.c` (`missing_model_file`): skip `can_read("lookup")` on secondary models at
     startup.
   - `tests/toy/toy_family.c` & `tests/test_server_toy.py`: support `draft = lookup` on the toy
     family and test `models.conf`, `rifosh models`, secondary-model startup, and multi-model
     `--draft lookup`.

2. **Video decoder hardening & fuzzing (`src/rf_video.c`, `fuzz/fuzz_video.c`)**:
   - Guarded `rf_video_parse_probe` and `rf_video_plan_frames` against float-to-int overflow and
     infinite `float` `fps`/`duration` values on adversarial inputs.
   - Added `file:` input prefixing and `-protocol_whitelist file` / `file,pipe` to `ffprobe` and
     `ffmpeg` invocations so filenames starting with `-` or containing `:` cannot be parsed as
     options or non-file protocols.
   - Added monotonic `poll()` read deadlines (10 s `ffprobe`, 60 s `ffmpeg`) with `SIGTERM` →
     200 ms wait → `SIGKILL` teardown in `finish_child`.
   - Made `rf_video_decode_memory` honor `$TMPDIR` (falling back to `/tmp`).
   - Added libFuzzer target `fuzz/fuzz_video.c` (fuzzing `rf_video_parse_probe`,
     `rf_video_plan_frames`, and `rf_video_data_uri_parse`) with seed corpus in
     `fuzz/corpus/video/`, and extended `tests/test_video.c`.

3. **Documentation & CLI help sync**:
   - Updated `README.md`, `docs/architecture.md`, `src/rf_chat.h`, `src/main.c` (`usage_models`),
     `CMakeLists.txt`, `notes/progress.md`, and `notes/backlog.md` to reflect all four model
     families (adding Muse Glimmer 1.5), native video, NemoChonk DSA, `n_draft_max = 15`,
     `32 MiB` default `--max-body`, and the updated commit gate order.

## Verification

- `tools/check.sh commit` (all builds, static analyzers, sanitizers, fuzz corpora, and changed
  tests).
- No `.hip` files were modified.

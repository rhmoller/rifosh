# State Review: Code Quality, Architecture, Features, and Documentation

Date: 2026-12-22. Snapshot: `main` at `89d06f8`.

A snapshot assessment of `rifosh` across four perspectives—code quality, architecture and
modularity, feature richness, and documentation—following the Dec 20–22 feature burst (vision,
video, constrained decoding, shared-prefix slots, NemoChonk DSA, and Muse Glimmer 1.5).

## Repository snapshot

Measured on tracked files at `89d06f8`:

- **Codebase size**: 170 source files in `src/` across 18 enforced modules (`tools/layers.py`),
  ~77.5 KLOC original C (132.2 KLOC total `.c` including 54.7 KLOC vendored `third_party/wuffs`),
  15.8 KLOC HIP (`.hip`), 12.0 KLOC headers (`.h`), 6.4 KLOC Python tooling/tests, and 15.1 KLOC
  Markdown across 83 docs/notes.
- **Verification surface**: 101 CTest targets (102 after adding `fuzz_corpus.video`), 12
  libFuzzer targets (13 with `fuzz_video`), 11 benchmark binaries, 463 checked `src/` exports
  (`tools/exports.py`), and 153 checked GPU kernel launchers (`tools/launchers.py`, 0 untested).
- **C function sizes (`src/*.c`)**: 1,226 functions total — 899 (73%) are ≤25 lines, 1,168 (95%)
  are ≤50 lines, enforced by `clang-tidy` `readability-function-cognitive-complexity`.
- **Suppressions / debt markers (`src/`)**: 0 `TODO`/`FIXME`/`XXX`/`HACK`, 0 `goto`, 13 `NOLINT`
  annotations, 1 `#pragma diagnostic ignored`.

---

## 1. Code quality

### Strengths

- **Strict multi-compiler & analyzer gate**: `cmake/Warnings.cmake` and `.clang-tidy` treat
  almost all warnings and Clang Static Analyzer checks as errors, paired with GCC `-fanalyzer`,
  `cppcheck`, ASan/UBSan/LSan, MSan, TSan, and libFuzzer corpus replay across every preset.
- **Automated ratchets**: `tools/layers.py` (0 violations, 0 exceptions, 0 cycles),
  `tools/exports.py`, `tools/launchers.py`, `tools/no_scratch.sh` (0-byte scratch in every HIP
  preset), and `tools/kernel_code.sh` (machine-code invariance across refactors).
- **Numerical exactness**: every model forward pass and vision encoder is verified tensor-by-tensor
  against `llama.cpp` CPU golden dumps; every GPU kernel has a CPU-reference unit test on awkward
  sizes/grids.

### Findings & concrete bugs

1. **`draft = lookup` broken in `models.conf` and multi-model `serve`** *(fixed in
   [2026-12-22-quick-wins.md](2026-12-22-quick-wins.md))*:
   - `src/main.c` (`apply_named`, `list_models`) treated `draft` unconditionally as a file path,
     rewriting `draft = lookup` to `~/.config/rifosh/lookup` via `config_relative()` and marking
     it `(missing)` in `rifosh models`. `serve_words()` also rejected `--draft lookup` alongside
     multiple models.
   - `src/rf_server.c` (`missing_model_file`) called `can_read("lookup")` on secondary models at
     startup, failing multi-model serving with `cannot read lookup`.
2. **Video decoding boundary hardening (`src/rf_video.c`)** *(fixed in
   [2026-12-22-quick-wins.md](2026-12-22-quick-wins.md))*:
   - No fuzz target existed for `rf_video_parse_probe` / `rf_video_plan_frames`. Auditing for
     fuzzing uncovered three real float/UBSan edge cases: infinite `float` `fps`/`duration` casts
     from extreme strings, `lrint(duration * fps)` `long` overflow, and float-to-`int32_t`
     overflow in `plan_frame_count` / `fill_plan_schedule` on tiny `fps` or `nb_frames = INT32_MAX`.
   - `ffprobe`/`ffmpeg` ran synchronously with no read timeout, no `file:` input prefix or
     `-protocol_whitelist`, and hardcoded `/tmp/rifosh-vid-XXXXXX` instead of honoring `$TMPDIR`.
   - Still open: `-fps_mode passthrough` linearly decodes every source frame over a pipe before
     selecting planned indices (heavy CPU/pipe I/O on long high-fps clips), and video decoding is
     not cancelled mid-stream on client disconnect.
3. **Zero VGPR headroom on two kernels (`build/release/kernel-registers.txt`)**:
   - 15 kernels sit at ≥230 of 256 VGPRs, including two right at **256/256**
     (`nemochonk_attention.hip`: `attention_prefill_kernel`, `attention_sparse_prefill_kernel`)
     and two at **252/256** (`index_score_prefill_kernel`, `vision_attention_kernel<80>`). Any
     minor edit or compiler update risks spilling to scratch.
4. **Process-global mutable state in server / buffer OOM accounting**:
   - `src/rf_server.c` keeps file-scope globals (`g_stopping`, `g_quiet`, `g_cors`), and
     `cut_short()` tracks OOM via the process-global `rf_buf_failures()` counter (an allocation
     failure in a `GET` answered between tokens can abort the active `POST`).
5. **Untriaged mutation baseline (`tests/surviving_mutants.txt`)**:
   - 613 lines (~550 untriaged from Dec 7–11, with stale lines in `rf_server.c`). Newer complex
     modules (`rf_chat_constraint.c`, `rf_video.c`, `rf_image.c`, `rf_lookup.c`, `rf_chat_muse.c`)
     are not yet covered by the mutation baseline.

---

## 2. Architecture and modularity

### Strengths

- **Enforced module boundaries (`tools/layers.py`)**: 18 modules with strict unidirectional
  dependencies, 0 violations, 0 `EXCEPTIONS`, and 0 include cycles. Model families are completely
  isolated from each other and from shared layers (`server`, `engine`, `chat`, `core`).
- **Clean polymorphic engine contract (`src/rf_engine_model.h`)**: the server and CLI interact
  with models solely through the `rf_engine_model` vtable; `tests/toy/` implements the same
  contract on CPU so the full HTTP server, prefix caching, vision/video plumbing, and constrained
  decoding run under ASan/MSan/TSan/libFuzzer without a GPU.
- **Effective shared GPU kernel layer**: `src/kernels/prim/`, `gemm.hip`, `gemm_dense.hip`,
  `dflash.hip`, `vision_ops.hip`, and `vision_attention.hip` enabled Muse Glimmer 1.5 to reuse
  significant infrastructure without disturbing existing kernel machine code.

### Structural pressure points

1. **Two emerging monoliths in `src/`**:
   - `src/rf_server.c` (**4,094 lines**): owns socket/poll transport, multi-model lifecycle & LRU
     eviction, slot/base-slot prefix caching + BPE prefix adoption, image/video decoding &
     embedding caches, `/v1/chat/completions` (1,372 lines alone), `/v1/completions`, `/v1/models`,
     SSE streaming, and constraint orchestration. Natural split inside the `server` module:
     transport/loop, cache/prefix matching, media cache, and endpoints.
   - `src/rf_chat_constraint.c` (**2,686 lines**): packs five distinct subsystems into one file:
     vocabulary index (102 lines), JSON-Schema IR compiler (510), JSON byte NFA (633), XML/ATEM
     parameter NFA (324), and 4-format chat wrappers + logit masking (1,077).
2. **Polymorphic `engine` vs. flat/enum-switched `chat`**:
   - Unlike `rf_engine_model.h`, `src/rf_chat.h` concatenates all four models' special tokens into
     one flat `struct rf_chat_specials` and all four parsers' scratch fields into one flat
     `struct rf_chat_stream`. Each new family accretes fields and `enum rf_chat_format` branches
     across `rf_chat.c` and `rf_chat_constraint.c`.
3. **Compile-time hardcoded model shapes**:
   - All four families (`rf_inkling_model.h`, `rf_qwen4.h`, `rf_nemochonk.h`, `rf_muse.h`) hardcode
     layer counts, hidden sizes, head counts, vocab sizes, and expert counts as `enum` constants.
     Supporting sibling checkpoint sizes of an existing architecture requires moving to runtime
     `rf_hparams`.
4. **Cross-family adapter & vision boilerplate**:
   - `rf_engine_{inkling,qwen4,nemochonk,muse}.c` (271–307 lines each) repeat nearly identical
     `lookup_only`, `prefill_chunks`, `encode_image`, and `encode_video_pair` scaffolding.
   - `rf_*_vision.c` (604–876 lines each) duplicate scratch carving, stepped progress/cancel
     plumbing, and ViT layer-loop structure.
5. **Single-threaded, one-POST-at-a-time serving model**:
   - `load_model()` (2–9 s) stalls `GET /health` and `/v1/models`; slow-reading clients can hold up
     the server up to `TIMEOUT_SECONDS` (120 s) once kernel socket buffers fill; concurrent agent
     POSTs serialize completely.

---

## 3. Feature richness

### Strengths

- **Four diverse model families on stock GGUFs**: Inkling 2 Mini (looped MoE + SWA + depth mix +
  optional two-tier KV), Qwen4 35B-A3B (Gated DeltaNet + hyper-connections + QSA + PLE), NemoChonk
  Nano 95B-A7B (Gated DeltaProduct + latent MXFP4 MoE + DSA), and Muse Glimmer 1.5 30B (dense
  NVFP4 16:1 GQA SWA/Global).
- **Multimodal vision & video**: still images across all 4 families (Wuffs PNG/JPEG/GIF/BMP,
  SHA-256 embedding cache, lazy encode, native BF16 WMMA overflow guards) + temporal-Conv3d video
  on Qwen4 and Muse Glimmer 1.5 (`video_url`/`input_video` data URIs + CLI `--video`) with
  multi-turn KV prefix reuse.
- **Speculative decoding suite**: neural drafters (DSpark, MTP with dynamic context-vocab
  extension, DFlash-2 with pruned 40K head and deferred injection), zero-VRAM suffix-lookup
  (`--draft lookup` and automatic hybrid ahead of neural drafters), and sampled adaptive drafting
  with zero-acceptance backoff.
- **Coding-agent serving**: 128K default context with grow-on-demand KV, multi-slot prefix cache +
  pinned shared-base sequence + 3-turn rolling checkpoints + BPE prefix adoption, chunked
  cancellable prefill with SSE `: prefill`/`: encode` comments, incremental streaming
  `delta.tool_calls`, `tool_choice` and `response_format` (`json_object`/`json_schema`)
  constrained decoding (including speculative mode), OpenRouter-style `/v1/models` reasoning
  metadata, multi-model hot switching with LRU eviction, and Origin/CORS browser protection.

### Notable gaps

- **Concurrency & persistence**: no continuous batching across concurrent POSTs (parallel
  subagents serialize); no NVMe/disk KV+state cache for evicted slots or server restarts; no
  KV-cache quantization on Qwen4/NemoChonk/Muse (and Inkling two-tier KV remains opt-in).
- **API surface**: no Anthropic `/v1/messages` or OpenAI `/v1/responses` endpoint; no `logprobs` /
  `top_logprobs`, `n > 1`, `logit_bias`, `/v1/embeddings`, or `/slots`/`/tokenize` endpoints; no
  Bearer-token / API-key auth for non-loopback `--host`; no WebP decoding; OpenRouter `reasoning`
  metadata is emitted in `/v1/models`, but requests only accept `reasoning_effort` /
  `chat_template_kwargs` (not nested `reasoning: {effort: ...}`).
- **CLI `generate` ergonomics**: greedy-only (no sampling flags like `--temp`/`--top-p`/`--seed`),
  no chat-template rendering flag, cannot mix `--image` and `--video`, and no automatic BOS
  (`add_bos_token`) handling.

---

## 4. Documentation

### Strengths

- `docs/architecture.md` and `docs/hip.md` are clear, well-illustrated (Mermaid + SVGs), and
  grounded in measured data linked back to experiments.
- `notes/` (`LEARNINGS.md`, `progress.md`, `backlog.md`, and 70+ dated entries including dead ends
  and measurement commands) provides an unusually complete engineering record.
- `CLAUDE.md` is concise and avoids duplicating checks enforced by tools.

### Drift found *(resolved in [2026-12-22-quick-wins.md](2026-12-22-quick-wins.md))*

- `README.md` omitted Muse Glimmer 1.5 across the Models table, `models.conf` example, `--mmproj`,
  `Layout`, `Test tiers`, `The gate`, `Benchmarks`, and `Writing tests`; listed `--max-body`
  default as `64 MiB` (actual `32 MiB`), `--draft-n` as "up to 7" (now 15), and WebP in Wuffs;
  omitted `--video` from `generate`; and lagged commit `e978c29`'s gate ordering.
- `docs/architecture.md` was frozen around Dec 18–20 ("the three models", claimed NemoChonk MQA
  was dense in rifosh, omitted Muse Glimmer 1.5, vision/video, constrained decoding, and
  suffix-lookup drafting).
- `src/rf_chat.h` header comment still listed three formats and claimed vision and `json_schema`
  were refused; `src/main.c` `usage_models` still said `--draft-n` up to 7 and omitted Muse
  DFlash-2 and `lookup`; `CMakeLists.txt` still described rifosh as MoE-only.
- `notes/progress.md` Goal still named only Inkling 2 Mini; `notes/backlog.md` still had a stale
  open item for prefill client-disconnect checking.

---

## Prioritized next steps

1. **Quick wins** *(done — [2026-12-22-quick-wins.md](2026-12-22-quick-wins.md))*: fix
   `draft = lookup` in `models.conf` / multi-model `serve`, harden `rf_video.c` + add
   `fuzz_video`, and sync all user-facing and in-code documentation.
2. **Modularity maintenance before adding a 5th model family**: split `src/rf_server.c` and
   `src/rf_chat_constraint.c` along their internal section boundaries, and reclaim VGPR headroom
   on `nemochonk_attention.hip`'s 256-VGPR prefill kernels.
3. **High-leverage serving features**: NVMe KV/state cache offloading for evicted slots,
   non-blocking model loads / concurrent serving, and Anthropic `/v1/messages` or OpenRouter
   nested `reasoning` request support as client needs dictate.

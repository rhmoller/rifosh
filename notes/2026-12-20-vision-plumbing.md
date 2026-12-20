# Vision Phase 0 and Phase 1: golden references and plumbing (2026-12-20)

Implements Phases 0 and 1 of the [vision plan](2026-12-20-vision-plan.md), starting with
NemoChonk Nano for the golden references and testing the full plumbing end-to-end on the toy
model.

## Phase 0: multimodal golden dumps

- `tools/golden/rf_golden_dump.cpp` now links `libmtmd` and accepts `--mmproj`, `--image`,
  `--image-max-tokens` (required with `--mmproj`), and `--vit-filter`.
- In multimodal mode (CPU backend, `--ngl 0`):
  - Writes decoded RGB bytes to `rgb.bin` and image metadata (`image_nx`, `image_ny`,
    `image_id`, `chunk_text`, `chunk_image`) to `meta.tsv`.
  - Step 0 runs `mtmd_encode_chunk`: `vit_eval_callback` captures `inp_raw` (as a source of
    the first node reading it, since ggml never invokes `cb_eval` on graph inputs) plus every
    named ViT intermediate matching `--vit-filter` (`pre_ln`, `layer_out-0..N`, etc.), then
    writes `projected_embd`.
  - Step 1 runs multimodal prefill over the text chunks and already-encoded image embeddings
    (recording LLM intermediates, logits, top-k, and greedy next token), followed by
    `DECODE_STEPS` greedy decode steps.
- Generated two NemoChonk Nano CPU golden dumps (llama.cpp `v1.2.0-76-g80ca635e13fe`,
  `--image-max-tokens 64`, 2026-12-20):
  - `~/models/nemochonk/golden/cpu-vision-exact` on `test-112x84.jpg` (112×84, exact multiple
    of 28, no resize: 48 patches, 14 image tokens, 48.7 MiB).
  - `~/models/nemochonk/golden/cpu-vision-resize` on `test-640x488.jpg` (640×488, resized and
    capped to 252×168: 216 patches, 59 image tokens, 153.6 MiB).

## Phase 1: Wuffs, core modules, engine contract, server and toy tests

- **Vendored Wuffs** (`third_party/wuffs/`): pinned to llama.cpp's `vendor/wuffs` modules
  (JPEG, PNG, GIF, BMP, TGA, PNM; WebP excluded) behind `wuffs-image.c` (drops alpha without
  premultiplication). Built as `rf_wuffs` with hidden visibility, `-w`, no clang-tidy, no
  `-fanalyzer`, excluded from `cppcheck` (`-i third_party`) and coverage, and
  `-fno-sanitize=function -fno-sanitize=implicit-conversion` under clang UBSan (Wuffs
  dispatches decoders via `void *` function pointers and truncates to `uint16_t` in
  `wuffs_jpeg__decoder__decode_mcu`).
- **Core modules**:
  - `rf_base64`: RFC 4648 base64 decoder (checks decoded cap before allocating) and `data:`
    URI parser (refuses remote `http(s)://`, non-image types, WebP and SVG).
  - `rf_sha256`: FIPS 180-4 SHA-256 (verified against NIST vectors and padding boundaries).
  - `rf_image`: header dimension check (`RF_IMAGE_MAX_DIM = 16384`,
    `RF_IMAGE_MAX_PIXELS = 64 MP`) before Wuffs decode, plus `rf_image_prep` implementing all
    three models' resizes and normalizations (`PIXTRAL` OpenCV float bicubic, `INKLING`
    -1-padded + Pillow bicubic above cap, `QWEN` smart resize + Pillow bicubic).
  - **FMA rounding detail on `resize_bicubic_opencv`**: under `-ffp-contract=on`, contracting
    the 16-tap sum and cubic weights into FMAs shifted 79 of 127,008 resized floats by up to
    `1.67e-6` against llama.cpp's CPU dump. Splitting the cubic polynomial and tap products
    into separate statements matched both `cpu-vision-exact` (28,224 floats) and
    `cpu-vision-resize` (127,008 floats) within `abs_tol = 1e-6`, `rel_tol = 0.0`, and
    matched `rgb.bin` bit-for-bit.
- **Config, CLI and chat**:
  - `models.conf` and `serve` accept `mmproj` (`--mmproj` / `--no-mmproj`),
    `image-max-tokens` (`--image-max-tokens`), and `max-body` (`--max-body`, default 32 MiB).
  - `generate` accepts `--mmproj`, repeatable `--image FILE`, and `--image-max-tokens`.
  - `rf_chat_prompt` records `image_url` slots (`allow_images = true` when a vision projector
    is loaded; refused when false) across NemoChonk (`[IMG_END]`, user/tool only), Inkling
    (`<|content_image|>...<|end_message|>`, user/tool only), and Qwen4
    (`<|vision_start|>...<|vision_end|>`).
- **Engine and server**:
  - `rf_engine` gains stepped `rf_engine_encode_image` (with progress/cancel callback) and
    `rf_engine_prefill_chunks` (mixed text token and image embedding chunks with grid/n_pos).
    Real model families without encoders yet cleanly refuse `--mmproj`.
  - `rf_server` validates and Wuffs-decodes all images before `stream_start` (returning 400
    for bad/remote/WebP/oversized images or missing mmproj), encodes cache misses in steps
    while answering `GET`s, checking client disconnect and emitting `: encode i/n` on streams,
    caches projected embeddings by SHA-256 (8-slot LRU), places negative ids on image
    positions with a SHA-256 side table so prefix matching hits on identical images and never
    false-matches two different images of the same size, and prefills image spans without
    splitting them across `PREFILL_STEP`.
- **Tests and fuzzers**:
  - Unit and `RF_PROPERTY` tests: `test_base64`, `test_sha256`, `test_image` (including
    NemoChonk golden checks), `test_chat` (`vision_image_url_rendering`), and
    `test_server_toy.vision` (all server, cache, stepped-encode, cancel, `--max-body`,
    `generate --image` and `models.conf` paths on `toy_family`).
  - Fuzz targets and seed corpora: `fuzz_base64` and `fuzz_image`.

## Verification

- `tools/check.sh commit` passed on 2026-12-20 across all presets (release, asan, msan, tsan,
  gcc `-fanalyzer`, clang-tidy, fuzz corpus replay; 132 files / 15 modules / 0 layer
  violations; 347 exports; 117 launchers).

## Next

- Phase 2: shared GPU vision encoder kernels (non-causal WMMA flash attention for head dims
  128 and 64, biased / f16-out BF16 GEMM, padded im2col patch embedding, 2D RoPE, tanh-GELU,
  LayerNorm, erf-GELU, layer scale) and encoder benchmarks.

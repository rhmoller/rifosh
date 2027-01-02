# rifosh

**Run Inference Fast On Strix Halo.** A fast local LLM and vision-language inference engine for
AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified memory), designed
for interactive coding agents.

- **Fast local inference on GGUF & EXL3 checkpoints** — runs stock single-file and multi-shard
  (`-00001-of-0000N.gguf`) GGUFs and ExLlamaV3 (EXL3) safetensors directly in C23 + HIP with
  model-tuned zero-scratch kernels, zero Python dependencies, and no external conversion steps.
- **OpenAI & Anthropic-compatible server** — `/v1/chat/completions`, `/v1/completions`,
  `/v1/messages`, `/v1/models`, and `/v1/metrics` with 128K default context, multi-model hot
  switching, multi-slot continuous batching & prefix caching, and optional NVMe KV/state
  persistence.
- **Speculative & suffix-lookup drafting** — neural drafters (DSpark, MTP, DFlash2) with
  lossless rejection sampling plus a zero-VRAM 65K-window suffix-lookup drafter
  (`--draft lookup`, also running automatically in hybrid mode ahead of neural drafters) for
  fast code edits and sampled generation.
- **Coding-agent & multimodal features** — incremental streaming `tool_calls`, constrained
  decoding for `tool_choice` (`"required"`, named function) and `response_format`
  (`json_object`, `json_schema`), `reasoning_effort`, multimodal image inputs (JPEG, PNG, GIF,
  BMP, WebP via `image_url` data URIs), and native video inputs (`video_url` / `input_video` on
  Qwen4 and Muse Glimmer).

## Supported Models & Expected Performance

Measured on Strix Halo (`gfx1151`, ~240 GB/s unified memory bus, `release` build). rifosh
selects the model family and format automatically from GGUF `general.architecture` or EXL3
safetensors `config.json`.

- **Prefill (avg / peak)**: typical multi-turn/long-context chunk speed vs peak prefill speed
  (512–16K tokens depending on family).
- **Decode — Agentic Coding Avg**: realistic interactive coding-agent turns at model-default
  sampling (`temp=1.0`) split across reasoning (`effort=high`) and code/tool-call generation
  (`effort=low`), with hybrid suffix-lookup enabled when drafting.
- **Decode — Peak**: best-case throughput on verbatim code edits (`lookup` / hybrid) or
  high-acceptance speculative bursts (`bench_engine`).

| Model | Format / Quant (GPU VRAM) | Setting / Use Case | Prefill (avg / peak) | Decode — Agentic Coding Avg | Decode — Peak |
|---|---|---|---:|---:|---:|
| **Qwen4 35B-A3B** | **GGUF `Q4_K_M`** (`21.5 GB` + `14.5 GB` mmap PLE) | Plain (no drafter, WY-WMMA DeltaNet + RaBitQ head) | 2063 / **2108** tok/s | 57–67 tok/s | **67.2** tok/s |
| | | **MTP** (`mtp-Qwen4-35B-A3B-BF16.gguf` quantized on load, *rec. coding agent*) | 2063 / **2108** tok/s | **77.8+** tok/s avg (62–74 think · 89–95 code/tools) | **185.0** tok/s |
| | **EXL3 `3.17bpw`** (`14.5 GB` + `20.8 GB` mmap PLE) | Plain (no drafter, `-7 GB` VRAM) | 1557 / **1697** tok/s | 50.5–55.6 tok/s | **55.6** tok/s |
| | | **MTP** (`mtp-Qwen4-35B-A3B-BF16.gguf` quantized on load, *low-VRAM agent*) | 1557 / **1672** tok/s | **67–77** tok/s (76.9 think · 66.6 code · 80.0 greedy) | **176.7** tok/s |
| **Inkling 2 Mini** | **GGUF `Q4_K_M`** (`15.1 GB`) | Plain / `--draft lookup` (RaBitQ head, 0 draft VRAM) | 1453 / **1740** tok/s | **55.9** tok/s novel | **131.5** tok/s *(edits)* |
| | | **DSpark `Q8_0` + hybrid lookup** *(rec. coding agent)* | 1453 / **1740** tok/s | **93.8+** tok/s sampled code · 56–126 greedy | **131.5** tok/s |
| | **EXL3 `sc_3.10bpw`** (`11.1 GB`) | Plain / `--draft lookup` (`-4 GB` VRAM) | 1069 / **1168** tok/s | **54.3** tok/s novel | **112.2** tok/s *(edits)* |
| | | **DSpark `Q8_0` + hybrid lookup** *(low-VRAM agent)* | 1054 / **1168** tok/s | **91.6** tok/s sampled code · 81.7 greedy | **131.4** tok/s |
| **NemoChonk Nano 95B-A7B** | **GGUF Hybrid `MXFP4` + `Q4_K`/`Q6_K` (imatrix)** (`49.2 GB` + `11.7 GB` `up_screen`+`Q3_A`) *(rec.)* | Plain (no drafter, RaBitQ head+`up_exps` + `ColQ4K` + paired MXFP4 + `Q3_A` GDP) | 753 / **1530** tok/s | **68.9** tok/s (`1487` @ 8K pf) | **68.9** tok/s |
| | | **Tree-MTP `Q4_K` imatrix** (MTP `up_screen` + sign shortlist + wide `T=16`, *rec. coding agent*) | 753 / **1530** tok/s | **110.9** tok/s 5-wl mean (79 prose · 93–116 code) | **163.7** tok/s |
| | **GGUF Stock `MXFP4_MOE`** (`50.9 GB` + `11.7 GB` `up_screen`+`Q3_A`, `Q8_0` dense) | Plain (no drafter, RaBitQ + `ColGemv` + paired MXFP4 + `Q3_A` GDP) | 715 / **938** tok/s | **58.6** tok/s | **58.6** tok/s |
| | | **Tree-MTP `Q4_K` imatrix** (`4 / 0.30` rej. samp., *high-precision agent*) | 715 / **938** tok/s | **99.4** tok/s 5-wl mean (73 prose · 88–93 code) | **154.5** tok/s |
| **Muse Glimmer 1.5 30B** | **GGUF `NVFP4`** (`~18 GB` + `1.75 GB` DFlash-2) | Plain (no drafter) | 536 / **569** tok/s | 13.8 tok/s (~225 GB/s eff.) | **13.8** tok/s |
| | | **DFlash-2 `NVFP4`** *(rej. samp., rec. coding agent)* | 536 / **569** tok/s | **26.2** think (`high`) · **57.3** code (`low`) · 63.2 greedy | **180.7** tok/s |
| | **EXL3 `3.5bpw`** (`~15 GB` + `1.75 GB` DFlash-2) | Plain (no drafter, `-3 GB` VRAM) | 498 / **514** tok/s | **15.4** tok/s | **15.4** tok/s |
| | | **DFlash-2 `NVFP4`** *(rej. samp., low-VRAM)* | 498 / **505** tok/s | 21.1 think (`high`) · 30.2 code (`low`) · 36.6 greedy | **183.5** tok/s |

### Model Files & Multimodal Encoders

Every recommended checkpoint, drafter, and vision projector loads directly as downloaded from
Hugging Face — including multi-shard split GGUFs (`-00001-of-0000N.gguf`, pass shard `00001`)
and `ggml-org`'s official Qwen4 MTP helper (quantized on load in pure C to ~536 MiB `Q4_K`/`Q6_K`,
with its unused embedding/output tables skipped).

| Model | Checkpoints, Recommended Drafter & Vision Projector | Vision / Video |
|---|---|---|
| **Qwen4 35B-A3B** | **GGUF + MTP**: [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (`Qwen4-35B-A3B-Q4_K_M.gguf`, `mtp-Qwen4-35B-A3B-BF16.gguf`)<br>**EXL3**: [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) (branch `3.17bpw_h4_ng8`)<br>**Vision**: [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) (`mmproj-Qwen4-35B-A3B-BF16.gguf`) | `qwen3vl_merger`: 91 ms (640×488), 735 ms (1540×1174, cap 2116); native temporal-Conv3d video |
| **Inkling 2 Mini** | **GGUF + Vision**: [`lmstudio-community/Inkling-2-Mini-GGUF`](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-Q4_K_M.gguf`, `mmproj-Inkling-2-Mini-BF16.gguf`)<br>**EXL3**: [`turboderp/Inkling-2-Mini-exl3`](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) (branch `sc_3.10bpw`)<br>**DSpark**: [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (`dspark-Inkling-2-Mini-Q8_0.gguf`) | `inkling2v`: 73 ms (640×488), 291 ms (1540×1174, cap 1024) |
| **NemoChonk Nano 95B-A7B Preview** | **Hybrid GGUF + Tree-MTP *(rec.)***: [`rhmoller/NemoChonk-Nano-95B-A7B-Preview-Hybrid-Q4K-GGUF`](https://huggingface.co/rhmoller/NemoChonk-Nano-95B-A7B-Preview-Hybrid-Q4K-GGUF) (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K-00001-of-00002.gguf` + `00002`, `mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf`)<br>**Stock `MXFP4_MOE` GGUF**: [`AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf` + `00002`)<br>**Vision**: [`lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) (`mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`) | `pixtral`: 247 ms (640×488), 913 ms (1540×1174, cap 2116) |
| **Muse Glimmer 1.5 30B** | **GGUF + DFlash-2 + Vision**: [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`)<br>**EXL3**: [`Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw`](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-3.5bpw) | `ViT-G/14`: 420 ms (640×488); native temporal-Conv3d video (275 ms for 4 frames @ 224×224) |

#### Downloading model files (`hf download`)

```sh
# Qwen4 35B-A3B (Q4_K_M trunk + official BF16 MTP drafter + vision mmproj)
hf download ggml-org/Qwen4-35B-A3B-GGUF \
    Qwen4-35B-A3B-Q4_K_M.gguf mtp-Qwen4-35B-A3B-BF16.gguf \
    --local-dir ~/models/qwen4-35b-a3b
hf download lmstudio-community/Qwen4-35B-A3B-GGUF \
    mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir ~/models/qwen4-35b-a3b

# Inkling 2 Mini (Q4_K_M trunk + DSpark Q8_0 drafter + vision mmproj)
hf download lmstudio-community/Inkling-2-Mini-GGUF \
    Inkling-2-Mini-Q4_K_M.gguf mmproj-Inkling-2-Mini-BF16.gguf \
    --local-dir ~/models/inkling2
hf download ggml-org/Inkling-2-Mini-GGUF \
    dspark-Inkling-2-Mini-Q8_0.gguf --local-dir ~/models/inkling2

# NemoChonk Nano 95B-A7B Preview (2-shard Hybrid MXFP4_MOE+Q4K trunk + Tree-MTP drafter + vision)
hf download rhmoller/NemoChonk-Nano-95B-A7B-Preview-Hybrid-Q4K-GGUF \
    NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K-00001-of-00002.gguf \
    NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K-00002-of-00002.gguf \
    mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf \
    --local-dir ~/models/nemochonk
hf download lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF \
    mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir ~/models/nemochonk

# Muse Glimmer 1.5 30B (NVFP4 trunk + DFlash-2 NVFP4 drafter + vision mmproj)
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
    Muse-Glimmer-1.5-30B-NVFP4.gguf \
    dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
    mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
    --local-dir ~/models/muse-glimmer-1.5
```

*Drafter & quant notes:* Qwen4's official `mtp-Qwen4-35B-A3B-BF16.gguf` (`Q8_0` and `Q4_0`
variants also work) is quantized on load in ~0.1 s across CPU threads into the same ~536 MiB
`Q4_K`/`Q6_K` device layout as a pre-quantized `Q4_K_M` sidecar
([notes](notes/2027-01-02-model-files-and-split-gguf.md)); NemoChonk's MTP head is exported
from Mistral's safetensors ([notes](notes/2026-12-18-nemochonk-drafter.md#the-file)) and its
hybrid `Q4_K`/`Q6_K` dense requant recipe is in
[notes/2026-12-23-nemochonk-hybrid-q4k.md](notes/2026-12-23-nemochonk-hybrid-q4k.md) and
[notes/2026-12-27-nemochonk-dflash2-and-imatrix.md](notes/2026-12-27-nemochonk-dflash2-and-imatrix.md);
EXL3 benchmarks and kernel details are in
[notes/2026-12-24-exl3.md](notes/2026-12-24-exl3.md). Existing GGUF drafters and vision
projectors work directly with EXL3 trunks.

## Building

Requires Linux on AMD Strix Halo (`gfx1151`), **CMake 3.28+**, a **ROCm HIP SDK** with `gfx1151`
support (auto-detected across `$ROCM_PATH`, `/opt/rocm*`, and `/usr`), a C23-capable host
compiler (ROCm's bundled `clang`, system `clang` 19+, or `gcc` 14+), and **Ninja** or **Make**.

- **Optional dependencies**: `libwebp` headers/library (`libwebp-devel` / `libwebp-dev`) for
  WebP image inputs (PNG, JPEG, GIF, and BMP use vendored Wuffs with no extra packages);
  `ffmpeg` / `ffprobe` on `$PATH` at runtime for video inputs.

```sh
# Release preset (requires Ninja; builds build/release/src/rifosh)
cmake --preset release
cmake --build --preset release --target rifosh
cmake --install build/release --prefix ~/.local

# Or standard CMake (works with Make or Ninja; lean binary-only build)
cmake -B build -DRIFOSH_BUILD_TESTS=OFF -DRIFOSH_BUILD_BENCH=OFF
cmake --build build -j
cmake --install build --prefix ~/.local
```

Useful CMake flags: `-DRIFOSH_ROCM_PATH=/path/to/rocm` (or `ROCM_PATH=...`) when ROCm lives in a
non-standard prefix, `-DRIFOSH_NATIVE=OFF` when building portable packages for another Strix Halo
machine, and `-DRIFOSH_WEBP=OFF` to disable `libwebp` even if installed.

### Strix Halo Linux setup

- **GPU device access (`/dev/kfd`)**: ensure your user can access `/dev/kfd` and
  `/dev/dri/renderD*` (`sudo usermod -aG render,video "$USER"` and re-login; in containers pass
  `--device=/dev/kfd --device=/dev/dri --group-add video`).
- **Unified memory (GTT) limit**: stock Linux kernels cap `amdgpu` GTT allocations to ~50% of
  system RAM (~62 GiB on a 128 GB Strix Halo), which is too small for NemoChonk (~50–61 GB) or
  multi-model 128K serving. Keep BIOS dedicated UMA carve-out small (e.g. 512 MB–1 GB) so memory
  remains in the shared Linux/GTT pool, and raise the GTT aperture on the kernel command line
  (for a 128 GB machine, ~120 GiB = `122880` MiB = `31457280` 4 KiB pages):
  ```text
  amdgpu.gttsize=122880 ttm.pages_limit=31457280
  ```
  After rebooting, confirm the available GTT pool:
  ```sh
  awk '{printf "%.1f GiB\n", $1 / 1073741824}' /sys/class/drm/card*/device/mem_info_gtt_total
  ```

## Serving

`rifosh serve` puts one or more models behind an OpenAI-compatible HTTP API with defaults
tuned for coding agents: **131072-token context** and **2 cached conversation slots** (e.g.
main agent + subagent).

### Configuration (`~/.config/rifosh/models.conf`)

Configure your models once in `~/.config/rifosh/models.conf` (or `$RIFOSH_CONFIG`):

```ini
[qwen4]
model = ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf
draft = ~/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-BF16.gguf
mmproj = ~/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf

[inkling]
model = ~/models/inkling2/Inkling-2-Mini-Q4_K_M.gguf
draft = ~/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf
mmproj = ~/models/inkling2/mmproj-Inkling-2-Mini-BF16.gguf

[nemochonk]
model = ~/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K-00001-of-00002.gguf
draft = ~/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf
mmproj = ~/models/nemochonk/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf

[muse]
model = ~/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-NVFP4.gguf
draft = ~/models/muse-glimmer-1.5/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
mmproj = ~/models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf

[muse-exl3]
model = ~/models/muse-glimmer-1.5/exl3-3.5bpw
draft = ~/models/muse-glimmer-1.5/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
```

`model` may point to either a GGUF file or an EXL3 safetensors directory (containing
`config.json`, `tokenizer.json`, and `*.safetensors`). Existing GGUF drafters and vision
projectors work directly with EXL3 trunks. Any `serve` flag can be set as a config key without
leading dashes (`context = 65536`,
`slots = 4`, `port = 8081`, `alias = ...`, `draft = lookup`, `draft-n = 5`, `mmproj = ...`,
`image-max-tokens = 2048`, `max-body = ...`). CLI flags override config values; `--no-draft`
and `--no-mmproj` disable configured drafters or vision projectors. `~/` expands to `$HOME`,
and relative paths resolve against the config file's directory.

### Starting the server

```sh
build/release/src/rifosh serve qwen4                # one configured model
build/release/src/rifosh serve qwen4 inkling        # multiple models (selected by request "model")
build/release/src/rifosh serve                      # every model in models.conf
build/release/src/rifosh models                     # list configured models and check file paths
build/release/src/rifosh serve path/to/model.gguf --context 32768 --draft lookup
```

When serving multiple models, the first loads at startup and others load on first request,
staying resident while unified memory allows (evicting the least-recently-used model if memory
runs short). Slot KV caches grow on demand from 4096 tokens (doubling up to `--context`), so
idle or short slots stay compact (~100–200 MiB KV + fixed recurrent state) and only long slots
grow toward the full 131072 footprint (~4.0 GiB on Qwen4+MTP, ~6.3 GiB on Inkling+DSpark,
~1.5 GiB on NemoChonk+MTP, ~0.47 GiB packed Q4 Global KV + fixed SWA/DFlash rings on Muse
with zero-copy shared-prefix slabs across cloned slots).

### API

- **`POST /v1/chat/completions`**: `messages`, `tools`, `tool_choice`, `response_format`,
  `reasoning_effort`, and OpenRouter nested `reasoning: {"effort", "enabled", "exclude"}`,
  streaming and non-streaming.
  - Parses replies into `reasoning_content`, `content`, and `tool_calls`, streaming
    `delta.tool_calls` incrementally as tokens arrive.
  - **Structured outputs & forced tool calls**: supports `tool_choice` (`"auto"`, `"none"`,
    `"required"`, and named `{"type": "function", "function": {"name": "..."}}`) and
    `response_format` (`"text"`, `"json_object"`, and `"json_schema"` with `properties`,
    `required`, `additionalProperties`, `strict`, `items`, `minItems`/`maxItems`, `enum`,
    `const`, `anyOf`/`oneOf`, and local `$defs`/`definitions` `$ref`) in both plain and
    speculative decoding.
  - **Vision & video**: accepts multimodal `content` arrays with `image_url` data URIs
    (`data:image/...;base64,...` for PNG, JPEG, GIF, BMP) when `mmproj` is loaded, and
    `video_url` / `input_video` data URIs (`data:video/...;base64,...`, decoded via `ffmpeg`)
    on video-capable families (Qwen4 35B-A3B and Muse Glimmer 1.5), caching encoded visual
    embeddings across turns.
  - `logprobs`, `n > 1`, and remote `http://`/`https://` media URLs return 400.
- **`POST /v1/completions`**: raw text or token-id prompts.
- **`POST /v1/messages`**: Anthropic Messages API (`system`, `messages` with `text`/`image`/
  `thinking`/`tool_use`/`tool_result` blocks, `tools`, `tool_choice`, `thinking`, `stop_sequences`,
  non-streaming JSON and Anthropic SSE streaming, `cache_read_input_tokens`).
- **`POST /v1/models/load`**, **`POST /v1/models/unload`** (aliases `/models/load`,
  `/models/unload`): explicitly load or unload a configured model by id (`{"model": "<id>"}`),
  mirroring `llama-server` router mode. Unloading flushes KV/recurrent states to `--cache-dir`
  when enabled and frees all GPU/host buffers; `{"model": "all"}` (or `"*"`) unloads every
  currently loaded model. Both endpoints require `--api-key` when set and honor `--cors`.
- **`GET /v1/models`**, **`GET /health`**, **`GET /v1/metrics`**, **`GET /v1/metrics/stream`**:
  answered even while a request is prefilling, encoding, decoding, or loading a model.
  `/v1/models` includes `architecture` (`input_modalities`, `output_modalities`,
  `reasoning_efforts`), OpenRouter-style `reasoning` (`default_effort`, `default_enabled`,
  `mandatory`, `supported_efforts`), and `meta` (`n_ctx`, `drafter`, `vision`, `video`,
  `loaded`). `/v1/metrics` (JSON snapshot) and `/v1/metrics/stream?interval_ms=500` (SSE
  `event: metrics`, `100..10000 ms`) report live server/LLM activity (`state`, queue depth,
  prefill/encode/decode progress, live tok/s and draft `tokens_per_round`, KV slot occupancy,
  disk cache usage) alongside
  Strix Halo CPU/GPU/APU telemetry (`gpu_busy_percent`, `sclk`, PPT power, GPU/CPU/NVMe temps,
  VRAM/GTT/RAM usage, CPU load/freq). Both `/v1/metrics` endpoints stay open without `--api-key`
  (like `/health`) while honoring `--cors`.

### Caching, responsiveness & security

- **Continuous batching (`--slots`, default 2)**: concurrent requests on the loaded model
  share GPU weight reads in a single batched forward pass across all four model families
  (plain and speculative decoding), while 256-token prefill chunks interleave with decode so
  subagents and mid-turn sidecars start immediately instead of queuing behind a long reply.
  At `--slots 4`, aggregate decode throughput scales **1.8–3.15×** plain (`42.9` tok/s on Muse
  NVFP4, `128.6` on NemoChonk, `119.4` on Qwen4, `87.2` on Inkling) and **1.45–2.60×** drafted,
  with non-blocking per-connection `POLLOUT` buffering isolating slow clients.
- **Prefix caching & shared base (`--slots`, default 2)**: reuses matching prefixes across
  turns, resends, edited replies, and multi-turn rollbacks (3-turn rolling checkpoint ring) on
  all four model families. A dedicated pinned shared-base sequence keeps the system prompt and
  tools warm even after active slots are evicted, and branching from an earlier turn forks into
  a free slot without evicting the longer conversation. Responses report
  `usage.prompt_tokens_details.cached_tokens`, and cache misses log the divergence offset and
  tokens to stderr. Pass `--cache-dir DIR` (and optional `--cache-max-gb N`, default 32 GiB)
  to persist KV caches and recurrent states across slot evictions, model unloads, and server
  restarts (all four model families + drafters).
- **Responsive prefill, model loads & cancellation**: long prefills, vision encodes, secondary
  model loads (on a background worker thread), and stalled slow-client writes all keep `GET
  /health` and `GET /v1/models` responsive, emit `: prefill done/total` SSE progress comments,
  and stop promptly if the client disconnects (keeping the already-prefilled prefix in cache).
- **Browser protection & API auth**: requests with an `Origin` header are refused with 403 by
  default so websites cannot call local models (pass `--cors https://host:port` or `--cors '*'`
  to allow browser origins). Pass `--api-key KEY` (or set `RIFOSH_API_KEY`) to require
  `Authorization: Bearer KEY` or `x-api-key: KEY` on all endpoints except `/health`,
  `/v1/metrics`, `/v1/metrics/stream`, and `OPTIONS` preflight (recommended whenever binding
  non-loopback `--host`).

### Common `serve` flags

| Flag | Default | Description |
|---|---|---|
| `--host ADDR`, `--port N` | `127.0.0.1`, `8080` | Listen address and port |
| `--context N` | `131072` | Context length per slot |
| `--slots N` | `2` | Number of cached conversation slots |
| `--alias NAME` | filename / section | Model id reported in `/v1/models` |
| `--draft FILE\|lookup`, `--no-draft` | none | Neural drafter GGUF, or zero-VRAM `lookup` |
| `--draft-n N`, `--draft-p-min P` | model default | Max draft length (up to 15) and probability threshold |
| `--mmproj FILE`, `--no-mmproj` | none | Vision projector GGUF (`inkling2v`, `pixtral`, `qwen3vl_merger`, or `muse_glimmer`) |
| `--image-max-tokens N` | model default | Vision token budget per image |
| `--cache-dir DIR`, `--cache-max-gb N` | disabled, `32` | Persist KV+recurrent state cache to disk (NVMe) with LRU budget in GiB |
| `--api-key KEY` | disabled / `$RIFOSH_API_KEY` | Require `Authorization: Bearer KEY` or `x-api-key: KEY` (except `/health` & `OPTIONS`) |
| `--max-body BYTES` | `32 MiB` | Max HTTP request body size |
| `--cors ORIGIN` | disabled | Allow browser requests from `ORIGIN` (or `*`) |

## Command line

Run greedy (default) or sampled (`--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`) generation
directly from the terminal with `rifosh generate`:

```sh
# Text prompt (GGUF file or EXL3 safetensors directory)
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf \
    -p "The capital of France is" -n 40
build/release/src/rifosh generate path/to/exl3-3.5bpw \
    -p "The capital of France is" -n 40 --draft path/to/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf

# With neural drafter or zero-VRAM suffix-lookup drafter
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf \
    -p "The capital of France is" -n 80 --draft path/to/dspark-Inkling-2-Mini-Q8_0.gguf
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf \
    -f prompt.txt -n 200 --draft lookup

# Multimodal image or video prompt (place <__media__> in prompt text; --image repeats up to 16 times)
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf \
    -p "<|message_user|><|content_image|><__media__><|end_message|><|message_user|><|content_text|>Describe this image.<|end_message|><|message_model|><|content_text|>" \
    --mmproj path/to/mmproj-Inkling-2-Mini-BF16.gguf --image photo.png \
    -n 120
build/release/src/rifosh generate path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf \
    -p "<|start|>user<|message|><__media__>Describe this video.<|eot|><|start|>assistant<|message|>" \
    --mmproj path/to/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf --video clip.mp4 \
    -n 120

# Raw token IDs or file tokenization (no GPU needed for tokenize)
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf 371,151451,149879 -n 40
build/release/src/rifosh tokenize path/to/Inkling-2-Mini-Q4_K_M.gguf prompt.txt
```

Additional `generate` flags: `-f FILE` (read prompt from file; special tokens are parsed),
`--context N` (default 4096), `--image-max-tokens N`, `--draft-n N`, `--draft-p-min P`,
`--tier-top K [--tier-tail]` (Inkling two-tier global attention past ~32K), and
`--llama-rounding` (match llama.cpp CPU matmul rounding).

---

## Development

Everything below covers how rifosh is designed, structured, tested, and benchmarked. For deep
dives into the internals, see [How rifosh works](docs/architecture.md),
[HIP in rifosh](docs/hip.md), [notes/LEARNINGS.md](notes/LEARNINGS.md),
[notes/progress.md](notes/progress.md), and [notes/backlog.md](notes/backlog.md).

### Design principles & constraints

- **Hardware-first.** Every byte of weights a token needs crosses Strix Halo's ~240 GB/s unified
  memory bus ([notes/LEARNINGS.md](notes/LEARNINGS.md) 3.1). Decode speed is read bandwidth:
  each kernel is measured against the bytes it must read, and no HIP kernel may use scratch
  (private) memory in any build (`tools/no_scratch.sh`).
- **Exactness.** Every model's forward pass and vision encoder is verified tensor-by-tensor
  against llama.cpp's CPU backend on golden dumps (including Qwen4 QSA and NemoChonk DSA
  sparse attention past 2048 tokens), and every GPU kernel is verified against a CPU reference
  on awkward sizes and grids.
- **Minimal dependencies.** Host code is C23; GPU kernels are HIP; image decoding uses vendored
  single-file Wuffs (`third_party/wuffs`). No external runtime dependencies beyond ROCm.
- **Isolated model families.** Models know nothing of each other, shared code knows none of
  them, and the server reaches a model only through `rf_engine` (`tools/layers.py`). Adding a
  model means one forward pass, one adapter implementing `src/rf_engine_model.h` (registered in
  `src/rf_families.c`), and a small fixture joining the shared contract suite
  (`tests/family_suite.h`, `tests/model/suite_<model>.c`).

### Requirements

For running the full development gate (`tools/check.sh`): CMake 3.28+, Ninja, clang (with
compiler-rt, `clang-tidy`, `clang-format`, `llvm-cov`), gcc, cppcheck, python3, jq, and ROCm
10.2+ (auto-detected across `$ROCM_PATH`, `/opt/rocm*`, and `/usr`; ROCm's clang 24+ is required
for HIP + ASan sanitizer builds, while system clang builds host-only presets and provides
`clang-tidy`, `clang-format`, and `llvm-cov`). For generating golden dumps, a llama.cpp checkout
built with HIP (default `~/code/3rdparty/llama.cpp/build-hip`; override via `LLAMA_CPP_DIR`).

### Layout

| Path | What |
|---|---|
| `src/` | The engine. Host C23; GPU kernels in `src/kernels/*.hip` (including `exl3.hip` / `exl3_moe.hip`) with small `extern "C"` launchers. Model forward passes & vision encoders (`rf_inkling_*`, `rf_qwen4_*`, `rf_nemochonk_*`, `rf_muse_*`, `rf_vision_common`) sit behind `rf_engine` via one `rf_engine_<model>.c` adapter each; shared serving (`rf_server*`, `rf_server_anthropic`, `rf_server_metrics`, `rf_kvcache`, `rf_http`, `rf_json`, `rf_chat*`, `rf_chat_constraint*`, `rf_spec`, `rf_lookup`, `rf_safetensors`, `rf_exl3`, `rf_image`, `rf_video`). |
| `third_party/` | Vendored single-file Wuffs (`wuffs/`) for safe PNG/JPEG/GIF/BMP image decoding. |
| `tests/` | Unit tests (`rf_test.h` harness) and golden-dump reader (`rf_tensor_file.h`); `tests/toy/` no-GPU toy family for testing engine, server, vision/video plumbing, and constrained decoding; `tests/gpu/` kernel tests; `tests/model/` whole-model and server tests. |
| `fuzz/` | libFuzzer targets for every byte parser (`json`, `http`, `gguf`, `safetensors`, `chat`, `constraint`, `image`, `video`, `base64`, `serve`, etc.) with seed corpora. |
| `bench/` | Benchmarks (`bandwidth`, `engine`, `exl3`, `moe`, `ops`, `qwen4`, `nemochonk`, `muse`, `vision`, etc.), compared against `bench/baseline.json`. |
| `tools/` | The gate (`check.sh`, `changed_tests.py`, `tidy_hip.py`, `layers.py`, `exports.py`, `launchers.py`, `no_scratch.sh`), fuzzing, coverage, mutation, benchmarks (`bench.sh`, `alternate.py`, `budget.py`), and `golden.sh`. |
| `docs/` | Explainers: [how rifosh works](docs/architecture.md) and [HIP in rifosh](docs/hip.md). |
| `notes/` | Engineering notebook: dated entries, findings, and progress. |

### Build presets

Each preset builds in `build/<preset>/`. A workflow configures, builds, and runs its tests:

```sh
cmake --workflow --preset asan
```

| Preset | Compiler | GPU code | What it checks |
|---|---|---|---|
| `asan` | ROCm clang | yes | AddressSanitizer, LeakSanitizer, and UBSan on host code. Everyday dev build. |
| `msan` | clang | no | MemorySanitizer: reads of uninitialised memory. |
| `tsan` | clang | no | ThreadSanitizer: data races. |
| `release` | ROCm clang | yes | Optimised tests and benchmarks. |
| `gcc` | gcc + ROCm clang | yes | Second compiler warnings plus `-fanalyzer` on C, optimised. |
| `tidy` | ROCm clang | yes | `clang-tidy` (with Clang Static Analyzer) on C and incremental `tidy-hip` on HIP. |
| `coverage` | ROCm clang | yes | `llvm-cov` instrumentation of host C; use `tools/coverage.sh`. |
| `fuzz` | clang | no | libFuzzer with AddressSanitizer and UBSan; use `tools/fuzz.sh`. |

Warnings are errors in the development presets and in `tools/check.sh` (`release` and standalone
`cmake -B build` leave `-Werror` off by default; pass `-DRIFOSH_WERROR=ON` to enable), and any
sanitizer report fails the test. Every non-Release
HIP preset (`asan`, `gcc`, `tidy`, `coverage`) builds device kernels at `-O3`, matching
`release`: gfx1151 has no device-side sanitizer, `-O0` kernels made model tests ~50× slower,
and `RelWithDebInfo`'s `-O2 -g` spilled kernels to scratch (`asan` builds host code at
`-O1 -g3`; `tidy` and `coverage` leave host code unoptimised).

Utility targets available in any configured preset:

```sh
cmake --build --preset asan --target format         # clang-format, in place
cmake --build --preset asan --target format-check
cmake --build --preset asan --target cppcheck       # C only
```

### Test tiers

| Tier | Label | Runs in | Needs |
|---|---|---|---|
| Unit | none | every preset | nothing |
| GPU | `gpu` | presets with GPU code | a visible GPU, else "Not Run" |
| Model | `model` | every preset | Inkling: `RIFOSH_GOLDEN_DIR`, `RIFOSH_MODEL`, `RIFOSH_DRAFT`, `RIFOSH_GOLDEN_LONG_DIR`, `RIFOSH_INKLING_MMPROJ`, `RIFOSH_INKLING_VISION_EXACT_DIR`, `RIFOSH_INKLING_VISION_RESIZE_DIR`. Qwen4: `RIFOSH_QWEN4`, `RIFOSH_QWEN4_MTP`, `RIFOSH_QWEN4_GOLDEN_DIR`, `RIFOSH_QWEN4_QSA_GOLDEN_DIR`, `RIFOSH_QWEN4_MTP_GOLDEN_DIR`, `RIFOSH_QWEN4_DFLASH`, `RIFOSH_QWEN4_DFLASH_GOLDEN_DIR`, `RIFOSH_QWEN4_MMPROJ`, `RIFOSH_QWEN4_VISION_EXACT_DIR`, `RIFOSH_QWEN4_VISION_RESIZE_DIR`. NemoChonk: `RIFOSH_NEMOCHONK`, `RIFOSH_NEMOCHONK_MTP`, `RIFOSH_NEMOCHONK_GOLDEN_DIR`, `RIFOSH_NEMOCHONK_DSA_GOLDEN_DIR`, `RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR`, `RIFOSH_NEMOCHONK_MMPROJ`, `RIFOSH_NEMOCHONK_VISION_EXACT_DIR`, `RIFOSH_NEMOCHONK_VISION_RESIZE_DIR`. Muse: `RIFOSH_MUSE`, `RIFOSH_MUSE_DFLASH`, `RIFOSH_MUSE_MMPROJ`, `RIFOSH_MUSE_GOLDEN_DIR`, `RIFOSH_MUSE_SWA_GOLDEN_DIR`, `RIFOSH_MUSE_VISION_GOLDEN_DIR`. Unset variables default to local paths in `tools/check.sh` when present; missing ones report "Not Run". |
| Benchmarks | none (not CTest) | `tools/bench.sh` | the GPU, a quiet machine |

Select by label with CTest, e.g. `ctest --preset asan -L gpu`, `-LE model`, or
`-L family_inkling`. Slow tests carry `slow`; `-LE slow` skips them while iterating. CTest
runs 8 tests in parallel; GPU tests share `RESOURCE_LOCK gpu` and carry `COST` priorities
(`500` GPU unit, `300` Inkling, `200` Qwen4, `100` NemoChonk) so each model's tests execute
back-to-back while its weights stay hot in Linux page cache.

### The gate

```sh
tools/check.sh [quick|commit|full] [--changed|--all] [--keep-going] [--snapshot] [--plan]
```

Runs cheapest checks first, overlaps CPU and GPU work, stops on the first failure (aborting
background GPU tests immediately if the CPU track fails), and prints a timed summary. `quick`
and `commit` exit 0 immediately when every uncommitted change is only in `docs/`, `notes/`, a
top-level `*.md` file, or `LICENSE`.

| Tier | What | When |
|---|---|---|
| `quick` | parallel `format-check + cppcheck` and `layers`, `release` build, parallel `exports` + `launchers`, and release tests without `slow` | while iterating |
| `commit` (default) | parallel static checks, `release` build + `exports` + `launchers`, fast non-model release tests first (fail-fast), then all remaining builds (`gcc -fanalyzer`, `tidy` with incremental `tidy-hip`, `asan`, `msan`, `tsan`, `fuzz`) before touching large GGUFs, then two overlapped tracks: **CPU track** (parallel CPU sanitizer & fuzz-corpus tests) alongside **GPU track** (changed release model tests clustered by family `cpu` → `inkling` → `qwen4` → `nemochonk` → `muse`, excluding `long`, recording passes after each batch), followed by `asan` non-model GPU unit tests | before each commit, and all a merge to `main` needs |
| `full` | every preset's every test, plus `gcc` tests, live fuzzing per target (`RIFOSH_FUZZ_SECONDS`), coverage report, surviving mutants against baseline, and benchmark comparison (`RIFOSH_SKIP_BENCH=1` skips it) | weekly or on request; never required to commit or merge |

Structural ratchets on `src/`:
- **Module boundaries** (`tools/layers.py`, no build needed): every file in `src/` belongs to
  one module with explicit allowed includes; no include cycles. `--graph` prints the graph.
- **Unused exports** (`tools/exports.py`, on release objects): every non-static symbol in
  `src/` must be used across translation units or justified in `KEPT`.
- **Launchers' tests** (`tools/launchers.py`, on release objects): every exported kernel
  launcher must be called by a test in `tests/gpu/` or justified in `UNTESTED`.
- **Zero scratch & VGPR tracking** (`tools/no_scratch.sh`): `kernels.no_scratch` fails on any
  kernel using scratch in any HIP build; the summary lists kernels at ≥230 of 256 VGPRs
  (`build/release/kernel-registers.txt`) and highlights newly near-spilling kernels.

Content-addressed caching & flags ([notes](notes/2026-12-20-fast-gate.md)):
- `--changed` (default in `commit`): `tools/changed_tests.py` hashes ELF64 executables over
  allocated non-`NOBITS` sections excluding `.note.gnu.build-id`, so static-archive relinks
  that pull identical objects, comments, formatting, and DWARF shifts do not re-run untouched
  tests; `test_server.<family>` hashes only the shared + matching-family `.o` files of `rifosh`.
  Up to 16 passing hashes per test are retained for instant cache hits across branch switches.
  External model files and `tests/data` are not hashed; pass `--all` after changing those.
- `--plan`: previews which tests would run and why without building or running tests.
- `--keep-going`: runs every step even after a failure.
- `--snapshot`: runs the gate in a separate worktree (`../rifosh-gate` or `RIFOSH_GATE_TREE`)
  at a snapshot of the working tree so editing can continue uninterrupted.
- **Incremental `tidy-hip`** (`tools/tidy_hip.py`): uses `ninja -t deps` to hash each `.hip`
  file and its transitive project headers, skipping unchanged kernels in ~50 ms.

### Golden references

Each model's numerics are verified against llama.cpp running the same weights on CPU.
`tools/golden.sh` builds a dump tool against a llama.cpp checkout and writes every named
intermediate as a tensor file (`tests/rf_tensor_file.h`) alongside `index.tsv` and `meta.tsv`:

```sh
tools/golden.sh ~/models/inkling2/golden/q4km-cpu-france
RIFOSH_GOLDEN_DIR=~/models/inkling2/golden/q4km-cpu-france ctest --preset asan -L model
```

Dumps stay outside the repository. Pass `--filter .` for every named tensor, `-n` for decode
steps, `-p` / `-f` for the prompt (special tokens parsed), and `--top K` for top-K logits.

For Qwen4 (`--ubatch N` sets llama.cpp's ubatch size; [notes](notes/2026-12-05-qwen4.md)) and
NemoChonk ([notes](notes/2026-12-18-nemochonk-start.md)):

```sh
LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
    RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh ~/models/qwen4-35b-a3b/golden/cpu-france --filter .
GOLDEN_BUILD=build/golden-nemochonk RIFOSH_MODEL=$RIFOSH_NEMOCHONK \
    tools/golden.sh ~/models/nemochonk/golden/cpu-france --filter . --top 8 -n 3
```

Drafter dumps use `--mtp MTP.gguf` (`test_qwen4_mtp`, `test_nemochonk_mtp`) or
`--dflash2 DFLASH2.gguf` (`test_qwen4_dflash`):

```sh
LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
    RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh ~/models/qwen4-35b-a3b/golden/cpu-mtp --filter . \
    --mtp $RIFOSH_QWEN4_MTP -n 3 --top 8 -p "The capital of France is"
```

Vision dumps use `--mmproj MMPROJ.gguf --image FILE --image-max-tokens N` (writing decoded RGB,
ViT layer intermediates, projected embeddings, and multimodal decode logits for
`test_nemochonk_vision` and `test_inkling_vision`):

```sh
RIFOSH_MODEL=$RIFOSH_MODEL tools/golden.sh ~/models/inkling2/golden/cpu-vision-resize \
    --mmproj "$RIFOSH_INKLING_MMPROJ" --image image.png --image-max-tokens 64 -n 3 --top 8
```

`test_forward_long` checks Inkling past its 1024-key window layers against two long dumps
without tensors (`RIFOSH_GOLDEN_LONG_DIR`; [notes](notes/2026-12-04-long-golden.md)):

```sh
L=~/models/inkling2/golden/long
tools/golden.sh $L/prompt -f tools/fixtures/golden_long_prompt.txt -n 512 --top 16 --filter '^$'
tools/golden.sh $L/decode -f tools/fixtures/golden_long_decode.txt -n 1200 --top 16 --filter '^$'
```

### Benchmarks

```sh
tools/bench.sh             # fail if a metric is more than 5% worse than bench/baseline.json
tools/bench.sh --update    # record the current numbers as the baseline
```

Benchmarks registered with `rifosh_add_bench` in `bench/CMakeLists.txt` emit one JSON object
per metric with `--json`. Update `bench/baseline.json` deliberately in the commit that moved
the metric.

- `bench_bandwidth`: GPU read bandwidth (`--verbose` for all grid sizes).
- `bench_engine`: end-to-end prefill, decode, and drafted throughput across any model family (GGUF or EXL3).
- `bench_exl3`: EXL3 dense decode/WMMA16/prefill, MoE T=1 & T=512, and CPU ring-trellis PLE microbenchmarks.
- `bench_moe`, `bench_ops`: Inkling decode products and small kernels.
- `bench_qwen4`: Qwen4 mixers, MoE blocks, and prefill GEMMs.
- `bench_nemochonk`: NemoChonk MXFP4 routed experts (single and batch-4) and MQA/DSA attention.
- `bench_muse`: Muse Glimmer dense NVFP4 matvec, WMMA16/WMMA48 FFN, and Split-K 16:1 GQA.
- `bench_vision`: shared vision ViT kernels (im2col, BF16 GEMM, 2D RoPE, flash attention,
  2×2 merge).

For drift-free A/B comparisons (ABBA/BAAB rounds in a separate worktree):

```sh
tools/alternate.py bench_moe
tools/alternate.py --base main --rounds 8 bench_qwen4
```

For per-kernel decode budgets (`rocprofv3`):

```sh
tools/budget.py --rows tools/budget/inkling.rows -- \
    build/release/src/rifosh generate "$RIFOSH_MODEL" -p "The capital of France is" -n 64
```

### Writing tests

Unit tests live in `tests/` and use `tests/rf_test.h`:

```c
#include "rf_test.h"

RF_TEST(adds_small_numbers)
{
    RF_CHECK_INT_EQ(1 + 1, 2);
}
```

Register in `tests/CMakeLists.txt` with `rifosh_add_test(test_name test_name.c)`. Test binaries
accept a substring filter and `--list` (e.g. `build/asan/tests/test_cursor short_read`).
Numeric checks use `RF_CHECK_NEAR` / `RF_CHECK_F32_ARRAY_NEAR` (rejecting NaN/Inf); `RF_SKIP`
marks a test "Not Run" when an external fixture is absent.

Property tests run a seeded generator across growing sizes:

```c
RF_PROPERTY(strings_parse_back_to_their_bytes, 500)
{
    char s[48];
    const size_t n = rf_gen_utf8(gen, s, sizeof s);
    /* write s as JSON, parse it, compare */
}
```

Replay failures with `RIFOSH_SEED=SEED:RUN`, explore with `RIFOSH_SEED=random`, or scale with
`RIFOSH_RUNS=K`. Property tests cover `test_json`, `test_config`, `test_http`, `test_cursor`,
`test_vocab`, `test_tokenizer`, and `test_qwen4_dflash_walk`.

Every GPU kernel gets a test in `tests/gpu/` against a CPU reference on awkward sizes/grids.
`tests/canary.c` verifies that every sanitizer preset actually catches its bug classes.

The engine and server are tested without a GPU on the toy family (`tests/toy/`, binary
`rifosh_toy`):
- `tests/family_suite.c`: contract tests for plain, drafted, stopped, continued, restored, and
  cloned runs (`test_family_toy` in every preset; `test_family_{inkling,qwen4,qwen4_dflash,
  nemochonk,muse}` on real models).
- `tests/test_engine_toy.c`: engine sequencing and recording tests.
- `tests/test_constraint.c` and `tests/test_spec_run.c`: JSON-Schema / `tool_choice` automaton
  (including adversarial random-logit trials) and suffix-lookup / adaptive drafting tests.
- `tests/test_server_toy.py`: HTTP server tests in five parallel groups (`requests`, `caches`,
  `failures`, `connections`, `vision`) in every preset. `tests/model/test_server.py` runs
  per-family live-model server suites (`test_server.{inkling,qwen4,nemochonk,muse}`).

### Fuzzing

Every byte parser gets a libFuzzer target (`fuzz/fuzz_<name>.c`, corpus in
`fuzz/corpus/<name>/`, registered in `fuzz/CMakeLists.txt`). `fuzz_serve` fuzzes the full
server on the toy family.

```sh
tools/fuzz.sh tensor_file 300   # fuzz for 300 seconds
```

Copy crashing inputs from `build/fuzz/artifacts/<name>/` into `fuzz/corpus/<name>/` once fixed:
every preset replays the full corpus as an ordinary test.

### Coverage

```sh
tools/coverage.sh               # summary, and HTML in build/coverage/html/
tools/coverage.sh 90            # also fail below 90% line coverage
```

Measures host C only.

### Mutation testing

```sh
tools/mutate.py src/rf_json.c            # every mutant of one file
tools/mutate.py --function rf_http_parse src/rf_http.c
tools/mutate.py --baseline               # every module listed in it, as the full gate runs it
```

Walks a file's AST with libclang, builds each mutant in an isolated copy (`build/mutate/w<i>/`,
`mutate` preset), and runs that file's tests. Equivalent/accepted survivors are ratcheted in
`tests/surviving_mutants.txt`. Host C only.

### Toolchain notes

- **Sanitizers with HIP need ROCm's clang 24.** Earlier ROCm clang (22) hit false
  `odr-violation` aborts under ASan+UBSan; system clang (23) cannot link ROCm 10.2 device
  libraries. CMake enforces ROCm clang 24+ for HIP sanitizer builds.
- **Device code is generated file by file (`-fno-offload-lto`).** Full device LTO in clang 24
  spilled 40 of 275 kernels to scratch, including every MoE kernel.
- **Sanitizer flags reach HIP files via `-Xarch_host`** (host side only).
- **LeakSanitizer ignores HSA runtime allocations** (`__lsan_default_suppressions` in
  `tests/rf_test.c`); GPU allocations are outside malloc and not tracked by LSan.
- **MemorySanitizer and ThreadSanitizer builds are host-only**: the ROCm runtime is
  uninstrumented.
- **Use pthreads, not C11 `<threads.h>`**: ThreadSanitizer cannot intercept glibc's
  `thrd_create`.

## License

MIT — see [LICENSE](LICENSE).

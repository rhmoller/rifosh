# Vision Phase 3: NemoChonk Nano end-to-end (2026-12-20)

Implements Phase 3 of [the vision plan](2026-12-20-vision-plan.md): NemoChonk Nano's Pixtral
vision encoder, multimodal embedding prefill and MTP drafter catch-up, engine wiring, and
golden verification.

## What was built

- **2×2 spatial merge kernel (`src/rf_vision_ops.h`, `src/kernels/vision_ops.hip`):**
  `rf_vision_merge_2x2_f16` merges an `(ny * nx) × dim` f32 grid into `((ny/2) * (nx/2)) × (4 * dim)`
  f16 rows, supporting both Pixtral's `F.unfold` channel-first order (`(c * 2 + dy) * 2 + dx`)
  and Inkling/Qwen4's spatial-first order (`(dy * 2 + dx) * dim + c`). Tested in
  `tests/gpu/test_vision_ops.c` against a CPU reference.
- **Pixtral mmproj loader and ViT encoder (`src/rf_nemochonk_vision.h`, `src/rf_nemochonk_vision.c`):**
  - Validates the `clip` / `pixtral` GGUF metadata and all 277 tensors via `rf_loader`, copying
    the 270 BF16/F32 ViT layer tensors and projector weights into one device buffer, converting
    `v.patch_embd.weight` (`588 → 768` padded) and `mm.patch_merger.weight` (`8192 × 2048`) to
    BF16 on device, and keeping `v.token_embd.img_break` (`3072` F32) on the host.
  - Runs `rf_image_prep` (OpenCV bicubic + CLIP mean/std), `rf_vision_im2col_f16`, patch GEMM +
    `pre_ln`, 30 ViT layers (RMSNorm, Q/K/V BF16 GEMMs, interleaved 2D RoPE on Q/K, non-causal
    WMMA flash attention, O projection, SwiGLU FFN in chunks of `FFN_CHUNK = 8352` patches),
    `mm.input_norm`, 2×2 `F.unfold`, `mm.patch_merger`, `mm.1` → tanh-GELU → `mm.2`, and
    `[IMG_BREAK]` row insertion between merged grid lines.
  - Supports stepped per-layer progress and cancellation (`rf_nemochonk_vision_progress_fn`) and
    per-stage tracing with optional teacher forcing (`rf_nemochonk_vision_trace_fn`).
- **Multimodal prefill and MTP catch-up (`src/rf_nemochonk_forward.h`, `src/rf_nemochonk_forward.c`):**
  `rf_nemochonk_forward_embd` feeds pre-computed `3072`-wide embedding rows into all 3 residual
  streams in passes of up to `max_tokens`. When the MTP drafter is enabled, it catches up any
  pending text tokens first, then runs `mtp_pass` directly on the image embedding rows (normed
  by `enorm`), keeping `q->mpos == q->position` without per-sequence embedding history memory.
- **Engine wiring (`src/rf_engine_nemochonk.c`):**
  Loads `e->o.mmproj` when provided, exposes `encode_image` and `prefill_chunks`, and sets
  `e->vision = true` / `e->vision_embd = 3072`. Nine vision symbols moved out of `KEPT` in
  `tools/exports.py` now that `rf_nemochonk_vision.c` calls them.

## Golden verification (`test_nemochonk_vision`, release, 2026-12-20)

Verified against both llama.cpp CPU golden dumps (`cpu-vision-exact` on 112×84 → 48 patches /
14 image tokens; `cpu-vision-resize` on 640×488 → 216 patches / 59 image tokens,
`image_max_tokens = 64`), plus stepped cancellation at layer 2 and MTP multimodal drafting:

- **Decoded RGB:** bit-for-bit identical to `rgb.bin` on both images.
- **Teacher-forced ViT (each layer and merger+projector fed llama.cpp's inputs):**
  - `exact`: `pre_ln` rel `7.09e-7`, worst `layer_out-19` rel `2.33e-3` (min cos `0.999999`),
    `projected_embd` rel `1.75e-3` (cos `0.999998`).
  - `resize`: `pre_ln` rel `6.28e-7`, worst `layer_out-29` rel `1.69e-3` (min cos `0.999999`),
    `projected_embd` rel `1.81e-3` (cos `0.999998`).
- **Free-running ViT + multimodal LLM + MTP:**
  - `exact`: worst `layer_out-29` rel `8.16e-3` (min cos `0.999976`), `projected_embd` rel
    `7.53e-3` (cos `0.999973`), LLM prefill KL `0.0233`, all 3 greedy tokens match
    (`1879, 6040, 11073` = `" The image shows"`).
  - `resize`: worst `layer_out-29` rel `0.0315` (min cos `0.999512`), `projected_embd` rel
    `0.112` (cos `0.993859`), LLM prefill KL `0.0365`, all 3 greedy tokens match
    (`1338, 1050, 45463` = `" (2 marks"`). Note: Pixtral's layer 29 has `ln2.weight` up to
    `11.69`, producing outlier activations up to `2.26e5` where small BF16-vs-f16 rounding
    differences across 30 layers scale patch RMS norms on a handful of patches while preserving
    direction (`cos > 0.9996`); teacher forcing confirms layer 29 itself matches to `1.69e-3`.
  - MTP drafter over the multimodal prompt produces the exact same greedy tokens as plain
    decoding on both dumps.

## Measured end-to-end (release, 2026-12-20)

Commands: `time_vis` (scratch timing harness linking `librifosh_gpu.a`) and `rifosh generate`
with `--mmproj`, `--image`, `--context 4096`, release preset, 2026-12-20.

| Image | Patches / tokens | llama.cpp encode | rifosh encode | llama.cpp prefill | rifosh prefill | Total TTFT |
|---|---|---|---|---|---|---|
| 640×488 (`test-640x488.jpg`) | 1656 / 431 | 486 ms | 613–617 ms | ~1.37 s | 546 ms (806 tok/s) | ~1.16 s (vs ~1.86 s) |
| 1540×1174 (cap 2116) | 8320 / 2119 | 3013 ms | **2669–2683 ms** | 6317 ms | **2394 ms** (889 tok/s) | **5.06 s** (vs 9.33 s, **1.84×**) |

Tuning note on `FFN_CHUNK` at 1540×1174 (`time_vis`, release, 2026-12-20):
- `FFN_CHUNK = 2048` (5 chunks, 128-patch tail): 3285 ms.
- `FFN_CHUNK = 4176` (2 chunks of 87×48): 2847 ms (-438 ms).
- `FFN_CHUNK = 8352` (1 pass at cap 2116, 2 passes at 1540² limit; ~513 MiB temporary scratch
  freed after encode): **2669–2683 ms** (-616 ms, beating llama.cpp's 3013 ms).

On `test-640x488.jpg`, `rifosh generate` produced:
`The image shows the front page of The New York Times from Monday, July 21, 1969, with the headline "MEN WALK ON MOON" announcing the Apollo 11 moon landing, featuring a photograph of astronauts`
(decode 32.6 tok/s).

## Next

Phase 4: Inkling 2 Mini (`inkling2v` ViT with CLS token, bilinear-interpolated learned
positions, non-interleaved 2D RoPE w/h, LayerNorm + bias, layer scale, erf-GELU, `-1` padding,
and multimodal prefill + DSpark features).

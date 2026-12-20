# Vision Phase 4: Inkling 2 Mini end-to-end (2026-12-20)

Implements Phase 4 of [the vision plan](2026-12-20-vision-plan.md): Inkling 2 Mini's
`inkling2v` vision encoder, multimodal embedding prefill bypassing `token_embd_norm`, DSpark
feature injection over image positions, engine wiring, and golden verification.

## What was built

- **`inkling2v` mmproj loader and ViT encoder (`src/rf_inkling_vision.h`, `src/rf_inkling_vision.c`):**
  - Validates the `clip` / `inkling2v` GGUF metadata (`clip.vision.projector_type = "inkling2v"`)
    and all 422 tensors via `rf_loader`, copying the 23 BF16/F32 ViT layer tensors, `v.pre_ln`,
    and projector weights (`mm.1`, `mm.2`) into one device buffer, converting `v.patch_embd.weight`
    (`3 × 20 × 20 = 1200 → 1280` padded) to BF16 on device, and keeping `v.position_embd.weight`
    (`32 × 32 × 1024` F32) and the pre-summed CLS vector (`v.class_embd +
    v.class_position_embd.weight`) on the host.
  - Runs `rf_image_prep(RF_IMAGE_PREP_INKLING)` (mean/std 0.5, right/bottom `-1` padding to a
    multiple of 40, Pillow bicubic resize only above the token cap; default 1024, clamped to the
    model limit 4096), `rf_vision_im2col_f16`, patch GEMM into rows `1..patches`, bilinear
    interpolation of the 32×32 learned position table matching `GGML_SCALE_MODE_BILINEAR`
    (`align_corners = false`, `pixel_offset = 0.5`), CLS prepend at row 0, `pre_ln` (LayerNorm +
    bias, `eps = 1e-5`), 23 ViT layers (LayerNorm + bias, Q/K/V BF16 GEMMs with bias,
    non-interleaved 2D RoPE `(pos_w, pos_h)` with CLS at `(0, 0)` and patches 1-indexed,
    non-causal WMMA flash attention at `d_head = 64`, O projection with bias, `rf_layer_scale_add`
    with `ls1`, LayerNorm2, erf-GELU FFN `1024 → 4096 → 1024` with bias and `ls2`), CLS drop,
    2×2 spatial merge (`rf_vision_merge_2x2_f16(..., channel_first = false)`), and bias-free
    erf-GELU MLP projector (`4096 → 4096 → 2304`).
  - Supports stepped per-layer progress/cancel (`rf_inkling_vision_progress_fn`) and per-stage
    tracing with optional teacher forcing (`rf_inkling_vision_trace_fn`).
  - Removes the last three Phase 2 vision symbols (`rf_layer_norm`, `rf_gelu_erf`,
    `rf_layer_scale_add`) from `KEPT` in `tools/exports.py`.
- **Multimodal prefill and DSpark features (`src/rf_inkling_forward.h`, `src/rf_inkling_forward.c`,
  `src/rf_inkling_spec.h`, `src/rf_inkling_spec.c`):**
  - `rf_inkling_forward_embd` feeds `2304`-wide image embedding rows into the forward pass
    without `token_embd_norm` (matching llama.cpp's `inkling2.cpp`), populating the 4 DSpark
    target feature streams (`feature_visits = {5, 23, 41, 48}`) identically to text tokens.
  - `rf_inkling_spec_embd` chunks image embeddings at `RF_INKLING_PREFILL_MAX` (2048) and
    injects each chunk's target features into the DSpark drafter (`rf_inkling_draft_inject`),
    matching llama.cpp's `common_speculative_impl_draft_dflash::process`.
- **Engine wiring (`src/rf_engine_inkling.c`):**
  - Loads `e->o.mmproj` when provided, exposes `encode_image` and `prefill_chunks`, and sets
    `e->vision = true` / `e->vision_embd = 2304`. `rf_chat_inkling.c` already emits Inkling's
    `<|content_image|>` message block for `image_url` parts in user and tool messages.

## Golden verification (`test_inkling_vision`, release, 2026-12-20)

Verified against two llama.cpp CPU golden dumps generated with `tools/golden.sh`
(`cpu-vision-exact` on `test-112x84.jpg` → padded `120×120`, 36 patches / 37 with CLS / 9 image
tokens; `cpu-vision-resize` on `test-640x488.jpg`, `--image-max-tokens 64` → 216 patches / 217
with CLS / 54 image tokens), plus stepped cancellation at layer 2 and DSpark multimodal
drafting:

- **Decoded RGB & preprocessed pixels:** `rgb.bin` bit-for-bit identical; `inp_raw` max abs diff
  `< 1e-6` on both dumps.
- **Teacher-forced ViT (every stage fed llama.cpp's inputs):**
  - `exact`: `patch_embd` `2.10e-6`, `embeddings` `1.00e-9`, `pre_ln` `0`, worst `layer_out-1`
    `8.90e-4` (min cos `1.000000`), `projected_embd` `1.68e-3` (cos `0.999999`).
  - `resize`: `patch_embd` `2.44e-6`, `embeddings` `3.58e-9`, `pre_ln` `1.62e-8`, worst
    `layer_out-8` `1.23e-3` (min cos `0.999999`), `projected_embd` `1.66e-3` (cos `0.999999`).
- **Free-running ViT + multimodal LLM + DSpark:**
  - `exact`: worst `layer_out-22` `4.07e-3` (min cos `0.999992`), `projected_embd` `7.95e-3`
    (cos `0.999968`), LLM prefill KL `7.81e-4`, all 3 greedy tokens match (`371, 150641, 151600`
    = `"The image shows"`).
  - `resize`: worst `layer_out-22` `6.27e-3` (min cos `0.999980`), `projected_embd` `7.27e-3`
    (cos `0.999974`), LLM prefill KL `2.66e-4`, all 3 greedy tokens match (`371, 150641, 151600`
    = `"The image shows"`).
  - DSpark feature injection over the multimodal prompt advances the drafter cleanly to the
    target position and produces valid draft blocks with identical greedy verification.

## Measured end-to-end (release, 2026-12-20)

Command: `build/release/src/rifosh generate Inkling-2-Mini-Q4_K_M.gguf --mmproj
mmproj-Inkling-2-Mini-BF16.gguf --image IMG [--image-max-tokens CAP] --context 8192 -n 4`
(first-run cold timings, release preset, 2026-12-20; llama.cpp baseline from
[vision plan section 2](2026-12-20-vision-plan.md#2-llamacpp-on-the-box-encoding-and-the-images-prefill)).

| Image | Patches / tokens | llama.cpp encode | rifosh encode | llama.cpp prefill | rifosh prompt (cold) | Total TTFT |
|---|---|---|---|---|---|---|
| 640×488 (`test-640x488.jpg`) | 833 / 208 | 168 ms | **73 ms** (**2.30×**) | 29 ms | 349 ms (237 tok, w/ DSpark) | 0.42 s |
| 1540×1174, cap 1024 | 3889 / 972 | 454 ms | **291 ms** (**1.56×**) | 566 ms | 752 ms (1003 tok, 1333 tok/s) | 1.04 s (vs 1.02 s) |
| 3080×2349, cap 4096 | 16061 / 4015 | 3416 ms | **1831 ms** (**1.87×**) | 4151 ms | **2513 ms** (4046 tok, 1610 tok/s) | **4.34 s** (vs 7.57 s, **1.74×**) |

Note: `rifosh generate` allocates the 4 GiB prefill arena lazily on the first prefill batch
(`> 8` tokens), which is included inside the cold prompt timing above. With `--draft` (DSpark) on
`1540×1174` (cap 1024, `-n 64`), encode took 290 ms, prompt 783 ms (1282 tok/s), and decode ran
at **50.6 tok/s** (19.8 ms/token), outputting:
`A vintage newspaper front page titled "The New York Times" with the headline "MEN WALK ON MOON" and a black-and-white photograph of an astronaut on the lunar surface.`

## Next

Phase 5: Qwen4 35B-A3B (`qwen3vl_merger` ViT with k-in-16 GEMM, two-frame patch conv with bias,
align-corners bilinear position interpolation, 2D M-RoPE, `post_ln`, 3D M-RoPE in LLM attention
and QSA indexer, PLE image token id `248056`, MTP + DFlash2 over image rows).

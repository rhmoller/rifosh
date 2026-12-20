# Vision support: requirements, measurements and plan (2026-12-20)

Still images in `rifosh serve` and `rifosh generate`, for the three models rifosh runs:
NemoChonk Nano first, then Inkling 2 Mini, then Qwen4 35B-A3B. Video and audio stay refused.

A first draft of this plan was written from the model cards and the tree. This entry checks it
against the projector files, llama.cpp's `mtmd` source and timings on the box, and corrects it
where those disagree (section 7 lists what changed). Nothing of rifosh's vision is built yet.

Settled scope and choices:

- **Modality:** still images only: `image_url` parts with base64 `data:` URIs in `serve`,
  `--image FILE` in `generate`. Remote `http(s)://` URLs are refused (no outbound
  connections from the server).
- **Image decoder:** Wuffs, vendored at the version llama.cpp pins, behind its
  stb-compatible call. The draft chose stb_image to match llama.cpp's pixels. llama.cpp
  moved to Wuffs on 2026-12-12, and stb's JPEG output differs from Wuffs' (section 4).
- **Order:** 1. NemoChonk Nano (`pixtral`), 2. Inkling 2 Mini (`inkling2v`), 3. Qwen4
  (`qwen3vl_merger`).

## How it was measured

- llama.cpp `80ca635e1` (2026-12-17, the NemoChonk commit) in `~/code/3rdparty/llama.cpp`,
  its `build-hip`. rifosh `be66338`, release preset. 2026-12-20, nothing else on the GPU.
- Projector files:
  - `~/models/nemochonk/mmproj/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` (3375478080
    bytes, from `lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF`)
  - `~/models/qwen4-35b-a3b/mmproj/mmproj-Qwen4-35B-A3B-BF16.gguf` (902821984 bytes, from
    `lmstudio-community/Qwen4-35B-A3B-GGUF`; ggml-org's repo now has only a Q8_0 mmproj)
  - `~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/mmproj-Inkling-2-Mini-BF16.gguf`
    (641805888 bytes, already on disk)
- Metadata and tensor tables read with gguf-py (`uv run --with numpy --with pyyaml`, `GGUFReader`).
- Images: llama.cpp's `tools/mtmd/test-1.jpeg` (640x488) and the same image scaled with
  ImageMagick to 1540x1174 and 3080x2349 (JPEG q92, 4:2:0).
- Timings: `llama-mtmd-cli -m MODEL --mmproj MMPROJ --image IMG -p "Describe the image in
  one sentence." -n 4 --temp 0 -ngl 99 -c 16384 -lv 4` (Inkling also `--jinja`), read
  from its `mtmd batch encoding done in` and `image decoded (batch i/n) in` lines. One run
  each, after the model's own warmup.

## 1. The three projectors, as the files say

| | NemoChonk Nano | Inkling 2 Mini | Qwen4 35B-A3B |
|---|---|---|---|
| `clip.projector_type` | `pixtral` | `inkling2v` | `qwen3vl_merger` |
| File (BF16 + small F32) | **3.144 GiB** | **0.598 GiB** | **0.841 GiB** |
| ViT layers / width / heads / head dim | 30 / 2048 / 16 / 128 | 23 / 1024 / 16 / 64 | 27 / 1152 / 16 / **72** |
| FFN | SwiGLU, 6144, no bias | GELU (erf), 4096, bias | GELU (tanh), 4304, bias |
| Norm | RMSNorm, eps 1e-5 | LayerNorm + bias, eps 1e-5 | LayerNorm + bias, eps 1e-6 |
| Extras | `pre_ln` (RMS) | CLS token, `pre_ln`, layer scale `ls1`/`ls2` | fused QKV, `post_ln` |
| Patch embedding | 14x14 conv, F32, no bias | 20x20 conv, F32, no bias | two 16x16 convs (temporal 2, the image twice), F32, bias |
| Position in the ViT | 2D RoPE (h then w, interleaved freqs) | learned 32x32 table, bilinear + 2D RoPE (w then h; CLS at 0, patches from 1) | learned 48x48 table, bilinear align-corners + 2D M-RoPE |
| Merge and projector | RMSNorm, 2x2 unfold, `patch_merger` 8192→2048, MLP 2048→3072→3072 (tanh GELU, no bias) | 2x2 merge, MLP 4096→4096→2304 (erf GELU, no bias) | 2x2 merge, MLP 4608→4608→2048 (GELU, bias) |
| Pixel mean / std | CLIP's (0.481, 0.458, 0.408) / (0.269, 0.261, 0.276) | 0.5 / 0.5 | 0.5 / 0.5 |
| Resize | longest edge ≤ 1540 (round half to even), sides up to multiples of 28, OpenCV bicubic **on floats** (no 8-bit rounding) | none: pad right and bottom to multiples of 40 with -1 after normalizing; resized only above the cap | smart resize, bicubic, round half to even, multiples of 32 |
| Merged tokens: llama.cpp default cap / model's own limit | 2116 / 3025 | 1024 / 4096 | 2116 / 16384 |
| What the LLM sees | w·h rows with an `[IMG_BREAK]` row after each line but the last, then text `[IMG_END]` | role token, `<\|content_image\|>`, the image in place of `<\|unused_200054\|>`, `<\|end_message\|>`: an image is its own message block | `<\|vision_start\|>`, w·h rows, `<\|vision_end\|>` |
| Positions in the LLM | none (NoPE) | sequential, 1D relative bias | M-RoPE: t = p0, y = p0 + row, x = p0 + col; text after it resumes at p0 + max(w, h) |

Sources: the GGUFs; `tools/mtmd/models/{pixtral,inkling2v,qwen3vl}.cpp`, `mtmd-model.cpp`,
`mtmd-image.cpp`, `mtmd-subcontext.cpp`, `mtmd.cpp` (`mtmd_image_tokens_get_decoder_pos`,
`_get_n_pos`); Mistral's `params.json` (`vision_encoder`) and the HF `config.json` files.

The chat templates in the GGUFs agree: NemoChonk and Inkling allow images in user and tool
messages (a tool result with a screenshot matters to coding agents). Qwen4's allows them anywhere.

## 2. llama.cpp on the box: encoding and the image's prefill

| Model | Image | Patches | Image tokens | Encode | Image prefill (LLM) |
|---|---|---|---|---|---|
| NemoChonk | 640x488 | 1656 | 431 | 486 ms | (in a 1.86 s prompt) |
| NemoChonk | 1540x1174, cap 2116 | 8320 | 2119 | 3013 ms | 6317 ms |
| NemoChonk | 3080x2349, cap 3025 | 9240 | 2351 | 3391 ms | 6462 ms |
| Inkling | 640x488 | 833 | 208 | 168 ms | 29 ms |
| Inkling | 1540x1174, cap 1024 | 3889 | 972 | 454 ms | 566 ms |
| Inkling | 3080x2349, cap 4096 | 16061 | 4015 | 3416 ms | 4151 ms |
| Qwen4 | 640x488 | 1200 | 300 | 148 ms | 115 ms |
| Qwen4 | 1540x1174, cap 2116 | 7104 | 1776 | 945 ms | 1369 ms |
| Qwen4 | 3080x2349, cap 2116 | 8320 | 2080 | 1195 ms | 1757 ms |
| Qwen4 | 3080x2349, cap 4096 | 16060 | 4015 | 3370 ms | 3116 ms |

The draft guessed "tens of milliseconds" for the encoder. It is 0.15–3.4 s, as long as the
image's prefill or longer.

Counted work per image, against the measured encode time (`2·P·L·(4d² + k·d·f)` for the
linear layers, k = 3 for SwiGLU and 2 for GELU, plus the projector; `4·P²·d·L` for
attention):

| Model | Image | Linear TFLOP | Attention TFLOP | Attention share | llama.cpp TFLOP/s |
|---|---|---|---|---|---|
| NemoChonk | 1540, cap 2116 | 27.4 | 17.0 | 38% | 14.7 |
| NemoChonk | 1540x1540, the model's limit | 39.8 | 36.0 | 47% | (not run) |
| Inkling | cap 4096 | 9.5 | 24.3 | 72% | 9.9 |
| Qwen4 | cap 2116 | 7.0 | 8.6 | 55% | 13.0 |
| Qwen4 | cap 4096 | 13.5 | 32.1 | 70% | 13.5 |

At large images attention is most of the work, because every patch attends to every other.
A non-causal flash attention on the matrix instructions is the encoder kernel that decides
its speed. A score matrix in memory is not an option either: NemoChonk at 12100 patches would
need 16 · 12100² · 4 B = 9.4 GB a layer.

llama.cpp's ROCm backend runs the pixtral merger's `IM2COL` (F32) on the CPU ("unsupported
operators" warning). That costs it little.

## 3. rifosh's GEMM on the encoders' shapes

A scratch program (not in the tree) linked against the release build's `librifosh_gpu.a` ran
`rf_gemm_bf16` (f16 inputs, WMMA, f32 sums, one split) over each encoder's linear layers:
the Q, K, V and O products and the FFN, all layers, back to back. It reused one weight
buffer, the second of two runs, timed with hipEvents.

| Model | Patches | Linear layers | TFLOP/s |
|---|---|---|---|
| NemoChonk | 1656 / 8320 / 12100 | 344 / 1484 / 2189 ms | 15.8 / 18.3 / 18.1 |
| Inkling | 833 / 3889 / 16061 | 28 / 121 / 488 ms | 17.2 / 18.5 / 19.1 |
| Qwen4 (k padded to 1280 and 4352) | 1200 / 7104 / 16060 | 47 / 269 / 547 ms | 22.7 / 23.4 / 26.1 |

- The kernel exists and is fast enough for NemoChonk and Inkling. It needs k to be a multiple
  of 256 (`launch_gemm`), and Qwen4's ViT has k = 1152 and 4304, so Qwen4 needs a variant that
  takes k in steps of 16 (or weights padded at load).
- Estimate for NemoChonk at 1540x1174 *(guess)*: linear 1.48 s (measured above) plus
  attention at ~15 TFLOP/s ~1.1 s gives an encode of ~2.6 s. rifosh's text prefill of 2048
  tokens runs at 894 tok/s ([prefill](2026-12-18-nemochonk-prefill.md)), so the 2119 image
  tokens take ~2.4 s. That makes ~5 s to the first token against llama.cpp's 9.3 s, with
  the encoder half of it. At the model's 1540x1540 limit: ~4.6 s encode and ~3.6 s prefill
  *(guess)*.
- The patch embedding is a GEMM too: k = 3·14·14 = 588 (NemoChonk), 1200 (Inkling), 2·768
  (Qwen4). None of these is a multiple of 256, so pad or im2col into a padded buffer.
- Attention head dims are 128, 64 and 72. 72 is not a multiple of 16, so Qwen4's attention
  pads to 80 on WMMA.

## 4. Decoding: stb_image against Wuffs

A scratch C program decoded the same files with stb_image 2.30 (`~/code/3rdparty/stb`,
`STBI_NO_STDIO`, 3 channels) and with llama.cpp's `vendor/wuffs`
(`wuffs_image_load_rgb_from_memory`, Wuffs 0.4.0-alpha.12+4048.20261020), gcc -O2, and
compared the RGB bytes:

| File | Bytes that differ | Max difference | stb | Wuffs |
|---|---|---|---|---|
| 640x488 JPEG 4:2:0 q92 | 5.04% | 3 | 2.4 ms | 1.2 ms |
| 640x488 JPEG 4:4:4 q95 | 1.00% | 3 | 2.6 ms | 1.0 ms |
| 640x488 JPEG 4:2:2 q90 | 5.91% | 4 | 2.0 ms | 1.0 ms |
| 1540x1174 JPEG 4:2:0 | 2.78% | 3 | 9.6 ms | 6.7 ms |
| 1540x1174 progressive JPEG 4:2:0 | 3.62% | 3 | 16.2 ms | 13.5 ms |
| 3080x2349 JPEG 4:2:0 | 1.14% | 3 | 32.0 ms | 23.0 ms |
| 1540x1174 PNG, 640x488 GIF and BMP | 0 | 0 | | |

- Lossless formats match exactly. JPEG does not: stb's IDCT and chroma upsampling are not
  Wuffs'. With stb, a golden comparison from a JPEG would start from different pixels.
- Wuffs is faster (1.2–2.5x on JPEG) and memory-safe by construction (it is generated from
  a bounds-checked language), which suits bytes from the network.
- The cost: one 2 MB C file. Compiling it took 3.5 s (clang -O2), 6.0 s (gcc -O2), 7.7 s
  (MSan) and 13.7 s (ASan+UBSan). It builds as C23 too.
- Under MSan and TSan it ran clean. Under clang's UBSan it fails `-fsanitize=function` on
  every JPEG, 4 reports a file: Wuffs calls its decoders through `void *` function
  pointers. Its target gets `-fno-sanitize=function` and keeps the rest of UBSan.
- llama.cpp drops alpha (asks for 4 channels and keeps RGB) rather than premultiplying.
  rifosh should do the same. Neither applies EXIF orientation.

## 5. Smaller questions the draft left open, settled from llama.cpp

- **Qwen4's PLE on image positions:** `llm_graph_input_qwen4exp_ple::set_input` hashes the
  GGUF's `qwen4exp.ple.image_token_id`, falling back to the EOS. Our Q4_K_M file has the key:
  248056 (`<|image_pad|>`). The predecessors of a token after an image are image tokens too
  (248056), and in the KV cells (`llama-kv-cache.cpp`, `ext.tok = ple_embd_token`). rifosh's
  loader reads `ple.eos_token_id` today and must read this key as well.
- **Qwen4's QSA pooled keys:** each new block's pooled key is roped at the M-RoPE position
  (all 4 parts) of its first member, while blocks are grouped in cache order
  (`qwen4exp.cpp` `new_pool_pos`). The KV slot and the rope position are two separate numbers
  from the first image on.
- **NemoChonk's MTP over images:** `build_mtp` takes the batch's embedding row in place of
  the token embedding (`ubatch.token ? get_rows(tok_embd) : embd`), so the drafter sees the
  projected image row, normed by `enorm`. `common/speculative.cpp` gives a drafter of a
  different width zero rows. Qwen4's MTP (2048) and Inkling's DSpark (2304) have the width
  of their image rows.
- **`[IMG_BREAK]`:** the mmproj carries the LLM's row 12 at full precision
  (`v.token_embd.img_break`, F32). Against the Q8_0 row in our model file: cosine 0.99998,
  0.58% RMS apart. To match llama.cpp the encoder writes the mmproj's row into its output.
  There is no `[IMG]` token in llama.cpp's sequence: the image rows take those places.
- **Non-causal LLM attention over the image:** not used by any of the three
  (`mtmd_decode_use_non_causal`: Gemma, SenseNova and DeepSeek only).
- **Image identity:** llama.cpp names an image by the SHA-256 of its file bytes
  (`mtmd-helper.cpp`), as this plan does.
- **Golden dumps:** `mtmd_context_params` has `cb_eval`, so `tools/golden/rf_golden_dump`
  can dump the ViT's intermediates as it dumps the LLM's. `llama-mtmd-debug` takes only
  synthetic images. Two things move the CPU backend's numbers off an f32 or f16 encoder:
  `ggml_vec_gelu_f32` reads tanh-GELU from an f16 table (`GGML_GELU_FP16`), and BF16 weights
  make it round activations to bf16 before each product. The tolerance is set as it was for
  the LLM's input quantization, not loosened later.

## 6. Requests and memory

- **Body size:** base64 adds a third. A 2560x1440 photo as PNG is 2.97 MB, 3.96 MB in base64.
  A 1540 px JPEG is 0.35–0.40 MB, about 0.5 MB in base64. `MAX_BODY` (32 MiB) holds ~8 such
  PNG screenshots. An agent resends the whole history with every turn, so a long session hits
  that. Make it a `serve` option.
- **Device memory** *(counted, not measured)*: the projector's weights (3.14 / 0.60 /
  0.84 GiB) and the encoder's activations. At NemoChonk's limit (12100 patches): the
  residual in f32 99 MB, Q/K/V in f16 150 MB, the FFN's gate and up in f32 595 MB. Doing the
  FFN in row chunks keeps that near 0.3 GB. Inkling at 16061 patches: FFN 263 MB.
- **An embedding cache** (SHA-256 → projected rows) lets a request whose text changed before
  the image skip the encoder, though its KV prefix is gone. One NemoChonk image at the limit
  is 3079 · 3072 · 4 B = 38 MB in f32. A few such slots cost little.

## 7. What changed from the first draft

| Draft | Now |
|---|---|
| stb_image gives llama.cpp's pixels bit for bit | llama.cpp decodes with Wuffs since 2026-12-12. stb differs on 1–6% of JPEG bytes (by up to 4). Vendor Wuffs. |
| NemoChonk mmproj 3.34–3.38 GiB | 3.144 GiB (3.38 GB). Inkling's 0.598 GiB, not 0.8–1.2. Qwen4's 0.841 GiB. |
| ViT encoding takes tens of ms | 0.15–3.4 s in llama.cpp; ~2.6 s estimated for rifosh on NemoChonk's 1540 px images. Encoder speed is first-class work. |
| 256–1500 patches an image | 830–16000, depending on the cap |
| NemoChonk: `[IMG_BREAK]` and `[IMG_END]` stay text tokens | `[IMG_BREAK]` rows come out of the encoder (the mmproj's F32 row); only `[IMG_END]` is text |
| Matching resize via stb | NemoChonk's resize is OpenCV bicubic on floats (llama.cpp's `resize_bicubic_opencv`, ~60 lines to port), with CLIP mean/std |
| Inkling ViT: LayerNorm, GELU | also a CLS token, learned positions bilinear-interpolated, 2D RoPE, layer scale; no resize, -1 padding |
| Qwen4 PLE on images: verify | settled: `ple.image_token_id` = 248056 |
| New modules `vision` and `kernels_vision` | each encoder lives in its model's module (`rf_nemochonk_vision.c` already matches `rf_nemochonk*`), image decoding and the shared ViT launchers in `core`, kernels in shared `kernels/`. No change to `tools/layers.py`. |
| Existing GEMM covers the ViT | covers NemoChonk and Inkling; Qwen4 needs k in steps of 16 |

## 8. The plan

### Phase 0: golden references (NemoChonk first)
1. `rf_golden_dump` learns `--mmproj` and `--image`: through `mtmd` it dumps the decoded RGB
   bytes, the preprocessed float image, each ViT layer's output (`cb_eval`), the projected
   rows, then the multimodal prefill's logits and greedy tokens. CPU backend, as for the LLM.
   `--image-max-tokens` is always given, so the cap is not left to llama.cpp's default.
2. Two images per model: one that needs no resize and one that does (above the cap and not
   a multiple of the patch grid).

### Phase 1: plumbing, tested on the toy model
1. `third_party/wuffs/` as its own static target: `-w`, no clang-tidy, no `-fanalyzer`,
   `-fno-sanitize=function`, left out of cppcheck, coverage, `tools/mutate.py` and
   `tools/exports.py` (hidden visibility, as llama.cpp builds it). Only the modules llama.cpp
   enables, WebP refused. Its size is checked before decoding: the image's dimensions
   (`stbi_info_from_memory`) against a pixel cap before any allocation.
2. In `core`: base64, SHA-256 (test vectors), `rf_image` (decode, the three models' resizes
   and normalizations as plain functions with `RF_PROPERTY` tests). Fuzz targets for base64
   and the image decoder.
3. Config and CLI: `mmproj =` in `models.conf`, `--mmproj`, `--image` (generate),
   `--image-max-tokens`, `--max-body`.
4. The engine contract: prefill takes a run of chunks, text ids or rows of embeddings (with
   a grid, for Qwen4's positions). In the server's token arrays an image's positions get
   negative ids that no real token has. A side table holds the image's SHA-256 and span, and
   prefix matching compares those too, so two images of one size never match. Each family
   maps a negative id to what it needs: Qwen4's PLE takes 248056 there.
5. Encoding runs in steps between which the server answers `GET`s, checks for a closed
   client and sends `: encode i/n` progress, as prefill does in chunks of 2048 today.

### Phase 2: encoder kernels (shared, each with a `tests/gpu/` test on awkward sizes)
1. Non-causal flash attention on WMMA, head dims 128 and 64 first (72 padded to 80 for
   Qwen4). It sets the encoder's speed (section 2). The causal prefill kernel from
   [NemoChonk's attention](2026-12-18-nemochonk-attention.md) is where to start.
2. `rf_gemm_bf16` with an optional bias and with f16 output where the next step wants f16.
   Patch embedding via a padded im2col.
3. RMSNorm (exists), LayerNorm with bias, tanh-GELU, erf-GELU, SwiGLU, layer scale.
4. 2D RoPE with (first-half positions, second-half positions, interleaved frequencies or
   not): one kernel for pixtral's and Inkling's.
5. Measure: `tools/bench.sh` gains an encoder bench at each model's largest image. The
   target is llama.cpp's encode time in section 2.

### Phase 3: NemoChonk Nano
1. Loader for the `pixtral` mmproj (fuzz target on the GGUF reader as it exists), the 30-layer
   ViT, RMSNorm, merger and projector, `[IMG_BREAK]` rows. Checked against the golden dump
   layer by layer.
2. Embedding rows into `rf_nemochonk_forward.c`: `embed`/`embed_rows` take rows instead of
   token ids, copied to the 3 streams. The MTP drafter's catch-up takes the same rows as `e`.
3. `rf_chat_nemochonk.c`: `[IMG]` where the template writes it becomes the image span then
   `[IMG_END]`. In user and tool messages.

### Phase 4: Inkling 2 Mini
1. The `inkling2v` ViT (CLS, interpolated positions, 2D RoPE w/h, LayerNorm, layer scale,
   erf GELU), -1 padding.
2. Rows into `rf_inkling_forward.c` without `token_embd_norm`; DSpark's features over them.
3. `rf_chat_inkling.c`: the image's own message block.

### Phase 5: Qwen4 35B-A3B
1. A GEMM for k in steps of 16, the two-frame patch embedding with bias, positions
   interpolated with align-corners, 2D M-RoPE in the ViT, `post_ln`, the merger.
2. 3D interleaved M-RoPE (`[11, 11, 10]`) in attention and the QSA indexer; a rope position
   kept apart from the KV slot through snapshots and clones; pooled keys at their first
   member's 3D position; PLE ids 248056 on image positions.
3. MTP and DFlash2 catch-up over the rows; `rf_chat_qwen4.c`.

## Verification

- `tools/check.sh` (commit tier) on every phase's final state.
- Each kernel: a CPU reference on awkward sizes. Each byte parser: a fuzz target and corpus.
- Each model, against llama.cpp: preprocessed pixels (exact), projected rows and multimodal
  prefill logits (to a stated tolerance, see section 5), greedy tokens.
- Toy server tests: `image_url` parsing, malformed and oversized images, no mmproj (400),
  a cache hit on the same image, a miss on a different image of the same size.

## Open questions

- **Default caps:** llama.cpp's (2116 / 1024 / 2116 merged tokens) or the models' own
  (3025 / 4096 / 16384)? The draft proposes llama.cpp's by default and `--image-max-tokens`
  to raise them. Qwen4's 16384 would be ~65000 patches, minutes of attention, so it needs a
  cap whatever is chosen.
- **The encoder's attention speed** is a guess (~15 TFLOP/s). It is the largest part at
  large images and decides whether rifosh's encode beats llama.cpp's by much.
- **Inkling's DSpark over image positions:** llama.cpp's path for it is not read yet.
- **EXIF orientation:** neither llama.cpp nor this plan applies it. A phone photo arrives
  sideways in both.

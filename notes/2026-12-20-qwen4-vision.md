# Vision Phase 5: Qwen4 35B-A3B (`qwen3vl_merger`) (2026-12-20)

Completes the five-phase vision plan ([plan](2026-12-20-vision-plan.md)): Qwen4 35B-A3B now
loads its 0.84 GiB `qwen3vl_merger` BF16 mmproj, encodes still images on the GPU with stepped
cancellation, and runs multimodal prefill with 3D interleaved M-RoPE, QSA pooled-key M-RoPE,
PLE image token `248056`, and MTP / DFlash2 drafting.

## What was built

1. **k-in-16 BF16 WMMA GEMM (`src/kernels/gemm.hip`, `src/kernels/prim/wmma_blocks.h`)**
   - Extended `rf_gemm_bf16` to accept any `k > 0` with `k % 16 == 0` via a dedicated
     `gemm_bf16_k16_kernel` path (leaving `k % 256 == 0` on the existing `gemm_kernel<bf16_block>`
     untouched). Qwen4's ViT uses `k = 768` (patch), `1152` (dim), and `4304` (FFN down) with
     zero weight padding.
   - Tested in `tests/gpu/test_gemm.c` (`k = 16, 48, 240, 272, 1152, 4304` with bias, `y16`,
     and splits); verified zero scratch via `kernels.no_scratch`.

2. **Qwen4 ViT ops & encoder (`src/kernels/vision_ops.hip`, `src/rf_qwen4_vision.[ch]`)**
   - `rf_vision_im2col_2x2_f16`: extracts 16×16 RGB patches directly in Qwen3-VL's 2×2
     spatial-block order (`((ty * pw + tx) * 2 + dy) * 2 + dx`), matching `qwen3vl.cpp` so
     no post-ViT spatial merge permutation is needed.
   - `rf_vision_qkv_rope_pad_f16` & `rf_vision_unpad_f16`: unpacks fused QKV `[P, 3*1152]`,
     applies 2D NeoX vision M-RoPE (`GGML_ROPE_TYPE_VISION`, quarters `[row, col, row, col]`),
     and pads `d_head = 72` to `80` (with zero padding in Q/K/V) for `rf_vision_attention`
     (`scale = 1/sqrt(72)`), then unpads `80 -> 72`. Tested in `tests/gpu/test_vision_ops.c`.
   - `rf_qwen4_vision_load`: bumps `RF_LOADER_HOST` to 3 to keep `v.patch_embd.weight`,
     `v.patch_embd.weight.1`, and `v.position_embd.weight` off raw device copies; sums the two
     temporal-2 F32 patch conv weights into BF16 `[1152 × 768]` and keeps the 48×48 position
     table on host for align-corners bilinear interpolation in 2×2 order.
   - 27-layer ViT (LayerNorm + bias, fused QKV + 2D M-RoPE + flash attention, tanh-GELU FFN,
     `post_ln`, direct reshape into 4608→4608→2048 tanh-GELU projector) with per-layer
     progress/cancel and trace/teacher-forcing hooks.

3. **3D interleaved M-RoPE, decoupled `rope_pos`, PLE image token, drafters (`src/kernels/qwen4_attention.hip`, `src/rf_qwen4*.[ch]`, `src/rf_engine_qwen4.c`)**
   - `rf_qwen4_mrope` + optional `mpos` in `rf_qwen4_attention_prep_args`: 3D interleaved
     M-RoPE (`GGML_ROPE_TYPE_IMROPE`, `sections = [11, 11, 10]`, `t = p0`, `y = p0 + i/w`,
     `x = p0 + i%w`). Verified against CPU reference in `tests/gpu/test_qwen4_ops.c`.
   - Decoupled `rope_pos` from KV slot `pos` across snapshots, restore, clone, and rewind;
     tracks per-slot `slot_mpos` so QSA pooled keys are roped at each 4-token block's first
     member 3D position.
   - Loads `qwen4exp.ple.image_token_id` (`248056`) so PLE n-gram rows on image chunks and
     post-image predecessors match llama.cpp bit-for-bit.
   - Added `rf_qwen4_forward_embd` with immediate MTP catch-up over image embedding rows and
     DFlash2 `t`-position injection (`pos_step = 0`), wired into `rf_engine_qwen4.c`.

## Verification (`test_qwen4_vision`, release preset, 2026-12-20)

Golden dumps from `build/golden/rf_golden_dump` (llama.cpp `v1.2.0-76-g80ca635e13fe`, CPU):
- `cpu-vision-exact`: `test-256x192.jpg` (`256×192`, no resize, 48 image tokens, `grid 8×6`,
  `n_pos = 8`, prompt `"What kind of document is shown in this image? Reply in one short sentence."`).
- `cpu-vision-resize`: `test-640x488.jpg` (`--image-max-tokens 64` → `288×192`, 54 image
  tokens, `grid 9×6`, `n_pos = 9`, prompt `"Describe the image briefly."`).

| Metric | `exact` (256×192) | `resize` (640×488 → 288×192) |
|---|---|---|
| `rgb.bin` / `inp_raw` | exact / `< 1e-6` | exact / `< 1e-6` |
| ViT teacher-forced (`patch_bias` / `inp_pos_emb`) | `9.97e-4` / `4.62e-9` | `9.94e-4` / `4.81e-9` |
| ViT teacher-forced (worst layer / `post_ln` / `projected`) | `1.40e-3` / `2.52e-7` / `1.54e-3` (cos `0.999999`) | `1.47e-3` / `2.99e-7` / `1.56e-3` (cos `0.999999`) |
| ViT free-running (`projected`) | `1.62e-2` (cos `0.999869`) | `2.25e-2` (cos `0.999748`) |
| LLM M-RoPE/PLE (`ple_embd` / `Qcur-3` / `Kcur-3`, forced `l_last-2`) | `0` / `1.12e-6` / `1.40e-6` | `0` / `1.44e-4` / `1.39e-4` |
| LLM prefill KL vs CPU / greedy tokens (3 steps) | `0.0299` / 3/3 exact | `0.332` / 3/3 exact |
| Snapshot save/restore + MTP drafting | pass (bit-identical) | pass (bit-identical) |

Note on Qwen4 free-running KL: Qwen4 35B-A3B's 256-expert MoE + 4-stream hyper-connections
amplify rounding noise across 40 layers (llama.cpp's own `--ngl 99` GPU vs `--ngl 0` CPU run
has `KL = 0.238`, `max|d| = 6.49`, `result_norm` rel `0.557` on the 31-token vision prompt).
Exact op equivalence is therefore verified via `ple_embd` (`0`), `Qcur-3`/`Kcur-3`
(`1e-6`–`1.4e-4`), and full 3-step greedy token agreement.

## Performance (`rifosh generate`, release preset, 2026-12-20)

Command: `build/release/src/rifosh generate ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf -p "Describe the image in one sentence." --mmproj ~/models/qwen4-35b-a3b/mmproj/mmproj-Qwen4-35B-A3B-BF16.gguf --image IMG --image-max-tokens CAP -n 4`
against llama.cpp (`80ca635e1`, `build-hip`) numbers from [vision plan](2026-12-20-vision-plan.md).

| Image | Patches / Tokens | rifosh Encode | llama.cpp Encode | Encode Speedup | rifosh Prompt | llama.cpp Img Prefill | Total TTFT (rifosh vs llama.cpp) |
|---|---|---|---|---|---|---|---|
| 640×488 (cap 2116) | 1200 / 300 | **91 ms** | 148 ms | **1.63×** | 229 ms | 115 ms | 0.32 s |
| 1540×1174 (cap 2116) | 7104 / 1776 | **735 ms** | 945 ms | **1.29×** | **867 ms** | 1369 ms | **1.60 s vs 2.31 s (1.44×)** |
| 3080×2349 (cap 2116) | 8320 / 2080 | **944 ms** | 1195 ms | **1.27×** | **1077 ms** | 1757 ms | **2.02 s vs 2.95 s (1.46×)** |
| 3080×2349 (cap 4096) | 16060 / 4015 | **2452 ms** | 3370 ms | **1.37×** | **2007 ms** | 3116 ms | **4.46 s vs 6.49 s (1.45×)** |

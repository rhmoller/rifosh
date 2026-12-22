# Muse Glimmer 1.5 30B: full implementation, DFlash-2, ATEM chat, and ViT-G/14 vision

Date: 2026-12-22. Branch: `muse-glimmer` (off `ed48eb9`). Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151, 116.9 GiB GTT).

## What was built

Full end-to-end support for Meta's **Muse Glimmer 1.5** (`general.architecture = "muse-glimmer"`, 30B dense multimodal LLM) with its 5-layer **DFlash-2** block-diffusion speculative drafter, **ATEM** chat/reasoning/XML tool-call protocol + constrained decoding, and 50-layer **ViT-G/14** sparse-window vision encoder:

1. **Shared dense GPU kernels** (`src/rf_dense_ops.h`, `src/kernels/gemm_dense.hip`, `tests/gpu/test_dense_ops.c`):
   - `rf_matvec_nvfp4_segments`: 1-wave-per-row (32 lanes/row, 8 consecutive 36-byte blocks = 288 contiguous bytes/iter), branchless FP16 UE4M3 + `plus_1024` nibble decode, exact f32 accumulation. Optimizing from 8 lanes/row (4 disjoint rows/wave) to 32 lanes/row jumped FFN decode bandwidth from `160.51` to `216.97–220.60 GB/s` (+37%) and plain 30B decode from `10.34` to `13.78 tok/s` (`72.59 ms/tok`, ~`225 GB/s` effective model bandwidth).
   - `rf_gemm_wmma16_segments`: bit-invariant 1-tile WMMA16 (`T = 1..16`, `0 / 202048` bit diffs `T=6` vs `T=1`) supporting `Q4_K`, `Q6_K`, `Q8_0`, `NVFP4`, and `BF16` weights with per-tensor `.scale` and optional `row_ids` (used by the pruned 40K DFlash-2 draft head).
   - `rf_gemm_nvfp4_segments` (3-tile WMMA48 prefill) and `rf_gemm_swiglu` (fused gate+up+SiLU WMMA16/WMMA48).
   - Zero scratch across all kernels (`kernels.no_scratch` passes).

2. **Muse Glimmer trunk, DFlash-2 drafter, and custom ops** (`src/rf_muse*.{h,c}`, `src/kernels/muse_ops.hip`, `src/kernels/muse_attention.hip`, `tests/gpu/test_muse_ops.c`, `tests/model/test_muse_golden.c`):
   - 52-layer hybrid trunk (`H = 6656`, `FF = 16896`, `32Q / 2KV` 16:1 GQA, `d = 128`, 39 SWA layers with `window = 2048` & NORM RoPE `theta = 10000` + 13 Global NoPE layers every 4th layer starting at 3, per-head QK RMSNorm `1e-5`, sigmoid attention gate, post-norm `1e-8`, logit scale `1/sqrt(26)` + softcap `20.0`, `V = 202048`).
   - Zero-scratch WMMA Shared-KV Split-K 16:1 GQA (`rf_muse_gqa_decode`, bit-invariant `T = 1..16`, `0.095 ms` at 4K `T=16`), scalar f32 reference GQA (`rf_muse_gqa_decode_f32`), and causal WMMA flash prefill (`rf_muse_gqa_prefill`).
   - SWA ring capacity set to `MUSE_SWA_RING = 2048 + 512 = 2560` (and `MUSE_DFLASH_RING = 2560`) so 512-token prefill chunks never overwrite ring slots still needed by earlier tokens in the same chunk.
   - 5-layer DFlash-2 drafter (`dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, 1.75 GiB) with deferred trunk-feature injection (`df_pending`), 4:1 non-causal GQA + NeoX RoPE, `32768 + dynamic active` pruned 40K draft head (`row_ids`), and `cheap_verify = true` (`N = 15`, `p_min = 0.0`).
   - Grow-on-demand Global KV caches (4096 doubling up to `max_context`), zero-copy speculative rewind, 4 snapshots per sequence, and proportional `[0..pos)` clone.

3. **ATEM chat, JSON/XML constraints, ViT-G/14 vision, and server** (`src/rf_chat_muse.c`, `src/rf_chat_constraint.c`, `src/rf_image.c`, `src/rf_muse_vision.{h,c}`, `src/kernels/vision_attention.hip`, `src/rf_engine_muse.{h,c}`, `tests/data/chat_muse.json`, `tests/model/suite_muse.c`, `tests/model/test_muse_vision.c`, `tests/model/test_server.py`):
   - Byte-exact ATEM Jinja2 prompt rendering (15 golden test cases in `chat_muse.json`), streaming & non-streaming `<|header_start|>self/user/<tool><|header_end|>` and `<atem:function_calls><atem:invoke><atem:parameter>` parser, plus strict JSON-Schema and ATEM `tool_choice` logit masking.
   - 50-layer ViT-G/14 vision encoder (`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`, 3.59 GiB): Pillow fixed-point Lanczos-3 resize (`RF_IMAGE_PREP_MUSE`), summed Conv3d temporal patches (`pt=2`), non-align-corners bilinear position embedding interpolation, `32×32` sparse window permutation (`rf_muse_gather_rows`) + `dim=96` flash attention (`vision_attention.hip`, existing `dim=64/80/128` kernel hashes unchanged), and native BF16 WMMA on `ffn_down`/`mm_1`/`mm_2` (layer 49 reaches `max_abs = 195,437`).

## Verification against llama.cpp CPU golden dumps (`726e634cf`)

| Test | Scope | Result |
|---|---|---|
| `test_muse_golden` (`golden/cpu`) | Teacher-forced `--llama-rounding` (Q8_0 input rounding for NVFP4) | `l_out = 8.42e-8`, `result_output = 2.22e-7`, `KL = 8.68e-13` |
| `test_muse_golden` (`golden/cpu`) | Free-running `--llama-rounding` | `result_output = 0.0178`, `KL = 0.000433`, 3/3 greedy tokens |
| `test_muse_golden` | WMMA16 batch invariance (`T=6` vs `T=1`) | `0 / 202048` bit diffs; rewind/snapshot/clone pass |
| `test_muse_golden` | DFlash-2 speculative equivalence (pruned 40K head) | 32/32 tokens identical (`8.00 tok/round`, 4 rounds) |
| `test_muse_swa` (`golden/cpu-swa`, 2659 tokens) | SWA eviction past 2048 tokens | `l_out` worst `0.0463` (0 > 0.1 over 5289), `KL = 0.00276`, all greedy tokens match |
| `test_muse_vision` (`golden/cpu-vision-exact`) | `test-1.jpeg` (`640×488 → 374 tokens`), 50L ViT + trunk | `inp_raw` rel L2 `0`; teacher-forced 50L ViT min cos `0.999999`; free-running vision+trunk `KL = 0.0002634`, 3/3 greedy tokens |
| `test_chat` / `test_constraint` | ATEM templates + streaming tool parser + JSON/ATEM constraints | 27/27 and 6/6 passed |
| `test_family_muse` / `test_server.muse` | Engine contract (plain, drafted, sampled, snapshots, clone, HIP fault recovery) & HTTP server | 12/12 passed; 0 server failures |

## Measured performance (uncontended, `release`, 2026-12-22)

### Microbenchmarks (`./build/release/bench/bench_muse`)

| Metric | Value | Notes |
|---|---|---|
| `muse.nvfp4_ffn_t1_bw` | `216.97–220.60 GB/s` | 1 wave/row NVFP4 matvec (FFN 224.4 MB) |
| `muse.nvfp4_ffn_t16_ms` | `1.22–1.25 ms` | 16-token WMMA16 fused SwiGLU + down (`~183 GB/s`) |
| `muse.nvfp4_ffn_t512_ms` | `14.28–14.49 ms` | 512-token WMMA48 prefill FFN |
| `muse.gqa16_t16_4k_ms` | `0.09–0.10 ms` | 16-token Split-K 16:1 GQA at 4096 context |

### End-to-end (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` + `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`)

| Workload | Command | Measured |
|---|---|---|
| Plain decode (greedy, `rifosh generate`, 64 tok) | `rifosh generate MODEL -p "The capital of France is" -n 64` | **`13.78 tok/s`** (`72.59 ms/tok`, ~`225 GB/s` effective) |
| Prefill (`bench_engine`, 512 / 2048 tok, median of 3 / 2) | `bench_engine MODEL --draft DFLASH --prompt {512,2048} --tokens 128` | **`490.4 / 482.5 tok/s`** |
| Drafted decode (`bench_engine`, 512 / 2048 tok, repeated prose) | `bench_engine MODEL --draft DFLASH --prompt {512,2048} --tokens 128` | **`180.7 / 177.0 tok/s`** (`14.88` drafts kept/round) |
| Drafted decode (Python LRU cache + tests, 256 tok) | `rifosh generate MODEL -p CODE -n 256 --draft DFLASH` | **`63.22 tok/s`** (`15.82 ms/tok`, `6.38` tok/pass, **4.6× vs optimized plain**) |
| Lookup decode (Python LRU cache + tests, 256 tok) | `rifosh generate MODEL -p CODE -n 256 --draft lookup` | `12.10 tok/s` (`1.02` tok/pass) |
| ViT-G/14 vision encode + multimodal prefill (`640×488 → 374 tok`) | `rifosh generate MODEL -p ... --mmproj MMPROJ --image test-1.jpeg --image-max-tokens 1024` | **`0.420 s` encode** + **`443.01 tok/s` prefill** |

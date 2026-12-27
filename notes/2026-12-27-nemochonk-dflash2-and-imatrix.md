# NemoChonk DFlash2 Support, Small-Tile WMMA16, and Imatrix Hybrid Requant

Date: 2026-12-27. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151, Strix Halo 128 GB).

## 1. Imatrix-Calibrated Hybrid `MXFP4_MOE-Q4K` & `MTP Q4_K`

Rebuilt the hybrid `MXFP4` experts + `Q4_K` dense + `Q6_K` output checkpoint using Unsloth's
729-entry `imatrix_unsloth.gguf_file` (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`):

```bash
llama-quantize --allow-requantize --imatrix imatrix_unsloth.gguf_file \
  --tensor-type 'blk\.[0-9]+\.attn_(q|k|v|output|gate)\.weight=q4_k' \
  --tensor-type 'blk\.[0-9]+\.ffn_(up|down)(_shexp)?\.weight=q4_k' \
  --output-tensor-type q6_k \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf \
  MXFP4_MOE 16
```

Also quantized the official MTP sidecar to `Q4_K` with the same imatrix (preserving
`blk.40.indexer.proj.weight` in `F32` and `blk.40.*_exps` in `MXFP4`; `3,367 MiB → 3,129 MiB`):

```bash
llama-quantize --allow-requantize --imatrix imatrix_unsloth.gguf_file \
  --tensor-type 'blk\.40\.indexer\.proj\.weight=f32' \
  --tensor-type 'blk\.40\.attn_(q|k|v|output|gate)\.weight=q4_k' \
  --tensor-type 'blk\.40\.ffn_(up|down)_shexp\.weight=q4_k' \
  --tensor-type 'eh_proj\.weight=q4_k' \
  mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf \
  MXFP4_MOE 16
```

### Quality (511-token mixed `README.md` + `src/rf_nemochonk_forward.c` via `rf_nemochonk_forward_batch`)

| Checkpoint | Size | Mean KLD vs Stock | Max KLD | Top-1 Agreement | Plain Decode |
|---|---:|---:|---:|---:|---:|
| Stock `MXFP4_MOE` (`Q8_0` dense) | 50.9 GiB | 0 (ref) | 0 | 100.00% | ~35.0 tok/s |
| Uncalibrated `MXFP4_MOE-Q4K` | 49.2 GiB | `0.041066` | `1.594` | `89.63%` | 48.5 tok/s |
| **Imatrix `MXFP4_MOE-Q4K`** | **49.2 GiB** | **`0.029613` (`-27.9%`)** | **`1.109` (`-30.4%`)** | **`91.78%` (`+2.15 pp`)** | **48.9 tok/s** |

Probed `turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3` (`sc_3.12/3.60/4.12bpw`) safetensors
headers: dense mixers and routed experts sit at 7–8 bpw and shared/dense FFNs at 5–6 bpw, so
active decode reads exceed hybrid `MXFP4_MOE-Q4K` (`3.87 GB/tok`).

## 2. NemoChonk DFlash2 Support + Small-Tile WMMA16 Optimization

Added full native `DFlash2DraftModel` safetensors directory support for NemoChonk (verified on
`sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`):

- **Shared DFlash2 primitives (`rf_sample.h`, `rf_dflash_walk.h`, `rf_dflash_ops.h`, `dflash.hip`)**:
  - Widened `RF_DRAFT_DIST_MAX` / `RF_DFLASH_TOP_K_MAX` / `RF_TOP_K_MAX` from 16 to 32 (keeping
    Qwen4 and Muse explicitly pinned to 16).
  - Extended `rf_dflash_conv` with `taps` (`0` = 2-tap default, up to `RF_DFLASH_CONV_TAPS_MAX = 4`).
- **NemoChonk DFlash2 kernels (`rf_nemochonk_ops.h`, `kernels/nemochonk_dflash.hip`)**:
  - `rf_nemochonk_dflash_qk_rope_kv`: per-head RMSNorm + optional NeoX split-half RoPE (skipped on
    NoPE layer 4 when `rope_theta <= 0`) + SWA f16 KV ring write (`24Q / 8KV`, `d = 128`).
  - `rf_nemochonk_dflash_attention`: non-causal 3:1 GQA block-diffusion attention over f16 context
    ring + f32 draft block (WMMA Split-K + exact scalar f32 fallback, zero scratch).
- **Loader & forward (`rf_nemochonk_dflash.{h,c}`, `rf_nemochonk.{h,c}`, `rf_nemochonk_forward.c`)**:
  - `rf_nemochonk_load_drafter` dispatches safetensors directories (`rf_st_is_model_dir`) to
    `rf_nemochonk_dflash_load`.
  - Captures `block_readout` taps at `[0, 10, 19, 29, 39]` (next layer's normed `attn_norm`
    readout for `0..38`, final `output_norm` readout for `39`), buffers pending post-verify
    features until rewind settles, injects via `fc` + `enc_norm` + per-layer K/V into 5 fixed
    4224-slot SWA rings, runs the 16-token non-causal 5-layer block, projects through the pruned
    `32768 + 8192` shared output head, and walks the rank-256 top-32 selector (`rf_dflash_walk` /
    `rf_dflash_walk_sample`).
- **3.68× DFlash2 draft speedup (`25.34 ms → 6.88 ms` draft-only; `27.27 ms → 8.33 ms` flush4+draft)**:
  - **On-load `Q8_0` quantization** (`rf_nemochonk_dflash.c`): quantizes 2D BF16 draft matmuls to
    `Q8_0` during load (`1.58 GB → 0.84 GB` device VRAM, `-47%` memory traffic, `< 0.1 s` load
    overhead, keeping 1D norms / 3D conv bases in `F32` and host selector codebooks in `BF16`).
  - **Small-tile WMMA16 dispatch** (`kernels/gemm_dense.hip`): `rf_gemm_wmma16_segments` switches
    from `256 rows/WG` (only 6–12 WGs on `1536–3072`-row draft projections, leaving 70–85% of
    Strix Halo's 40 CUs idle) to `64 rows/WG` (`dense_small_waves = 2`, 4× WGs) whenever
    `tiles < 32`, saturating all 40 CUs with bit-identical output and zero scratch spill.

## 3. Measured Benchmarks (`release`, Strix Halo, 2026-12-27)

Command: `build/release/src/rifosh generate $MODEL -p "$PROMPT" -n 256 ...` on imatrix
`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` (all greedy drafted runs verified byte-for-byte
identical to plain decode).

### Per-pass latency breakdown (`eval_kld --profile`)

- Target verify batch: `T=1: 20.84 ms`, `T=2: 24.88 ms`, `T=3: 28.72 ms`, `T=4: 31.53 ms`,
  `T=5: 33.92 ms`, `T=6: 39.15 ms`, `T=7: 45.49 ms`, `T=8: 53.92 ms`.
- DFlash2 (`Q8_0` + small-tile WMMA16): `draft_only = 6.88 ms`, `flush4 + draft = 8.33 ms` (down
  from `25.34 ms` / `27.27 ms` in unoptimized BF16).

### Workload comparison (256 tokens each)

| Workload | Plain | `MTP Q8_0` (`4 / 0.30`) | `MTP Q4_K` imatrix (`4 / 0.30`) | `DFlash2-Code` (`Q8_0`, `5 / 0.40` or `7 / 0.50`) |
|---|---:|---:|---:|---:|
| Greedy Python (`def quicksort`, 128 / 256 tok) | 48.9 / 48.0 tok/s | 84.3 / — tok/s | **85.8 / 75.8 tok/s** (`3.26 / 2.93 tok/pass`) | 74.3 tok/s (`3.31–4.23 tok/pass`, `7 / 0.50`) |
| Verbatim Code Edit (`effort=low`, greedy) | 48.7 tok/s | **72.5 tok/s** (`2.71 tok/pass`) | 70.6 tok/s (`2.58 tok/pass`) | 67.0 tok/s (`2.36 tok/pass`, `5 / 0.40`) |
| Chat Code (`effort=low`, `T=0.7`, `min_p=0.01`) | 47.7 tok/s | 54.7 tok/s (`1.67 tok/pass`) | **60.9 tok/s** (`1.98 tok/pass`) | 48.5 tok/s (`1.70 tok/pass`, `4 / 0.0`) |
| Chat Thinking (`effort=high`, `T=1.0`, `min_p=0.005`) | 47.9 tok/s | 57.6 tok/s (`1.72 tok/pass`) | **62.3 tok/s** (`1.92 tok/pass`) | 53.7 tok/s (`1.47 tok/pass`, `7 / 0.60`) |
| Prose (`effort=low`, `T=1.0`, `min_p=0.005`) | 48.2 tok/s | **55.8 tok/s** (`1.65 tok/pass`) | 54.3 tok/s (`1.49 tok/pass`) | 50.8 tok/s (`1.37 tok/pass`, `7 / 0.50`) |

### Takeaway & Config

- **Recommended default (`[nemochonk-q4k]`):** imatrix `MXFP4_MOE-Q4K.gguf` + imatrix
  `mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf` (`60.9–62.3 tok/s` sampled agent
  coding/thinking, `70.6–85.8 tok/s` greedy code, mean `62.0 tok/s` across the 4 chat workloads
  vs `60.2 tok/s` for `MTP Q8_0`).
- **DFlash2 (`[nemochonk-dflash2]`):** defaults tuned to `5 / 0.40` (avoiding NemoChonk's steep
  `T = 7..8` 512-expert MoE verify cliff). The community `dflash2-code` checkpoint reaches high
  acceptance on raw Python (`3.31–4.23 tok/pass`), while Mistral's official 1-layer MTP head
  wins across interactive sampled chat/thinking because its draft pass is ~6 ms cheaper and
  trained jointly on the full post-training distribution.

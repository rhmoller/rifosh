# Vision Phase 2: shared GPU encoder kernels (2026-12-20)

Implements Phase 2 of [the vision plan](2026-12-20-vision-plan.md): the shared GPU kernels
needed by all three ViT encoders (NemoChonk `pixtral`, Inkling `inkling2v`, Qwen4
`qwen3vl_merger`), their CPU-referenced GPU tests on awkward sizes, and the encoder
benchmark in `tools/bench.sh`.

## What was built

- **BF16 GEMM epilogue (`src/rf_kernels.h`, `src/kernels/gemm.hip`):**
  `struct rf_q4_k_segment` gains optional `bias` (`rows` floats) and `y16` (f16 output, with or
  in place of `y`) for `rf_gemm_bf16`, covering both single-split and multi-split launches.
  Non-BF16 GEMMs refuse `bias`/`y16` and compile `gemm_kernel<Block, false>` unchanged.
- **Non-causal WMMA flash attention (`src/rf_vision_ops.h`, `src/kernels/vision_attention.hip`):**
  `rf_vision_attention` runs full non-causal MHA on 16×16×16 f16→f32 WMMA for head dims 64,
  80 (Qwen4's 72 padded to 80) and 128, with f16 Q/K/V inputs and optional f32/f16 outputs.
  Each workgroup owns one head and `16 * QBlocks * Waves` query tokens (`Waves = 8`,
  `TileKeys = 64`; `QBlocks = 2` for dims 64 and 80, `QBlocks = 1` for dim 128), staging K as
  `[key][dim]` and V as `[dim][key]` in LDS with an 8-half XOR column swizzle (`v_swizzle`) on
  V to avoid transposed-write LDS bank conflicts. Online softmax runs in base 2 (`exp2f`).
- **Vision ops (`src/rf_vision_ops.h`, `src/kernels/vision_ops.hip`):**
  - `rf_vision_im2col_f16`: planar CHW f32 image to `[n_patches, k_padded]` f16 rows for patch
    embedding via `rf_gemm_bf16`.
  - `rf_vision_rms_norm` and `rf_layer_norm`: `pair_sum` norms with optional weight, optional
    bias (LayerNorm) and optional f16 output, with a register fast path up to `RF_NORM_MAX_N`
    (3072) and a two-pass wide path for wider rows (e.g. 4608).
  - `rf_gelu_tanh`, `rf_gelu_erf`, `rf_swiglu`: activations with optional f32 and/or f16 output.
  - `rf_layer_scale_add`: `out = resid + x * scale` (`resid` optional) for Inkling's `ls1`/`ls2`.
  - `rf_rope_2d`: 2D RoPE matching llama.cpp's `mtmd_graph::build_rope_2d` (first half by
    `pos_a`, second half by `pos_b`, `interleaved = true` for Pixtral and `false` for Inkling),
    with optional f32 and/or f16 output.
- **Tests (`tests/gpu/test_vision_ops.c`, `tests/gpu/test_gemm.c`):**
  Every launcher is checked against a `double` CPU reference on awkward sizes (1, 7, 17, 63,
  64, 65, 129, 260 tokens; wide norms > 3072; outliers and large mean offsets; interleaved and
  non-interleaved 2D RoPE; BF16 bias + f16 output across 1–3 splits) and bad-argument paths.
  All kernels pass `kernels.no_scratch` with 0 bytes of scratch (register counts: `< 230` for
  dim 64, `237` for dim 128, `255` for dim 80 in release).

## Measured (`bench_vision`, release, 2026-12-20)

Command: `./build/release/bench/bench_vision --all` and `tools/bench.sh`, release preset,
nothing else on the GPU, 2026-12-20. Single-layer weight buffers reused across layers; Qwen4
pads `k` to 256-multiples (`1280` and `4352`) and `d_head` to `80` (Phase 5 adds k-in-16 GEMM).

| Model | Patches | llama.cpp encode | rifosh encode | Speedup | rifosh attn | Attn TFLOP/s |
|---|---|---|---|---|---|---|
| NemoChonk | 8320 (1540×1174, cap 2116) | 3013 ms | 2449.2 ms | 1.23× | 632.6 ms | 26.9 |
| NemoChonk | 12100 (1540×1540 limit) | — | 4084.0 ms | — | 1504.9 ms | 23.9 |
| Inkling | 3889 (1540×1174, cap 1024) | 454 ms | 253.9 ms | 1.79× | 53.6 ms | 26.6 |
| Inkling | 16061 (3080×2349, cap 4096) | 3416 ms | 1545.5 ms | 2.21× | 837.5 ms | 29.0 |
| Qwen4 | 7104 (1540×1174, cap 2116) | 945 ms | 628.7 ms | 1.50× | 256.6 ms | 27.2 (24.5 eff.) |
| Qwen4 | 16060 (3080×2349, cap 4096) | 3370 ms | 2096.0 ms | 1.61× | 1272.4 ms | 28.0 (25.2 eff.) |

For Qwen4, "eff." counts `d_head = 72` FLOPs while the kernel executes padded `80`.

### Tuning notes

Attention throughput (`bench_vision`, release, 2026-12-20) across tile configurations:

- `(Waves=4, TileKeys=32, QBlocks=1)`, no V swizzle: NemoChonk 17.4, Inkling 18.4, Qwen4
  16.0 TFLOP/s.
- `(Waves=8, TileKeys=64, QBlocks=1)`, no V swizzle: NemoChonk 21.7, Inkling 23.7, Qwen4
  23.5 TFLOP/s.
- `(Waves=16, TileKeys=64, QBlocks=1)`, no V swizzle: NemoChonk dropped to 19.8 TFLOP/s (1
  WG/WGP cannot overlap `load_kv_tile` barriers with WMMA); Inkling 25.0, Qwen4 25.1 TFLOP/s.
- `(Waves=8, TileKeys=64)` with `v_swizzle` and `QBlocks=2` for dims 64/80 (`QBlocks=1` for
  dim 128): NemoChonk **26.9** (+24% from eliminating the 16-way V-write bank conflict),
  Inkling **29.0–29.4**, Qwen4 **28.0–28.2** TFLOP/s.

`tools/bench.sh` ran cleanly against `bench/baseline.json` (all existing metrics within ±0.5%).
The six new `vision.*` metrics join `bench/baseline.json` at the slower of the measured runs;
existing baselines are untouched.

## Next

Phase 3: NemoChonk Nano `pixtral` mmproj loader, 30-layer ViT + merger/projector + `[IMG_BREAK]`
rows verified layer-by-layer against `cpu-vision-exact` and `cpu-vision-resize`, multimodal
embedding prefill in `rf_nemochonk_forward.c` and MTP catch-up, and `[IMG]`/`[IMG_END]` wiring
in `rf_chat_nemochonk.c`.

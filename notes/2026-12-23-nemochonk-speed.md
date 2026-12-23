# NemoChonk Prefill, Router, Grouped MoE & MTP Speedups

Date: 2026-12-23. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151, Strix Halo).

## What changed

### 1. Prefill batch size & GDP recurrence (`PREFILL_TOKENS`, `conv_kernel`, `delta_kernel`)
- **Prefill pass size `512 → 1536`** (`src/rf_engine_nemochonk.c`): 1536 fits in a single
  `rf_moe_sort` chunk (`15,360 <= 16,384` picks) and divides `64` (`DSA_CHUNK`, `conv_chunk`) and
  `48` (WMMA dense tile), cutting 43 GB MoE expert weight reads **3×** per prompt. Guarded
  `s->rounded` allocation in `src/rf_nemochonk_forward.c` on `llama_rounding` (`-250 MiB` scratch).
- **Chunked GDP convolution** (`src/kernels/nemochonk.hip`): parallelizes `rf_nemochonk_conv` in
  64-token chunks when `tokens > 64`, with a race-free `conv_save_kernel` tail write when
  `tokens >= slots` (bit-identical to single-token execution; verified by
  `conv_and_delta_prefill_chunks_match_single_tokens` in `tests/gpu/test_nemochonk_ops.c`).
- **Prefetched GDP delta kernel** (`src/kernels/nemochonk.hip`): prefetches next token's `q/k/v`
  and `alpha/beta` a token ahead into registers (`__atomic_signal_fence`), uses dedicated
  `sk_sums[3]` and `o_sums` LDS reduction tables to cut per-token barriers from `10 → 6`, fuses
  step-0 decay into the step-0 dot loop, and hoists state writeout out of the loop for prefill
  (`PerTokenKeep = false`). Bit-identical to single-token execution.

### 2. Exact-BF16 router narrowing (`rf_matvec_bf16_tokens` + `rf_gemm_bf16` prefill)
- All `44,040,192` F32 router weights (`blk.*.ffn_gate_inp.weight`) in stock `MXFP4_MOE` are exact
  BF16 values (`0` non-zero low 16 bits).
- `src/rf_nemochonk.c` narrows exact-BF16 routers on load via `rf_f32_as_bf16` (trunk + MTP,
  falling back to F32 if any weight is not exact BF16).
- Added `rf_matvec_bf16_tokens` (`src/rf_ops.h`, `src/kernels/ops.hip`, tested bit-for-bit against
  `rf_matvec_f32_tokens` in `tests/gpu/test_ops.c`), halving decode/batch router traffic
  (`168 → 84 MiB`), and dispatched prefill routers to WMMA `rf_gemm_bf16` (`KL = 1.28e-7` vs
  batches in `test_nemochonk_golden`).

### 3. Fused MXFP4 `relu2` epilogue & `tile_rows = 32` grouped MXFP4 down
- Added `rf_moe_matvec_mxfp4_relu2` and `rf_moe_matvec_mxfp4_grouped_relu2` (`src/rf_kernels.h`,
  `src/kernels/moe_pairs.h`, `src/kernels/moe_legacy.hip`, tested in `tests/gpu/test_batch.c`),
  eliminating 28 `rf_nemochonk_relu2` launches and intermediate buffer R/W per decode/verify pass
  when `trace == nullptr`.
- Raised `tile_rows` from `8 → 32` for `by_row` MXFP4 grouped down (`k = 4096`), aligning all 32
  lanes of a wave onto a single 512-byte input segment instead of straddling 4 segments.

### 4. MTP defaults re-tuned post-rejection-sampling (`src/rf_nemochonk_spec.h`)
- Swept `n_draft ∈ {3, 4, 5}` × `p_min ∈ {0.00, 0.15, 0.30, 0.50}` across greedy code and sampled
  (`temp=1.0, min_p=0.005`) thinking & code prompts.
- Under lossless rejection sampling, `p_min = 0.50` discarded high-acceptance drafts (`0.30–0.49`
  top-1 probability) and triggered frequent backoff skips. Changing defaults from `3 / 0.50` to
  **`4 / 0.30`** keeps a full 5-token verify batch inside one 6-token MoE group while boosting
  throughput across the board.

## Measured results (`release`, Strix Halo)

### Microbenchmarks (`./build/release/bench/bench_nemochonk --tokens 100`)

| Benchmark | Before | After | Delta |
|---|---:|---:|---|
| `router_t1` vs `router_bf16_t1` | `1137.1 µs` (`168 MiB`) | **`529.3 µs`** (`84 MiB`) | **`2.15× faster`** (`-608 µs/tok`) |
| `router_t4` vs `router_bf16_t4` | `1308.6 µs` (`168 MiB`) | **`586.6 µs`** (`84 MiB`) | **`2.23× faster`** (`-722 µs/pass`) |
| `moe_batch4` (2220.1 MiB) | `12325.2 µs` (`188.9 GB/s`) | **`11916.8 µs`** (`195.3 GB/s`) | **`-408 µs/pass`** (`+3.4%`) |

### End-to-end prefill & decode (`rifosh generate`, stock `MXFP4_MOE` + MTP)

| Workload | Before (`580b231`) | After (`4 / 0.30`) | Speedup |
|---|---:|---:|---|
| Prefill 2K (`2,281` tok) | `792.4 tok/s` (`2.88 s`) | **`938.1 tok/s`** (`2.43 s`) | **`+18.4%`** |
| Prefill 8K (`9,411` tok) | `787.1 tok/s` (`11.98 s`) | **`935.1 tok/s`** (`10.06 s`) | **`+18.8%`** |
| Prefill 16K (`18,621` tok) | `808.3 tok/s` (`23.07 s`) | **`921.1 tok/s`** (`20.22 s`) | **`+14.0%`** |
| Plain greedy decode (256 tok) | `34.35 tok/s` (`29.11 ms`) | **`35.01 tok/s`** (`28.57 ms`) | **`+1.9%`** |
| MTP greedy code (256 tok, `3/0.5 → 3/0.3`) | `47.52 tok/s` | **`49.4 tok/s`** (`47.9` at `4/0.3`) | **`+4.0%`** (`+0.8%`) |
| MTP sampled thinking (`s=42/43`, `temp=1.0, min_p=0.005`) | `44.99 / 47.56` (`46.3` mean) | **`50.5 / 48.9`** (`49.7` mean) | **`+7.4%`** (vs `44.2` at `3/0.5`: **`+12.4%`**) |
| MTP sampled code (`effort=low`, `s=42`) | `48.3 tok/s` (`3/0.5`) | **`55.3 tok/s`** (`4/0.3`) | **`+14.5%`** |

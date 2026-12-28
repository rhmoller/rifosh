# NemoChonk Venture 8: Launch-Gap Micro-Fusions & HIP Graph Study (2026-12-28)

## Summary

Measured the exact per-op GPU timing breakdown and HIP Graph capture/replay behavior of
NemoChonk Nano 95B-A7B (`MXFP4_MOE-Q4K`) on Strix Halo (`gfx1151`, ROCm 10.2), ruled out
monolithic HIP graphs and two counterproductive micro-fusions via per-fusion ablation, and
shipped four 0-ULP bit-exact micro-fusions eliminating **108–136 launches per pass**
(`758/786 → 650`).

## Empirical Findings (Negative / Bounded)

### 1. Monolithic HIP Graphs (`hipStreamBeginCapture` / `hipGraphLaunch`)
While synthetic 500-launch tiny-kernel chains (`2–4 µs/kernel`) saved `1.50 ms` (`3.0 µs/launch`)
under `hipGraphLaunch`, capturing the real 40-layer NemoChonk forward pass + output head
(`650–786` nodes) **regressed heavily at `T = 1` and was flat at `T = 5 / 7`**:

| `T` | Graph Nodes | Raw Stream | `hipGraphLaunch` | Delta |
|---:|---:|---:|---:|---:|
| 1 | 758 | 14.499 ms | 18.776 ms | **-4.278 ms (-29.5%)** |
| 5 | 786 | 23.159 ms | 23.183 ms | -0.024 ms (-0.1%) |
| 7 | 786 | 29.132 ms | 28.926 ms | +0.206 ms (+0.7%) |

On ROCm 10.2 RDNA 3.5, `hipGraphLaunch` loses raw-stream AQL pipelining / L2 persistence across
`T = 1` memory-bound kernels, while `T = 5 / 7` kernels are long enough (`30–160 µs`) to hide
host packet submission completely. Monolithic HIP graphs were dropped.

### 2. Counterproductive Micro-Fusions Caught by Ablation
- **`hc_write_read_norm` (dropped):** Fusing `hc_write` (which runs 12 WGs across 12 CUs on
  `T = 1`) into 1-WG `hc_read_norm` serialized 12× FP64 3×3 stream mixes onto a single CU
  (`0.225 → 0.340 ms` at `T = 1`, `0.256 → 0.336 ms` at `T = 5`).
- **`conv_delta` (dropped):** Inline 4-tap conv inside `delta_kernel` added `7.5 KiB` LDS and
  removed `delta_kernel`'s `t + 1` prefetch overlap (`1.324 → 1.461 ms` at `T = 5`).

## What Shipped (All 0-ULP Bit-Exact, 0 VGPR Scratch)

1. **Fused `hc_read_norm_q3a` + `q3a_gdp_tokens`** (`src/kernels/nemochonk.hip`,
   `src/kernels/nemochonk_q3a.hip`):
   - Folds `q3a_prep_x_kernel` (32 launches) into `hc_read_norm` on GDP layers (`reads[0]`) and
     fuses the 32-row `Q8_0` `alpha + beta` projections (32 launches, previously starved at 8 WGs
     taking `0.425–0.554 ms` for 3.3 MiB) into the same `matvec_q3a_segments_kernel` launch.
   - **Ablation win:** `4.388 → 4.223 ms` (`-0.165 ms`) at `T = 1`, `5.490 → 5.165 ms`
     (`-0.325 ms`) at `T = 5`.
2. **Wave-only `rf_nemochonk_route` + fused `rf_nemochonk_route_group`**
   (`src/kernels/nemochonk.hip`):
   - Replaced the 256-thread, 80-`__syncthreads()` LDS top-k router with a 1-wave (32-thread)
     shuffle-only kernel (`0` barriers, `0` LDS, `0` VGPR scratch), and fused `rf_nemochonk_moe_group`
     into the same 1-WG launch for `T = 2..16` (-28 launches).
   - **Ablation win:** `0.376 → 0.281 ms` (`-0.095 ms`) at `T = 1`, `0.594 → 0.362 ms`
     (`-0.232 ms`) at `T = 5`.
3. **Fused `rf_nemochonk_moe_weighted_sum_norm`** (`src/kernels/nemochonk.hip`):
   - Fuses `rf_moe_weighted_sum` + `rf_rms_norm(routed_norm)` across all 28 MoE layers (-28
     launches, eliminates `s->routed` DRAM round-trip).
4. **Fused `rf_nemochonk_kv_store`** (`src/kernels/nemochonk_attention.hip`):
   - Fuses `rf_to_f16(k)`, `rf_to_f16(v)`, and `rf_layer_norm(idx_k)` across all 8 MQA layers
     (-16 launches).
5. **Skip duplicate `hc_head_read` when MTP is active** (`src/rf_nemochonk_forward.c`):
   - Reuses `q->h_rows` computed by `drafter_finish_run` directly in `output()`.

## Results (`MXFP4_MOE-Q4K` + `Q4K-imatrix` MTP, Strix Halo `gfx1151`)

| Metric | Before (Venture 7) | After (Venture 8) | Delta |
|---|---:|---:|---:|
| Kernel launches (`T = 1` / `T = 5`) | 758 / 786 | **650 / 650** | **-108 / -136** |
| Forward pass `T = 5` / `T = 7` | 23.159 / 29.132 ms | **22.797 / 28.689 ms** | **-0.362 / -0.443 ms** |
| `quicksort_g` | 81.9 tok/s (25.2 ms) | **88.4 tok/s** (23.4 ms) | **+7.9%** |
| `verbatim_edit` | 100.6 tok/s (24.5 ms) | **100.7 tok/s** (24.4 ms) | +0.1% |
| `verbatim_code` | 157.1 tok/s (32.6 ms) | **159.3 tok/s** (32.2 ms) | **+1.4%** |
| `code_t0.7` | 115.4 tok/s (24.6 ms) | **116.8 tok/s** (24.2 ms) | **+1.2%** |
| `prose_t1.0` | 78.2 tok/s (18.6 ms) | **78.6 tok/s** (18.5 ms) | +0.5% |
| **5-workload Tree-MTP mean** | **106.6 tok/s** | **108.8 tok/s** | **+2.0%** |

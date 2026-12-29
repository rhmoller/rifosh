# Venture 10: Q4_K Batch Scheduling, Q2_A Quality Probe, and Union `up_screen` (2026-12-29)

Three follow-up micro-architecture and quantization probes on Strix Halo (`gfx1151`, ROCm 10.2 /
AMD clang 24) after Ventures 7–9.

## 10A. `half2` `v_dot2_f32_f16` Q4_K vs 0-ULP `f32` Q4_K schedule tuning

### `half2` `v_dot2_f32_f16` prototypes (negative / superseded)
We prototyped two `v_dot2_f32_f16` `Q4_K` kernels (dequantizing nibble pairs to `half2` and
accumulating via `fdot2` against `half2` activations, `rel_rms ~ 1.4e-4` vs `f32`):

1. **LDS-staged `half2` (`probe_v10_q4k_h2.hip`)**: `+10.5%` at `T = 2`, but `-9.5%` to `-53.9%`
   slower at `T = 4..8` due to 32-bit LDS bank conflicts.
2. **Zero-LDS L1 `uint4` `half2` (`probe_v10_q4k_l1.hip`)**: `1.248 / 1.303 / 1.414 / 1.559 /
   1.625 / 1.757 / 1.850 ms` on `32 × 4096 × 3072` (`226.5 MB`, `122–174 GB/s` across `T = 1..8`).

### 0-ULP bit-exact `f32` schedule scan (shipped win)
Scanning all 0-scratch plans (`rows ∈ {1,2}`, `sums ∈ {false,true}`, `prefetch ∈ {false,true}`,
`barrier ∈ {1,2,4,8}`, compiled with `-fno-offload-lto`) across Qwen4 (`12288×2048`), Inkling
(`8192×2304`), and NemoChonk (`5120×3072`, `3072×4096`) revealed that **0-ULP bit-exact `f32`
already beats `half2` at `T = 1..7` (`144–196 GB/s`) and ties at `T = 8`** once scheduled cleanly:

1. **`src/kernels/moe_q4_k.hip` (`segment_plans`)**:
   - `T = 3`: `{1, true, false, 2}` → `{2, true, false, 2}` (`224.6 → 212.2 µs` 4-shape sum,
     `-5.5%`; NemoChonk `5120×3072` `51.3 → 44.8 µs`).
   - `T = 8`: `{1, true, false, 2}` → `{2, true, false, 8}` (`345.5 → 325.0 µs` 4-shape sum,
     `-5.9%`; Qwen4 `115.5 → 105.5 µs`, Inkling `102.1 → 90.2 µs`).
   - `T = 4` kept `{2, true, true, 2}` (`{1, true, true, 2}` regressed `qwen4.dense_q4_k_batch4`
     `2284 → 2415 µs`, `-5.7%`).
2. **`src/kernels/nemochonk.hip` (`q4_k_accum` used by `q4_k_relu2_kernel` and
   `moe_tail_q4_k_kernel`, 382 MB of Q4_K weights/pass)**:
   - Previously ran `R = 1` at `T = 2, 3, 7, 8`, had no `sched_barrier`, and executed
     `2 × blocks` workgroup barriers (`24 __syncthreads()` per `k = 3072` WG) when `R = 2`.
   - Replaced with dynamic `extern __shared__ float sums[]` precomputed once per WG (`1` barrier
     instead of `24`), `R = 2` for all `T = 2..8`, and `sched_barrier` per `q4k_plans[T]`.
   - On NemoChonk's `q4_k_relu2` workload (`44 × 3072×3072 = 233.6 MB`):
     - `T = 2`: `1.295 → 1.255 ms` (`+3.1%`)
     - `T = 3`: `1.868 → 1.312 ms` (`+29.8%`)
     - `T = 4`: `1.562 → 1.381 ms` (`+11.6%`)
     - `T = 5`: `1.647 → 1.388 ms` (`+15.7%`)
     - `T = 6`: `1.777 → 1.510 ms` (`+15.1%`)
     - `T = 7`: `2.632 → 1.744 ms` (`+33.7%`, `-0.89 ms`)
     - `T = 8`: `2.792 → 1.940 ms` (`+30.5%`, `-0.85 ms`)
   - `bench_nemochonk`: `moe_tail_q4_t4` `3378.2 µs` (`138.1 GB/s`), 0 VGPR scratch across all
     kernels, 0-ULP bit-exact (`test_batch`, `test_moe_matvec`, `test_nemochonk_ops` pass).

### End-to-end NemoChonk (`MXFP4_MOE-Q4K` + MTP Q4K-imatrix, Tree-MTP)

| Workload | Post-Venture 8 (tok/s) | Post-Venture 10 (tok/s) | Delta |
|---|---:|---:|---:|
| `quicksort_g` | 90.2 | **92.5** | `+2.5%` |
| `verbatim_edit` | 100.3 | **102.5** | `+2.2%` |
| `verbatim_code` | 159.3 | **163.7** | `+2.8%` |
| `code_t0.7` | 116.8 | **116.4** | `-0.3%` |
| `prose_t1.0` | 78.6 | **79.4** | `+1.0%` |
| **5-workload mean** | **108.8** | **110.9** | **`+1.9%`** |

## 10B. 2.50-bpw `Q2_A` probe on L2-normalized `GDP q+k` (bounded negative)

Measured end-to-end next-token KL divergence vs unquantized `Q4_K` on clean model-generated tokens
(`N_PRE = 32`, `N_EVAL = 32`, `probe_v10_q2a_clean.c`):
- Shipped `Q3_A` (3.50 bpw on all GDP `q+k+v+gate`): `mean_KL = 0.009829`, `max_KL = 0.165675`,
  `top1 = 32/32`.
- Candidate `Q2_A` (2.50 bpw, 2-bit asymmetric on `GDP q+k` only): `mean_KL = 0.027088`,
  `max_KL = 0.338065`, `top1 = 32/32` (`2.75×` higher KL, exceeding our `0.015` quality ceiling).
Not shipped.

## 10C. Expert-union `up_screen` Pass 2 deduplication for `T = 5..8` (bounded negative)

Real `MXFP4_MOE-Q4K` statistics (`probe_v10_up_stats.c`):
- `T = 5`: `1.30×` Pass-1 survivor `(expert, row)` reuse (`21.3%` shared by `>= 2` tokens).
- `T = 7`: `1.37×` Pass-1 survivor `(expert, row)` reuse (`23.2%` shared by `>= 2` tokens).

A zero-LDS pair-deduplicated Pass 1 + Pass 2 kernel (`probe_v10_up_union.hip`) regressed vs
shipped `rf_nemochonk_moe_up_screened_wide`:
- `T = 5`: `10.345 → 10.848 ms` (`-4.9%`).
- `T = 7`: `13.969 → 14.542 ms` (`-4.1%`).

Strix Halo's 32 MiB MALL + L2 already absorbs consecutive-expert Pass-2 row reuse without warp
divergence or VGPR overhead. Not shipped.

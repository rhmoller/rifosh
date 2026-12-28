# NemoChonk Nano Lossless Column-Major `ColQ4K` Sparse FFN Down (2026-12-28)

## Summary

Implemented **Venture 2** from the algorithmic roofline backlog: a lossless native 4.5 bpw
column-major `Q4_K` activation-sparse GEMV (`ColQ4K`) in `src/kernels/nemochonk_sparse.hip`,
replacing both lossy `Q4_K → Q8_0` `ColQ8` expansion on the 4 `dense_down` layers (`12288 → 3072`,
saving `79.5 MiB` VRAM and eliminating requantization error) and dense row-major `moe_tail_q4_k`
on all 28 `down_shexp` layers + MTP (`4096 → 3072`).

- Plain decode (`bench_engine 128/128`, `MXFP4_MOE-Q4K`, med. of 3): **64.2 → 64.9 tok/s**
  (`15.58 → 15.41 ms/tok`, `+0.17 ms/tok`; **+35.2%** over the pre-roofline `48.0 tok/s` baseline).
- Plain decode at 8k ctx (`bench_engine 8192/32`): **62.3 → 62.9 tok/s** (`-0.15 ms/tok`).
- Tree-MTP greedy verbatim edit (`256 tok`): **116.6 → 129.4–130.4 tok/s** (`7.67–7.73 ms/tok`,
  `84.4%` acc, `3.31 tok/pass`, **+11.0%**; **+73.0%** over pre-roofline `74.9 tok/s`).
- Tree-MTP sampled code (`T=0.7, min_p=0.005`): `25.8 → 22.0 ms/pass` (`-15.0%` per verify pass).
- Tree-MTP sampled prose (`T=1.0, min_p=0.005`): `22.9 → 20.9 ms/pass` (`-9.1%` per verify pass).
- **100% lossless (`< 1e-5` vs dense `Q4_K`, `0.000000` KL)**, **0-ULP batch-invariant across
  `T = 1..RF_BATCH_MAX`**, **0 VGPR scratch across all 1,126 kernels**, net `+116 MiB` VRAM.

## Layout & Kernel Design (`src/kernels/nemochonk_sparse.hip`)

- **Exact 4.5 bpw column-major `Q4_K` layout (`rf_nemochonk_col_q4k`):**
  - `qs[k][rows / 2]` (`uint8_t`): packs two adjacent rows' 4-bit nibbles `(r, r+1)` into one
    byte so **column-skip granularity is 1 single ReLU² column** (unlike packing 2 columns per
    byte, which at `52.3%` zero on `down_shexp` would only skip `0.523² = 27.4%` instead of
    `52.3%`).
  - `hdr[k / 256][4][rows]` (`uint32_t`, SoA): stores the exact `Q4_K` super-block header
    (`d|dmin`, `sc0`, `sc1`, `sc2`) losslessly (`21 MiB` across 28 `down_shexp` layers, `9 MiB`
    across 4 `dense_down` layers).
- **Kernel architecture (`col_q4k_partial_kernel<T>` + templated `col_gemv_reduce_kernel<16>` /
  `col_moe_tail_kernel<T, 16>`):**
  - `64` threads × `4` rows/thread (`256` rows/WG = `128` contiguous bytes per active column) ×
    `16` super-block slots (`192` WGs = `384` waves across 40 WGPs, `55` VGPRs at `T=1`, `82` at
    `T=4`, 0 scratch).
  - Single-pass `T = 1..RF_BATCH_MAX (8)`: `T = 1..4` use straight-line unrolled 16-column
    prefetch (`load_x16_mask_sum` + `col4_accum_16`), while `T = 5..8` use `#pragma nounroll`
    4-column chunks (`col4_half_subblock_small`) with identical accumulation order — eliminating
    the `t0 += 4` double-pass penalty on `T = 5..6` Tree-MTP verify batches (`-4.4 ms/pass` on
    quicksort!) while keeping 0 VGPR scratch and 0-ULP `T = 1` parity.
  - Microbenchmarking across 5 prototypes showed straight-line 16-col prefetch (`64×4, 16 slots`)
    beats wave-ballot `ctz` loops (`1.170` vs `1.584 ms` at `T=1, 48%` active due to serial
    `ctz` dependency chains), 1-launch 64-row re-indexed kernels (`48` WGs on 40 WGPs suffered a
    40+8 tail imbalance), and 32-slot splits (which spilled 16 B scratch on non-const `sub_start`).

## Microbenchmark (28 cold MoE layers + 4 dense layers, Strix Halo `gfx1151`)

| Shape & Activity | Baseline | `ColQ4K` (`64×4, 16 slots`) | Saved |
|---|---:|---:|---:|
| 28 `down_shexp` + `latent_up`, `T=1`, 48% active | 1.360 ms (`row_q4k`) | **1.170 ms** | **+0.190 ms (1.16×)** |
| 28 `down_shexp` + `latent_up`, `T=1`, 75% active | 1.363 ms (`row_q4k`) | **1.321 ms** | **+0.043 ms (1.03×)** |
| 28 `down_shexp` + `latent_up`, `T=4`, 48% active | 2.126 ms (`row_q4k`) | **1.773 ms** | **+0.353 ms (1.20×)** |
| 28 `down_shexp` + `latent_up`, `T=4`, 65% active | 2.150 ms (`row_q4k`) | **1.864 ms** | **+0.286 ms (1.15×)** |
| 28 `down_shexp` + `latent_up`, `T=4`, 75% active | 2.140 ms (`row_q4k`) | **1.935 ms** | **+0.205 ms (1.11×)** |
| 4 `dense_down` (`12288`), `T=1`, 26% active | 0.236 ms (`ColQ8`) | **0.181 ms** | **+0.055 ms (1.30×)** |
| 4 `dense_down` (`12288`), `T=1`, 45% active | 0.382 ms (`ColQ8`) | **0.268 ms** | **+0.114 ms (1.43×)** |

Live A/B confirmed `dense_down + down_shexp` `ColQ4K` (`64.9 tok/s` plain, `129.4 tok/s` verbatim
edit) beats `dense_down`-only `ColQ4K` (`64.1 tok/s` plain, `107.6 tok/s` verbatim edit).

Verification: `test_nemochonk_ops` (`col_gemv_sparse_matches_dense_and_is_batch_invariant`, `< 1e-5`
lossless Q4_K accuracy and 0-ULP `same_bytes` across `T = 1, 2, 3, 4, 5, 8`), `kernels.no_scratch`
(0 scratch across all 1,126 kernels), `diff -u` byte-exact 256-token greedy parity, and full
`./tools/check.sh commit`.

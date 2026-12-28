# NemoChonk Venture 4: MTP Block-40 `up_screen`, Single-Group Wide MoE (`T = 1..16`), and Lookup Burst Gating (2026-12-28)

## Summary

Explored approximate MTP drafting, wider single-group MoE speculative verification (`T = 1..16`),
and match-length-gated suffix-lookup bursting on NemoChonk Nano 95B-A7B (`MXFP4_MOE-Q4K` +
`MTP Q4_K-imatrix`, Strix Halo `gfx1151`, 128 GB unified memory).

What shipped:
1. **RaBitQ 1+2-bit `up_screen` on MTP block 40** (`src/rf_nemochonk.c`, ~390 MiB table):
   cuts MTP draft step time (`0.80–0.87 ms -> 0.76–0.84 ms/step`, `planner_draft_cost`
   `0.055 -> 0.050`) with negligible acceptance drift.
2. **Single-group wide MoE (`RF_NEMOCHONK_MOE_MAX_PICKS = 160`, `RF_NEMOCHONK_BATCH_MAX = 16`)
   and 0-ULP bit-exact `rf_nemochonk_forward_batch(T = 1..16)`** (`src/kernels/nemochonk_sparse.hip`,
   `src/kernels/nemochonk_up_screen.hip`, `src/rf_nemochonk_forward.c`):
   eliminates the `GROUP_TOKENS = 6` split cliff at `T = 7..8` (`T = 7`: `37.34 -> 34.67 ms`,
   `-7.2%`; `T = 8`: `43.96 -> 41.96 ms`, `-4.6%`), keeps 0-ULP bit-exactness across all
   `T = 1..16` (`0/16` argmax mismatches vs `T = 1`), stays faster than dense WMMA up to
   `T = 14` (`66.21 ms` sparse GEMV vs `69.87 ms` WMMA), and unlocks `RF_NEMOCHONK_DRAFT_MAX = 15`
   for both lookup and DFlash2.
3. **Match-length-gated MoE lookup burst (`src/rf_spec.c`)**:
   keeps incidental 5–6 token suffix hits capped at 5 drafts (`T = 6`) while letting strong
   verbatim spans (`match_len >= 7`) burst to 6 drafts (`T = 7`, the `4.95 ms/tok` single-pass
   dense + single-group MoE sweet spot) without crossing the `T = 9` double-dense-read cliff.

## Measurements (`MXFP4_MOE-Q4K` + `MTP Q4_K-imatrix`)

### Batch Verify Latency Curve (`T = 1..16` exact GEMV vs `T = 9..32` WMMA)

| `T` | Baseline GEMV (`ms/pass`) | Venture 4 Wide GEMV (`ms/pass`) | `ms/tok` | WMMA Prefill (`ms/pass`) | `T=1` parity |
|---:|---:|---:|---:|---:|---:|
| 1 | 15.59 | 15.70 | 15.70 | — | 0/1 |
| 3 | 22.23 | 21.86 | 7.29 | — | 0/3 |
| 4 | 25.10 | 24.99 | 6.25 | — | 0/4 |
| 5 | 26.89 | 26.64 | 5.33 | — | 0/5 |
| 7 | 37.34 | **34.67** (`-7.2%`) | **4.95** | — | 0/7 |
| 8 | 43.96 | **41.96** (`-4.6%`) | 5.25 | — | 0/8 |
| 10 | — | **54.35** | 5.44 | 63.21 | 0/10 |
| 12 | — | **59.40** | 4.95 | 66.63 | 0/12 |
| 14 | — | **66.21** | 4.73 | 69.87 | 0/14 |
| 16 | — | 76.12 | 4.76 | **72.98** | 0/16 |

Key structural finding: because Ventures 1 & 2 (`up_screen`, `ColQ4K`, pair-plane `down_exps`)
skip 65–88% of FFN weight traffic while dense prefill WMMA reads all weights densely, exact
single-group sparse GEMV beats WMMA all the way up to `T = 14`; WMMA only crosses over at
`T >= 16`. Furthermore, because dense projections (`q/k/v/o`, `up_shexp`, `ColQ4K`, `screen_head`)
tile in `RF_BATCH_MAX = 8` chunks, `T = 7` (`4.95 ms/tok`) is the local optimum of the verify
curve until `T >= 14` (`4.73 ms/tok`).

### 5-Workload Speculative Decode (`bench_ventures`)

| Workload | Baseline (`e01b1c5`) | Venture 4 (`n_draft=4`) | Delta |
|---|---:|---:|---:|
| `quicksort_g` (greedy) | `77.8 tok/s` (26.5 ms/pass) | **`85.8 tok/s`** (23.9 ms/pass) | `+10.3%` |
| `verbatim_edit` (thinking+code) | `98.1 tok/s` (25.7 ms/pass) | `96.3 tok/s` (25.7 ms/pass) | `-1.8%` |
| `verbatim_code` (verbatim file edit) | `149.7 tok/s` (4.76 tok/pass) | **`151.1 tok/s`** (5.13 tok/pass) | `+0.9%` |
| `code_t0.7` (sampled) | `99.7 tok/s` (2.44 tok/pass) | **`108.1 tok/s`** (2.76 tok/pass) | `+8.4%` |
| `prose_t1.0` (sampled) | `78.8 tok/s` (1.65 tok/pass) | **`80.8 tok/s`** (1.75 tok/pass) | `+2.5%` |
| **5-workload mean** | **`100.8 tok/s`** | **`104.4 tok/s`** | **`+3.6%`** |

## Rejected / Negative Experiments

- **Approximate top-`K` routing on MTP block 40 (`K = 8, 6, 4` vs `K = 10`):**
  Swept with MTP `up_screen` enabled across all 5 workloads:
  - `K = 10`: `104.7 tok/s` mean (`quicksort_g 86.2`, `code_t0.7 109.5`, `prose_t1.0 81.0`)
  - `K = 8`: `103.8 tok/s` mean
  - `K = 6`: `101.4 tok/s` mean
  - `K = 4`: `102.6 tok/s` mean
  With `up_screen` already cutting block 40 to `0.76 ms/step`, dropping 2–6 experts saves
  `< 0.15 ms/step` while losing `0.06–0.12 tok/pass`, a net loss. Kept `K = 10`.
- **Unbounded `T = 16` MoE lookup bursts (`match_len >= 8 -> 15 drafts`):**
  Regressed `verbatim_code` (`151.1 -> 137.7 tok/s`, lookup acceptance `80% -> 67%`,
  `51.9 ms/pass`) and `prose_t1.0` (`80.8 -> 76.2 tok/s`) because realistic edits interrupt
  verbatim runs every ~8–10 tokens and `T = 9..16` pays a second dense weight read (`+7.5 ms`).
- **Raising `planner_pass_cost` alone without re-fitting `planner_token_value`:**
  Made the VerifyPlanner overly conservative (`code_t0.7` `108.1 -> 81.7 tok/s`); kept the
  jointly calibrated `planner_pass_cost` table and updated only `planner_draft_cost` (`0.055 -> 0.050`).

## Verification

- `no_scratch.sh`: 0 VGPR scratch across all modified/new HIP kernels.
- `tests/gpu/test_nemochonk_ops.c`: `wide_moe_group_up_screen_and_down_paired_are_bit_invariant_at_t16`
  verifies 0-ULP bit-identity across 16 tokens / 160 picks (all 3 bitmask words) plus invalid-arg checks.
- Full `./tools/check.sh commit` green (18/18).

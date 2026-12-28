# NemoChonk Venture 7: Row-Deduplicated Two-Stage RaBitQ LM-Head Screen (2026-12-28)

## Motivation

Real production `botface2` sessions run `temp = 1.0, min_p = 0.005` (`screen_margin = log(0.005)
= -5.30`) across 85% of generated tokens (reasoning chains). Under loose margins, the previous
`screen_pass2_kernel` evaluated `(tok, row)` survivor pairs independently:
- When 4–7 tokens in a speculative verify batch all survived Pass 1 on the same vocabulary row
  `r`, Pass 2 re-loaded `second[r]` (384 B) and exact `output.weight` `Q6_K` / `Q8_0` rows
  (2,520 / 3,264 B) up to `T` separate times.
- Combining Pass 2 (bit-plane bound) and Pass 3 (exact `Q6_K` / `Q8_0` dot) inside one monolithic
  kernel inflated VGPR pressure and caused L1/L2 thrashing on high-entropy turns.

## Per-Row Slack Probe (Negative / Bounded)

Probing exact per-row RaBitQ constants `(e1, e2, s1, s2)` across all 262,144 rows of
`NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` showed tight concentration:
- `e1`: p50 `33.39`, max `34.62` (+3.7%)
- `e2`: p50 `35.97`, max `38.03` (+5.7%)
- `s1`: p50 `44.24`, max `45.25` (+2.3%)
- `s2`: p50 `98.12`, max `101.78` (+3.7%)

Storing per-row slack tables would therefore cut fewer than ~5% of survivors while adding memory
traffic. We kept the exact global constants (`scr_sigmas = 8.3256f`, 0-ULP exact to `2^-50`).

## What Shipped (`src/kernels/nemochonk_screen.hip`)

1. **Row-deduplicated `screen_select_kernel<T>`:** scans each vocabulary row once across all
   `T = 1..8` tokens, emitting one packed `(active_mask << 24) | row` entry per unique surviving
   row (`<= 262,144` entries instead of `T × 262,144`, reusing the existing `list` scratch with
   zero extra VRAM).
2. **Split Pass 2 (`screen_pass2_kernel<T>`) and Pass 3 (`screen_exact_kernel<is_q6_k, T>`):**
   - `screen_pass2_kernel<T>` reads `second[row]` (`384 B`) **once** per unique row, checks the
     2-bit upper bound across all set bits in `active_mask`, writes the pruned sentinel for
     rejected tokens, and emits `(exact_mask << 24) | row` to `exact_list` (inside existing
     `rf_nemochonk_screen_scratch_bytes`).
   - `screen_exact_kernel<is_q6_k, T>` uses LDS-staged `q6_k_half_dots_staged<T, 1>` for
     `is_q6_k && T > 1`, loading each surviving `Q6_K` row once across all `T` tokens without
     per-token warp divergence, and compile-time unrolled `exact_logit_q8_0_mask<T>` for `Q8_0`.
3. **0-ULP bit-exact & 0 VGPR scratch** verified by `test_nemochonk_ops` (`screen_head_matches_exact_q6_k_and_q8_0`),
   `kernels.no_scratch`, and full `./tools/check.sh commit` (18/18 green).

## Results (`MXFP4_MOE-Q4K`, Strix Halo `gfx1151`)

### Standalone `rf_nemochonk_screen_head` (Real Mid-Generation Hidden States, 8 Tokens)

| Mode | Before | After | Delta | Pass-1 items |
|---|---:|---:|---:|---:|
| `T = 5`, greedy (`margin = 0`) | 0.834 ms | **0.779 ms** | **-6.6%** | — |
| `T = 5`, `min_p = 0.05` (`-3.00`) | 1.288 ms | **1.053 ms** | **-18.2%** | — |
| `T = 5`, `min_p = 0.005` (`-5.30`) | 2.037 ms | **1.421 ms** | **-30.2%** (`-0.616 ms`) | `536k → 186k` |
| `T = 7`, `min_p = 0.005` (`-5.30`) | 2.535 ms | **1.741 ms** | **-31.3%** (`-0.794 ms`) | `686k → 188k` |

### High-Entropy / Early-Token Hidden States (93% Vocab Survival)

| Mode | Before | After | Speedup |
|---|---:|---:|---:|
| `T = 5`, `min_p = 0.005` (`-5.30`) | 15.555 ms | **6.359 ms** | **2.45×** (`-9.20 ms`) |
| `T = 7`, `min_p = 0.005` (`-5.30`) | 16.198 ms | **8.340 ms** | **1.94×** (`-7.86 ms`) |
| `T = 7`, greedy (`margin = 0`) | 7.286 ms | **2.950 ms** | **2.47×** (`-4.34 ms`) |

### End-to-End `bench_ventures` (`MXFP4_MOE-Q4K` + `Q4K-imatrix` MTP, `min_p = 0.05`)
- `prose_t1.0`: **`78.2 tok/s`** (`18.6 ms/pass`), `code_t0.7`: **`115.4 tok/s`** (`24.6 ms/pass`),
  `verbatim_code`: **`157.1 tok/s`** (`32.6 ms/pass`). Larger live gains apply at production
  `min_p = 0.005` (`-0.62 to -9.2 ms/pass` on sampled verify batches).

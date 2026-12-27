# NemoChonk Nano 95B-A7B Roofline Optimizations (2026-12-27)

## Summary

Implemented four orthogonal Strix Halo (`gfx1151`, 128 GB unified memory) roofline optimizations
for NemoChonk Nano 95B-A7B Preview across decode, speculative verification, MTP drafting, and
long-context prefill — lifting plain decode from **48.0 → 59.5 tok/s** (`+24.0%`), Tree-MTP
sampled prose from **54.6 → 75.0 tok/s** (`+37.3%`), Tree-MTP greedy verbatim code edits from
**74.9 → 105.7 tok/s** (`+41.2%`), and 8k prefill from **1,174 → 1,304 tok/s** (`+11.1%`) with
byte-exact greedy parity and zero VGPR scratch across every kernel.

## Changes

1. **RaBitQ 1+2-bit Walsh-Hadamard LM-head screen (`src/kernels/nemochonk_screen.hip`)**
   - Precomputes rotated 1-bit + 2-bit codes for the `262,144 × 3,072` LM head (`Q6_K` and `Q8_0`,
     ~194 MiB table, ~0.15 s on load).
   - Screens `1..RF_BATCH_MAX` tokens with a `8.3256σ` (`2^-50`) upper bound and evaluates
     0-ULP bit-identical exact `Q6_K` / `Q8_0` logits for every surviving row.
   - Automatically enabled for greedy argmax (`margin = 0.0f`) and unconstrained `min_p`-only
     sampled passes (`margin = logf(min_p) - 1e-2f`, writing finite pruned sentinels so
     `logits_finite()` still catches NaNs while skipping exact matvec on pruned rows).
   - Plain decode (`MXFP4_MOE-Q4K`): **48.0 → 55.0 tok/s** (`+14.6%`).

2. **ReLU² activation-sparse FFN `ColGemv` and in-place paired MXFP4 `down_exps` (`src/kernels/nemochonk_sparse.hip`, `src/kernels/gemm.hip`)**
   - Column-major `Q8_0` sparse `ColGemv` (`rf_nemochonk_col_q8_build`, `rf_nemochonk_col_gemv_q8`,
     `rf_nemochonk_col_gemv_moe_tail`) skips exact-zero ReLU² input columns across `T=1..4` (tiling
     `T=5..8` in chunks of 4 for 0-ULP batch invariance) and fuses `hc_write` / `latent_up`.
     Enabled on all `Q8_0` down layers (`MXFP4_MOE`) and the 4 ultra-sparse `12288`-wide dense FFN
     layers on `Q4_K` (avoiding `Q4_K → Q8` bit-width expansion on `down_shexp`).
   - In-place pair-plane repacking of MXFP4 routed `down_exps` (`rf_nemochonk_mxfp4_pair_repack`,
     `qs[kb][16][rows]` + `ex[kb/4][rows][4]`, **0 extra persistent VRAM**): decode
     (`rf_nemochonk_moe_down_paired`) and grouped verify (`rf_nemochonk_moe_down_paired_grouped`)
     skip zero blocks, zero pair-planes (~75% skipped on ReLU² inputs), and zero-input FMAs with
     0-ULP batch invariance across group sizes 1–5; prefill (`rf_moe_gemm_mxfp4_paired`) reads the
     same layout with 16-lane coalescing and 0-ULP bit-exact parity to `rf_moe_gemm_mxfp4`.
   - Plain decode (`MXFP4_MOE-Q4K`): **55.0 → 59.5–60.6 tok/s**; stock `Q8_0`: **37.0 → 44.4–45.1 tok/s**.

3. **Full-vocab 1,536-col 1-bit sign shortlist MTP head + calibrated `VerifyPlanner` (`src/kernels/nemochonk_draft_head.hip`, `src/rf_nemochonk_forward.c`)**
   - Ranks all `262,144` vocab rows via 1-bit sign codes on the 1,536 highest-energy LM-head columns
     (`~51.4 MiB`, reading `50.3 MiB` once even for beam-2 Tree-MTP frontiers) and evaluates exact
     `Q6_K` / `Q8_0` logits on the top `2,048` candidates (`rf_nemochonk_sign_shortlist_head`),
     eliminating `32k + 8k` truncation and lifting acceptance by ~6–8 percentage points while cutting
     draft head time ~2–4×.
   - Calibrated logistic expected-value `VerifyPlanner` in `rf_nemochonk_forward_draft_tree` stops
     drafting early when marginal expected tokens fail to cover the next MoE verify row + draft step
     and trims the topological tree prefix to maximize `expected_tokens * token_value - pass_cost`.

4. **4,096-token prefill scaling, fused MXFP4 ReLU²→f16, wave-local GDP, and dense/sparse MQA split (`src/kernels/gemm.hip`, `src/kernels/nemochonk.hip`, `src/rf_nemochonk_forward.c`)**
   - Widened `RF_MOE_SORT_MAX_PICKS` `16384 → 40960` (tiled 16,384-pick LDS sort) and NemoChonk
     `PREFILL_TOKENS` `1536 → 4096` (80 tokens/expert on 512 experts, 2 chunks for 8k instead of 6).
   - Added fused `rf_moe_gemm_mxfp4_relu2_f16` (2 row-groups/wave on both `up_exps` and paired
     `down_exps`, eliminating intermediate F32 `s->ff` up/relu2/to_f16 traffic and shrinking `s->ff`
     scratch).
   - Added 0-ULP bit-exact wave-local `delta_prefill_kernel` (8-token LDS staging, 4-lane shuffle
     reduction, 24× fewer workgroup barriers) and split `attention_sparse` at `IDX_TOP_K = 2048` so
     positions `< 2048` run dense flash prefill (`DSA_CHUNK = 160` for `>= 2048`).

## Measurements (Quiet GPU, Strix Halo `gfx1151`, `release`, 2026-12-27)

Commands:
- `./build/release/bench/bench_engine MODEL --prompt 128 --tokens 128 --reps 1`
- `./build/release/bench/bench_engine MODEL --prompt 8192 --tokens 32 --reps 1`
- `./build/release/src/rifosh generate MODEL -p "..." -n 256 [--temp T --min-p 0.005 --seed 42] [--draft MTP]`

| Workload (`MXFP4_MOE-Q4K` + imatrix `MTP Q4_K`) | Before (`10b0f19`) | After (`nemochonk-roofline`) | Speedup |
|---|---:|---:|---:|
| Plain decode (`bench_engine 128/128`) | 48.0 tok/s | **59.5 tok/s** | **+24.0%** |
| Plain decode (`rifosh generate` 256 tok) | 48.9 tok/s | **59.54 tok/s** (`16.80 ms/tok`) | **+21.8%** |
| Plain decode at 8k ctx (`bench_engine 8192/32`) | 47.3 tok/s | **57.9 tok/s** | **+22.4%** |
| 8k prefill (`bench_engine 8192/32`) | 1,174.1 tok/s | **1,303.9 tok/s** | **+11.1%** |
| Stock `MXFP4_MOE` (`Q8_0`) plain decode (`128/128`) | 37.0 tok/s | **44.4 tok/s** | **+20.0%** |
| Tree-MTP greedy verbatim edit (`256 tok`) | 74.85 tok/s | **105.72 tok/s** (`9.46 ms/tok`, 78.5% acc, 3.19 tok/pass) | **+41.2%** |
| Tree-MTP greedy quicksort (`256 tok`, byte-exact diff) | 76.50 tok/s | **85.29 tok/s** (`11.73 ms/tok`, 65.9% acc, 2.32 tok/pass) | **+11.5%** |
| Tree-MTP sampled code (`T=0.7, min_p=0.005`) | 57.31 tok/s | **74.06 tok/s** (`13.50 ms/tok`, 61.1% acc, 1.83 tok/pass) | **+29.2%** |
| Tree-MTP sampled prose (`T=1.0, min_p=0.005`) | 54.57 tok/s | **74.95 tok/s** (`13.34 ms/tok`, 61.4% acc, 1.95 tok/pass) | **+37.3%** |

Verification: `test_nemochonk_ops` (27/27), `test_gemm` (14/14), `test_nemochonk_spec` (9/9),
`kernels.no_scratch` (0 VGPR scratch across all kernels), `diff -u` byte-exact 256-token greedy
parity between plain and Tree-MTP decode, and `./tools/check.sh commit`.

## Takeaways & Next Frontiers

At `48 tok/s`, dense decode already ran at ~90% of Strix Halo's practical LPDDR5X bandwidth.
The +24% plain / +37–41% speculative gains came from algorithmic byte elimination (output-space
screening, activation-space column/pair-plane skipping, and expected-value verify planning)
rather than bus utilization. Remaining decode bytes (~3.5 GB/tok) are now dominated by dense
`up_exps` (~1.2–1.3 GB), dense attention/GDP/shared-up (~1.2–1.4 GB), dense `Q4_K` `down_shexp`
(~0.35 GB), and `T=5` expert-union fanout. Follow-up algorithmic ventures (pre-ReLU² `up`
screening, native 4-bit sparse `down_shexp`, role-aware EXL3 + paired MXFP4 quantization,
extended lookup/approximate-drafter speculation, and chunkwise WY Gated Delta Rule prefill) are
captured in [notes/backlog.md](backlog.md) and [notes/LEARNINGS.md](LEARNINGS.md).

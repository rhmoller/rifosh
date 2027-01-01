# First-Principles Decode and Prefill Speedups for NemoChonk Nano 95B-A7B

Date: 2027-01-01
Branch: `nemochonk-first-principles` (baseline `d7a03b0` on `main`)

## Motivation

After the 2026-12-27..2027-01-01 roofline, RaBitQ screening, `ColQ4K`, `Q3_A` GDP, WY-WMMA prefill,
and packed Q4 KV / 4-wave WMMA attention passes, NemoChonk Nano `MXFP4_MOE-Q4K` ran near the per-op
DRAM roofline on individual microkernels, yet end-to-end throughput still dropped sharply across
four structural bottlenecks:

1. **Redundant MTP Layer-40 compute on historical tokens (`n_wait > 1`) and lazy post-prefill
   catch-up:** MTP block 40 is a single terminal block — nothing reads its hidden-state output on
   any token except the final token (`n_wait - 1`) that seeds drafting. Running `wq`, `index_q`,
   `O(L)` DSA scoring + top-2048 selection, MQA attention, `wo`, `ffn_norm`, router, `latent_down`,
   512-expert `up_exps` + `down_exps` (`1.6 GiB`), `down_shexp`, and `latent_up` on `n_wait - 1`
   historical tokens during post-prefill catch-up or zero-acceptance backoff computed outputs that
   were immediately thrown away. Worse, `rf_nemochonk_forward_prompt` deferred MTP catch-up to the
   first decode call, inflating plain/drafted decode after 4K–32K prefills and starving the first
   draft round.
2. **Speculative verify GDP state-ring write traffic (`320–560 MiB/pass`):** During `T = 5..7`
   Tree-MTP verification, writing 32 GDP layers × `1.25 MiB` (`40 MiB/node`) of `(128 × 128 × 64)`
   recurrent state for every tree node moved `280 MiB` of writes plus parent state reloads even
   though ~5 of 7 tree nodes are rejected every round, while `gate_norm` ran as 32 separate kernel
   launches.
3. **Long-context DSA prefill selection/gather (`dsa_pref_96k = 116.86 ms`) and strided MXFP4 MoE
   prefill loads:** At 96K context, `index_select_kernel` launched 1024-thread WGs with `36.9 KiB`
   LDS (`1` WG/WGP occupancy ceiling) scanning scores twice with scalar loads, `attention_sparse_prefill`
   used `49.8 KiB` LDS (`2` WGs/WGP) loading scattered K/V rows serially, and
   `moe_gemm_down_paired_kernel` issued `144` strided byte loads per `128-K` step while
   `moe_gemm_mxfp4_relu2_f16_kernel` decoded every 32-weight MXFP4 block twice.
4. **Separate BF16 router / `Q8_0` `latent_down` launches and wide-batch (`T = 5..8`) `ColQ4K`
   4-column throttling:** Across 28 MoE trunk layers + MTP, `router_bf16` and `latent_down` read
   `s->shortcut` in separate launches, and `col_q4k_partial_kernel` dropped from 16-column unrolled
   prefetch to `#pragma nounroll` 4-column chunks at `T >= 5`.

## What Shipped

### 1. KV-Only MTP Prefix Path, Eager Prefill Catch-Up, and Fused Dual RMSNorm (`303b842`)

- **KV-only MTP prefix ingestion (`attention_store_kv_only` in `src/rf_nemochonk_forward.c`):**
  When `mtp_pass` processes `n_wait > 1` waiting tokens without `need_logits`, tokens
  `[0 .. n_wait - 2]` now run only `attn_norm` → `wk + wv + index_k` → `kv_store_q4` +
  `quantize_idx_k_i8`, skipping `wq`, `index_q`, DSA score/select, MQA attention, `wo`, and the
  entire 512-expert Layer-40 MoE (`1.6 GiB`). Only the final token `n_wait - 1` runs the full MTP
  layer to produce `q->mtp_hidden`.
- **Eager prefill MTP catch-up:** `rf_nemochonk_forward_prompt` calls `catch_up(f)` once at the end
  of prompt ingestion (via the fast KV-only prefix path + 1-token tail) so decode starts with
  `mtp_pos == pos` and full draft acceptance (`4.73 → 6.00` kept drafts at 4K).
- **Single-launch `rf_nemochonk_dual_rms_norm` (`src/kernels/nemochonk.hip`):** Fuses MTP's
  `enorm(embd)` and `hnorm(hidden)` into one `2 * rows`-WG launch (`-5` launches per 6-node tree
  draft round).

### 2. Fused `delta_gated`, DFS Verify Tree Walk, and Deferred Deep-Node GDP Replay (`a87c864`)

- **DFS tree traversal (`rf_nemochonk_tree_dfs_plan`):** Orders verify tree nodes depth-first so
  every linear parent → first-child edge (`order[step - 1] == parent`) keeps the `128 × 128` GDP
  state live in registers across steps with zero DRAM state reload; only branch roots (`<= 2` nodes
  in NemoChonk's 7-node tree) reload a saved parent state slot.
- **Fused `rf_nemochonk_delta_gated` (`94` VGPRs, `0` scratch):** Fuses `rf_nemochonk_gated_norm`
  into the GDP recurrence epilogue (`-32` launches/pass) and packs `(q_raw, k_raw)` into one shared
  wave reduction to halve L2-norm `ds_swizzle` steps.
- **Selective state materialization + single-launch 32-layer replay (`rf_nemochonk_delta_replay`,
  `93` VGPRs, `0` scratch):** On `nb >= 5` tree passes, `write_state_mask` materializes only depth
  `<= 1` (`keep = 1, 2`, covering zero- and one-draft rounds with zero replay). Deeper nodes log
  compact normalized rank-1 update tuples `(k_hat[128], g, delta[128])` (`2,320 B/head` vs
  `65,536 B/head` full state — **`28×` fewer DRAM write bytes**). When `keep >= 3`,
  `rf_nemochonk_forward_accept_tree` replays the 1–5 accepted steps past the deepest materialized
  ancestor across all `32 layers × 64 heads = 2,048` WGs in a single kernel launch (`~0.35 ms`).

### 3. Single-Decode / Wave-Transposed MXFP4 MoE Prefill and Long-Context DSA Prefill (`5470bfb`)

- **MXFP4 MoE prefill (`src/kernels/gemm.hip`):**
  - `moe_gemm_mxfp4_relu2_f16_kernel` (`131` VGPRs, `0` scratch) decodes each 32-weight MXFP4 block
    once per 32-K step and feeds both `k_sub = 0` (`lo`) and `k_sub = 1` (`hi`) `16×16×16` WMMA
    fragments without re-reading or re-unpacking the 17-byte block.
  - `moe_gemm_down_paired_fast_kernel` (`130` VGPRs, `0` scratch) exploits `rows % 256 == 0` in the
    pair-plane `down_exps` layout to replace `144` strided byte loads per `128-K` step with `8`
    coalesced 64-bit `uint2` loads (`8 rows × 2` pair-planes) + `2` `uint32_t` scale loads and an
    in-wave 3-step `8×8` `__shfl_xor` + `__builtin_amdgcn_perm` byte butterfly transpose.
- **Long-context DSA prefill (`src/kernels/nemochonk_attention.hip`):**
  - Widened `index_score_prefill_kernel` from 4 waves (`16 tok × 64 keys`) to 8 waves (`32 tok × 64
    keys`, `512 keys/WG`) with next-tile K register prefetch (`216` VGPRs, `28.5 KiB` LDS, `0`
    scratch), halving INT8 `idx_k` traffic across the prefill chunk.
  - Added `index_select_prefill_long_kernel` (`256` threads, `32,768 B` LDS = **`4` WGs/WGP** vs
    `1` WG/WGP at 1024 threads, `0` scratch): `float4`-vectorized 13-bit (`8,192`-bin) signed-float
    radix histogram + conditional 10-bit sub-bin Pass 1 refinement (`1,024` sub-bins over bits
    `18..9`, shrinking tie-bucket oversubscription `32×` at 96K–128K) + barrier-free wave-ballot
    `atomicAdd` candidate compaction + cooperative radix sort. Added `float4`-vectorized
    `index_select_short_kernel` for `tokens <= 16 && positions + tokens <= 32768`.
  - Unified sparse prefill MQA onto a `25,728 B` LDS (`5` WGs/WGP vs `2` WGs/WGP at `49.8 KiB`),
    4-wave D-split WMMA kernel (`attention_sparse_prefill_q4_kernel` / `f16_kernel`, `166` / `152`
    VGPRs, `0` scratch) that issues all 16 scattered K and V rows upfront in parallel across 128
    threads with no separate merge pass.

### 4. `0-ULP` Fused BF16 Router + `Q8_0` `latent_down` and Wide Sparse MoE (`62c1a9d`)

- **Single-launch `rf_nemochonk_router_latent_q8_0` (`src/kernels/nemochonk_sparse.hip`):** Fuses
  `router_bf16` (`512 × 3072`, `128` WGs) and `Q8_0` `latent_down` (`768 × 3072`, `192` WGs) into
  one `320`-WG (`1,280`-wave = exact `100%` of `gfx1151`'s `320` WG / `1,280` wave slots,
  `28–90` VGPRs across `T = 1..8`, `0` LDS, `0` scratch) kernel reading `s->shortcut` from hot
  L1/L2 in a single launch (`-29` launches/pass, `0-ULP` bit-identical).
- **Wide-batch `ColQ4K` & `col_moe_tail` (`T = 5..8`) + large-row `matvec_bf16_tokens`:**
  - `col_q4k_partial_kernel` keeps direct `float4` register FMA for `T <= 4` (`55–94` VGPRs) and
    upgrades `T = 5..8` from 4-column `#pragma nounroll` chunks to 1-float/lane wave-ballot +
    16-column unrolled prefetch (`93–120` VGPRs, `0` scratch, `0-ULP` batch-invariant).
  - `col_moe_tail_kernel` keeps zero-barrier L1 TCP reads for `T <= 4` (`routed_x <= 12 KiB`,
    `25–41` VGPRs) and stages `routed_x` in LDS (`1` barrier for `latent_k = 768`, `32`-row
    broadcast, `51–69` VGPRs) at `T >= 5`.
  - `matvec_bf16_tokens_kernel` (`src/kernels/ops.hip`) uses `8` waves/WG with `R = 2, 4` input
    reuse when `rows > 1024` while preserving `4` waves/WG `R = 1` (`128` WGs on 512-row routers)
    when `rows <= 1024`.

## Measured Results

All timings measured on an idle Strix Halo `gfx1151` GPU (`release` preset, 2027-01-01), comparing
baseline `main` (`d7a03b0`) against `nemochonk-first-principles`.

### 1. Kernel & Subsystem Microbenchmarks (`./build/release/bench/bench_nemochonk --tokens 20`)

| Benchmark | Baseline (`d7a03b0`) | Final (`nemochonk-first-principles`) | Change |
|---|---:|---:|---:|
| `dsa_pref_96k` (`64` tok @ `96K`, 8 layers) | `116,861.7 µs` | **`67,221.5 µs`** | **`-42.5%` (`1.74×`)** |
| `dsa_16k_q4` (`T=1`, 8 layers) | `433.2 µs` | **`413.3 µs`** | **`-4.6%`** |
| `attn16k_q4` (`T=1`, 8 layers) | `590.7 µs` | **`574.8 µs`** | **`-2.7%`** |
| `sp2k_wmma_q4` (`T=1`, 8 layers) | `138.7 µs` | **`133.6 µs`** | **`-3.7%`** |
| `router_bf16_t1` / `router_bf16_t4` (28 layers) | `541.7` / `597.8 µs` | **`533.9` / `586.9 µs`** | **`-1.4%` / `-1.8%`** |
| `moe_tail_q4_t1` / `moe_tail_q4_t4` (28 layers) | `2402.3` / `3360.7 µs` | **`2348.9` / `3331.9 µs`** | **`-2.2%` / `-0.9%`** |
| `moe_batch4` (28 layers) | `12,143.4 µs` (`191.7 GB/s`) | **`11,950.6 µs` (`194.8 GB/s`)** | **`-1.6%`** |
| `prefill_8k` (`512` tok @ `8K`, 8 attn layers) | `62,207.0 µs` | **`61,888.7 µs`** | **`-0.5%`** |

### 2. End-to-End Engine Throughput (`./build/release/bench/bench_engine`, `--reps 1`)

Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` +
`mtp-NemoChonk-Nano-95B-A7B-Preview-Q4K-imatrix.gguf`.

| Workload | Metric | Baseline (`d7a03b0`) | Final (`nemochonk-first-principles`) | Speedup |
|---|---|---:|---:|---:|
| `--prompt 512 --tokens 128` | Prefill | `1247.5 tok/s` | **`1310.1 tok/s`** | **`+5.0%`** |
| | Plain decode | `69.8 tok/s` | **`70.7 tok/s`** | **`+1.3%`** |
| | Tree-MTP drafted | `208.8 tok/s` (`5.35` kept) | **`224.6 tok/s`** (`5.35` kept) | **`+7.6%`** |
| `--prompt 4096 --tokens 64` | Prefill | `1498.4 tok/s` | **`1595.3 tok/s`** | **`+6.5%`** |
| | Plain decode | `61.5 tok/s` | **`68.8 tok/s`** | **`+11.9%`** |
| | Tree-MTP drafted | `148.5 tok/s` (`4.73` kept) | **`240.6 tok/s`** (`6.00` kept) | **`+62.0%` (`1.62×`)** |
| `--prompt 8192 --tokens 32` | Prefill | `1424.5 tok/s` | **`1588.6 tok/s`** | **`+11.5%`** |
| | Plain decode | `54.1 tok/s` | **`68.9 tok/s`** | **`+27.4%`** |
| | Tree-MTP drafted | `122.4 tok/s` (`5.20` kept) | **`230.7 tok/s`** (`5.20` kept) | **`+88.5%` (`1.88×`)** |
| `--prompt 32768 --tokens 32` | Prefill | `1355.6 tok/s` | **`1566.9 tok/s`** | **`+15.6%`** |
| | Plain decode | `52.0 tok/s` | **`67.0 tok/s`** | **`+28.8%`** |
| | Tree-MTP drafted | `115.2 tok/s` (`5.20` kept) | **`225.7 tok/s`** (`5.20` kept) | **`+95.9%` (`1.96×`)** |

### 3. Real CLI Generation (`./build/release/src/rifosh generate`, `-n 256`, Exact `0`-Byte Diff)

| Workload | Baseline (`d7a03b0`) | Final (`nemochonk-first-principles`) | Speedup | Output Parity |
|---|---:|---:|---:|---|
| Greedy C23 quicksort (`effort=low`, 47 prompt tok) | `78.87 tok/s` (`3.246 s`, `12.68 ms/tok`) | **`90.09 tok/s`** warm (`2.842 s`, `11.10 ms/tok`; `84.05` cold after 32K) | **`+14.2%`** | `0` bytes diff (`124/218 = 56.9%`, `1.95 tok/pass`) |
| Sampled `[THINK]` sorting proof (`effort=high`, `--temp 1.0 --min-p 0.005 --seed 42`, 54 prompt tok) | `80.34 tok/s` (`3.186 s`, `12.45 ms/tok`) | **`86.26 tok/s`** (`2.968 s`, `11.59 ms/tok`) | **`+7.4%`** | `0` bytes diff (`106/164 = 64.6%`, `1.71 tok/pass`) |

`./tools/bench.sh` passed within its `5%` baseline tolerance across all suites, and zero VGPR
scratch (`0` spills) was verified across all **1,335** compiled GPU kernels.

## Dead Ends and Negative Results

1. **Lossy Hadamard-rotated `3.50-bpw HQ3_A` and `4.50-bpw HQ4_A` on MoE `latent_down` (`768 ×
   3072`) + `latent_up` (`3072 × 768`):**
   - `ffn_latent_down` and `ffn_latent_up` are `Q8_0` (`140.4 MB` trunk + `5.0 MB` MTP). Applying
     in-register `256`-point Walsh–Hadamard rotation + `3.50-bpw HQ3_A` (`112 B/256` weights with
     closed-form least-squares scale refinement; `15/15` `test_family_nemochonk` passing) lifted
     plain decode `69.8 → 72.5 tok/s` (`512`) / `68.3 → 70.5 tok/s` (`4096`), greedy quicksort
     `90.09 → 94.07 tok/s` (`2.11 tok/pass`), and 4K drafted `229.9 tok/s`.
   - **Why it failed on sampled `[THINK]`:** Unlike `3072 → 8192` `GDP q+k+v+gate` (an
     overcomplete expansion where `Q3_A` works cleanly), `3072 → 768 → 3072` is a **`4×` linear
     information bottleneck** shared by all 512 routed experts. Even after Hadamard rotation,
     3-bit Gaussian Lloyd–Max quantization has a theoretical floor of `19.35%` RMSE; across 28 MoE
     layers this shifted high-entropy `[THINK]` logits relative to the frozen `Q8_0`-trained MTP
     drafter, dropping `seed 42` acceptance from `64.6%` (`1.71 tok/pass`, `14/149` backoff passes)
     to `57.2%` (`1.45 tok/pass`, `49/176` backoff passes → **`83.69 → 73.71 tok/s`**).
   - Upgrading to `4.50-bpw HQ4_A` (`144 B/256` weights, `9.7%` RMSE = `4×` lower MSE, coalesced
     `uint4` loads) recovered sampled `[THINK]` to `82.52 tok/s` (`1.63 tok/pass`, plain decode
     `72.1 / 70.3 tok/s`), but still perturbed greedy quicksort's Tree-MTP branching trajectory
     (`218 → 227` drafts → **`76.39 tok/s`**). Losing `0.08 tok/pass` costs `~1.0 ms/tok`,
     outweighing a `68 MB / 200 GB/s = 0.34 ms` DRAM saving. Reverted in favor of `0-ULP` lossless
     `rf_nemochonk_router_latent_q8_0`.
2. **Hybrid n-gram tail grafting (`rf_lookup_propose_after`) onto short neural MTP chains:**
   - Grafting `3..5`-gram suffix lookup tokens onto neural MTP chains when `n_neural < 3` regressed
     greedy quicksort `90.33 → 85.60 tok/s` (`56.9% → 42.1%` acceptance) and sampled `[THINK]`
     `81.28 → 65.64 tok/s` (`64.6% → 38.6%` acceptance). When the neural MTP drafter stops early due
     to high entropy, uncalibrated n-gram tails mostly miss while widening the target verify batch.
3. **MoE prefill `Pack96 / groups=1 / BK=64` and `groups=3` (`180` VGPRs):**
   - `groups = 1, BK = 64` doubled `X` activation traffic and regressed 4K prefill `1514.1 → 1474.8
     tok/s`; `groups = 3` raised VGPRs to `180` (`8` waves/SIMD) and regressed 4K prefill `1514.1 →
     1492.8 tok/s`. Keeping `groups = 2` (`130–131` VGPRs = `12` waves/SIMD) won (`1595–1605
     tok/s`).
4. **Multi-row (`R >= 2`) small-matrix GEMV, serial `ctz` gather in `ColQ4K`, and `T <= 4` LDS
   barriers in `col_moe_tail_kernel` on `gfx1151`:**
   - Using `8` waves/WG with `R = 2..4` on `512`-row BF16 routers or `768`-row `latent_down`
     launched only `16–48` WGs across `40` CUs, starving CUs and regressing `router_bf16_t4`
     `597.8 → 1589.3 µs` (`2.66×` slower). Keeping `4` waves/WG `R = 1` (`128 + 192 = 320` WGs =
     `100%` of `gfx1151`'s WG slots) while gating `8`-wave `R = 2..4` at `rows > 1024` restored
     `586.9 µs`.
   - Replacing `ColQ4K`'s 16-load unrolled `uint16_t` burst with a 4-way `while (mask != 0)` `ctz`
     loop capped in-flight global loads per wave at `<= 4`, and adding LDS staging barriers to
     `col_moe_tail_kernel` at `T <= 4` (where `routed_x` is `3–12 KiB`, already resident in each
     WGP's `32 KiB` L1 TCP cache) added 87 barriers/pass (`90.09 → 71.01–78.26 tok/s`). Gating
     both the 1-float/lane 16-load wave-ballot path and 1-barrier LDS `routed_x` staging at `T >= 5`
     kept `T <= 4` at full speed (`90.09` / `86.26 tok/s`) while accelerating wide `T = 7` tree
     batches (`240.6 tok/s` @ 4K).

## Open Questions and Next Steps

- **First-run cold page-cache / DPM clock ramp on CLI `rifosh generate`:** After a `16.6 s` CPU-only
  model load with the GPU idle under `power_dpm_force_performance_level = auto`, the first short
  256-token decode pass runs ~6–7% slower (`84.0–87.7 tok/s`) than a back-to-back warm pass
  (`90.09 tok/s`). A tiny async GPU warmup kernel overlapped with the final GGUF tensor uploads
  could pre-wake GFXCLK/FCLK before token 0.
- **Offline Hessian-calibrated EXL3 dense projections + stock MXFP4 sparse MoE hybrid:** On-load
  data-free quantization cannot touch the `3072 → 768 → 3072` MoE latent bottleneck without
  shifting MTP acceptance, whereas an activation/Hessian-calibrated (`imatrix` / EXL3) checkpoint
  for dense `attn_qkv/o`, `up_shexp`, and `latent_down/up` could potentially preserve logit
  calibration at 3.5–4.5 bpw.
- **Strix Halo XDNA 2 NPU (`/dev/accel/accel0`) sidecar offload:** Explore whether low-bandwidth,
  SRAM-resident sidecars (vision patch encoder prefill, DSA INT8 lightning-indexer scoring, or
  1-bit shortlist screening) can overlap on XDNA 2 without contending for the iGPU's 240 GB/s
  memory bus (tracked in [backlog.md](backlog.md)).

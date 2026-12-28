# NemoChonk Nano: Chunkwise Parallel WY-WMMA Gated Delta Rule Prefill (Venture 6)

Date: 2026-12-28
Hardware: AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S `gfx1151`, 40 CUs, 32 MiB MALL, 128 GB LPDDR5X)
Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q4K.gguf` (49 GB) and `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf` (50 GB)

## Goal

Venture 6 from the [roofline & extrapolation notes](2026-12-27-nemochonk-roofline.md) targeted two prefill bottlenecks on NemoChonk Nano:

1. **Venture 6A — Chunkwise parallel WY Gated Delta Rule (GDP) prefill:** NemoChonk has 32 GDP layers (3 delta micro-steps per token, $H = 24$ heads, $D = 128$, $V = 64$). The exact serial prefill kernel (`delta_prefill_kernel`) runs $3 \times 4096 = 12{,}288$ sequential rank-1 updates per head, taking `435.04 ms` across 32 layers at $T = 4096$ (~14.4% of total 4k prefill wall time).
2. **Venture 6B — Sparse prefill `down_exps` K-tile skipping:** Testing whether `moe_gemm_down_paired_kernel` can skip all-zero 16-wide K-tiles across 32-pick expert tiles (`RF_MOE_TILE = 32`) after clamped $\text{ReLU}^2$.

## 1. Venture 6A: Two-Stage Chunkwise WY-WMMA (`src/kernels/nemochonk_delta_wy.hip`)

### Mathematical formulation

Within a chunk of $C_T = 16$ tokens ($M = 48$ micro-steps, with cumulative log-decay $G_u = \sum_{j \le u} g_j$, step-0 decay only per token, and step weights $\beta_u = \sigma(\text{beta}_u)$), the 48 sequential Householder-like updates

$$S_u = e^{g_u} S_{u-1} + k_u \beta_u (v_u^\top - k_u^\top e^{g_u} S_{u-1})$$

collapse into the chunkwise WY representation (Yang et al., FLA / Gated DeltaNet):

- $L_{ij} = \beta_i e^{G_i - G_j} (k_i \cdot k_j)$ for $i > j$ (strictly lower triangular $48 \times 48$),
- $T = (I + L)^{-1}$ (computed by 16×16 block forward substitution on the 3 diagonal blocks + 4 F16 WMMA passes for the 3 off-diagonal blocks),
- $W = T \, (\operatorname{diag}(\beta \odot e^G) K) \in \mathbb{R}^{48 \times 128}$, $U = T \, (\operatorname{diag}(\beta) V) \in \mathbb{R}^{48 \times 64}$,
- $A_{t,j} = e^{G_{3t+2} - G_j} (q_t \cdot k_j)$ for $j \le 3t + 2$ ($16 \times 48$), $Q_{\text{sc}, t} = e^{G_{3t+2}} q_t$ ($16 \times 128$),
- $\tilde{K}_j = e^{G_{\text{end}} - G_j} k_j$ ($128 \times 48$ transposed), $\text{decay} = e^{G_{\text{end}}}$.

Across chunks, the recurrence reduces to pure matrix multiplications over $S \in \mathbb{R}^{128 \times 64}$ (kept in F32 registers):

$$D = U - W S, \qquad O = \frac{1}{\sqrt{D}}(Q_{\text{sc}} S + A D), \qquad S \leftarrow \text{decay} \cdot S + \tilde{K}^\top D.$$

### Architecture trade-offs measured at $T = 4096$, 32 GDP layers

| Variant | 32-layer ms | Speedup | Scratch | Accuracy (`out_rel`) | Notes |
|---|---:|---:|---:|---:|---|
| Exact serial `delta_prefill_kernel` | 435.04 ms | 1.00× | 0 MiB | 0 (ref) | Exact F32, 96 WGs |
| 1-stage fused WY (`probe_v6_fused`) | 457.86 ms | 0.95× | 0 MiB | ~5e-4 | 48 WGs serialize all 256 chunks (13 barriers/chunk) |
| Associative 2-stage (`D = T(BV - KS)` in scan) | 202.60 ms | 2.15× | ~10 MiB | ~5e-4 | Moving `V` & `T@rhs` into 48-WG scan inflated scan `24 → 108 ms` |
| 2-stage 21-bit Dekker WY (`tc=12`, `31.6 KiB` LDS) | 282.25 ms | 1.54× | 20.0 MiB | `1.97e-6` | 3-term F16 WMMA (`prep=233 ms`, `scan=63 ms`), 4k prefill `1434.7 tok/s` (`+5.7%`) |
| **2-stage F16 WY (`tc=16`, shipped)** | **146.46 ms** | **2.97×** | **13.3 MiB** | **`5.73e-4`** | **`grid=(heads, nc)` L2 `mixed` sharing, MALL-resident `13.3 MiB`, `0 B` VGPR scratch** |

Key hardware lessons:
- **Two-stage split beats 1-stage fused by 3.1×** because Stage 1 (`delta_wy_prep_kernel`, `grid = (24, 16) = 384` WGs) saturates all 40 CUs in parallel across chunks and heads while Stage 2 (`delta_wy_scan_kernel`, `grid = (24, 2) = 48` WGs) only touches compact precomputed matrices (`24.4 ms` across all 32 layers).
- **Tile size `TILE_CHUNKS = 16` (`256` tokens, `13.3 MiB`)** is the exact L3/MALL sweet spot on Strix Halo's 32 MiB MALL (`tc=4: 217.3 ms`, `tc=8: 169.4 ms`, `tc=16: 146.5 ms`, `tc=32: 187.8 ms`).
- **Grid order `(heads, nc)`** keeps all 24 heads of chunk $c$ co-scheduled so they share the same 1.08 MiB slice of `mixed` in L2.
- **Zero VGPR scratch:** `delta_wy_prep_kernel` uses 80 VGPRs and 32,384 B LDS; `delta_wy_scan_kernel` uses 178 VGPRs and 12,288 B LDS (`no_scratch.sh` clean).

### Quality and end-to-end prefill results

Dispatch in `gdp()` (`src/rf_nemochonk_forward.c`): enabled on non-rewindable prefill passes (`!f->exact_batch && f->n > RF_BATCH_MAX && !f->o.llama_rounding && f->o.trace == nullptr`), preserving bit-exact `rf_nemochonk_delta` for decode, speculative verify (`T <= 16`), `llama_rounding`, and trace dumps.

- **Golden model parity (`test_nemochonk_golden`, `a_prefill_pass_matches_batches` on `MXFP4_MOE.gguf`, 40 tokens vs `T = 8` exact batches):**
  - **KL divergence = `1.03e-8`** (100× tighter than the `1e-6` gate; exact next-token argmax `180207 / 180207`, max logit diff `0.00631`).
- **End-to-end `bench_engine` on `MXFP4_MOE-Q4K.gguf` (median of 2):**

| Prompt length | Baseline serial GDP | Chunkwise WY-WMMA GDP | Speedup | Time saved |
|---|---:|---:|---:|---:|
| 4096 tokens | `1357.7 tok/s` (3.017 s) | **`1529.8 tok/s`** (2.677 s) | **`+12.7%`** | **340 ms** |
| 8192 tokens | `1339.0 tok/s` (6.118 s) | **`1486.7 tok/s`** (5.510 s) | **`+11.0%`** | **608 ms** |
| Decode (32 tok) | `63.2 tok/s` | `63.2 tok/s` | unchanged | — |

## 2. Venture 6B: Empirical Sparsity Check on Prefill `down_exps` (Negative Result)

Before modifying `moe_gemm_down_paired_kernel`, we instrumented real 2048-token NemoChonk prefill activations (`ffn_moe_relu_sqr` grouped by `ffn_moe_topk` into `RF_MOE_TILE = 32` pick tiles across sampled MoE layers, `893` 32-pick tiles / `1523` 16-pick tiles):

| Granularity | Measured zero rate |
|---|---:|
| Per-element (`ff[p, k] == 0`) | **86.70%** |
| All-zero single K-column across a 32-pick tile | **46.26%** |
| All-zero 16-wide K-tile across a 32-pick tile | **0.23%** |
| All-zero 16-wide K-tile across a 16-pick tile | **0.35%** |
| All-zero 32-wide K-tile across a 32-pick tile | **0.03%** |

**Conclusion:** Even though tokens routed to the same expert strongly share dead neurons (`46.26%` all-zero single K-columns vs `0.867^32 = 1.0%` i.i.d.), the probability that 16 consecutive K-columns are simultaneously zero across 32 picks is only **0.23%**. Skipping 16-wide WMMA K-tiles in `moe_gemm_down_paired_kernel` would add branch overhead for essentially zero skipped work, so we intentionally leave `moe_gemm_down_paired_kernel` unchanged.

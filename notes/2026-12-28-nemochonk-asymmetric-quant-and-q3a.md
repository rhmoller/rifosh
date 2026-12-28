# NemoChonk Venture 3: Asymmetric Role-Aware Quantization & On-Load `Q3_A` GDP Projection (2026-12-28)

## Summary

Audited the post-Ventures-1/2 decode byte budget of NemoChonk Nano 95B-A7B on Strix Halo
(`gfx1151`, 128 GB), benchmarked cold-DRAM EXL3 (`3.5 / 3.0 / 2.5 bpw`) and RaBitQ-screened
`Q8_0` vs `Q6_K` LM heads across `T = 1, 5, 7, 512`, measured role-by-role 3-bit KL
sensitivity against stock `Q8_0`, and shipped **on-load 3.50-bpw asymmetric `Q3_A` quantization
for GDP input projections (`q, k, v, gate`)** (`src/kernels/nemochonk_q3a.hip`).

### What Shipped
- **On-load `Q3_A` (112 B / 256 weights = 3.50 bpw, 16-byte aligned)** for all 32 GDP layers'
  `q, k, v, gate` (`18,432 × 3,072` per layer):
  - Shares `Q4_K`'s exact 16-byte header (`f16 d`, `f16 dmin`, packed 6-bit `sc[8]` and `mn[8]`)
    plus 8 × 12-byte (`3 × uint32_t`) sub-blocks packing 5 even/odd 3-bit weight pairs per word
    plus the 16th pair in bit 15 / bit 31 bit-planes.
  - Built on GPU at model load from either `RF_Q4_K` or `RF_Q8_0` (~9 ms total, 756 MiB device
    buffer, 104 KiB scratch). Prefill (`T > 16`) keeps the original `Q4_K` / `Q8_0` WMMA GEMM.
  - **Algebraic FP16 `v_dot2_f32_f16` matvec (`0x3C003C00` trick):** unpacks each weight pair to
    `p_i = 1.0 + q_i/8.0 ∈ [1.0, 1.875]` via `((u & 0x03800380U) | 0x3C003C00U)` with zero
    integer-to-float conversions and zero subtraction, evaluating
    `(8·eff_s)·Σ(p_i·x_i) - (8·eff_s + eff_m)·Σ x_i` over L1-cached pre-converted `half2` inputs.
  - **0 B VGPR scratch** across all kernels (`39–112` VGPRs, `12–16` waves/SIMD) and **0-ULP
    bit-invariant across `T = 1..16`** (verified in both `test_nemochonk_ops` and full-model
    `T = 5` vs `T = 1` logit checks).

## Empirical Architecture Findings

### 1. Remaining Decode Byte Budget & Cold-DRAM EXL3 Study (`>= 192 MiB`, 6× MALL)

After Ventures 1 (`up_screen`) and 2 (`ColQ4K` + pair-plane `down_exps`), `GDP q+k+v+gate` is
the single largest remaining dense byte consumer (`972 MiB` in `MXFP4_MOE-Q4K`, `1,824 MiB` in
stock `MXFP4_MOE`):

| Projection Group (`MXFP4_MOE-Q4K` size) | `T = 1` `Q8_0` | `T = 1` `Q4_K` | `T = 1` `EX3.5` | `T = 1` `EX3.0` | `T = 1` `EX2.5` | `T = 5` `Q4_K` | `T = 5` `EX3.0` | `T = 7` `Q4_K` | `T = 7` `EX3.0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense subtotal (`1,438 MiB` `Q4_K`) | 13.43 ms | 7.46 ms | 6.39 ms | **5.70 ms** | 5.24 ms | 8.64 ms | 8.37 ms | 11.06 ms | **8.45 ms** |
| `MoE latent_down+up` (`134 MiB` `Q8_0`) | 0.83 ms | **0.55 ms** | — | 0.76 ms | — | **0.84 ms** | 1.15 ms | — | — |
| `GDP q+k+v+gate` prefill `T = 512` (32L) | — | 60.62 ms | 61.12 ms | 60.80 ms | 64.02 ms | — | — | — | — |

Key EXL3 findings:
- **Plain `T = 1` decode:** Offline Hessian-calibrated EXL3 3.0 bpw on the `1,438 MiB` dense
  projections (keeping narrow `GDP o` in `Q4_K`) would save `1.86 ms/tok` (`+13.3%` plain).
- **Speculative `T = 5` Tree-MTP verify:** EXL3 WMMA16 is trellis-decode-bound and flat from
  `T = 5..16`, saving only **`0.27 ms` (`+1.0%`)** over `Q4_K` at `T = 5` (though `-2.61 ms` at
  `T = 7` lookup bursts).
- **Routed `up_exps` (`28 × 10 × 4096 × 768`):** Venture 1's shipped RaBitQ `up_screen` MXFP4
  **already beats EXL3** at both `T = 1` (`1.07 ms` vs `1.30 ms` EX3.0 / `1.19 ms` EX2.5) and
  `T = 5` (`4.56 ms` vs `6.14 ms` EX3.0 / `5.50 ms` EX2.5), while keeping exact 4.25-bpw MXFP4
  on active neurons.
- **RaBitQ-screened LM head (`Q8_0` vs `Q6_K`, real hidden states):**
  - Greedy (`margin = 0`): `Q6_K = 0.676 / 1.381 / 1.595 ms` vs `Q8_0 = 0.709 / 1.432 / 1.651 ms`
    at `T = 1 / 5 / 7` (**`+0.033 / +0.051 / +0.056 ms`** for full `Q8_0` precision!).
  - Sampled (`min_p = 0.005`): `Q6_K = 1.043 / 3.779 / 4.402 ms` vs `Q8_0 = 1.094 / 4.278 / 4.885 ms`.
  - Slack bounds and survivor counts are identical (`~48.5k` greedy / `~178k` sampled at `T = 1`),
    so `Q8_0` `output.weight` is effectively free under RaBitQ screening.

### 2. Role-by-Role 3-Bit Sensitivity Study (vs Stock `Q8_0`, 32 Real Tokens)

`GDP q+k+v+gate` is **4.6–12× more robust to 3-bit quantization** than every other dense
projection (`q/k` are immediately L2-normalized; `v/gate` pass through conv+SiLU+recurrence/RMSNorm):
- `GDP q+k+v+gate` symmetric 3-bit (`g = 32`): `mean_KL = 0.00961`
- **`GDP q+k+v+gate` asymmetric affine `Q3_A` (`g = 32`, `3.50 bpw`):** **`mean_KL = 0.00251`**
  (3.8× lower KL than symmetric 3-bit; `32/32` top-1)
- Adding `up_shexp + dense_up` to `Q3_A`: doubles KL (`0.00398 -> 0.00785`, `max_KL 0.054`)
- `MQA / O` at 3-bit: `mean_KL = 0.01597` (`max_KL 0.145`)

### 3. Cold-DRAM `Q3_A` L1 `v_dot2_f32_f16` vs `Q4_K` (`32 × 18432 × 3072`)

| `T` | `Q4_K` (`972 MiB`) | `Q3_A` (`756 MiB`, plan) | Saved | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 4.79 ms (203.1 GB/s) | **3.85 ms** (196.2 GB/s, `R=1, unr=2`) | `+0.94 ms` | `+19.6%` |
| 2 | 5.20 ms (186.8 GB/s) | **3.98 ms** (190.1 GB/s, `R=1, unr=2`) | `+1.22 ms` | `+23.5%` |
| 3 | 5.17 ms (188.1 GB/s) | **3.99 ms** (189.3 GB/s, `R=1, bar=0`) | `+1.18 ms` | `+22.8%` |
| 4 | 5.88 ms (165.3 GB/s) | **4.37 ms** (172.9 GB/s, `R=1, bar=2`) | `+1.51 ms` | `+25.7%` |
| 5 | 5.38 ms (180.6 GB/s) | **4.79 ms** (158.0 GB/s, `R=3, bar=2`) | `+0.59 ms` | `+11.0%` |
| 6 | 7.07 ms (137.4 GB/s) | **5.15 ms** (146.8 GB/s, `R=1, bar=2`) | `+1.92 ms` | `+27.2%` |
| 7 | 7.01 ms (138.8 GB/s) | **5.22 ms** (144.9 GB/s, `R=3, bar=2`) | `+1.79 ms` | `+25.5%` |
| 8 | 7.87 ms (123.6 GB/s) | **5.50 ms** (137.5 GB/s, `R=3, bar=2`) | `+2.37 ms` | `+30.1%` |

## Live End-to-End Quality & Speed Measurements

### Coherent-Token Live GPU KL (32 Prefill + 32 Eval Tokens)

| Model | Variant vs Base | `mean_KL` | `max_KL` | Top-1 | `T=5` vs `T=1` |
|---|---|---:|---:|---:|---|
| `MXFP4_MOE.gguf` (stock `Q8_0`) | `up_screen` only | `0.00350` | `0.03864` | 31/32 | — |
| `MXFP4_MOE.gguf` (stock `Q8_0`) | **`gdp_q3` only** | **`0.00168`** | **`0.01060`** | **32/32** | — |
| `MXFP4_MOE.gguf` (stock `Q8_0`) | `gdp_q3 + up_screen` | `0.00480` | `0.06851` | 31/32 | **EXACT 0-ULP** |
| `MXFP4_MOE-Q4K.gguf` (`Q4_K`) | `up_screen` only | `0.00584` | `0.03379` | 32/32 | — |
| `MXFP4_MOE-Q4K.gguf` (`Q4_K`) | **`gdp_q3` only** | **`0.00983`** | `0.16568` | **32/32** | — |
| `MXFP4_MOE-Q4K.gguf` (`Q4_K`) | `gdp_q3 + up_screen` vs `up_screen` | `0.00972` | `0.06382` | **32/32** | **EXACT 0-ULP** |

### End-to-End Throughput (`bench_engine` + `bench_ventures`)

| Setup | Baseline (pre-V3) | Venture 3 (`gdp_q3`) | Delta |
|---|---:|---:|---:|
| `MXFP4_MOE-Q4K` plain decode (128 prompt) | `64.9 tok/s` | **`68.9 tok/s`** | **`+6.2%`** |
| `MXFP4_MOE-Q4K` + Tree-MTP (5-workload mean) | `104.4 tok/s` | **`107.6 tok/s`** | **`+3.0%`** |
| — `quicksort_g` / `verbatim_edit` / `verbatim_code` | `85.8 / 96.3 / 151.1` | **`89.5 / 98.7 / 156.9`** | `+4.3 / +2.5 / +3.8%` |
| — `code_t0.7` / `prose_t1.0` | `108.1 / 80.8` | **`115.0 / 77.8`** | `+6.4 / -3.7%` |
| `MXFP4_MOE-Q4K` + DFlash2-Code (5-workload mean) | `87.2 tok/s` | **`89.3 tok/s`** | **`+2.4%`** |
| — `verbatim_code` (DFlash2-Code) | `154.5 tok/s` | **`157.4 tok/s`** | `+1.9%` |
| Stock `MXFP4_MOE` (`Q8_0`) plain decode (128 prompt) | `~46.5 tok/s` | **`58.6 tok/s`** | **`+26%`** |
| Stock `MXFP4_MOE` (`Q8_0`) + Tree-MTP (5-workload mean) | — | **`99.4 tok/s`** | `quicksort 89.6`, `verbatim_code 154.5` |

## Future Offline Checkpoint Recommendation

If an offline Hessian-calibrated mixed checkpoint is ever produced for NemoChonk Nano, the
optimal asymmetric recipe supported by these measurements is:
- **`EXL3 3.0 bpw`** on `GDP q+k+v+gate` (`972 -> 648 MiB`, or keep on-load `Q3_A` at 756 MiB
  for better `T = 5` verify speed!)
- **`Q4_K` (imatrix)** on `up_shexp`, `dense_up`, `down_shexp`/`dense_down` (`ColQ4K`), `MQA`,
  `GDP o`, and `latent_down`/`latent_up`
- **`MXFP4`** on routed `up_exps` (screened by Venture 1 `up_screen`) and `down_exps` (pair-plane
  sparse)
- **`Q8_0`** on `output.weight` (screened by RaBitQ at `+0.033 ms` greedy overhead)

## Verification

- `./build/release/tests/test_nemochonk_ops -f q3a`: exact `< 1e-4` match vs CPU `Q3_A` reference
  for both `RF_Q4_K` and `RF_Q8_0` sources, and 0-ULP bit-invariance across `T = 1..8, 12, 16`.
- `kernels.no_scratch`: `0 of 1142 kernels use scratch`.
- Full `./tools/check.sh commit` green (18/18).

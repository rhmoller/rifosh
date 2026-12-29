# Venture 11: Cross-Model Backports to Qwen4 35B-A3B and Inkling 2 Mini (2026-12-29)

Backported two zero-quality-loss algorithmic wins developed for NemoChonk onto Qwen4 35B-A3B
and Inkling 2 Mini on Strix Halo (`gfx1151`, ROCm 10.2).

## 11A. Chunkwise WY-WMMA Gated DeltaNet Prefill (`src/kernels/qwen4_delta_wy.hip`)

Qwen4 35B-A3B has 30 Gated DeltaNet layers (`v_heads = 32`, `k_heads = 16`, `128 × 128` state
per head, 1 step/token). Previously, prefill ran the sequential token-by-token recurrence
(`delta_kernel<true, false>`).

Implemented `rf_qwen4_delta_prefill_wy` (`CT = 16`, `TILE_CHUNKS = 16` → `256` tokens/tile,
`8.25 MiB` scratch fitting inside Strix Halo's 32 MiB MALL and carved inside `carve_deltanet`'s
existing union scratch region with **0 extra VRAM**):
- **Stage 1 (`qwen4_wy_prep_kernel`, grid `(32, n_chunks)`, 4 waves)**: computes strictly
  lower-triangular `16×16` `L`, causal `16×16` `A`, `Q_sc = exp(G) Q`, single-wave triangular
  inverse `T = (I + L)^{-1}`, transposed `K_tilde_t`, and `W = T (B exp(G) K)`, `U = T (B V)`
  via F16 WMMA.
- **Stage 2 (`qwen4_wy_scan_kernel`, grid `(32, 4)`, 4 waves)**: keeps each head's `128×32`
  state tile in F32 registers across chunks, overlapping `Q_sc @ S` (waves 0–1) with
  `D = U - W @ S` (waves 2–3), then computing `O = (Q_sc S + A D) / sqrt(128)` and
  `S = decay * S + K_tilde_t @ D`.
- Supports both `k_head_grouped = false` (GGUF) and `k_head_grouped = true` (EXL3), 0 VGPR
  scratch, verified `< 2e-3` relative RMS error across multi-tile non-aligned chunks and ring
  wraparound (`test_qwen4_ops::delta_prefill_wy_matches_exact`).
- Wired into `delta_rule()` (`src/rf_qwen4_forward.c`) for prefill (`f->n >= 64 &&
  !f->o.llama_rounding && f->o.trace == nullptr`; below 64 tokens the single-launch scalar F32
  kernel is faster and avoids F16 rounding noise on short chunks).

## 11B. Model-Agnostic RaBitQ LM-Head Screen (`src/rf_screen.h`, `src/kernels/lm_screen.hip`)

Generalized our deduplicated two-stage LDS-staged RaBitQ LM-head screen (Venture 7) to:
- `k = 2048` (Qwen4: 2-round `2 × 1024`-pt WHT; `129.1 MiB` table vs `417 MiB` `Q6_K` output
  head; `2.1 MiB` scratch).
- `k = 2304` (Inkling: 2-round `9 × 256`-pt WHT; `116.9 MiB` table vs `378 MiB` `Q6_K` output
  head; `1.7 MiB` scratch).
- `Q6_K`, `Q4_K`, and `Q8_0` weights, arbitrary non-multiple-of-256 `rows` (Inkling's `200,058`
  active rows with `logits_stride = 201,024`), and exact optional `logit_softcap` (exact inverse
  `softcap * atanhf(tanhf(lmax / cap) + margin / cap)` for `min_p` pruning, float32 saturation
  tie preservation for `argmax`, and bit-identical `tanhf(v * inv_cap) * cap` on survivor write).
- Wired into:
  - **Qwen4** (`rf_qwen4.c`, `rf_qwen4_forward.c`, `rf_qwen4_forward_dflash.c`,
    `rf_engine_qwen4.c`): main `output()` (greedy & `min_p` via `.set_screen_margin`), plus
    MTP (`mtp_pass`) and DFlash2 (`block`) draft heads (`margin = -6.0`).
  - **Inkling** (`rf_inkling_model.c`, `rf_inkling_forward.c`, `rf_engine_inkling.c`): main
    `project_output()` (greedy & `min_p` via `.set_screen_margin`, skipping the redundant
    `rf_softcap` launch when screened).
- 0-ULP bit-exact (`test_ops::lm_screen_matches_exact_q6k_q4k_q8_0`), 0 VGPR scratch.

## Measured End-to-End Speedups (`bench_engine`, median of 2)

| Model | Metric | Baseline | After Venture 11 | Gain |
|---|---|---:|---:|---:|
| **Qwen4 35B-A3B** (`Q4_K_M`, 1024-tok prompt) | Prefill | `1922.8 tok/s` | **`2062.7 tok/s`** | **`+7.3%`** |
| **Qwen4 35B-A3B** (`Q4_K_M`) | Decode | `61.2 tok/s` | **`67.2 tok/s`** | **`+9.8%`** |
| **Qwen4 35B-A3B** (`Q4_K_M` + MTP `Q4_K_M`) | Drafted | `171.8 tok/s` (5.05 kept) | **`185.0 tok/s`** (5.05 kept) | **`+7.7%`** |
| **Qwen4 35B-A3B** (`Q4_K_M` + DFlash2 `BF16`) | Prefill / Drafted | — | **`2107.5` / `192.5 tok/s`** (5.68 kept) | — |
| **Inkling 2 Mini** (`Q4_K_M`, 512-tok prompt) | Decode | `52.0 tok/s` | **`55.9 tok/s`** | **`+7.5%`** |
| **Inkling 2 Mini** (`Q4_K_M` + DSpark `Q8_0`) | Drafted | `121.5 tok/s` (5.35 kept) | **`125.6 tok/s`** (5.35 kept) | **`+3.4%`** |

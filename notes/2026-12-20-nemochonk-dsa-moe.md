# NemoChonk DSA (sparse attention >2048) and MoE tail / router fusion

Date: 2026-12-20.

## What changed

### 1. Dynamic Sparse Attention (DSA, `>2048` positions)

- **Loader (`src/rf_nemochonk.h`, `src/rf_nemochonk.c`)**: validates `attention.indexer.top_k ==
  2048` (`RF_NEMOCHONK_INDEXER_TOP_K`) on both trunk and MTP drafter.
- **Indexer K cache (`src/rf_nemochonk_forward.c`)**: added per-attention-layer `uint16_t *idx_k`
  (`kv_cap x 128` F16) inside the growable `kv_device` block (for all 8 trunk MQA layers and the
  MTP layer), populated every pass via `y->index_k` fused into the Q/K/V `products()` launch +
  `rf_layer_norm(..., m->norm_eps, nullptr, st->idx_k + at_idx)`.
- **GPU kernels (`src/rf_nemochonk_ops.h`, `src/kernels/nemochonk_attention.hip`)**:
  - `rf_nemochonk_indexer_score`: 16-lane-per-key coalesced F16 lightning-indexer scorer (tiling
    up to 4 tokens per workgroup), computing
    `sum_{h=0..3} max(0, q[t, h] . k_f16[p]) * (w[t, h] / sqrt(512))` and `-INFINITY` past the
    causal boundary.
  - `rf_nemochonk_indexer_select`: 4-pass 8-bit radix select over signed IEEE-754 scores via
    `order_key(score + 0.0f)` (preserving total order for negative `w[t, h]` and matching
    `ggml_top_k`'s lower-index tie-break), emitting the top-2048 positions in ascending order.
  - `rf_nemochonk_attention_sparse`: batch-invariant f32 split-merge MQA attention attending to
    the selected `min(positions + t, 2048)` positions in chunks of `DSA_CHUNK = 16` tokens
    (reusing the existing `s->scores` scratch buffer).
- Up to `2048` positions, attention remains dense with zero change to logits or traces.

### 2. MoE tail, router, and F32 batch matvec fusion

- **`rf_matvec_f32_tokens` (`src/rf_ops.h`, `src/kernels/ops.hip`)**: multi-token F32 matvec
  (`1..RF_BATCH_MAX` tokens) reading router weights once across a batch (4 waves/WG = 128 WGs
  at `T=1`, 2 rows/wave × 2 waves/WG = 128 WGs at `T>1`), replacing the per-token loop in
  `rf_nemochonk_forward.c`. Also uses 4 waves/WG (`128` threads) for small-row (`<= 1024`) Q8_0
  `T=1` matvecs (`latent_down`).
- **Fused `rf_nemochonk_route` (`src/rf_nemochonk_ops.h`, `src/kernels/nemochonk.hip`)**: folded
  `rf_nemochonk_route_weights` into `route_kernel` (saves 28 trunk + 1 MTP launch per pass).
- **`rf_nemochonk_q8_0_relu2` (`src/kernels/nemochonk.hip`)**: Q8_0 matvec with clamped
  `ReLU^2` epilogue for shared-expert `up` and dense FFN `up` (saves 32 trunk + 1 MTP launch).
- **`rf_nemochonk_moe_tail` (`src/kernels/nemochonk.hip`)**: fuses `shared_down` (`3072 x 4096`
  Q8_0) + `latent_up` (`3072 x 768` Q8_0) + `add` + optional `hc_write` directly into
  `s->streams` (trunk) or `s->out` (MTP), eliminating 84 launches/tok and raising tail effective
  bandwidth from ~150 GB/s to `183.6 GB/s`.

## Verification

- **Exact op golden test (`test_nemochonk_dsa`: `dsa_ops_match_llama_cpp`)** on CPU golden dump
  `~/models/nemochonk/golden/cpu-dsa` (`2282` prompt tokens + `3` decode steps):
  - Layer 3 (tail 16 of 2282): `indexer_score` rel err `5.97e-06`, **`0 / 32768`** `top_k`
    misses, `kqv_out` rel err `3.94e-06`.
  - Layer 36 (tail 16 of 2282): `indexer_score` rel err `2.47e-06`, **`0 / 32768`** `top_k`
    misses, `kqv_out` rel err `4.46e-06`.
- **End-to-end DSA golden test (`dsa_long_prompt_matches_llama_cpp`)**: **4/4 greedy tokens**
  match llama.cpp (`1124`, `2250`, `62031`, `24329`), decode KL `1.12e-6`–`9.45e-4`,
  `99.34%` free-running `top_k` overlap (`324 / 49152` misses across 24 layers); prefill vs
  batches (`dsa_prefill_matches_batches`): **KL `6.35e-8`**, exact argmax.
- **GPU unit tests**: `test_ops` (`matvec_f32_tokens_matches_single_token`), `test_nemochonk_ops`
  (`dsa_indexer_and_sparse_attention_match_reference`,
  `q8_0_relu2_and_moe_tail_match_separate_ops`, fused `rf_nemochonk_route`), `kernels.no_scratch`
  (0 scratch across all kernels).
- Full `tools/check.sh commit`.

## Measured results (release preset, 2026-12-20, Strix Halo)

### Microbenchmarks (`./build/release/bench/bench_nemochonk --tokens 200`)

| Benchmark | Bytes | Time | Effective BW / notes |
|---|---:|---:|---|
| `attention_16k` (dense MQA) | `128.0 MiB / tok` | `1348.8 µs / tok` | `99.5 GB/s` |
| `dsa_16k` (score + select + sparse) | `48.0 MiB / tok` | **`822.6 µs / tok`** | **1.64× faster at 16K** (~4× at 128K) |
| `router_t1` (`rf_matvec_f32_tokens`, T=1) | `168.0 MiB / tok` | `1143.8 µs / tok` | `154.0 GB/s` (was `141 GB/s`) |
| `router_t4` (`rf_matvec_f32_tokens`, T=4) | `168.0 MiB / pass` | **`1373.8 µs / pass`** | **3.3× faster** than 4× single-token launches |
| `moe_tail_t1` (`q8_0_relu2` + `moe_tail`) | `780.9 MiB / tok` | **`4460.6 µs / tok`** | **`183.6 GB/s`** (was `~150 GB/s`, `-84` launches/tok) |
| `moe_tail_t4` (`q8_0_relu2` + `moe_tail`) | `780.9 MiB / pass` | `5527.4 µs / pass` | `148.1 GB/s` |

### End-to-end decode (`rifosh generate`, 100 tokens, `--context 4096`)

Prompt: `"Write a concise Python implementation of a red-black tree with insert and search."`

| Mode | Before | After | Delta |
|---|---:|---:|---:|
| Plain decode | `30.57 tok/s` (`32.71 ms/tok`) | **`33.84 tok/s` (`29.55 ms/tok`)** | **`+10.7%` (`-3.16 ms/tok`)** |
| MTP drafted decode (72.8% acc, 2.48 tok/pass) | `59.52 tok/s` (`16.80 ms/tok`) | **`60.19–60.42 tok/s` (`16.55–16.61 ms/tok`)** | **`+1.1–1.5%`** |

# Lossless Speculative Rejection Sampling for DFlash-2 (Muse Glimmer 1.5 & Qwen4)

Date: 2026-12-22. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151).

## Why

Analyzing the three recent `botface` sessions (`20261221T220421Z-894a5b`, `20261222T125628Z-265520`,
`20261222T145632Z-801505`) showed that Muse Glimmer 1.5 ran at `31.4–35.6 tok/s` weighted overall,
hiding a 3.5× intra-turn split:
- Reasoning (`temp=1.0, top_p=0.95, top_k=64`): `17.3–18.0 tok/s` (~1.6 tok/pass; 31–34% of
  generated tokens but ~55–60% of total decode wall time).
- Tool-call code (`write_file` / Playwright): `44.5–67.7 tok/s` (`103–128 tok/s` on short tool
  calls).

The bottleneck was `src/rf_spec.c`'s exact-match verification under sampling (`sampled_token ==
greedy_draft`): at `temp = 1.0` on high-entropy reasoning tokens, even a perfect drafter is
capped at `p(argmax)` (~0.3–0.4). DFlash-2 already copies its top-16 candidate IDs and conditioned
scores to the host on every draft pass, so full 16-candidate Leviathan/Chen rejection sampling
costs zero extra GPU work and zero VRAM.

## What was built

1. **Lossless rejection sampling (`src/rf_sample.{h,c}`)**:
   - Added `struct rf_draft_dist` (up to `RF_DRAFT_DIST_MAX = 16` `(id, prob)` pairs) and
     `rf_sample_verify(s, logits, draft, q, &accepted)`: accepts `draft` with probability
     `min(1, p(draft) / q(draft))` and otherwise draws a replacement from `norm(max(0, p - q))`.
   - Preserves exact target marginal distribution `p` under `temperature`, `top_k`, `top_p`,
     `min_p`, `presence_penalty`, `frequency_penalty`, and logit-masked constraints
     (`rf_constraint_mask`).
2. **Sampled DFlash-2 selector walk (`src/rf_dflash_walk.{h,c}`)**:
   - Added `rf_dflash_walk_sample`: shapes each position's top-16 conditioned scores with the
     target's `rf_sample_params`, emits the sparse `rf_draft_dist`, samples `drafts[i] ~ q_i`,
     and conditions position `i + 1` on the sampled token.
3. **Speculative loop, DFlash-2 drafters, and server (`src/rf_spec.{h,c}`,
   `src/rf_muse_forward*`, `src/rf_muse_spec.c`, `src/rf_qwen4_forward*`, `src/rf_qwen4_spec.c`,
   `src/rf_server.c`)**:
   - Optional `draft_sample` hook on `rf_spec_model` and optional `verify`/`uniform`/`p` hooks on
     `rf_spec_sampler` (existing exact-match callers and greedy paths remain untouched).
   - Wired for Muse Glimmer 1.5 DFlash-2 and Qwen4 DFlash-2; enabled in `rf_server.c` whenever
     `temperature > 0`.
4. **Tests**:
   - `tests/test_sample.c`: 80,000-trial statistical exactness checks for `rf_sample_verify`
     (exact `q == p` 100% acceptance, skewed sparse `q` missing tail tokens, filtered
     `top_k`/`top_p`, `-INFINITY` constrained logits never emitted, greedy fallback).
   - `tests/test_dflash_walk.c`: sampled walk distribution validity, filtering, and greedy
     fallback.
   - `tests/test_spec_run.c`: end-to-end `rf_spec_run` rejection sampling (100% acceptance on
     high-entropy uniform 4-token target when `q == p`; exact uniform marginal frequencies over
     4,000 emitted tokens when `q` is 85/5/5/5 skewed).

## Measured speedup (Muse Glimmer 1.5 30B + DFlash-2, `release`, 2026-12-22)

`rifosh serve Muse-Glimmer-1.5-30B-NVFP4.gguf --draft dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --context 8192 --slots 1`, `temp=1.0, top_p=0.95, top_k=64, seed=42`:

| Case | Before (exact-match) | After (rejection sampling) | Speedup |
|---|---:|---:|---:|
| `thinking_temp1` (384 tok, `effort=high`) | `20.9 tok/s` (`18.38 s`) | **`26.2 tok/s`** (`14.63 s`) | **`+25.4%`** |
| `code_temp1` (384 tok, `effort=low`) | `41.4 tok/s` (`9.28 s`, R `21.4`) | **`57.3 tok/s`** (`6.70 s`, R `28.9`) | **`+38.4%`** |
| `thinking_greedy` (256 tok, `temp=0.0`) | `29.3 tok/s` (`8.74 s`) | `29.3 tok/s` (`8.73 s`) | unchanged |

No `.hip` files were modified (`tools/kernel_code.sh` invariant).

## Open questions & next steps

- **MTP drafters (Qwen4 MTP & NemoChonk MTP)**: MTP currently calls `rf_argmax_prob` on GPU;
  switching sampled MTP steps to the existing shared `rf_top_k(..., 16)` kernel would bring the
  same lossless rejection sampling to NemoChonk and Qwen4 MTP with zero new GPU kernels.
- **NVMe KV/state cache persistence**: eliminates cold re-prefills after pauses/evictions (e.g.
  NemoChonk's 99.4 s 78.7K re-prefill on Turn #21).

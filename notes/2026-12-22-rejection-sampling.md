# Lossless Speculative Rejection Sampling (DFlash-2 & MTP)

Date: 2026-12-22. Preset: `release` (ROCm 10.2, amdclang 24.0.0, gfx1151).

## Why

Analyzing the three recent `botface` sessions (`20261221T220421Z-894a5b`, `20261222T125628Z-265520`,
`20261222T145632Z-801505`) showed that Muse Glimmer 1.5 ran at `31.4–35.6 tok/s` weighted overall,
hiding a 3.5× intra-turn split:
- Reasoning (`temp=1.0, top_p=0.95, top_k=64`): `17.3–18.0 tok/s` (~1.6 tok/pass; 31–34% of
  generated tokens but ~55–60% of total decode wall time).
- Tool-call code (`write_file` / Playwright): `44.5–67.7 tok/s` (`103–128 tok/s` on short tool
  calls).

Similarly, NemoChonk Nano 95B-A7B + MTP (`temp=1.0, min_p=0.005`) lost ~20% decode speed on
high-entropy reasoning vs greedy (`41.1` vs `52.0 tok/s`).

The bottleneck was `src/rf_spec.c`'s exact-match verification under sampling (`sampled_token ==
greedy_draft`): at `temp = 1.0` on high-entropy reasoning tokens, even a perfect drafter is
capped at `p(argmax)` (~0.3–0.5). DFlash-2 already copies its top-16 candidate IDs and conditioned
scores to the host on every draft pass, and both MTP drafters (Qwen4 248,320 vocab; NemoChonk
32,768 + ≤8,192 context vocab) fit directly inside the existing shared `rf_top_k(..., 16)` GPU
kernel (`RF_TOP_K_MAX_N = 262,144`) with ~8.3 KiB of scratch and zero `.hip` edits.

## What was built

1. **Lossless rejection sampling & shared top-k draft helper (`src/rf_sample.{h,c}`)**:
   - Added `struct rf_draft_dist` (up to `RF_DRAFT_DIST_MAX = 16` `(id, prob)` pairs) and
     `rf_sample_verify(s, logits, draft, q, &accepted)`: accepts `draft` with probability
     `min(1, p(draft) / q(draft))` and otherwise draws a replacement from `norm(max(0, p - q))`.
   - Preserves exact target marginal distribution `p` under `temperature`, `top_k`, `top_p`,
     `min_p`, `presence_penalty`, `frequency_penalty`, and logit-masked constraints
     (`rf_constraint_mask`).
   - Added shared `rf_sample_topk_draft(...)`: skips invalid `-1`/non-finite `rf_top_k` padding,
     checks `p_min` against the raw unfiltered `T=1` top-16 softmax probability (matching
     `rf_top_prob` / `rf_dflash_walk`), applies `top_k` / `top_p` / `min_p` / `temperature`,
     emits `struct rf_draft_dist`, and draws one draft token. Shared by `rf_dflash_walk.c`,
     Qwen4 MTP, and NemoChonk MTP.
2. **Sampled DFlash-2 selector walk (`src/rf_dflash_walk.{h,c}`)**:
   - Added `rf_dflash_walk_sample`: calls `rf_sample_topk_draft` per block step and conditions
     position `i + 1` on the sampled token.
3. **MTP sampled drafting (Qwen4 & NemoChonk)**:
   - `src/rf_qwen4_forward*`, `src/rf_qwen4_state.c`, `src/rf_qwen4_spec.c`: added `MTP_TOPK`
     mode in `mtp_pass` calling `rf_top_k(s->out_logits, RF_QWEN4_VOCAB, 1, ...)`, sampled via
     `rf_sample_topk_draft`, and removed `rf_qwen4_forward_has_dflash` now that both MTP and
     DFlash-2 implement `rf_qwen4_forward_draft_sample`.
   - `src/rf_nemochonk_forward.{h,c}`, `src/rf_nemochonk_spec.c`: added `MTP_TOPK` mode calling
     `rf_top_k(s->logits, draft_vocab + n_context, 1, ...)`, remapping any indices
     `>= draft_vocab` through `q->context_ids` before `rf_sample_topk_draft`, and wired
     `rf_nemochonk_forward_draft_sample` into `rf_nemochonk_spec.c`.
4. **Speculative loop & MoE vs dense `p_min` policy (`src/rf_spec.{h,c}`, `src/rf_server.c`)**:
   - Optional `draft_sample` hook on `rf_spec_model` and optional `verify`/`uniform`/`p` hooks on
     `rf_spec_sampler` (existing exact-match callers and greedy paths remain untouched).
   - `sample_p_min = run->m->cheap_verify ? 0.0f : p_min`: dense models (`cheap_verify = true`,
     Muse Glimmer 1.5) verify a full batch for the cost of one token so they keep all drafts
     (`0.0f`), while MoE models (`cheap_verify = false`) pay routed-expert reads per extra draft
     token (`~4–6 ms/draft`), so forwarding `p_min` cuts low-confidence steps (worth `+17%` on
     Qwen4 MTP, `+6%` on Qwen4 DFlash-2, and `+5%` on NemoChonk MTP vs `0.0f`).
5. **Tests**:
   - `tests/test_sample.c`: 80,000-trial statistical exactness checks for `rf_sample_verify`
     (exact `q == p` 100% acceptance, skewed sparse `q` missing tail tokens, filtered
     `top_k`/`top_p`, `-INFINITY` constrained logits never emitted, greedy fallback) plus
     `topk_draft_shapes_filters_and_skips_padding` (including end-to-end `rf_sample_verify`
     exactness under `min_p`).
   - `tests/test_dflash_walk.c`: sampled walk distribution validity, filtering, and greedy
     fallback.
   - `tests/test_spec_run.c`: end-to-end `rf_spec_run` rejection sampling (100% acceptance on
     high-entropy uniform 4-token target when `q == p`; exact uniform marginal frequencies over
     4,000 emitted tokens when `q` is 85/5/5/5 skewed).
   - `tests/model/test_server.py`: updated `test_qwen4` sampled check for deterministic seed
     repeatability and diversity under rejection sampling while preserving bit-exact greedy checks.

## Measured speedup (`release`, 2026-12-22)

### Muse Glimmer 1.5 30B + DFlash-2

`rifosh serve Muse-Glimmer-1.5-30B-NVFP4.gguf --draft dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --context 8192 --slots 1`, `temp=1.0, top_p=0.95, top_k=64, seed=42`:

| Case | Before (exact-match) | After (rejection sampling) | Speedup |
|---|---:|---:|---:|
| `thinking_temp1` (384 tok, `effort=high`) | `20.9 tok/s` (`18.38 s`) | **`26.2 tok/s`** (`14.63 s`) | **`+25.4%`** |
| `code_temp1` (384 tok, `effort=low`) | `41.4 tok/s` (`9.28 s`, R `21.4`) | **`57.3 tok/s`** (`6.70 s`, R `28.9`) | **`+38.4%`** |
| `thinking_greedy` (256 tok, `temp=0.0`) | `29.3 tok/s` (`8.74 s`) | `29.3 tok/s` (`8.73 s`) | unchanged |

### NemoChonk Nano 95B-A7B + MTP

`rifosh serve NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf --draft mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --context 8192 --slots 1`, warmed 3-seed average (`seeds 42, 43, 44`, `temp=1.0, top_p=1.0, min_p=0.005`, default `p_min=0.5`):

| Case | Before (exact-match) | After (rejection sampling) | Speedup |
|---|---:|---:|---:|
| `thinking_temp1` (3×384 tok, `effort=high`) | `41.1 tok/s` (`38.7 / 43.3 / 41.5`) | **`50.4 tok/s`** (`55.3 / 49.2 / 47.3`) | **`+22.6%`** |
| `code_temp1` (3×384 tok, `effort=low`) | `50.9 tok/s` (`45.4 / 58.7 / 50.4`) | **`56.2 tok/s`** (`56.2 / 56.8 / 55.8`) | **`+10.4%`** |
| `thinking_greedy` (256 tok, `temp=0.0`) | `52.0 tok/s` | `52.1 tok/s` | unchanged |

### Qwen4 35B-A3B + MTP

`rifosh serve Qwen4-35B-A3B-Q4_K_M.gguf --draft mtp-Qwen4-35B-A3B-Q4_K_M.gguf --context 8192 --slots 1`, warmed 3-seed average (`seeds 42, 43, 44`, `temp=1.0, top_p=0.95, top_k=20`, default `p_min=0.5`):

| Case | Before (exact-match) | After (`p_min=0.0`) | After (`p_min=0.5`, raw top-16) |
|---|---:|---:|---:|
| `thinking_temp1` (3×384 tok, `effort=high`) | `63.7 tok/s` (`62.9 / 63.2 / 65.1`) | `52.7 tok/s` (seed 42) | `61.6 tok/s` (`57.3 / 64.0 / 63.9`, `-8.6%` rounds) |
| `code_temp1` (3×384 tok, `effort=low`) | `81.6 tok/s` (`85.4 / 80.8 / 78.9`) | `68.9 tok/s` (seed 42) | `77.1 tok/s` (`84.0 / 76.7 / 71.6`) |
| `thinking_greedy` (256 tok, `temp=0.0`) | `73.6 tok/s` | `65.7 tok/s` (cold) | `74.3 tok/s` |

Qwen4 is already a sharp model (`~67–76%` exact-match acceptance under `top_k=20, top_p=0.95`), so
exact-match and rejection sampling perform within ~3–5% on Qwen4 MTP while NemoChonk MTP and Muse
Glimmer DFlash-2 gain `+10%` to `+38%`.

No `.hip` files were modified (`tools/kernel_code.sh` invariant).

## Open questions & next steps

- **NVMe KV/state cache persistence**: eliminates cold re-prefills after pauses/evictions (e.g.
  NemoChonk's 99.4 s 78.7K re-prefill on Turn #21).
- **Inkling 2 Mini DSpark rejection sampling**: could reuse the same `rf_sample_topk_draft` +
  `rf_sample_verify` path if Inkling sampled traffic becomes a priority.

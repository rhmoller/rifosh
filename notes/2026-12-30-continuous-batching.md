# Continuous batching across all four model families

2026-12-30.

## Goal

Replace the server's one-request-at-a-time decode loop with multi-slot continuous batching
across all four GPU model families (Muse Glimmer 1.5, Qwen4 35B-A3B, Inkling 2 Mini, and
NemoChonk Nano 95B-A7B) with **zero `.hip` kernel changes**, exact greedy/sampled parity,
speculative decoding compatibility, and non-blocking concurrent HTTP streaming.

## Design

### 1. Engine & steppable speculator (`rf_engine.h`, `rf_spec.h`)

- Added `rf_engine_step_batch(e, slots, n_slots)` to `src/rf_engine.h` / `src/rf_engine_model.h`
  and `struct rf_batch_slot` (`.tokens`, `.logits`, `.argmax`, `.seq`, `.n`, `.last_only`),
  plus static capability fields `.batch_max` and `.cheap_verify` on `struct rf_engine_model`.
- Extracted `struct rf_spec_stepper` (`src/rf_spec.h`, `src/rf_spec.c`) from `rf_spec_run()` so
  each active server request owns an incremental speculative-decoding state machine:
  - `rf_spec_stepper_prepare_linear()` generates up to `max_drafts` candidate tokens for one
    slot (hybrid suffix-lookup + neural drafter, or plain single token when `max_drafts == 0`).
  - `rf_spec_stepper_commit_linear()` runs lossless rejection/greedy verification on the
    returned logits/argmax, rewinds the sequence to the accepted boundary, updates acceptance
    and backoff statistics, and emits accepted tokens immediately.
  - `rf_spec_stepper_step_solo()` runs the full solo speculative path (including NemoChonk
    Tree-MTP / wide batches) when only one slot is decoding, ensuring zero solo regression.

### 2. Multi-sequence `step_batch` across all four GPU families (zero `.hip` changes)

Every family already had multi-token batch kernels for speculative verification; each family's
`rf_*_forward_step_batch()` packs `n_slots` sequences' token slices (`total <= batch_max`) into
the shared weight pass (embeddings, dense projections, MoE routing/experts, norms, LM head)
while running per-sequence stateful operations (KV attention, SWA rings, short convolutions,
Gated DeltaNet / GDP recurrence, and loop residual banks) sequentially against each slot's
own sequence state:

- **Muse Glimmer 1.5** (`src/rf_muse_forward.c`, `src/rf_engine_muse.c`, `batch_max = 16`,
  `cheap_verify = true`): packed WMMA16 dense NVFP4/EXL3 projections + per-slot SWA/Q4-Global
  attention; deferred per-slot DFlash-2 feature injection stays aligned with each sequence.
- **Qwen4 35B-A3B** (`src/rf_qwen4_forward.c`, `src/rf_qwen4_forward_dflash.c`,
  `src/rf_engine_qwen4.c`, `batch_max = 8`, `cheap_verify = false`): packed dense + grouped MoE
  + per-slot Gated DeltaNet & full-attention passes; `rf_qwen4_dflash_inject_batch()` keeps
  DFlash-2 and MTP hidden features per sequence.
- **Inkling 2 Mini** (`src/rf_inkling_forward.c`, `src/rf_engine_inkling.c`, `batch_max = 8`,
  `cheap_verify = false`): packed dense + grouped MoE + per-slot 48-visit looped residual
  streams, conv backups (`q->backup`), and per-sequence DSpark feature buffers with deferred
  injection (`flush_pending_draft`).
- **NemoChonk Nano 95B-A7B** (`src/rf_nemochonk_forward.c`, `src/rf_engine_nemochonk.c`,
  `batch_max = 16`, `cheap_verify = false`): packed `Q3_A`/dense/`ColQ4K` + grouped sparse
  `up_screen`/`down_exps` MoE + per-slot GDP/MQA passes, with shared-minimum RaBitQ LM-head
  screening margin across sampled batch slots.

### 3. Non-blocking server transport & continuous scheduler (`rf_server.c`, `rf_server_sched.c`)

- Added a bounded per-connection non-blocking output ring buffer (`POLLOUT` + backpressure via
  `rf_srv_conn_out_full()`) in `src/rf_server.c` so multiple SSE streams flush concurrently
  without blocking the GPU loop or starving healthy connections when one client stops reading.
  When a connection's output buffer is full, `POLLIN` is paused on that socket and the
  scheduler temporarily skips decoding for that slot until the client drains.
- Implemented the continuous-batching scheduler in `src/rf_server_sched.c`:
  - Admits up to `--slots` concurrent requests on the same loaded model (different-model
    requests wait until active requests on the current model drain).
  - Interleaves 256-token WMMA prefill chunks with batched decode ticks so newly arriving
    requests (e.g. a mid-turn sidecar or subagent) enter the active decode batch immediately
    instead of queuing behind a long generation.
  - Dynamic draft budgeting (`batch_draft_budget`): on dense models (`cheap_verify = true`,
    Muse), splits `batch_max` evenly across active slots (`(batch_max / n_ready) - 1` drafts per
    slot); on MoE models (`cheap_verify = false`), scales drafting down as concurrency grows so
    expert-union fanout does not erase batching gains.
  - Shared screen margin: when multiple sampled slots decode together, computes the minimum
    `min_p` margin across slots (or disables screening if any slot requires unscreened logits)
    so RaBitQ LM-head screening remains 0-ULP exact for every slot in the batch.

## Quiet-GPU Benchmarks (2026-12-30)

Measured on Strix Halo (`gfx1151`, `release` build, quiet GPU, 116 GiB free RAM) with
`rifosh serve <model> --context 4096 --slots 4 [--draft <drafter>]`:
1 vs 2 vs 4 simultaneous greedy 128-token completions (`/v1/completions`, `temperature: 0`,
cold slots flushed between runs) plus a 16-token sidecar arriving 0.4 s into a 200-token turn.
Every configuration matched B=1 output token-for-token (`parity=OK`).

| Model / Mode | B=1 agg | B=2 agg (per-user) | B=4 agg (per-user) | B=4 vs B=1 | Sidecar (16 tok mid-200-tok turn) |
|---|---:|---:|---:|---:|---:|
| **Muse NVFP4 plain** | 13.6 tok/s | 23.1 (11.9) | **42.9** (11.3) | **3.15×** | **1.55s** (turn: 14.81s) |
| **Muse NVFP4 + DFlash2** | 21.9 tok/s | 39.4 (22.2) | **56.9** (16.0) | **2.60×** | **0.91s** (turn: 5.41s) |
| **Qwen4 Q4_K_M plain** | 66.3 tok/s | 97.9 (51.0) | **119.4** (31.4) | **1.80×** | **0.50s** (turn: 3.67s) |
| **Qwen4 Q4_K_M + MTP** | 91.4 tok/s | 118.5 (63.5) | **132.7** (35.3) | **1.45×** | **0.38s** (turn: 2.73s) |
| **Inkling Q4_K_M plain** | 43.7 tok/s | 68.7 (36.0) | **87.2** (23.1) | **2.00×** | **0.57s** (turn: 3.88s) |
| **Inkling Q4_K_M + DSpark** | 56.7 tok/s | 67.8 (40.1) | **86.5** (22.9) | **1.53×** | **0.69s** (turn: 3.75s) |
| **NemoChonk MXFP4 plain** | 55.3 tok/s | 90.4 (47.9) | **128.6** (34.7) | **2.33×** | **0.44s** (turn: 3.55s) |
| **NemoChonk MXFP4 + MTP** | 67.4 tok/s | 119.0 (75.4) | **131.9** (35.8) | **1.96×** | **0.37s** (turn: 1.83s) |

## Verification

- `tests/family_suite.c` (`step_batch_matches_single_sequences`): asserts `e->batch_max >= 2`,
  verifies `n=1` and `n=2` multi-sequence `rf_engine_step_batch()` with both argmax and host
  logits against independent solo sequences, and verifies subsequent speculative decoding
  bit-for-bit on all five families (`toy`, `muse`, `qwen4`, `inkling`, `nemochonk`).
- `tests/test_spec_run.c`: unit tests for `struct rf_spec_stepper` (greedy, sampled, backoff,
  early stop).
- `tests/test_server_toy.py` & `tests/model/test_server.py`: concurrent multi-slot streaming,
  mid-turn sidecar preemption, slow-client backpressure isolation, and live GPU concurrent
  batch tests.
- `./tools/check.sh commit` passed cleanly across all presets (`release`, `gcc -fanalyzer`,
  `tidy`, `asan`, `msan`, `tsan`, `fuzz`) and all four GPU model test suites (`883 s`).

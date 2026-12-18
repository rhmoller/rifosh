# NemoChonk: where the drafted round goes, and a batch's experts read once

Branch `nemochonk`, 2026-12-18. The drafter's round took ~38-45 ms for 1.6-2.3 tokens where a
plain token takes 29.8 ([drafter](2026-12-18-nemochonk-drafter.md#open)). Where that time goes,
and the first fix.

## Where a round goes

A scratch program (not committed) loaded the model and the drafter (32768 rows), fed the
quicksort prompt, and timed by the wall clock, 24 times each and averaged:
`rf_nemochonk_forward_draft` of 1-3 steps (p_min 0, so every step runs), then
`rf_nemochonk_forward_batch` of 1-4 tokens (next and three copies of 1046), then a rewind to
one token. Release, nothing else on the GPU.

| Batch | ms | | Draft steps | ms |
|---|---|---|---|---|
| 1 | 30.6 | | 1 | 1.5-2.2 |
| 2 | 36.2-37.7 | | 2 | 3.0-3.5 |
| 3 | 41.0-42.2 | | 3 | 4.2-4.7 |
| 4 | 47.3-47.8 | | | |

The drafter is ~1.5 ms a step, ~10% of a round; the model's batch is the rest, and each token
in it adds ~5.5 ms. Then the batch's parts, by timers with a `hipStreamSynchronize` around each
part of a block (a temporary build; the pass takes ~3.5 ms more under them), ms for the pass:

| Part | 1 token | 2 | 3 | 4 |
|---|---|---|---|---|
| Routed experts (up, relu^2, down + sum) | 5.77 | 11.01 | 15.27 | 19.34 |
| GDP's 6 products | 9.07 | 9.16 | 9.28 | 9.38 |
| Shared expert | 4.83 | 4.67 | 4.79 | 4.93 |
| Output (the whole vocabulary) and argmax | 3.74 | 3.86 | 3.93 | 3.96 |
| F32 router | 1.34 | 1.66 | 1.94 | 2.21 |
| Everything else | 9.35 | 10.04 | 10.19 | 10.63 |
| Sum (the pass under the timers) | 34.10 | 40.40 | 45.40 | 50.45 |

The routed experts are 13.6 of the 16.3 ms a batch of 4 adds: each token reads its 10 experts a
layer, 935 MB, as if alone. Everything else reads its weights once for the batch. The router
(F32, 6.3 MB a layer) adds ~0.3 ms a token: a launch a token, but the second read is from the
cache (guess: it fits the 32 MiB).

## Consecutive tokens share experts

The router's picks (`ffn_moe_topk`, traced) of 256 greedy tokens after the quicksort prompt,
in windows of n consecutive tokens, the distinct experts a MoE layer (28 layers):

| n | Distinct | Of the picks |
|---|---|---|
| 1 | 10 | 100% |
| 2 | 17.11 | 86% |
| 3 | 23.15 | 77% |
| 4 | 28.50 | 71% |

Random picks of 10 from 512 would give 39.6 at n = 4. The backlog bounded grouped expert kernels
at ~7% of a batch of 8's expert bytes from that random expectation
([prefill](2026-12-18-nemochonk-prefill.md#dead-ends-and-surprises)): the bound was wrong, real
routing is far from random. (Inkling's are alike: 57% at n = 4, LEARNINGS.md.)

## The change

A batch of 2 to 8 tokens now groups its picks by expert (`rf_moe_group`, 6 tokens at a time:
the group table takes 64 picks) and reads each expert once for all its picks:

- `rf_moe_matvec_mxfp4_grouped` (rf_kernels.h): the Q8_0 and Q5_0 grouped kernel's body with
  MXFP4's four-block unit, and an input either a pick's own (the down's) or its token's (the
  up's: pick / n_used). A kernel of its own (`moe_pairs_grouped_tokens`), so Inkling's
  grouped kernels keep their code: `tools/kernel_code.sh` before and after, on the release
  objects, differ by that one new kernel line.
- The forward pass (`experts_grouped`): group, up, relu^2, down, then `rf_moe_weighted_sum`.
  Each value has the bits the one-token kernels give it (`rf_moe_matvec_mxfp4` with a shared
  input, and `rf_moe_matvec_sum_mxfp4`, whose weighted products round as the weighted sum's).
  One token keeps the one-token kernels.

Tests: `test_batch` `grouped_experts_give_each_token_its_own_bits_mxfp4` (1-8 tokens, 4 picks
each of 6 experts, rows that leave the last tile part empty, bit for bit against the
one-token kernels) and its bad arguments; `test_nemochonk_golden`'s batches of 8 (two groups)
and 3 against single passes, bit for bit; the family suite and `test_nemochonk_spec`.

## Measured

The scratch program again: batches of 1-4 tokens 29.9, 34.0, 37.9, 41.8 ms (were 30.6, 37.6,
42.1, 47.3). Its batch repeats one token, which may share more experts than real drafts do;
what counts is decoding:

`rifosh generate MODEL -f PROMPT -n 256 --context 4096 [--draft mtp-... --draft-n N
--draft-p-min P]`, release, 2026-12-18, the drafter entry's three prompts, nothing else on the
GPU. Every drafted run's text was the plain run's, byte for byte (24 runs).

| n, p_min | code | prose | chat |
|---|---|---|---|
| plain | 33.52 | 33.30 | 33.27 |
| 2, 0.5 | 52.72 | 50.76 | 44.38 |
| 2, 0.7 | 52.17 | 48.18 | 42.55 |
| **3, 0.5** | **55.26** (52.2) | **52.63** (49.5) | **44.43** (42.6) |
| 3, 0.7 | 53.97 | 50.43 | 43.08 |
| 4, 0.5 | 55.33 | 51.47 | 44.97 |
| 4, 0.7 | 55.21 | 50.05 | 43.75 |
| 5, 0.5 | 54.71 | 51.16 | 44.32 |
| 5, 0.7 | 55.61 | 49.94 | 43.75 |

(In brackets, the drafter entry's numbers at the default.) The default stays 3 and 0.5: the
best on prose, within 0.1-0.6 tok/s of the best on code and chat. The rounds are now ~42.4 ms
for 2.34 tokens on code (18.10 ms a token).

`tools/bench.sh`: every metric within 5% of `bench/baseline.json`, the baseline unchanged; it
has no metric of NemoChonk's batches.

## Dead ends

- **The grouped kernels for one token too.** They give its bits as well (the test covers one
  token), and the batch of 4's experts ran at ~193 GB/s by arithmetic (28.5 experts of 3.34 MB
  in 28 layers in ~13.8 ms) against ~161 for one token's by the synced timers. Plain decode
  with them: 29.95 ms a token against 29.83, no gain; the timers had overstated the one-token
  kernels' time. Not kept.

## Open

- The F32 router once for a batch (a launch a token now): ~0.3 ms a token of a batch by the
  timers, ~0.9 ms of a batch of 4. **Not tried.**
- The routed experts are still most of what a token adds to a batch (~2.85 of 10 experts' time
  at 4 tokens); their kernels' bandwidth, one token and grouped, is the next lever. The new
  `moe_pairs_grouped_tokens<mxfp4_quad>` takes 250 of 256 VGPRs (no scratch;
  `build/release/kernel-registers.txt`), where the Q8_0 and Q5_0 grouped kernels stay under
  230: MXFP4's unit is 17 words, held for up to 4 picks. **Not tried.**

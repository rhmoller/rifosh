# 2026-12-04: the DSpark drafter and speculative decoding

Speculative decoding with the DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, the one
llama.cpp runs as `--spec-type draft-dspark`). The output is exactly the greedy output; only the
speed changes.

## Result

With the CLI defaults (up to 7 drafts, stop at the first one the drafter gives less than 0.8,
leave the drafter out after it makes nothing twice running), 128 tokens, greedy, tok/s:

| prompt | plain | 3 drafts | **7 drafts, p_min 0.8, backoff** |
|---|---|---|---|
| Python, `def quicksort(arr):` + docstring | 49.5 | 69.3 | **84.5** |
| C, `#include <stdio.h>` + Fibonacci comment | 49.4 | 63.2 | **69.6** |
| JSON list of planets, first entry given | 48.9 | 79.6 | **102.7** |
| prose, "The history of the printing press..." | 49.5 | 46.0 | **51.1** |
| "The capital of France is" | 49.8 | 41.5 | **47.8** |

Speculation never costs more than ~4% now, where fixed 3-token drafting lost 17% on text the
drafter cannot predict.

First version, fixed 3 drafts a round, on the Python prompt:

| engine | plain | + DSpark | drafts accepted (3 per round) |
|---|---|---|---|
| llama.cpp (build-hip, -fa on) | 43.9 tok/s | 62.1 tok/s | 85 of 124 (69%) |
| rifosh | 49.8 tok/s | **70.1 tok/s** | 86 of 125 (69%) |

rifosh by draft length on the same prompt:

| drafts per round | tok/s | accepted | tokens per target pass |
|---|---|---|---|
| 1 | 60.3 | 84% | 1.84 |
| 3 | 70.1 | 69% | 3.05 |
| 5 | 69.2 | 56% | 3.76 |
| 7 | 66.5 | 48% | 4.38 |

On "The capital of France is" (prose that drifts into a quiz) the
drafter is right far less often: 20 of 83 for rifosh, 18 of 81 for llama.cpp. The nearly equal
acceptance on both prompts is the main evidence that the drafter is computed right: a drafter
that reads its features wrong is accepted a few percent of the time.

## What DSpark is

A 3-layer transformer (hidden 2304, 24 query / 8 KV heads of 128, FFN 9216, Q8_0) that reads
the target's hidden states, plus a small recurrent "Markov" head. Per committed target token at
position p it is fed 4 feature vectors from the target: the inputs of visits 5, 23 and 41 and
the final norm output (`rf_forward_options.feature_visits`). Each layer mixes them (`ctx_mix`,
rms norm, `ctx_norm`) and stores a K (head norm, rope at p) and V at p: the context lives in the
drafter's own KV cache, one row per target token.

A block of n drafts after the last token: the anchor (the last token's embedding, normed) and n
mask embeddings at the next positions go through the 3 layers with non-causal attention over the
context plus the block (layers 0 and 2 see a window of 1025 keys). The target's output matrix
turns the hidden states into base logits. Then, one draft at a time, the Markov head adds a
correction that depends on the draft before it: a gated recurrent state over
`[state, w1[prev], hidden_i, f_rnn]` (`joint_proj`, 5120 -> 768), and `w2 * tanh(...) + b2`
(rank 256 over the vocabulary). The draft is the argmax.

## How it runs

- `rf_draft.c`: loader (checks the arch, the target layers and the window pattern), the drafter
  state (own stream, K/V caches of (max_context + 8) rows of 1024 f16 per layer), inject and
  block.
- `kernels/draft.hip`: Q8_0 matvec for 1..8 tokens, head norm + NeoX rope (+ cache write),
  attention with an online softmax (chunks of 2048 keys, so no context limit of its own), SiLU
  gate, feature mix, the Markov step (256 workgroups, 3 joint rows each) and Markov logits.
- `rf_spec.c`: prefill in target batches, each batch's features injected. Each round drafts k,
  runs `[next, drafts]` through `rf_forward_batch`, keeps the matching prefix a, rewinds the
  target to a + 1 and injects those a + 1 feature rows. The next token is the target's own
  argmax after the last kept token, so the output is the greedy output whatever the drafter
  says.
- CLI: `rifosh generate MODEL TOKENS -n N --draft FILE [--draft-n K]`.

## Cost of a round (3 drafts, rocprofv3, 128 tokens)

| part | per round |
|---|---|
| target batch of 4 | 36.6 ms |
| drafter: base logits (Q6_K output, 378 MB) | 1.78 ms |
| drafter: Markov logits (w2, 102 MB, once per draft) | 3 x 0.62 ms |
| drafter: Q8_0 layers and context K/V | ~1.35 ms |
| drafter: rest | ~0.2 ms |

The drafter is 12% of a round; its weights are read near bandwidth except the Markov logits
(165 GB/s). The target's grouped MoE (~25 ms of the 36.6 ms) already reads each distinct
expert of the 4 tokens once.

An exact pruning of the Markov logits (skip rows whose bound `|w2_r . m| <= |w2_r| |m|` cannot
reach the best row) does not work: row norms are ~1.2 and |m| can reach 16, so the window is
~+-19 logits, wider than most of the vocabulary's spread.

## Tests

- `test_draft_ops` (gpu): each drafter kernel against a double-precision CPU reference,
  attention across a chunk boundary and over 5000 keys, bad arguments.
- `test_spec` (model, needs `RIFOSH_DRAFT`): speculative output equals greedy output for 1, 3,
  5 and 7 drafts per round over 48 tokens, and for 7 with p_min 0.5 and 1 (which drafts almost
  nothing and so exercises the backoff); at least half of 3-token drafts accepted on the code
  prompt (77% now); bad calls refused, including bad p_min.
- `test_draft_ops` also checks the pick against a double reference with and without
  soft-cap, over more workgroups than the final kernel has threads, with an exact tie (the
  lowest row wins), and the stop flag. `tools/check.sh` sets `RIFOSH_DRAFT` when the file is in
  its usual place.

## Things that went wrong

- The first `test_spec` used the France prompt and a 30% acceptance threshold; llama.cpp itself
  only gets 22% there, so the threshold was a wrong guess, not a drafter bug. Measured llama.cpp
  on the same prompt before suspecting the code.
- The round count check assumed every round ends with the target's token. The last round can
  end on its drafts (drafts are capped at the tokens still wanted), so rounds + accepted is
  steps - 1 or steps.
- A test expected p_min = 1 to stop every draft. In float a draft's probability is exactly
  1 once the other logits are ~17 below it (after the soft-cap), so a few still pass.
- The rope test tolerance was fixed; a float angle loses about pos * 2^-24 radians, so it now
  grows with the position.

## Drafting by confidence

A fixed draft length is wrong both ways: on predictable text 7 drafts would pay (the target
checks an 8th token for ~4 ms, against ~14 ms per emitted token), but late drafts are usually
wrong, and on prose even the first usually is. llama.cpp's answer is `--spec-draft-p-min`: stop
at the first draft whose probability under the drafter is below p_min.

That needs the drafter's softmax, so the Markov logits, the soft-cap, the argmax and the
softmax sum are now one pass (`rf_markov_pick`): each workgroup keeps a running (max, sum of
exp, first argmax) over its rows, and one final workgroup combines them into the draft, its
probability and a stop flag on the device. Steps after a stop do nothing (the step and pick
kernels read the flag), so the host still syncs once per block. The logits are never written.

Sweep (128 tokens, tok/s, before the backoff below):

| drafts / p_min | code | C | JSON | prose | France |
|---|---|---|---|---|---|
| 3 / 0 | 69.3 | 63.2 | 79.6 | 46.0 | 41.5 |
| 7 / 0 | 65.9 | 62.9 | 96.6 | 29.6 | 27.6 |
| 7 / 0.3 | 73.5 | 67.0 | 99.0 | 39.8 | 40.2 |
| 7 / 0.5 | 80.4 | 66.6 | 96.9 | 47.9 | 45.6 |
| 7 / 0.7 | 83.0 | 64.9 | 101.3 | 47.4 | 47.2 |
| 7 / 0.8 | 83.3 | 68.2 | 101.0 | 48.0 | 46.8 |
| 5 / 0.5 | 80.7 | 68.9 | 88.9 | 47.7 | 47.5 |
| plain | 49.5 | 49.4 | 48.9 | 49.5 | 49.8 |

Prose was still slower than plain decoding: a round pays the drafter's layers and base logits
(~4 ms) even when its first draft falls under p_min. Such rounds come in runs on prose (a trace
of drafts made per round: `0 0 0 0 0 0 1 1 0 0 0 0 0 0 ...`) and are rare on code. So after
two rounds in a row with nothing drafted, the next round goes without the drafter, then 2,
then 4, up to 8 (`rf_spec.c`, `struct backoff`); the target's tokens still reach the drafter.
Backing off after the first miss instead cost the code prompt 3 tok/s and gained France 2.

| 7 / 0.8 | code | C | JSON | prose | France |
|---|---|---|---|---|---|
| no backoff | 83.3 | 68.2 | 101.0 | 48.0 | 46.8 |
| after 1 miss | 81.2 | 67.5 | 103.0 | 50.2 | 49.9 |
| after 2 misses (kept) | 84.5 | 69.6 | 102.7 | 51.1 | 47.8 |

The pick kernel: 102 MB of BF16 rows a step. Loading 8 rows per wave and then reducing gave
583 us (175 GB/s); loading bias and base with the rows, 568 us; 16 rows per wave, 532 us
(192 GB/s, kept); 32 (a row per lane), 521 us, but the system clang that the asan build uses
for HIP spills it to scratch (208 bytes), where ROCm's clang does not.

## Next

- The target batch is the round: anything that makes `rf_forward_batch` cheaper is most of
  it. The drafter's fixed cost (~4 ms: Q8_0 layers 1.4, base logits 1.8) is what limits
  speculation on unpredictable text.

# The architecture review's leftovers

2026-12-11, branch `architecture-leftovers` on `main` at 0e53590. Release preset. What the
review's four phases left ([backlog](backlog.md#architecture)), item by item: done, decided
against with the reason, or left with what it waits for.

## 1. The loop controllers' refusal, before the copy

`test_wrong_model` saw the message for a controller stored as BF16, but the code before the
fix gave the same message after copying the weights to the device. The test now links with
`-Wl,--wrap=rf_loader_copy`, and the wrapper counts the copies. The refused file makes none,
and the file the engine opens without its drafter makes one, which shows that the wrapper sees
the copies. With the check moved after the copy (`l->device != nullptr &&` in its
condition), the test fails: `copies - before == 0 failed: 1 vs 0`.

## 2. The last drafted round, one draft too many

`rf_spec_run` drafted up to `steps - emitted` tokens in a round. A round emits its kept
drafts and then the token after them, so the last draft's row was never read. A drafted run
also needed one more position of context than plain decoding. Now a round drafts at most
`steps - emitted - 1`, and a round with one token to go is a plain pass, counted as a round
without the drafter (`stats.skipped`).

- `test_spec_run`: the fake model records the most tokens it held at once. In
  `no_token_past_the_steps` (steps 1 to 20, 7 drafts a round) that is now the prompt and
  steps - 1, as for plain decoding. With the old bound it fails for 8 of the 20 step counts
  (`k.peak == PROMPT + steps - 1 failed: 10 vs 9`, and so on).
- The family suite's `drafting_runs_to_the_end_of_the_context` asks a context of 256 for
  256 - prompt + 1 drafted tokens, as many as plain decoding gives, and checks the position
  ends at 256. Inkling, Qwen4 with MTP and Qwen4 with DFlash2 pass. Inkling's suite also
  passed with the old bound: whether the last round overruns depends on where the rounds
  fall. The unit test is the check.
- The server still caps a reply at context - prompt tokens. Its token record is one context
  long, and an answer's prompt plus its tokens fit the context, as llama.cpp's do.

## 3. The server's untriaged mutants: not done

Telling the 22 apart needs `tools/mutate.py` on `rf_server.c` (about 20 minutes), which
runs only when asked. The list is also stale now. `answer_buffered` was split into
`next_request`, `request_done` and `answer_light`, and the cache slots' tokens are one
allocation (both on the server-fixes branch), so some of the 22 lines are gone or moved.

## 4. One budget table

`progress.md`'s table was by part of the model, by hand, of 2026-12-04, and Qwen4 had none.
It is now two tables from `tools/budget.py`, the same commands for both models:

    tools/budget.py --rows tools/budget/<model>.rows --tokens 120 -- \
        build/release/src/rifosh generate "$MODEL" -p "The capital of France is" -n 128

A first run of Qwen4 over all 64 tokens of `-n 64` had one pass of 185 ms, which made its
gaps 5.50 ms. Over the last 120 of 128 tokens the slowest pass is 26.8 ms. Its gaps are still
21.5% under the profiler: 771 launches a token against Inkling's 464.

Inkling 2 Mini:

| Kernels | Launches | ms | % | µs a launch |
|---|---|---|---|---|
| Experts, one launch a visit (router, gate+up+SITU, down+sum) | 48 | 9.57 | 49.4% | 199.5 |
| Dense Q4_K matvecs (attention and small tensors) | 96 | 3.35 | 17.3% | 34.9 |
| Q6_K matvecs (output projection, some attn_v) | 21 | 1.85 | 9.6% | 88.2 |
| Loop controllers and router (F32, BF16) | 48 | 1.35 | 7.0% | 28.1 |
| Attention (prep and the kernel) | 96 | 1.04 | 5.4% | 10.9 |
| Mix, norms, convolutions, softcap | 151 | 0.91 | 4.7% | 6.0 |
| Argmax | 2 | 0.00 | 0.0% | 2.2 |
| Runtime fills and copies | 2 | 0.00 | 0.0% | 1.6 |
| **Kernels** | **464** | **18.08** | 93.3% | |
| Gaps: between launches, and the host between passes | | 1.30 | 6.7% | 2.8 |
| **Span, under the profiler** | | **19.37** | | |

A token: the mean of 120 decode passes, 19.22 to 19.68 ms each; 51.6 tok/s under the profiler.

Qwen4 35B-A3B:

| Kernels | Launches | ms | % | µs a launch |
|---|---|---|---|---|
| Experts (route, gate+up, down, sum) | 160 | 3.74 | 19.1% | 23.4 |
| Q6_K matvecs (output projection and others) | 21 | 3.28 | 16.7% | 156.3 |
| Dense Q4_K matvecs | 82 | 2.78 | 14.2% | 33.8 |
| Hyper-connections (the mixer, pre-mix, post-combine) | 163 | 2.37 | 12.1% | 14.5 |
| BF16 matvecs | 161 | 2.00 | 10.2% | 12.4 |
| Gated DeltaNet (the delta rule, its short convolution) | 60 | 0.74 | 3.8% | 12.4 |
| Attention (prep, chunks, combine, rope) | 32.5 | 0.27 | 1.4% | 8.2 |
| Norms and small ops | 82.5 | 0.19 | 0.9% | 2.3 |
| Runtime fills and copies | 7 | 0.01 | 0.1% | 1.8 |
| Argmax | 2 | 0.01 | 0.1% | 5.0 |
| **Kernels** | **771** | **15.38** | 78.5% | |
| Gaps: between launches, and the host between passes | | 4.22 | 21.5% | 5.5 |
| **Span, under the profiler** | | **19.60** | | |

A token: the mean of 120 decode passes, 16.79 to 26.84 ms each; 51.0 tok/s under the profiler.

Without the profiler (`rifosh generate`, the same prompt, 64 tokens): Inkling 18.92 ms a
token, 52.86 tok/s; Qwen4 16.16 ms, 61.87 tok/s.

The table it replaces on the board, Inkling's by part with each part's bytes, as it was:

> Bytes from LEARNINGS.md 3; "ideal" is those bytes at 240 GB/s. 70 tok/s is the ceiling
> if everything ran at 240 GB/s with no gaps.
>
> | Part | MiB / token | Ideal ms | Bench ms | In model ms | Status |
> |---|---|---|---|---|---|
> | Experts, gate+up+SITU (Q4_K) | 1094 | 4.78 | 5.45 | 5.15 | fused, [entry](2026-12-04-moe-fusion.md) |
> | Experts, down+weighted sum (Q8_0 / Q5_0) | 820 | 3.58 | 4.22 | 3.94 | fused, [entry](2026-12-04-moe-fusion.md) |
> | Attention and small tensors (dense Q4_K) | 715 | 3.12 | | 3.33 | one launch per visit, [entry](2026-12-04-launch-fusion.md) |
> | Output projection (Q6_K, with some attn_v) | 362 | 1.58 | | 1.84 | first cut |
> | Loop controllers + router (F32) | 271 | 1.18 | 1.66 (ctrl) | 2.09 | fused, ~150 GB/s |
> | Not bandwidth: mix+norm 0.85, rms_norm 0.21, attention 0.30, prep 0.16, conv+add 0.17 | – | 0 | | 1.7 | [mix](2026-12-04-mix-kernel.md), [rms_norm](2026-12-04-rms-norm-kernel.md), [fusion](2026-12-04-launch-fusion.md) |
> | Launch gaps (865 launches) | – | 0 | | ~2.3 | [fused](2026-12-04-launch-fusion.md) from 1677 |
> | **Total** | **3262** | **14.25** | | **19.7** | **50.9 tok/s, ~174 GB/s** |
>
> "Bench ms" comes from the benchmarks in `bench/` (launch gaps included) and is recorded in
> `bench/baseline.json`. "In model ms" is kernel time per decode token, taken from a
> `rocprofv3` kernel trace of `rifosh generate`. The total is wall time without the profiler.
> See the [whole-model entry](2026-12-04-whole-model.md#speed-first-measurement).
>
> *Since:* the table is as measured on 2026-12-04, at 865 launches a token. After it the experts
> went into one launch a token, the convolutions into the mixes and three controllers into one
> launch (~464 launches a token at position 2000), and the q, k and v controllers are read as
> BF16. Plain decoding is 18.86 ms a token (2026-12-06,
> [audit](2026-12-06-audit.md#finding-2-inklings-loop-controllers-as-bf16-where-three-share-a-launch)). The parts
> are not measured again.

## 5. Phase 1's leftovers

- `rf_qwen4_to_f16` against `rf_to_f16`: already gone. Phase 2 kept one f16 conversion
  ([entry](2026-12-11-phase2-ports.md)).
- **Inkling's launchers carry its name.** The 22 launchers of `rf_inkling_ops.h`,
  `rf_inkling_tier.h` and `rf_inkling_draft_ops.h`, their 9 helpers and their 16 argument
  types went from `rf_X` to `rf_inkling_X`: `rf_mix` became `rf_inkling_mix`,
  `struct rf_tier` became `struct rf_inkling_tier`, and so on. This was a script over the
  tracked sources, tools, README and LEARNINGS (whole identifiers only, none taken already):
  728 replacements in 32 files. The dated notes keep the old names. Three shared kernel
  headers (`prim/math.h`, `phase_wait.h`, `moe_pairs.h`) named Inkling's launchers in
  comments; they now say what the launchers do.
- **`tools/kernel_code.sh` and the distance to a table.** After the rename, 10 kernels of
  `inkling_tier.hip` hashed differently. Their instructions were the same except 10
  `s_add_u32` after `s_getpc_b64`, each 0x80 more. That is the distance from the
  instruction to `sign_bits`, which moved because the longer names before it grew. This was
  phase 1's open question, and here a second case came. The tool now reads the device
  object's symbols (`llvm-nm`), and hashes such a distance as the symbol and offset it
  reaches (`<sign_bits+0x0>`). With it, all 277 kernels hash the same before and after the
  rename.
- Qwen4's launchers that are general by what they compute (`rf_qwen4_rope`, `_top_k`,
  `_top_prob`, `_route`, `_window_visible`) stay its own, as phase 1 decided: a second
  model calling one is the reason to move it.

## 6. Phase 3's leftovers

Phase 3 left four of its five items out, with reasons in
[its entry](2026-12-11-phase3-host-blocks.md#3-left-out-and-why): Qwen4's scratch grown on
demand, Inkling's dead visit outputs, one trace helper, and the feature capture. They leave
the backlog. The fifth, **Qwen4 on Inkling's projection batch**, was waiting for a benchmark
that times a Qwen4 prefill, and `bench_engine` (phase 4) does. Its part that applies to
Qwen4 was tried: in a prefill most dense products read the mixer's output (`s->mixed`), and
each `gemm` converted it to f16 again. A copy converted once after each mixer and reused:

| `bench_engine "$RIFOSH_QWEN4" --prompt 2048 --tokens 16 --reps 5` | prefill tok/s |
|---|---|
| before, two runs | 2104.5, 2091.0 |
| converted once, two runs | 2090.2, 2102.0 |

No change: the conversions are too small to show. It was reverted. The rest of Inkling's
batch, Q4_K products of one input in one launch, is for batches of up to 8 tokens; a Qwen4
prefill above 8 tokens runs each product as a GEMM.

## 7. Phase 4's leftovers

- **Inkling's failed pass refuses its sequence until a reset**, as Qwen4's does. After a pass,
  rewind, snapshot or clone fails on the device, every call about that sequence is refused
  until it is reset or made a clone of another, and it lends nothing to a clone
  (`rf_inkling_forward.h`). The other sequences go on.
- **The family suite fails a real pass.** The suite's last case
  (`a_failed_pass_costs_its_sequence_until_a_reset`) ran only on the toy. The model suites
  now link with `-Wl,--wrap=hipStreamCreate -Wl,--wrap=hipStreamSynchronize`
  (`tests/model/suite_fail.c`). The first stream `hipStreamCreate` makes is the forward
  pass's (Inkling's drafter uses `hipStreamCreateWithFlags`), and the nth synchronization of
  it after `fail_pass` gives `hipErrorLaunchFailure`. The three suites pass: Inkling,
  Qwen4 with MTP, and Qwen4 with DFlash2. With Inkling's refusal disabled, five of the case's
  checks fail (a step, a prefill, a save and a clone after the failure).
- Decided in phase 4 with reasons ([entry](2026-12-11-phase4-contract.md)), and leaving the
  backlog:
  - a tagged union for the chat specials (47 uses, no change in behaviour);
  - the tokenizers' two matchers kept apart (two regexes that match differently);
  - `bench_forward` and `bench_prefill` as Inkling's kernel-level benchmarks beside the
    family-free `bench_engine`.
- Run-time shapes (`rf_hparams`) still wait for a second checkpoint size of a family, its
  file the test.

## Open questions and next steps

- Mutation-test `rf_server.c` (about 20 minutes, when asked): the 22 untriaged survivors,
  and the list made current after the server-fixes changes.
- The ports phase 2 did not try, each waiting for a benchmark that times it
  ([entry](2026-12-11-phase2-ports.md#not-tried-and-why)).

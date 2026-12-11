# 2026-12-04 — The depth-mix kernel: 3.4× faster, same bits

Branch `expert-matvec`, after the whole-model entry. In the first decode profile the depth mix
(`rf_mix`, then `src/kernels/ops.hip`, now `src/kernels/mix.hip`) took 2.03 ms per token for very little data: 120 calls,
each reading 2–5 states of 2304 floats.

## The shapes

Counted on the golden prompt by printing each call's shape (temporary debug line, since
removed). Per decode token:

| States | Query columns | Calls |
|---|---|---|
| 2 | 1 / 3 / 4 | 13 / 1 / 24 |
| 3 | 1 / 3 | 33 / 3 |
| 4 | 1 / 3 | 31 / 3 |
| 5 | 1 / 3 | 11 / 1 |

`bench/ops.c` (`bench_ops`, metric `ops.mix.us_per_token`) replays exactly these 120 calls
back to back on one stream, so its time includes launch gaps.

## What was slow, and what each step bought

`bench_ops`, release preset, 200 tokens, three runs each (they agreed within 0.5%):

| Version | µs per token | µs per call |
|---|---|---|
| First version: per state, a global pass and a reduction for the norm, then again for the score | 1693 | 14.1 |
| Read all states into registers once, two reductions with every state batched (still f64) | 900 | 7.5 |
| …the sum of squares as a float pair (TwoSum) instead of f64 | 748 | 6.2 |
| …and the divide by n and the softmax sum and reciprocal in float-pair arithmetic | **593** | **4.9** |
| (plain float sums, not kept: rounds differently from ggml) | 503 | 4.2 |

- **Latency, not bandwidth.** One workgroup per query column runs on one CU. Each dependent
  global pass and each workgroup reduction is a round trip of roughly a microsecond, and the
  first version made 4–10 of them. Per call it now makes one global read and two
  reductions. Kernel time in a `rocprofv3` trace of the bench before the f64 changes:
  4.6 µs at 2 states, 6.0 at 3, 7.6 at 4, 9.1 at 5. That is ~1.5 µs per state, which turned
  out to be f64 arithmetic.
- **f64 is slow on gfx1151.** ggml sums squares in double (`ggml_float`), and so did the
  kernel. Replacing f64 with plain float saved 3.3 µs of the 7.5. A float pair (hi + lo,
  Knuth's TwoSum: ~48 significant bits) kept most of that win. Done the same way, the
  correctly rounded divide by n (FMA remainder) and the softmax reciprocal (one Newton step)
  removed the remaining f64 ops.
- In the model (`rocprofv3`, 20 decode tokens): mix went from 2.03 to **0.59 ms per token**.
  Decode went from 25.77 to **24.5 ms per token (38.8 → 40.8 tok/s)**, release preset,
  `rifosh generate -n 64` on the golden prompt, two runs.

## Same bits as before

The first version's output on random inputs was the reference. Old and new kernels were
compiled side by side in a scratch harness (200 random trials × 2–5 states, 2304 floats)
and their outputs compared bit for bit.

- **The float-pair norm matches the f64 one exactly** in all 800 calls, as do the float
  divide and reciprocal.
- **One difference turned up, and it was FMA contraction.** HIP compiles with
  `-ffp-contract=fast`, so the backend fuses a multiply into a later add wherever it likes,
  across statements. The restructured kernel fused `score * scale - max` into one FMA. ggml
  stores the scaled scores first (rounded), and so, by luck of code shape, did the old kernel.
  The scores of the non-max states moved by an ulp of the scaled score. Two
  `#pragma clang fp contract(off)` lines fixed it: old and new now agree on every element.
- The teacher-forced golden test (`every_op_matches_llama_cpp_on_its_inputs`) is back to
  exactly its previous counts (Vcur 7, ffn_moe_out 61 above 1e-5). With the fused FMA they
  had been 10 and 66: noise level, and within the test's bounds, so that test would not
  have caught it.

## Tests

The side-by-side harness found the contraction problem; the permanent tests did not. Two
tests in `tests/gpu/test_ops.c` now pin the rounding:

- `mix_rounds_as_ggml`: inputs built so that the exact output is known (each element in
  one state, a one-hot query, one dominant score). The output must equal ggml's rms_norm of
  that state bit for bit. Half the trials put a large value in each state, where a plain
  float sum of squares loses the small ones.
- `mix_weights_round_as_ggml`: several non-trivial weights. It checks each output against
  ggml's rounding (scale rounded, max subtracted, exp, double sum, float inverse) to 4e-7
  relative. The correct kernel's worst is 1.9e-7, the gap being GPU vs CPU `expf`.

Mutations, one at a time:

| Mutation | Caught by |
|---|---|
| contraction allowed in the softmax (both pragmas removed) | weights test (1.05e-5) |
| pair sum drops its low part | both |
| pair combine drops the low parts | both |
| divide by n without the remainder correction | both |
| reciprocal without the Newton step | weights test, narrowly (4.39e-7 against 4e-7) |

Removing only one of the two pragmas does not re-enable fusion. LLVM fuses only when both the
multiply and the add allow contraction.

`rf_mix` now also rejects n > `RF_MIX_MAX_N` (3072). The states live in registers,
12 values per thread.

## Later: every load up front (2026-12-05)

A decode profile showed a mix taking 3.4-12.8 µs a call, growing ~1.8 µs with each state,
and the normed variant (the rms_norm after it) 4-5 µs more. The ISA explained the first:
`x[s][j] = in ? states.state[s][at + i] : 0.0f` compiled to a branch per load, and each
branch reloaded its state pointer from the kernel arguments and waited for it (`s_load_b64`,
`s_waitcnt lgkmcnt(0)`): 36 scalar round trips in series for 4 states. The state pointers
are now taken once and every load is unconditional (index clamped to 0 past n, then the value
selected): all 60 loads of a 4-state mix go out together. The norm's weights are loaded with
the states rather than after the two reductions.

| median µs (decode profile) | 2 | 3 | 4 | 5 states |
|---|---|---|---|---|
| mix, before | 3.8 | 5.5 | 7.3 | |
| mix, after | 3.4 | 4.5 | 6.3 | |
| mix + rms_norm, before | 7.2 | 9.5 | 11.4 | 12.8 |
| mix + rms_norm, after | 4.3 | 5.9 | 8.0 | 9.2 |

A token 19.33 → 19.08 ms (bench_forward n = 1), n = 4 33.54 → 33.3 ms. Same bits (the mix
tests compare with ggml's rounding).

Still ~1.4 µs a state. Interleaving the S wave reductions (each value's shuffles in the same
order, all S issued together) changed nothing measurable and is kept as the simpler shape. A
microbenchmark of rf_mix (events around one launch) gives ~0.7 µs a state with the states in
L2 and ~1 µs from DRAM, so the rest is one workgroup's arithmetic and memory latency; more
workgroups a mix would need a reduction across them (twice: squares, then scores).

## Open questions and next steps

1. **rms_norm has the same two problems**: f64 sums and a separate global pass for the
   scale. It runs 394 times per token at ~4.5 µs, 1.76 ms in all. The float-pair sum and a
   single read should carry over directly. Folding norms into their neighbours would also
   cut launches.
2. **Contraction elsewhere.** Every kernel compiled with `-ffp-contract=fast` may fuse
   where ggml rounds. `-ffp-contract=on` (fuse only within one expression, as C does) would
   make the source decide rounding everywhere. Not tried: it may change the MoE kernels'
   code, and needs their benchmarks and golden tests rerun.
3. The mix is now ~3 µs of kernel plus ~1.8 µs of launch gap per call. The rest is launch
   count: fusing the mix with the rms_norm that follows it is the obvious next fold.

*Since:* all three are done: 1 in the [rms_norm entry](2026-12-04-rms-norm-kernel.md), 2 in the
[contraction entry](2026-12-04-fp-contract.md) (`on`, with no change in speed), 3 in
[launch fusion](2026-12-04-launch-fusion.md).

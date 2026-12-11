# Phase 2, part B: the first ports (2026-12-11)

The [architecture review](2026-12-11-architecture-review.md)'s section 3 lists what one
model's kernels do that the other's do not. Branch `phase2-ports`, on `31061da`. Release
preset, ROCm's compiler, 2026-12-11; the GPU 7% busy (a browser), nothing else on it.

What was chosen first is what the measured budget says is large and what a benchmark here
can see: of Qwen4's 17.82 ms a token under the profiler, the experts are 3.91 ms (21.9%)
([phase 0](2026-12-11-phase0-seams.md#7-the-four-tools)), and `bench_qwen4` times them.

## 1. Qwen4's expert products know their rows' length

`qwen4_gate_up` and `qwen4_down` walked a row's blocks in a loop whose count came at run
time, where Inkling's kernel has had its 9 fixed since 2026-12-03. They are templates on
the count now: 8 for a gate or up row (k 2048), 2 for a down row (k 512), unrolled by 4 at
most; any other size takes the loop as before. The sum is the same, block by block
(`test_qwen4_ops` compares the bits with the separate products; a case at k 2048 added).

`tools/alternate.py --base main bench_qwen4` (4 rounds, 61 s), medians:

| Unrolled by | `qwen4.moe.us_per_token`, base | tree | change | rounds | noise | |
|---|---|---|---|---|---|---|
| 4 (kept) | 4277.8 | 4212.8 | +1.5% | +1.1% .. +2.1% | 0.6% | better |
| 2 | 4287.7 | 4231.3 | +1.3% | +0.4% .. +1.8% | 1.1% | better |
| 8 (whole) | 4300.9 | 7766.1 | -80.6% | -81.0% .. -79.1% | 0.7% | worse |

172.76 GB/s against 170.13. `qwen4.moe_batch4.us_per_pass`: 13381.7 -> 13307.5, +0.6%,
within the noise (0.8%): same. The other four metrics the same.

**Dead end:** the whole row unrolled, 93.7 GB/s. The same as Inkling's kernel found
(`moe_q4_k.hip`'s head: 84 GB/s with 516 bytes of scratch a lane); not looked into again.

65 us of 17.8 ms is 0.4% of a token (a guess from the two measurements: the decode itself
was not timed again).

## 2. One conversion to f16

`rf_qwen4_to_f16` (a value a thread) is gone; Qwen4's key, value and index stores call
`rf_to_f16` (four values a thread), a row a token. Phase 1 left it because it is another
kernel. The bits are the same: both convert with the device's f32 to f16, to nearest even
(`to_f16_rounds_to_nearest_even`, now on `rf_to_f16`, 1004 values with the ties).
**Not measured**: four launches a layer of a few microseconds, below what the benchmarks
here see.

## 3. Global loads: an audit, and nothing to do

The review asked for weights read through `address_space(1)` pointers wherever a kernel
with LDS reads them through plain ones, which become flat loads. Counted in the release
build's disassembly, `flat_load` against `global_load`, all 266 kernels:

- `moe_situ_q4_k_grouped<9, 1>` and `<0, 1>`: 32 flat, 2 global.
- `segments_q4_k<...>` (13 of them): 4 flat each, 32 to 72 global.
- Every other kernel: no flat load.

So `gemm.hip`, `moe_pairs.h`, `qwen4_hc.hip` and `qwen4.hip`, which the review named, have
none. The grouped kernel with one row a wave runs for batches of 2 and 3 tokens only.
**Not tried**: no benchmark here times that shape.

## Measured, the whole

- `tools/check.sh` (commit): passes, 362 s, run once on the last state; both models' golden
  tests, `test_qwen4_qsa` (the index keys' f16) and the three family suites among its 36
  release tests.
- `tools/kernel_code.sh`, by kernel name against `31061da`: 267 kernels, 263 as they were.
  Gone: `to_f16_kernel` of `qwen4_attention.hip`, `qwen4_gate_up`, `qwen4_down`. New:
  `qwen4_gate_up<8>` and `<0>`, `qwen4_down<2>` and `<0>`.
- `tests/system_compiler_spills.txt`: the two expert kernels' lines are four (16 bytes each
  with the system's compiler, as before).

## 4. Qwen4's dense Q4_K rows: 8 blocks at compile time (round 2)

`bench_qwen4` had no part for the dense Q4_K products, 15.9% of a Qwen4 token. It has two
now, in a commit of their own: `dense_q4_k` (the 30 DeltaNet input products of a token, 12288
rows of 2048) and `dense_q4_k_batch4` (the same for 4 tokens). `segments_q4_k` had its 9
blocks fixed for Inkling (k 2304) and a loop for the rest; Qwen4's k 2048 gets `<8, T>` now.

`tools/alternate.py --base 25f63bd bench_qwen4` (the commit with the new parts), 4 rounds:

| Metric | base | tree | change | rounds | noise |
|---|---|---|---|---|---|
| `qwen4.dense_q4_k.us_per_token` | 2174.3 | 1973.7 | +9.2% | +8.6% .. +9.8% | 0.8% |
| `qwen4.dense_q4_k_batch4.us_per_pass` | 2591.6 | 2296.3 | +11.4% | +11.0% .. +12.0% | 1.4% |

195.3 -> 215.2 GB/s. The other seven metrics the same. A second run, with the router change
below in the tree too: +9.1% and +11.5%. The model's dense Q4_K products were 2.84 ms a
token; 9% of that is ~0.26 ms, ~1.5% of a token (a guess: the decode was not timed again).
Tests at k 2048 added to both segments tests (one token, and 2 to 8).

## 5. Dead ends of round 2, measured

The router, the PLE kernels and Inkling's clip, changed and measured, then reverted:

- `route_kernel`: the n_used workgroup argmaxes (two barriers each, 16 for 8 picks) became a
  wave's own picks by shuffles and one merge in wave 0 (two barriers), and its double sums
  pair sums. `qwen4.moe.us_per_token` 4072.6 -> 4062.5, +0.2%, inside the noise (0.5%). In a
  kernel trace of 48 decoded tokens (`rocprofv3 --kernel-trace`, `rifosh generate`, 1960
  launches each): median 4.57 us before, 4.65 us after. The barriers were not the time.
- `ple_gate_kernel`, `ple_conv_kernel`: doubles to pair sums, 4.33 -> 3.65 and 4.33 -> 3.61 us
  a launch, but one launch each a token (49 in 48 tokens): 1.4 us a token. Not kept for that.
- `clip_row` (Inkling's attention prep): doubles to pair sums; `attention_prep_kernel` 3.93 ->
  4.17 us (2352 launches), and Qwen4's, which was not changed, moved as much (3.09 -> 3.29):
  the trace's noise is that size. Nothing to see.

And one not needed: `q4_k_format::fragment_at` was said to read a Q4_K block's header 16
times. The disassembly of `moe_gemm_down_kernel<q4_k_format, 1>` has one 16-byte load in its
loop: the compiler shares it across the unrolled fragments already.

## Not tried, and why

Each of these needs a benchmark that does not exist yet, or is larger than a port:

- ~~Fixed block counts for Qwen4's dense Q4_K rows~~: done, section 4.
- ~~The Q4_K header read once a block~~: the compiler does already, section 5. Q6_K joined in
  the expert GEMM: no benchmark of `rf_moe_gemm_q6_k`.
- ~~`pair_sum` and the wave-wide select for `route`~~: measured at nothing, section 5. The same
  for `top_k` and `top_prob` is **not tried**: what `route` showed (the barriers were not its
  time) says little is there.
- More rows a wave for Qwen4's BF16 products in a batch: its BF16 time is the mixers' down
  products, which take the split kernel (a workgroup a row), not the one with a wave a row.
- More rows a wave for Qwen4's batches, the attention templates, the radix select, and
  Qwen4's wins for Inkling.

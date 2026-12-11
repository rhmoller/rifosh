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

## Not tried, and why

Each of these needs a benchmark that does not exist yet, or is larger than a port:

- Fixed block counts for Qwen4's dense Q4_K rows (`segments_q4_k` has 9 or the loop; Qwen4's
  rows are 8): 2.84 ms a token, 15.9%. `bench_qwen4` does not time them.
- The Q4_K header read once a block in `q4_k_format::fragment_at`, and Q6_K joined, for the
  expert GEMMs of a prefill: no benchmark of `rf_moe_gemm_q4_k`.
- `pair_sum` for the doubles of `route_kernel`, the PLE kernels and `clip_row`; the wave-wide
  selects for `top_k`, `top_prob` and `route`. 0.19 ms a token for `route` in all
  ([audit](2026-12-06-audit.md)).
- More rows a wave for Qwen4's batches, the attention templates, the radix select, and
  Qwen4's wins for Inkling.

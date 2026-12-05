# 2026-12-04 — Dense Q4_K with several tokens: two rows per lane group

Branch `expert-matvec`. A speculative round runs the target on a batch of 2-8 tokens. In a
batch of 4 (`bench_forward --batch 4`, rocprofv3, the 20 timed batches only):

| Part | ms per batch | Note |
|---|---|---|
| MoE gate+up, grouped (Q4_K) | 12.05 | ~2.3x a token's expert bytes (57% distinct experts) |
| MoE down, grouped (Q8_0 + Q5_0) | 9.41 | |
| dense Q4_K (`segments_q4_k`, T = 4) | 4.82 | 715 MiB: ~155 GB/s |
| Q6_K (output, some attn_v), T = 4 | 2.31 | 362 MiB: ~164 GB/s |
| controllers + router | 3.14 | |
| the rest (attention, mix, norms, conv) | ~2.9 | |
| busy / wall | 34.7 / 37.4 | 917 launches |

The MoE kernels run near the bus for the distinct experts they read. The dense kernel at
T = 4 is the largest part that does not.

## The dense kernel slows with each token

A microbenchmark (`rf_matvec_q4_k_segments_tokens`, k = 2304, 16 different matrices in
turn so that nothing stays in cache):

| rows | T = 1 | 2 | 4 | 8 (GB/s) |
|---|---|---|---|---|
| 8192 | 213 | 200 | 142 | 101 |
| 2048 | 181 | 167 | 125 | 95 |

Each token costs ~7 us per 8192 rows on top of the weights. Ruled out, each by trying it:

- **Instruction count.** Each token's input sums (block_dot's `sum_low` and `sum_high`) are
  the same for every row. Computing them once per workgroup, in LDS, saved nothing alone.
- **Latency of the weight loads.** Loading the next block before computing this one gave
  T = 8 104 → 112 GB/s, and T = 2 lost (200 → 170).
- **Inputs from LDS instead of the cache.** Staging each token's input in LDS, 3 blocks at a
  time, ran 2-4x slower. The lanes' offsets are 256 bytes apart, the same LDS bank.

What fits the numbers is the input reads themselves. A lane reads 4 bytes of input per
weight per token, and every row of a workgroup reads the same input. The vector cache serves
~64 bytes a clock per CU, and the per-token cost comes to ~5.5 clocks per wave-wide 16-byte
load per CU. Every row needs all of x, so the only way to read less is to compute several
rows from one read.

## Two rows per lane group

For T > 1 each group of 8 lanes now computes R rows, 32 rows apart so that a wave's weight
loads stay consecutive rows, from one read of each token's input (`block_dot_rows`). With
R = 2 the second row's nibbles and accumulators take registers. It pays only together with
the per-workgroup input sums; without them T >= 4 collapsed to 40-80 GB/s. The placement of
`sched_barrier` matters as much: it stops the compiler hoisting several tokens' input loads
(8 tokens' took 256 VGPRs and spilled).

The register allocation, and with it the speed, changes erratically from one setting to the
next, so the kernel takes a plan per T (`segment_plans`): rows, shared sums, prefetch, and
tokens between barriers. A scan of 10 plans over T = 1..8, mean of 8192 and 2048 rows, GB/s:

| T | original | chosen plan (rows, sums, prefetch, barrier) | chosen |
|---|---|---|---|
| 2 | 184 | the original | 184 |
| 3 | 159 | 2, yes, yes, 2 | 173 |
| 4 | 127 | 2, yes, yes, 4 | 172 |
| 5 | 122 | 2, yes, no, 2 | 141 |
| 6 | 115 | 2, yes, no, 2 | 134 |
| 7 | 111 | 2, yes, no, 4 | 128 |
| 8 | 101 | 2, yes, no, 2 (see below) | 114 |

R = 3 and R = 4 were slower than R = 2 at every T (more registers, fewer waves).

The plans sit near the register limit, and another compiler allocates differently. The asan
preset compiles the kernels with the system clang 23, where `kernels.no_scratch` found the
T = 8 plan with a barrier every 4 tokens spilling 32 bytes (k = 3072 variant). Prefetch at
T = 8 spilled 20-248 bytes. T = 8 takes a barrier every 2 tokens instead. It is clean under
both compilers and ~3% slower than the best (126 / 101 against 129 / 106 GB/s).

Every output keeps T = 1's bits: block_dot_rows evaluates block_dot's expressions, and the
shared sums are block_dot's own additions in its order (`chunk_sum`). `test_batch` checks
every T, now with a 130-row segment (three workgroups at R = 2). Breaking the workgroups'
row offsets for R = 2 fails it at row 128; the old 64-row segment would not have caught it.

Later (2026-12-05), the LDS staging again with the bank conflict taken out: each token's
inputs into LDS once per workgroup, each 64-weight group padded to 68 floats, so that a row
group's 8 lanes (16-byte reads at groups 0..3, offsets 0 and 16 floats) cover all 32 banks
and the wave's 4 row groups read the same addresses. Same bits (block_dot_rows with the group
stride a parameter). `segments_q4_k<9, T>` in `bench_forward`, us a call: T = 5 63.7 → 68.4,
T = 6 65.6 → 77.3. Not kept: ~50 KB of LDS a workgroup (k = 3072 would need 69 KB, over the
limit) costs occupancy, and the staging itself is a pass over the inputs.

## In the model

`bench_forward`, ms per batch, 30 reps:

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| before | 19.65 | 26.78 | 32.06 | 35.89 | 39.99 | 42.95 | 47.04 | 51.07 |
| after | 19.63 | 26.79 | 31.65 | 35.04 | 38.97 | 41.87 | 46.04 | 49.90 |

That is 0.4-1.3 ms a batch (1-2.5%), what the dense kernel's share allows.

## The grouped MoE gate+up kernel

`rf_moe_matvec_situ_q4_k_grouped` has the same slope. In a microbenchmark of 8 experts, each
shared by m tokens, it runs at 211 GB/s at m = 1, 157 at m = 4 and 91 at m = 8. The same
remedy applies (`moe_situ_q4_k_grouped_rows_body`): two row groups per lane group, paired
for SITU as before (a group and its partner stay 8 lanes apart), with each chunk's input sums
in LDS.

| m | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| one row group (GB/s) | 211 | 200 | 181 | 157 | 125 | 111 | 99 | 91 |
| two | 209 | 200 | 188 | 169 | 132 | 120 | 112 | 104 |

In a real batch most experts hold one or two picks. Two rows pay from 4 tokens on, and lose
a little at 2 (26.79 → 26.92 ms), so the launcher takes them from 4 tokens on. `bench_forward`,
ms per batch:

| n | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| dense change only | 35.04 | 38.97 | 41.87 | 46.04 | 49.90 |
| with grouped | 35.02 | 38.83 | 41.46 | 45.33 | 49.01 |

`test_batch` already compared every token count against the one-token kernel, but its 256
gate+up rows fill whole workgroups. A new 160-row case at 5 tokens covers the last workgroup
half past the end. Writing the rows past the end fails it, and nothing else catches that.

## Q6_K: the output projection

A profile of `rifosh generate --draft` on the Python prompt (31 target passes, 1.51 s of
decode) puts `matvec_q6_k_kernel` at 179 ms: ~5.8 ms a pass, where the output projection's
362 MiB at the bus would take ~1.6. Verification needs every token's logits, so the 200058-row
output runs with T = the batch. The kernel (one wave per row, a lane's four weights per half
block applied to each token) has the same slope:

| R (rows per wave) | T = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 (GB/s, 200058 rows) |
|---|---|---|---|---|---|---|---|---|
| 1 (before) | 231 | 227 | 207 | 177 | 157 | 140 | 124 | 113 |
| 2 | | 216 | 214 | 213 | 180 | 164 | 158 | 139 |
| 3 | | 224 | 206 | 172 | 176 | 170 | 166 | 153 |
| 4 | | 196 | 200 | 166 | 182 | 157 | 168 | 139 |

A wave now computes R rows, waves_per_group apart. Each lane takes the same weights of each
row as it does alone, and reads each input once for all R. The bits are the same (the
wave_sum is the same too). R by T: 1 at T = 2, 2 at 3-5, 3 at 6-8. Clean of scratch under
both compilers. `test_batch`'s 50 rows leave the last workgroup partial at R = 2 and 3.

| n | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| bench_forward before (ms) | 35.02 | 38.83 | 41.46 | 45.33 | 49.01 |
| after | 34.62 | 38.49 | 40.85 | 44.23 | 47.49 |

Speculative decoding, Python prompt, 128 tokens: 87.7 → 89.7 tok/s. When the drafter
landed it was 84.5.

## The grouped down kernels: a tile that fits the workgroup

The grouped down projections (`rf_moe_matvec_q8_0_grouped`, `_q5_0_grouped`; 317 ms of the
1.28 s the target is busy in the speculative run) have the slope too. A microbenchmark of 8
experts with m picks each (k = 1152, 2304 rows), GB/s:

| m | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Q8_0, 16-row tiles (before) | 219 | 209 | 195 | 178 | 157 | 143 | 129 | 119 |
| Q5_0, 16-row tiles (before) | 199 | 181 | 161 | 135 | 106 | 95 | 85 | 77 |
| Q8_0, 14-row tiles | 222 | 216 | 205 | 186 | 171 | 158 | 147 | 136 |
| Q5_0, 14-row tiles | 200 | 194 | 165 | 141 | 120 | 104 | 93 | 83 |

A thread takes one 64-weight pair at a time. A 16-row tile at k = 1152 is 288 pairs for 256
threads, so each pick's pass ends with 32 threads working. 14 rows (252 pairs) need one pass.
The launcher now takes `threads / pairs` rows.

Tried and dropped (bench_forward, 60 reps, ms at n = 2 / 4 / 6 / 8):

| Variant | n = 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| 16 rows (before) | 26.92 | 34.67 | 41.09 | 48.04 |
| 14 rows | 26.73 | 34.38 | 40.43 | 47.23 |
| 12 / 13 / 7 rows | | 34.63 / 34.46 / 34.83 | | 47.61 / 47.48 / 48.67 |
| two rows per thread from one input read, 28 rows | 26.89 | 34.36 | 40.45 | 47.24 |
| two rows per thread, 16 rows | 26.92 | 35.21 | 42.28 | 50.13 |

- **Two or more rows per thread.** This is what helped the Q4_K kernels. At Q8_0, m = 8 it
  reached 153 GB/s in the microbenchmark. Q5_0 lost at 16 rows, down to 45 GB/s, and in the
  model it gave nothing over 14 rows. A batch's experts mostly hold 1-3 picks, so there is
  little input to share.
- **Each weight decoded once for all the picks of a chunk** (as Q6_K does with its tokens).
  It was slower even at one row: Q8_0 m = 8 119 → 94 GB/s. At three rows it collapsed
  (49 GB/s), probably from spills. My guess had been that Q5_0's decoding cost the time.
  The numbers say otherwise: at m = 8 the Q8_0 kernel reads ~3.6 TB/s of input from the
  cache. The bound is the input reads.

`test_batch`'s down projection (k = 128) gives whole 128-row tiles. The model's 2304 rows
in tiles of 14 leave a last tile of 8. Letting that tile write one row too many fails
`test_forward_batch` (every logit differs).

| n | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| bench_forward (ms) | 26.72 | 34.41 | 40.42 | 47.27 |

Speculative decoding, Python prompt: 89.7 → 90.2 tok/s.

## The loop controllers: tokens across workgroups

The 96 loop controllers of a pass (two kernels each, 2.36 MB of F32 weights) took 2.5 ms of a
batch. A microbenchmark of 96 controllers with their own weights, µs per controller with
launch gaps, T = 1..8: 18.2 20.5 22.9 25.3 27.7 30.0 32.4 34.8. That is 2.4 µs per token
over a bus floor of ~10.

The down kernel ran 16 workgroups (64 rows, 4 each), and each walked its tokens in turn. A
token costs two workgroup reductions (the rms_norm squares, then the dots) and two reads of
its inputs. Per kernel at T = 8: down 27.9 µs, up 12.4.

- **Every token's reductions batched into two** (group_sum_each over 2T and 4T values, the
  inputs read twice). Faster to T = 4, then worse: registers grew from ~150 to 255, with
  100 bytes of scratch at T = 8. Even capped at 4 tokens at a time, down still added
  ~3 µs a token. The barriers were not the cost.
- **One token per workgroup row** (grid 16 × T, each workgroup doing what it does for one
  token). The weights are read T times, the repeats from the cache. Down at T = 8: 27.9 →
  13.1 µs. Kept, up to RF_BATCH_MAX tokens. Prefill (2048 tokens) keeps 8 tokens a row:
  one a row cost it 1356 → 1336 tok/s.
- **Up: every token's loads issued before the first product** (template on T, the
  `low` row and the cur/message values of all tokens first). Prefill gains from it too.

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| µs per controller, before | 18.2 | 20.5 | 22.9 | 25.3 | 27.7 | 30.0 | 32.4 | 34.8 |
| after | 17.9 | 18.7 | 20.1 | 21.3 | 22.0 | 23.9 | 25.0 | 26.5 |

The same bits: each token's work is the same code as before. `test_ops`, `test_batch`,
`test_forward_batch` and `test_spec` pass. No scratch under either compiler.

| n | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| bench_forward before (ms) | 19.68 | 26.72 | 34.41 | 40.42 | 47.27 |
| after | 19.67 | 26.50 | 34.05 | 39.71 | 46.30 |

Speculative decoding, Python prompt: 90.2 → 91.1 tok/s. Prefill, 2048 tokens: 1356 → 1380
tok/s.

### One launch for both kernels

With the counters the forward pass already keeps (`rf_moe_decode`'s scheme, its wait and
arrive functions now in `phase_wait.h`), a controller of up to 8 tokens is one launch
(`control_fused_kernel`). The down workgroups come first in the grid and each adds 1 to a
counter when its `low` values are written. The up workgroups load their gain/forget rows
and their cur/message values, then wait for the count, then read `low`. The last up
workgroup sets the counters back to 0. Prefill (more than 8 tokens) keeps two launches.

| T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| µs per controller, two launches | 18.2 | 18.8 | 20.2 | 21.4 | 22.0 | 22.9 | 24.9 | 26.1 |
| one | 15.5 | 15.9 | 17.1 | 18.3 | 19.2 | 21.5 | 22.3 | 23.4 |

That is ~3 µs a controller: the launch gap and a little more. I had hoped the up weights,
loaded while down runs, would save most of up's ~7 µs. They did not: the two phases share
the bus.

`test_ops` checks one launch against two, for 1-8 tokens, twice on the same counters, and
checks that the counters are left 0. Its first version could not see an up phase that skipped
its wait: the two-launch run before it left the right `low` in the buffer. `low` is now NaN
before each run, and dropping the wait fails the test.

| n | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| bench_forward, two launches (ms) | 19.67 | 26.50 | 34.05 | 39.71 | 46.30 |
| one | 19.46 | 26.27 | 33.86 | 39.66 | 46.09 |

Decoding, Python prompt: plain 50.6 → 51.2 tok/s, speculative 91.1 → 91.7.

### The norm after it, as a third phase

96 of a pass's 98 `rms_norm` launches normalize a controller's output, the next kernel in the
stream. The norm needs the whole row, so it cannot go into up's workgroups. With a norm
weight in the args, the fused launch adds one workgroup per token that waits for every up
workgroup and runs `rms_norm_row`, rms_norm_kernel's own code. Without counters, the
launcher runs the norm kernel itself. The forward pass's `control_norm` replaces each
controller-then-norm pair.

The first run hung `test_forward_batch`. The third counter line sat at word 64 of a 64-word
allocation, so it started non-zero, the reset never came, and the next launch waited forever
on `done`. `RF_CONTROL_COUNTERS` is now 96, with a static_assert tying it to the lines used.
`test_ops` now also checks `normed` against `rf_rms_norm` after two launches, and the norm
launched separately without counters. `low` and `normed` are NaN before each run. A norm
phase without its wait hangs that test (the ctest timeout fails it).

| n | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| bench_forward before (ms) | 19.42 | 26.33 | 33.82 | 39.56 | 45.88 |
| after | 19.31 | 26.18 | 33.70 | 39.60 | 45.95 |

Plain decode 51.5 tok/s. n = 6 and 8 do not move outside noise.

## The router: picking the experts

`rf_router_f32` took 23.5 µs a visit at n = 7 (1.13 ms a batch). A microbenchmark (48 routers
with their own weights, µs with the launch) shows 11.0 at T = 1 rising to 19.3 at T = 8, in
steps of two tokens: 14.0 at 3 and 4, 16.6-16.9 at 5 and 6. Grouping the picks costs ~1 µs.

- **Logits spread over workgroups** (as the controllers: one token per workgroup row). It
  was slower: 1.13 → 1.20 ms a batch. Reading the rows is not the cost.
- **The routing.** `route_tokens` gave each (token, expert) a thread that counts its rank
  over the token's 128 selection values in LDS: ceil(128 T / 256) passes, hence the steps.
  Now from 3 tokens on, a wave takes a token and picks its 8 by repeated wave-wide argmax
  (`select_top`), in rank_of's order (larger first, a tie to the lower index). That gives
  the same ids in the same order. µs, T = 1..8: 12.3 12.8 13.2 13.3 13.9 14.0 14.5 14.7.
  It is slower than counting at 1-2 tokens, so those keep counting, and decode is as it was.
  As committed, with the selection split into helpers for clang-tidy: 11.0 11.7 13.8 14.0
  14.5 14.6 14.9 15.3. That is ~0.5 µs slower from 3 tokens than in one piece; a guess
  is code shape.

`test_batch` compared a batch's picks with each token's alone, but on random values, which
never tie. A new case gives every expert a twin row, so the top 8 are tied pairs. Breaking
ties toward the higher index in `select_top` fails it.

| n | 2 | 4 | 6 | 8 |
|---|---|---|---|---|
| bench_forward before (ms) | 26.27 | 33.86 | 39.66 | 46.09 |
| after | 26.33 | 33.82 | 39.56 | 45.88 |

A fifth of a millisecond at n = 8. Speculative decoding (91.6 tok/s) and prefill (1374 tok/s
against 1377-1382) do not change outside noise.

The draft policy after all this, 128 tokens, tok/s (before the controller change). p_min
0.8 stays within ~1 tok/s of the best on every prompt:

| p_min | code | C | JSON | prose | France |
|---|---|---|---|---|---|
| 0.6 | 89.7 | 81.8 | 111.9 | 48.5 | 48.3 |
| 0.7 | 89.5 | 82.1 | 112.2 | 49.2 | 49.1 |
| 0.8 | 90.3 | 76.6 | 112.5 | 50.6 | 49.2 |
| 0.9 | 91.2 | 76.1 | 113.8 | 50.4 | 49.7 |
| plain | 50.6 | 50.6 | 50.6 | 50.6 | 50.6 |

(C, JSON, prose and France are new texts in the spirit of the drafter entry's, given with
`-f`, so not the same prompts.)

## The drafter's Markov pick in 8 bits

Every draft step, `rf_markov_pick` reads the Markov head's `markov_w2` (BF16, 256 values for
each of ~200k vocabulary rows, 102 MB). That took 524 µs a step (~195 GB/s), 73 ms of the
1.39 s speculative decode on the Python prompt. The drafter now quantizes it to Q8_0 when it
loads (`rf_markov_w2_quantize`: ggml's quantize_row_q8_0, per 32 values a scale of max |x| /
127 as F16). The quants and scales live in two arrays, 272 bytes a row, 54 MB in all. The
BF16 path stays in `rf_markov_pick` (w2 set), but the drafter no longer uses it.

The drafts are no longer exactly llama.cpp's DSpark drafts, but the generated tokens are the
target's greedy tokens either way. Over 128 tokens, on the five prompts of the p_min table,
the drafts accepted did not change at all:

| | code | C | JSON | prose | France |
|---|---|---|---|---|---|
| accepted, BF16 | 96 of 116 | 84 of 113 | 110 of 114 | 30 of 45 | 15 of 24 |
| accepted, Q8_0 | 96 of 116 | 84 of 113 | 110 of 114 | 30 of 45 | 15 of 24 |
| tok/s, BF16 | 92.3 | 78.2 | 114.6 | 51.4 | 50.0 |
| tok/s, Q8_0 | 93.9 | 79.4 | 116.9 | 51.8 | 50.3 |

The kernel, µs a working step (median, kernel trace):

- the BF16 kernel's layout with 8 bytes a lane (8 quants and their block's scale), 16 rows
  a wave: 408;
- the same with 32 rows a wave: 442. More loads in flight did not help;
- `markov_pick_q8_kernel`: two rows to a 16-byte load (half a wave a row, 16 quants a lane),
  32 rows a wave: 324 (~168 GB/s). Lane j keeps row j's dot product for the softmax summary,
  as before.

The pick is now 45 ms of the decode instead of 73. The tests run the pick cases on both
paths (the reference uses the dequantized weights) and compare the quantizer bit for bit with
a host Q8_0, an all-zero block included. Taking the wrong half of a pair, or truncating
instead of rounding, fails them.

## Launch gaps: what the 6.8 µs is

The kernel trace of a pass at n = 7 shows 42.0 ms busy and 44.4 ms wall over 728 launches.
Most gaps are ~2.2 µs, but those after the grouped gate+up, the grouped down kernels and the
QKV segments are 6.85 µs (~1 ms a pass). The same holds for `moe_decode_kernel` in a token's
pass. A microbenchmark (a kernel, then an empty one, gaps from the trace) rules out the
kernel's properties. Dynamic or static LDS up to 16 KiB, 2D grids, 4096 workgroups and
writing 16 MB all give ~2.1 µs. Only the predecessor's duration matters (a spinning kernel):

| predecessor (µs) | ≤ 55 | 105-505 | ≥ 755 |
|---|---|---|---|
| gap under the profiler (µs, median) | 2.1 | 6.6 | 11.2 |

The steps of ~4.5 µs look like a poll with backoff somewhere. Without the profiler (events
around 100 iterations, median of 15), one empty kernel more costs 1.7 µs after a 15 µs kernel
and 3.7-5.5 µs after 57-515 µs ones. So it is not only the profiler, though the profiler adds
to it. Unprofiled, bench_forward's n = 7 (42.60 ms) is closer to the trace's busy time than
to its wall time. A guess: power management or the command processor's wait for a long
kernel. `power_dpm_force_performance_level` is `auto` and needs root to change, so I have not
tried it. In rifosh's hands: fewer launches after long kernels.

## The experts' sum in the convolution after it

In a batch, the grouped down kernels leave each pick's output, and `weighted_sum_kernel` (one
thread per token and row) sums them by the router weights. Then `short_conv_add` convolves
the sum and adds the residual. `rf_conv_args.picked` now gives the convolution the picks
instead: `short_conv_experts_kernel` forms the sums (a wave per token, 32 channels a
workgroup, `weighted_row` shared with weighted_sum_kernel for the same bits) into y, then
its first wave runs the 32 channels' convolutions. The forward pass defers the sum when a
batch takes one tile and is not traced.

The first version had one thread per channel do all its tokens' sums. It was slower (n = 7
42.60 → 43.07 ms): 9 workgroups, each thread waiting on its loads token after token.

The kernel takes 8.3 µs a visit at n = 7, where weighted_sum, its gap and short_conv_add
took ~11.5. `test_fused` checks the bits against the two launches for 1 to 8 tokens, with
x null. Reading token 0's router weights for every token fails it.

| n | 1 | 2 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| bench_forward before (ms) | 19.30 | 26.18 | 33.70 | 39.60 | 42.60 | 45.95 |
| after | 19.29 | 26.10 | 33.58 | 39.46 | 42.62 | 45.91 |

About 0.1 ms a batch, at the edge of the noise.

## The output projection of a batch, again: inputs from LDS

A whole speculative run's trace shows the 200058-row Q6_K output projection twice a round:
- the drafter's base logits for its 7 mask positions: 2.29 ms, ~165 GB/s;
- the target's batch: 2.41 ms at 8 tokens.
One token takes 1.63 ms (232 GB/s). That is ~4.5 ms of a ~44 ms round.

The instruction mix of the T = 7 loop (per block of 3 rows): 168 FMAs, all fused (121 dual
issued), ~100 integer decode, 48 conversions, 7 input loads... The arithmetic is not wasted.
Guessing the 63 KB of 7 tokens' inputs falls out of the CU's vector cache while its waves
work on different blocks, the workgroup now copies each block's T x 256 inputs to LDS
(`q6_k_staged`, a thread an input), in the order a lane reads them: a lane's four inputs
of a half in one 16-byte LDS read. The arithmetic is unchanged, so are the bits.

- **First try: +3-6 GB/s from T = 5, -40 at T = 2.** The weight bytes had become
  `flat_load`s: with LDS in the kernel the compiler no longer knew the weights were global,
  and flat loads also wait on the LDS counter. `__builtin_assume(!is_shared && !is_private)`
  only helped at R = 1. Pointer types in address space 1 (`q6_k_global`, a C-style cast,
  the only cast clang allows for it) fixed every T.
- **Then staging wins from T = 5,** loses at 2 and is even at 3-4. So T >= 5 only. Rows per
  wave rescanned for the staged kernel (GB/s, T = 5..8):

| R | 5 | 6 | 7 | 8 |
|---|---|---|---|---|
| 2 | 203 | 176 | 166 | 152 |
| 3 | 206 | 190 | 189 | 174 |
| 4 | 209 | 199 | 187 | 181 |
| 5 | 185 | 177 | 164 | 160 |

| T | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| GB/s before | 228 | 214 | 213 | 180 | 172 | 167 | 156 |
| after | 227 | 221 | 214 | 210 | 200 | 187 | 178 |

(Two runs each; the global pointers also lift the unstaged T = 3.) Splitting the kernel for
clang-tidy's complexity limit mattered. With the final write loop in a helper (inlined
all the same), T = 8 took 156 VGPRs instead of 131 and fell to ~165 GB/s. Helpers for the row
pointers, the scales and the step to the next block keep 131. `test_batch` now runs
the per-token bits for 3, 50 and 1001 rows: at 3 rows whole waves are past the end and still
take part in the barriers. Dropping the barrier before the copy, or copying to the wrong
place, fails it.

| n | 1 | 2 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| bench_forward before (ms) | 19.29 | 26.10 | 33.58 | 39.46 | 42.62 | 45.91 |
| after | 19.33 | 26.10 | 33.54 | 39.06 | 42.33 | 45.38 |

Speculative decoding, 128 tokens: code 93.9 → 95.0 tok/s, C 79.4 → 79.9, JSON 116.9 →
117.7, prose 51.8 → 52.2, France 50.3 → 50.5.

### The same staging in the Q4_K segments: no

`segments_q4_k` at T = 7 takes 76 µs for the 8192-row QKV against 50 at T = 1. I copied
each block's inputs to LDS the same way, as a plan option (µs, 8192 rows, T = 3..8; before:
58.5 58.2 68.5 72.3 76.1 84.5):

- in the block's own order: 92 115 133 165 181 212. The lanes of a row read float4s 64
  floats apart, so four of them hit the same LDS banks;
- permuted so a row's 8 lanes read consecutive float4s: 56.8 67.5 65.1 73.9 80.0 87.3,
  T = 5 better and the rest worse;
- three rows per lane group, staged or not (T = 5..8): spilled, 67-119.

Reverted. Its inputs are already 16-byte loads that a wave's four row groups share, and its
sums already come from LDS; the Q6_K kernel read 4 bytes at a time per weight. (A guess at
why the one gains and the other does not.)

## The drafter's Q8_0 layers: three rows a wave

The drafter's 3 dense layers run `matvec_q8_0_kernel<8>` for its 8 block tokens, 21
launches and ~1.47 ms a round. It had one wave per row and read 4 bytes of input per weight
per token, the same pattern the Q6_K kernel had. Now a wave computes R rows (waves_per_group
apart) from one read of the inputs, each row with its lane arithmetic as alone. GB/s
(microbenchmark, 8 copies of each matrix; T = 1..8 for R = 1, T = 8 for each R):

| shape | R = 1, T = 1 → 8 | R = 2 | R = 3 | R = 4 |
|---|---|---|---|---|
| 9216 x 2304 | 206 … 176 | 188 | 186 | 128 |
| 2304 x 9216 | 214 … 170 | 186 | 192 | 95 |
| 3072 x 2304 | 199 … 160 | 150 | 174 | 99 |
| 2304 x 2304 | 208 … 166 | 176 | 175 | 93 |

R = 3 from T = 2 (also best or even at T = 2..7). R = 4 falls apart from T = 6 without
scratch (a guess: occupancy). `test_draft_ops` now also compares every token's output with
its bits alone; summing rows after a wave's first in another order fails it. Drafts
accepted are unchanged on the five prompts. tok/s: C 79.9 → 80.3, JSON 117.7 → 118.1, prose
52.2 → 52.3, France 50.5 → 50.6, code 95.0 → 95.1 (noise level).

## The Markov pick: loads up front (2026-12-05)

`markov_pick_q8_kernel` read each row pair's 16 quants and its 2-byte scale under
`in ? ... : 0`. In the ISA each pair was a branch whose scale load (`global_load_d16_b16`)
was waited on (`s_waitcnt vmcnt(1)`) before the next pair's loads: 16 round trips in series a
wave. Now every load is unconditional (rows past the end read row 0 and count as 0) and the
scales stay as bits until all loads are out. The pick 327 → 276 µs a step (54 MB: 166 → 197
GB/s), a block of 7 drafts 6.35 → 6.06 ms; same bits (`markov_pick_matches_reference`,
`test_spec`). With the mix change of the same day (mix-kernel note), speculative tok/s: code
95.1 → 95.8, C 80.3 → 81.3, JSON 118.1 → 120.8, prose 52.3 → 52.9, France 50.6 → 51.1.

Four-bit w2 to halve the pick's 54 MB (tried by snapping w2 to a 4-bit grid in the load-time
quantizer, then Q8_0 as before), drafts accepted on the five prompts:

| w2 | code | C | JSON | prose | France (tokens a target pass) |
|---|---|---|---|---|---|
| Q8_0 | 4.10 | 3.05 | 7.11 | 1.31 | 1.13 |
| 4-bit, amax / 7 | 4.10 | 2.98 | 7.11 | 1.30 | 1.13 |
| 4-bit, ggml Q4_0's grid | 3.97 | 2.91 | 7.11 | 1.30 | 1.13 |

Not kept: ~0.9 ms a block at best, and one extra target pass (~37 ms) eats ~40 blocks'
saving.

A scan of every kernel's ISA for `s_waitcnt vmcnt(0|1)` followed by more global loads finds
the batch attention kernels (`attention_kernel<2..8>`, 18-79 such waits) and the llama-rounding
kernels; not looked into yet.

## The batch attention kernels at position 2000 (2026-12-05): not changed

At position 2000 (`bench_forward --position 2000`), `attention_kernel<T>` for the 1024-key
windows (5 chunks) takes 60 us at T = 5 and 86 at T = 8, against 29 for one token, for the
same bytes: ~3.2 ms of a 42 ms batch of 5, ~4.7 of 53 at 8. At 2 chunks T = 8 still takes 78
us: a call is 8 heads x 2-5 chunks, ~one workgroup a CU, each doing all its tokens' work with
nothing to hide its waits. Parts stubbed out at T = 8 (us of 86): the key dot products ~29,
the bias ~15, the values ~14, the rest (setup, softmax, combine) ~28.

Tried, none kept (each changes no bits):
- the value loop 8 loads in flight instead of 4 for T >= 4 (16 spills): T = 5 60.0 -> 57.2,
  T = 8 86.3 -> 84.1;
- with it, the bias rows as float4s once per token (as the single-token Early path), not a
  float at a time per query: 57.2 -> 55.5 and 84.1 -> 82.3, but /usr/bin/clang++ spills at
  T = 4, 5;
- every batch split into one token a workgroup (grid z, as for one chunk): ms a batch at
  n = 3 / 5 / 8: 33.25 / 40.62 / 52.65 and 33.33 / 40.68 / 52.94, against 33.54 / 40.68 /
  52.96 unsplit. Noise.

A scan of the ISA for loops that load and then wait for every load (`s_waitcnt vmcnt(0)`)
still puts the attention kernels first (T = 1: 9 such loops, one of them the bias row a float
at a time). The float4 bias rows for one token alone: the 5-chunk decode call 28.8 -> 28.6
us. That call reads 5 MB of keys and values, ~75% of the bus already.

Together ~0.2 ms of a 53 ms batch. The lever would be more workgroups without reading the
keys again, e.g. splitting a chunk's queries across workgroups that share it in cache; not
tried.

## Next

In the speculative profile, after these changes the target's grouped MoE kernels are still
~60% of a round. The rest of a round is the drafter (~3.5 ms busy, of it the Markov pick's 54 MB of
Q8_0 a step) and ~3 ms of launch gaps.

Measured again (2026-12-05, rocprofv3, position 2000):

- The verify batch of 7: 50.3 ms wall, 47.9 busy, 677 launches. The grouped MoE is 30.7 ms
  of it: gate+up 359 us a call, down Q8_0 351 / Q5_0 227. With ~44% of the 56 picks distinct
  (the batched-forward note's table), ~25 experts a layer: 73 MB of gate+up in 359 us (~205
  GB/s), the downs ~198 GB/s. At the bus already; the batch's attention 4.2 ms, the dense
  segments 5.1, the controllers 2.7.
- A block of 7 drafts, 6.39 ms: base logits 1.95 (the Q6_K output head, 378 MB: ~194 GB/s),
  the Markov pick 7 x 278 us (54 MB a step: ~197 GB/s), the Q8_0 layers ~1.45 (~175-190
  GB/s), the Markov step 0.35, attention 0.25. Each part near the bus; what is left is fewer
  bytes, which the 4-bit w2 above showed costs accepted drafts. A lower-precision copy of
  the output head would save at most ~0.6 ms of a ~44 ms round, with the same risk: not tried.
- So a round is bytes and ~2.5 ms of gaps on the GPU (which HIP graphs do not remove,
  launch-fusion note).

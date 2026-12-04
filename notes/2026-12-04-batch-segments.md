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

## Next

 The grouped down kernels (Q8_0, Q5_0;
9.4 ms of a batch of 4) read a different input for each pick, so two rows would save their
input reads too.
